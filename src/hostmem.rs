//! Host memory for the session cache (sessions::Image, saved states): one page-locked allocation made at the start
//! (Engine::pin_host, `--host-cache`), cut into blocks of BLOCK bytes that the images take and give back. Copies
//! between the device and pinned memory run at the bus's speed without the driver's staging, and a park allocates,
//! zeroes and faults in nothing: the blocks are there from the start. A HostBuf is a list of blocks (not one span);
//! the engine copies to and from its parts (HostBuf::parts). Without a pool (another backend, `--host-cache=0`, or
//! the allocation failed) a HostBuf is a plain vector, as before.
use anyhow::{Result, bail};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};

/// Bytes of a block: a huge page; a buffer wastes less than one (an image of the 27B: chunks of ~270 MB)
pub const BLOCK: usize = 2 << 20;

/// Pinned host memory in blocks
pub struct Pool {
    base: *mut u8,
    blocks: usize,
    /// free blocks, the lowest on top (buffers taken one after another get runs of adjacent blocks)
    free: Mutex<Vec<u32>>,
    release: Box<dyn Fn(*mut u8) + Send + Sync>,
}

// the blocks are handed out exclusively (HostBuf); the pointer itself is never written through by the pool
unsafe impl Send for Pool {}
unsafe impl Sync for Pool {}

impl Pool {
    /// A pool over `bytes` at `base` (whole blocks of it), given back with `release` when the pool goes
    ///
    /// # Safety
    /// `base` is valid for reads and writes of `bytes` bytes and nothing else uses them until `release`.
    pub unsafe fn new(base: *mut u8, bytes: usize, release: impl Fn(*mut u8) + Send + Sync + 'static) -> Arc<Self> {
        let blocks = bytes / BLOCK;
        Arc::new(Pool {
            base,
            blocks,
            free: Mutex::new((0..blocks as u32).rev().collect()),
            release: Box::new(release),
        })
    }

    /// A pool in an ordinary allocation (tests: the allocator and the cache's accounting without a GPU)
    #[cfg(test)]
    pub fn heap(blocks: usize) -> Arc<Self> {
        let v: Box<[u8]> = vec![0u8; blocks * BLOCK].into_boxed_slice();
        let n = v.len();
        let base = Box::into_raw(v) as *mut u8;
        unsafe { Pool::new(base, n, move |p| drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(p, n)))) }
    }

    /// Bytes of the whole pool
    pub fn bytes(&self) -> usize {
        self.blocks * BLOCK
    }

    /// Bytes of the free blocks
    pub fn free_bytes(&self) -> usize {
        self.free.lock().unwrap().len() * BLOCK
    }

    /// `n` blocks, all or none
    fn take(&self, n: usize) -> Option<Vec<u32>> {
        let mut f = self.free.lock().unwrap();
        let at = f.len().checked_sub(n)?;
        let mut b = f.split_off(at);
        b.reverse();
        Some(b)
    }

    fn give(&self, blocks: &[u32]) {
        self.free.lock().unwrap().extend(blocks.iter().rev());
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        (self.release)(self.base)
    }
}

/// The pool images take their buffers from (install), if any
static POOL: RwLock<Option<Arc<Pool>>> = RwLock::new(None);

/// Images take their buffers from `pool` from now on (None: plain vectors)
pub fn install(pool: Option<Arc<Pool>>) {
    *POOL.write().unwrap() = pool;
}

/// The installed pool
pub fn pool() -> Option<Arc<Pool>> {
    POOL.read().unwrap().clone()
}

/// The system's MemAvailable and MemTotal in bytes
pub fn meminfo() -> Option<(usize, usize)> {
    let m = std::fs::read_to_string("/proc/meminfo").ok()?;
    let kb = |key: &str| -> Option<usize> {
        Some(m.lines().find(|l| l.starts_with(key))?.split_whitespace().nth(1)?.parse::<usize>().ok()? << 10)
    };
    Some((kb("MemAvailable:")?, kb("MemTotal:")?))
}

/// What the system must still have free for a buffer outside the pool (sessions::HOST_FLOOR)
const FLOOR: usize = 1 << 30;

enum Mem {
    Vec(Vec<u8>),
    Pool(Arc<Pool>, Vec<u32>),
}

/// `len` bytes of host memory: blocks of the pool, else a vector
pub struct HostBuf {
    len: usize,
    mem: Mem,
}

impl Default for HostBuf {
    fn default() -> Self {
        HostBuf { len: 0, mem: Mem::Vec(Vec::new()) }
    }
}

impl Drop for HostBuf {
    fn drop(&mut self) {
        if let Mem::Pool(p, b) = &self.mem {
            p.give(b);
        }
    }
}

/// Whether a buffer outside a full pool was logged already (one line, not one per chunk)
static SPILLED: AtomicBool = AtomicBool::new(false);

impl HostBuf {
    /// `n` bytes (not zeroed) from the installed pool; with none installed a vector (sessions::host_buf). When the
    /// pool is full (the cache makes room before it copies; this is what slips past it) a vector too, if the system
    /// has the memory, else an error.
    pub fn alloc(n: usize) -> Result<Self> {
        let Some(pool) = pool() else { return Ok(Self::vec(n)) };
        if let Some(b) = Self::alloc_in(&pool, n) {
            return Ok(b);
        }
        if meminfo().is_some_and(|(avail, _)| avail < FLOOR + n) {
            bail!("host memory: the pinned cache is full and the system has no {:.0} MB to spare", n as f64 / 1e6);
        }
        if !SPILLED.swap(true, Ordering::Relaxed) {
            eprintln!(
                "cache: the pinned host cache is full: {:.0} MB in pageable memory (later ones not logged)",
                n as f64 / 1e6
            );
        }
        Ok(Self::vec(n))
    }

    /// `n` bytes from `pool`; None when it has too few free blocks
    pub fn alloc_in(pool: &Arc<Pool>, n: usize) -> Option<Self> {
        let blocks = pool.take(n.div_ceil(BLOCK))?;
        Some(HostBuf { len: n, mem: Mem::Pool(pool.clone(), blocks) })
    }

    /// `n` zeroed bytes in pageable memory (huge pages where the system gives them)
    pub fn vec(n: usize) -> Self {
        HostBuf { len: n, mem: Mem::Vec(crate::sessions::host_buf(n)) }
    }

    /// A copy (host to host)
    pub fn try_clone(&self) -> Result<Self> {
        let mut b = Self::alloc(self.len)?;
        for (p, n, at) in self.spans(0, self.len) {
            b.write(at, unsafe { std::slice::from_raw_parts(p as *const u8, n) });
        }
        Ok(b)
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Host memory it takes: whole blocks in the pool
    pub fn held(&self) -> usize {
        match &self.mem {
            Mem::Vec(v) => v.len(),
            Mem::Pool(_, b) => b.len() * BLOCK,
        }
    }

    /// The contiguous spans of bytes [off, off + n): (address, bytes, offset in the buffer)
    fn spans(&self, off: usize, n: usize) -> Vec<(usize, usize, usize)> {
        assert!(off + n <= self.len, "bytes {off}..{} of a buffer of {}", off + n, self.len);
        match &self.mem {
            Mem::Vec(v) => match n {
                0 => Vec::new(),
                _ => vec![(v.as_ptr() as usize + off, n, off)],
            },
            Mem::Pool(p, blocks) => {
                let mut out: Vec<(usize, usize, usize)> = Vec::new();
                let (mut at, end) = (off, off + n);
                while at < end {
                    let (i, o) = (at / BLOCK, at % BLOCK);
                    let k = (BLOCK - o).min(end - at);
                    let addr = p.base as usize + blocks[i] as usize * BLOCK + o;
                    match out.last_mut() {
                        // adjacent blocks: one span
                        Some(last) if last.0 + last.1 == addr => last.1 += k,
                        _ => out.push((addr, k, at)),
                    }
                    at += k;
                }
                out
            }
        }
    }

    /// The contiguous parts of bytes [off, off + n) to copy from (address, bytes)
    pub fn parts(&self, off: usize, n: usize) -> Vec<(*const u8, usize)> {
        self.spans(off, n).into_iter().map(|(a, k, _)| (a as *const u8, k)).collect()
    }

    /// The contiguous parts of bytes [off, off + n) to copy into (address, bytes)
    pub fn parts_mut(&mut self, off: usize, n: usize) -> Vec<(*mut u8, usize)> {
        self.spans(off, n).into_iter().map(|(a, k, _)| (a as *mut u8, k)).collect()
    }

    /// Copy `data` to bytes [off, off + data.len())
    pub fn write(&mut self, off: usize, data: &[u8]) {
        for (a, k, at) in self.spans(off, data.len()) {
            let src = &data[at - off..at - off + k];
            unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), a as *mut u8, k) };
        }
    }

    /// Zero bytes [off, off + n)
    pub fn zero(&mut self, off: usize, n: usize) {
        for (a, k, _) in self.spans(off, n) {
            unsafe { std::ptr::write_bytes(a as *mut u8, 0, k) };
        }
    }

    /// Bytes [off, off + n) as a vector
    pub fn read(&self, off: usize, n: usize) -> Vec<u8> {
        let mut v = Vec::with_capacity(n);
        for (a, k, _) in self.spans(off, n) {
            v.extend_from_slice(unsafe { std::slice::from_raw_parts(a as *const u8, k) });
        }
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_are_taken_whole_and_come_back() {
        let p = Pool::heap(8);
        assert_eq!((p.bytes(), p.free_bytes()), (8 * BLOCK, 8 * BLOCK));
        let a = HostBuf::alloc_in(&p, 3 * BLOCK + 1).unwrap();
        assert_eq!((a.len(), a.held(), p.free_bytes()), (3 * BLOCK + 1, 4 * BLOCK, 4 * BLOCK));
        let b = HostBuf::alloc_in(&p, 4 * BLOCK).unwrap();
        assert_eq!(p.free_bytes(), 0);
        assert!(HostBuf::alloc_in(&p, 1).is_none()); // all or none
        assert!(HostBuf::alloc_in(&p, 0).is_some()); // an empty buffer takes no block
        drop(a);
        assert_eq!(p.free_bytes(), 4 * BLOCK);
        assert!(HostBuf::alloc_in(&p, 5 * BLOCK).is_none());
        drop(b);
        assert_eq!(p.free_bytes(), 8 * BLOCK);
    }

    #[test]
    fn spans_follow_the_blocks() {
        let p = Pool::heap(6);
        // a fresh pool hands out adjacent blocks: one span
        let a = HostBuf::alloc_in(&p, 3 * BLOCK).unwrap();
        assert_eq!(a.parts(10, 2 * BLOCK).len(), 1);
        // scattered blocks: a span per run, split where the blocks are not adjacent
        let (x, y, z) =
            (HostBuf::alloc_in(&p, 1).unwrap(), HostBuf::alloc_in(&p, 1).unwrap(), HostBuf::alloc_in(&p, 1));
        drop((a, y));
        let mut s = HostBuf::alloc_in(&p, 4 * BLOCK).unwrap();
        let parts = s.parts_mut(BLOCK / 2, 3 * BLOCK);
        assert_eq!(parts.iter().map(|q| q.1).sum::<usize>(), 3 * BLOCK);
        assert!(parts.len() >= 2);
        // bytes written across blocks read back as written
        let data: Vec<u8> = (0..3 * BLOCK + 77).map(|i| (i * 31 % 251) as u8).collect();
        s.write(5, &data);
        assert_eq!(s.read(5, data.len()), data);
        s.zero(BLOCK - 3, 6);
        assert!(s.read(BLOCK - 3, 6).iter().all(|&b| b == 0));
        assert_eq!(s.read(BLOCK + 3, 10), data[BLOCK - 2..BLOCK + 8]);
        let c = s.try_clone().unwrap();
        assert_eq!(c.read(0, c.len()), s.read(0, s.len()));
        drop((x, z));
    }

    #[test]
    fn a_vector_without_a_pool() {
        let mut v = HostBuf::vec(100);
        assert_eq!(v.held(), 100);
        v.write(10, &[1, 2, 3]);
        assert_eq!(v.read(9, 5), vec![0, 1, 2, 3, 0]);
        assert!(HostBuf::default().is_empty() && HostBuf::default().parts(0, 0).is_empty());
    }
}
