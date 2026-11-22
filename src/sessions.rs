//! The server's cache of sequences. What a finished request leaves in its slot stays there for a request that
//! continues it (the next turn of a conversation, an agent's next call): that request resumes at its end, or at a
//! saved recurrent state on the prefix it shares, instead of reading the whole conversation again. When another
//! request needs the slot, or its device memory, the sequence moves to host memory (an Image: ~35 KB per position
//! and 0.16 GB of recurrent state for the 27B; PCIe 4.0 x4 on the 3090: ~6.6 GB/s) and comes back when it is
//! continued. A sequence loaded from the host keeps that copy (its shadow, below where it resumed): moved to the host
//! again, it copies only what it added since. Within a budget of host memory the shadows go first, then the oldest
//! saved states, then the sequences least recently used (read again when continued). Sessions share the memory by
//! what they hold, not by the context they may reach: the server keeps up to `max` of them (running or cached), one
//! of the whole context fits on the device (Store::new checks it), and a new conversation beyond `max` replaces the
//! session least recently used. A request never fails for memory: idle sequences go to the host or are dropped,
//! running ones give way (server.rs). The host memory is a pool of pinned blocks taken at the start (hostmem,
//! `--host-cache`): full means no free blocks; without one (`--host-cache=0`, no pinned memory) a budget of pageable
//! memory, counted in bytes.
use crate::engine::{Engine, Tok};
use crate::hostmem::{self, BLOCK, HostBuf, Pool};
use anyhow::{Context, Result, ensure};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

/// Positions per chunk of an Image's KV cache: whole chunks below a sequence's resume point stay valid
pub const CHUNK: usize = 8192;

/// `n` zeroed bytes for an Image without a pinned pool (hostmem::HostBuf::vec), in huge pages where the system gives them on request (the copies from the device
/// fill fresh pages: on the 3090's VM 2.5 GB/s in 4 KB pages, 8 GB/s in 2 MB ones)
#[cfg(target_os = "linux")]
pub fn host_buf(n: usize) -> Vec<u8> {
    unsafe extern "C" {
        fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32;
    }
    const HUGE: usize = 2 << 20;
    // large enough to be its own mapping, not touched yet
    let mut v = vec![0u8; n];
    let a = (v.as_mut_ptr() as usize).next_multiple_of(HUGE);
    let len = (v.as_ptr() as usize + n).saturating_sub(a) / HUGE * HUGE;
    if len > 0 {
        unsafe {
            madvise(a as *mut _, len, 14 /* MADV_HUGEPAGE */)
        };
    }
    v
}

#[cfg(not(target_os = "linux"))]
pub fn host_buf(n: usize) -> Vec<u8> {
    vec![0; n]
}

/// What a slot holds after a step at its end `len`: the KV cache of [0, len) in chunks of CHUNK positions (the
/// engine's layout, Engine::save_kv) and the recurrent state at `len` (Engine::save_state)
pub struct Image {
    pub len: usize,
    chunks: Vec<(usize, usize, HostBuf)>,
    state: HostBuf,
}

impl Image {
    pub fn bytes(&self) -> usize {
        self.chunks.iter().map(|c| c.2.held()).sum::<usize>() + self.state.held()
    }

    /// Whether `o` holds the same positions and bytes (parkbench: a round trip through the device)
    pub fn same(&self, o: &Image) -> bool {
        let bytes = |b: &HostBuf| b.read(0, b.len());
        self.len == o.len
            && self.chunks.len() == o.chunks.len()
            && self.chunks.iter().zip(&o.chunks).all(|(a, b)| a.0 == b.0 && a.1 == b.1 && bytes(&a.2) == bytes(&b.2))
            && bytes(&self.state) == bytes(&o.state)
    }

    /// The whole chunks below `upto` (what stays valid when the slot continues from `upto`)
    fn below(mut self, upto: usize) -> Self {
        self.chunks.retain(|c| c.1 <= upto && c.1 - c.0 == CHUNK);
        self.len = self.chunks.last().map_or(0, |c| c.1);
        self.state = HostBuf::default();
        self
    }
}

/// Slot `slot` after its last step, which ended at `len`, as an Image: the chunks of `base` (a copy of what the slot
/// holds below `base.len`) reused, the rest copied
pub fn save_image(m: &mut Box<dyn Engine>, slot: u32, len: usize, base: Option<Image>) -> Result<Image> {
    let mut chunks = base.map_or_else(Vec::new, |b| b.below(len).chunks);
    let mut from = chunks.last().map_or(0, |c| c.1);
    while from < len {
        let to = (from + CHUNK).min(len);
        chunks.push((from, to, m.save_kv(slot, from, to).with_context(|| format!("saving positions {from}..{to}"))?));
        from = to;
    }
    Ok(Image { len, chunks, state: m.save_state(slot).context("saving the recurrent state")? })
}

/// Settle a dirty slot holding `tokens`: its last token again, so the slot's state ends exactly at the sequence's end
pub fn settle(m: &mut Box<dyn Engine>, slot: u32, tokens: &[u32], adapter: bool, dirty: &mut bool) -> Result<()> {
    if *dirty && let Some(&id) = tokens.last() {
        if m.has_adapter() {
            m.set_adapter(slot, adapter)?;
        }
        m.run(&[Tok { id, slot, pos: tokens.len() as u32 - 1 }], &[]).context("settling the last token")?;
        *dirty = false;
    }
    Ok(())
}

/// Put an Image into slot `slot` (what it held is gone): its next step continues at `img.len`; false when the device
/// memory ran out (the slot then holds nothing)
pub fn load_image(m: &mut Box<dyn Engine>, slot: u32, img: &Image) -> Result<bool> {
    let whole = img.chunks.iter().try_fold(0, |at, c| (c.0 == at && c.1 > c.0).then_some(c.1)) == Some(img.len);
    ensure!(whole && !img.state.is_empty(), "an incomplete image");
    m.release(slot)?;
    for (a, b, d) in &img.chunks {
        if !m.load_kv(slot, *a, *b, d)? {
            m.release(slot)?;
            return Ok(false);
        }
    }
    if !m.load_state(slot, &img.state, img.len)? {
        m.release(slot)?;
        return Ok(false);
    }
    Ok(true)
}

/// What a slot holds after a request
pub struct Held {
    /// the tokens of positions [0, len): their KV cache, and the recurrent state after them
    pub tokens: Vec<u32>,
    /// computed with the LoRA adapter (Engine::set_adapter), else with the base model: only a request for the same
    /// model continues it or shares its prefix
    pub adapter: bool,
    /// the slot's state ran past the end (its last step's rejected drafts): settled before it is saved
    pub dirty: bool,
    /// recurrent states at earlier positions (Engine::save_state), oldest first, at most SNAPS: where the
    /// request's turn began (an edited last message continues there), where its reply's turn begins (the next turn
    /// renders that differently: Qwen's template drops an empty or any think block; a regenerated reply), and those
    /// of earlier turns
    pub snaps: Vec<(usize, HostBuf)>,
}

/// Recurrent states kept per sequence (sessions::Held::snaps), ~0.16 GB each for the 27B
pub const SNAPS: usize = 3;
/// Prompts this long get states saved (where their turn begins, where their reply's turn begins)
pub const SNAP_FROM: usize = 1024;

enum Place {
    /// in a slot, with its shadow (the host copy of its chunks below where it resumed), if it came from the host
    Slot(u32, Option<Image>),
    Host(Image),
}

struct Entry {
    id: u64,
    held: Held,
    at: Place,
    used: u64,
    /// when it was last used (put, shared): the idle and expiry times count from there (Store::tidy)
    when: Instant,
    /// device bytes it holds as a pinned prefix (0: not pinned): never moved to the host or dropped (Store::put)
    pin: usize,
    /// the image of a running request that gave way (Store::keep_parked): no other prompt continues it, and it is
    /// not dropped for memory (the request has answered in part)
    parked: bool,
}

impl Entry {
    /// Whether the cache may move it to the host or drop it: not a pinned prefix
    fn movable(&self) -> bool {
        self.pin == 0
    }

    /// Whether it is an idle session in a slot that may go to the host
    fn idle_in_slot(&self) -> bool {
        self.movable() && matches!(self.at, Place::Slot(..))
    }

    fn host_bytes(&self) -> usize {
        self.held.snaps.iter().map(|p| p.1.held()).sum::<usize>()
            + match &self.at {
                Place::Host(img) | Place::Slot(_, Some(img)) => img.bytes(),
                Place::Slot(_, None) => 0,
            }
    }
}

/// Where `prompt` can continue `held`: at its end (all of it starts the prompt, which goes on), else at the latest
/// saved state the prompt shares the tokens before (and goes on from)
fn resume_at(held: &Held, prompt: &[u32]) -> Option<usize> {
    let m = held.tokens.iter().zip(prompt).take_while(|(a, b)| a == b).count();
    if m == held.tokens.len() && prompt.len() > m {
        return Some(m);
    }
    held.snaps.iter().map(|p| p.0).filter(|&p| p > 0 && p <= m && prompt.len() > p).max()
}

/// Where a request chosen to resume at `at` can still resume: making room may have trimmed that saved state, then the
/// latest one left on the prompt's prefix. None: none left, it starts over.
fn still_resumable(held: &Held, prompt: &[u32], at: usize) -> Option<usize> {
    if at == held.tokens.len() || held.snaps.iter().any(|p| p.0 == at) { Some(at) } else { resume_at(held, prompt) }
}

/// How `prompt` can use `held`: the position it starts at, and whether it takes `held` over or copies its prefix.
/// The next turn (at its end) and an edited or regenerated last turn (at its latest saved state) take it over; a
/// prompt that shares only an earlier part (another conversation with the same system prompt and tools: a state
/// saved where the first message ends) copies that much, and `held` stays cached.
fn reuse(held: &Held, prompt: &[u32]) -> Option<(usize, bool)> {
    let at = resume_at(held, prompt)?;
    let latest = held.snaps.iter().map(|p| p.0).max().unwrap_or(0);
    Some((at, at < held.tokens.len() && at < latest))
}

/// Keep at most SNAPS saved states, the first (where the first message ends: shared by other conversations) always
pub fn keep_snaps(snaps: &mut Vec<(usize, HostBuf)>) {
    while snaps.len() > SNAPS {
        snaps.remove(1);
    }
}

/// Store::bring_in: in a slot, waiting (no slot or device memory now), or gone (its entry dropped while a slot was
/// made: the slot is free)
enum Bring {
    In(u32),
    Wait,
    Gone(u32),
}

/// A request's slot, the position it starts at and the saved states it keeps (Held::snaps); its shadow (Place::Slot)
/// stays with the store while it runs
pub type Resume = (u32, usize, Vec<(usize, HostBuf)>);

pub struct Store {
    entries: Vec<Entry>,
    tick: u64,
    /// the host memory the images take
    host: Room,
    /// the shadows of the running requests, by slot (back to their sequences when they finish; the first to go when
    /// host memory runs short)
    running: Vec<(u32, Image)>,
    /// most sessions (running requests and cached sequences)
    max: usize,
    /// when idle sessions move on by themselves (Store::tidy) and what pinned prefixes may hold
    pub life: Life,
}

/// When idle sessions move on without a request asking (Store::tidy, between steps and while the server is idle) and
/// how much the pinned prefixes may hold
#[derive(Clone, Copy, Debug)]
pub struct Life {
    /// device bytes kept free: below it, idle sessions in slots go to the host, the least recently used first, so a new
    /// request (or a copy of a pinned prefix) finds room without moving anything first (a watermark, as vLLM's and
    /// SGLang's); 0: off
    pub headroom: usize,
    /// a session in a slot not continued for this long goes to the host
    pub idle_park: Duration,
    /// a session on the host not continued for this long is dropped
    pub idle_drop: Duration,
    /// device bytes the pinned prefixes may hold together (the least recently used one beyond it is unpinned)
    pub pin_mem: usize,
}

/// --headroom (tokens), --idle-park and --idle-drop (seconds), --pin-mem (GiB): set by `serve`; None: the default
pub static LIFE: OnceLock<LifeOpts> = OnceLock::new();
/// The options LIFE holds, as given: headroom tokens, idle-park and idle-drop seconds, pin-mem GiB
pub type LifeOpts = (Option<usize>, Option<f64>, Option<f64>, Option<f64>);

/// Headroom by default: a new request of 16,384 tokens (KV, scales and recurrent state: Engine::slot_bytes) starts
/// without waiting, or a tenth of the caches' device memory if more (~0.9 GiB of the 3090's 9 GiB: a few new requests
/// or prefix copies at once)
const HEADROOM_TOKENS: usize = 16384;
/// Idle time before a session in a slot goes to the host: agents pause minutes for builds and tests and should resume
/// on the device; parking is cheap now (pinned memory), so this only clears abandoned sessions
const IDLE_PARK: Duration = Duration::from_secs(300);
/// Idle time before a session on the host is dropped: a working day's pause keeps its sessions, abandoned ones go
/// (the LRU host budget still applies)
const IDLE_DROP: Duration = Duration::from_secs(4 * 3600);
/// Device memory pinned prefixes may hold: a voice assistant's system prompt and tools (~1.9k tokens, ~0.23 GB with
/// the recurrent state on the 27B) a few times over, little of the 3090's ~9 GiB of caches
const PIN_MEM: usize = 1 << 30;

impl Life {
    /// The options given (LIFE), else the defaults, for engine `m`
    fn of(m: &dyn Engine) -> Self {
        let (h, park, drop, pin) = LIFE.get().copied().unwrap_or_default();
        let room = if m.fixed_slots() { 0 } else { m.cache_room().unwrap_or(0) };
        let headroom = match (h, room) {
            (_, 0) => 0,
            (Some(0), _) => 0,
            (Some(t), _) => m.slot_bytes(t),
            (None, r) => m.slot_bytes(HEADROOM_TOKENS).max(r / 10),
        };
        Life {
            headroom,
            idle_park: park.map_or(IDLE_PARK, Duration::from_secs_f64),
            idle_drop: drop.map_or(IDLE_DROP, Duration::from_secs_f64),
            pin_mem: pin.map_or(PIN_MEM, |g| (g * 1073741824.0) as usize),
        }
    }
}

/// What one unit of Store::tidy did
#[derive(Debug, PartialEq)]
pub enum Tidied {
    /// nothing was due (or the host has no room for what was)
    Nothing,
    /// a chunk copied to the host ahead (the session stays in its slot), or sessions dropped from the host
    Worked,
    /// a session moved to the host: its slot is free
    Freed(u32),
}

/// The longest context (a multiple of 1,024, at most `max`) of which one session fits in the engine's cache room
pub fn fitting_ctx(m: &dyn Engine, max: usize) -> usize {
    let room = m.cache_room().unwrap_or(0);
    (1..=max / 1024).rev().map(|k| k * 1024).find(|&c| m.slot_bytes(c) <= room).unwrap_or(0)
}

/// The system's MemAvailable in bytes
fn mem_available() -> Option<usize> {
    hostmem::meminfo().map(|m| m.0)
}

/// The host memory of the cache's images
enum Room {
    /// pinned blocks taken at the start: full when too few are free (whatever holds them: cached sequences, the
    /// running requests' shadows and saved states)
    Pool(Arc<Pool>),
    /// bytes of pageable memory the cache may take (MemAvailable at the start, less a reserve), counted by the store
    Budget(usize),
}

/// Blocks a request for room keeps free beyond its bytes: each buffer of an image (a chunk, the state) rounds up to a
/// whole block; an image of 262,144 positions has 33 of them
const SLACK: usize = 40 * BLOCK;

/// Host memory left to everything else when the cache takes the rest (1.5 GiB was too little on the 3090's VM of
/// 12 GB: with the budget full, memory pressure stalled copies for seconds and the system swapped)
const HOST_RESERVE: usize = 3 << 30;
/// What the system must still have free for a copy to the host go ahead (against other processes taking memory
/// since the start; the budget plans with HOST_RESERVE)
const HOST_FLOOR: usize = 1 << 30;
/// What the system keeps of its memory beside a pinned cache of the default size (pinned memory is never swapped or
/// reclaimed: the process, the system and its page cache live in the rest)
const HOST_KEEP: usize = 5 << 30;
/// What the system keeps free beside a pinned cache of the size asked for (--host-cache)
const HOST_PIN_FLOOR: usize = 2 << 30;

/// The host memory for the images: a pool of `gib` GiB pinned now (None: MemAvailable less HOST_RESERVE, at most
/// MemTotal less HOST_KEEP), installed for the engine's copies (hostmem::install); 0, a backend without pinned
/// memory or a failed allocation: the budget of pageable memory, as before
fn host_room(m: &dyn Engine, gib: Option<f64>) -> Room {
    let (avail, total) = hostmem::meminfo().unwrap_or((0, 0));
    let budget = avail.saturating_sub(HOST_RESERVE);
    let g = |b: usize| b as f64 / 1073741824.0;
    hostmem::install(None);
    if gib == Some(0.0) || !m.can_save() {
        return Room::Budget(budget);
    }
    let want = gib.map_or(budget.min(total.saturating_sub(HOST_KEEP)), |g| (g * 1073741824.0) as usize);
    let bytes = want.min(avail.saturating_sub(HOST_PIN_FLOOR)) / BLOCK * BLOCK;
    if bytes < want {
        eprintln!(
            "cache: --host-cache={:.1} GiB: the system has {:.1} GiB available, {:.1} GiB taken",
            g(want),
            g(avail),
            g(bytes)
        );
    }
    let t = Instant::now();
    match (bytes > 0).then(|| m.pin_host(bytes)) {
        Some(Ok(p)) => {
            eprintln!(
                "cache: {:.1} GiB of pinned host memory for the images ({:.1} GiB available before, of {:.1}; \
                 pinned in {:.1} s)",
                g(bytes),
                g(avail),
                g(total),
                t.elapsed().as_secs_f64()
            );
            hostmem::install(Some(p.clone()));
            Room::Pool(p)
        }
        Some(Err(e)) => {
            eprintln!("cache: no pinned host memory ({e:#}): images in pageable memory, as before");
            Room::Budget(budget)
        }
        None => Room::Budget(budget),
    }
}

impl Store {
    /// The cache of `m`'s sessions: `want` of them at most (None: one per slot), sharing device and host memory by what
    /// they hold; an error when one session of the engine's whole context does not fit on the device
    pub fn new(m: &dyn Engine, want: Option<usize>) -> Result<Self> {
        let (gib, ctx, room) = (|b: usize| b as f64 / 1073741824.0, m.max_ctx(), m.cache_room().unwrap_or(0));
        ensure!(
            m.slot_bytes(ctx) <= room,
            "a session of {ctx} tokens does not fit: {:.1} GiB in a slot, the device has {:.1} \
                 GiB: --ctx={} at most (or leave --ctx out)",
            gib(m.slot_bytes(ctx)),
            gib(room),
            fitting_ctx(m, ctx)
        );
        let max = want.unwrap_or(m.slots()).min(m.slots());
        let host = host_room(m, crate::HOST_CACHE_GIB.get().copied());
        let (budget, kind) = match &host {
            Room::Pool(p) => (p.bytes(), "pinned"),
            Room::Budget(b) => (*b, "pageable"),
        };
        eprintln!(
            "cache: up to {max} sessions sharing {:.1} GiB of device memory and {:.1} GiB of {kind} host memory; \
                   one session up to {ctx} tokens",
            gib(room),
            gib(budget)
        );
        let life = Life::of(m);
        eprintln!(
            "cache: idle sessions to the host below {:.2} GiB of free device memory or after {} s idle, dropped from \
                   the host after {} s; pinned prefixes up to {:.2} GiB",
            gib(life.headroom),
            life.idle_park.as_secs(),
            life.idle_drop.as_secs(),
            gib(life.pin_mem)
        );
        Ok(Store { entries: Vec::new(), tick: 0, host, running: Vec::new(), max, life })
    }

    fn touch(&mut self) -> u64 {
        self.tick += 1;
        self.tick
    }

    /// The shadow of the request running in slot `slot`, back from the store
    pub fn reclaim(&mut self, slot: u32) -> Option<Image> {
        let i = self.running.iter().position(|r| r.0 == slot)?;
        Some(self.running.swap_remove(i).1)
    }

    /// Slot `slot` holds `held` after a request (with the request's shadow). `pin`: the request asked to pin its
    /// prefix (the device bytes the slot holds): the sequence stays in its slot for the conversations that share its
    /// first saved state (where the first message ends), unless another pinned one holds that prefix already
    pub fn put(&mut self, slot: u32, held: Held, pin: Option<usize>) {
        let shadow = self.reclaim(slot);
        let used = self.touch();
        let first = held.snaps.first().map_or(0, |p| p.0);
        let pin = pin.filter(|_| first > 0 && !self.pinned_prefix(&held.tokens[..first], held.adapter)).unwrap_or(0);
        if pin > 0 {
            eprintln!("cache: slot {slot} pins its prefix of {first} tokens ({} in the slot)", held.tokens.len());
        }
        let e = Entry { id: used, held, at: Place::Slot(slot, shadow), used, when: Instant::now(), pin, parked: false };
        self.entries.push(e);
        self.cap_pins();
        self.trim();
    }

    /// Whether a pinned sequence (of the adapter or the base model) starts with `prefix`
    fn pinned_prefix(&self, prefix: &[u32], adapter: bool) -> bool {
        self.entries.iter().any(|e| e.pin > 0 && e.held.adapter == adapter && e.held.tokens.starts_with(prefix))
    }

    /// Unpin the least recently used pinned prefixes while they hold more than Life::pin_mem, or more than half of
    /// the sessions (a pinned prefix keeps its slot: with few slots, as Inkling's fixed ones, the others stay for the
    /// requests; with every slot pinned none could start)
    fn cap_pins(&mut self) {
        let over = |st: &Self| {
            let pinned = st.entries.iter().filter(|e| e.pin > 0);
            (pinned.clone().map(|e| e.pin).sum::<usize>() > st.life.pin_mem, pinned.count() > st.max / 2)
        };
        while let (mem, count) = over(self)
            && (mem || count)
        {
            let i = self.lru(|e| e.pin > 0).unwrap();
            let e = &mut self.entries[i];
            e.pin = 0;
            let why = match mem {
                true => format!("pinned sessions over {:.2} GiB (--pin-mem)", self.life.pin_mem as f64 / 1073741824.0),
                false => format!("pinned sessions in more than half of the {} slots", self.max),
            };
            eprintln!("cache: a pinned prefix ({} tokens in the slot) is unpinned: {why}", e.held.tokens.len());
        }
    }

    /// Whether `extra` more bytes (beside `outside`, held outside the store) would put the host memory over: the pool
    /// without the free blocks; the budget by the store's count, or by what the system has left (the count misses the
    /// rest of the process and other processes; past it the system swaps, and copies to the host crawl)
    fn over_by(&self, outside: usize, extra: usize) -> bool {
        match &self.host {
            Room::Pool(p) => extra > 0 && p.free_bytes() < extra + SLACK,
            Room::Budget(b) => {
                let extra = outside + extra;
                self.host_used() + extra > *b || mem_available().is_some_and(|a| a < HOST_FLOOR + extra)
            }
        }
    }

    /// Room for a saved state of `bytes` before it is copied (a pinned pool has no more than its blocks; a budget is
    /// kept afterwards, by trim)
    pub fn room_for_state(&mut self, bytes: usize) {
        if matches!(self.host, Room::Pool(_)) {
            self.make_room(bytes, None);
        }
    }

    /// Keep the host memory within the budget: drop the shadows of the least recently used, then their oldest saved
    /// states, then the least recently used sequences on the host
    pub fn trim(&mut self) {
        self.make_room(0, None);
    }

    /// The least recently used entry that `pred` accepts
    fn lru(&self, pred: impl Fn(&Entry) -> bool) -> Option<usize> {
        self.entries.iter().enumerate().filter(|(_, e)| pred(e)).min_by_key(|(_, e)| e.used).map(|(i, _)| i)
    }

    /// Trim until `extra` more bytes fit (an image of a request that gives way), sparing the entry `spare`; whether they fit
    pub fn make_room(&mut self, extra: usize, spare: Option<u64>) -> bool {
        self.make_room_beside(0, extra, spare)
    }

    /// make_room for `extra` bytes beside `outside` bytes held outside the store (Store::swap_in's images)
    fn make_room_beside(&mut self, outside: usize, extra: usize, spare: Option<u64>) -> bool {
        while self.over_by(outside, extra) {
            if let Some(i) = (0..self.running.len()).max_by_key(|&i| self.running[i].1.bytes()) {
                self.running.swap_remove(i);
                continue;
            }
            let spared = |e: &Entry| Some(e.id) == spare;
            if let Some(i) = self.lru(|e| !spared(e) && matches!(e.at, Place::Slot(_, Some(_)))) {
                if let Place::Slot(_, shadow) = &mut self.entries[i].at {
                    *shadow = None;
                }
                continue;
            }
            if let Some(i) = self.lru(|e| !spared(e) && e.movable() && !e.held.snaps.is_empty()) {
                // the first state (where the first message ends, shared by other conversations) goes last
                let snaps = &mut self.entries[i].held.snaps;
                snaps.remove(if snaps.len() > 1 { 1 } else { 0 });
                continue;
            }
            let Some(i) = self.lru(|e| !spared(e) && e.movable() && !e.parked && matches!(e.at, Place::Host(_))) else {
                return false;
            };
            eprintln!(
                "cache: host memory full: a session of {} tokens dropped (read again when continued)",
                self.entries[i].held.tokens.len()
            );
            self.entries.swap_remove(i);
        }
        true
    }

    /// Whether `prompt` (for the adapter or the base model) continues a cached sequence (takes it over; a copy needs
    /// room as a new session does)
    pub fn continues(&self, prompt: &[u32], adapter: bool) -> bool {
        self.entries
            .iter()
            .any(|e| !e.parked && e.held.adapter == adapter && reuse(&e.held, prompt).is_some_and(|(_, copy)| !copy))
    }

    /// Move the least recently used sequence in a slot (other than `keep`) to the host; its slot, if any. `must`: when
    /// host memory has no room for it, the sequence goes (read again when continued); else it stays (None)
    pub fn park_one(&mut self, m: &mut Box<dyn Engine>, keep: Option<u32>, must: bool) -> Result<Option<u32>> {
        let Some(i) = self.lru(|e| e.movable() && matches!(e.at, Place::Slot(s, _) if Some(s) != keep)) else {
            return Ok(None);
        };
        self.park(m, i, must, "")
    }

    /// Move entry `i` (in a slot) to the host (park_one; `why`: the background's reason, logged); its slot
    fn park(&mut self, m: &mut Box<dyn Engine>, i: usize, must: bool, why: &str) -> Result<Option<u32>> {
        let t = Instant::now();
        let (id, n) = (self.entries[i].id, self.entries[i].held.tokens.len());
        let Place::Slot(_, shadow) = &self.entries[i].at else { unreachable!() };
        let reused =
            shadow.as_ref().map_or(0, |s| s.chunks.iter().filter(|c| c.1 <= n && c.1 - c.0 == CHUNK).count() * CHUNK);
        // room for the image before it is copied (the host memory would otherwise peak at the budget and the image);
        // what does not fit is read again when continued
        let fits = self.make_room(m.image_bytes(n).saturating_sub(m.image_bytes(reused)), Some(id));
        if !fits && !must {
            return Ok(None);
        }
        let i = self.find(id).unwrap();
        let e = &mut self.entries[i];
        let Place::Slot(slot, shadow) = &mut e.at else { unreachable!() };
        let (slot, shadow) = (*slot, shadow.take());
        if !fits {
            eprintln!("cache: no host memory for slot {slot} ({n} tokens): its sequence is read again when continued");
        }
        let img = match m.can_save() && fits {
            true => settle(m, slot, &e.held.tokens, e.held.adapter, &mut e.held.dirty)
                .and_then(|_| save_image(m, slot, n, shadow))
                .map_err(|err| {
                    eprintln!("cache: slot {slot} not saved ({err:#}): its sequence is read again when continued")
                })
                .ok(),
            false => None,
        };
        m.release(slot)?;
        match img {
            Some(img) => {
                eprintln!(
                    "cache: slot {slot} ({n} tokens, {reused} of them on the host already) to the host{why}: {:.0} MB in \
                     {:.2} s",
                    img.bytes() as f64 / 1e6,
                    t.elapsed().as_secs_f64()
                );
                e.at = Place::Host(img);
                self.trim();
            }
            None => drop(self.entries.swap_remove(i)),
        }
        Ok(Some(slot))
    }

    /// Host memory the cache holds (the running requests' copies too)
    fn host_used(&self) -> usize {
        self.entries.iter().map(Entry::host_bytes).sum::<usize>()
            + self.running.iter().map(|r| r.1.bytes()).sum::<usize>()
    }

    /// Load the image of entry `id` (on the host) into the empty slot `s` while the device is short of memory: the
    /// least recently used other sequence in a slot moves to the host meanwhile, its chunks from its end down as the
    /// incoming chunks need their pages. Host memory then holds about one image at a time, not both: the incoming
    /// chunks already loaded give way to the outgoing ones (the highest first; those left are the incoming sequence's
    /// shadow). The slot the outgoing sequence leaves, or None when there is none to move.
    fn swap_in(&mut self, m: &mut Box<dyn Engine>, s: u32, id: u64) -> Result<Option<u32>> {
        let t = Instant::now();
        let Some(bi) = self.outgoing(s, id) else { return Ok(None) };
        // not when the device's room and the outgoing sequence's memory do not hold the incoming one (the running
        // requests hold the rest)
        let Place::Host(a) = &self.entries[self.find(id).unwrap()].at else { unreachable!() };
        if m.cache_room().is_some_and(|r| r + m.slot_bytes(self.entries[bi].held.tokens.len()) < m.slot_bytes(a.len)) {
            return Ok(None);
        }
        let bid = self.entries[bi].id;
        // the outgoing sequence: settled, its state, the whole chunks its shadow holds already
        let Place::Slot(bslot, bshadow) = &mut self.entries[bi].at else { unreachable!() };
        let (bslot, bshadow) = (*bslot, bshadow.take());
        let held = &mut self.entries[bi].held;
        settle(m, bslot, &held.tokens, held.adapter, &mut held.dirty)?;
        let nb = held.tokens.len();
        let bstate = m.save_state(bslot)?;
        let mut bchunks = bshadow.map_or_else(Vec::new, |b| b.below(nb).chunks);
        let base = bchunks.last().map_or(0, |c| c.1);
        // the incoming image, its entry in slot s from now on
        let ai = self.find(id).unwrap();
        let Place::Host(mut a) = std::mem::replace(&mut self.entries[ai].at, Place::Slot(s, None)) else {
            unreachable!()
        };
        m.release(s)?;
        let local = |a: &Image, bc: &[(usize, usize, HostBuf)], out: &[(usize, usize, HostBuf)]| {
            a.bytes() + bc.iter().chain(out).map(|c| c.2.held()).sum::<usize>() + bstate.held()
        };
        let (mut top, mut out, mut i, mut b_out, mut lost) = (nb, Vec::new(), 0, false, false);
        // the outgoing sequence's highest chunk not on the host yet to the host (room made by dropping the incoming
        // chunks already loaded, the highest first); false: no room, the sequence is lost
        let copy_top = |st: &mut Self,
                        m: &mut Box<dyn Engine>,
                        a: &mut Image,
                        i: usize,
                        top: usize,
                        out: &mut Vec<(usize, usize, HostBuf)>|
         -> Result<bool> {
            let from = ((top - 1) / CHUNK * CHUNK).max(base);
            let need = (m.image_bytes(top - from) - m.image_bytes(0)).max(1);
            let fits = |st: &Self, a: &Image, out: &[(usize, usize, HostBuf)]| match &st.host {
                Room::Pool(_) => !st.over_by(0, need),
                Room::Budget(b) => {
                    st.host_used() + local(a, &bchunks, out) + need <= *b
                        && mem_available().is_none_or(|f| f >= HOST_FLOOR + need)
                }
            };
            while !fits(st, a, out)
                && let Some(k) = (0..i).rev().find(|&k| !a.chunks[k].2.is_empty())
            {
                a.chunks[k].2 = HostBuf::default();
            }
            // then the other copies that only save work (shadows, saved states; both sequences are in slots now)
            if !fits(st, a, out) {
                st.make_room_beside(local(a, &bchunks, out), need, None);
            }
            if !fits(st, a, out) {
                eprintln!(
                    "cache: host memory short of what the sessions were promised: slot {bslot}'s sequence ({nb} \
                           tokens) is read again when continued"
                );
                return Ok(false);
            }
            out.push((from, top, m.save_kv(bslot, from, top)?));
            Ok(true)
        };
        loop {
            if i < a.chunks.len() {
                let (lo, hi) = (a.chunks[i].0, a.chunks[i].1);
                if m.load_kv(s, lo, hi, &a.chunks[i].2)? {
                    i += 1;
                    continue;
                }
            } else if m.load_state(s, &a.state, a.len)? {
                break;
            }
            // no device memory: the outgoing sequence's highest chunk to the host, its pages back
            if top > 0 {
                if top > base && !lost {
                    lost = !copy_top(self, m, &mut a, i, top, &mut out)?;
                }
                let from = (top - 1) / CHUNK * CHUNK;
                m.truncate(bslot, from)?;
                top = from;
            } else if !b_out {
                m.release(bslot)?;
                b_out = true;
            } else {
                m.release(s)?;
                anyhow::bail!("no device memory for a sequence of {} tokens in slot {s}", a.len);
            }
        }
        // the rest of the outgoing sequence (what is still in its slot and not on the host) too
        while top > base && !lost {
            let n = a.chunks.len();
            lost = !copy_top(self, m, &mut a, n, top, &mut out)?;
            top = ((top - 1) / CHUNK * CHUNK).max(base);
        }
        m.release(bslot)?;
        // the outgoing image: the shadow's chunks, then those copied (from the top down)
        out.reverse();
        bchunks.extend(out);
        let bi = self.find(bid).unwrap();
        if lost {
            drop(self.entries.swap_remove(bi));
        } else {
            self.entries[bi].at = Place::Host(Image { len: nb, chunks: bchunks, state: bstate });
        }
        // what is left of the incoming copy, from the start: its shadow
        let kept = a.chunks.iter().take_while(|c| !c.2.is_empty()).count();
        a.chunks.truncate(kept);
        a.state = HostBuf::default();
        let alen = a.len;
        a.len = a.chunks.last().map_or(0, |c| c.1);
        let ai = self.find(id).unwrap();
        self.entries[ai].at = Place::Slot(s, Some(a));
        eprintln!(
            "cache: {alen} tokens from the host into slot {s} as slot {bslot}'s {nb} go to the host ({} of them \
                   copied now): {:.2} s",
            nb - base,
            t.elapsed().as_secs_f64()
        );
        self.trim();
        Ok(Some(bslot))
    }

    /// The sequence in a slot (other than `s`, not entry `id`) that swap_in moves out: the least recently used
    fn outgoing(&self, s: u32, id: u64) -> Option<usize> {
        self.lru(|e| e.id != id && e.movable() && matches!(e.at, Place::Slot(x, _) if x != s))
    }

    /// Entry `id` (on the host) into a slot: a free one or one an idle sequence leaves; loaded at once when the
    /// device has room, else swapped in as another sequence in a slot moves out (Store::swap_in), others moving to
    /// the host first when that one's memory is not enough
    fn bring_in(&mut self, m: &mut Box<dyn Engine>, id: u64, free: &mut Vec<u32>) -> Result<Bring> {
        let s = match free.pop() {
            Some(s) => s,
            None => match self.park_one(m, None, false)? {
                Some(s) => s,
                None => return Ok(Bring::Wait),
            },
        };
        loop {
            let Some(i) = self.find(id) else { return Ok(Bring::Gone(s)) };
            let Place::Host(img) = &self.entries[i].at else { unreachable!() };
            let out = self.outgoing(s, id).map_or(0, |b| m.slot_bytes(self.entries[b].held.tokens.len()));
            if m.cache_room().is_none_or(|r| r + out >= m.slot_bytes(img.len)) {
                break;
            }
            match self.park_one(m, Some(s), true)? {
                Some(x) => free.push(x),
                None => break,
            }
        }
        let t = Instant::now();
        let Some(i) = self.find(id) else { return Ok(Bring::Gone(s)) };
        let Place::Host(img) = &self.entries[i].at else { unreachable!() };
        if m.cache_room().is_none_or(|r| r >= m.slot_bytes(img.len)) && load_image(m, s, img)? {
            eprintln!(
                "cache: {} tokens from the host into slot {s}: {:.0} MB in {:.2} s",
                img.len,
                img.bytes() as f64 / 1e6,
                t.elapsed().as_secs_f64()
            );
            let Place::Host(img) = std::mem::replace(&mut self.entries[i].at, Place::Slot(s, None)) else {
                unreachable!()
            };
            self.entries[i].at = Place::Slot(s, Some(img));
            return Ok(Bring::In(s));
        }
        // no device memory: another sequence in a slot goes to the host as this one comes, else it waits
        match self.swap_in(m, s, id)? {
            Some(b) => {
                free.push(b);
                Ok(Bring::In(s))
            }
            None => {
                free.push(s);
                Ok(Bring::Wait)
            }
        }
    }

    /// A request that gives way: what its slot held (`tokens`, `img`, computed with the adapter or not) kept as an
    /// entry; the id it comes back by
    pub fn keep_parked(&mut self, tokens: Vec<u32>, adapter: bool, img: Image) -> u64 {
        let used = self.touch();
        let held = Held { tokens, adapter, dirty: false, snaps: Vec::new() };
        let when = Instant::now();
        self.entries.push(Entry { id: used, held, at: Place::Host(img), used, when, pin: 0, parked: true });
        used
    }

    /// The request parked as `id` back into a slot (its shadow with the store while it runs); None: it waits
    pub fn bring_back(&mut self, m: &mut Box<dyn Engine>, id: u64, free: &mut Vec<u32>) -> Result<Option<u32>> {
        let s = match self.bring_in(m, id, free)? {
            Bring::In(s) => s,
            Bring::Wait => return Ok(None),
            Bring::Gone(s) => {
                free.push(s);
                anyhow::bail!("the image of a request that gave way is gone");
            }
        };
        let e = self.entries.swap_remove(self.find(id).unwrap());
        self.reclaim(s);
        if let Place::Slot(_, Some(sh)) = e.at {
            self.running.push((s, sh));
        }
        Ok(Some(s))
    }

    fn find(&self, id: u64) -> Option<usize> {
        self.entries.iter().position(|e| e.id == id)
    }

    /// The cached sequence that serves `prompt` best (the most tokens shared, one in a slot first; computed with the same
    /// model): the position it starts at, and whether it copies the prefix (reuse)
    fn best(&self, prompt: &[u32], adapter: bool) -> Option<(&Entry, usize, bool)> {
        self.entries
            .iter()
            .filter(|e| !e.parked && e.held.adapter == adapter)
            .filter_map(|e| reuse(&e.held, prompt).map(|(at, copy)| (e, at, copy)))
            .max_by_key(|&(e, at, _)| (at, matches!(e.at, Place::Slot(..))))
    }

    /// The request for `prompt`: the sequence it continues (in its slot, or loaded from the host; one computed with
    /// the same model: the adapter or the base), else a fresh slot at 0. None: no slot, or no device memory for the
    /// sequence (the request waits). `running`: the sessions of the running requests (and of those that gave way)
    pub fn take(
        &mut self,
        m: &mut Box<dyn Engine>,
        prompt: &[u32],
        adapter: bool,
        free: &mut Vec<u32>,
        running: usize,
    ) -> Result<Option<Resume>> {
        let Some((e, at, copy)) = self.best(prompt, adapter) else {
            return self.fresh(m, free, running, None);
        };
        let (id, in_slot) = (e.id, matches!(e.at, Place::Slot(..)));
        if copy {
            return self.share(m, free, running, id, at);
        }
        if !in_slot {
            match self.bring_in(m, id, free)? {
                Bring::In(_) => {}
                Bring::Wait => return Ok(None),
                // getting the slot dropped this one (host memory): then a fresh start
                Bring::Gone(s) => {
                    self.reclaim(s);
                    return Ok(Some((s, 0, Vec::new())));
                }
            }
        }
        let mut e = self.entries.swap_remove(self.find(id).unwrap());
        let Place::Slot(slot, shadow) = e.at else { unreachable!() };
        let n = e.held.tokens.len();
        if e.pin > 0 {
            eprintln!("cache: slot {slot}'s pinned prefix goes on as its conversation's next turn (no longer pinned)");
        }
        let Some(at) = still_resumable(&e.held, prompt, at) else {
            m.release(slot)?;
            self.reclaim(slot);
            return Ok(Some((slot, 0, Vec::new())));
        };
        if at < n {
            let state = &e.held.snaps.iter().find(|p| p.0 == at).unwrap().1;
            ensure!(m.load_state(slot, state, at)?, "no device memory for slot {slot}'s state");
            eprintln!("cache: slot {slot} resumes at a saved state ({at} of {n} tokens)");
        } else {
            eprintln!("cache: slot {slot} continues its {at} tokens");
        }
        // the states the new request keeps: those on the prefix it shares, and where its turn begins
        let mut snaps: Vec<(usize, HostBuf)> = e.held.snaps.drain(..).filter(|p| p.0 <= at).collect();
        if at == n && at >= SNAP_FROM {
            settle(m, slot, &e.held.tokens, e.held.adapter, &mut e.held.dirty)?;
            self.room_for_state(m.image_bytes(0));
            snaps.push((at, m.save_state(slot)?));
        }
        keep_snaps(&mut snaps);
        self.reclaim(slot);
        if let Some(sh) = shadow.map(|s| s.below(at)) {
            self.running.push((slot, sh));
        }
        Ok(Some((slot, at, snaps)))
    }

    /// A new session in a fresh slot at 0 (beyond `max` it replaces the least recently used other than `spare`; none
    /// cached: None, it waits)
    fn fresh(
        &mut self,
        m: &mut Box<dyn Engine>,
        free: &mut Vec<u32>,
        running: usize,
        spare: Option<u64>,
    ) -> Result<Option<Resume>> {
        while self.entries.len() + running >= self.max {
            // the least recently used idle sequence; with none, a pinned prefix (other than the one shared): a request
            // must not wait for ever when pinned prefixes hold every other slot (fixed slots: two, homie's pins)
            let i = match self.lru(|e| !e.parked && e.movable() && Some(e.id) != spare) {
                Some(i) => i,
                None => {
                    let Some(i) = self.lru(|e| !e.parked && Some(e.id) != spare) else { return Ok(None) };
                    eprintln!(
                        "cache: a pinned prefix ({} tokens) gives way to a new session (every slot held)",
                        self.entries[i].held.tokens.len()
                    );
                    i
                }
            };
            if let Place::Slot(s, _) = self.entries.swap_remove(i).at {
                m.release(s)?;
                free.push(s);
            }
        }
        // a free slot, else that of the least recently used sequence (moved to the host)
        let slot = match free.pop() {
            Some(s) => Some(s),
            None => self.park_one(m, None, true)?,
        };
        Ok(slot.map(|s| {
            self.reclaim(s);
            (s, 0, Vec::new())
        }))
    }

    /// A new session that shares the first `at` tokens of entry `id`: a fresh slot with a copy of their KV cache and
    /// the state saved at `at`; the entry stays cached. Without device memory for the copy: a fresh start at 0.
    fn share(
        &mut self,
        m: &mut Box<dyn Engine>,
        free: &mut Vec<u32>,
        running: usize,
        id: u64,
        at: usize,
    ) -> Result<Option<Resume>> {
        let t = Instant::now();
        let Some((s, ..)) = self.fresh(m, free, running, Some(id))? else { return Ok(None) };
        // device room for the copy: idle sequences other than the source to the host first (with the headroom kept,
        // there is room already)
        while let Some(i) = self.find(id)
            && m.cache_room().is_some_and(|r| r < m.slot_bytes(at))
        {
            let src = match self.entries[i].at {
                Place::Slot(x, _) => Some(x),
                Place::Host(_) => None,
            };
            match self.park_one(m, src, false)? {
                Some(x) => free.push(x),
                None => break,
            }
        }
        // getting the slot may have moved the entry to the host, or dropped it
        let Some(i) = self.find(id) else { return Ok(Some((s, 0, Vec::new()))) };
        let used = self.touch();
        let e = &mut self.entries[i];
        (e.used, e.when) = (used, Instant::now());
        let pinned = if e.pin > 0 { "pinned prefix" } else { "cached session" };
        // (a copy the host memory has no room for: none, as if trimmed)
        let snaps: Vec<(usize, HostBuf)> =
            e.held.snaps.iter().filter(|p| p.0 <= at).filter_map(|p| Some((p.0, p.1.try_clone().ok()?))).collect();
        // and making room may have trimmed the state
        let Some((_, state)) = snaps.iter().find(|p| p.0 == at) else { return Ok(Some((s, 0, Vec::new()))) };
        let copied = match &e.at {
            Place::Slot(src, _) => {
                let mut ok = true;
                let mut from = 0;
                while ok && from < at {
                    let to = (from + CHUNK).min(at);
                    let kv = m.save_kv(*src, from, to)?;
                    ok = m.load_kv(s, from, to, &kv)?;
                    from = to;
                }
                ok
            }
            // the chunks that hold [0, at): positions past `at` in the last one are written anew from there on
            Place::Host(img) => {
                let mut ok = true;
                for (a, b, d) in img.chunks.iter().filter(|c| c.0 < at) {
                    ok = ok && m.load_kv(s, *a, *b, d)?;
                }
                ok
            }
        };
        if !(copied && m.load_state(s, state, at)?) {
            m.release(s)?;
            eprintln!("cache: no device memory to share {at} tokens with a cached session: read again");
            return Ok(Some((s, 0, Vec::new())));
        }
        eprintln!(
            "cache: slot {s} shares the first {at} tokens of a {pinned} (copied in {:.2} s)",
            t.elapsed().as_secs_f64()
        );
        Ok(Some((s, at, snaps)))
    }

    /// Whether the cache holds sessions that may come due for Store::tidy (the idle server wakes up for them)
    pub fn has_idle(&self) -> bool {
        self.entries.iter().any(|e| e.movable() && !e.parked)
    }

    /// One unit of background work at `now`, between steps or while the server is idle: sessions on the host idle for
    /// Life::idle_drop dropped; then a session in a slot moved to the host a chunk at a time (a running request waits
    /// for one chunk's copy at most): the least recently used idle for Life::idle_park, else, while the device has
    /// less than Life::headroom free, the least recently used. The most recently used idle session only gets its
    /// whole chunks copied ahead for the headroom (a lone client's next turn finds it in its slot; moving it later
    /// copies only the rest). Pinned prefixes and the running requests are never touched; host memory is never made
    /// for this (nothing is dropped to make room).
    pub fn tidy(&mut self, m: &mut Box<dyn Engine>, now: Instant) -> Result<Tidied> {
        let dropped = self.expire(now);
        let Some((i, why, release)) = self.due(m.as_ref(), now) else {
            return Ok(if dropped { Tidied::Worked } else { Tidied::Nothing });
        };
        Ok(match self.park_step(m, i, why, release)? {
            Tidied::Nothing if dropped => Tidied::Worked,
            t => t,
        })
    }

    /// Drop the sessions on the host not used for Life::idle_drop (not parked requests); whether any went
    fn expire(&mut self, now: Instant) -> bool {
        let old = |e: &Entry| {
            e.movable()
                && !e.parked
                && matches!(e.at, Place::Host(_))
                && now.duration_since(e.when) >= self.life.idle_drop
        };
        let mut any = false;
        while let Some(i) = self.entries.iter().position(old) {
            let e = self.entries.swap_remove(i);
            eprintln!(
                "cache: a session of {} tokens dropped from the host (expiry: idle {} s, --idle-drop)",
                e.held.tokens.len(),
                now.duration_since(e.when).as_secs()
            );
            any = true;
        }
        any
    }

    /// The session in a slot Store::tidy moves now, why, and whether it leaves its slot (else its whole chunks only)
    fn due(&self, m: &dyn Engine, now: Instant) -> Option<(usize, &'static str, bool)> {
        let idle = |e: &Entry| e.idle_in_slot() && now.duration_since(e.when) >= self.life.idle_park;
        if let Some(i) = self.lru(idle) {
            return Some((i, "idle", true));
        }
        if !m.cache_room().is_some_and(|r| r < self.life.headroom) {
            return None;
        }
        let i = self.lru(Entry::idle_in_slot)?;
        let last = self.entries.iter().enumerate().filter(|(_, e)| e.idle_in_slot()).max_by_key(|(_, e)| e.used);
        Some((i, "headroom", last.map(|l| l.0) != Some(i)))
    }

    /// Entry `i` (in a slot) a step closer to the host: its next whole chunk not on the host yet into its shadow, else
    /// (`release`) the rest, its slot freed. Nothing when the host has no room for it.
    fn park_step(&mut self, m: &mut Box<dyn Engine>, i: usize, why: &str, release: bool) -> Result<Tidied> {
        let n = self.entries[i].held.tokens.len();
        let Place::Slot(slot, shadow) = &self.entries[i].at else { unreachable!() };
        let slot = *slot;
        let covered =
            shadow.as_ref().map_or(0, |s| s.chunks.iter().filter(|c| c.1 <= n && c.1 - c.0 == CHUNK).count() * CHUNK);
        if covered + CHUNK <= n {
            if self.over_by(0, m.image_bytes(covered + CHUNK) - m.image_bytes(covered)) {
                return Ok(Tidied::Nothing);
            }
            let kv = m.save_kv(slot, covered, covered + CHUNK)?;
            let Place::Slot(_, shadow) = &mut self.entries[i].at else { unreachable!() };
            let sh = shadow.get_or_insert_with(|| Image { len: 0, chunks: Vec::new(), state: HostBuf::default() });
            sh.chunks.retain(|c| c.1 <= covered && c.1 - c.0 == CHUNK);
            sh.chunks.push((covered, covered + CHUNK, kv));
            sh.len = covered + CHUNK;
            return Ok(Tidied::Worked);
        }
        if !release || self.over_by(0, m.image_bytes(n) - m.image_bytes(covered)) {
            return Ok(Tidied::Nothing);
        }
        Ok(match self.park(m, i, false, &format!(" ({why})"))? {
            Some(s) => Tidied::Freed(s),
            None => Tidied::Nothing,
        })
    }

    /// The slot holding the sequence `prompt` (for the adapter or the base model) would continue, if one does
    pub fn slot_for(&self, prompt: &[u32], adapter: bool) -> Option<u32> {
        match self.best(prompt, adapter)?.0.at {
            Place::Slot(s, _) => Some(s),
            Place::Host(_) => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn held(tokens: &[u32], pe: Option<usize>) -> Held {
        Held {
            tokens: tokens.to_vec(),
            adapter: false,
            dirty: false,
            snaps: pe.map(|p| (p, HostBuf::default())).into_iter().collect(),
        }
    }

    #[test]
    fn continues_at_the_end_or_a_saved_state() {
        let h = held(&[1, 2, 3, 4, 5, 6], Some(3));
        assert_eq!(resume_at(&h, &[1, 2, 3, 4, 5, 6, 7, 8]), Some(6)); // the next turn
        assert_eq!(resume_at(&h, &[1, 2, 3, 9, 9]), Some(3)); // the last reply regenerated or edited
        assert_eq!(resume_at(&h, &[1, 2, 3]), None); // nothing left to read: the last token's logits are not kept
        assert_eq!(resume_at(&h, &[1, 2, 9]), None); // the prompt itself changed
        assert_eq!(resume_at(&h, &[1, 2, 3, 4, 5, 6]), Some(3)); // the same as held: back to the saved state
        assert_eq!(resume_at(&held(&[1, 2], None), &[1, 3]), None);
        let h = Held {
            tokens: vec![1, 2, 3, 4, 5, 6],
            adapter: false,
            dirty: false,
            snaps: vec![(2, HostBuf::default()), (4, HostBuf::default())],
        };
        assert_eq!(resume_at(&h, &[1, 2, 3, 4, 9]), Some(4)); // the latest state on the shared prefix
        assert_eq!(resume_at(&h, &[1, 2, 3, 9]), Some(2));
        assert_eq!(resume_at(&h, &[1, 2, 3, 4]), Some(2)); // a state must leave a token to read
    }

    #[test]
    fn a_trimmed_saved_state_falls_back() {
        let snaps = |at: &[usize]| at.iter().map(|&p| (p, HostBuf::default())).collect::<Vec<_>>();
        let h = |at: &[usize]| Held { tokens: (1..=10).collect(), adapter: false, dirty: false, snaps: snaps(at) };
        let edited = [1, 2, 3, 4, 5, 6, 7, 99];
        assert_eq!(still_resumable(&h(&[3, 7]), &edited, 7), Some(7)); // still there
        assert_eq!(still_resumable(&h(&[3]), &edited, 7), Some(3)); // trimmed: the one before it
        assert_eq!(still_resumable(&h(&[]), &edited, 7), None); // none left: it starts over
        assert_eq!(still_resumable(&h(&[]), &(1..=12).collect::<Vec<_>>(), 10), Some(10)); // the end needs no state
    }

    #[test]
    fn takes_over_its_own_turns_and_copies_shared_beginnings() {
        // states where the first message ends (3) and where the last turn begins (7)
        let snaps = vec![(3, HostBuf::default()), (7, HostBuf::default())];
        let h = Held { tokens: (1..=10).collect(), adapter: false, dirty: false, snaps };
        assert_eq!(reuse(&h, &(1..=12).collect::<Vec<_>>()), Some((10, false))); // the next turn
        assert_eq!(reuse(&h, &[1, 2, 3, 4, 5, 6, 7, 99]), Some((7, false))); // the last turn edited
        assert_eq!(reuse(&h, &[1, 2, 3, 50, 51]), Some((3, true))); // another conversation, same system prompt
        assert_eq!(reuse(&h, &[1, 2, 50]), None);
        let mut snaps: Vec<(usize, HostBuf)> = (1..=5).map(|p| (p, HostBuf::default())).collect();
        keep_snaps(&mut snaps);
        assert_eq!(snaps.iter().map(|p| p.0).collect::<Vec<_>>(), vec![1, 4, 5]); // the first one stays
    }

    #[test]
    fn shadows_keep_whole_chunks_below_the_resume_point() {
        let c = |a: usize, b: usize| (a, b, HostBuf::vec(4));
        let img = |n| Image { len: n, chunks: vec![c(0, 8192), c(8192, 16384), c(16384, n)], state: HostBuf::vec(1) };
        let s = img(20000).below(17000);
        assert_eq!((s.len, s.chunks.len(), s.state.len()), (16384, 2, 0));
        assert_eq!(img(20000).below(9000).len, 8192);
        assert_eq!(img(20000).below(100).len, 0);
    }

    /// A store over a pinned pool of `blocks` (in an ordinary allocation) and what its entries hold, in blocks: (slot,
    /// shadow) or the host's image, saved states, parked
    fn pooled(blocks: usize, entries: &[(Option<u32>, usize, &[usize], bool)]) -> (Store, Arc<Pool>) {
        let p = Pool::heap(blocks);
        let buf = |b: usize| HostBuf::alloc_in(&p, b * BLOCK).unwrap();
        let mut st = Store {
            entries: Vec::new(),
            tick: 0,
            host: Room::Pool(p.clone()),
            running: Vec::new(),
            max: 16,
            life: life(0),
        };
        for &(slot, img, snaps, parked) in entries {
            let image = Image { len: CHUNK, chunks: vec![(0, CHUNK, buf(img))], state: HostBuf::default() };
            let at = match slot {
                Some(s) => Place::Slot(s, Some(image)),
                None => Place::Host(image),
            };
            let held = Held {
                tokens: vec![1; CHUNK],
                adapter: false,
                dirty: false,
                snaps: snaps.iter().enumerate().map(|(i, &b)| (i + 1, buf(b))).collect(),
            };
            let used = st.touch();
            st.entries.push(Entry { id: used, held, at, used, when: Instant::now(), pin: 0, parked });
        }
        (st, p)
    }

    #[test]
    fn a_full_pool_drops_shadows_then_saved_states_then_the_least_recently_used() {
        // A on the host (30 blocks), B in slot 0 with a shadow of 10 and two states of 5, C on the host (20): 30 free
        let (mut st, p) = pooled(100, &[(None, 30, &[], false), (Some(0), 10, &[5, 5], false), (None, 20, &[], false)]);
        let free = |p: &Pool| p.free_bytes() / BLOCK;
        assert_eq!(free(&p), 30);
        st.trim(); // nothing to do: the pool cannot be over
        assert_eq!((free(&p), st.entries.len()), (30, 3));
        // one block (and the slack): B's shadow, then its later state
        assert!(st.make_room(BLOCK, None));
        assert_eq!(free(&p), 45);
        assert!(matches!(st.entries[1].at, Place::Slot(0, None)) && st.entries[1].held.snaps.len() == 1);
        assert_eq!(st.entries[1].held.snaps[0].0, 1); // the first state stays longest
        // 30 blocks: B's last state, then A (the least recently used on the host); C stays
        assert!(st.make_room(30 * BLOCK, None));
        assert_eq!(free(&p), 80);
        assert_eq!(st.entries.iter().map(|e| e.id).collect::<Vec<_>>(), vec![3, 2]);
        // more than there is: C spared, nothing else to drop
        assert!(!st.make_room(90 * BLOCK, Some(3)));
        assert_eq!(st.entries.len(), 2);
    }

    #[test]
    fn a_parked_request_and_running_shadows_in_the_pool() {
        // a parked image (40 blocks) is never dropped; a running request's shadow (10) goes first: 50 free
        let (mut st, p) = pooled(120, &[(None, 40, &[], true), (None, 20, &[], false)]);
        let chunk = (0, CHUNK, HostBuf::alloc_in(&p, 10 * BLOCK).unwrap());
        st.running.push((3, Image { len: CHUNK, chunks: vec![chunk], state: HostBuf::default() }));
        let free = |p: &Pool| p.free_bytes() / BLOCK;
        assert!(st.make_room(5 * BLOCK, None) && st.running.len() == 1); // 5 + 40 fit in 50
        assert!(st.make_room(15 * BLOCK, None)); // 55: the shadow goes
        assert_eq!((st.running.len(), st.entries.len(), free(&p)), (0, 2, 60));
        assert!(st.make_room(30 * BLOCK, None)); // 70: the image that is not parked goes
        assert_eq!((st.entries.len(), free(&p)), (1, 80));
        assert!(!st.make_room(50 * BLOCK, None)); // the parked one stays
        assert!(st.entries[0].parked);
    }

    #[test]
    fn a_saved_state_makes_room_in_the_pool_only() {
        let (mut st, p) = pooled(60, &[(None, 30, &[], false)]);
        st.room_for_state(BLOCK); // 30 free < 1 + 40: the image goes
        assert_eq!((st.entries.len(), p.free_bytes() / BLOCK), (0, 60));
        let mut b =
            Store { entries: Vec::new(), tick: 0, host: Room::Budget(0), running: Vec::new(), max: 1, life: life(0) };
        b.room_for_state(BLOCK); // a budget is kept afterwards (trim)
    }

    /// An engine that saves slots on the CPU: an image of `len` positions is `len` bytes and a state of 8; a slot
    /// holding `len` maps `len` device bytes and 8; `room` device bytes in all
    struct Fake {
        room: usize,
        held: Vec<usize>,
        saved: Vec<(u32, usize, usize)>,
    }

    impl Engine for Fake {
        fn slots(&self) -> usize {
            self.held.len()
        }
        fn max_ctx(&self) -> usize {
            1 << 20
        }
        fn max_tok(&self) -> usize {
            64
        }
        fn max_out(&self) -> usize {
            64
        }
        fn spec_tok(&self) -> usize {
            1
        }
        fn vocab(&self) -> usize {
            32
        }
        fn step(&mut self, _: &[Tok], _: &[usize], _: Option<&[Vec<u32>]>) -> Result<()> {
            Ok(())
        }
        fn logits(&self) -> Result<Vec<f32>> {
            Ok(Vec::new())
        }
        fn logits_row(&self, _: usize) -> Result<Vec<f32>> {
            Ok(Vec::new())
        }
        fn argmax(&self) -> Result<Vec<u32>> {
            Ok(Vec::new())
        }
        fn sample(&mut self, _: &[[f32; 8]]) -> Result<Vec<(u32, bool)>> {
            Ok(Vec::new())
        }
        fn sync(&self) -> Result<()> {
            Ok(())
        }
        fn can_save(&self) -> bool {
            true
        }
        fn cache_room(&self) -> Option<usize> {
            Some(self.room - self.held.iter().filter(|&&n| n > 0).map(|&n| self.slot_bytes(n)).sum::<usize>())
        }
        fn save_state(&mut self, _: u32) -> Result<HostBuf> {
            Ok(HostBuf::vec(8))
        }
        fn save_kv(&mut self, slot: u32, from: usize, to: usize) -> Result<HostBuf> {
            self.saved.push((slot, from, to));
            Ok(HostBuf::vec(to - from))
        }
        fn image_bytes(&self, len: usize) -> usize {
            len + 8
        }
        fn release(&mut self, slot: u32) -> Result<()> {
            self.held[slot as usize] = 0;
            Ok(())
        }
    }

    /// A store of `fake`'s sessions in slots (tokens, idle seconds, pinned), with plenty of pageable host memory
    fn idle_store(fake: &mut Fake, life: Life, slots: &[(usize, u64, bool)]) -> (Store, Instant) {
        let now = Instant::now() + Duration::from_secs(1 << 20);
        let mut st =
            Store { entries: Vec::new(), tick: 0, host: Room::Budget(1 << 40), running: Vec::new(), max: 16, life };
        for (k, &(n, idle, pin)) in slots.iter().enumerate() {
            fake.held[k] = n;
            let snaps = vec![(n / 2, HostBuf::vec(8))];
            st.put(k as u32, Held { tokens: vec![k as u32; n], adapter: false, dirty: false, snaps }, pin.then_some(1));
            st.entries.last_mut().unwrap().when = now - Duration::from_secs(idle);
        }
        (st, now)
    }

    fn life(headroom: usize) -> Life {
        let s = Duration::from_secs;
        Life { headroom, idle_park: s(300), idle_drop: s(14400), pin_mem: 1 << 30 }
    }

    fn slot_of(st: &Store, k: u32) -> Option<&Entry> {
        st.entries.iter().find(|e| e.held.tokens.first() == Some(&k))
    }

    /// Store::tidy until it has nothing to do; the units done
    fn tidy_all(st: &mut Store, m: &mut Box<dyn Engine>, now: Instant) -> Vec<Tidied> {
        std::iter::from_fn(|| Some(st.tidy(m, now).unwrap()).filter(|t| *t != Tidied::Nothing)).collect()
    }

    #[test]
    fn idle_sessions_go_to_the_host_chunk_by_chunk_pinned_ones_stay() {
        let mut fake = Fake { room: 1 << 30, held: vec![0; 4], saved: Vec::new() };
        // 0: idle 10 min, 2.5 chunks; 1: idle 10 min but pinned; 2: used a minute ago
        let (mut st, now) =
            idle_store(&mut fake, life(0), &[(2 * CHUNK + 100, 600, false), (100, 600, true), (CHUNK, 60, false)]);
        let mut m: Box<dyn Engine> = Box::new(fake);
        let done = tidy_all(&mut st, &mut m, now);
        // two whole chunks ahead (each a unit), then the rest: the slot is free
        assert_eq!(done, vec![Tidied::Worked, Tidied::Worked, Tidied::Freed(0)]);
        assert!(matches!(slot_of(&st, 0).unwrap().at, Place::Host(ref img) if img.len == 2 * CHUNK + 100));
        assert!(matches!(slot_of(&st, 1).unwrap().at, Place::Slot(1, _))); // pinned
        assert!(matches!(slot_of(&st, 2).unwrap().at, Place::Slot(2, _))); // not idle long enough
        // the whole chunks went once: the last park copied only the rest (positions 16,384..16,484)
        assert!(st.tidy(&mut m, now + Duration::from_secs(250)).unwrap() == Tidied::Worked); // 2 is due now
    }

    #[test]
    fn below_the_headroom_the_least_recently_used_go_and_the_last_one_copies_ahead() {
        // 3 sessions of 1.5 chunks; room for 4 of them: 1.5 free, the headroom asks for 2
        let n = CHUNK + CHUNK / 2;
        let mut fake = Fake { room: 4 * (n + 8), held: vec![0; 4], saved: Vec::new() };
        let (mut st, now) = idle_store(&mut fake, life(2 * (n + 8)), &[(n, 30, false), (n, 20, false), (n, 10, false)]);
        let mut m: Box<dyn Engine> = Box::new(fake);
        let done = tidy_all(&mut st, &mut m, now);
        // the least recently used (slot 0) goes: a chunk ahead, then the rest; then 2 are free and nothing is due
        assert_eq!(done, vec![Tidied::Worked, Tidied::Freed(0)]);
        assert!(matches!(slot_of(&st, 0).unwrap().at, Place::Host(_)));
        assert!(
            matches!(slot_of(&st, 1).unwrap().at, Place::Slot(..))
                && matches!(slot_of(&st, 2).unwrap().at, Place::Slot(..))
        );
        // a larger headroom: slot 1 goes too; slot 2, the last one used, only copies its whole chunk ahead
        st.life.headroom = 4 * (n + 8);
        let done = tidy_all(&mut st, &mut m, now);
        assert_eq!(done, vec![Tidied::Worked, Tidied::Freed(1), Tidied::Worked]);
        assert!(matches!(slot_of(&st, 2).unwrap().at, Place::Slot(2, Some(ref sh)) if sh.len == CHUNK));
        assert_eq!(tidy_all(&mut st, &mut m, now), vec![]); // nothing more to copy ahead
    }

    #[test]
    fn host_sessions_expire_parked_requests_stay() {
        let mut fake = Fake { room: 1 << 30, held: vec![0; 4], saved: Vec::new() };
        let (mut st, now) = idle_store(&mut fake, life(0), &[(100, 0, false)]);
        let img = || Image { len: 100, chunks: vec![(0, 100, HostBuf::vec(100))], state: HostBuf::vec(8) };
        let parked = st.keep_parked(vec![7; 100], false, img());
        let used = st.touch();
        let held = Held { tokens: vec![9; 100], adapter: false, dirty: false, snaps: Vec::new() };
        st.entries.push(Entry { id: used, held, at: Place::Host(img()), used, when: now, pin: 0, parked: false });
        for e in st.entries.iter_mut().filter(|e| matches!(e.at, Place::Host(_))) {
            e.when = now - Duration::from_secs(5 * 3600);
        }
        let mut m: Box<dyn Engine> = Box::new(fake);
        assert_eq!(st.tidy(&mut m, now).unwrap(), Tidied::Worked);
        // the idle host session went; the request that gave way and the session in its slot stay
        assert_eq!(st.entries.len(), 2);
        assert!(st.find(parked).is_some() && slot_of(&st, 0).is_some());
    }

    #[test]
    fn pinned_prefixes_are_never_moved_and_capped() {
        let mut fake = Fake { room: 1 << 30, held: vec![0; 4], saved: Vec::new() };
        let (mut st, _) = idle_store(&mut fake, life(0), &[(4000, 0, true), (3000, 0, false)]);
        let mut m: Box<dyn Engine> = Box::new(fake);
        assert!(slot_of(&st, 0).unwrap().pin > 0);
        // park_one takes the other one, then has none left
        assert_eq!(st.park_one(&mut m, None, true).unwrap(), Some(1));
        assert_eq!(st.park_one(&mut m, None, true).unwrap(), None);
        assert!(st.outgoing(3, 999).is_none()); // nor does swap_in move it
        // make_room drops the other's states and image, never the pinned one's
        let mut tight = Store { host: Room::Budget(0), ..st };
        tight.trim();
        assert_eq!(tight.entries.len(), 1);
        assert_eq!(slot_of(&tight, 0).unwrap().held.snaps.len(), 1);
        // a second pin of the same prefix is not pinned; a third over --pin-mem unpins the least recently used
        tight.life.pin_mem = 1;
        let snaps = vec![(2000, HostBuf::vec(8))];
        tight.put(2, Held { tokens: vec![0; 4100], adapter: false, dirty: false, snaps }, Some(1));
        assert_eq!(tight.entries.iter().filter(|e| e.pin > 0).count(), 1);
        let snaps = vec![(100, HostBuf::vec(8))];
        tight.put(3, Held { tokens: vec![5; 200], adapter: false, dirty: false, snaps }, Some(1));
        let pinned: Vec<u32> = tight.entries.iter().filter(|e| e.pin > 0).map(|e| e.held.tokens[0]).collect();
        assert_eq!(pinned, vec![5]);
        // with few slots the pinned prefixes keep at most half of them: of two, the later one
        let mut fake = Fake { room: 1 << 30, held: vec![0; 2], saved: Vec::new() };
        let (mut few, _) = idle_store(&mut fake, life(0), &[]);
        few.max = 2;
        for k in [7, 8] {
            let snaps = vec![(100, HostBuf::vec(8))];
            few.put(k - 7, Held { tokens: vec![k; 200], adapter: false, dirty: false, snaps }, Some(1));
        }
        let pinned: Vec<u32> = few.entries.iter().filter(|e| e.pin > 0).map(|e| e.held.tokens[0]).collect();
        assert_eq!(pinned, vec![8]);
    }

    #[test]
    fn a_new_session_does_not_wait_for_pinned_prefixes() {
        // two slots, both holding pinned prefixes; a new session sharing the first takes the second's slot
        let fake = Fake { room: 1 << 30, held: vec![200; 2], saved: Vec::new() };
        let mut m: Box<dyn Engine> = Box::new(fake);
        let mut f2 = Fake { room: 1 << 30, held: vec![0; 2], saved: Vec::new() };
        let (mut st, _) = idle_store(&mut f2, life(0), &[]);
        st.max = 2;
        for k in 0..2u32 {
            let snaps = vec![(100, HostBuf::vec(8))];
            st.put(k, Held { tokens: vec![k; 200], adapter: false, dirty: false, snaps }, Some(1));
        }
        for e in st.entries.iter_mut() {
            e.pin = 1;
        }
        let spare = st.entries.iter().find(|e| e.held.tokens[0] == 0).map(|e| e.id);
        let got = st.fresh(&mut m, &mut Vec::new(), 0, spare).unwrap();
        assert_eq!(got.map(|g| g.0), Some(1));
    }
}
