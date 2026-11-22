"""A small GGUF v3 reader (numpy, the file mapped read-only) for the reference scripts: the header, F32 tensors, Q8_0
tensors as their raw scales and codes, NVFP4 blocks in the vendor checkpoint's byte layout. inkling_model.load(...,
gguf=) uses it for Unsloth's Inkling-2-Mini GGUFs.

GGUF stores a tensor's dims fastest-varying first: dims (in, out) is the row-major array [out][in], dims
(in, out, experts) is [expert][out][in]. Block layouts (little endian, ggml-common.h):
  F32   (type 0)   4 bytes a value
  Q8_0  (type 8)   34 bytes for 32 values: an IEEE float16 d, then q[0..31] int8; value[j] = float32(d) * q[j]
  BF16  (type 30)  2 bytes a value
  NVFP4 (type 40)  36 bytes for 64 values: 4 E4M3 scale bytes d[s] (one for each 16 values), then 32 code bytes;
                   value[16 s + j] = E2M1(qs[8 s + j] & 15) * E4M3(d[s]), value[16 s + j + 8] = E2M1(qs[8 s + j] >> 4)
                   * E4M3(d[s]) (j = 0..7), times the per-expert F32 `.scale` beside the tensor"""
import mmap
import struct

import numpy as np

# ggml type id -> (name, values a block, bytes a block)
TYPES = {0: ("F32", 1, 4), 8: ("Q8_0", 32, 34), 30: ("BF16", 1, 2), 40: ("NVFP4", 64, 36)}


class Tensor:
    def __init__(self, name, dims, type_id, offset):
        self.name, self.dims, self.offset = name, tuple(dims), offset
        self.shape = tuple(reversed(dims))  # row-major
        self.type_name, self.block_values, self.block_bytes = TYPES[type_id]
        self.elements = int(np.prod(dims))
        self.nbytes = self.elements // self.block_values * self.block_bytes


class Gguf:
    """meta: every key; tensors: name -> Tensor (offsets absolute); buf: the file's bytes"""
    _FMT = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

    def __init__(self, path):
        self._file = open(path, "rb")
        self.mm = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
        self.buf = np.frombuffer(self.mm, np.uint8)
        self._p = 0
        magic, version, n_tensors, n_kv = self._rd("<4sIQQ")
        assert magic == b"GGUF" and version == 3, (magic, version)
        self.meta = {}
        for _ in range(n_kv):
            key = self._str()
            self.meta[key] = self._value(self._rd("<I")[0])
        infos = []
        for _ in range(n_tensors):
            name = self._str()
            nd, = self._rd("<I")
            dims = self._rd(f"<{nd}Q")
            type_id, offset = self._rd("<IQ")
            infos.append((name, dims, type_id, offset))
        alignment = int(self.meta.get("general.alignment", 32))
        start = -(-self._p // alignment) * alignment
        self.tensors = {n: Tensor(n, d, t, start + o) for n, d, t, o in infos}
        assert all(t.offset + t.nbytes <= len(self.buf) for t in self.tensors.values())

    def _rd(self, fmt):
        v = struct.unpack_from(fmt, self.mm, self._p)
        self._p += struct.calcsize(fmt)
        return v

    def _str(self, decode=True):
        n, = self._rd("<Q")
        b = self.mm[self._p:self._p + n]
        self._p += n
        return b.decode("utf-8") if decode else b

    def _value(self, t):
        if t == 8:
            return self._str()
        if t == 9:
            et, n = self._rd("<IQ")
            if et == 8:  # token strings need not be valid UTF-8: kept as bytes
                return [self._str(False) for _ in range(n)]
            return list(self._rd(f"<{n}{self._FMT[et]}"))
        return self._rd("<" + self._FMT[t])[0]

    def raw(self, name, first_block=0, n_blocks=None):
        """the tensor's bytes (a read-only view), or its blocks [first_block, first_block + n_blocks)"""
        t = self.tensors[name]
        a = t.offset + first_block * t.block_bytes
        b = t.offset + t.nbytes if n_blocks is None else a + n_blocks * t.block_bytes
        assert t.offset <= a <= b <= t.offset + t.nbytes, (name, first_block, n_blocks)
        return self.buf[a:b]

    def f32(self, name):
        t = self.tensors[name]
        assert t.type_name == "F32", name
        return self.raw(name).view("<f4").reshape(t.shape)

    def q8_raw(self, name, row0=0, n_rows=None):
        """rows [row0, row0 + n_rows) of a Q8_0 tensor seen as [rows][cols] (an expert tensor's rows of all experts
        in sequence): (d float16 [n_rows][cols / 32], q int8 [n_rows][cols / 32][32]), copies"""
        t = self.tensors[name]
        assert t.type_name == "Q8_0", name
        nb = t.dims[0] // 32
        n_rows = t.elements // t.dims[0] - row0 if n_rows is None else n_rows
        blk = self.raw(name, row0 * nb, n_rows * nb).reshape(n_rows, nb, 34)
        return blk[:, :, :2].copy().view("<f2")[:, :, 0], blk[:, :, 2:].view(np.int8).copy()

    def nvfp4_vendor(self, name, row0, n_rows):
        """rows of an NVFP4 tensor in the vendor checkpoint's bytes: (codes uint8 [n_rows][cols / 2], value 2 i in
        the low nibble of byte i; scales uint8 [n_rows][cols / 16], one E4M3 byte for each 16 values)"""
        t = self.tensors[name]
        assert t.type_name == "NVFP4", name
        nb = t.dims[0] // 64
        blocks = self.raw(name, row0 * nb, n_rows * nb).reshape(n_rows, nb, 36)
        qs = blocks[:, :, 4:].reshape(n_rows, nb, 4, 8)
        nibbles = np.concatenate([qs & 15, qs >> 4], axis=-1).reshape(n_rows, nb * 64)  # in value order
        return nibbles[:, 0::2] | (nibbles[:, 1::2] << 4), blocks[:, :, :4].reshape(n_rows, -1).copy()


def interleave(x):
    """[gate rows; up rows] (GGUF's ffn_gate_up_exps) -> gate and up rows interleaved, gate even (the vendor's w13)"""
    f = x.shape[0] // 2
    return np.stack([x[:f], x[f:]], axis=1).reshape(x.shape)
