#!/usr/bin/env python3
"""DFlash 2 in numpy (float32), from the drafter's safetensors, against what the engine wrote with
QWENNY_DFLASH_DUMP=<dir>: the context's features and positions of every draft call, the block's embeddings, its
final states, the logits, the candidates and the drafts. Checks the engine's context, block, top-16 and selector.

usage: dflash_ref.py <dflash2 dir> <dump dir> [calls to check, default 40]"""
import json
import struct
import sys

import numpy as np

L, NH, NKV, HD, H, BLOCK, WIN, TOPK, EPS = 5, 16, 2, 128, 2048, 8, 2048, 16, 1e-6


class Weights:
    def __init__(self, path):
        self.f = open(path, "rb")
        n = struct.unpack("<Q", self.f.read(8))[0]
        self.meta, self.base = json.loads(self.f.read(n)), 8 + n

    def __call__(self, name):
        m = self.meta[name]
        a, b = m["data_offsets"]
        self.f.seek(self.base + a)
        u = np.frombuffer(self.f.read(b - a), dtype="<u2").astype(np.uint32) << 16
        return u.view(np.float32).reshape(m["shape"])


def rms(x, w):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS) * w


def rope(x, pos):
    """x [n][heads][HD] at positions pos [n]: NeoX halves over the whole head"""
    inv = (1.0 / (np.float32(1e7) ** (np.arange(HD // 2, dtype=np.float32) / (HD // 2)))).astype(np.float32)
    a = pos.astype(np.float32)[:, None] * inv[None, :]
    c, s = np.cos(a)[:, None, :], np.sin(a)[:, None, :]
    x1, x2 = x[..., : HD // 2], x[..., HD // 2 :]
    return np.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], -1)


def conv(x, coef, base):
    """x [BLOCK][H], coef [BLOCK][2 taps][groups], base [2 taps][H]"""
    k = base[None] + np.repeat(coef, 16, axis=2)
    y = k[:, 0] * x
    y[1:] += k[1:, 1] * x[:-1]
    return y


def main():
    w, dump = Weights(sys.argv[1] + "/model.safetensors"), sys.argv[2]
    limit = int(sys.argv[3]) if len(sys.argv) > 3 else 40
    f32 = lambda name, shape: np.fromfile(f"{dump}/{name}.bin", dtype="<f4").reshape(shape)
    fc = w("fc.weight")
    lay = [{k: w(f"layers.{l}.{k}") for k in (
        "input_layernorm.weight", "post_attention_layernorm.weight", "attention_conv.kernel_projection.weight",
        "attention_conv.base_kernel", "mlp_conv.kernel_projection.weight", "mlp_conv.base_kernel",
        "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.q_norm.weight",
        "self_attn.k_norm.weight", "self_attn.o_proj.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight",
        "mlp.down_proj.weight")} for l in range(L)]
    pre, suc = w("candidate_selector.predecessor_codebook"), w("candidate_selector.successor_codebook")
    sel = w("candidate_selector.hidden_projection.weight")
    ring = {}  # (slot, pos) -> (k [L][NKV][HD], v)
    worst = {"xn": 0.0, "topk": 0, "drafts": 0, "calls": 0}
    for line in open(f"{dump}/calls.jsonl"):
        c = json.loads(line)
        n, i = len(c["pos"]), c["call"]
        if i >= limit:
            break
        if n:
            feat = np.concatenate([f32(f"c{i}_feat{j}", (n, H)) for j in range(L)], 1)
            ctx = rms(feat @ fc.T, w("hidden_norm.weight"))
            pos = np.array(c["pos"])
            for l, d in enumerate(lay):
                k = (ctx @ d["self_attn.k_proj.weight"].T).reshape(n, NKV, HD)
                k = rope(rms(k, d["self_attn.k_norm.weight"]), pos)
                v = (ctx @ d["self_attn.v_proj.weight"].T).reshape(n, NKV, HD)
                for t in range(n):
                    ring.setdefault((c["slot"][t], c["pos"][t]), [None] * L)[l] = (k[t], v[t])
        if not c["seqs"]:
            continue
        nb = len(c["seqs"])
        x0, xn_e = f32(f"c{i}_x0", (nb, BLOCK, H)), f32(f"c{i}_xn", (nb, BLOCK, H))
        lg = f32(f"c{i}_lg", (nb, BLOCK - 1, -1))
        cands = np.array(c["cands"]).reshape(nb, BLOCK - 1, TOPK)
        drafts = np.array(c["drafts"]).reshape(nb, BLOCK - 1)
        for b, (slot, anchor, start, lo) in enumerate(c["seqs"]):
            x, res = x0[b].copy(), 0.0
            bpos = start + np.arange(BLOCK)
            for l, d in enumerate(lay):
                res = x + res
                h = rms(res, d["input_layernorm.weight"])
                coef = (h @ d["attention_conv.kernel_projection.weight"].T).reshape(BLOCK, 2, 2, -1)
                h = conv(h, coef[:, 0], d["attention_conv.base_kernel"][0])
                q = rope(rms((h @ d["self_attn.q_proj.weight"].T).reshape(BLOCK, NH, HD), d["self_attn.q_norm.weight"]), bpos)
                k = rope(rms((h @ d["self_attn.k_proj.weight"].T).reshape(BLOCK, NKV, HD), d["self_attn.k_norm.weight"]), bpos)
                v = (h @ d["self_attn.v_proj.weight"].T).reshape(BLOCK, NKV, HD)
                o = np.zeros((BLOCK, NH, HD), np.float32)
                for j in range(BLOCK):
                    first = max(start + j - WIN + 1, lo, 0)
                    cp = [ring[(slot, p)][l] for p in range(first, start)]
                    keys = np.array([e[0] for e in cp] + list(k[: j + 1])).reshape(-1, NKV, HD)
                    vals = np.array([e[1] for e in cp] + list(v[: j + 1])).reshape(-1, NKV, HD)
                    for hh in range(NH):
                        sc = keys[:, hh // 8] @ q[j, hh] / np.sqrt(HD)
                        p = np.exp(sc - sc.max())
                        o[j, hh] = (p / p.sum()) @ vals[:, hh // 8]
                o = conv(o.reshape(BLOCK, -1) @ d["self_attn.o_proj.weight"].T, coef[:, 1], d["attention_conv.base_kernel"][1])
                res = o + res
                h = rms(res, d["post_attention_layernorm.weight"])
                coef = (h @ d["mlp_conv.kernel_projection.weight"].T).reshape(BLOCK, 2, 2, -1)
                h = conv(h, coef[:, 0], d["mlp_conv.base_kernel"][0])
                g = h @ d["mlp.gate_proj.weight"].T
                a = g / (1 + np.exp(-g)) * (h @ d["mlp.up_proj.weight"].T)
                x = conv(a @ d["mlp.down_proj.weight"].T, coef[:, 1], d["mlp_conv.base_kernel"][1])
            xn = rms(x + res, w("norm.weight"))
            err = np.abs(xn - xn_e[b]).max() / np.abs(xn).max()
            worst["xn"] = max(worst["xn"], float(err))
            # the candidates: the logits' 16 largest, best first; the selector's walk over the engine's candidates
            top = np.argsort(-lg[b], axis=1, kind="stable")[:, :TOPK]
            worst["topk"] += int((top != cands[b]).sum())
            state, prev, path = xn_e[b, 1:] @ sel.T, anchor, []
            for e in range(BLOCK - 1):
                un = lg[b, e, cands[b, e]]
                sc = un + suc[cands[b, e]] @ (pre[prev] * state[e])
                prev = int(cands[b, e, int(np.argmax(sc))])
                path.append(prev)
            worst["drafts"] += int((np.array(path) != drafts[b]).sum())
            worst["calls"] += 1
            print(f"call {i} seq {b}: start {start}, context from {lo}; block states max rel diff {err:.2e}; "
                  f"drafts {drafts[b].tolist()}")
    print(f"dflash_ref: {worst['calls']} blocks, block states max rel diff {worst['xn']:.2e}, "
          f"{worst['topk']} candidates and {worst['drafts']} drafts differ")


if __name__ == "__main__":
    main()
