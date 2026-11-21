"""Acceptance of Inkling 2 Mini's DSpark drafter (mtp.safetensors) in plain PyTorch, float32: the drafter's math as
vLLM's Inkling DSpark computes it (by way of its MLX port), fed with the Transformers target's own features, drafting
along the target's greedy continuation of a Fjordhaus prompt. For comparing the engine's drafter (src/cuda/inkling/
dspark.rs) with a reference: how many of each anchor's 7 drafts match what the target continues with.
Usage: python dspark_ref.py <model dir> <fjordhaus dev.jsonl> [--prompt=1] [--gen=160] [--out=<json>]
--out writes {"ids": the whole sequence, "prompt": its prompt length, "drafts": {anchor position: 7 drafts}}."""
import json
import math

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoTokenizer

from inkling_model import dev, load
from refutil import cli, prompts

args, opts = cli(__doc__)
model_dir, tests = args[:2]
pi, n_gen = int(opts.get("prompt", 1)), int(opts.get("gen", 160))
torch.backends.cuda.matmul.allow_tf32 = False
model, cfg = load(model_dir)
tok = AutoTokenizer.from_pretrained(model_dir)
ids = tok.apply_chat_template(prompts(tests)[pi], add_generation_prompt=True, return_tensors="pt",
                              return_dict=True)["input_ids"].to(dev)
n_prompt = ids.shape[1]

with torch.no_grad():
    # the target's greedy continuation
    o = model(input_ids=ids, use_cache=True, logits_to_keep=1)
    cache, gen = o.cache, [int(o.logits[0, -1].argmax())]
    for _ in range(n_gen - 1):
        o = model(input_ids=torch.tensor([[gen[-1]]], device=dev), cache=cache, use_cache=True, logits_to_keep=1)
        cache = o.cache
        gen.append(int(o.logits[0, -1].argmax()))
    del cache, o
    seq = torch.cat([ids[0], torch.tensor(gen, device=dev)])
    T = seq.shape[0]
    # the features of every position: the partial block entering visits 5, 23 and 41, and the final norm's output
    calls, feats = [0], {}

    def pre(m, a, kw):
        v = calls[0]
        calls[0] += 1
        if v in (5, 23, 41):
            feats[v] = (a[0] if a else kw["hidden_states"])[0].float().clone()

    hooks = [layer.register_forward_pre_hook(pre, with_kwargs=True) for layer in model.model.layers]
    fin = model.model(input_ids=seq[None], use_cache=False).last_hidden_state[0].float()
    for h in hooks:
        h.remove()
    assert calls[0] == 48, calls[0]
    feat = torch.stack([feats[5], feats[23], feats[41], fin])  # [4][T][H]
    print(f"{n_prompt} prompt tokens, {T - n_prompt} generated: {tok.decode(gen[:40])!r}", flush=True)

    W = {k: v.to(dev).float() for k, v in load_file(f"{model_dir}/mtp.safetensors").items()}
    lm = model.lm_head.weight  # bf16 [200058][H]
    H, HD, R, THETA, EPS = 2304, 128, 256, 1e6, 1e-6

    def rms(x, w):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w

    def rope(x, pos):  # x [T][heads][128], neox halves
        inv = THETA ** (-torch.arange(0, HD, 2, device=dev, dtype=torch.float64) / HD)
        ang = (pos[:, None].double() * inv[None]).float()
        c, s = ang.cos()[:, None], ang.sin()[:, None]
        x1, x2 = x[..., :HD // 2], x[..., HD // 2:]
        return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], -1)

    alpha = torch.softmax(W["fuse_weight"], -1)  # [4 consumers][4 features]

    def mix(row, norm, positions):
        return rms((alpha[row][:, None, None] * feat[:, positions]).sum(0), norm)

    lin = lambda x, name: x @ W[name].T
    allpos = torch.arange(T, device=dev)
    # every position's context keys and values, per draft layer
    ctx = []
    for L in range(3):
        p = f"layers.{L}.self_attn."
        c = mix(L, W[f"layers.{L}.dflare_norm.weight"], allpos)
        k = rope(rms(lin(c, p + "k_proj_ctx.weight").view(T, 8, HD), W[p + "k_norm_ctx.weight"]), allpos)
        ctx.append((k, lin(c, p + "v_proj_ctx.weight").view(T, 8, HD)))
    wr = W["markov_head.rnn_proj.weight"]
    emb = model.model.embed_tokens
    drafts, accepted = {}, []
    for P in range(n_prompt, T - 8):
        x = torch.cat([emb(seq[P:P + 1][None])[0].float(), W["mask_embed"][None].expand(7, H)])  # [8][H]
        pos = torch.arange(P, P + 8, device=dev)
        for L in range(3):
            p = f"layers.{L}."
            h = rms(x, W[p + "input_layernorm.weight"])
            q = rope(rms(lin(h, p + "self_attn.q_proj.weight").view(8, 24, HD), W[p + "self_attn.q_norm.weight"]), pos)
            k = rope(rms(lin(h, p + "self_attn.k_proj.weight").view(8, 8, HD), W[p + "self_attn.k_norm.weight"]), pos)
            v = lin(h, p + "self_attn.v_proj.weight").view(8, 8, HD)
            lo = max(0, P - 1024) if L != 1 else 0
            K = torch.cat([ctx[L][0][lo:P], k]).repeat_interleave(3, dim=1)  # [keys][24][HD]
            V = torch.cat([ctx[L][1][lo:P], v]).repeat_interleave(3, dim=1)
            a = torch.softmax(torch.einsum("qhd,khd->hqk", q, K) / math.sqrt(HD), -1)
            out = torch.einsum("hqk,khd->qhd", a, V).reshape(8, 24 * HD)
            x = x + lin(out, p + "self_attn.o_proj.weight")
            h2 = rms(x, W[p + "post_attention_layernorm.weight"])
            x = x + lin(F.silu(lin(h2, p + "mlp.gate_proj.weight")) * lin(h2, p + "mlp.up_proj.weight"),
                        p + "mlp.down_proj.weight")
        hfin = rms(x, W["norm.weight"])[1:]  # [7][H]
        base = hfin @ lm.float().T
        f = mix(3, W["markov_head.dflare_norm.weight"], torch.tensor([P - 1], device=dev))[0]
        zhf = torch.cat([hfin, f[None].expand(7, H)], -1) @ wr[:, 2 * R:].T + W["markov_head.rnn_proj.bias"]
        state, prev, d = torch.zeros(R, device=dev), int(seq[P]), []
        for i in range(7):
            z = torch.cat([state, W["markov_head.markov_w1.weight"][prev]]) @ wr[:, :2 * R].T + zhf[i]
            g, cand, out = torch.sigmoid(z[:R]), torch.tanh(z[R:2 * R]), z[2 * R:]
            state = g * state + (1 - g) * cand
            corr = W["markov_head.hidden_out.weight"] @ torch.tanh(out) + W["markov_head.hidden_out.bias"]
            logits = 30 * torch.tanh((base[i] + lm.float() @ corr) / 30)
            prev = int(logits.argmax())
            d.append(prev)
        drafts[P] = d
        acc = 0
        while acc < 7 and d[acc] == int(seq[P + 1 + acc]):
            acc += 1
        accepted.append(acc)

n = len(accepted)
rates = [sum(a > i for a in accepted) / n for i in range(7)]
print(f"{n} anchors: {sum(accepted) / n + 1:.2f} tokens per step (accepted + 1), accepted per draft position "
      f"[{' '.join(f'{r:.2f}' for r in rates)}]")
if opts.get("out"):
    json.dump({"ids": seq.tolist(), "prompt": n_prompt, "drafts": drafts}, open(opts["out"], "w"))
    print("wrote", opts["out"])
