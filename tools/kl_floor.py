"""How far Transformers' float32 Inkling 2 Mini moves from its own reference (make_reference_inkling.py) when one thing is
rounded the way a 16-bit engine rounds it: the noise floor of checks.sh's KL limit for Inkling.
Usage: python kl_floor.py <model dir> <fjordhaus dev.jsonl> <reference.safetensors> <mode> [prompts, default 1,2]
Modes: none (the reference again: ~1e-11), kvf16 (K and V of every attention rounded to f16), kv8full / k8full / v8full
(int8 with a scale per 16 dims), qkvf16, lin16 (every dense product's input rounded to f16)."""
import sys, torch, torch.nn.functional as F
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from safetensors.torch import load_file
from transformers import AutoTokenizer
import inkling_model
from refutil import prompts
model_dir, tests, ref, mode = sys.argv[1:5]
only = [int(x) for x in (sys.argv[5] if len(sys.argv) > 5 else "1,2").split(",")]
torch.backends.cuda.matmul.allow_tf32 = False
model, cfg = inkling_model.load(model_dir)
import transformers.models.inkling2_loop.modeling_inkling2_loop as MM
orig = MM.eager_attention_forward
def q8(x):  # per 16 dims int8
    s = x.reshape(*x.shape[:-1], -1, 16)
    mx = s.abs().amax(-1, keepdim=True)
    return (torch.round(s * (127 / mx.clamp_min(1e-30))) * (mx / 127)).reshape(x.shape)
def att(module, query, key, value, *a, **k):
    full = getattr(module, "sliding_window", None) in (None, 0) if not hasattr(module, "is_sliding") else not module.is_sliding
    if mode == "kv8full" and full: key, value = q8(key), q8(value)
    if mode == "k8full" and full: key = q8(key)
    if mode == "v8full" and full: value = q8(value)
    if mode == "kvf16": key, value = key.half().float(), value.half().float()
    if mode == "qkvf16": query, key, value = query.half().float(), key.half().float(), value.half().float()
    return orig(module, query, key, value, *a, **k)
MM.eager_attention_forward = att
if mode == "lin16":
    for m in model.modules():
        if isinstance(m, torch.nn.Linear):
            m.register_forward_pre_hook(lambda m, i: (i[0].half().float(),))
R = load_file(ref)
tok = AutoTokenizer.from_pretrained(model_dir)
for i, msgs in enumerate(prompts(tests)):
    if i not in only: continue
    ids = R[f"ids_{i}"].long()[None].cuda()
    with torch.no_grad():
        o = model.model(input_ids=ids, cache=None, use_cache=True)
        h = o.last_hidden_state[0]
        pos = R[f"pos_{i}"].long()
        lg = model.logit_softcap(model.lm_head(h[pos.cuda()])).float().cpu()
        am = torch.cat([model.logit_softcap(model.lm_head(h[c:c+256])).argmax(-1).cpu() for c in range(0, h.shape[0], 256)])
    rl = R[f"logits_{i}"]; w = rl.shape[1]
    lp, lq = F.log_softmax(rl.double(), -1), F.log_softmax(lg[:, :w].double(), -1)
    kl = (lp.exp() * (lp - lq)).sum(-1)
    agree = (am.int() == R[f"argmax_{i}"]).sum().item()
    print(f"{mode} prompt {i}: argmax {agree}/{ids.shape[1]}, KL mean {kl.mean():.2e} median {kl.median():.2e} max {kl.max():.2e}", flush=True)
