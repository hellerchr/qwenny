"""Reference outputs of Inkling 2 Mini (model_type inkling2_loop) from Transformers in float32, for the engine's checks.
Usage: python make_reference_inkling.py <model dir> <fjordhaus dev.jsonl> <out.safetensors> [--gen=32] [--visits=0,1]
  [--chunk=<tokens>] [--only=<prompts>] [--cut=<tokens>] [--margins] [--gguf=<file>]
Needs Transformers with inkling2_loop (huggingface/transformers PR #51050 until it is released).

Transformers dequantizes the NVFP4 / MXFP8 experts to the model's dtype when it loads the checkpoint: ~100 GB in
float32, which no GPU here holds. This script builds the same Transformers modules and keeps the experts packed on the
GPU instead, dequantizing each expert when a token is routed to it, with the arithmetic of Transformers' load-time op
(Inkling2LoopDequantizeExperts); the other weights are the checkpoint's bf16 / f32 values in float32 (the embedding and
the unembedding stay bf16 and are widened row block by row block; the embedding's table stays on the CPU). Every module computes in float32. Text only: the
vision tower and the DSpark drafter (mtp.safetensors) are not loaded. ~20 GB of the GPU.

--gguf=<file>: the weights of Unsloth's GGUF of the model (Inkling-2-Mini-UD-*.gguf) instead, for checking the engine
on that file: its Q8_0 tensors (attention matrices, embedding, unembedding, the experts of layers 20-23) replace the
checkpoint's, dequantized exactly to float32; the rest of the GGUF is the checkpoint's bits (inkling_model.load).

Per prompt i: ids_i (prompt tokens), pos_i (positions with full logits), logits_i (logits at pos_i), argmax_i (argmax
at every position), gen_i (greedy tokens after the prompt). The prompt is one forward (attention in blocks of 256
query rows, the same operations per row), the greedy decode continues from its cache. For the prompts in --visits also
visit_i ([48][T][H]: the output of each layer visit in order: layers 0-5, then 6-17 three times, then 18-23), emb_i
(the normed embedding, [T][H]) and final_i (the final norm's output, [T][H]).
Prompt 0: a short question; 1: a Fjordhaus ticket (system + user); 2: several tickets (~2,000 tokens)."""
import json

import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from transformers import AutoTokenizer

from inkling_model import load
from refutil import chunked, cli, positions, prompts

args, opts = cli(__doc__)
model_dir, tests, out = args[:3]
n_gen = int(opts.get("gen", 32))
visit_prompts = {int(v) for v in opts.get("visits", "0,1").split(",") if v != ""}
dev = torch.device("cuda")
# --chunk: prompt tokens per forward through the cache (default: the whole prompt in one forward; Transformers' cached
# chunked prefill differs at the sliding window's edge, e.g. 0.19 at position 1023 of prompt 2 with chunks of 512);
# --only: these prompts; --cut: their first N tokens
PROMPT_CHUNK = int(opts.get("chunk", 1 << 30))
only = {int(v) for v in opts["only"].split(",")} if opts.get("only") else None
cut = int(opts["cut"]) if opts.get("cut") else None
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

model, cfg = load(model_dir, gguf=opts.get("gguf"))

# ---- layer visits, in call order
visits, taps = [], {}
for layer in model.model.layers:
    layer.register_forward_hook(lambda m, i, o: visits.append(o[0].float().cpu()) if taps.get("on") else None)
model.model.embed_tokens.register_forward_hook(lambda m, i, o: taps.__setitem__("emb", o[0].float().cpu()))
model.model.norm.register_forward_hook(lambda m, i, o: taps.__setitem__("final", o[0].float().cpu()))

# --margins: print each prompt's smallest routing margins (8th minus 9th key of the top-k) over all visits: an expert
# choice that near a tie flips with the summation order, the source of the engine's small logit differences
MARGINS = []


def router_margin(m, inp, out):
    if taps.get("margins"):
        x = inp[0].float().reshape(-1, m.hidden_dim)
        key = (m.score_fn(F.linear(x, m.weight)) + m.e_score_correction_bias).sort(dim=-1, descending=True).values
        MARGINS.append((key[:, m.top_k - 1] - key[:, m.top_k]).cpu())


for layer in model.model.layers:
    layer.mlp.gate.register_forward_hook(router_margin)
tok = AutoTokenizer.from_pretrained(model_dir)
tensors = {}
for i, msgs in enumerate(prompts(tests)):
    if only is not None and i not in only:
        continue
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)["input_ids"]
    ids = ids[:, :cut].to(dev)
    n = ids.shape[1]
    visits.clear()
    taps["on"] = i in visit_prompts
    taps["margins"] = bool(("margins" in opts))
    with torch.no_grad():
        # the prompt in chunks of PROMPT_CHUNK through Transformers' cache (eager attention holds T x T scores per head:
        # 2,000 tokens at once do not fit beside the weights), then the greedy decode from the same cache
        cache, hidden = None, []
        for c in range(0, n, PROMPT_CHUNK):
            o = model.model(input_ids=ids[:, c:c + PROMPT_CHUNK], cache=cache, use_cache=True)
            cache = o.cache
            hidden.append(o.last_hidden_state[0])
        hidden = torch.cat(hidden)
        taps["on"] = False
        if ("margins" in opts):
            mg = torch.stack(MARGINS)  # [48 visits][T]
            MARGINS.clear()
            taps["margins"] = False
            flat = mg.flatten().sort()
            print("smallest routing margins (visit, position, margin):",
                  [(int(k) // mg.shape[1], int(k) % mg.shape[1], f"{v:.1e}") for v, k in
                   zip(flat.values[:16].tolist(), flat.indices[:16].tolist())], flush=True)
        logits = chunked(lambda h: model.logit_softcap(model.lm_head(h)), hidden)
        gen = [int(logits[-1].argmax())]
        for _ in range(n_gen - 1):
            if gen[-1] == cfg.eos_token_id:
                break
            o = model(input_ids=torch.tensor([[gen[-1]]], device=dev), cache=cache, use_cache=True, logits_to_keep=1)
            cache = o.cache
            gen.append(int(o.logits[0, -1].argmax()))
    pos = positions(n)
    argmax = logits.argmax(-1).int()
    tensors |= {f"ids_{i}": ids[0].int().cpu(), f"pos_{i}": torch.tensor(pos, dtype=torch.int32),
                f"logits_{i}": logits[pos].contiguous(), f"argmax_{i}": argmax,
                f"gen_{i}": torch.tensor(gen, dtype=torch.int32)}
    if i in visit_prompts:
        assert len(visits) == cfg.total_num_hidden_layers, len(visits)
        tensors |= {f"visit_{i}": torch.stack(visits).contiguous(), f"emb_{i}": taps["emb"].contiguous(),
                    f"final_{i}": taps["final"].contiguous()}
    print(f"prompt {i}: {n} tokens, greedy: {tok.decode(gen)!r}", flush=True)
save_file(tensors, out, metadata={"config": json.dumps(cfg.to_dict(), default=str)[:60000]})
print("wrote", out)
