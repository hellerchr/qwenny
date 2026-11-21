"""Inkling 2 Mini in Transformers, float32, with its NVFP4 / MXFP8 experts kept packed on the GPU (dequantized per
routed expert as Transformers' load-time op does) and attention in blocks of query rows: what make_reference_inkling.py
and dspark_ref.py run. load(model_dir) -> (model, text config)."""
import os
import re
import types

import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoConfig
from transformers.models.inkling2_loop import modeling_inkling2_loop as M

dev = torch.device("cuda")


def load(model_dir):
    cfg = AutoConfig.from_pretrained(model_dir).get_text_config()
    cfg._attn_implementation = "eager"
    with torch.device("meta"):
        model = M.Inkling2LoopForCausalLM(cfg)
    model.eval()

    # ---- checkpoint names -> module names (transformers' conversion_mapping for inkling2_loop_text, in its order)
    RENAMES = [
        (r"controllers\.attn\.", "q_message_gate."),
        (r"controllers\.k\.", "k_message_gate."),
        (r"controllers\.v\.", "v_message_gate."),
        (r"controllers\.mlp\.", "mlp_message_gate."),
        (r"_message_gate\.down_weight", "_message_gate.down_proj.weight"),
        (r"_message_gate\.gain_weight", "_message_gate.message_gate_proj.weight"),
        (r"_message_gate\.forget_weight", "_message_gate.forget_gate_proj.weight"),
        (r"model\.llm\.unembed\.", "lm_head."),
        (r"model\.llm\.", "model."),
        (r"embed\.weight", "embed_tokens.weight"),
        (r"embed_norm\.", "embed_tokens.embed_norm."),
        (r"mlp.gate.bias", "mlp.gate.e_score_correction_bias"),
        (r"\.attn\.", ".self_attn."),
        (r"self_attn\.wq_du", "self_attn.q_proj.linear"),
        (r"self_attn\.wk_dv", "self_attn.k_proj.linear"),
        (r"self_attn\.wv_dv", "self_attn.v_proj.linear"),
        (r"self_attn\.k_sconv\.", "self_attn.k_proj.sconv."),
        (r"self_attn\.v_sconv\.", "self_attn.v_proj.sconv."),
        (r"self_attn\.rel_logits_proj\.", "self_attn.relative_position_bias."),
        (r"self_attn\.wr_du", "self_attn.relative_position_bias.linear"),
        (r"self_attn\.q_l2_clip\.", "self_attn.q_proj.norm."),
        (r"self_attn\.rel_l2_clip\.", "self_attn.relative_position_bias.norm."),
        (r"self_attn\.wo_ud", "self_attn.o_proj.linear"),
        (r"self_attn\.gate_attn", "self_attn.o_proj.gate_proj"),
        (r"self_attn\.attn_sink_proj", "self_attn.sink_proj"),
        (r"attn_sconv\.", "post_attention_convolution."),
        (r"mlp_sconv\.", "post_mlp_convolution."),
        (r"(convolution|sconv)\.weight(?!_)", r"\1.conv1d.weight"),
        (r"(convolution|sconv)\.static_w", r"\1.static_weight"),
        (r"(convolution|sconv)\.weight_proj", r"\1.weight_proj.weight"),
        (r"mlp_norm", "post_attention_layernorm"),
        (r"attn_norm", "input_layernorm"),
        (r"(q|k|v)_input_norm", r"\1_input_layernorm"),
        (r"attn_res\.mlp_queries\.(\d+)", r"layers.\1.mlp_input.query"),
        (r"attn_res\.output_query", "final_input.query"),
    ]


    def rename(key):
        for src, dst in RENAMES:
            key = re.sub(src, dst, key)
        # attn_queries.{i} belongs to layers.{i + 1} (layer 0 has no attention input)
        return re.sub(r"attn_res\.attn_queries\.(\d+)", lambda m: f"layers.{int(m[1]) + 1}.attention_input.query", key)


    EXPERT = re.compile(r"model\.llm\.layers\.(\d+)\.mlp\.experts\.(w13|w2)_weight(_scale|_amax|_outer_scale_denominator)?$")
    WIDE = {"model.embed_tokens.weight", "lm_head.weight"}  # kept bf16 on the GPU, widened where used

    expected = {n: p for n, p in model.named_parameters()} | {n: b for n, b in model.named_buffers()}
    expected = {n: t for n, t in expected.items() if ".mlp.experts." not in n}
    packed = {}  # layer -> {"w13": {...}, "w2": {...}}
    loaded = set()


    def put(name, tensor):
        *path, leaf = name.split(".")
        mod = model.get_submodule(".".join(path))
        want = expected[name]
        assert tuple(tensor.shape) == tuple(want.shape), f"{name}: {tuple(tensor.shape)} vs {tuple(want.shape)}"
        if leaf in mod._parameters:
            mod._parameters[leaf] = torch.nn.Parameter(tensor, requires_grad=False)
        else:
            mod._buffers[leaf] = tensor
        loaded.add(name)


    with safe_open(os.path.join(model_dir, "model-00001-of-00001.safetensors"), "pt", device="cpu") as f:
        queries = {}
        for key in f.keys():
            if key.startswith("model.visual."):
                continue
            if m := EXPERT.match(key):
                layer, which, part = int(m[1]), m[2], m[3] or ""
                packed.setdefault(layer, {}).setdefault(which, {})[part] = f.get_tensor(key).to(dev)
                continue
            if key.startswith("model.llm.middle_cycle_cross_pass"):
                queries[key.rsplit(".", 1)[1]] = f.get_tensor(key)
                continue
            name = rename(key)
            t = f.get_tensor(key)
            if name == "lm_head.weight":
                t = t[: cfg.unpadded_vocab_size]
            # the embedding stays on the CPU (its rows are looked up there): 0.9 GB more room for the activations
            t = t.contiguous() if name == "model.embed_tokens.weight" else t.to(dev).contiguous()
            put(name, t if name in WIDE else t.float())
        # (2 * loop layers, H) [query, mlp] and [key, value] per loop layer -> (loop layers, 4, H) [q, k, v, mlp]
        q = queries["middle_cycle_cross_pass_queries"].unflatten(0, (-1, 2))
        kv = queries["middle_cycle_cross_pass_kv_queries"].unflatten(0, (-1, 2))
        put("model.message_input.query", torch.cat([q[:, :1], kv, q[:, 1:]], dim=1).float().to(dev).contiguous())

    missing = set(expected) - loaded
    assert not missing, f"not in the checkpoint: {sorted(missing)[:10]}"
    assert sorted(packed) == list(range(cfg.num_hidden_layers)), sorted(packed)

    # ---- the embedding and the unembedding: bf16 weights, float32 arithmetic
    emb = model.model.embed_tokens
    emb.forward = types.MethodType(
        lambda self, ids: self.embed_norm(F.embedding(ids.cpu(), self.weight).to(ids.device).float()), emb)


    class WideHead(torch.nn.Module):
        def __init__(self, weight, rows=16384):
            super().__init__()
            self.weight, self.rows = weight, rows

        def forward(self, h):
            h = h.float()
            return torch.cat([h @ self.weight[r : r + self.rows].float().T for r in range(0, self.weight.shape[0], self.rows)], -1)


    model.lm_head = WideHead(model.lm_head.weight)

    # ---- experts: dequantized one at a time, as Inkling2LoopDequantizeExperts does for all of them on load
    E2M1 = torch.tensor((0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0), device=dev)
    BYTE = torch.arange(256, device=dev)
    BYTE_TO_VALUES = torch.stack((E2M1[BYTE & 0xF], E2M1[BYTE >> 4]), dim=-1)


    def dequant(p, e):
        """Expert e of one packed projection as float32 [rows][columns]"""
        weight, scale = p[""][e], p["_scale"][e]
        rows = weight.shape[0]
        block_scale = scale.float()
        if "_amax" in p:  # NVFP4: two E2M1 codes per byte (even element low), an E4M3 scale per 16, a per-expert factor
            factor = p["_amax"].float() / p["_outer_scale_denominator"].float()
            values = BYTE_TO_VALUES[weight.to(torch.uint8).long()].view(*block_scale.shape, 16) * block_scale[..., None]
            values = values * factor[e]
        else:  # MXFP8: E4M3 values, a power-of-two scale 2^(s - 127) per 32
            values = weight.float().view(*block_scale.shape, 32) * torch.exp2(block_scale - 127)[..., None]
        return values.reshape(rows, -1).float()


    def experts_forward(self, hidden_states, top_k_index, top_k_weights):
        p = packed[self.layer]
        final = torch.zeros_like(hidden_states, dtype=torch.float32)
        with torch.no_grad():
            mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
        for e in hit:
            e = int(e[0])
            if e == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(mask[e])
            gu = dequant(p["w13"], e)
            # the checkpoint interleaves gate and up rows (gate even, up odd); Transformers' Interleave(dim=1) makes
            # gate_up_proj [gate; up]
            gate_up = torch.cat([gu[0::2], gu[1::2]])
            cur = self._apply_gate(F.linear(hidden_states[token_idx], gate_up))
            cur = F.linear(cur, dequant(p["w2"], e))
            cur = cur * top_k_weights[token_idx, top_k_pos, None]
            final.index_add_(0, token_idx, cur.to(final.dtype))
        return final.to(hidden_states.dtype)


    # ---- attention in blocks of query rows: eager attention holds [heads][T][T] scores, bias and gather indices at once,
    # which do not fit beside the weights for 2,933 tokens. The same operations row by row (each row's softmax is its own):
    # the relative bias becomes a lazy [heads][q][k] that gathers a block of rows at a time.
    QBLOCK = 256


    class LazyBias:
        def __init__(self, rel_logits, distance, extent):
            self.rel_logits, self.distance, self.extent = rel_logits, distance, extent

        def rows(self, q0, q1):
            d = self.distance[q0:q1]
            rl = self.rel_logits[:, :, q0:q1]
            index = d.clamp(0, self.extent - 1).expand(*rl.shape[:2], -1, -1)
            return rl.gather(-1, index).masked_fill((d < 0) | (d >= self.extent), 0.0)


    def rel_bias_forward(self, hidden_states, relative_distance, position_ids):
        relative_states = self.linear(hidden_states).view(*hidden_states.shape[:-1], self.num_heads, -1)
        relative_states = self.norm(relative_states, position_ids)
        return LazyBias((relative_states @ self.proj).transpose(1, 2), relative_distance, self.rel_extent)


    def eager_blocks(module, query, key, value, attention_mask, scaling, dropout=0.0, position_bias=None, sinks=None, **kw):
        key_states = M.repeat_kv(key, module.num_key_value_groups)
        value_states = M.repeat_kv(value, module.num_key_value_groups)
        out = []
        for q0 in range(0, query.shape[2], QBLOCK):
            q1 = min(query.shape[2], q0 + QBLOCK)
            w = torch.matmul(query[:, :, q0:q1], key_states.transpose(2, 3)) * scaling
            if position_bias is not None:
                w = w + (position_bias.rows(q0, q1) if isinstance(position_bias, LazyBias) else position_bias[:, :, q0:q1])
            if attention_mask is not None:
                w = w + attention_mask[:, :, q0:q1]
            if sinks is not None:
                w = F.softmax(torch.cat([w, sinks[:, :, q0:q1]], dim=-1).float(), dim=-1)[..., :-1].to(query.dtype)
            else:
                w = F.softmax(w, dim=-1, dtype=torch.float32).to(query.dtype)
            out.append(torch.matmul(w, value_states))
        return torch.cat(out, dim=2).transpose(1, 2).contiguous(), None


    M.eager_attention_forward = eager_blocks
    M.Inkling2LoopRelativePositionBias.forward = rel_bias_forward

    for i, layer in enumerate(model.model.layers):
        ex = layer.mlp.experts
        del ex._parameters["gate_up_proj"], ex._parameters["down_proj"]
        ex.layer = i
        ex.forward = types.MethodType(experts_forward, ex)
        print(f"layer {i}: {type(layer).__name__}, experts {'NVFP4' if '_amax' in packed[i]['w13'] else 'MXFP8'}")

    left = [n for n, p in list(model.named_parameters()) + list(model.named_buffers()) if p.device.type == "meta"]
    assert model.model.embed_tokens.weight.device.type == "cpu"
    assert not left, left[:10]
    print(f"GPU: {torch.cuda.memory_allocated() / 2**30:.1f} GiB of weights", flush=True)
    return model, cfg
