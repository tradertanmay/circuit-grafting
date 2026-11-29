"""Zero-gradient deterministic ALU grafting compiler for IBM Granite 4.2 3B (Regimes 0, I, and II; FP32 & native BF16)."""
import math
import os as _os
import sys as _sys
import time
from typing import Dict
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM

_REPO_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..", ".."))

if (__package__ or "").startswith("circuit_grafting."):
    from ...primitives.mellin_primitives import (
        GQAAttnCompiler,
        MellinSwiGLUBank,
        PreStepRingPool,
        synthesize_indefinite_rope_kernel,
    )
    from .granite_token_map import build_token_spec
    from . import circuit_wires as cw
    from .circuit_alu import compile_alu_layers
    from .circuit_parser_out import build_lm_head_circuit, compile_outputter_layers, compile_parser_layers
else:
    for _d in (_os.path.join(_REPO_ROOT, "src", "primitives"), _os.path.dirname(_os.path.abspath(__file__))):
        if _d not in _sys.path:
            _sys.path.insert(0, _d)
    from granite_token_map import build_token_spec
    from mellin_primitives import (
        GQAAttnCompiler,
        MellinSwiGLUBank,
        PreStepRingPool,
        synthesize_indefinite_rope_kernel,
    )
    import circuit_wires as cw
    from circuit_alu import compile_alu_layers
    from circuit_parser_out import build_lm_head_circuit, compile_outputter_layers, compile_parser_layers

MODEL_ID = "ibm-granite/granite-4.2-3b"
_DEFAULT_GRANITE_CALIB = _os.path.join(_REPO_ROOT, "data", "granite_graft_calib.pt")
if not _os.path.exists(_DEFAULT_GRANITE_CALIB):
    _DEFAULT_GRANITE_CALIB = _os.path.join(_REPO_ROOT, "data", "granite_rms_medians.pt")
CALIB_PT = _os.environ.get("GRANITE_CALIB_PT", _DEFAULT_GRANITE_CALIB)


@torch.no_grad()
def compile_granite_circuit(tokenizer, pass_delta: float = 0.55, step_delta: float = 0.55, logit_boost: float = 12000.0):
    """Compile the 40-layer signed 6-digit (+, -, *) circuit using 100% analytical zero-autograd synthesis."""
    spec = build_token_spec(tokenizer)
    E_full = cw.build_embedding_tags(tokenizer, spec)
    w_eff, inv_freq, rope_info = synthesize_indefinite_rope_kernel(64, 10_000_000.0, max_delta=1024)

    banks = [MellinSwiGLUBank(cw.K_DIRS, pass_delta=pass_delta, step_delta=step_delta) for _ in range(40)]
    attns = [
        GQAAttnCompiler(
            cw.K_DIRS, 40, 8, 64, w_eff, inv_freq, 0.015625, cw.R_CIRC,
            peak_logit=16384.0 if li < 30 else 65536.0,
        )
        for li in range(40)
    ]
    pool_uni = PreStepRingPool(cw.POOL_WIRES, cw.R_CIRC)
    pool_out = PreStepRingPool(cw.OUT_POOL_WIRES[:-1], cw.R_CIRC, write_once=True)

    compile_parser_layers(attns, banks, pool_uni, pool_uni, pool_uni)
    compile_alu_layers(banks, pool_uni, s0=11)
    compile_outputter_layers(attns, banks, pool_uni, pool_out)

    max_w = max([cw.OUT_DIGIT_W[-1], cw.OUT_POOL_WIRES[-1]] + [w for w, av in pool_uni.avail_at.items() if av > 0])
    actual_k = max_w + 1

    E = E_full[:, :actual_k].contiguous()
    W_lm = build_lm_head_circuit(E.shape[0], actual_k, spec, logit_boost=logit_boost)
    layer_mats = []
    nnz = int((E != 0).sum().item()) + int((W_lm != 0).sum().item())
    for li in range(40):
        G, U, D = banks[li].materialize()
        at = attns[li]
        ukv = len(at.used_kv_heads)
        lm = {
            "used_kv": ukv,
            "Q": at.Q[: ukv * 320, :actual_k].contiguous(),
            "K": at.K[: ukv * 64, :actual_k].contiguous(),
            "V": at.V[: ukv * 64, :actual_k].contiguous(),
            "O": at.O[:actual_k, : ukv * 320].contiguous(),
            "G": G[:, :actual_k].contiguous(),
            "U": U[:, :actual_k].contiguous(),
            "D": D[:actual_k, :].contiguous(),
            "neurons": banks[li].num_neurons,
        }
        for key in ("Q", "K", "V", "O", "G", "U", "D"):
            nnz += int((lm[key] != 0).sum().item())
        layer_mats.append(lm)
    return spec, E, W_lm, layer_mats, actual_k, rope_info, nnz


@torch.no_grad()
def graft_granite_model(
    model: AutoModelForCausalLM,
    tokenizer,
    calib: dict,
    regime: str = "regime2_ortho",
    delta: float = 0.55,
) -> Dict:
    """
    Graft the deterministic 40-layer ALU into `model` in-place (zero gradient training, zero runtime hooks).
    Supported regimes:
      - 'regime0_isoparam': Fixed d=2560, 8 KV heads, 8192 MLP width (overwrites lowest-energy heads/neurons).
      - 'regime1_fixed_d':  Fixed d=2560 (PCA subspace carve) + sparse KV/MLP channel append.
      - 'regime2_ortho':    Orthogonal residual extension (d=2560+K, exact sqrt(d_orig/d_new) RMSNorm) + sparse append.
    """
    t0 = time.time()
    orig_params = sum(p.numel() for p in model.parameters())
    dtype = model.dtype
    dev = next(model.parameters()).device
    d_orig = model.config.hidden_size

    spec, E, W_lm, layer_mats, K, rope_info, nnz = compile_granite_circuit(
        tokenizer, pass_delta=delta, step_delta=delta, logit_boost=12000.0
    )
    max_kv = max(m["used_kv"] for m in layer_mats)
    max_neu = max(m["neurons"] for m in layer_mats)
    rms_in, rms_post = calib["rms_in_med"], calib["rms_post_med"]

    if regime == "regime0_isoparam":
        return _apply_regime0_isoparam(
            model, calib, E, W_lm, layer_mats, K, nnz, orig_params, t0, dtype, dev
        )
    if regime == "regime1_fixed_d":
        d_new = d_orig
        V_b = calib["global_evecs_t1"].float().to(dev)
        Vk = V_b.clone()
        Vk[:, :K] = 0.0
        c_sl = slice(0, K)
        emb_w = model.model.embed_tokens.weight
        emb_rot = (emb_w.float() @ Vk).to(dtype)
        emb_rot[: E.shape[0], c_sl] = (E.float().to(dev) * cw.M0).to(dtype)
        model.model.embed_tokens.weight = nn.Parameter(emb_rot, requires_grad=False)
        rms_scale_nl = 1.0
    elif regime == "regime2_ortho":
        d_new = d_orig + K
        c_sl = slice(d_orig, d_new)
        rms_scale_nl = math.sqrt(d_orig / d_new)
        emb_w = model.model.embed_tokens.weight
        emb_ext = torch.zeros((emb_w.shape[0], d_new), dtype=dtype, device=dev)
        emb_ext[:, :d_orig] = emb_w
        emb_ext[: E.shape[0], c_sl] = (E.float().to(dev) * cw.M0).to(dtype)
        model.model.embed_tokens.weight = nn.Parameter(emb_ext, requires_grad=False)
    else:
        raise ValueError(f"Unknown regime: {regime}")

    model.config.hidden_size = d_new
    model.config.head_dim = 64
    model.config.num_key_value_heads = 8 + max_kv
    model.config.num_attention_heads = 40 + 5 * max_kv
    model.config.intermediate_size = 8192 + max_neu

    for li, layer in enumerate(model.model.layers):
        lm = layer_mats[li]
        sa, mlp = layer.self_attn, layer.mlp
        sa.head_dim = 64
        sa.num_key_value_groups = 5
        mlp.hidden_size, mlp.intermediate_size = d_new, 8192 + max_neu

        if regime == "regime1_fixed_d":
            gi = layer.input_layernorm.weight.float()
            gp = layer.post_attention_layernorm.weight.float()
            q_nl = ((sa.q_proj.weight.float() * gi) @ Vk).to(dtype)
            k_nl = ((sa.k_proj.weight.float() * gi) @ Vk).to(dtype)
            v_nl = ((sa.v_proj.weight.float() * gi) @ Vk).to(dtype)
            o_nl = (Vk.T @ sa.o_proj.weight.float()).to(dtype)
            g_nl = ((mlp.gate_proj.weight.float() * gp) @ Vk).to(dtype)
            u_nl = ((mlp.up_proj.weight.float() * gp) @ Vk).to(dtype)
            d_nl = (Vk.T @ mlp.down_proj.weight.float()).to(dtype)
            in_w = torch.ones(d_new, dtype=dtype, device=dev)
            post_w = torch.ones(d_new, dtype=dtype, device=dev)
        else:
            q_nl = torch.cat([sa.q_proj.weight, torch.zeros((2560, K), dtype=dtype, device=dev)], dim=1)
            k_nl = torch.cat([sa.k_proj.weight, torch.zeros((512, K), dtype=dtype, device=dev)], dim=1)
            v_nl = torch.cat([sa.v_proj.weight, torch.zeros((512, K), dtype=dtype, device=dev)], dim=1)
            o_nl = torch.cat([sa.o_proj.weight, torch.zeros((K, 2560), dtype=dtype, device=dev)], dim=0)
            g_nl = torch.cat([mlp.gate_proj.weight, torch.zeros((8192, K), dtype=dtype, device=dev)], dim=1)
            u_nl = torch.cat([mlp.up_proj.weight, torch.zeros((8192, K), dtype=dtype, device=dev)], dim=1)
            d_nl = torch.cat([mlp.down_proj.weight, torch.zeros((K, 8192), dtype=dtype, device=dev)], dim=0)
            in_w = torch.zeros(d_new, dtype=dtype, device=dev)
            in_w[:d_orig] = (layer.input_layernorm.weight.float() * rms_scale_nl).to(dtype)
            post_w = torch.zeros(d_new, dtype=dtype, device=dev)
            post_w[:d_orig] = (layer.post_attention_layernorm.weight.float() * rms_scale_nl).to(dtype)

        in_w[c_sl] = torch.tensor(1.20 * float(rms_in[li].item()) * rms_scale_nl / cw.M0, dtype=dtype, device=dev)
        post_w[c_sl] = torch.tensor(1.20 * float(rms_post[li].item()) * rms_scale_nl / cw.M0, dtype=dtype, device=dev)
        layer.input_layernorm.weight = nn.Parameter(in_w, requires_grad=False)
        layer.post_attention_layernorm.weight = nn.Parameter(post_w, requires_grad=False)

        ukv = lm["used_kv"]
        q_ext = torch.zeros((320 * max_kv, d_new), dtype=dtype, device=dev)
        k_ext = torch.zeros((64 * max_kv, d_new), dtype=dtype, device=dev)
        v_ext = torch.zeros((64 * max_kv, d_new), dtype=dtype, device=dev)
        o_ext = torch.zeros((d_new, 320 * max_kv), dtype=dtype, device=dev)
        if ukv > 0:
            q_ext[: 320 * ukv, c_sl] = lm["Q"].float().to(dev).to(dtype)
            k_ext[: 64 * ukv, c_sl] = lm["K"].float().to(dev).to(dtype)
            v_ext[: 64 * ukv, c_sl] = lm["V"].float().to(dev).to(dtype)
            o_ext[c_sl, : 320 * ukv] = (lm["O"].float().to(dev) * cw.M0).to(dtype)
        sa.q_proj.weight = nn.Parameter(torch.cat([q_nl, q_ext], dim=0), requires_grad=False)
        sa.k_proj.weight = nn.Parameter(torch.cat([k_nl, k_ext], dim=0), requires_grad=False)
        sa.v_proj.weight = nn.Parameter(torch.cat([v_nl, v_ext], dim=0), requires_grad=False)
        sa.o_proj.weight = nn.Parameter(torch.cat([o_nl, o_ext], dim=1), requires_grad=False)

        nn_c = lm["neurons"]
        g_ext = torch.zeros((max_neu, d_new), dtype=dtype, device=dev)
        u_ext = torch.zeros((max_neu, d_new), dtype=dtype, device=dev)
        d_ext = torch.zeros((d_new, max_neu), dtype=dtype, device=dev)
        if nn_c > 0:
            g_ext[:nn_c, c_sl] = lm["G"].float().to(dev).to(dtype)
            u_ext[:nn_c, c_sl] = lm["U"].float().to(dev).to(dtype)
            d_ext[c_sl, :nn_c] = (lm["D"].float().to(dev) * cw.M0).to(dtype)
        mlp.gate_proj.weight = nn.Parameter(torch.cat([g_nl, g_ext], dim=0), requires_grad=False)
        mlp.up_proj.weight = nn.Parameter(torch.cat([u_nl, u_ext], dim=0), requires_grad=False)
        mlp.down_proj.weight = nn.Parameter(torch.cat([d_nl, d_ext], dim=1), requires_grad=False)

    if regime == "regime1_fixed_d":
        gf = model.model.norm.weight.float()
        lm_nl = ((model.lm_head.weight.float() * gf) @ Vk).to(dtype)
        lm_nl[: W_lm.shape[0], c_sl] = W_lm.float().to(dev).to(dtype)
        fn_w = torch.ones(d_new, dtype=dtype, device=dev)
    else:
        lm_nl = torch.cat([model.lm_head.weight, torch.zeros((model.lm_head.weight.shape[0], K), dtype=dtype, device=dev)], dim=1)
        lm_nl[: W_lm.shape[0], c_sl] = W_lm.float().to(dev).to(dtype)
        fn_w = torch.zeros(d_new, dtype=dtype, device=dev)
        fn_w[:d_orig] = (model.model.norm.weight.float() * rms_scale_nl).to(dtype)
    fn_w[c_sl] = torch.tensor(1.20 * float(calib["rms_final_med"]) * rms_scale_nl / cw.M0, dtype=dtype, device=dev)
    model.model.norm.weight = nn.Parameter(fn_w, requires_grad=False)
    model.lm_head.weight = nn.Parameter(lm_nl, requires_grad=False)

    new_params = sum(p.numel() for p in model.parameters())
    return {
        "regime": regime,
        "d_orig": d_orig,
        "d_new": d_new,
        "K": K,
        "max_kv_added": max_kv,
        "max_neurons_added": max_neu,
        "total_circuit_kv_heads": sum(m["used_kv"] for m in layer_mats),
        "total_circuit_neurons": sum(m["neurons"] for m in layer_mats),
        "orig_total_params": orig_params,
        "new_total_params": new_params,
        "added_dense_params": new_params - orig_params,
        "circuit_nonzero_params": nnz,
        "circuit_nonzero_pct_of_orig": round(100.0 * nnz / orig_params, 5),
        "graft_elapsed_sec": round(time.time() - t0, 2),
    }


@torch.no_grad()
def _apply_regime0_isoparam(model, calib, E, W_lm, layer_mats, K, nnz, orig_params, t0, dtype, dev) -> Dict:
    """Regime 0: Iso-parameter destructive overwrite inside fixed d=2560, 8 KV heads, 8192 MLP neurons."""
    d_model = model.config.hidden_size
    idx_b = calib["block1536_idx"].to(torch.long).to(dev)
    V_b = calib["block1536_evecs"].float().to(dev)
    B = idx_b.shape[0]
    c_idx = idx_b[:K]
    Vk = V_b.clone()
    Vk[:, :K] = 0.0

    emb_w = model.model.embed_tokens.weight
    emb_w[:, idx_b] = (emb_w[:, idx_b].float() @ Vk).to(dtype)
    emb_w[: E.shape[0], c_idx] = (E.float().to(dev) * cw.M0).to(dtype)

    rms_in, rms_post = calib["rms_in_med"], calib["rms_post_med"]
    mlp_orders, kv_orders = calib["mlp_orders"], calib["kv_orders"]

    for li, layer in enumerate(model.model.layers):
        lm = layer_mats[li]
        gi = layer.input_layernorm.weight[idx_b].float()
        gp = layer.post_attention_layernorm.weight[idx_b].float()
        for proj in (layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj):
            proj.weight[:, idx_b] = ((proj.weight[:, idx_b].float() * gi) @ Vk).to(dtype)
        for proj in (layer.mlp.gate_proj, layer.mlp.up_proj):
            proj.weight[:, idx_b] = ((proj.weight[:, idx_b].float() * gp) @ Vk).to(dtype)
        for proj in (layer.self_attn.o_proj, layer.mlp.down_proj):
            proj.weight[idx_b, :] = (Vk.T @ proj.weight[idx_b, :].float()).to(dtype)

        in_nw = torch.ones(B, dtype=dtype, device=dev)
        in_nw[:K] = torch.tensor(1.20 * float(rms_in[li].item()) / cw.M0, dtype=dtype, device=dev)
        layer.input_layernorm.weight[idx_b] = in_nw
        post_nw = torch.ones(B, dtype=dtype, device=dev)
        post_nw[:K] = torch.tensor(1.20 * float(rms_post[li].item()) / cw.M0, dtype=dtype, device=dev)
        layer.post_attention_layernorm.weight[idx_b] = post_nw

        ukv = lm["used_kv"]
        if ukv > 0:
            Qt = lm["Q"].float().to(dev).to(dtype)
            Kt = lm["K"].float().to(dev).to(dtype)
            Vt = lm["V"].float().to(dev).to(dtype)
            Ot = (lm["O"].float().to(dev) * cw.M0).to(dtype)
            for grp, pkv in enumerate(kv_orders[li, :ukv].tolist()):
                q_sl, kv_sl = slice(pkv * 320, (pkv + 1) * 320), slice(pkv * 64, (pkv + 1) * 64)
                qb = torch.zeros((320, d_model), dtype=dtype, device=dev); qb[:, c_idx] = Qt[grp * 320 : (grp + 1) * 320]
                kb = torch.zeros((64, d_model), dtype=dtype, device=dev); kb[:, c_idx] = Kt[grp * 64 : (grp + 1) * 64]
                vb = torch.zeros((64, d_model), dtype=dtype, device=dev); vb[:, c_idx] = Vt[grp * 64 : (grp + 1) * 64]
                ob = torch.zeros((d_model, 320), dtype=dtype, device=dev); ob[c_idx, :] = Ot[:, grp * 320 : (grp + 1) * 320]
                layer.self_attn.q_proj.weight[q_sl, :] = qb
                layer.self_attn.k_proj.weight[kv_sl, :] = kb
                layer.self_attn.v_proj.weight[kv_sl, :] = vb
                layer.self_attn.o_proj.weight[:, q_sl] = ob

        n_neu = lm["neurons"]
        if n_neu > 0:
            n_idx = mlp_orders[li, :n_neu].to(torch.long).to(dev)
            gb = torch.zeros((n_neu, d_model), dtype=dtype, device=dev); gb[:, c_idx] = lm["G"].float().to(dev).to(dtype)
            ub = torch.zeros((n_neu, d_model), dtype=dtype, device=dev); ub[:, c_idx] = lm["U"].float().to(dev).to(dtype)
            db = torch.zeros((d_model, n_neu), dtype=dtype, device=dev); db[c_idx, :] = (lm["D"].float().to(dev) * cw.M0).to(dtype)
            layer.mlp.gate_proj.weight[n_idx] = gb
            layer.mlp.up_proj.weight[n_idx] = ub
            layer.mlp.down_proj.weight[:, n_idx] = db

    gf = model.model.norm.weight[idx_b].float()
    model.lm_head.weight[:, idx_b] = ((model.lm_head.weight[:, idx_b].float() * gf) @ Vk).to(dtype)
    model.lm_head.weight[: W_lm.shape[0], c_idx] = W_lm.float().to(dev).to(dtype)
    fn_w = torch.ones(B, dtype=dtype, device=dev)
    fn_w[:K] = torch.tensor(1.20 * float(calib["rms_final_med"]) / cw.M0, dtype=dtype, device=dev)
    model.model.norm.weight[idx_b] = fn_w

    return {
        "regime": "regime0_isoparam",
        "d_orig": d_model,
        "d_new": d_model,
        "K": K,
        "max_kv_added": 0,
        "max_neurons_added": 0,
        "total_circuit_kv_heads": sum(m["used_kv"] for m in layer_mats),
        "total_circuit_neurons": sum(m["neurons"] for m in layer_mats),
        "orig_total_params": orig_params,
        "new_total_params": orig_params,
        "added_dense_params": 0,
        "circuit_nonzero_params": nnz,
        "circuit_nonzero_pct_of_orig": round(100.0 * nnz / orig_params, 5),
        "graft_elapsed_sec": round(time.time() - t0, 2),
    }
