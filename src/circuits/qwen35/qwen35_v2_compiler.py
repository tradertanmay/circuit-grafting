"""Zero-gradient v2 ALU compiler for Alibaba Qwen 3.5 4B.

Qwen 3.5 already uses strict 1-digit ASCII BPE natively (achieving 0.00 pp GSM8K delta in v1).
The ONLY v2 modification is removing '$' and ' $' from clean_delim_strs so currency expressions
('$a + b =', '$a + $b =', 'a + $b =') abstain with 100% left/right symmetry (0/50 false triggers).
All 32-layer GatedDeltaNet + Mellin-SwiGLU ALU/Emitter matrices remain identical to v1.
"""
import math
import os as _os
import sys as _sys
import time
from typing import Dict
import torch
import torch.nn as nn

_REPO_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..", ".."))

if (__package__ or "").startswith("circuit_grafting."):
    from ...primitives.mellin_primitives import MellinSwiGLUBank, PreStepRingPool
    from ...primitives.qwen35_deltanet_shift import (
        EXTRA_K_HEADS,
        EXTRA_V_HEADS,
        GatedDeltaShiftCompiler,
        HEAD_DIM,
    )
    from ..granite.granite_token_map import TokenSpec, build_token_spec
    from . import qwen35_wires as qw
    from .qwen35_parser import compile_qwen35_parser
    from .qwen35_alu_19l import compile_qwen35_alu_19l
    from .qwen35_emitter import compile_qwen35_emitter
else:
    for _d in (
        _os.path.join(_REPO_ROOT, "src", "primitives"),
        _os.path.join(_REPO_ROOT, "src", "circuits", "granite"),
        _os.path.dirname(_os.path.abspath(__file__)),
    ):
        if _d not in _sys.path:
            _sys.path.insert(0, _d)
    from granite_token_map import TokenSpec, build_token_spec
    from mellin_primitives import MellinSwiGLUBank, PreStepRingPool
    from qwen35_deltanet_shift import EXTRA_K_HEADS, EXTRA_V_HEADS, GatedDeltaShiftCompiler, HEAD_DIM
    import qwen35_wires as qw
    from qwen35_parser import compile_qwen35_parser
    from qwen35_alu_19l import compile_qwen35_alu_19l
    from qwen35_emitter import compile_qwen35_emitter

MODEL_ID = "Qwen/Qwen3.5-4B"
CALIB_PT = _os.environ.get("QWEN35_CALIB_PT", _os.path.join(_REPO_ROOT, "data", "qwen35_graft_calib.pt"))
FULL_ATTN_LAYERS = {3, 7, 11, 15, 19, 23, 27, 31}


def build_qwen35_embedding_tags_v2(tokenizer, spec: TokenSpec) -> torch.Tensor:
    E = qw.build_qwen35_embedding_tags(tokenizer, spec)
    vocab = tokenizer.get_vocab()
    for _tok_str, tid in vocab.items():
        dec = tokenizer.decode([tid], clean_up_tokenization_spaces=False)
        if dec in ("$", " $"):
            E[tid, qw.BAD_PRE_NUM] = 1.0
    return E


@torch.no_grad()
def compile_qwen35_v2_circuit(tokenizer, pass_delta: float = 0.55, step_delta: float = 0.55):
    spec = build_token_spec(tokenizer)
    E_full = build_qwen35_embedding_tags_v2(tokenizer, spec)

    banks = [MellinSwiGLUBank(qw.K_DIRS, pass_delta=pass_delta, step_delta=step_delta, ks_pass_max=9) for _ in range(32)]
    shifts = [GatedDeltaShiftCompiler(qw.K_DIRS, qw.R_CIRC, is_linear_layer=(li not in FULL_ATTN_LAYERS)) for li in range(32)]

    parser_pool = PreStepRingPool(qw.PARSER_POOL_WIRES, qw.R_CIRC, write_once=True)
    alu_pool = PreStepRingPool(qw.POOL_WIRES, qw.R_CIRC, write_once=False)
    out_pool = PreStepRingPool(qw.OUT_POOL_WIRES[:-14], qw.R_CIRC, write_once=True)

    fr_cur, rv_cur = [0], [0]
    next_fr = lambda: (qw.FR_WIRES[fr_cur[0]], fr_cur.__setitem__(0, fr_cur[0] + 1))[0]
    next_rv = lambda: (qw.RAW_FETCH[rv_cur[0]], rv_cur.__setitem__(0, rv_cur[0] + 1))[0]

    compile_qwen35_parser(shifts, banks, parser_pool, next_fr, next_rv)
    compile_qwen35_alu_19l(banks, alu_pool, s0=9)
    compile_qwen35_emitter(shifts, banks, out_pool, next_fr, next_rv)

    used_alu_pool = [w for w, av in alu_pool.avail_at.items() if av > 0]
    used_par_pool = [w for w, av in parser_pool.avail_at.items() if av > 0]
    max_w = max([qw.OUT_NEG[-1], qw.OUT_POOL_WIRES[-1], qw.RAW_FETCH[max(0, rv_cur[0] - 1)]] + used_par_pool + used_alu_pool)
    actual_k = max_w + 1

    E = E_full[:, :actual_k].contiguous()
    nnz = int((E != 0).sum().item())
    layer_mats = []
    for li in range(32):
        G, U, D = banks[li].materialize()
        sh = shifts[li]
        lm = {
            "is_linear": sh.is_linear_layer,
            "shift_active": sh.active,
            "used_deltas": len(sh.used_deltas),
            "Q": sh.Q[:, :actual_k].contiguous(),
            "K": sh.K[:, :actual_k].contiguous(),
            "V": sh.V[:, :actual_k].contiguous(),
            "cQ": sh.conv_Q.contiguous(),
            "cK": sh.conv_K.contiguous(),
            "cV": sh.conv_V.contiguous(),
            "Z": sh.Z[:, :actual_k].contiguous(),
            "B": sh.B[:, :actual_k].contiguous(),
            "A": sh.A[:, :actual_k].contiguous(),
            "dt_bias": sh.dt_bias.contiguous(),
            "A_log": sh.A_log.contiguous(),
            "O_raw": sh.O_raw[:actual_k, :].contiguous(),
            "G": G[:, :actual_k].contiguous(),
            "U": U[:, :actual_k].contiguous(),
            "D": D[:actual_k, :].contiguous(),
            "neurons": banks[li].num_neurons,
        }
        for key in ("Q", "K", "V", "cQ", "cK", "cV", "Z", "B", "O_raw", "G", "U", "D"):
            nnz += int((lm[key] != 0).sum().item())
        layer_mats.append(lm)
    return spec, E, layer_mats, actual_k, nnz


@torch.no_grad()
def graft_qwen35_v2_model(model, tokenizer, calib: dict, compact_per_layer_mlp: bool = False) -> Dict:
    """Graft the 32-layer v2 ALU (with symmetric '$' guard) into Qwen3_5ForCausalLM in-place."""
    t0 = time.time()
    orig_params = sum(p.numel() for p in model.parameters())
    dtype = next(model.parameters()).dtype
    dev = next(model.parameters()).device
    d_orig = model.config.hidden_size
    inter_orig = model.config.intermediate_size

    spec, E, layer_mats, K, nnz = compile_qwen35_v2_circuit(tokenizer)
    d_new = d_orig + K
    c_sl = slice(d_orig, d_new)
    rms_scale_nl = math.sqrt(d_orig / d_new)
    max_neu = max(m["neurons"] for m in layer_mats)

    emb_w = model.model.embed_tokens.weight
    emb_ext = torch.zeros((emb_w.shape[0], d_new), dtype=dtype, device=dev)
    emb_ext[:, :d_orig] = emb_w
    emb_ext[: E.shape[0], c_sl] = (E.float().to(dev) * qw.M0).to(dtype)
    model.model.embed_tokens.weight = nn.Parameter(emb_ext, requires_grad=False)

    model.config.hidden_size = d_new
    model.config.intermediate_size = inter_orig + max_neu
    model.config.linear_num_key_heads = 16 + EXTRA_K_HEADS
    model.config.linear_num_value_heads = 32 + EXTRA_V_HEADS
    model.config.tie_word_embeddings = True

    in_med, post_med = calib["in_rms_med"], calib["post_rms_med"]
    for li, layer in enumerate(model.model.layers):
        lm = layer_mats[li]
        layer.hidden_size = d_new

        def _scale_qwen_norm(norm_mod, med_val: float):
            nw = torch.zeros(d_new, dtype=dtype, device=dev)
            nw[:d_orig] = ((1.0 + norm_mod.weight.float()) * rms_scale_nl - 1.0).to(dtype)
            g_circ = 1.20 * float(med_val) * rms_scale_nl / qw.M0
            nw[c_sl] = torch.tensor(g_circ - 1.0, dtype=dtype, device=dev)
            norm_mod.weight = nn.Parameter(nw, requires_grad=False)

        _scale_qwen_norm(layer.input_layernorm, in_med[li])
        _scale_qwen_norm(layer.post_attention_layernorm, post_med[li])

        if layer.block_type == "full_attention":
            sa = layer.self_attn
            sa.q_proj.weight = nn.Parameter(torch.cat([sa.q_proj.weight, torch.zeros((sa.q_proj.weight.shape[0], K), dtype=dtype, device=dev)], dim=1), requires_grad=False)
            sa.k_proj.weight = nn.Parameter(torch.cat([sa.k_proj.weight, torch.zeros((sa.k_proj.weight.shape[0], K), dtype=dtype, device=dev)], dim=1), requires_grad=False)
            sa.v_proj.weight = nn.Parameter(torch.cat([sa.v_proj.weight, torch.zeros((sa.v_proj.weight.shape[0], K), dtype=dtype, device=dev)], dim=1), requires_grad=False)
            sa.o_proj.weight = nn.Parameter(torch.cat([sa.o_proj.weight, torch.zeros((K, sa.o_proj.weight.shape[1]), dtype=dtype, device=dev)], dim=0), requires_grad=False)
        else:
            gdn = layer.linear_attn
            ko, vo = gdn.key_dim, gdn.value_dim
            q_o, k_o, v_o = torch.split(gdn.in_proj_qkv.weight, [ko, ko, vo], dim=0)
            cq_o, ck_o, cv_o = torch.split(gdn.conv1d.weight, [ko, ko, vo], dim=0)

            def _pad_in(mat, ext_c):
                p_nl = torch.cat([mat, torch.zeros((mat.shape[0], K), dtype=dtype, device=dev)], dim=1)
                p_ex = torch.zeros((ext_c.shape[0], d_new), dtype=dtype, device=dev)
                if lm["shift_active"]:
                    p_ex[:, c_sl] = ext_c.float().to(dev).to(dtype)
                return torch.cat([p_nl, p_ex], dim=0)

            gdn.in_proj_qkv.weight = nn.Parameter(torch.cat([_pad_in(q_o, lm["Q"]), _pad_in(k_o, lm["K"]), _pad_in(v_o, lm["V"])], dim=0), requires_grad=False)
            c_all = torch.cat([
                torch.cat([cq_o, lm["cQ"].float().to(dev).to(dtype)], dim=0),
                torch.cat([ck_o, lm["cK"].float().to(dev).to(dtype)], dim=0),
                torch.cat([cv_o, lm["cV"].float().to(dev).to(dtype)], dim=0),
            ], dim=0)
            gdn.conv1d.in_channels = gdn.conv1d.out_channels = gdn.conv1d.groups = c_all.shape[0]
            gdn.conv1d.weight = nn.Parameter(c_all, requires_grad=False)
            gdn.in_proj_z.weight = nn.Parameter(_pad_in(gdn.in_proj_z.weight, lm["Z"]), requires_grad=False)
            gdn.in_proj_b.weight = nn.Parameter(_pad_in(gdn.in_proj_b.weight, lm["B"]), requires_grad=False)
            gdn.in_proj_a.weight = nn.Parameter(_pad_in(gdn.in_proj_a.weight, lm["A"]), requires_grad=False)
            gdn.dt_bias = nn.Parameter(torch.cat([gdn.dt_bias, lm["dt_bias"].float().to(dev).to(dtype)], dim=0), requires_grad=False)
            gdn.A_log = nn.Parameter(torch.cat([gdn.A_log, lm["A_log"].float().to(dev).to(dtype)], dim=0), requires_grad=False)

            o_nl = torch.cat([gdn.out_proj.weight, torch.zeros((K, vo), dtype=dtype, device=dev)], dim=0)
            o_ex = torch.zeros((d_new, EXTRA_V_HEADS * HEAD_DIM), dtype=dtype, device=dev)
            if lm["shift_active"]:
                nw_rep = gdn.norm.weight.float().repeat(EXTRA_V_HEADS)
                o_ex[c_sl, :] = ((lm["O_raw"].float().to(dev) / nw_rep.unsqueeze(0)) * qw.M0).to(dtype)
            gdn.out_proj.weight = nn.Parameter(torch.cat([o_nl, o_ex], dim=1), requires_grad=False)
            gdn.hidden_size = d_new
            gdn.num_k_heads = 16 + EXTRA_K_HEADS
            gdn.num_v_heads = 32 + EXTRA_V_HEADS
            gdn.key_dim = gdn.num_k_heads * HEAD_DIM
            gdn.value_dim = gdn.num_v_heads * HEAD_DIM
            gdn.conv_dim = 2 * gdn.key_dim + gdn.value_dim

        mlp = layer.mlp
        nn_c = lm["neurons"]
        n_add = nn_c if compact_per_layer_mlp else max_neu
        mlp.hidden_size = d_new
        mlp.intermediate_size = inter_orig + n_add
        g_nl = torch.cat([mlp.gate_proj.weight, torch.zeros((inter_orig, K), dtype=dtype, device=dev)], dim=1)
        u_nl = torch.cat([mlp.up_proj.weight, torch.zeros((inter_orig, K), dtype=dtype, device=dev)], dim=1)
        d_nl = torch.cat([mlp.down_proj.weight, torch.zeros((K, inter_orig), dtype=dtype, device=dev)], dim=0)
        if n_add > 0:
            g_ex = torch.zeros((n_add, d_new), dtype=dtype, device=dev)
            u_ex = torch.zeros((n_add, d_new), dtype=dtype, device=dev)
            d_ex = torch.zeros((d_new, n_add), dtype=dtype, device=dev)
            if nn_c > 0:
                g_ex[:nn_c, c_sl] = lm["G"].float().to(dev).to(dtype)
                u_ex[:nn_c, c_sl] = lm["U"].float().to(dev).to(dtype)
                d_ex[c_sl, :nn_c] = (lm["D"].float().to(dev) * qw.M0).to(dtype)
            mlp.gate_proj.weight = nn.Parameter(torch.cat([g_nl, g_ex], dim=0), requires_grad=False)
            mlp.up_proj.weight = nn.Parameter(torch.cat([u_nl, u_ex], dim=0), requires_grad=False)
            mlp.down_proj.weight = nn.Parameter(torch.cat([d_nl, d_ex], dim=1), requires_grad=False)
        else:
            mlp.gate_proj.weight = nn.Parameter(g_nl, requires_grad=False)
            mlp.up_proj.weight = nn.Parameter(u_nl, requires_grad=False)
            mlp.down_proj.weight = nn.Parameter(d_nl, requires_grad=False)

    fn_w = torch.full((d_new,), -1.0, dtype=dtype, device=dev)
    fn_w[:d_orig] = ((1.0 + model.model.norm.weight.float()) * rms_scale_nl - 1.0).to(dtype)
    for w_pos, w_neg in zip(qw.OUT_POS, qw.OUT_NEG):
        fn_w[d_orig + w_pos] = torch.tensor(254.0, dtype=dtype, device=dev)
        fn_w[d_orig + w_neg] = torch.tensor(-256.0, dtype=dtype, device=dev)
    model.model.norm.weight = nn.Parameter(fn_w, requires_grad=False)
    model.lm_head.weight = model.model.embed_tokens.weight

    new_params = sum(p.numel() for p in model.parameters())
    return {
        "regime": "regime2_ortho_deltanet_v2",
        "d_orig": d_orig,
        "d_new": d_new,
        "K": K,
        "extra_deltanet_k_heads": EXTRA_K_HEADS,
        "extra_deltanet_v_heads": EXTRA_V_HEADS,
        "active_deltanet_layers": sum(1 for m in layer_mats if m["shift_active"]),
        "total_deltanet_shift_groups": sum(m["used_deltas"] for m in layer_mats),
        "max_neurons_added": max_neu,
        "total_circuit_neurons": sum(m["neurons"] for m in layer_mats),
        "orig_total_params": orig_params,
        "new_total_params": new_params,
        "added_dense_params": new_params - orig_params,
        "circuit_nonzero_params": nnz,
        "circuit_nonzero_pct_of_orig": round(100.0 * nnz / orig_params, 5),
        "graft_elapsed_sec": round(time.time() - t0, 2),
    }
