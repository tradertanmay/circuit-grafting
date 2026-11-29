"""Standalone zero-dependency safetensors patch loader for clean-room replication (ZERO compiler imports).

Applies frozen sparse-COO `.safetensors` circuit weight patches onto standard HuggingFace `ibm-granite/granite-4.2-3b`
or `Qwen/Qwen3.5-4B` models using ONLY `torch`, `safetensors`, and `transformers`.
"""
import glob
import math
import os
from typing import Optional
import torch
import torch.nn as nn
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModelForCausalLM, Qwen3_5ForCausalLM


def _default_local_only(local_files_only: Optional[bool]) -> bool:
    if local_files_only is not None:
        return local_files_only
    return os.environ.get("HF_HUB_OFFLINE", "0") == "1"


def _unpack(p: dict, prefix: str, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    shape = tuple(int(x) for x in p[f"{prefix}.shape"].tolist())
    out = torch.zeros(shape, dtype=torch.float32)
    idx = p[f"{prefix}.idx"].long()
    if idx.numel() > 0:
        out[idx[:, 0], idx[:, 1]] = p[f"{prefix}.val"]
    return out.to(dtype)


@torch.no_grad()
def load_qwen35_causal_lm_standalone(
    model_id: str = "Qwen/Qwen3.5-4B",
    dtype: torch.dtype = torch.bfloat16,
    device: str = "cpu",
    local_files_only: Optional[bool] = None,
):
    """Load Qwen3.5-4B text CausalLM from HF Hub / local cache (ignoring unused vision tower keys)."""
    local_only = _default_local_only(local_files_only)
    snap_dir = snapshot_download(model_id, local_files_only=local_only)
    full_cfg = AutoConfig.from_pretrained(snap_dir, local_files_only=True)
    tcfg = full_cfg.text_config
    tcfg.tie_word_embeddings = True
    tcfg._attn_implementation = "sdpa"
    prev_dt = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        model = Qwen3_5ForCausalLM(tcfg)
    finally:
        torch.set_default_dtype(prev_dt)

    sd = {}
    for sf in sorted(glob.glob(os.path.join(snap_dir, "*.safetensors"))):
        with safe_open(sf, framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.startswith("model.language_model."):
                    sd["model." + k[len("model.language_model.") :]] = f.get_tensor(k).to(dtype)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not unexpected, f"Unexpected keys: {unexpected}"
    assert set(missing) <= {"lm_head.weight"}, f"Missing keys: {missing}"
    model.lm_head.weight = model.model.embed_tokens.weight
    for p_w in model.parameters():
        p_w.requires_grad_(False)
    return model.to(device).eval()


@torch.no_grad()
def load_grafted_granite_from_patch(
    patch_path: str,
    model_id: str = "ibm-granite/granite-4.2-3b",
    dtype: torch.dtype = torch.bfloat16,
    device: str = "cpu",
    local_files_only: Optional[bool] = None,
):
    local_only = _default_local_only(local_files_only)
    p = load_file(patch_path, device="cpu")
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, local_files_only=local_only)
    K, max_kv, max_neu, _nnz = [int(x) for x in p["meta_ints"].tolist()]
    m0 = float(p["m0"].item())
    d_orig = model.config.hidden_size
    d_new = d_orig + K
    c_sl = slice(d_orig, d_new)
    rms_sc = math.sqrt(d_orig / d_new)

    emb_w = model.model.embed_tokens.weight
    emb_ext = torch.zeros((emb_w.shape[0], d_new), dtype=dtype)
    emb_ext[:, :d_orig] = emb_w
    E_s = _unpack(p, "E_scaled", dtype=dtype)
    emb_ext[: E_s.shape[0], c_sl] = E_s
    model.model.embed_tokens.weight = nn.Parameter(emb_ext, requires_grad=False)

    model.config.hidden_size = d_new
    model.config.head_dim = 64
    model.config.num_key_value_heads = 8 + max_kv
    model.config.num_attention_heads = 40 + 5 * max_kv
    model.config.intermediate_size = 8192 + max_neu

    rms_in, rms_post = p["rms_in_med"], p["rms_post_med"]
    for li, layer in enumerate(model.model.layers):
        ukv, nn_c = [int(x) for x in p[f"L{li}.meta"].tolist()]
        sa, mlp = layer.self_attn, layer.mlp
        sa.head_dim = 64
        sa.num_key_value_groups = 5
        keep_neu = 8192 + nn_c
        mlp.hidden_size, mlp.intermediate_size = d_new, keep_neu

        in_w = torch.zeros(d_new, dtype=dtype)
        in_w[:d_orig] = (layer.input_layernorm.weight.float() * rms_sc).to(dtype)
        in_w[c_sl] = torch.tensor(1.20 * float(rms_in[li].item()) * rms_sc / m0, dtype=dtype)
        post_w = torch.zeros(d_new, dtype=dtype)
        post_w[:d_orig] = (layer.post_attention_layernorm.weight.float() * rms_sc).to(dtype)
        post_w[c_sl] = torch.tensor(1.20 * float(rms_post[li].item()) * rms_sc / m0, dtype=dtype)
        layer.input_layernorm.weight = nn.Parameter(in_w, requires_grad=False)
        layer.post_attention_layernorm.weight = nn.Parameter(post_w, requires_grad=False)

        q_nl = torch.cat([sa.q_proj.weight, torch.zeros((2560, K), dtype=dtype)], dim=1)
        k_nl = torch.cat([sa.k_proj.weight, torch.zeros((512, K), dtype=dtype)], dim=1)
        v_nl = torch.cat([sa.v_proj.weight, torch.zeros((512, K), dtype=dtype)], dim=1)
        o_nl = torch.cat([sa.o_proj.weight, torch.zeros((K, 2560), dtype=dtype)], dim=0)
        q_ext = torch.zeros((320 * max_kv, d_new), dtype=dtype)
        k_ext = torch.zeros((64 * max_kv, d_new), dtype=dtype)
        v_ext = torch.zeros((64 * max_kv, d_new), dtype=dtype)
        o_ext = torch.zeros((d_new, 320 * max_kv), dtype=dtype)
        if ukv > 0:
            q_ext[: 320 * ukv, c_sl] = _unpack(p, f"L{li}.Q", dtype=dtype)
            k_ext[: 64 * ukv, c_sl] = _unpack(p, f"L{li}.K", dtype=dtype)
            v_ext[: 64 * ukv, c_sl] = _unpack(p, f"L{li}.V", dtype=dtype)
            o_ext[c_sl, : 320 * ukv] = _unpack(p, f"L{li}.O_scaled", dtype=dtype)
        sa.q_proj.weight = nn.Parameter(torch.cat([q_nl, q_ext], dim=0), requires_grad=False)
        sa.k_proj.weight = nn.Parameter(torch.cat([k_nl, k_ext], dim=0), requires_grad=False)
        sa.v_proj.weight = nn.Parameter(torch.cat([v_nl, v_ext], dim=0), requires_grad=False)
        sa.o_proj.weight = nn.Parameter(torch.cat([o_nl, o_ext], dim=1), requires_grad=False)

        g_nl = torch.cat([mlp.gate_proj.weight, torch.zeros((8192, K), dtype=dtype)], dim=1)
        u_nl = torch.cat([mlp.up_proj.weight, torch.zeros((8192, K), dtype=dtype)], dim=1)
        d_nl = torch.cat([mlp.down_proj.weight, torch.zeros((K, 8192), dtype=dtype)], dim=0)
        if nn_c > 0:
            g_ext = torch.zeros((nn_c, d_new), dtype=dtype)
            u_ext = torch.zeros((nn_c, d_new), dtype=dtype)
            d_ext = torch.zeros((d_new, nn_c), dtype=dtype)
            g_ext[:, c_sl] = _unpack(p, f"L{li}.G", dtype=dtype)
            u_ext[:, c_sl] = _unpack(p, f"L{li}.U", dtype=dtype)
            d_ext[c_sl, :] = _unpack(p, f"L{li}.D_scaled", dtype=dtype)
            mlp.gate_proj.weight = nn.Parameter(torch.cat([g_nl, g_ext], dim=0), requires_grad=False)
            mlp.up_proj.weight = nn.Parameter(torch.cat([u_nl, u_ext], dim=0), requires_grad=False)
            mlp.down_proj.weight = nn.Parameter(torch.cat([d_nl, d_ext], dim=1), requires_grad=False)
        else:
            mlp.gate_proj.weight = nn.Parameter(g_nl, requires_grad=False)
            mlp.up_proj.weight = nn.Parameter(u_nl, requires_grad=False)
            mlp.down_proj.weight = nn.Parameter(d_nl, requires_grad=False)

    W_lm = _unpack(p, "W_lm", dtype=dtype)
    lm_nl = torch.cat([model.lm_head.weight, torch.zeros((model.lm_head.weight.shape[0], K), dtype=dtype)], dim=1)
    lm_nl[: W_lm.shape[0], c_sl] = W_lm
    fn_w = torch.zeros(d_new, dtype=dtype)
    fn_w[:d_orig] = (model.model.norm.weight.float() * rms_sc).to(dtype)
    fn_w[c_sl] = torch.tensor(1.20 * float(p["rms_final_med"].item()) * rms_sc / m0, dtype=dtype)
    model.model.norm.weight = nn.Parameter(fn_w, requires_grad=False)
    model.lm_head.weight = nn.Parameter(lm_nl, requires_grad=False)
    return model.to(device).eval(), d_orig


@torch.no_grad()
def load_grafted_qwen35_from_patch(
    patch_path: str,
    model_id: str = "Qwen/Qwen3.5-4B",
    dtype: torch.dtype = torch.bfloat16,
    device: str = "cpu",
    local_files_only: Optional[bool] = None,
):
    p = load_file(patch_path, device="cpu")
    model = load_qwen35_causal_lm_standalone(model_id, dtype=dtype, device="cpu", local_files_only=local_files_only)
    K, ex_k, ex_v, hd, max_neu, _nnz = [int(x) for x in p["meta_ints"].tolist()]
    m0 = float(p["m0"].item())
    d_orig = model.config.hidden_size
    inter_orig = model.config.intermediate_size
    d_new = d_orig + K
    c_sl = slice(d_orig, d_new)
    rms_sc = math.sqrt(d_orig / d_new)

    emb_w = model.model.embed_tokens.weight
    emb_ext = torch.zeros((emb_w.shape[0], d_new), dtype=dtype)
    emb_ext[:, :d_orig] = emb_w
    E_s = _unpack(p, "E_scaled", dtype=dtype)
    emb_ext[: E_s.shape[0], c_sl] = E_s
    model.model.embed_tokens.weight = nn.Parameter(emb_ext, requires_grad=False)

    model.config.hidden_size = d_new
    model.config.intermediate_size = inter_orig + max_neu
    model.config.linear_num_key_heads = 16 + ex_k
    model.config.linear_num_value_heads = 32 + ex_v
    model.config.tie_word_embeddings = True

    in_med, post_med = p["in_rms_med"], p["post_rms_med"]
    for li, layer in enumerate(model.model.layers):
        is_lin, sh_act, nn_c = [int(x) for x in p[f"L{li}.meta"].tolist()]
        layer.hidden_size = d_new

        for norm_mod, med_v in ((layer.input_layernorm, in_med[li]), (layer.post_attention_layernorm, post_med[li])):
            nw = torch.zeros(d_new, dtype=dtype)
            nw[:d_orig] = ((1.0 + norm_mod.weight.float()) * rms_sc - 1.0).to(dtype)
            nw[c_sl] = torch.tensor(1.20 * float(med_v.item()) * rms_sc / m0 - 1.0, dtype=dtype)
            norm_mod.weight = nn.Parameter(nw, requires_grad=False)

        if not is_lin:
            sa = layer.self_attn
            sa.q_proj.weight = nn.Parameter(torch.cat([sa.q_proj.weight, torch.zeros((sa.q_proj.weight.shape[0], K), dtype=dtype)], dim=1), requires_grad=False)
            sa.k_proj.weight = nn.Parameter(torch.cat([sa.k_proj.weight, torch.zeros((sa.k_proj.weight.shape[0], K), dtype=dtype)], dim=1), requires_grad=False)
            sa.v_proj.weight = nn.Parameter(torch.cat([sa.v_proj.weight, torch.zeros((sa.v_proj.weight.shape[0], K), dtype=dtype)], dim=1), requires_grad=False)
            sa.o_proj.weight = nn.Parameter(torch.cat([sa.o_proj.weight, torch.zeros((K, sa.o_proj.weight.shape[1]), dtype=dtype)], dim=0), requires_grad=False)
        else:
            gdn = layer.linear_attn
            ko, vo = gdn.key_dim, gdn.value_dim
            q_o, k_o, v_o = torch.split(gdn.in_proj_qkv.weight, [ko, ko, vo], dim=0)
            cq_o, ck_o, cv_o = torch.split(gdn.conv1d.weight, [ko, ko, vo], dim=0)

            def _pad_in(mat, key_name: str, rows_ext: int):
                p_nl = torch.cat([mat, torch.zeros((mat.shape[0], K), dtype=dtype)], dim=1)
                p_ex = torch.zeros((rows_ext, d_new), dtype=dtype)
                if sh_act:
                    p_ex[:, c_sl] = _unpack(p, f"L{li}.{key_name}", dtype=dtype)
                return torch.cat([p_nl, p_ex], dim=0)

            gdn.in_proj_qkv.weight = nn.Parameter(
                torch.cat([_pad_in(q_o, "Q", ex_k * hd), _pad_in(k_o, "K", ex_k * hd), _pad_in(v_o, "V", ex_v * hd)], dim=0),
                requires_grad=False,
            )
            c_all = torch.cat([
                torch.cat([cq_o, p[f"L{li}.cQ"].to(dtype)], dim=0),
                torch.cat([ck_o, p[f"L{li}.cK"].to(dtype)], dim=0),
                torch.cat([cv_o, p[f"L{li}.cV"].to(dtype)], dim=0),
            ], dim=0)
            gdn.conv1d.in_channels = gdn.conv1d.out_channels = gdn.conv1d.groups = c_all.shape[0]
            gdn.conv1d.weight = nn.Parameter(c_all, requires_grad=False)
            gdn.in_proj_z.weight = nn.Parameter(_pad_in(gdn.in_proj_z.weight, "Z", ex_v * hd), requires_grad=False)
            gdn.in_proj_b.weight = nn.Parameter(_pad_in(gdn.in_proj_b.weight, "B", ex_v), requires_grad=False)
            gdn.in_proj_a.weight = nn.Parameter(_pad_in(gdn.in_proj_a.weight, "A", ex_v), requires_grad=False)
            gdn.dt_bias = nn.Parameter(torch.cat([gdn.dt_bias, p[f"L{li}.dt_bias"].to(dtype)], dim=0), requires_grad=False)
            gdn.A_log = nn.Parameter(torch.cat([gdn.A_log, p[f"L{li}.A_log"].to(dtype)], dim=0), requires_grad=False)

            o_nl = torch.cat([gdn.out_proj.weight, torch.zeros((K, vo), dtype=dtype)], dim=0)
            o_ex = torch.zeros((d_new, ex_v * hd), dtype=dtype)
            if sh_act:
                nw_rep = gdn.norm.weight.float().repeat(ex_v)
                o_raw = _unpack(p, f"L{li}.O_raw", dtype=torch.float32)
                o_ex[c_sl, :] = ((o_raw / nw_rep.unsqueeze(0)) * m0).to(dtype)
            gdn.out_proj.weight = nn.Parameter(torch.cat([o_nl, o_ex], dim=1), requires_grad=False)
            gdn.hidden_size = d_new
            gdn.num_k_heads = 16 + ex_k
            gdn.num_v_heads = 32 + ex_v
            gdn.key_dim = gdn.num_k_heads * hd
            gdn.value_dim = gdn.num_v_heads * hd
            gdn.conv_dim = 2 * gdn.key_dim + gdn.value_dim

        mlp = layer.mlp
        mlp.hidden_size = d_new
        mlp.intermediate_size = inter_orig + nn_c
        g_nl = torch.cat([mlp.gate_proj.weight, torch.zeros((inter_orig, K), dtype=dtype)], dim=1)
        u_nl = torch.cat([mlp.up_proj.weight, torch.zeros((inter_orig, K), dtype=dtype)], dim=1)
        d_nl = torch.cat([mlp.down_proj.weight, torch.zeros((K, inter_orig), dtype=dtype)], dim=0)
        if nn_c > 0:
            g_ex = torch.zeros((nn_c, d_new), dtype=dtype)
            u_ex = torch.zeros((nn_c, d_new), dtype=dtype)
            d_ex = torch.zeros((d_new, nn_c), dtype=dtype)
            g_ex[:, c_sl] = _unpack(p, f"L{li}.G", dtype=dtype)
            u_ex[:, c_sl] = _unpack(p, f"L{li}.U", dtype=dtype)
            d_ext_val = _unpack(p, f"L{li}.D_scaled", dtype=dtype)
            d_ex[c_sl, :] = d_ext_val
            mlp.gate_proj.weight = nn.Parameter(torch.cat([g_nl, g_ex], dim=0), requires_grad=False)
            mlp.up_proj.weight = nn.Parameter(torch.cat([u_nl, u_ex], dim=0), requires_grad=False)
            mlp.down_proj.weight = nn.Parameter(torch.cat([d_nl, d_ex], dim=1), requires_grad=False)
        else:
            mlp.gate_proj.weight = nn.Parameter(g_nl, requires_grad=False)
            mlp.up_proj.weight = nn.Parameter(u_nl, requires_grad=False)
            mlp.down_proj.weight = nn.Parameter(d_nl, requires_grad=False)

    fn_w = torch.full((d_new,), -1.0, dtype=dtype)
    fn_w[:d_orig] = ((1.0 + model.model.norm.weight.float()) * rms_sc - 1.0).to(dtype)
    for w_pos, w_neg in zip(p["out_pos_idx"].tolist(), p["out_neg_idx"].tolist()):
        fn_w[d_orig + int(w_pos)] = torch.tensor(254.0, dtype=dtype)
        fn_w[d_orig + int(w_neg)] = torch.tensor(-256.0, dtype=dtype)
    model.model.norm.weight = nn.Parameter(fn_w, requires_grad=False)
    model.lm_head.weight = model.model.embed_tokens.weight
    for p_w in model.parameters():
        p_w.requires_grad_(False)
    return model.to(device).eval(), d_orig
