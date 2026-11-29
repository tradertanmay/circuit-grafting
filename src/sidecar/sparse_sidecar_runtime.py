#!/usr/bin/env python3
"""Factorized Block-Sparse Sidecar Inference Runtime (Zero Custom CUDA Kernels Required).

Executes `W_ext [h_NL; h_circ] = [W_NL h_NL; W_circ h_circ]` without materializing any
zero-padded `(d+K)` dense matrices on the pretrained backbone `W_NL`:
  1. `W_NL` remains at its exact native `d = 2560` width (`3.66B` Granite, `4.21B` Qwen 3.5),
     or optionally weight-only quantized (`INT8` / `INT4` group-128 symmetric PTQ).
  2. `RMSNorm` couples `h_NL` (`d`) and `h_circ` (`K`) solely via the O(K) scalar sum-of-squares
     `lambda = ((||h_NL||_2^2 + ||h_circ||_2^2) / (d + K) + eps)^{-1/2}`.
  3. Only layers with active circuit routing (`ukv > 0` on 5/40 Granite layers; `sh_act == 1`
     on 12/24 Qwen GatedDeltaNet layers and 0/8 Qwen full-attention layers) run compact `K`-slice
     routing projections.
  4. Only active circuit MLP neurons (`nn_c` rows x `K` cols, `<0.06%` MACs) execute per layer,
     optionally in `FP32` (`sidecar_mlp_fp32=True`) while `W_NL` stays in `BF16`/`INT8`/`INT4`—
     restoring formal IEEE `FP32` carry exactness (`< 0.144 < 0.5` at `|C|=81`, `100.0%` ALU)
     inside a native `BF16` or `INT4` deployment at ~`1.00x` base memory!
"""
import math
from typing import Dict, List, Optional, Sequence, Set, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM
from transformers.models.granite.modeling_granite import apply_rotary_pos_emb, repeat_kv
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5RMSNormGated,
    torch_chunk_gated_delta_rule,
)


def _unpack(p: dict, prefix: str, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    shape = tuple(int(x) for x in p[f"{prefix}.shape"].tolist())
    out = torch.zeros(shape, dtype=torch.float32)
    idx = p[f"{prefix}.idx"].long()
    if idx.numel() > 0:
        out[idx[:, 0], idx[:, 1]] = p[f"{prefix}.val"]
    return out.to(dtype)


class GroupQuantLinear(nn.Module):
    """Weight-only group-128 symmetric INT8/INT4 quantized Linear layer for `W_NL` PTQ verification."""

    def __init__(self, weight_bf16: torch.Tensor, bits: int = 4, group_size: int = 128):
        super().__init__()
        assert bits in (4, 8)
        out_f, in_f = weight_bf16.shape
        assert in_f % group_size == 0
        self.out_features = out_f
        self.in_features = in_f
        self.bits = bits
        self.group_size = group_size
        qmax = (1 << (bits - 1)) - 1  # 7 for INT4, 127 for INT8

        w_g = weight_bf16.float().view(out_f, in_f // group_size, group_size)
        amax = w_g.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        scale = (amax / qmax).to(torch.bfloat16)  # [out_f, n_groups, 1]
        q_int8 = torch.clamp(torch.round(w_g / scale.float()), -qmax, qmax).to(torch.int8)
        if bits == 4:
            # Pack two signed 4-bit ints (+8 offset in [1..15]) per uint8 byte for true 0.5-byte/param storage
            u = (q_int8 + 8).to(torch.uint8)
            packed = (u[:, :, 0::2] << 4) | (u[:, :, 1::2] & 0x0F)
            self.register_buffer("qweight", packed.contiguous())
        else:
            self.register_buffer("qweight", q_int8.contiguous())
        self.register_buffer("scales", scale.squeeze(-1).contiguous())

    def storage_bytes(self) -> int:
        return self.qweight.numel() * self.qweight.element_size() + self.scales.numel() * self.scales.element_size()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.bits == 4:
            hi = ((self.qweight >> 4) & 0x0F).to(torch.int8) - 8
            lo = (self.qweight & 0x0F).to(torch.int8) - 8
            q = torch.stack([hi, lo], dim=-1).view(self.out_features, -1, self.group_size)
        else:
            q = self.qweight
        w_deq = (q.to(x.dtype) * self.scales.unsqueeze(-1).to(x.dtype)).view(self.out_features, self.in_features)
        return F.linear(x, w_deq)


@torch.no_grad()
def quantize_backbone_linear_layers(model: nn.Module, bits: int = 4, group_size: int = 128) -> int:
    """Replace dense backbone projection `nn.Linear` modules (excluding `lm_head`) with packed INT4/INT8."""
    replaced = 0
    for name, mod in list(model.model.layers.named_modules()):
        for child_name, child in list(mod.named_children()):
            if isinstance(child, nn.Linear) and child.in_features % group_size == 0 and child.bias is None:
                qlin = GroupQuantLinear(child.weight.data, bits=bits, group_size=group_size).to(child.weight.device)
                setattr(mod, child_name, qlin)
                del child
                replaced += 1
    return replaced


def _normalize_eos_ids(eos_token_id: Optional[Union[int, Sequence[int]]]) -> Set[int]:
    if eos_token_id is None:
        return set()
    if isinstance(eos_token_id, int):
        return {eos_token_id}
    return {int(x) for x in eos_token_id}


def _greedy_decode_sidecar(
    sidecar: nn.Module,
    input_ids: torch.Tensor,
    max_new_tokens: int = 16,
    eos_token_id: Optional[Union[int, Sequence[int]]] = None,
    stop_on_circuit_disengage: bool = False,
) -> Tuple[torch.Tensor, List[float]]:
    if input_ids.ndim != 2:
        raise ValueError(f"Expected 2D input_ids (batch, seq_len), got shape {tuple(input_ids.shape)}")
    if stop_on_circuit_disengage and input_ids.shape[0] != 1:
        raise ValueError("stop_on_circuit_disengage=True requires batch size 1.")

    eos_ids = _normalize_eos_ids(eos_token_id)
    ids = input_ids.clone()
    step_deltas: List[float] = []
    circuit_was_active = False

    for _ in range(max(0, int(max_new_tokens))):
        logits, dz = sidecar.forward_logits(ids, logits_to_keep=1, return_circuit_delta=True)
        if stop_on_circuit_disengage and circuit_was_active and dz <= 0.5:
            break
        if dz > 0.5:
            circuit_was_active = True
        nxt = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        ids = torch.cat([ids, nxt], dim=1)
        step_deltas.append(dz)
        if eos_ids and all(int(tok_id) in eos_ids for tok_id in nxt[:, 0].tolist()):
            break
    return ids, step_deltas


class SparseSidecarGranite(nn.Module):
    """Factorized `W_NL + W_circ` sidecar wrapper around an unmodified `ibm-granite/granite-4.2-3b`."""

    def __init__(
        self,
        base_model: nn.Module,
        patch_path: str,
        sidecar_fp32: bool = False,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.base = base_model.eval()
        self.dtype = dtype
        self.c_dtype = torch.float32 if sidecar_fp32 else dtype
        self.sidecar_fp32 = sidecar_fp32
        p = load_file(patch_path, device="cpu")
        self.K, self.max_kv, self.max_neu, self.nnz = [int(x) for x in p["meta_ints"].tolist()]
        self.m0 = float(p["m0"].item())
        self.d_orig = int(self.base.config.hidden_size)
        self.d_ext = self.d_orig + self.K
        self.rms_sc = math.sqrt(self.d_orig / self.d_ext)
        self.eps = float(self.base.config.rms_norm_eps)
        self.attn_mult = float(getattr(self.base.config, "attention_multiplier", 1.0 / 64.0))

        # Sparse Layer-0 embedding table: only active token rows -> compact lookup
        E_s = _unpack(p, "E_scaled", dtype=self.c_dtype)
        nz_rows = (E_s != 0).any(dim=1).nonzero(as_tuple=True)[0]
        row_remap = torch.full((self.base.config.vocab_size,), -1, dtype=torch.int32, device=device)
        row_remap[nz_rows.to(device)] = torch.arange(len(nz_rows), dtype=torch.int32, device=device)
        self.register_buffer("emb_remap", row_remap)
        self.register_buffer("emb_table", E_s[nz_rows].to(device=device, dtype=self.c_dtype).contiguous())

        rms_in, rms_post = p["rms_in_med"], p["rms_post_med"]
        self.nl_in_w: List[torch.Tensor] = []
        self.nl_post_w: List[torch.Tensor] = []
        self.c_in_scale: List[torch.Tensor] = []
        self.c_post_scale: List[torch.Tensor] = []
        self.attn_slices: List[Optional[Dict[str, torch.Tensor]]] = []
        self.mlp_slices: List[Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = []

        cdt = self.c_dtype
        for li, layer in enumerate(self.base.model.layers):
            ukv, nn_c = [int(x) for x in p[f"L{li}.meta"].tolist()]
            self.nl_in_w.append((layer.input_layernorm.weight.float() * self.rms_sc).to(device=device, dtype=dtype))
            self.nl_post_w.append((layer.post_attention_layernorm.weight.float() * self.rms_sc).to(device=device, dtype=dtype))
            self.c_in_scale.append(torch.tensor(1.20 * float(rms_in[li].item()) * self.rms_sc / self.m0, device=device, dtype=cdt))
            self.c_post_scale.append(torch.tensor(1.20 * float(rms_post[li].item()) * self.rms_sc / self.m0, device=device, dtype=cdt))

            if ukv > 0:
                self.attn_slices.append({
                    "ukv": ukv,
                    "Q": _unpack(p, f"L{li}.Q", dtype=cdt).to(device).contiguous(),
                    "K": _unpack(p, f"L{li}.K", dtype=cdt).to(device).contiguous(),
                    "V": _unpack(p, f"L{li}.V", dtype=cdt).to(device).contiguous(),
                    "O": _unpack(p, f"L{li}.O_scaled", dtype=cdt).to(device).contiguous(),
                })
            else:
                self.attn_slices.append(None)

            if nn_c > 0:
                self.mlp_slices.append((
                    _unpack(p, f"L{li}.G", dtype=cdt).to(device).contiguous(),
                    _unpack(p, f"L{li}.U", dtype=cdt).to(device).contiguous(),
                    _unpack(p, f"L{li}.D_scaled", dtype=cdt).to(device).contiguous(),
                ))
            else:
                self.mlp_slices.append(None)

        self.nl_final_w = (self.base.model.norm.weight.float() * self.rms_sc).to(device=device, dtype=dtype)
        self.c_final_scale = torch.tensor(1.20 * float(p["rms_final_med"].item()) * self.rms_sc / self.m0, device=device, dtype=cdt)

        # Compact sparse readout: only active readout wires (35) and active vocab IDs (1,110)
        W_lm_full = _unpack(p, "W_lm", dtype=cdt)
        act_cols = (W_lm_full != 0).any(dim=0).nonzero(as_tuple=True)[0]
        act_vids = (W_lm_full[:, act_cols] != 0).any(dim=1).nonzero(as_tuple=True)[0]
        self.register_buffer("lm_cols", act_cols.to(device))
        self.register_buffer("lm_vids", act_vids.to(device))
        self.register_buffer("lm_sub", W_lm_full[act_vids][:, act_cols].to(device=device, dtype=cdt).contiguous())

    def _coupled_rmsnorm(
        self, h_nl: torch.Tensor, h_c: torch.Tensor, w_nl: torch.Tensor, s_c: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        ss = h_nl.float().pow(2).sum(dim=-1, keepdim=True) + h_c.float().pow(2).sum(dim=-1, keepdim=True)
        inv_rms = torch.rsqrt(ss / self.d_ext + self.eps)
        out_nl = (h_nl.float() * inv_rms).to(self.dtype) * w_nl
        out_c = (h_c.float() * inv_rms).to(self.c_dtype) * s_c
        return out_nl, out_c

    @torch.no_grad()
    def forward_logits(
        self,
        input_ids: torch.Tensor,
        logits_to_keep: int = 1,
        return_circuit_delta: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, float]]:
        bsz, seqlen = input_ids.shape
        device = input_ids.device
        h_nl = self.base.model.embed_tokens(input_ids)
        rm = self.emb_remap[input_ids]
        h_c = torch.zeros((bsz, seqlen, self.K), device=device, dtype=self.c_dtype)
        nz_mask = rm >= 0
        if nz_mask.any():
            h_c[nz_mask] = self.emb_table[rm[nz_mask]]

        pos_ids = torch.arange(seqlen, device=device).unsqueeze(0).expand(bsz, -1)
        cos, sin = self.base.model.rotary_emb(h_nl, pos_ids)
        cos_c, sin_c = cos.to(self.c_dtype), sin.to(self.c_dtype)

        for li, layer in enumerate(self.base.model.layers):
            t_nl, t_c = self._coupled_rmsnorm(h_nl, h_c, self.nl_in_w[li], self.c_in_scale[li])
            attn_out_nl, _ = layer.self_attn(hidden_states=t_nl, position_embeddings=(cos, sin), attention_mask=None)
            h_nl = h_nl + attn_out_nl

            asl = self.attn_slices[li]
            if asl is not None:
                ukv = asl["ukv"]
                nq = 5 * ukv
                q = F.linear(t_c, asl["Q"]).view(bsz, seqlen, nq, 64).transpose(1, 2)
                k = F.linear(t_c, asl["K"]).view(bsz, seqlen, ukv, 64).transpose(1, 2)
                v = F.linear(t_c, asl["V"]).view(bsz, seqlen, ukv, 64).transpose(1, 2)
                q, k = apply_rotary_pos_emb(q, k, cos_c, sin_c)
                k_rep = repeat_kv(k, 5)
                v_rep = repeat_kv(v, 5)
                ao_c = F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=True, scale=self.attn_mult)
                ao_c = ao_c.transpose(1, 2).contiguous().view(bsz, seqlen, nq * 64)
                h_c = h_c + F.linear(ao_c, asl["O"])

            t_nl2, t_c2 = self._coupled_rmsnorm(h_nl, h_c, self.nl_post_w[li], self.c_post_scale[li])
            h_nl = h_nl + layer.mlp(t_nl2)

            msl = self.mlp_slices[li]
            if msl is not None:
                G_c, U_c, D_c = msl
                act = F.silu(F.linear(t_c2, G_c)) * F.linear(t_c2, U_c)
                h_c = h_c + F.linear(act, D_c)

        if logits_to_keep > 0:
            h_nl = h_nl[:, -logits_to_keep:, :]
            h_c = h_c[:, -logits_to_keep:, :]
        f_nl, f_c = self._coupled_rmsnorm(h_nl, h_c, self.nl_final_w, self.c_final_scale)
        logits = self.base.lm_head(f_nl)
        c_sub_raw = F.linear(f_c[..., self.lm_cols], self.lm_sub)
        logits[..., self.lm_vids] = logits[..., self.lm_vids] + c_sub_raw.to(logits.dtype)
        if return_circuit_delta:
            max_abs_dz_circ = float(c_sub_raw.float().abs().max().item()) if c_sub_raw.numel() > 0 else 0.0
            return logits, max_abs_dz_circ
        return logits

    @torch.no_grad()
    def generate_greedy(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 16,
        eos_token_id: Optional[Union[int, Sequence[int]]] = None,
        stop_on_circuit_disengage: bool = False,
    ) -> Tuple[torch.Tensor, List[float]]:
        """Greedy autoregressive decoding returning `(generated_ids, step_deltas)`.

        `generated_ids` has shape `(batch, seq_len + num_emitted)` (prompt + new tokens), and
        `step_deltas` contains the exact per-step `max_abs_dz_circ` from the circuit readout head
        for each emitted token (`len(step_deltas) == generated_ids.shape[1] - input_ids.shape[1]`).

        When `stop_on_circuit_disengage=True`, decoding halts as soon as the circuit transitions
        from active (`dz > 0.5`) back to inactive (`dz <= 0.5`), before emitting a continuation
        token (default `False`).
        """
        return _greedy_decode_sidecar(
            self,
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            eos_token_id=eos_token_id,
            stop_on_circuit_disengage=stop_on_circuit_disengage,
        )


class SparseSidecarQwen35(nn.Module):
    """Factorized `W_NL + W_circ` sidecar wrapper around an unmodified `Qwen/Qwen3.5-4B`."""

    def __init__(
        self,
        base_model: nn.Module,
        patch_path: str,
        sidecar_fp32: bool = False,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.base = base_model.eval()
        self.dtype = dtype
        self.c_dtype = torch.float32 if sidecar_fp32 else dtype
        self.sidecar_fp32 = sidecar_fp32
        p = load_file(patch_path, device="cpu")
        self.K, self.ex_k, self.ex_v, self.hd, self.max_neu, self.nnz = [int(x) for x in p["meta_ints"].tolist()]
        self.m0 = float(p["m0"].item())
        self.d_orig = int(self.base.config.hidden_size)
        self.d_ext = self.d_orig + self.K
        self.rms_sc = math.sqrt(self.d_orig / self.d_ext)
        self.eps = float(self.base.config.rms_norm_eps)

        E_s = _unpack(p, "E_scaled", dtype=self.c_dtype)
        nz_rows = (E_s != 0).any(dim=1).nonzero(as_tuple=True)[0]
        row_remap = torch.full((self.base.config.vocab_size,), -1, dtype=torch.int32, device=device)
        row_remap[nz_rows.to(device)] = torch.arange(len(nz_rows), dtype=torch.int32, device=device)
        self.register_buffer("emb_remap", row_remap)
        self.register_buffer("emb_table", E_s[nz_rows].to(device=device, dtype=self.c_dtype).contiguous())

        in_med, post_med = p["in_rms_med"], p["post_rms_med"]
        self.nl_in_gain: List[torch.Tensor] = []
        self.nl_post_gain: List[torch.Tensor] = []
        self.c_in_gain: List[torch.Tensor] = []
        self.c_post_gain: List[torch.Tensor] = []
        self.gdn_slices: List[Optional[Dict[str, torch.Tensor]]] = []
        self.mlp_slices: List[Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = []
        self.is_lin_flags: List[int] = []

        mlp_dt = self.c_dtype
        for li, layer in enumerate(self.base.model.layers):
            is_lin, sh_act, nn_c = [int(x) for x in p[f"L{li}.meta"].tolist()]
            self.is_lin_flags.append(is_lin)
            # Qwen3.5 uses unit-offset RMSNorm `(1 + weight)`
            w_in_adj = ((1.0 + layer.input_layernorm.weight.float()) * self.rms_sc - 1.0).to(dtype)
            w_po_adj = ((1.0 + layer.post_attention_layernorm.weight.float()) * self.rms_sc - 1.0).to(dtype)
            self.nl_in_gain.append((1.0 + w_in_adj.float()).to(device=device, dtype=dtype))
            self.nl_post_gain.append((1.0 + w_po_adj.float()).to(device=device, dtype=dtype))
            c_ig = torch.tensor(1.20 * float(in_med[li].item()) * self.rms_sc / self.m0 - 1.0, dtype=dtype)
            c_pg = torch.tensor(1.20 * float(post_med[li].item()) * self.rms_sc / self.m0 - 1.0, dtype=dtype)
            self.c_in_gain.append((1.0 + c_ig.float()).to(device=device, dtype=dtype))
            self.c_post_gain.append((1.0 + c_pg.float()).to(device=device, dtype=dtype))

            if is_lin and sh_act:
                gdn = layer.linear_attn
                Q_c = _unpack(p, f"L{li}.Q", dtype=dtype)
                K_c = _unpack(p, f"L{li}.K", dtype=dtype)
                V_c = _unpack(p, f"L{li}.V", dtype=dtype)
                qkv_c = torch.cat([Q_c, K_c, V_c], dim=0).to(device).contiguous()
                c_w = torch.cat([p[f"L{li}.cQ"], p[f"L{li}.cK"], p[f"L{li}.cV"]], dim=0).to(device=device, dtype=dtype).contiguous()
                nw_rep = gdn.norm.weight.detach().cpu().float().repeat(self.ex_v)
                o_raw = _unpack(p, f"L{li}.O_raw", dtype=torch.float32)
                o_c = ((o_raw / nw_rep.unsqueeze(0)) * self.m0).to(device=device, dtype=dtype).contiguous()
                self.gdn_slices.append({
                    "qkv": qkv_c,
                    "conv_w": c_w,
                    "Z": _unpack(p, f"L{li}.Z", dtype=dtype).to(device).contiguous(),
                    "B": _unpack(p, f"L{li}.B", dtype=dtype).to(device).contiguous(),
                    "A": _unpack(p, f"L{li}.A", dtype=dtype).to(device).contiguous(),
                    "dt_bias": p[f"L{li}.dt_bias"].to(device=device, dtype=dtype).contiguous(),
                    "A_log": p[f"L{li}.A_log"].to(device=device, dtype=dtype).contiguous(),
                    "O": o_c,
                })
            else:
                self.gdn_slices.append(None)

            if nn_c > 0:
                self.mlp_slices.append((
                    _unpack(p, f"L{li}.G", dtype=mlp_dt).to(device).contiguous(),
                    _unpack(p, f"L{li}.U", dtype=mlp_dt).to(device).contiguous(),
                    _unpack(p, f"L{li}.D_scaled", dtype=mlp_dt).to(device).contiguous(),
                ))
            else:
                self.mlp_slices.append(None)

        fn_nl_adj = ((1.0 + self.base.model.norm.weight.float()) * self.rms_sc - 1.0).to(dtype)
        self.nl_final_gain = (1.0 + fn_nl_adj.float()).to(device=device, dtype=dtype)
        c_fg = torch.zeros(self.K, dtype=dtype)
        out_pos = [int(x) for x in p["out_pos_idx"].tolist()]
        out_neg = [int(x) for x in p["out_neg_idx"].tolist()]
        for wp, wn in zip(out_pos, out_neg):
            c_fg[wp] = torch.tensor(255.0, dtype=dtype)
            c_fg[wn] = torch.tensor(-255.0, dtype=dtype)
        self.register_buffer("c_final_gain", c_fg.to(device))

        # Identify exact readout vocab IDs from E_s[:, out_pos]
        vids = []
        scales = []
        for wp in out_pos:
            col = E_s[:, wp]
            nz_v = (col != 0).nonzero(as_tuple=True)[0]
            assert len(nz_v) == 1
            vids.append(int(nz_v[0].item()))
            scales.append(float(col[nz_v[0]].item()))
        self.register_buffer("out_pos_idx", torch.tensor(out_pos, dtype=torch.long, device=device))
        self.register_buffer("out_neg_idx", torch.tensor(out_neg, dtype=torch.long, device=device))
        self.register_buffer("out_vids", torch.tensor(vids, dtype=torch.long, device=device))
        self.register_buffer("out_emb_val", torch.tensor(scales, dtype=dtype, device=device))

    def _coupled_rmsnorm(
        self, h_nl: torch.Tensor, h_c: torch.Tensor, g_nl: torch.Tensor, g_c: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        ss = h_nl.float().pow(2).sum(dim=-1, keepdim=True) + h_c.float().pow(2).sum(dim=-1, keepdim=True)
        inv_rms = torch.rsqrt(ss / self.d_ext + self.eps)
        out_nl = ((h_nl.float() * inv_rms) * g_nl.float()).to(self.dtype)
        out_c = ((h_c.float() * inv_rms) * g_c.float()).to(self.c_dtype)
        return out_nl, out_c

    @torch.no_grad()
    def forward_logits(
        self,
        input_ids: torch.Tensor,
        logits_to_keep: int = 1,
        return_circuit_delta: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, float]]:
        bsz, seqlen = input_ids.shape
        device = input_ids.device
        h_nl = self.base.model.embed_tokens(input_ids)
        rm = self.emb_remap[input_ids]
        h_c = torch.zeros((bsz, seqlen, self.K), device=device, dtype=self.c_dtype)
        nz_mask = rm >= 0
        if nz_mask.any():
            h_c[nz_mask] = self.emb_table[rm[nz_mask]]

        pos_ids = torch.arange(seqlen, device=device).unsqueeze(0).expand(bsz, -1)
        pos_emb = self.base.model.rotary_emb(h_nl, pos_ids)

        for li, layer in enumerate(self.base.model.layers):
            t_nl, t_c = self._coupled_rmsnorm(h_nl, h_c, self.nl_in_gain[li], self.c_in_gain[li])
            if self.is_lin_flags[li] == 0:
                ao_nl, _ = layer.self_attn(hidden_states=t_nl, position_embeddings=pos_emb, attention_mask=None)
                h_nl = h_nl + ao_nl
            else:
                h_nl = h_nl + layer.linear_attn(t_nl)
                gsl = self.gdn_slices[li]
                if gsl is not None:
                    t_c_g = t_c.to(self.dtype)
                    qkv = F.linear(t_c_g, gsl["qkv"]).transpose(1, 2)  # [B, conv_c, T]
                    cdim = qkv.shape[1]
                    qkv_pad = F.pad(qkv, (3, 0))
                    conv_out = F.silu(F.conv1d(qkv_pad, gsl["conv_w"], groups=cdim)).transpose(1, 2)
                    kd = self.ex_k * self.hd
                    vd = self.ex_v * self.hd
                    q_s, k_s, v_s = torch.split(conv_out, [kd, kd, vd], dim=-1)
                    q_s = q_s.view(bsz, seqlen, self.ex_k, self.hd)
                    k_s = k_s.view(bsz, seqlen, self.ex_k, self.hd)
                    v_s = v_s.view(bsz, seqlen, self.ex_v, self.hd)
                    z_s = F.linear(t_c_g, gsl["Z"]).view(bsz, seqlen, self.ex_v, self.hd)
                    beta = torch.sigmoid(F.linear(t_c_g, gsl["B"]))
                    g = -gsl["A_log"].float().exp() * F.softplus(F.linear(t_c_g, gsl["A"]).float() + gsl["dt_bias"].float())
                    if self.ex_v // self.ex_k > 1:
                        rep = self.ex_v // self.ex_k
                        q_s = q_s.repeat_interleave(rep, dim=2)
                        k_s = k_s.repeat_interleave(rep, dim=2)
                    core_out, _ = torch_chunk_gated_delta_rule(
                        q_s, k_s, v_s, g=g, beta=beta, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=True
                    )
                    # Apply exact Qwen3_5RMSNormGated per head
                    core_f = core_out.reshape(-1, self.hd)
                    z_f = z_s.reshape(-1, self.hd)
                    normed = layer.linear_attn.norm(core_f, z_f).view(bsz, seqlen, vd)
                    h_c = h_c + F.linear(normed, gsl["O"]).to(self.c_dtype)

            t_nl2, t_c2 = self._coupled_rmsnorm(h_nl, h_c, self.nl_post_gain[li], self.c_post_gain[li])
            h_nl = h_nl + layer.mlp(t_nl2)

            msl = self.mlp_slices[li]
            if msl is not None:
                G_c, U_c, D_c = msl
                act = F.silu(F.linear(t_c2, G_c)) * F.linear(t_c2, U_c)
                h_c = h_c + F.linear(act, D_c)

        if logits_to_keep > 0:
            h_nl = h_nl[:, -logits_to_keep:, :]
            h_c = h_c[:, -logits_to_keep:, :]
        f_nl, f_c = self._coupled_rmsnorm(h_nl, h_c, self.nl_final_gain, self.c_final_gain)
        logits = self.base.lm_head(f_nl)
        # Schedule-S1 exact pairwise reduction on the 12 differential readout pairs!
        pos_v = f_c[..., self.out_pos_idx].float() * self.out_emb_val.float()
        neg_v = f_c[..., self.out_neg_idx].float() * self.out_emb_val.float()
        delta_pair_f32 = pos_v + neg_v
        delta_pair = delta_pair_f32.to(logits.dtype)
        logits[..., self.out_vids] = logits[..., self.out_vids] + delta_pair
        if return_circuit_delta:
            max_abs_dz_circ = float(delta_pair_f32.abs().max().item()) if delta_pair_f32.numel() > 0 else 0.0
            return logits, max_abs_dz_circ
        return logits

    @torch.no_grad()
    def generate_greedy(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 16,
        eos_token_id: Optional[Union[int, Sequence[int]]] = None,
        stop_on_circuit_disengage: bool = False,
    ) -> Tuple[torch.Tensor, List[float]]:
        """Greedy autoregressive decoding returning `(generated_ids, step_deltas)`.

        `generated_ids` has shape `(batch, seq_len + num_emitted)` (prompt + new tokens), and
        `step_deltas` contains the exact per-step `max_abs_dz_circ` from the differential
        `(out_pos, out_neg)` circuit readout head for each emitted token
        (`len(step_deltas) == generated_ids.shape[1] - input_ids.shape[1]`).

        When `stop_on_circuit_disengage=True`, decoding halts as soon as the circuit transitions
        from active (`dz > 0.5`) back to inactive (`dz <= 0.5`), before emitting a continuation
        token (default `False`).
        """
        return _greedy_decode_sidecar(
            self,
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            eos_token_id=eos_token_id,
            stop_on_circuit_disengage=stop_on_circuit_disengage,
        )
