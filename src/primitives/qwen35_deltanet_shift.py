"""Exact SiLU-antisymmetric Qwen3_5GatedDeltaNet causal shift-register compiler (delays delta in {1, 2, 3})."""
from typing import Dict, List, Tuple
import torch
import torch.nn.functional as F

EXTRA_K_HEADS = 3
EXTRA_V_HEADS = 6
HEAD_DIM = 128
CONV_K = 4


class GatedDeltaShiftCompiler:
    """Compiles exact memoryless (e^g = 0, beta = 1) SiLU-antisymmetric shift groups into 3 appended K-heads (+6 V-heads)."""

    def __init__(self, d_model: int, d_ref_all: int, is_linear_layer: bool = True):
        self.d_model = d_model
        self.d_ref_all = d_ref_all
        self.is_linear_layer = is_linear_layer
        self.active = False
        self.used_deltas: List[int] = []

        self.Q = torch.zeros((EXTRA_K_HEADS * HEAD_DIM, d_model), dtype=torch.float64)
        self.K = torch.zeros((EXTRA_K_HEADS * HEAD_DIM, d_model), dtype=torch.float64)
        self.V = torch.zeros((EXTRA_V_HEADS * HEAD_DIM, d_model), dtype=torch.float64)
        self.conv_Q = torch.zeros((EXTRA_K_HEADS * HEAD_DIM, 1, CONV_K), dtype=torch.float64)
        self.conv_K = torch.zeros((EXTRA_K_HEADS * HEAD_DIM, 1, CONV_K), dtype=torch.float64)
        self.conv_V = torch.zeros((EXTRA_V_HEADS * HEAD_DIM, 1, CONV_K), dtype=torch.float64)
        self.Z = torch.zeros((EXTRA_V_HEADS * HEAD_DIM, d_model), dtype=torch.float64)
        self.B = torch.zeros((EXTRA_V_HEADS, d_model), dtype=torch.float64)
        self.A = torch.zeros((EXTRA_V_HEADS, d_model), dtype=torch.float64)
        self.dt_bias = torch.full((EXTRA_V_HEADS,), 10.0, dtype=torch.float64)
        self.A_log = torch.full((EXTRA_V_HEADS,), 10.0, dtype=torch.float64)
        # O_raw stores pre-norm.weight coefficients; divide col (vh*128 + c) by gdn.norm.weight[c] at graft time!
        self.O_raw = torch.zeros((d_model, EXTRA_V_HEADS * HEAD_DIM), dtype=torch.float64)

    def add_shift_group(
        self,
        delta: int,
        f_ref_out: int,
        payload_pairs: List[Tuple[Dict[int, float], Dict[int, float]]],
    ) -> None:
        """
        Shift R_CIRC -> f_ref_out and each (src_lincomb, dst_lincomb) by exact causal delay `delta` in {1, 2, 3}.
        All pairs in this delay share a single V-head (vh = 2*(delta-1)), cancelling both RMSNormGated(t)
        and source-token input_layernorm(t - delta) identically!
        """
        assert self.is_linear_layer, "Cannot add GatedDeltaNet shift group to a full_attention layer!"
        assert delta in (1, 2, 3), f"Invalid conv1d delay delta={delta} (must be 1, 2, or 3)!"
        assert delta not in self.used_deltas, f"Delay delta={delta} already allocated in this layer!"
        assert 1 + len(payload_pairs) <= HEAD_DIM // 2, f"Too many pairs ({1 + len(payload_pairs)} > 64) for 1 V-head!"
        self.used_deltas.append(delta)
        self.active = True

        kh = delta - 1
        vh = 2 * kh
        tap = CONV_K - 1 - delta

        q_row = kh * HEAD_DIM + 0
        self.Q[q_row, self.d_ref_all] = 16.0
        self.K[q_row, self.d_ref_all] = 16.0
        self.conv_Q[q_row, 0, CONV_K - 1] = 1.0
        self.conv_K[q_row, 0, CONV_K - 1] = 1.0
        self.B[vh, self.d_ref_all] = 512.0

        all_items = [({self.d_ref_all: 1.0}, {f_ref_out: 1.0})] + list(payload_pairs)
        v_base = vh * HEAD_DIM
        for s_idx, (src_lc, dst_lc) in enumerate(all_items):
            c0, c1 = 2 * s_idx, 2 * s_idx + 1
            for w_in, coeff in src_lc.items():
                self.V[v_base + c0, w_in] += 0.5 * coeff
                self.V[v_base + c1, w_in] -= 0.5 * coeff
            self.conv_V[v_base + c0, 0, tap] = 1.0
            self.conv_V[v_base + c1, 0, tap] = 1.0
            self.Z[v_base + c0, self.d_ref_all] = 4.0
            self.Z[v_base + c1, self.d_ref_all] = 4.0
            for w_out, coeff in dst_lc.items():
                self.O_raw[w_out, v_base + c0] += 0.0625 * coeff
                self.O_raw[w_out, v_base + c1] -= 0.0625 * coeff


@torch.no_grad()
def forward_deltanet_shift_sim(
    h_in: torch.Tensor,
    QT: torch.Tensor,
    KT: torch.Tensor,
    VT: torch.Tensor,
    cQ: torch.Tensor,
    cK: torch.Tensor,
    cV: torch.Tensor,
    ZT: torch.Tensor,
    BT: torch.Tensor,
    OT: torch.Tensor,
    norm_w: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Exact replica of Qwen3_5GatedDeltaNet forward pass on the 3 appended K-heads (+6 V-heads) in target dtype."""
    dt = h_in.dtype
    T = h_in.shape[0]
    q = (h_in @ QT).T.unsqueeze(0)  # [1, 384, T]
    k = (h_in @ KT).T.unsqueeze(0)
    v = (h_in @ VT).T.unsqueeze(0)

    q = F.silu(F.conv1d(F.pad(q, (CONV_K - 1, 0)), cQ, groups=EXTRA_K_HEADS * HEAD_DIM)).squeeze(0).T
    k = F.silu(F.conv1d(F.pad(k, (CONV_K - 1, 0)), cK, groups=EXTRA_K_HEADS * HEAD_DIM)).squeeze(0).T
    v = F.silu(F.conv1d(F.pad(v, (CONV_K - 1, 0)), cV, groups=EXTRA_V_HEADS * HEAD_DIM)).squeeze(0).T

    q = q.view(T, EXTRA_K_HEADS, HEAD_DIM).repeat_interleave(2, dim=1).float()
    k = k.view(T, EXTRA_K_HEADS, HEAD_DIM).repeat_interleave(2, dim=1).float()
    v = v.view(T, EXTRA_V_HEADS, HEAD_DIM).float()

    q_hat = q * torch.rsqrt(q.pow(2).sum(dim=-1, keepdim=True) + eps) * (HEAD_DIM ** -0.5)
    k_hat = k * torch.rsqrt(k.pow(2).sum(dim=-1, keepdim=True) + eps)
    beta = torch.sigmoid((h_in @ BT).float()).unsqueeze(-1)  # [T, 6, 1]
    # Memoryless reset (dt_bias=10, A_log=10 -> exp(g) = exp(-exp(10)*10) = 0.0 identically!)
    qk_dot = (q_hat * k_hat).sum(dim=-1, keepdim=True)
    core = (qk_dot * beta * v).to(dt)  # [T, 6, 128]

    z = (h_in @ ZT).view(T, EXTRA_V_HEADS, HEAD_DIM)
    cf = core.float()
    var = cf.pow(2).mean(dim=-1, keepdim=True)
    normed = norm_w * (cf * torch.rsqrt(var + eps)).to(dt)
    gated = (normed * F.silu(z.float())).to(dt).view(T, EXTRA_V_HEADS * HEAD_DIM)
    return gated @ OT
