"""Architecture-general, BF16-exact, RMSNorm-invariant Mellin-SwiGLU & Indefinite-RoPE primitives."""
import math
from typing import Dict, List, Tuple
import torch


class MellinSwiGLUBank:
    """Compiles bias-free, RMSNorm-invariant digital & arithmetic gates into SwiGLU MLP slices."""

    def __init__(
        self,
        d_model: int,
        pass_delta: float = 0.55,
        step_delta: float = 0.55,
        ks_pass_max: int = 9,
        ks_step_max: int = 21,
        step_beta: float = 32.0,
        step_out_scale: float = 1e-6,
        mgated_suppress: float = 256.0,
    ):
        self.d_model = d_model
        self.pass_delta = pass_delta
        self.step_delta = step_delta
        self.step_beta = step_beta
        self.step_out_scale = step_out_scale
        self.mgated_suppress = mgated_suppress
        ks_pass = torch.arange(-10, ks_pass_max, dtype=torch.float64)
        self.pass_alphas = torch.exp(ks_pass * pass_delta)
        self.pass_w = 12.0 * pass_delta / (math.pi ** 2)

        ks_step = torch.arange(-18, ks_step_max, dtype=torch.float64)
        self.step_alphas = torch.exp(ks_step * step_delta)
        self.step_w = 12.0 * step_delta / (math.pi ** 2)

        self.gate_rows: List[torch.Tensor] = []
        self.up_rows: List[torch.Tensor] = []
        self.down_cols: List[torch.Tensor] = []

    @property
    def num_neurons(self) -> int:
        return len(self.gate_rows)

    def add_raw_neuron(
        self,
        gate_map: Dict[int, float],
        up_map: Dict[int, float],
        down_map: Dict[int, float],
    ) -> None:
        g = torch.zeros(self.d_model, dtype=torch.float64)
        u = torch.zeros(self.d_model, dtype=torch.float64)
        d = torch.zeros(self.d_model, dtype=torch.float64)
        for idx, val in gate_map.items():
            g[idx] += float(val)
        for idx, val in up_map.items():
            u[idx] += float(val)
        for idx, val in down_map.items():
            d[idx] += float(val)
        self.gate_rows.append(g)
        self.up_rows.append(u)
        self.down_cols.append(d)

    def add_mellin_pass(
        self,
        d_ref_or_bin: int,
        val_lincomb: Dict[int, float],
        out_lincomb: Dict[int, float],
        ks_pass_max: int | None = None,
    ) -> None:
        """
        Given RMSNorm-scaled ref_tilde = b * lam (b = 1) and val_tilde = (sum_j c_j x_j) * lam,
        outputs exact (sum_j c_j x_j) into out_lincomb, invariant to RMSNorm factor lam > 0.
        """
        alphas = (
            self.pass_alphas
            if ks_pass_max is None
            else torch.exp(torch.arange(-10, ks_pass_max, dtype=torch.float64) * self.pass_delta)
        )
        w = self.pass_w
        for idx_k, alpha in enumerate(alphas.tolist()):
            wk = w if idx_k % 2 == 0 else w * 1.0035
            g_map = {d_ref_or_bin: -alpha}
            u_map = {idx: -alpha * coeff for idx, coeff in val_lincomb.items()}
            d_map = {idx: wk * coeff for idx, coeff in out_lincomb.items()}
            self.add_raw_neuron(g_map, u_map, d_map)

    def add_mgated_pass(
        self,
        gate_off_lincomb: Dict[int, float],
        d_ref_one: int,
        val_lincomb: Dict[int, float],
        out_lincomb: Dict[int, float],
        off_suppress: float | None = None,
        ks_pass_max: int | None = None,
    ) -> None:
        sup = self.mgated_suppress if off_suppress is None else off_suppress
        alphas = (
            self.pass_alphas
            if ks_pass_max is None
            else torch.exp(torch.arange(-10, ks_pass_max, dtype=torch.float64) * self.pass_delta)
        )
        w = self.pass_w
        for idx_k, alpha in enumerate(alphas.tolist()):
            wk = w if idx_k % 2 == 0 else w * 1.0035
            g_map: Dict[int, float] = {d_ref_one: -alpha}
            for idx, coeff in gate_off_lincomb.items():
                eff_idx = 1 if (idx == 0 and d_ref_one == 0) else idx
                g_map[eff_idx] = g_map.get(eff_idx, 0.0) - sup * coeff
            u_map = {idx: -alpha * coeff for idx, coeff in val_lincomb.items()}
            d_map = {idx: wk * coeff for idx, coeff in out_lincomb.items()}
            self.add_raw_neuron(g_map, u_map, d_map)

    def add_step_stage1(
        self,
        ineq_lincomb: Dict[int, float],
        d_pre_out: int,
        beta: float | None = None,
        out_scale: float | None = None,
    ) -> None:
        b = self.step_beta if beta is None else beta
        sc = self.step_out_scale if out_scale is None else out_scale
        g_map = {idx: b * coeff for idx, coeff in ineq_lincomb.items()}
        u_map = {idx: b * coeff for idx, coeff in ineq_lincomb.items()}
        d_map = {d_pre_out: sc}
        self.add_raw_neuron(g_map, u_map, d_map)

    def add_step_stage2(
        self,
        d_pre_in: int,
        out_lincomb: Dict[int, float],
        ks_step_max: int | None = None,
        ks_step_min: int = -18,
    ) -> None:
        alphas = (
            self.step_alphas
            if (ks_step_max is None and ks_step_min == -18)
            else torch.exp(torch.arange(ks_step_min, ks_step_max or 21, dtype=torch.float64) * self.step_delta)
        )
        w = self.step_w
        for idx_k, alpha in enumerate(alphas.tolist()):
            wk = w if idx_k % 2 == 0 else w * 1.0035
            g_map = {d_pre_in: -alpha}
            u_map = {d_pre_in: -alpha}
            d_map = {idx: wk * coeff for idx, coeff in out_lincomb.items()}
            self.add_raw_neuron(g_map, u_map, d_map)

    def materialize(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not self.gate_rows:
            z = torch.zeros((0, self.d_model), dtype=torch.float64)
            return z, z, z.T
        G = torch.stack(self.gate_rows, dim=0)   # [N, d_model]
        U = torch.stack(self.up_rows, dim=0)     # [N, d_model]
        D = torch.stack(self.down_cols, dim=1)   # [d_model, N]
        return G, U, D


@torch.no_grad()
def synthesize_indefinite_rope_kernel(
    rotary_dim: int,
    rope_theta: float,
    max_delta: int = 1024,
    l1_cap: float = 8.5,
    steps: int = 1500,
) -> Tuple[torch.Tensor, torch.Tensor, dict]:
    """
    Analytical zero-autograd Chebyshev synthesis of bounded-L1 Indefinite RoPE Kernel weights w_m
    (m=0..rotary_dim//2 - 1) from (rotary_dim, rope_theta) alone (zero model weights, zero data):
    S(0) = sum_m w_m = +1.0 and max_{1 <= d <= max_delta} sum_m w_m cos(d * inv_freq_m) < -0.30,
    with ||w||_1 <= ~8.8 so QK dot products remain exact in native BF16.
    """
    half = rotary_dim // 2
    m = torch.arange(0, half, dtype=torch.float64)
    inv_freq = 1.0 / (rope_theta ** (2.0 * m / rotary_dim))
    deltas = torch.arange(1, max_delta + 1, dtype=torch.float64)
    C = torch.cos(torch.outer(deltas, inv_freq))

    w = torch.ones(half, dtype=torch.float64) / half
    m1 = torch.zeros_like(w)
    m2 = torch.zeros_like(w)
    for t in range(1, steps + 1):
        p = torch.softmax((C @ w) * 60.0, dim=0)
        excess = float((w.abs().sum() - l1_cap).clamp(min=0.0).item())
        g = C.T @ p + (0.5 * excess) * torch.sign(w)
        g = g - g.mean()
        m1 = 0.9 * m1 + 0.1 * g
        m2 = 0.999 * m2 + 0.001 * (g * g)
        step = (m1 / (1.0 - 0.9 ** t)) / ((m2 / (1.0 - 0.999 ** t)).sqrt() + 1e-8)
        w = w - 0.008 * step
        w = w - (w.sum() - 1.0) / half

    w_eff = w.clone()
    vals = C @ w_eff
    info = {
        "S_0": float(w_eff.sum().item()),
        "max_S_other": float(vals.max().item()),
        "w_l1": float(w_eff.abs().sum().item()),
    }
    return w_eff, inv_freq, info


def make_rope_qk_pair(
    w_eff: torch.Tensor,
    inv_freq: torch.Tensor,
    target_back_offset: int,
    head_dim: int,
    gain: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Construct (q_head, k_head) in R^{head_dim} using HF rotate_half layout [x1, x2]
    so RoPE(q_head, t_q) . RoPE(k_head, t_k) = gain^2 * S(t_q - t_k - target_back_offset).
    Supports partial_rotary_factor <= 1.0 automatically (rotary_dim = 2 * len(w_eff) <= head_dim).
    """
    half = w_eff.shape[0]
    rotary_dim = 2 * half
    q = torch.zeros(head_dim, dtype=torch.float64)
    k = torch.zeros(head_dim, dtype=torch.float64)
    for i in range(half):
        wi = float(w_eff[i].item())
        mag = math.sqrt(abs(wi)) * gain
        sgn = 1.0 if wi >= 0.0 else -1.0
        # Under HF rotate_half: R(t) [a, b] = [a cos(wt) - b sin(wt), b cos(wt) + a sin(wt)].
        # With k = [sgn*mag, 0], R(t_k) k = sgn*mag * [cos(w t_k), sin(w t_k)].
        # To peak at t_q - t_k = d0, we want R(t_q) q = mag * [cos(w(t_q - d0)), sin(w(t_q - d0))],
        # which at t_q = 0 equals mag * [cos(-w d0), sin(-w d0)] = mag * [cos(w d0), -sin(w d0)]!
        ang = float(target_back_offset) * float(inv_freq[i].item())
        q[i] = mag * math.cos(ang)
        q[i + half] = -mag * math.sin(ang)
        k[i] = sgn * mag
        k[i + half] = 0.0
    return q, k


class PreStepRingPool:
    """Manages positive-coherent pre-step wires (either 5-step -31/32 decaying ring or write-once virgin pool)."""

    def __init__(self, pool_wires: List[int], d_ref_one: int, write_once: bool = False):
        self.pool_wires = list(pool_wires)
        self.d_ref_one = d_ref_one
        self.write_once = write_once
        self.avail_at: Dict[int, int] = {w: 0 for w in self.pool_wires}

    def alloc(
        self,
        layer_idx: int,
        gate_off_lincomb: Dict[int, float],
        banks: List[MellinSwiGLUBank],
        decay_steps: int = 5,
    ) -> int:
        for w in self.pool_wires:
            if self.avail_at[w] <= layer_idx:
                if self.write_once:
                    self.avail_at[w] = 999999
                    return w
                for step in range(1, decay_steps + 1):
                    li = layer_idx + step
                    if li < len(banks):
                        banks[li].add_mgated_pass(
                            gate_off_lincomb=gate_off_lincomb,
                            d_ref_one=self.d_ref_one,
                            val_lincomb={w: -0.96875},
                            out_lincomb={w: 1.0},
                        )
                self.avail_at[w] = layer_idx + decay_steps + 1
                return w
        raise RuntimeError(f"PreStepRingPool exhausted at layer {layer_idx}! Increase pool size ({len(self.pool_wires)}).")


class GQAAttnCompiler:
    """Compiles exact Disjoint-Class Self-Sink RoPE Q, K, V, O slices for GQA layers."""

    def __init__(
        self,
        d_model: int,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        w_eff: torch.Tensor,
        inv_freq: torch.Tensor,
        attn_scale: float,
        d_ref_all: int,
        peak_logit: float = 240.0,
    ):
        self.d_model = d_model
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.n_rep = num_q_heads // num_kv_heads
        self.head_dim = head_dim
        self.w_eff = w_eff
        self.inv_freq = inv_freq
        self.d_ref_all = d_ref_all
        self.gain = math.sqrt(peak_logit / attn_scale)
        self.q_neg1, self.k_base = make_rope_qk_pair(w_eff, inv_freq, -1, head_dim, self.gain)
        self.used_kv_heads: List[int] = []
        self.Q = torch.zeros((num_q_heads * head_dim, d_model), dtype=torch.float64)
        self.K = torch.zeros((num_kv_heads * head_dim, d_model), dtype=torch.float64)
        self.V = torch.zeros((num_kv_heads * head_dim, d_model), dtype=torch.float64)
        self.O = torch.zeros((d_model, num_q_heads * head_dim), dtype=torch.float64)

    def add_kv_group(
        self,
        kv_h: int,
        src_lincomb: Dict[int, float],
        payload_lincombs: List[Dict[int, float]],
        queries: List[Tuple[Dict[int, float], int, List[Dict[int, float]]]],
    ) -> None:
        """
        queries: list of (query_lincomb, back_offset_d0, out_lincombs_per_payload_item) for up to n_rep Q-heads.
        """
        assert kv_h not in self.used_kv_heads, f"KV head {kv_h} already used in this layer!"
        assert len(payload_lincombs) <= self.head_dim, "Payload exceeds head_dim!"
        assert len(queries) <= self.n_rep, f"Too many queries ({len(queries)} > {self.n_rep}) for 1 KV group!"
        self.used_kv_heads.append(kv_h)

        ks = kv_h * self.head_dim
        for d in range(self.head_dim):
            kb = float(self.k_base[d].item())
            if kb != 0.0:
                for w_idx, c in src_lincomb.items():
                    self.K[ks + d, w_idx] += kb * c

        for s_idx, p_map in enumerate(payload_lincombs):
            for w_idx, c in p_map.items():
                self.V[ks + s_idx, w_idx] += c

        for r, (q_map, d0, out_maps) in enumerate(queries):
            assert len(out_maps) == len(payload_lincombs)
            q_h = kv_h * self.n_rep + r
            qs = q_h * self.head_dim
            q_d0, _ = make_rope_qk_pair(self.w_eff, self.inv_freq, d0, self.head_dim, self.gain)
            diff_q = q_d0 - self.q_neg1
            for d in range(self.head_dim):
                qn = float(self.q_neg1[d].item())
                dq = float(diff_q[d].item())
                if qn != 0.0:
                    self.Q[qs + d, self.d_ref_all] += qn
                if dq != 0.0:
                    for w_idx, c in q_map.items():
                        self.Q[qs + d, w_idx] += dq * c
            for s_idx, o_map in enumerate(out_maps):
                for w_idx, c in o_map.items():
                    self.O[w_idx, qs + s_idx] += c
