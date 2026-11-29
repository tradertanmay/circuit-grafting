"""Core IR, Backbone/Tokenizer Introspection, and Sublayer-Tick ASAP Scheduler.

Provides symbolic wire allocation, automatic BPE vocabulary & chunk-composition discovery,
sublayer-tick ASAP topological scheduling (`l_mlp = tick // 2`, `l_attn = (tick + 1) // 2`),
and automatic multi-hop routing lowering onto unmodified `mellin_primitives.py` and
`qwen35_deltanet_shift.py`.
"""
from __future__ import annotations

import contextlib
import hashlib
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch
from safetensors.torch import save_file

# Locate unmodified Table-17 primitive files in both repo checkout (src/primitives)
# and wheel installs (circuit_grafting/primitives).
_PRIM_DIR = Path(__file__).resolve().parents[2] / "primitives"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# Verify byte-identity of underlying analytical primitive modules
assert _sha256(_PRIM_DIR / "mellin_primitives.py") == "142215579efda6af106b0dd22f66422a4d2cde8b97c35893896b8a44ed4b547d"
assert _sha256(_PRIM_DIR / "qwen35_deltanet_shift.py") == "185c5bea5ab0e48b35e40810f6bee418a2b8508d509f6a200a07e3be1fc7883d"

if (__package__ or "").startswith("circuit_grafting."):
    from ...primitives.mellin_primitives import (
        GQAAttnCompiler,
        MellinSwiGLUBank,
        PreStepRingPool,
        synthesize_indefinite_rope_kernel,
    )
    from ...primitives.qwen35_deltanet_shift import (
        EXTRA_K_HEADS,
        EXTRA_V_HEADS,
        GatedDeltaShiftCompiler,
        HEAD_DIM as GDN_HEAD_DIM,
    )
else:
    if str(_PRIM_DIR) not in sys.path:
        sys.path.insert(0, str(_PRIM_DIR))
    from mellin_primitives import (  # noqa: E402
        GQAAttnCompiler,
        MellinSwiGLUBank,
        PreStepRingPool,
        synthesize_indefinite_rope_kernel,
    )
    from qwen35_deltanet_shift import (  # noqa: E402
        EXTRA_K_HEADS,
        EXTRA_V_HEADS,
        GatedDeltaShiftCompiler,
        HEAD_DIM as GDN_HEAD_DIM,
    )


@dataclass(frozen=True)
class DeclarativeArithmeticSpec:
    """High-level declarative specification for bounded integer arithmetic synthesis."""

    max_digits: int = 6
    mul_max_deg: int = 5
    ops: Tuple[str, ...] = ("+", "-", "*")
    pass_delta: float = 0.55
    step_delta: float = 0.55
    untied_logit_boost: float = 12000.0
    ssa_pre_step_pool: Optional[bool] = None  # None -> auto (SSA write-once for GDN, ring reuse for GQA)


@dataclass(frozen=True)
class BackboneProfile:
    """Architecture parameters introspected automatically from a HuggingFace PretrainedConfig."""

    num_layers: int
    hidden_size: int
    vocab_size: int
    routing_kind: str  # "rope_gqa" | "gated_deltanet"
    shift_allowed_layers: Tuple[int, ...]
    max_shift_hop: int
    max_channels_per_hop: int
    tie_word_embeddings: bool
    rmsnorm_unit_offset: bool
    m0: float
    num_q_heads: int = 0
    num_kv_heads: int = 0
    head_dim: int = 64
    rotary_dim: int = 64
    rope_theta: float = 10000.0
    attn_scale: float = 0.125
    max_kv_groups_per_layer: int = 5

    @classmethod
    def from_config(cls, config) -> "BackboneProfile":
        cfg = getattr(config, "text_config", config)
        num_layers = int(cfg.num_hidden_layers)
        hidden_size = int(cfg.hidden_size)
        vocab_size = int(cfg.vocab_size)
        tie_emb = bool(getattr(cfg, "tie_word_embeddings", getattr(config, "tie_word_embeddings", False)))
        layer_types = getattr(cfg, "layer_types", None)

        if (layer_types and "linear_attention" in layer_types) or hasattr(cfg, "linear_num_key_heads"):
            if layer_types:
                allowed = tuple(i for i, lt in enumerate(layer_types) if lt == "linear_attention")
            else:
                allowed = tuple(range(num_layers))
            conv_k = int(getattr(cfg, "linear_conv_kernel_dim", 4))
            k_hd = int(getattr(cfg, "linear_key_head_dim", GDN_HEAD_DIM))
            return cls(
                num_layers=num_layers,
                hidden_size=hidden_size,
                vocab_size=vocab_size,
                routing_kind="gated_deltanet",
                shift_allowed_layers=allowed,
                max_shift_hop=conv_k - 1,
                max_channels_per_hop=(k_hd // 2) - 1,
                tie_word_embeddings=True if tie_emb else False,
                rmsnorm_unit_offset=True,
                m0=2.0 ** -9,
                head_dim=k_hd,
            )

        n_q = int(cfg.num_attention_heads)
        n_kv = int(getattr(cfg, "num_key_value_heads", n_q))
        hd = int(getattr(cfg, "head_dim", hidden_size // n_q))
        rope_p = getattr(cfg, "rope_parameters", None) or getattr(cfg, "rope_scaling", None) or {}
        theta = getattr(cfg, "rope_theta", None)
        if theta is None:
            theta = rope_p.get("rope_theta", 10000.0)
        partial = getattr(cfg, "partial_rotary_factor", None)
        if partial is None:
            partial = rope_p.get("partial_rotary_factor", 1.0)
        rot_dim = int(round(hd * float(partial)))
        attn_sc = float(getattr(cfg, "attention_multiplier", 1.0 / math.sqrt(hd)))
        return cls(
            num_layers=num_layers,
            hidden_size=hidden_size,
            vocab_size=vocab_size,
            routing_kind="rope_gqa",
            shift_allowed_layers=tuple(range(num_layers)),
            max_shift_hop=64,
            max_channels_per_hop=hd - 1,
            tie_word_embeddings=tie_emb,
            rmsnorm_unit_offset=False,
            m0=0.0625,
            num_q_heads=n_q,
            num_kv_heads=n_kv,
            head_dim=hd,
            rotary_dim=rot_dim,
            rope_theta=float(theta),
            attn_scale=attn_sc,
            max_kv_groups_per_layer=5,
        )


def enumerate_compositions(max_digits: int, max_chunk: int) -> List[Tuple[int, ...]]:
    """Enumerate all canonical chunk-length compositions `(c_1, ..., c_r)` with `1 <= sum c_i <= max_digits`."""
    pats: List[Tuple[int, ...]] = []

    def _rec(cur: List[int], total: int) -> None:
        if 1 <= total <= max_digits:
            pats.append(tuple(cur))
        if total == max_digits:
            return
        for c in range(1, min(max_chunk, max_digits - total) + 1):
            cur.append(c)
            _rec(cur, total + c)
            cur.pop()

    _rec([], 0)
    return pats


@dataclass
class Wire:
    """Symbolic SSA / versioned accumulator wire handle (eliminates manual integer wire IDs)."""

    name: str
    wid: int
    ready_tick: int = 0
    last_read_tick: int = 0

    def __hash__(self) -> int:
        return self.wid

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Wire) and self.wid == other.wid


@dataclass
class AutoNumericLexer:
    """Automatic BPE numeric/operator vocabulary analyzer and Layer-0 tag builder."""

    vocab_size: int
    max_chunk_len: int
    space_id: int
    minus_bare_id: int
    minus_space_id: Optional[int]
    num_tokens: Dict[Tuple[int, int, int, int], int]
    id_to_num: Dict[int, Tuple[int, int, int, int]]
    plus_ids: List[int]
    minus_ids: List[int]
    mul_ids: List[int]
    eq_ids: List[int]
    space_ids: List[int]
    compositions: List[Tuple[int, ...]]
    route_pairs: List[Tuple[int, int]]
    wires: Dict[str, Wire]
    in_dig_wires: List[Wire]
    in_bit_wires: List[Wire]
    out_pos_wires: List[Wire]
    out_neg_wires: List[Wire]
    E_base: torch.Tensor

    @classmethod
    def from_tokenizer(
        cls,
        tokenizer,
        dag: "UnifiedDAGCompiler",
        spec: DeclarativeArithmeticSpec,
        profile: BackboneProfile,
    ) -> "AutoNumericLexer":
        vocab = tokenizer.get_vocab()
        vocab_size = max(max(vocab.values()) + 1, len(tokenizer), profile.vocab_size)
        num_tokens: Dict[Tuple[int, int, int, int], int] = {}
        id_to_num: Dict[int, Tuple[int, int, int, int]] = {}
        plus_ids, minus_ids, mul_ids, eq_ids, space_ids = [], [], [], [], []
        minus_bare_id: Optional[int] = None
        minus_space_id: Optional[int] = None
        space_id: Optional[int] = None

        for tok_str, tid in vocab.items():
            dec = tokenizer.decode([tid], clean_up_tokenization_spaces=False)
            if dec and all("0" <= ch <= "9" for ch in dec) and 1 <= len(dec) <= 3:
                if not tok_str.startswith(("Ġ", "▁", " ")):
                    L = len(dec)
                    pad = dec.zfill(3)
                    key = (L, int(pad[0]), int(pad[1]), int(pad[2]))
                    if key not in num_tokens:
                        num_tokens[key] = tid
                        id_to_num[tid] = key
            if dec == " ":
                space_ids.append(tid)
                if tok_str in ("Ġ", "▁", " "):
                    space_id = tid
            elif dec in ("+", " +"):
                plus_ids.append(tid)
            elif dec in ("-", " -"):
                minus_ids.append(tid)
                if dec == "-" and not tok_str.startswith(("Ġ", "▁")):
                    minus_bare_id = tid
                elif dec == " -":
                    minus_space_id = tid
            elif dec in ("*", " *", "×", " ×"):
                mul_ids.append(tid)
            elif dec in ("=", " ="):
                eq_ids.append(tid)

        if space_id is None and space_ids:
            space_id = space_ids[0]
        assert space_id is not None and minus_bare_id is not None

        has_3 = all((3, i // 100, (i // 10) % 10, i % 10) in num_tokens for i in range(1000))
        has_2 = all((2, 0, i // 10, i % 10) in num_tokens for i in range(100))
        has_1 = all((1, 0, 0, i) in num_tokens for i in range(10))
        assert has_1, "Tokenizer lacks canonical single ASCII digits 0..9"
        probe_toks = tokenizer.encode("123456", add_special_tokens=False)
        max_chunk_len = 3 if (has_3 and has_2 and len(probe_toks) < 6) else 1
        if max_chunk_len == 1:
            num_tokens = {k: v for k, v in num_tokens.items() if k[0] == 1}
            id_to_num = {tid: k for tid, k in id_to_num.items() if k[0] == 1}

        compositions = enumerate_compositions(spec.max_digits, max_chunk_len)
        route_pairs = sorted({(i, sum(pat[:i])) for pat in compositions for i in range(len(pat))})

        # Allocate symbolic Layer-0 wires via DAG (R_ONE=0, R_GATE=1 already registered)
        w: Dict[str, Wire] = {"R_ONE": dag.r_one, "R_GATE": dag.r_gate}
        base_names = [
            "IS_NUM", "NOT_NUM", "OP_ADD", "OP_SUB_CAND", "NOT_SUB_CAND", "OP_MUL",
            "MINUS_SPACED", "IS_BARE_MINUS", "IS_SPACE", "NOT_SPACE",
            "IS_EQ", "NOT_EQ", "EQ_NEEDS_SPACE",
            "BAD_PRE_NUM", "BAD_PRE_SMINUS", "IS_CHAIN_OP",
            "IS_OUT_TOK", "NOT_OUT_TOK",
        ]
        for nm in base_names:
            w[nm] = dag.alloc_input_wire(nm)

        in_dig_wires = [dag.alloc_input_wire(f"IN_D{j}") for j in range(max_chunk_len)]
        in_bit_wires: List[Wire] = []
        if max_chunk_len > 1:
            w["NUM_LEN"] = dag.alloc_input_wire("NUM_LEN")
            w["IS_1DIG"] = dag.alloc_input_wire("IS_1DIG")
        else:
            in_bit_wires = [dag.alloc_input_wire(f"IN_BIT_{u}") for u in range(4)]

        out_pos_wires: List[Wire] = []
        out_neg_wires: List[Wire] = []
        if profile.tie_word_embeddings:
            # Allocate differential (+254, -256) tied readout pairs for space, minus, and output chunks
            assert max_chunk_len == 1, "Differential tied readout requires O(1) output chunk lexicon"
            for nm in ["OUT_SP", "OUT_MIN"] + [f"OUT_D{d}" for d in range(10)]:
                out_pos_wires.append(dag.alloc_input_wire(f"{nm}_POS"))
            for nm in ["OUT_SP", "OUT_MIN"] + [f"OUT_D{d}" for d in range(10)]:
                out_neg_wires.append(dag.alloc_input_wire(f"{nm}_NEG"))

        n_init = dag.next_wid
        E = torch.zeros((vocab_size, n_init), dtype=torch.float64)
        E[:, w["R_ONE"].wid] = 1.0
        E[:, w["R_GATE"].wid] = 1.0
        E[:, w["BAD_PRE_NUM"].wid] = 1.0
        E[:, w["NOT_SUB_CAND"].wid] = 1.0
        E[:, w["NOT_SPACE"].wid] = 1.0
        E[:, w["NOT_EQ"].wid] = 1.0
        E[:, w["NOT_OUT_TOK"].wid] = 1.0
        E[:, w["NOT_NUM"].wid] = 1.0

        # Symmetric currency delimiter guard: '$' and ' $' remain BAD_PRE_NUM=1.0
        clean_delims = {
            " ", "\n", "\n\n", " \n", "\t", "(", " (", "[\n", "=", " =", ":", " :",
            "<|im_start|>", "<think>",
        }
        chain_ops = {
            "+", " +", "-", " -", "*", " *", "×", " ×", "/", " /", "÷", " ÷", "^", " ^", "%", " %",
        }
        special_bos = {"<|im_start|>", "<think>", "<|begin_of_text|>", "<|endoftext|>"}

        for tok_str, tid in vocab.items():
            dec = tokenizer.decode([tid], clean_up_tokenization_spaces=False)
            if dec in clean_delims or tok_str in special_bos:
                E[tid, w["BAD_PRE_NUM"].wid] = 0.0
            if dec in chain_ops:
                E[tid, w["IS_CHAIN_OP"].wid] = 1.0
                E[tid, w["BAD_PRE_SMINUS"].wid] = 1.0
            if dec in (".", " ."):
                E[tid, w["BAD_PRE_SMINUS"].wid] = 1.0

        for tid, (L, d2, d1, d0) in id_to_num.items():
            E[tid, w["IS_NUM"].wid] = 1.0
            E[tid, w["NOT_NUM"].wid] = 0.0
            E[tid, w["IS_OUT_TOK"].wid] = 1.0
            E[tid, w["NOT_OUT_TOK"].wid] = 0.0
            E[tid, w["BAD_PRE_NUM"].wid] = 1.0
            E[tid, w["BAD_PRE_SMINUS"].wid] = 1.0
            if max_chunk_len > 1:
                E[tid, w["NUM_LEN"].wid] = float(L)
                if L == 1:
                    E[tid, in_dig_wires[0].wid] = float(d0)
                    E[tid, w["IS_1DIG"].wid] = 1.0
                elif L == 2:
                    E[tid, in_dig_wires[0].wid] = float(d0)
                    E[tid, in_dig_wires[1].wid] = float(d1)
                elif L == 3:
                    E[tid, in_dig_wires[0].wid] = float(d0)
                    E[tid, in_dig_wires[1].wid] = float(d1)
                    E[tid, in_dig_wires[2].wid] = float(d2)
            else:
                E[tid, in_dig_wires[0].wid] = float(d0)
                for u in range(4):
                    E[tid, in_bit_wires[u].wid] = float((d0 >> u) & 1)

        if "+" in spec.ops:
            for tid in plus_ids:
                E[tid, w["OP_ADD"].wid] = 1.0
        if "-" in spec.ops:
            for tid in minus_ids:
                E[tid, w["OP_SUB_CAND"].wid] = 1.0
                E[tid, w["NOT_SUB_CAND"].wid] = 0.0
                if tid == minus_space_id:
                    E[tid, w["MINUS_SPACED"].wid] = 1.0
                if tid == minus_bare_id:
                    E[tid, w["IS_BARE_MINUS"].wid] = 1.0
                    E[tid, w["IS_OUT_TOK"].wid] = 1.0
                    E[tid, w["NOT_OUT_TOK"].wid] = 0.0
        if "*" in spec.ops:
            for tid in mul_ids:
                E[tid, w["OP_MUL"].wid] = 1.0
        for tid in space_ids:
            if tid == space_id:
                E[tid, w["IS_SPACE"].wid] = 1.0
                E[tid, w["NOT_SPACE"].wid] = 0.0
                E[tid, w["IS_OUT_TOK"].wid] = 1.0
                E[tid, w["NOT_OUT_TOK"].wid] = 0.0
        for tid in eq_ids:
            E[tid, w["IS_EQ"].wid] = 1.0
            E[tid, w["NOT_EQ"].wid] = 0.0
            if tokenizer.decode([tid], clean_up_tokenization_spaces=False).startswith(" "):
                E[tid, w["EQ_NEEDS_SPACE"].wid] = 1.0

        if profile.tie_word_embeddings:
            out_tids = [space_id, minus_bare_id] + [num_tokens[(1, 0, 0, d)] for d in range(10)]
            for j, tid_o in enumerate(out_tids):
                E[tid_o, out_pos_wires[j].wid] = 4.0
                E[tid_o, out_neg_wires[j].wid] = 4.0

        return cls(
            vocab_size=vocab_size,
            max_chunk_len=max_chunk_len,
            space_id=space_id,
            minus_bare_id=minus_bare_id,
            minus_space_id=minus_space_id,
            num_tokens=sorted_dict(num_tokens),
            id_to_num=id_to_num,
            plus_ids=sorted(set(plus_ids)),
            minus_ids=sorted(set(minus_ids)),
            mul_ids=sorted(set(mul_ids)),
            eq_ids=sorted(set(eq_ids)),
            space_ids=sorted(set(space_ids)),
            compositions=compositions,
            route_pairs=route_pairs,
            wires=w,
            in_dig_wires=in_dig_wires,
            in_bit_wires=in_bit_wires,
            out_pos_wires=out_pos_wires,
            out_neg_wires=out_neg_wires,
            E_base=E,
        )


def sorted_dict(d: Dict) -> Dict:
    return {k: d[k] for k in sorted(d.keys())}


@dataclass
class _MlpPassNode:
    layer: int
    off_guards: Dict[int, float]
    ref_wid: int
    val_lc: Dict[int, float]
    out_lc: Dict[int, float]
    off_suppress: Optional[float] = None
    ks_pass_max: Optional[int] = None


@dataclass
class _MlpStepNode:
    stage1_layer: int
    stage2_layer: int
    ref_wid: int
    off_guards: Dict[int, float]
    off_suppress_scale: float
    ineq_lc: Dict[int, float]
    tau: float
    out_lc: Dict[int, float]
    use_virgin_pool: bool = False
    beta: Optional[float] = None
    out_scale: Optional[float] = None
    ks_step_max: Optional[int] = None
    ks_step_min: int = -18


@dataclass
class _SharedOrGroup:
    stage1_layer: int
    stage2_layer: int
    clauses: List[Tuple[int, Dict[int, float], Dict[int, float], float]]
    out_lc: Dict[int, float]
    beta: float = 512.0
    out_scale: float = 2.0 ** -22
    ks_step_min: int = -20
    ks_step_max: int = 36


@dataclass
class _GQAQueryGroupNode:
    layer: int
    src_key_lc: Dict[int, float]
    payload_lcs: List[Dict[int, float]]
    queries: List[Tuple[Dict[int, float], int, List[Dict[int, float]]]]
    high_dynamic_range: bool = False


@dataclass
class _GDNShiftItem:
    src_lc: Dict[int, float]
    dst_wid: int


@dataclass
class CompilerReport:
    routing_kind: str
    max_chunk_len: int
    max_digits: int
    num_compositions: int
    allocated_K: int
    symbolic_wires: int
    ring_pool_wires: int
    virgin_pool_wires: int
    scheduled_step_ops: int
    scheduled_pass_ops: int
    active_routing_layers: int
    final_active_layer: int
    backbone_num_layers: int
    total_neurons: int
    max_neurons_per_layer: int
    nnz: int
    compile_sec: float


class UnifiedDAGCompiler:
    """Symbolic Wire Allocator + Sublayer-Tick ASAP Topological Scheduler.

    Sublayer ticks per Transformer block `li in 0 .. num_layers - 1`:
      - `2 * li`: routing sublayer (`self_attn` or `linear_attn`)
      - `2 * li + 1`: MLP sublayer (`MellinSwiGLUBank[li]`)
    """

    def __init__(self, spec: DeclarativeArithmeticSpec, profile: BackboneProfile):
        self.spec = spec
        self.profile = profile
        self.num_layers = profile.num_layers
        self.next_wid = 0
        self.wires_by_name: Dict[str, Wire] = {}
        self.r_one = self.alloc_input_wire("R_ONE")
        self.r_gate = self.alloc_input_wire("R_GATE")

        self._pass_nodes: List[_MlpPassNode] = []
        self._step_nodes: List[_MlpStepNode] = []
        self._or_groups: List[_SharedOrGroup] = []
        self._gqa_nodes: List[_GQAQueryGroupNode] = []
        self._gqa_kv_used: Dict[int, int] = {li: 0 for li in range(self.num_layers)}

        # Per-(layer, delta) batched GatedDeltaNet shifts: (f_ref_wire, list of _GDNShiftItem)
        self._gdn_batches: Dict[Tuple[int, int], Tuple[Wire, List[_GDNShiftItem]]] = {}
        self._allowed_shift_set = set(profile.shift_allowed_layers)

        # Optional parallel-block staging for simultaneous versioned accumulator updates
        self._in_parallel_block = False
        self._pending_steps: List[Tuple] = []
        self._pending_passes: List[Tuple] = []

    def alloc_input_wire(self, name: str) -> Wire:
        assert name not in self.wires_by_name, f"Duplicate wire name: {name}"
        w = Wire(name=name, wid=self.next_wid, ready_tick=0)
        self.next_wid += 1
        self.wires_by_name[name] = w
        return w

    def alloc_wire(self, prefix: str = "w", ready_tick: int = 0) -> Wire:
        name = f"{prefix}_{self.next_wid}"
        w = Wire(name=name, wid=self.next_wid, ready_tick=ready_tick)
        self.next_wid += 1
        self.wires_by_name[name] = w
        return w

    @contextlib.contextmanager
    def parallel_block(self):
        """Schedule a group of independent or co-accumulating gates at their joint ASAP layer."""
        assert not self._in_parallel_block, "Nested parallel_block not supported"
        self._in_parallel_block = True
        self._pending_steps = []
        self._pending_passes = []
        try:
            yield
            self._flush_parallel_block()
        finally:
            self._in_parallel_block = False
            self._pending_steps = []
            self._pending_passes = []

    def _flush_parallel_block(self) -> None:
        if self._pending_steps:
            dep_tick = 0
            read_ws: List[Wire] = []
            mutated: List[Wire] = []
            for item in self._pending_steps:
                ref_w, off_g, ineq, out_m = item[0], item[1], item[3], item[5]
                for w in [ref_w] + list(off_g.keys()) + list(ineq.keys()):
                    dep_tick = max(dep_tick, w.ready_tick)
                    read_ws.append(w)
                for w in out_m.keys():
                    dep_tick = max(dep_tick, w.last_read_tick)
                    mutated.append(w)
            l1 = dep_tick // 2
            l2 = l1 + 1
            assert l2 < self.num_layers, f"ASAP step exceeded layer budget ({l2} >= {self.num_layers})"
            for (ref_w, off_g, off_sc, ineq, tau, out_m, virgin, beta, osc, kmax, kmin) in self._pending_steps:
                self._step_nodes.append(
                    _MlpStepNode(
                        stage1_layer=l1,
                        stage2_layer=l2,
                        ref_wid=ref_w.wid,
                        off_guards={k.wid: v for k, v in off_g.items()},
                        off_suppress_scale=off_sc,
                        ineq_lc={k.wid: v for k, v in ineq.items()},
                        tau=tau,
                        out_lc={k.wid: v for k, v in out_m.items()},
                        use_virgin_pool=virgin,
                        beta=beta,
                        out_scale=osc,
                        ks_step_max=kmax,
                        ks_step_min=kmin,
                    )
                )
            for w in read_ws:
                w.last_read_tick = max(w.last_read_tick, 2 * (l1 + 1))
            new_tick = 2 * (l2 + 1)
            for w in mutated:
                w.ready_tick = max(w.ready_tick, new_tick)

        if self._pending_passes:
            dep_tick = 0
            read_p: List[Wire] = []
            mutated_p: List[Wire] = []
            for (off_g, ref_w, val_m, out_m, sup, kmax) in self._pending_passes:
                for w in [ref_w] + list(off_g.keys()) + list(val_m.keys()):
                    dep_tick = max(dep_tick, w.ready_tick)
                    read_p.append(w)
                for w in out_m.keys():
                    dep_tick = max(dep_tick, w.last_read_tick)
                    mutated_p.append(w)
            li = dep_tick // 2
            assert li < self.num_layers, f"ASAP pass exceeded layer budget ({li} >= {self.num_layers})"
            for (off_g, ref_w, val_m, out_m, sup, kmax) in self._pending_passes:
                self._pass_nodes.append(
                    _MlpPassNode(
                        layer=li,
                        off_guards={k.wid: v for k, v in off_g.items()},
                        ref_wid=ref_w.wid,
                        val_lc={k.wid: v for k, v in val_m.items()},
                        out_lc={k.wid: v for k, v in out_m.items()},
                        off_suppress=sup,
                        ks_pass_max=kmax,
                    )
                )
            new_tick = 2 * (li + 1)
            for w in read_p:
                w.last_read_tick = max(w.last_read_tick, new_tick)
            for w in mutated_p:
                w.ready_tick = max(w.ready_tick, new_tick)

    def gated_pass(
        self,
        off_guards: Dict[Wire, float],
        val_lc: Dict[Wire, float],
        out_lc: Dict[Wire, float],
        ref_wire: Optional[Wire] = None,
        off_suppress: Optional[float] = None,
        ks_pass_max: Optional[int] = None,
    ) -> None:
        ref_w = self.r_one if ref_wire is None else ref_wire
        if self._in_parallel_block:
            self._pending_passes.append((dict(off_guards), ref_w, dict(val_lc), dict(out_lc), off_suppress, ks_pass_max))
            return
        read_ws = [ref_w] + list(off_guards.keys()) + list(val_lc.keys())
        dep_tick = max([w.ready_tick for w in read_ws] + [w.last_read_tick for w in out_lc])
        li = dep_tick // 2
        assert li < self.num_layers, f"ASAP gated_pass exceeded layer budget ({li} >= {self.num_layers})"
        self._pass_nodes.append(
            _MlpPassNode(
                layer=li,
                off_guards={k.wid: v for k, v in off_guards.items()},
                ref_wid=ref_w.wid,
                val_lc={k.wid: v for k, v in val_lc.items()},
                out_lc={k.wid: v for k, v in out_lc.items()},
                off_suppress=off_suppress,
                ks_pass_max=ks_pass_max,
            )
        )
        for w_r in read_ws:
            w_r.last_read_tick = max(w_r.last_read_tick, 2 * (li + 1))
        for w_out in out_lc:
            w_out.ready_tick = max(w_out.ready_tick, 2 * (li + 1))

    def step_accum(
        self,
        off_guards: Dict[Wire, float],
        ineq_lc: Dict[Wire, float],
        tau: float,
        out_lc: Dict[Wire, float],
        ref_wire: Optional[Wire] = None,
        off_suppress_scale: float = 1024.0,
        use_virgin_pool: bool = False,
        beta: Optional[float] = None,
        out_scale: Optional[float] = None,
        ks_step_max: Optional[int] = None,
        ks_step_min: int = -18,
    ) -> None:
        ref_w = self.r_one if ref_wire is None else ref_wire
        entry = (
            ref_w, dict(off_guards), off_suppress_scale, dict(ineq_lc), float(tau),
            dict(out_lc), use_virgin_pool, beta, out_scale, ks_step_max, ks_step_min,
        )
        if self._in_parallel_block:
            self._pending_steps.append(entry)
            return
        read_ws = [ref_w] + list(off_guards.keys()) + list(ineq_lc.keys())
        dep_tick = max([w.ready_tick for w in read_ws] + [w.last_read_tick for w in out_lc])
        l1 = dep_tick // 2
        l2 = l1 + 1
        assert l2 < self.num_layers, f"ASAP step_accum exceeded layer budget ({l2} >= {self.num_layers})"
        self._step_nodes.append(
            _MlpStepNode(
                stage1_layer=l1,
                stage2_layer=l2,
                ref_wid=ref_w.wid,
                off_guards={k.wid: v for k, v in off_guards.items()},
                off_suppress_scale=off_suppress_scale,
                ineq_lc={k.wid: v for k, v in ineq_lc.items()},
                tau=float(tau),
                out_lc={k.wid: v for k, v in out_lc.items()},
                use_virgin_pool=use_virgin_pool,
                beta=beta,
                out_scale=out_scale,
                ks_step_max=ks_step_max,
                ks_step_min=ks_step_min,
            )
        )
        for w_r in read_ws:
            w_r.last_read_tick = max(w_r.last_read_tick, 2 * (l1 + 1))
        for w_out in out_lc:
            w_out.ready_tick = max(w_out.ready_tick, 2 * (l2 + 1))

    def step_gt(
        self,
        name: str,
        off_guards: Dict[Wire, float],
        ineq_lc: Dict[Wire, float],
        tau: float,
        use_virgin_pool: bool = False,
        sink_safe: bool = False,
        off_suppress_scale: float = 1024.0,
    ) -> Wire:
        out_w = self.alloc_wire(name, ready_tick=0)
        beta = 8192.0 if sink_safe else None
        osc = (2.0 ** -30) if sink_safe else None
        kmax = 48 if sink_safe else None
        kmin = -24 if sink_safe else -18
        self.step_accum(
            off_guards=off_guards,
            ineq_lc=ineq_lc,
            tau=tau,
            out_lc={out_w: 1.0},
            off_suppress_scale=off_suppress_scale,
            use_virgin_pool=use_virgin_pool or sink_safe,
            beta=beta,
            out_scale=osc,
            ks_step_max=kmax,
            ks_step_min=kmin,
        )
        return out_w

    def add_shared_or_group(
        self,
        clauses: List[Tuple[Wire, Dict[Wire, float], Dict[Wire, float], float]],
        out_lc: Dict[Wire, float],
        beta: float = 512.0,
        out_scale: float = 2.0 ** -22,
        ks_step_min: int = -20,
        ks_step_max: int = 36,
    ) -> None:
        """Schedule mutually-exclusive disjunctive Stage-1 clauses sharing one virgin Stage-2 unit."""
        dep_tick = 0
        raw_clauses = []
        for ref_w, off_g, ineq, tau in clauses:
            dep_tick = max(dep_tick, ref_w.ready_tick)
            for w in list(off_g.keys()) + list(ineq.keys()):
                dep_tick = max(dep_tick, w.ready_tick)
            raw_clauses.append(
                (ref_w.wid, {k.wid: v for k, v in off_g.items()}, {k.wid: v for k, v in ineq.items()}, float(tau))
            )
        for w in out_lc:
            dep_tick = max(dep_tick, w.ready_tick)
        l1 = dep_tick // 2
        l2 = l1 + 1
        assert l2 < self.num_layers, f"Shared OR group exceeded layer budget ({l2} >= {self.num_layers})"
        self._or_groups.append(
            _SharedOrGroup(
                stage1_layer=l1,
                stage2_layer=l2,
                clauses=raw_clauses,
                out_lc={k.wid: v for k, v in out_lc.items()},
                beta=beta,
                out_scale=out_scale,
                ks_step_min=ks_step_min,
                ks_step_max=ks_step_max,
            )
        )
        for w_out in out_lc:
            w_out.ready_tick = max(w_out.ready_tick, 2 * (l2 + 1))

    # ------------------------------------------------------------------
    # Automatic Routing Schedulers (RoPE-GQA & GatedDeltaNet Cascades)
    # ------------------------------------------------------------------
    def shift_conditional_gqa(
        self,
        src_key_lc: Dict[Wire, float],
        payload_lcs: List[Dict[Wire, float]],
        lag_queries: List[Tuple[Dict[Wire, float], int, Dict[Wire, float], List[Dict[Wire, float]]]],
        off_suppress: float = 65536.0,
        ks_pass_max: int = 22,
        high_dynamic_range: bool = False,
    ) -> None:
        """Automatically pack & schedule conditional Indefinite-RoPE GQA fetches + Mellin normalization.

        `lag_queries`: list of `(query_lc, lag, norm_off_guards, dst_out_lcs_per_payload)`.
        Note `payload_lcs` captures value channels; reference channel `src_key_lc` is prepended automatically!
        """
        assert self.profile.routing_kind == "rope_gqa"
        n_rep = self.profile.num_q_heads // self.profile.num_kv_heads
        n_kv_need = math.ceil(len(lag_queries) / n_rep)

        dep_tick = max([w.ready_tick for w in src_key_lc] + [w.ready_tick for pm in payload_lcs for w in pm])
        for q_lc, _lag, off_g, dst_lcs in lag_queries:
            for w in q_lc:
                dep_tick = max(dep_tick, w.ready_tick)
            for w in off_g:
                dep_tick = max(dep_tick, w.ready_tick)
            for dm in dst_lcs:
                for w in dm:
                    dep_tick = max(dep_tick, w.last_read_tick)

        li = (dep_tick + 1) // 2
        while li < self.num_layers and self._gqa_kv_used[li] + n_kv_need > self.profile.max_kv_groups_per_layer:
            li += 1
        assert li < self.num_layers, f"GQA KV routing budget exceeded at dep_tick={dep_tick}"
        self._gqa_kv_used[li] += n_kv_need

        full_payloads = [{k.wid: v for k, v in src_key_lc.items()}] + [
            {k.wid: v for k, v in pm.items()} for pm in payload_lcs
        ]
        built_queries: List[Tuple[Dict[int, float], int, List[Dict[int, float]]]] = []

        for q_lc, lag, off_g, dst_lcs in lag_queries:
            assert len(dst_lcs) == len(payload_lcs)
            f_ref = self.alloc_wire(f"fref_L{li}_d{lag}", ready_tick=2 * li + 1)
            raw_vals = [
                self.alloc_wire(f"fval_L{li}_d{lag}_{j}", ready_tick=2 * li + 1) for j in range(len(payload_lcs))
            ]
            out_maps_q = [{f_ref.wid: 1.0}] + [{rv.wid: 1.0} for rv in raw_vals]
            built_queries.append(({k.wid: v for k, v in q_lc.items()}, int(lag), out_maps_q))

            for rv, dm in zip(raw_vals, dst_lcs):
                if not dm:
                    continue
                # If dm sentinel uses f_ref itself (key indicator fetch), pass f_ref directly
                self._pass_nodes.append(
                    _MlpPassNode(
                        layer=li,
                        off_guards={k.wid: v for k, v in off_g.items()},
                        ref_wid=f_ref.wid,
                        val_lc={rv.wid: 1.0},
                        out_lc={k.wid: v for k, v in dm.items()},
                        off_suppress=off_suppress,
                        ks_pass_max=ks_pass_max,
                    )
                )
                for w_dst in dm:
                    w_dst.ready_tick = max(w_dst.ready_tick, 2 * (li + 1))

        for start in range(0, len(built_queries), n_rep):
            chunk_q = built_queries[start : start + n_rep]
            self._gqa_nodes.append(
                _GQAQueryGroupNode(
                    layer=li,
                    src_key_lc={k.wid: v for k, v in src_key_lc.items()},
                    payload_lcs=full_payloads,
                    queries=chunk_q,
                    high_dynamic_range=high_dynamic_range,
                )
            )

    def shift_key_presence_gqa(
        self,
        src_key_lc: Dict[Wire, float],
        lag_queries: List[Tuple[Dict[Wire, float], int, Dict[Wire, float], Dict[Wire, float]]],
        off_suppress: float = 65536.0,
        ks_pass_max: int = 22,
        high_dynamic_range: bool = False,
    ) -> None:
        """Fetch key indicator `1.0` itself across lags without duplicating payload V-channels."""
        assert self.profile.routing_kind == "rope_gqa"
        n_rep = self.profile.num_q_heads // self.profile.num_kv_heads
        n_kv_need = math.ceil(len(lag_queries) / n_rep)
        dep_tick = max(w.ready_tick for w in src_key_lc)
        for q_lc, _lag, off_g, dst_lc in lag_queries:
            for w in list(q_lc.keys()) + list(off_g.keys()):
                dep_tick = max(dep_tick, w.ready_tick)
            for w in dst_lc:
                dep_tick = max(dep_tick, w.last_read_tick)
        li = (dep_tick + 1) // 2
        while li < self.num_layers and self._gqa_kv_used[li] + n_kv_need > self.profile.max_kv_groups_per_layer:
            li += 1
        assert li < self.num_layers
        self._gqa_kv_used[li] += n_kv_need

        full_payloads = [{k.wid: v for k, v in src_key_lc.items()}]
        built_queries = []
        for q_lc, lag, off_g, dst_lc in lag_queries:
            f_ref = self.alloc_wire(f"fkref_L{li}_d{lag}", ready_tick=2 * li + 1)
            built_queries.append(({k.wid: v for k, v in q_lc.items()}, int(lag), [{f_ref.wid: 1.0}]))
            self._pass_nodes.append(
                _MlpPassNode(
                    layer=li,
                    off_guards={k.wid: v for k, v in off_g.items()},
                    ref_wid=f_ref.wid,
                    val_lc={f_ref.wid: 1.0},
                    out_lc={k.wid: v for k, v in dst_lc.items()},
                    off_suppress=off_suppress,
                    ks_pass_max=ks_pass_max,
                )
            )
            for w_dst in dst_lc:
                w_dst.ready_tick = max(w_dst.ready_tick, 2 * (li + 1))

        for start in range(0, len(built_queries), n_rep):
            self._gqa_nodes.append(
                _GQAQueryGroupNode(
                    layer=li,
                    src_key_lc={k.wid: v for k, v in src_key_lc.items()},
                    payload_lcs=full_payloads,
                    queries=built_queries[start : start + n_rep],
                    high_dynamic_range=high_dynamic_range,
                )
            )

    def _schedule_single_gdn_hop(
        self,
        min_layer: int,
        delta: int,
        src_wires: Sequence[Wire],
        normalize_in_mlp: bool = True,
    ) -> Tuple[int, Wire, List[Wire], List[Wire]]:
        """Place a single `delta in 1..max_hop` uniform shift at the earliest valid linear layer >= min_layer."""
        assert self.profile.routing_kind == "gated_deltanet"
        assert 1 <= delta <= self.profile.max_shift_hop
        dep_layer = max((min_layer, *((w.ready_tick + 1) // 2 for w in src_wires)))
        li = dep_layer
        while li < self.num_layers:
            if li in self._allowed_shift_set:
                cur = self._gdn_batches.get((li, delta))
                used_ch = 0 if cur is None else len(cur[1])
                if used_ch + len(src_wires) <= self.profile.max_channels_per_hop:
                    break
            li += 1
        assert li < self.num_layers, f"GDN shift hop delta={delta} exceeded linear layer budget from {dep_layer}"

        if (li, delta) not in self._gdn_batches:
            f_ref = self.alloc_wire(f"gdn_ref_L{li}_d{delta}", ready_tick=2 * li + 1)
            self._gdn_batches[(li, delta)] = (f_ref, [])
        f_ref, items = self._gdn_batches[(li, delta)]

        raw_ws: List[Wire] = []
        norm_ws: List[Wire] = []
        for sw in src_wires:
            rw = self.alloc_wire(f"gdn_raw_L{li}_d{delta}", ready_tick=2 * li + 1)
            items.append(_GDNShiftItem(src_lc={sw.wid: 1.0}, dst_wid=rw.wid))
            raw_ws.append(rw)
            if normalize_in_mlp:
                nw = self.alloc_wire(f"gdn_norm_L{li}_d{delta}", ready_tick=2 * (li + 1))
                self._pass_nodes.append(
                    _MlpPassNode(
                        layer=li,
                        off_guards={},
                        ref_wid=f_ref.wid,
                        val_lc={rw.wid: 1.0},
                        out_lc={nw.wid: 1.0},
                    )
                )
                norm_ws.append(nw)
        return li, f_ref, raw_ws, (norm_ws if normalize_in_mlp else raw_ws)

    def shift_cascade_gdn(
        self,
        src_wires: Sequence[Wire],
        lags: Sequence[int],
        keep_final_hop_raw: bool = False,
    ) -> Dict[int, Tuple[Wire, List[Wire], List[Wire]]]:
        """Automatically synthesize a multi-hop GatedDeltaNet cascade for arbitrary `lags` (`1..L_max`).

        Returns `{lag: (ref_wire_for_mlp, raw_wires, ready_wires)}`.
        If `keep_final_hop_raw=True`, lags in the final hop `> max_hop * (n_hops - 1)` skip MLP
        normalization so they can feed `mlp[li]` (`mgated_pass` or `step_stage1`) in the SAME layer!
        """
        max_lag = max(lags)
        hop_max = self.profile.max_shift_hop
        n_hops = math.ceil(max_lag / hop_max)
        wanted = set(lags)

        out: Dict[int, Tuple[Wire, List[Wire], List[Wire]]] = {}
        anchor_vec: List[Wire] = list(src_wires)
        anchor_lag = 0
        min_li = 0

        for h in range(n_hops):
            is_last_hop = (h == n_hops - 1)
            hi = min(hop_max, max_lag - anchor_lag)
            next_anchor_vec: Optional[List[Wire]] = None
            hop_layer = min_li
            for d in range(1, hi + 1):
                target_lag = anchor_lag + d
                need_anchor = (not is_last_hop) and (d == hop_max)
                if target_lag not in wanted and not need_anchor:
                    continue
                norm_flag = not (is_last_hop and keep_final_hop_raw and not need_anchor)
                li_used, f_ref, raw_ws, out_ws = self._schedule_single_gdn_hop(
                    min_layer=min_li, delta=d, src_wires=anchor_vec, normalize_in_mlp=norm_flag
                )
                hop_layer = max(hop_layer, li_used)
                if target_lag in wanted:
                    eff_ref = self.r_one if norm_flag else f_ref
                    out[target_lag] = (eff_ref, raw_ws, out_ws)
                if need_anchor:
                    next_anchor_vec = out_ws
            if not is_last_hop:
                assert next_anchor_vec is not None
                anchor_vec = next_anchor_vec
                anchor_lag += hop_max
                min_li = hop_layer + 1
        return out

    # ------------------------------------------------------------------
    # Final Lowering & Materialization into Primitive Banks
    # ------------------------------------------------------------------
    def materialize_circuit(
        self,
        lexer: AutoNumericLexer,
        w_lm_builder=None,
    ) -> Tuple[Dict[str, torch.Tensor], CompilerReport, float]:
        import time as _time
        t_mat = _time.time()

        n_sym = self.next_wid
        force_virgin = True if self.spec.ssa_pre_step_pool is None else bool(self.spec.ssa_pre_step_pool)
        n_virgin_steps = (
            len(self._step_nodes) if force_virgin else sum(1 for s in self._step_nodes if s.use_virgin_pool)
        )
        n_ring_steps = 0 if force_virgin else sum(1 for s in self._step_nodes if not s.use_virgin_pool)
        n_or_units = len(self._or_groups)

        # Allocate compact disjoint pool ranges above symbolic wires, then trim to exact max used wire + 1
        virgin_cap = n_virgin_steps + n_or_units
        ring_cap = max(1, n_ring_steps)
        virgin_wires = list(range(n_sym, n_sym + virgin_cap))
        ring_wires = list(range(n_sym + virgin_cap, n_sym + virgin_cap + ring_cap))
        upper_k = n_sym + virgin_cap + ring_cap

        default_ks_pass = 16
        default_ks_step = 22
        banks = [
            MellinSwiGLUBank(
                upper_k,
                pass_delta=self.spec.pass_delta,
                step_delta=self.spec.step_delta,
                ks_pass_max=default_ks_pass,
                ks_step_max=default_ks_step,
                mgated_suppress=16384.0,
            )
            for _ in range(self.num_layers)
        ]
        virgin_pool = PreStepRingPool(virgin_wires, self.r_one.wid, write_once=True)
        ring_pool = PreStepRingPool(ring_wires, self.r_one.wid, write_once=False)

        # 1. Lower 1-layer Mellin linear & gated passes
        for pn in self._pass_nodes:
            if pn.off_guards:
                banks[pn.layer].add_mgated_pass(
                    gate_off_lincomb=pn.off_guards,
                    d_ref_one=pn.ref_wid,
                    val_lincomb=pn.val_lc,
                    out_lincomb=pn.out_lc,
                    off_suppress=pn.off_suppress,
                    ks_pass_max=pn.ks_pass_max,
                )
            else:
                banks[pn.layer].add_mellin_pass(
                    d_ref_or_bin=pn.ref_wid,
                    val_lincomb=pn.val_lc,
                    out_lincomb=pn.out_lc,
                    ks_pass_max=pn.ks_pass_max,
                )

        # 2. Lower 2-layer Mellin Heaviside steps
        for sn in self._step_nodes:
            comb: Dict[int, float] = {sn.ref_wid: -sn.tau}
            for gw, gv in sn.off_guards.items():
                eff_gw = self.r_gate.wid if gw == sn.ref_wid else gw
                comb[eff_gw] = comb.get(eff_gw, 0.0) - sn.off_suppress_scale * gv
            for kw, kv in sn.ineq_lc.items():
                comb[kw] = comb.get(kw, 0.0) + kv
            pool = virgin_pool if (force_virgin or sn.use_virgin_pool) else ring_pool
            pw = pool.alloc(sn.stage1_layer, sn.off_guards, banks)
            banks[sn.stage1_layer].add_step_stage1(comb, pw, beta=sn.beta, out_scale=sn.out_scale)
            banks[sn.stage2_layer].add_step_stage2(
                pw, sn.out_lc, ks_step_max=sn.ks_step_max, ks_step_min=sn.ks_step_min
            )

        # 3. Lower shared Stage-1 OR groups
        for og in self._or_groups:
            pw = virgin_pool.alloc(og.stage1_layer, {}, banks)
            for ref_wid, off_g, ineq, tau in og.clauses:
                comb = {ref_wid: -tau}
                for gw, gv in off_g.items():
                    eff_gw = self.r_gate.wid if gw == ref_wid else gw
                    comb[eff_gw] = comb.get(eff_gw, 0.0) - 1024.0 * gv
                for kw, kv in ineq.items():
                    comb[kw] = comb.get(kw, 0.0) + kv
                banks[og.stage1_layer].add_step_stage1(comb, pw, beta=og.beta, out_scale=og.out_scale)
            banks[og.stage2_layer].add_step_stage2(
                pw, og.out_lc, ks_step_max=og.ks_step_max, ks_step_min=og.ks_step_min
            )

        used_ring = [w for w, av in ring_pool.avail_at.items() if av > 0]
        used_virgin = [w for w, av in virgin_pool.avail_at.items() if av > 0]
        max_used_w = max([n_sym - 1] + used_ring + used_virgin)
        actual_k = max_used_w + 1

        E_full = torch.zeros((lexer.vocab_size, actual_k), dtype=torch.float64)
        E_full[:, : lexer.E_base.shape[1]] = lexer.E_base

        # 4. Lower cross-token routing slices (RoPE-GQA or GatedDeltaNet)
        nnz = int((E_full != 0).sum().item())
        patch_tensors: Dict[str, torch.Tensor] = {}
        _pack_coo(patch_tensors, "E_scaled", (E_full * self.profile.m0).float())

        active_route_layers = 0
        final_active_layer = 0
        total_neurons = 0
        max_neu = 0

        if self.profile.routing_kind == "rope_gqa":
            w_eff, inv_freq, _ = synthesize_indefinite_rope_kernel(
                self.profile.rotary_dim, self.profile.rope_theta, max_delta=1024
            )
            hdr_layers = {gn.layer for gn in self._gqa_nodes if gn.high_dynamic_range}
            attns = [
                GQAAttnCompiler(
                    actual_k,
                    self.profile.num_q_heads,
                    self.profile.num_kv_heads,
                    self.profile.head_dim,
                    w_eff,
                    inv_freq,
                    self.profile.attn_scale,
                    self.r_one.wid,
                    peak_logit=65536.0 if li in hdr_layers else 16384.0,
                )
                for li in range(self.num_layers)
            ]
            kv_cursor = {li: 0 for li in range(self.num_layers)}
            for gn in self._gqa_nodes:
                kvh = kv_cursor[gn.layer]
                kv_cursor[gn.layer] += 1
                attns[gn.layer].add_kv_group(kvh, gn.src_key_lc, gn.payload_lcs, gn.queries)

            n_rep = self.profile.num_q_heads // self.profile.num_kv_heads
            hd = self.profile.head_dim
            max_kv = 0
            for li in range(self.num_layers):
                G, U, D = banks[li].materialize()
                G, U, D = G[:, :actual_k].contiguous(), U[:, :actual_k].contiguous(), D[:actual_k, :].contiguous()
                nn_c = banks[li].num_neurons
                at = attns[li]
                ukv = len(at.used_kv_heads)
                max_kv = max(max_kv, ukv)
                max_neu = max(max_neu, nn_c)
                total_neurons += nn_c
                if ukv > 0:
                    active_route_layers += 1
                if ukv > 0 or nn_c > 0:
                    final_active_layer = max(final_active_layer, li)

                patch_tensors[f"L{li}.meta"] = torch.tensor([ukv, nn_c], dtype=torch.int64)
                if ukv > 0:
                    Qm = at.Q[: ukv * n_rep * hd, :actual_k].contiguous()
                    Km = at.K[: ukv * hd, :actual_k].contiguous()
                    Vm = at.V[: ukv * hd, :actual_k].contiguous()
                    Om = at.O[:actual_k, : ukv * n_rep * hd].contiguous()
                    for k_nm, mat in (("Q", Qm), ("K", Km), ("V", Vm)):
                        nnz += int((mat != 0).sum().item())
                        _pack_coo(patch_tensors, f"L{li}.{k_nm}", mat.float())
                    nnz += int((Om != 0).sum().item())
                    _pack_coo(patch_tensors, f"L{li}.O_scaled", (Om * self.profile.m0).float())
                if nn_c > 0:
                    for k_nm, mat in (("G", G), ("U", U)):
                        nnz += int((mat != 0).sum().item())
                        _pack_coo(patch_tensors, f"L{li}.{k_nm}", mat.float())
                    nnz += int((D != 0).sum().item())
                    _pack_coo(patch_tensors, f"L{li}.D_scaled", (D * self.profile.m0).float())

            W_lm = w_lm_builder(actual_k) if w_lm_builder is not None else torch.zeros((lexer.vocab_size, actual_k))
            nnz += int((W_lm != 0).sum().item())
            _pack_coo(patch_tensors, "W_lm", W_lm.float())
            patch_tensors["meta_ints"] = torch.tensor([actual_k, max_kv, max_neu, nnz], dtype=torch.int64)
            patch_tensors["m0"] = torch.tensor(self.profile.m0, dtype=torch.float32)

        else:
            shifts = [
                GatedDeltaShiftCompiler(
                    actual_k, self.r_one.wid, is_linear_layer=(li in self._allowed_shift_set)
                )
                for li in range(self.num_layers)
            ]
            for (li, delta), (f_ref, items) in sorted(self._gdn_batches.items()):
                pairs = [(it.src_lc, {it.dst_wid: 1.0}) for it in items]
                shifts[li].add_shift_group(delta, f_ref.wid, pairs)

            for li in range(self.num_layers):
                G, U, D = banks[li].materialize()
                G, U, D = G[:, :actual_k].contiguous(), U[:, :actual_k].contiguous(), D[:actual_k, :].contiguous()
                nn_c = banks[li].num_neurons
                sh = shifts[li]
                is_lin = 1 if sh.is_linear_layer else 0
                sh_act = 1 if sh.active else 0
                max_neu = max(max_neu, nn_c)
                total_neurons += nn_c
                if sh_act:
                    active_route_layers += 1
                if sh_act or nn_c > 0:
                    final_active_layer = max(final_active_layer, li)

                patch_tensors[f"L{li}.meta"] = torch.tensor([is_lin, sh_act, nn_c], dtype=torch.int64)
                if is_lin:
                    patch_tensors[f"L{li}.cQ"] = sh.conv_Q.float().contiguous()
                    patch_tensors[f"L{li}.cK"] = sh.conv_K.float().contiguous()
                    patch_tensors[f"L{li}.cV"] = sh.conv_V.float().contiguous()
                    patch_tensors[f"L{li}.dt_bias"] = sh.dt_bias.float().contiguous()
                    patch_tensors[f"L{li}.A_log"] = sh.A_log.float().contiguous()
                    if sh_act:
                        for c_mat in (sh.conv_Q, sh.conv_K, sh.conv_V):
                            nnz += int((c_mat != 0).sum().item())
                        for k_nm, mat in (
                            ("Q", sh.Q[:, :actual_k]),
                            ("K", sh.K[:, :actual_k]),
                            ("V", sh.V[:, :actual_k]),
                            ("Z", sh.Z[:, :actual_k]),
                            ("B", sh.B[:, :actual_k]),
                            ("A", sh.A[:, :actual_k]),
                            ("O_raw", sh.O_raw[:actual_k, :]),
                        ):
                            mat_c = mat.contiguous()
                            if k_nm != "A":
                                nnz += int((mat_c != 0).sum().item())
                            _pack_coo(patch_tensors, f"L{li}.{k_nm}", mat_c.float())
                if nn_c > 0:
                    for k_nm, mat in (("G", G), ("U", U)):
                        nnz += int((mat != 0).sum().item())
                        _pack_coo(patch_tensors, f"L{li}.{k_nm}", mat.float())
                    nnz += int((D != 0).sum().item())
                    _pack_coo(patch_tensors, f"L{li}.D_scaled", (D * self.profile.m0).float())

            patch_tensors["out_pos_idx"] = torch.tensor([w.wid for w in lexer.out_pos_wires], dtype=torch.int64)
            patch_tensors["out_neg_idx"] = torch.tensor([w.wid for w in lexer.out_neg_wires], dtype=torch.int64)
            patch_tensors["meta_ints"] = torch.tensor(
                [actual_k, EXTRA_K_HEADS, EXTRA_V_HEADS, GDN_HEAD_DIM, max_neu, nnz], dtype=torch.int64
            )
            patch_tensors["m0"] = torch.tensor(self.profile.m0, dtype=torch.float32)

        report = CompilerReport(
            routing_kind=self.profile.routing_kind,
            max_chunk_len=lexer.max_chunk_len,
            max_digits=self.spec.max_digits,
            num_compositions=len(lexer.compositions),
            allocated_K=actual_k,
            symbolic_wires=n_sym,
            ring_pool_wires=len(used_ring),
            virgin_pool_wires=len(used_virgin),
            scheduled_step_ops=len(self._step_nodes) + len(self._or_groups),
            scheduled_pass_ops=len(self._pass_nodes),
            active_routing_layers=active_route_layers,
            final_active_layer=final_active_layer,
            backbone_num_layers=self.num_layers,
            total_neurons=total_neurons,
            max_neurons_per_layer=max_neu,
            nnz=nnz,
            compile_sec=0.0,
        )
        return patch_tensors, report, (_time.time() - t_mat)


def _pack_coo(dst: Dict[str, torch.Tensor], prefix: str, mat: torch.Tensor) -> None:
    nz = (mat != 0).nonzero(as_tuple=False)
    dst[f"{prefix}.shape"] = torch.tensor(list(mat.shape), dtype=torch.int64)
    dst[f"{prefix}.idx"] = nz.to(torch.int32).contiguous()
    if nz.numel() > 0:
        dst[f"{prefix}.val"] = mat[nz[:, 0], nz[:, 1]].to(torch.float32).contiguous()
    else:
        dst[f"{prefix}.val"] = torch.zeros((0,), dtype=torch.float32)


def save_sparse_patch_safetensors(patch_tensors: Dict[str, torch.Tensor], out_path: str | Path) -> None:
    save_file(patch_tensors, str(out_path))
