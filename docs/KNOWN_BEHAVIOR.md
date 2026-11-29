# Known Behavior, Operating Envelope & Decode Modes

This guide documents the exact operating envelope and failure modes of the frozen patches (`arXiv:2611.26450`, Appendix B & Table 4) so you know exactly what the in-weight circuit guarantees and where control hands back to the base LLM.

---

## 1. Bare Prompts vs. Inline Prose Resumption

Once the compiled circuit finishes emitting the canonical Base-1000 answer tokens, its readout delta `max |Δz_circ|` returns to **exact `0.0000`**, handing decoding back to the unmodified base language model (`W_NL`) without injecting a forced `<eos>` or space token.

- **In natural prose** (e.g., `"Warehouse audit: Combining both regional offices gives 482913 + 194827 = "`), base Granite 4.2 3B and Qwen 3.5 4B continue naturally (`98.25%` Granite / `100.0%` Qwen):
  - `677740 employees. The audit is performed`
- **On bare prompts without prose** (e.g., `"999999 + 1 = "`), base Granite 4.2 3B often appends a trailing digit, decimal, or follow-up question right after `|Δz_circ|` returns to `0.0000`:
  - **Trailing digit (`Strict-ND` FAIL):**
    - `999999 + 1 =` → `10000001? Actually 10^8 =`
    - `729633 + 467022 =` → `11966555. So 11966555.`
    - `756589 - 840775 =` → `-8418614? Wait compute: 8418614`
    - `4262*59=` → `251458.58? Actually 59*251262 =`
  - **Follow-up questioning (`Strict-ND` PASS, `Clean-Cont` DOUBT):**
    - `100420 - 897635 =` → `-797215? Wait compute: 1,420,`

### How `demo_minimal.py` Reports These Metrics

[`demo_minimal.py`](../demo_minimal.py) reports three metrics on every prompt:

| Metric | What It Checks |
| :--- | :--- |
| **`Circuit-Out`** | Exact match on the tokens emitted while `|Δz_circ| > 0.5` |
| **`Strict-ND`** | Exact numeric answer not immediately followed by another digit or decimal |
| **`Clean-Cont`** | Checks for questioning/revision continuations (`?`, `Wait`, `Actually`, `compute:`) |

---

## 2. Standard Greedy Decode vs. `--stop-on-disengage`

| Mode | API / CLI Flag | Behavior |
| :--- | :--- | :--- |
| **Standard greedy (default)** | `stop_on_circuit_disengage=False` | Standard greedy decoding; hands control back to unmodified `W_NL` when `|Δz_circ| = 0.0000`. |
| **Calculator stop mode** | `--stop-on-disengage` / `stop_on_circuit_disengage=True` | Halts decoding on the first step `|Δz_circ|` drops from active (`> 0.5`) back to `0.0000`. |

### Captured IBM Granite 4.2 3B Trace (`SparseSidecar FP32`)

Measured from `ibm-granite/granite-4.2-3b` (`assets/real_granite_trace.json`, reproducible via `python scripts/capture_hero_trace.py`):

| Prompt | Base Granite 4.2 3B | Grafted (Greedy) | `--stop-on-disengage` | `max \|Δz_circ\|` |
| :--- | :--- | :--- | :--- | :---: |
| `Warehouse audit: Combining both regional offices gives 482913 + 194827 = ` | `672640 employees. The audit is` *(wrong)* | **`677740 employees. The audit is performed`** | `677740` | `+43,530 nats → 0.0000` |
| `999999 + 1 = ` *(bare carry)* | `101.` *(wrong)* | `10000001? Actually 10^8 =` *(`Strict-ND` FAIL)* | **`1000000`** | `+63,520 nats → 0.0000` |
| `100420 - 897635 = ` *(bare sub)* | `0.523585?` *(wrong)* | `-797215? Wait compute:` *(`Clean-Cont` DOUBT)* | **`-797215`** | `active → 0.0000` |
| `Price check: $125 + $340 = ` *(`$` guard)* | `465.` | `465.` *(identical)* | `465.` | **`0.0000`** *(exact)* |
| `1000 * 1000 = ` *(`MUL_OVF` guard)* | `1e6, which is fine.` | `1e6, which is fine.` *(identical)* | `1e6, which is fine.` | **`0.0000`** *(exact)* |

---

## 3. In-Weight Guards & Operating Envelope

1. **Multiplication Degree Envelope (`MUL_OVF`, `deg(A) + deg(B) ≤ 5`):**
   - The frozen 6-digit ALU computes exact signed products whenever $\lfloor \log_{10}|A| \rfloor + \lfloor \log_{10}|B| \rfloor \le 5$ (keeping $|A \cdot B| < 10^7$ inside the 3-chunk Base-1000 emitter).
   - When `deg(A) + deg(B) ≥ 6` (e.g., `1000 * 1000 =`, where `3 + 3 = 6`), the in-weight `MUL_OVF` guard suppresses the circuit to **0.0000** and falls back to the base model.
2. **Out-of-Domain & Currency Guards:**
   - Natural prose, code, and near-miss expressions such as currency prefixes (`$125 + $340 =`) keep `max |Δz_circ| = 0.0000` (`0 / 11,134` false triggers across SWE-bench, MMLU-Pro, and adversarial guards).

---

## 4. Pure `BF16` vs. `FP32` Sidecar (`--sidecar-fp32`)

- Under pure **`BF16`** (`7`-bit mantissa), roughly `0.8%` of Granite multi-digit products (for example `Compute 759 * -727 =`, which shifts from `-551793` to `-451793`) hit a carry-threshold ULP rounding boundary (Appendix F.1).
- Evaluating **only** the `< 0.04%` sparse circuit sidecar in **`FP32`** (`SparseSidecarGranite(..., sidecar_fp32=True)` / `--sidecar-fp32`) while keeping the `3.66B` base backbone in `BF16` or `INT4` eliminates these carry misses completely (`100%` exact, formal worst-case carry error `< 0.15 < 0.5`).
