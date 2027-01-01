# algebraic-inference

**Certify fast local linear charts, $E_8$ lattice quantization, and rational activations with exact fallback on uncertain queries.**

Local linear caching, low-bit quantization, and surrogate activations usually speed up serving at the cost of hidden top-1 prediction flips. `algebraic-inference` pairs fast local charts with scaling-safe outward error enclosures checked against the live top-2 logit margin. When a query's margin clears the rounded transport and host error bound, the fast chart returns the certified winner. When it does not, the router escalates to exact host evaluation and can spawn a new local chart online.

> See [REFERENCE.md](REFERENCE.md) for API signatures, certificate schemas, Lean 4 theorem anchors, and extended verification scripts.

---

## Why Naive Norm Bounds Flip Winning Tokens

Certifying that a local approximation preserves an argmax winner requires upper-bounding both the perturbation distance $\|x - x_c\|_2$ and floating-point host error. Naive `float64` norm checks fail at both ends of the exponent range. Squaring coordinates at $2^{-600}$ underflows to **`0.0`** and falsely reports zero perturbation error. Squaring at $10^{200}$ overflows to **`inf`** and collapses chart coverage.

`algebraic-inference` factors out the maximum binary exponent with exact IEEE-754 `frexp`/`ldexp` shifts before squaring, keeps intermediate arithmetic in normal range, and inflates outward by a rigorous directed-rounding factor:

| Vector Scale $s$ ($v = [3s, 4s]$) | Naive `sqrt(sum(v * v))` | `frexp`/`ldexp` Upper Bound | Ratio `bound / (5s)` |
| :--- | :--- | :--- | ---: |
| `1e-320` (subnormal) | **`0.0` (underflow)** | `5.000932e-320` | `1.0001976` (sound) |
| `2^-600` (deep normal) | **`0.0` (underflow)** | `1.204960e-180` | **`1.0000000000000013`** |
| `1.0` (unit scale) | `5.0` | `5.000000000000006` | **`1.0000000000000013`** |
| `1e+200` (large normal) | **`inf` (overflow)** | `5.0000000000000056e+200` | **`1.0000000000000013`** |
| `1e+307` (near `DBL_MAX`) | **`inf` (overflow)** | `5.0000000000000060e+307` | **`1.0000000000000011`** |

Across 627 orders of magnitude, the enclosure stays at least `1.0` and catches `binary64` cancellation near unit roundoff ($2^{-53}$) alongside deep underflow and overflow. Two companion pieces sit on the same budget:

- Zero-codebook $E_8$ lattice quantization cuts the integer cubic lattice's squared covering radius in half, from `2` down to `1` at unit volume.
- Seven scalar parameters approximate GELU via rational Padé(3,3) to under `1e-5` without transcendental calls, while any uncertain query escalates to exact host evaluation.

---

## Quickstart

Install the package to run a resumable multi-chart atlas alongside an exact $E_8$ covering-radius check:

```bash
pip install algebraic-inference
```

```python
import numpy as np
import algebraic_inference as ai

A = np.array([[2.5, 0.1, -0.2, 0.3], [-1.2, 2.4, 0.1, -0.2], [0.2, -1.0, 2.8, 0.1]], dtype=np.float64)
b = np.array([0.1, -0.05, 0.0], dtype=np.float64)
queries = [
    (np.array([1.0, 0.0, 0.0, 0.0]), 1.0),
    (np.array([1.01, 0.0, 0.0, 0.0]), 1.0),  # hits nearby certified chart
    (np.array([0.0, 0.0, 1.0, 0.0]), 1.0),   # escalates & spawns new chart
]
atlas = ai.compile_fused_chart_atlas_resumable(A, b, queries, source_id="quickstart")
pts = np.array([[0.5] * 8, [0.25] * 8], dtype=np.float64)
e8 = ai.certify_e8_covering_radius_exact(pts)
print("hits:", atlas["hits"], "| spawns:", atlas["spawns"],
      "| silent_errors:", atlas["silent_errors"], "| e8_ok:", e8["holds"])
```

Expected output:

```text
hits: 1 | spawns: 2 | silent_errors: 0 | e8_ok: True
```

---

## What Holds Inside a Chart and Where It Stops

Inside a certified ball, conditional on discharged transport and host evaluation bounds, every chart hit guarantees top-1 winner agreement on both real and rounded floating-point hosts. Any query outside all certified balls abstains via `OUT_OF_ATLAS` and falls back to exact host evaluation without extrapolation.

In Lean 4, the $E_8$ covering-radius theorem ($R_{\text{cov}}^2(E_8) \le 1 < 2$) is proved unconditionally. Pointwise Padé(3,3) activation envelopes and end-to-end score-margin compositions are conditional error-budget lemmas whose pointwise activation bound is discharged externally.

Multi-query chart compilation hashes the exact `binary64` words of weights, biases, and queries into a cryptographic digest. Pausing and resuming reproduces the uninterrupted atlas bit-for-bit and refuses mutated weights or checkpoints. When sequential local chart edits fail to commute, exact rational certification quantifies the irreducible Hodge $L^2$ curl floor (`1/4` for unit commutator). Full cross-pillar simplicial Betti bridges live downstream in `atlas-whitebox`. Exact theorem anchors and formal boundary IDs are listed in [REFERENCE.md](REFERENCE.md).

---

## Across the Rest of the Library

Outward rounding enclosures and cancellation bounds connect fast inference to hardware-invariant IEEE-754 reduction trees in [`exact-numerics`](https://github.com/OperatorPhoenix/exact-numerics), fail-closed receipts in [`verification-kernel`](https://github.com/OperatorPhoenix/verification-kernel), and equal-bias readout flip radii in [`atlas-whitebox`](https://github.com/OperatorPhoenix/atlas-whitebox). On sequential edits, the order-dependent Hodge curl floor mirrors the cycle obstructions studied in [`economic-networks`](https://github.com/OperatorPhoenix/economic-networks).

- Companion papers `P04A` (*Sequence Architecture, Optimization & Scaling-Safe Inference*) and `P04` in [`open-library`](https://github.com/OperatorPhoenix/open-library)
- Built on [`verification-kernel`](https://github.com/OperatorPhoenix/verification-kernel)
- Adjacent packages: [`atlas-whitebox`](https://github.com/OperatorPhoenix/atlas-whitebox), [`exact-numerics`](https://github.com/OperatorPhoenix/exact-numerics), [`sequence-optim`](https://github.com/OperatorPhoenix/sequence-optim)
- Technical reference & license: [REFERENCE.md](REFERENCE.md), MITNC-1.1 (`LicenseRef-MITNC-1.1`) ([LICENSE](LICENSE), [CITATION.cff](CITATION.cff))
