# algebraic-inference: Technical Reference

> Package coordinates, CLI and Python API reference, certificate and checkpoint semantics, formal boundary IDs (`AI-B01`..`AI-B04`), compiled Lean 4 theorem anchors (`AlgebraicInference`), and extended verification scripts for coding agents and technical specialists. For the human-first overview, see [README.md](README.md).

---

## 1. Package & Build Coordinates

| Field | Value |
| :--- | :--- |
| **PyPI Distribution** | `algebraic-inference` (`v0.1.6`) |
| **Python Import Name** | `algebraic_inference` (recommended alias `import algebraic_inference as ai`) |
| **GitHub Repository** | `https://github.com/OperatorPhoenix/algebraic-inference` |
| **Python Compatibility** | Python `>= 3.10` (`3.10–3.12` verified; run isolated with `python -I -B -O` on Python 3.10 and `python -I -P -B -O` on Python 3.11+) |
| **Runtime Dependencies (Pure NumPy)** | `numpy>=1.24`, `verification-kernel>=0.1.6,<0.2` (`0` `torch`, `0` `scipy`, `0` `sympy`, `0` `lightgbm`, `0` `economic_networks`, `0` native DLLs) |
| **Python Module Inventory** | `16` pure-NumPy inference & compiler engines (`9` lattice/gauge/atlas + `7` RDT/tropical/decompiler) + `resumable_atlas`, `certificates`, `cli`, `_rdt_helpers` |
| **Lean 4 Root & Toolchain** | `AlgebraicInference` on `leanprover/lean4:v4.32.1` + `mathlib@v4.32.1` (`0 sorry`, standard axioms `[Classical.choice, Quot.sound, propext]`) |
| **Compiled Lean 4 Inventory (`public_theorem_index.json`)** | `52` compiled modules (`28` flagship modules + `AlgebraicInference.Foundations.*` donor leaves); `885` primary declarations; `696` explicit primary theorems (`682` `law`, `14` `point`); `192` compiler auxiliaries |
| **Upstream Lean Pillars** | `Mathlib`, `«verification-kernel»` |
| **License** | MITNC-1.1 (`LicenseRef-MITNC-1.1`) (`LICENSE`; citation metadata in `CITATION.cff`) |

---

## 2. Public CLI & Python API Reference

### 2.1 CLI Entrypoints

```bash
python -I -B -O -m algebraic_inference self-check
python -I -B -O -m algebraic_inference inspect
python -I -B -O -m algebraic_inference boundary
```

### 2.2 Core Python Certifiers & Runtime Components

| Entrypoint | Mathematical Role | Key Inputs & Return Semantics |
| :--- | :--- | :--- |
| `FusedSubspaceChartRouter` & `compile_fused_chart_atlas_resumable(A, b, queries, ...)` | Three-tier `OUT_OF_ATLAS` / `OUT_OF_CHART` multi-chart routing and resumable compilation | Uses exponent-factored `frexp`/`ldexp` upper bounds across $10^{-320}..10^{307}$; hashes exact `binary64` words of `(A, b, queries)` into `model_sha256` and `checkpoint_sha256`; guarantees bit-identical `atlas_result_digest(...)` across `stop_after_queries` / `resume` splits and `silent_errors == 0`. |
| `certify_e8_covering_radius_exact(pts)` & `certify_e8_dyadic_split_exact(...)` | Zero-codebook Conway–Sloane $E_8$ nearest-point quantization ($R_{\text{cov}}^2(E_8) \le 1 < 2 = R_{\text{cov}}^2(\mathbb{Z}^8)$) and bit-exact dyadic splitting | Exact `Fraction` squared-distance and dyadic-split verification (`0` rounding tolerance). |
| `build_rational_pade3_gelu()` & `eval_rational_pade3_gelu(...)` | 7-scalar rational Padé(3,3) GELU approximant | Pure-NumPy zero-transcendental evaluation (`n_scalars == 7`, `linf_err < 1e-5`). |
| `certify_runtime_margin_guard_exact(scores, bound, ...)` | Real-and-float host margin certification & bound soundness | Separates `None`, `"unbounded"`, and `Fraction(0)`; wraps `verification_kernel.verify_verdict(rec["verdict"])`; refuses `"unbounded"` fail-closed (`holds = False`, `certificate_status = "bounded_incomplete"`). |
| `certify_multichart_contraction_exact(single_err, multi_err, margin, ...)` | Single-chart failure vs. multi-chart error contraction | Checks exact rational clearance (`single_err > margin` vs. `multi_err < margin`). |
| `certify_edit_hodge_curl_exact(ab, ba)` | Non-commuting sequential chart edit Hodge $L^2$ curl floor | Certifies positive Hodge $L^2$ curl floor (`1/4` when commutator `|ab - ba| = 1`); returns `holds = False` when edits commute (`ab == ba`). |
| `verify_ai_receipt_integrity(receipt)` | Fail-closed receipt integrity verification | Validates `proposition_id`, `proposition_statement`, `theorem_applicability` (`theorem_fqn`, `all_hypotheses_satisfied`, `unsatisfied_hypotheses`, `hypotheses`), `decision_projection_sha256`, and 100% compiled resolution against `public_theorem_index.json`. |

### 2.3 Core Integrity Guarantees

- `compile_fused_chart_atlas_resumable` binds every checkpoint to IEEE-754 `binary64` words of `(A, b, queries)` (`model_sha256` + `checkpoint_sha256`), re-verifies every resumed chart and trace entry, matches uninterrupted execution bit-for-bit, and refuses any mutated weight, query, or checkpoint fail-closed.
- `None`, `"unbounded"`, and `Fraction(0)` stay distinct. Every emitted numerical bound or interval uses exact `Fraction` arithmetic (zero `.limit_denominator`, zero tolerance masking) enclosing the measured value or error at emission and verification.
- Every certificate carries `proposition_id`, `proposition_statement`, and `decision_projection_sha256` testing substantive mathematical propositions and refusing vacuous sample-count-only predicates.
- Every receipt binds `theorem_applicability` into `decision_projection_sha256`, refuses `holds = True` whenever any Lean hypothesis is unsatisfied, and checks 100% compiled resolution against `public_theorem_index.json`.

---

## 3. Formal Mathematical Boundaries (`AI-B01`..`AI-B04`)

### `AI-B01`: Exact Real-Field Lean Proofs vs. IEEE-754 Runtime Evaluation
Lean 4 theorems in `AlgebraicInference` prove exact inequalities over $\mathbb{R} / \mathbb{Z} / \mathbb{Q}$. Python runtime evaluators run in IEEE-754 `float64`/NumPy with conservative outward rounding (`frexp`/`ldexp` + $(1 + \tilde\gamma_D)$) and abstain via `OUT_OF_CHART` / `OUT_OF_ATLAS` when certified envelopes are violated.

### `AI-B02`: Zero-Silent-Error Abstention Coverage vs. Global Chart Completeness
Certified multi-chart atlases guarantee zero silent decision errors inside verified balls/tubes (conditional on discharged transport and host bounds `hTrans`, `hHost`, `h1`, `h2`). Inputs outside all certified charts return `OUT_OF_CHART` / `OUT_OF_ATLAS` and fall back to the host model without extrapolation.

### `AI-B03`: Localized Jacobian / Bilinear Envelope Tightness & Conditional Composition
Unconditional Lean geometry covers the $E_8$ covering-radius theorem (`e8_covering_radius_sq_le_one_beats_z8`). Activation-envelope and end-to-end winner lemmas (`algebraic_activation_uniform_envelope_bound`, `algebraic_gpt2_end_to_end_winner_certification`) are conditional error-budget composition lemmas whose pointwise activation bounds are discharged externally (Lean does not formalize the transcendental Padé(3,3) curve itself, and `algebraic_gpt2_end_to_end_winner_certification` is an abstract margin-composition lemma over generic $Y \to \mathbb{R}$ without concrete GPT-2 weights). Domain violations trigger deterministic hypothesis refusal.

### `AI-B04`: Cross-Pillar Topological Betti, Stochastic QIF & Hodge Commutator Bridges Deferred to `atlas-whitebox`
Seven cross-pillar bridge tail theorems (`5` simplicial Eckmann–Hodge Betti bridges, `1` stochastic quantitative-information-flow bridge, and `1` discrete Hodge edit-commutator bridge) are documented in `ALGEBRAIC_INFERENCE_CROSS_PILLAR_BRIDGES.md` and deferred to `atlas-whitebox` composition so `algebraic-inference` depends only on `Mathlib` and `verification-kernel`.

---

## 4. Compiled Lean 4 Theorem Anchors & Manuscript Crosswalk

All theorem FQNs below are validated against `public_theorem_index.json` (`AlgebraicInference`, `v0.1.6`):

| Capability / Domain | Compiled Lean 4 Theorem FQN |
| :--- | :--- |
| $E_8$ covering radius ($R_{\text{cov}}^2 \le 1 < 2$) | `AlgebraicInference.Runtime.AlgebraicE8LatticeWavePadeParityAtlas.e8_covering_radius_sq_le_one_beats_z8` |
| $E_8$ bit-exact dyadic split | `AlgebraicInference.Runtime.AlgebraicE8LatticeWavePadeParityAtlas.e8_bit_exact_dyadic_split` |
| Conditional activation envelope | `AlgebraicInference.Runtime.AlgebraicE8LatticeWavePadeParityAtlas.algebraic_activation_uniform_envelope_bound` |
| Conditional score-margin composition | `AlgebraicInference.Runtime.AlgebraicE8LatticeWavePadeParityAtlas.algebraic_gpt2_end_to_end_winner_certification` |
| Real-and-float host transport certification | `AlgebraicInference.Runtime.FusedWholeModelAtlasRuntime.rounded_chart_transport_margin_certifies_both_real_and_float_host` |
| Three-tier zero-silent-error dispatch | `AlgebraicInference.Runtime.FusedWholeModelAtlasRuntime.three_tier_fused_dispatch_zero_silent_error` |
| Multi-layer depth error recursion | `AlgebraicInference.Runtime.FusedWholeModelAtlasRuntime.multilayer_depth_error_recursion` |
| Chamberwise affine/GLU compiler | `AlgebraicInference.Compilers.ChamberwiseAffineAndGLUCompiler.chamberRampPatch_compiles_exact_outside_slab` |
| Tropical max–min zero-slab compiler | `AlgebraicInference.Compilers.TropicalMaxMinZeroSlabCompiler.evalReLULatticeTree_eq_exactLattice` |
| Whole-block certified cover | `AlgebraicInference.Compilers.WholeBlockGQASwiGLUMicroNet.whole_block_decompiled_micronet_isCertifiedCover` |
| Flip-radius adversary converse | `AlgebraicInference.Foundations.ControlFlipLaw.adversary_flips_of_gt_flipRadius` |

Companion manuscripts: `P04A` (*Sequence Architecture, Optimization & Scaling-Safe Inference*) and integrated survey `P04` (*Sequence Optimization and Algebraic Inference*), plus compiler bridges in `P03`, in `github.com/OperatorPhoenix/open-library`.

Provenance: Research questions, mathematical architecture, and adversarial falsification standards were directed by Phoenix. Lean 4 formalizations and executable Python verifiers were co-developed with AI research agents and checked independently by the Lean 4 kernel (`0 sorry`, standard axioms `[Classical.choice, Quot.sound, propext]`).




### Citation and External Literature

Cite this repository via [`CITATION.cff`](CITATION.cff) (or GitHub's *Cite this repository* sidebar) as `Phoenix (2027), algebraic-inference, https://github.com/OperatorPhoenix/algebraic-inference`. Primary external literature engaged across this package and companion manuscript P04A (and integrated P03 and P04) includes Conway and Sloane (1999, DOI `10.1007/978-1-4757-6568-7`), Higham (2002, DOI `10.1137/1.9780898718027`), and Shazeer (2020, `arXiv:2002.05202`). Full bibliographic records and BibTeX templates live in [`open-library/REFERENCES.md`](https://github.com/OperatorPhoenix/open-library/blob/main/REFERENCES.md).

---

## 5. Extended Verification Recipes (`-B -O` Safe)

### 5.1 Zero-Codebook Conway–Sloane `E8` Covering Radius & 7-Scalar Rational Padé`(3,3)` GELU

```python
from fractions import Fraction
import numpy as np
import algebraic_inference as ai

pts = np.array([[0.5] * 8, [0.25] * 8, [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float64)
rec_e8 = ai.certify_e8_covering_radius_exact(pts)
ai.verify_ai_receipt_integrity(rec_e8)

rec_split = ai.certify_e8_dyadic_split_exact(17, 5, 4, 1, Fraction(16), Fraction(1, 2), Fraction(1, 8))
ai.verify_ai_receipt_integrity(rec_split)

pade = ai.build_rational_pade3_gelu()
if not (rec_e8["holds"] and rec_split["holds"] and pade["n_scalars"] == 7 and pade["linf_err"] < 1e-5):
    raise RuntimeError("E8 or Pade(3,3) verification failed")
print("e8_sq_err:", rec_e8["summary"]["measured_error"], "pade_linf:", round(pade["linf_err"], 8))
```

### 5.2 Runtime-Observable Margin Certification & Exact Bound Soundness (`None` / `"unbounded"` / `0`)

```python
from fractions import Fraction
import algebraic_inference as ai
import verification_kernel as vk

rec_ok = ai.certify_runtime_margin_guard_exact(
    [Fraction(10), Fraction(2), Fraction(1)],
    Fraction(1, 2),
    l_read=Fraction(2),
    score_host=[Fraction(19, 2), Fraction(5, 2), Fraction(1)],
)
ai.verify_ai_receipt_integrity(rec_ok)
v = vk.verify_verdict(rec_ok["verdict"])

rec_unb = ai.certify_runtime_margin_guard_exact([Fraction(10), Fraction(2)], "unbounded")
ai.verify_ai_receipt_integrity(rec_unb)
if not (rec_ok["holds"] and v.holds and (not rec_unb["holds"]) and rec_unb["summary"]["upper_bound"] == "unbounded"):
    raise RuntimeError("Runtime margin bound soundness failed")
print("margin_guard:", rec_ok["certificate_status"], "unbounded_status:", rec_unb["certificate_status"])
```

### 5.3 Model-Bound Resumable Multi-Chart Atlas (`OUT_OF_ATLAS` / `OUT_OF_CHART`, Zero Silent Errors)

```python
import copy
import numpy as np
import algebraic_inference as ai

A = np.array([[2.5, 0.1, -0.2, 0.3], [-1.2, 2.4, 0.1, -0.2], [0.2, -1.0, 2.8, 0.1]], dtype=np.float64)
b = np.array([0.1, -0.05, 0.0], dtype=np.float64)
qs = [(np.array([1.0, 0.0, 0.0, 0.0]), 1.0), (np.array([1.01, 0.0, 0.0, 0.0]), 1.0), (np.array([0.0, 0.0, 1.0, 0.0]), 1.0)]

fresh = ai.compile_fused_chart_atlas_resumable(A, b, qs, source_id="reference-atlas")
snaps = []
try:
    ai.compile_fused_chart_atlas_resumable(A, b, qs, source_id="reference-atlas", stop_after_queries=1, checkpoint=lambda s: snaps.append(copy.deepcopy(s)))
except TimeoutError:
    pass
resumed = ai.compile_fused_chart_atlas_resumable(A, b, qs, source_id="reference-atlas", resume=snaps[0])
if ai.atlas_result_digest(resumed) != ai.atlas_result_digest(fresh) or resumed["silent_errors"] != 0:
    raise RuntimeError("Resumption equivalence failed")
print("resumable_atlas:", resumed["hits"], "hits,", resumed["spawns"], "spawns, silent_errors=", resumed["silent_errors"])
```

### 5.4 Multi-Chart Quadratic Contraction & Non-Commuting Edit Hodge `L^2` Floor

```python
from fractions import Fraction
import algebraic_inference as ai

rec_mc = ai.certify_multichart_contraction_exact(Fraction(4), Fraction(1), Fraction(2), Fraction(2))
ai.verify_ai_receipt_integrity(rec_mc)

rec_hc = ai.certify_edit_hodge_curl_exact(Fraction(3, 2), Fraction(1, 2))
ai.verify_ai_receipt_integrity(rec_hc)

rec_comm = ai.certify_edit_hodge_curl_exact(Fraction(1), Fraction(1))
ai.verify_ai_receipt_integrity(rec_comm)
if not (rec_mc["holds"] and rec_hc["holds"] and (not rec_comm["holds"])):
    raise RuntimeError("Contraction or Hodge curl check failed")
print("multichart_err:", rec_mc["summary"]["multi_chart_err"], "hodge_floor:", rec_hc["summary"]["hodge_l2_floor"])
```
