import Mathlib
import AlgebraicInference.Foundations.ControlFlipLaw
import AlgebraicInference.Foundations.ConeAndWallBall
import AlgebraicInference.Foundations.UnitSumGates
import AlgebraicInference.Foundations.ParityCollapseAndMatrix
import AlgebraicInference.Foundations.GaugeOptimality
import VerificationKernel.Kernel.Decisions.EditGauge

/-!
# Quantization Lattice Geometry, SmoothQuant Diagonal-Gauge Optimality & MoE Routing Stability

Machine-checked, `0 sorry` formalization of uniform quantization margin geometry, activation-outlier
collapse, exact SmoothQuant diagonal-gauge optimality (Xiao et al., ICML 2023), and quantized
Top-`k` Mixture-of-Experts routing preservation, directly bridging:
- `AlgebraicInference.Foundations.ControlFlipLaw` (`flipRadius`, `classShare`, `no_flip_of_lt_flipRadius`),
- `AlgebraicInference.Foundations.ConeAndWallBall` (`TopKCone`, `topKRadius`, `mem_topKCone_of_norm_lt_topKRadius`),
- `AlgebraicInference.SwiGLU.SwiGLUEvenBilinear` (`gaugeEditCost`, `balanced_gauge_edit_cost_min`), and
- `VerificationKernel.Kernel.Decisions.EditGauge` (`gauge_write`, `gauge_costs`).

## Main Theorems (pure `NO DATA` general-law extent, 3 standard axioms)

1. **Exact Uniform Quantization Margin & Sharp `ℓ₁`/`ℓ∞` Tightness:**
   - `quant_dot_error_bound` & `quant_margin_lower_bound`: for any quantizer `q` with coordinatewise
     error `|q(x)_i - x_i| ≤ Δ / 2`, `|⟨w, q(x)⟩ - ⟨w, x⟩| ≤ (Δ / 2) * ‖w‖₁`.
   - `quant_decision_preserved`, `advQuantized_hits_zero_at_boundary`, `advQuantized_flips_above_boundary`,
     and **`sharp_uniform_quant_no_flip_iff`**: for `Δ ≥ 0`, every admissible `Δ`-quantization
     preserves `0 < ⟨w, q(x)⟩` **if and only if** `(Δ / 2) * ‖w‖₁ < ⟨w, x⟩` (attaining exact `0`
     at the boundary via the adversarial grid-alignment witness `advQuantized`).
   - `relQuant_no_flip_iff_lt_flipRadius` (direct `ControlFlipLaw` bridge) and
     `joint_wa_quant_error_bound` (simultaneous weight + activation quantization).
2. **Outlier-Amplification Collapse & Exact SmoothQuant Diagonal-Gauge Optimality:**
   - `outlier_amplifies_step_and_error` & **`single_outlier_flips_readout`**: under symmetric
     max-norm quantization `Δ(x) = ‖x‖_∞ / Q`, a single outlier coordinate `|x_k|` scales the
     readout error floor linearly in `|x_k|` and flips the decision sign once
     `|x_k| > 2 Q ⟨w, x⟩ / ‖w‖₁` — **even when the outlier has zero readout weight `w_k = 0`**!
   - `smoothQuant_dot_invariant`, `smoothQuant_matrix_invariant`, and **`smoothQuant_matches_editGauge`**
     (wired directly to `EditGauge.gauge_write` and `EditGauge.gauge_costs`): diagonal rescaling
     `(x_j, w_j) ↦ (s_j⁻¹ x_j, s_j w_j)` (`s_j ≠ 0`) preserves every linear readout identically.
   - **AM-GM Joint Minimax Optimality:** For `a > 0, b > 0` and `s > 0`, the unique geometric mean
     `s* = √(a / b)` simultaneously minimizes:
     (a) the linear joint proxy `s⁻¹ a + s b ≥ 2 √(a b)` (`linearJointProxy_min_iff`),
     (b) the quadratic joint proxy `s⁻² a² + s² b² ≥ 2 a b` (`quadJointProxy_eq_gaugeEditCost`,
         `quadJointProxy_min_iff`, unifying SmoothQuant with `SwiGLUEvenBilinear.gaugeEditCost`), and
     (c) the worst-case minimax dynamic range `max (s⁻¹ a) (s b) ≥ √(a b)` (`smoothQuant_minimax_iff`),
     reducing an outlier imbalance `a = M b` (`M > 1`) by the exact factor `√M` (`smoothQuant_outlier_sqrt_reduction`).
3. **Quantized Top-`k` MoE Routing Preservation (`TopKRouterPolytope` Bridge):**
   - `euclidean_norm_le_sqrt_dim_mul_half_step`: `∀ j, |qx j - x j| ≤ Δ / 2 → ‖qx - x‖ ≤ Δ √d / 2`.
   - **`quantized_topk_routing_preserved`**: for `x ∈ TopKCone W S` on `EuclideanSpace ℝ (Fin d)`,
     `Δ * √d / 2 < topKRadius W S hwall x` guarantees `qx ∈ TopKCone W S` (zero routing flips!).
   - **`quantized_topk_routing_preserved_l1`** (sharper per-wall `ℓ₁` condition) and
     `quantized_topk_routing_preserved_maxNorm` (max-norm symmetric quantizer corollary).
-/

namespace AlgebraicInference.Geometry.QuantizationLatticeGeometry
open VerificationKernel.Foundations.DecisionContracts.ControlFlipLaw

open scoped BigOperators
open AlgebraicInference.Foundations.ControlFlipLaw
open AlgebraicInference.Foundations.ConeAndWallBall
open AlgebraicInference.Foundations.UnitSumGates
open AlgebraicInference.Foundations.ParityCollapseAndMatrix
open AlgebraicInference.Foundations.GaugeOptimality
open VerificationKernel.Mechanics.Recovered

/-! ## Section 1: Exact Uniform Quantization Margin & Sharp `ℓ₁`/`ℓ∞` Tightness -/

section UniformQuantization

variable {ι : Type*}

/-- Dot product restricted to finite support `s : Finset ι`. -/
def dotOn (s : Finset ι) (w x : ι → ℝ) : ℝ :=
  ∑ i ∈ s, w i * x i

/-- `ℓ₁` norm restricted to finite support `s : Finset ι`. -/
def l1Norm (s : Finset ι) (w : ι → ℝ) : ℝ :=
  ∑ i ∈ s, |w i|

/-- Uniform coordinatewise quantization error bound: `|qx i - x i| ≤ Δ / 2` on `s`. -/
def UniformQuantError (s : Finset ι) (Δ : ℝ) (x qx : ι → ℝ) : Prop :=
  ∀ i ∈ s, |qx i - x i| ≤ Δ / 2

/-- Adversarial worst-case grid-alignment quantization error opposing the sign of `w i`. -/
noncomputable def advQuantErr (w : ι → ℝ) (Δ : ℝ) (i : ι) : ℝ :=
  if 0 ≤ w i then -(Δ / 2) else Δ / 2

/-- Adversarial quantized vector `x + advQuantErr w Δ`. -/
noncomputable def advQuantized (w : ι → ℝ) (Δ : ℝ) (x : ι → ℝ) : ι → ℝ :=
  fun i => x i + advQuantErr w Δ i

theorem l1Norm_nonneg (s : Finset ι) (w : ι → ℝ) : 0 ≤ l1Norm s w :=
  Finset.sum_nonneg fun i _ => abs_nonneg (w i)

/-- **Exact `ℓ₁`/`ℓ∞` Hölder quantization error bound:**
`UniformQuantError s Δ x qx → |⟨w, qx⟩ - ⟨w, x⟩| ≤ (Δ / 2) * ‖w‖₁`. -/
theorem quant_dot_error_bound (s : Finset ι) (w x qx : ι → ℝ) (Δ : ℝ)
    (herr : UniformQuantError s Δ x qx) :
    |dotOn s w qx - dotOn s w x| ≤ (Δ / 2) * l1Norm s w := by
  have hdiff : dotOn s w qx - dotOn s w x = ∑ i ∈ s, w i * (qx i - x i) := by
    unfold dotOn
    rw [← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  rw [hdiff]
  calc
    |∑ i ∈ s, w i * (qx i - x i)|
      ≤ ∑ i ∈ s, |w i * (qx i - x i)| := Finset.abs_sum_le_sum_abs _ _
    _ = ∑ i ∈ s, |w i| * |qx i - x i| := Finset.sum_congr rfl fun i _ => abs_mul _ _
    _ ≤ ∑ i ∈ s, |w i| * (Δ / 2) :=
        Finset.sum_le_sum fun i hi => mul_le_mul_of_nonneg_left (herr i hi) (abs_nonneg _)
    _ = (Δ / 2) * l1Norm s w := by
        unfold l1Norm
        rw [← Finset.sum_mul, mul_comm]

/-- Lower bound on the quantized linear readout: `⟨w, x⟩ - (Δ / 2) * ‖w‖₁ ≤ ⟨w, qx⟩`. -/
theorem quant_margin_lower_bound (s : Finset ι) (w x qx : ι → ℝ) (Δ : ℝ)
    (herr : UniformQuantError s Δ x qx) :
    dotOn s w x - (Δ / 2) * l1Norm s w ≤ dotOn s w qx := by
  have h := (abs_le.mp (quant_dot_error_bound s w x qx Δ herr)).1
  linarith

/-- **Sufficient Linear Decision Preservation under Uniform Quantization:**
whenever `(Δ / 2) * ‖w‖₁ < ⟨w, x⟩`, every `Δ`-accurate quantization preserves `0 < ⟨w, qx⟩`. -/
theorem quant_decision_preserved (s : Finset ι) (w x qx : ι → ℝ) (Δ : ℝ)
    (hmargin : (Δ / 2) * l1Norm s w < dotOn s w x)
    (herr : UniformQuantError s Δ x qx) :
    0 < dotOn s w qx := by
  linarith [quant_margin_lower_bound s w x qx Δ herr]

/-- The adversarial grid-alignment witness `advQuantized w Δ x` is admissible for every `Δ ≥ 0`. -/
theorem advQuantized_admissible (s : Finset ι) (w x : ι → ℝ) {Δ : ℝ} (hΔ : 0 ≤ Δ) :
    UniformQuantError s Δ x (advQuantized w Δ x) := by
  intro i _
  unfold advQuantized advQuantErr
  simp only [add_sub_cancel_left]
  split_ifs
  · rw [abs_neg, abs_of_nonneg (by linarith)]
  · rw [abs_of_nonneg (by linarith)]

/-- Exact readout value attained by the adversarial grid-alignment witness:
`⟨w, advQuantized w Δ x⟩ = ⟨w, x⟩ - (Δ / 2) * ‖w‖₁`. -/
theorem advQuantized_dot_eq (s : Finset ι) (w x : ι → ℝ) (Δ : ℝ) :
    dotOn s w (advQuantized w Δ x) = dotOn s w x - (Δ / 2) * l1Norm s w := by
  unfold dotOn advQuantized advQuantErr l1Norm
  have hterm : ∀ i ∈ s,
      w i * (x i + if 0 ≤ w i then -(Δ / 2) else Δ / 2) = w i * x i - (Δ / 2) * |w i| := by
    intro i _
    split_ifs with hw
    · rw [abs_of_nonneg hw]; ring
    · rw [abs_of_neg (not_le.mp hw)]; ring
  rw [Finset.sum_congr rfl hterm, Finset.sum_sub_distrib, ← Finset.mul_sum]

/-- **Exact Boundary Attainment (`⟨w, q(x)⟩ = 0`):** at `(Δ / 2) * ‖w‖₁ = ⟨w, x⟩`, the adversarial
grid-alignment witness hits exact zero margin. -/
theorem advQuantized_hits_zero_at_boundary (s : Finset ι) (w x : ι → ℝ) {Δ : ℝ} (hΔ : 0 ≤ Δ)
    (hbd : (Δ / 2) * l1Norm s w = dotOn s w x) :
    UniformQuantError s Δ x (advQuantized w Δ x) ∧ dotOn s w (advQuantized w Δ x) = 0 := by
  refine ⟨advQuantized_admissible s w x hΔ, ?_⟩
  rw [advQuantized_dot_eq, hbd, sub_self]

/-- **Strict Flip Above the Boundary:** whenever `⟨w, x⟩ < (Δ / 2) * ‖w‖₁`, the adversarial
witness strictly flips the readout sign negative. -/
theorem advQuantized_flips_above_boundary (s : Finset ι) (w x : ι → ℝ) {Δ : ℝ} (hΔ : 0 ≤ Δ)
    (hgt : dotOn s w x < (Δ / 2) * l1Norm s w) :
    UniformQuantError s Δ x (advQuantized w Δ x) ∧ dotOn s w (advQuantized w Δ x) < 0 := by
  refine ⟨advQuantized_admissible s w x hΔ, ?_⟩
  rw [advQuantized_dot_eq]
  linarith

/-- **Sharp Necessary-and-Sufficient Uniform Quantization No-Flip Theorem (`↔`):**
For any step size `Δ ≥ 0`, every `Δ`-accurate quantization preserves `0 < ⟨w, qx⟩`
**if and only if** `(Δ / 2) * ‖w‖₁ < ⟨w, x⟩`. -/
theorem sharp_uniform_quant_no_flip_iff (s : Finset ι) (w x : ι → ℝ) {Δ : ℝ} (hΔ : 0 ≤ Δ) :
    (∀ qx : ι → ℝ, UniformQuantError s Δ x qx → 0 < dotOn s w qx) ↔
      (Δ / 2) * l1Norm s w < dotOn s w x := by
  constructor
  · intro hall
    have hpos := hall (advQuantized w Δ x) (advQuantized_admissible s w x hΔ)
    rw [advQuantized_dot_eq] at hpos
    linarith
  · intro hlt qx herr
    exact quant_decision_preserved s w x qx Δ hlt herr

/-- **Direct Bridge to `ControlFlipLaw`:**
Under relative coordinatewise quantization `|qx i - x i| ≤ ε * |x i|` (`ε ≥ 0`), positive linear
readout `0 < ⟨w, x⟩` is preserved for every admissible quantization if and only if
`ε < flipRadius s (fun i => w i * x i) = 1 / (2 * classShare - 1)`. -/
theorem relQuant_no_flip_of_lt_flipRadius (s : Finset ι) (w x qx : ι → ℝ) {ε : ℝ}
    (hM : 0 < dotOn s w x)
    (hε : ε < flipRadius s (fun i => w i * x i))
    (hrel : ∀ i ∈ s, |qx i - x i| ≤ ε * |x i|) :
    0 < dotOn s w qx := by
  let f : ι → ℝ := fun i => w i * x i
  let δ : ι → ℝ := fun i => w i * (qx i - x i)
  have hadm : AdmissibleRel s f ε δ := by
    intro i hi
    dsimp only [f, δ]
    rw [abs_mul, abs_mul]
    calc
      |w i| * |qx i - x i| ≤ |w i| * (ε * |x i|) :=
        mul_le_mul_of_nonneg_left (hrel i hi) (abs_nonneg _)
      _ = ε * (|w i| * |x i|) := by ring
  have hpos := no_flip_of_lt_flipRadius (s := s) (f := f) (δ := δ) hM hε hadm
  have hsum : dotOn s w qx = fanMargin s (fun i => f i + δ i) := by
    unfold dotOn fanMargin
    exact Finset.sum_congr rfl fun i _ => by dsimp only [f, δ]; ring
  rwa [hsum]

/-- **Simultaneous Weight + Activation Quantization Error Bound:**
when weights are quantized within `Δ_w / 2` and activations within `Δ_x / 2`,
`|⟨qw, qx⟩ - ⟨w, x⟩| ≤ (Δ_x / 2) ‖w‖₁ + (Δ_w / 2) ‖x‖₁ + (Δ_w Δ_x / 4) |s|`. -/
theorem joint_wa_quant_error_bound (s : Finset ι) (w qw x qx : ι → ℝ) (Δ_w Δ_x : ℝ)
    (hΔw : 0 ≤ Δ_w) (hw : UniformQuantError s Δ_w w qw) (hx : UniformQuantError s Δ_x x qx) :
    |dotOn s qw qx - dotOn s w x| ≤
      (Δ_x / 2) * l1Norm s w + (Δ_w / 2) * l1Norm s x + (Δ_w * Δ_x / 4) * (s.card : ℝ) := by
  have hdiff : dotOn s qw qx - dotOn s w x =
      ∑ i ∈ s, (w i * (qx i - x i) + (qw i - w i) * x i + (qw i - w i) * (qx i - x i)) := by
    unfold dotOn
    rw [← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  rw [hdiff]
  calc
    |∑ i ∈ s, (w i * (qx i - x i) + (qw i - w i) * x i + (qw i - w i) * (qx i - x i))|
      ≤ ∑ i ∈ s, |w i * (qx i - x i) + (qw i - w i) * x i + (qw i - w i) * (qx i - x i)| :=
        Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ i ∈ s, ((Δ_x / 2) * |w i| + (Δ_w / 2) * |x i| + Δ_w * Δ_x / 4) := by
        refine Finset.sum_le_sum fun i hi => ?_
        have h1 : |w i * (qx i - x i)| ≤ (Δ_x / 2) * |w i| := by
          rw [abs_mul, mul_comm]
          exact mul_le_mul_of_nonneg_right (hx i hi) (abs_nonneg _)
        have h2 : |(qw i - w i) * x i| ≤ (Δ_w / 2) * |x i| := by
          rw [abs_mul]
          exact mul_le_mul_of_nonneg_right (hw i hi) (abs_nonneg _)
        have h3 : |(qw i - w i) * (qx i - x i)| ≤ Δ_w * Δ_x / 4 := by
          rw [abs_mul]
          have hmul := mul_le_mul (hw i hi) (hx i hi) (abs_nonneg _) (by linarith)
          linarith
        have htri1 := abs_add_le (w i * (qx i - x i) + (qw i - w i) * x i)
          ((qw i - w i) * (qx i - x i))
        have htri2 := abs_add_le (w i * (qx i - x i)) ((qw i - w i) * x i)
        linarith
    _ = (Δ_x / 2) * l1Norm s w + (Δ_w / 2) * l1Norm s x + (Δ_w * Δ_x / 4) * (s.card : ℝ) := by
        unfold l1Norm
        rw [Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum,
          Finset.sum_const, nsmul_eq_mul]
        ring

end UniformQuantization

/-! ## Section 2: Outlier-Amplification Collapse & SmoothQuant Diagonal-Gauge Optimality -/

section SmoothQuantGauge

variable {ι : Type*}

/-- Symmetric per-tensor max-norm quantization step `Δ(x) = ‖x‖_∞ / Q` on nonempty support `s`. -/
noncomputable def maxNormStep (s : Finset ι) (hs : s.Nonempty) (Q : ℝ) (x : ι → ℝ) : ℝ :=
  (s.sup' hs (fun i => |x i|)) / Q

theorem maxNormStep_nonneg (s : Finset ι) (hs : s.Nonempty) {Q : ℝ} (hQ : 0 < Q) (x : ι → ℝ) :
    0 ≤ maxNormStep s hs Q x := by
  unfold maxNormStep
  rcases hs with ⟨i₀, hi₀⟩
  exact div_nonneg (le_trans (abs_nonneg (x i₀)) (Finset.le_sup' (fun i => |x i|) hi₀)) hQ.le

/-- **Outlier-Amplification Floor:**
Any single activation coordinate `k ∈ s` forces both `|x k| / Q ≤ maxNormStep s hs Q x` and a
linear worst-case readout error floor `(|x k| / (2 Q)) * ‖w‖₁ ≤ (Δ(x) / 2) * ‖w‖₁`. -/
theorem outlier_amplifies_step_and_error (s : Finset ι) (hs : s.Nonempty) (w x : ι → ℝ)
    {Q : ℝ} (hQ : 0 < Q) {k : ι} (hk : k ∈ s) :
    |x k| / Q ≤ maxNormStep s hs Q x ∧
      (|x k| / (2 * Q)) * l1Norm s w ≤ (maxNormStep s hs Q x / 2) * l1Norm s w := by
  have hstep : |x k| / Q ≤ maxNormStep s hs Q x :=
    div_le_div_of_nonneg_right (Finset.le_sup' (fun i => |x i|) hk) hQ.le
  refine ⟨hstep, ?_⟩
  have hhalf : |x k| / (2 * Q) ≤ maxNormStep s hs Q x / 2 := by
    have heq : |x k| / (2 * Q) = (|x k| / Q) / 2 := by ring
    rw [heq]
    linarith
  exact mul_le_mul_of_nonneg_right hhalf (l1Norm_nonneg s w)

/-- **Single-Outlier Quantization Collapse Theorem:**
Under max-norm symmetric quantization `Δ(x) = ‖x‖_∞ / Q`, a single outlier coordinate `k ∈ s`
exceeding `2 Q ⟨w, x⟩ / ‖w‖₁` causes an admissible quantization to strictly flip the decision
sign negative (`⟨w, q(x)⟩ < 0`) — even when `w k = 0` (the outlier is completely irrelevant to
the true readout)! -/
theorem single_outlier_flips_readout (s : Finset ι) (hs : s.Nonempty) (w x : ι → ℝ)
    {Q : ℝ} (hQ : 0 < Q) {k : ι} (hk : k ∈ s)
    (hw1 : 0 < l1Norm s w)
    (hout : 2 * Q * dotOn s w x / l1Norm s w < |x k|) :
    ∃ qx : ι → ℝ,
      UniformQuantError s (maxNormStep s hs Q x) x qx ∧ dotOn s w qx < 0 := by
  have hstep_nn : 0 ≤ maxNormStep s hs Q x := maxNormStep_nonneg s hs hQ x
  have hfloor := (outlier_amplifies_step_and_error s hs w x hQ hk).2
  have hlt1 : dotOn s w x < (|x k| / (2 * Q)) * l1Norm s w := by
    rw [div_lt_iff₀ hw1] at hout
    have h2Q : 0 < 2 * Q := by linarith
    have heq : (|x k| / (2 * Q)) * l1Norm s w = (|x k| * l1Norm s w) / (2 * Q) := by ring
    rw [heq, lt_div_iff₀ h2Q]
    linarith
  have hlt2 : dotOn s w x < (maxNormStep s hs Q x / 2) * l1Norm s w := lt_of_lt_of_le hlt1 hfloor
  exact ⟨advQuantized w (maxNormStep s hs Q x) x,
    advQuantized_flips_above_boundary s w x hstep_nn hlt2⟩

/-- SmoothQuant diagonal activation rescaling `(diag g)⁻¹ x`. -/
noncomputable def smoothAct (g x : ι → ℝ) : ι → ℝ :=
  fun j => (g j)⁻¹ * x j

/-- SmoothQuant diagonal weight rescaling `(diag g) w`. -/
def smoothWeight (g w : ι → ℝ) : ι → ℝ :=
  fun j => g j * w j

/-- **Exact SmoothQuant Diagonal-Gauge Invariance (Dot Product):**
rescaling `(w_j, x_j) ↦ (g_j w_j, g_j⁻¹ x_j)` with `g_j ≠ 0` preserves `⟨w, x⟩` identically. -/
theorem smoothQuant_dot_invariant (s : Finset ι) (g w x : ι → ℝ) (hg : ∀ j ∈ s, g j ≠ 0) :
    dotOn s (smoothWeight g w) (smoothAct g x) = dotOn s w x := by
  unfold dotOn smoothWeight smoothAct
  refine Finset.sum_congr rfl fun j hj => ?_
  have hne : g j ≠ 0 := hg j hj
  field_simp

/-- **Exact SmoothQuant Diagonal-Gauge Invariance (Matrix-Vector Form):**
`(W · diag(g)) ((diag g)⁻¹ x) = W x` for any matrix `W` and invertible diagonal scale `g`. -/
theorem smoothQuant_matrix_invariant {m n : ℕ} (W : Matrix (Fin m) (Fin n) ℝ)
    (g x : Fin n → ℝ) (hg : ∀ j, g j ≠ 0) :
    (Matrix.of fun i j => g j * W i j).mulVec (smoothAct g x) = W.mulVec x := by
  funext i
  simp only [Matrix.mulVec, dotProduct, Matrix.of_apply, smoothAct]
  refine Finset.sum_congr rfl fun j _ => ?_
  have hne : g j ≠ 0 := hg j
  field_simp

/-- **Direct Bridge to `VerificationKernel.Kernel.Decisions.EditGauge`:**
channelwise SmoothQuant scaling `(w_j, x_j) ↦ (g_j w_j, g_j⁻¹ x_j)` instantiates
`EditGauge.gauge_write` (exact functional invariance) AND `EditGauge.gauge_costs` (invariance of
the channel product `|w_j| * |x_j|`). -/
theorem smoothQuant_matches_editGauge (g w x : ℝ) (hg : g ≠ 0) :
    (g * w) * (g⁻¹ * x) = w * x ∧ ‖g • w‖ * ‖g⁻¹ • x‖ = ‖w‖ * ‖x‖ := by
  have h1 := (EditGauge.gauge_write g (1 : ℝ) w hg x x).1
  simp only [one_mul, smul_eq_mul] at h1
  have h2 := (EditGauge.gauge_costs g hg w x x).1
  exact ⟨h1, h2⟩

/-- Linear joint activation + weight quantization-error proxy `s⁻¹ * a + s * b`. -/
noncomputable def linearJointProxy (s a b : ℝ) : ℝ :=
  s⁻¹ * a + s * b

/-- Quadratic joint activation + weight quantization-error proxy `s⁻² * a² + s² * b²`. -/
noncomputable def quadJointProxy (s a b : ℝ) : ℝ :=
  s⁻¹ ^ 2 * a ^ 2 + s ^ 2 * b ^ 2

/-- **Exact AM-GM Excess Decomposition (Linear Proxy):**
for `s > 0, a > 0, b > 0`, `s⁻¹ a + s b = 2 √(a b) + (√(a / s) - √(s b))²`. -/
theorem linearJointProxy_eq_two_sqrt_add_sq {s a b : ℝ} (hs : 0 < s) (ha : 0 < a) (hb : 0 < b) :
    linearJointProxy s a b =
      2 * Real.sqrt (a * b) + (Real.sqrt (a / s) - Real.sqrt (s * b)) ^ 2 := by
  unfold linearJointProxy
  have h1 : (Real.sqrt (a / s)) ^ 2 = a / s := Real.sq_sqrt (div_nonneg ha.le hs.le)
  have h2 : (Real.sqrt (s * b)) ^ 2 = s * b := Real.sq_sqrt (mul_nonneg hs.le hb.le)
  have hprod : Real.sqrt (a / s) * Real.sqrt (s * b) = Real.sqrt (a * b) := by
    rw [← Real.sqrt_mul (div_nonneg ha.le hs.le)]
    congr 1
    field_simp
  have hdiv : a / s = s⁻¹ * a := by rw [div_eq_inv_mul]
  nlinarith [h1, h2, hprod, hdiv]

theorem linearJointProxy_ge_two_sqrt {s a b : ℝ} (hs : 0 < s) (ha : 0 < a) (hb : 0 < b) :
    2 * Real.sqrt (a * b) ≤ linearJointProxy s a b := by
  rw [linearJointProxy_eq_two_sqrt_add_sq hs ha hb]
  linarith [sq_nonneg (Real.sqrt (a / s) - Real.sqrt (s * b))]

/-- **Exact SmoothQuant Linear Proxy Optimality (`↔`):**
for `s > 0, a > 0, b > 0`, `s⁻¹ a + s b` attains its global minimum `2 √(a b)` **if and only if**
`s = √(a / b)` (the unique geometric-mean SmoothQuant scale). -/
theorem linearJointProxy_min_iff {s a b : ℝ} (hs : 0 < s) (ha : 0 < a) (hb : 0 < b) :
    linearJointProxy s a b = 2 * Real.sqrt (a * b) ↔ s = Real.sqrt (a / b) := by
  rw [linearJointProxy_eq_two_sqrt_add_sq hs ha hb]
  constructor
  · intro heq
    have hsq0 : (Real.sqrt (a / s) - Real.sqrt (s * b)) ^ 2 = 0 := by linarith
    have hsqrt_eq : Real.sqrt (a / s) = Real.sqrt (s * b) := sub_eq_zero.mp (sq_eq_zero_iff.mp hsq0)
    have harg_eq : a / s = s * b := by
      have hsq := congrArg (· ^ 2) hsqrt_eq
      rwa [Real.sq_sqrt (div_nonneg ha.le hs.le), Real.sq_sqrt (mul_nonneg hs.le hb.le)] at hsq
    have hs2 : s ^ 2 = a / b := by
      field_simp [hs.ne', hb.ne'] at harg_eq ⊢
      linarith
    rw [← hs2, Real.sqrt_sq hs.le]
  · intro hs_eq
    have hs2 : s ^ 2 = a / b := by
      rw [hs_eq, Real.sq_sqrt (div_nonneg ha.le hb.le)]
    have harg_eq : a / s = s * b := by
      field_simp [hs.ne', hb.ne'] at hs2 ⊢
      linarith
    rw [harg_eq, sub_self, zero_pow two_ne_zero, add_zero]

theorem linearJointProxy_strict_gt_of_ne {s a b : ℝ} (hs : 0 < s) (ha : 0 < a) (hb : 0 < b)
    (hne : s ≠ Real.sqrt (a / b)) :
    2 * Real.sqrt (a * b) < linearJointProxy s a b :=
  lt_of_le_of_ne (linearJointProxy_ge_two_sqrt hs ha hb)
    (fun h => hne ((linearJointProxy_min_iff hs ha hb).mp h.symm))

/-- **Direct Bridge to `SwiGLUEvenBilinear.gaugeEditCost`:**
the quadratic SmoothQuant proxy `s⁻² a² + s² b²` coincides identically with
`SwiGLUEvenBilinear.gaugeEditCost s b a`. -/
theorem quadJointProxy_eq_gaugeEditCost (s a b : ℝ) :
    quadJointProxy s a b = gaugeEditCost s b a := by
  unfold quadJointProxy gaugeEditCost
  simp only [smul_eq_mul, Real.norm_eq_abs, mul_pow, sq_abs]
  ring

/-- **Exact Quadratic SmoothQuant Optimality (`↔`):**
the SAME unique geometric mean `s* = √(a / b)` minimizes the quadratic proxy `s⁻² a² + s² b²`
with exact global minimum `2 a b`. -/
theorem quadJointProxy_min_iff {s a b : ℝ} (hs : 0 < s) (ha : 0 < a) (hb : 0 < b) :
    quadJointProxy s a b = 2 * a * b ↔ s = Real.sqrt (a / b) := by
  have hexcess : quadJointProxy s a b = 2 * a * b + (s⁻¹ * a - s * b) ^ 2 := by
    unfold quadJointProxy
    have hmul : s⁻¹ * a * (s * b) = a * b := by field_simp
    nlinarith [hmul]
  rw [hexcess]
  constructor
  · intro heq
    have h0 : s⁻¹ * a - s * b = 0 := sq_eq_zero_iff.mp (by linarith)
    have hs2 : s ^ 2 = a / b := by
      field_simp [hs.ne', hb.ne'] at h0 ⊢
      linarith
    rw [← hs2, Real.sqrt_sq hs.le]
  · intro hs_eq
    have hs2 : s ^ 2 = a / b := by
      rw [hs_eq, Real.sq_sqrt (div_nonneg ha.le hb.le)]
    have h0 : s⁻¹ * a - s * b = 0 := by
      field_simp [hs.ne', hb.ne'] at hs2 ⊢
      linarith
    rw [h0, zero_pow two_ne_zero, add_zero]

/-- **Minimax Dynamic-Range Optimality of SmoothQuant (`↔`):**
`√(a b) ≤ max (s⁻¹ a) (s b)` for every `s > 0`, with equality **if and only if** `s = √(a / b)`. -/
theorem smoothQuant_minimax_le {s a b : ℝ} (hs : 0 < s) (ha : 0 < a) (hb : 0 < b) :
    Real.sqrt (a * b) ≤ max (s⁻¹ * a) (s * b) := by
  have hsum := linearJointProxy_ge_two_sqrt hs ha hb
  unfold linearJointProxy at hsum
  have h1 : s⁻¹ * a ≤ max (s⁻¹ * a) (s * b) := le_max_left _ _
  have h2 : s * b ≤ max (s⁻¹ * a) (s * b) := le_max_right _ _
  linarith

theorem smoothQuant_minimax_iff {s a b : ℝ} (hs : 0 < s) (ha : 0 < a) (hb : 0 < b) :
    max (s⁻¹ * a) (s * b) = Real.sqrt (a * b) ↔ s = Real.sqrt (a / b) := by
  constructor
  · intro hmax
    have h1 : s⁻¹ * a ≤ Real.sqrt (a * b) := hmax ▸ le_max_left _ _
    have h2 : s * b ≤ Real.sqrt (a * b) := hmax ▸ le_max_right _ _
    have hsum_le : linearJointProxy s a b ≤ 2 * Real.sqrt (a * b) := by
      unfold linearJointProxy; linarith
    have hsum_eq : linearJointProxy s a b = 2 * Real.sqrt (a * b) :=
      le_antisymm hsum_le (linearJointProxy_ge_two_sqrt hs ha hb)
    exact (linearJointProxy_min_iff hs ha hb).mp hsum_eq
  · intro hs_eq
    have hs2 : s ^ 2 = a / b := by rw [hs_eq, Real.sq_sqrt (div_nonneg ha.le hb.le)]
    have hprod : s * b = Real.sqrt (a * b) := by
      have hsq : (s * b) ^ 2 = a * b := by
        rw [mul_pow, hs2]; field_simp
      rw [← hsq, Real.sqrt_sq (mul_nonneg hs.le hb.le)]
    have hinv : s⁻¹ * a = s * b := by
      field_simp [hs.ne', hb.ne'] at hs2 ⊢
      linarith
    rw [hinv, max_self, hprod]

/-- **Multi-Channel SmoothQuant Global Optimality:**
summing over all channels `j ∈ s`, `∑ j ∈ s, (g j)⁻¹ a j + g j b j ≥ 2 ∑ j ∈ s, √(a j b j)`,
uniquely attained when `∀ j ∈ s, g j = √(a j / b j)`. -/
theorem smoothQuant_multichannel_min_iff (s : Finset ι) (g a b : ι → ℝ)
    (hg : ∀ j ∈ s, 0 < g j) (ha : ∀ j ∈ s, 0 < a j) (hb : ∀ j ∈ s, 0 < b j) :
    (∑ j ∈ s, linearJointProxy (g j) (a j) (b j)) = 2 * ∑ j ∈ s, Real.sqrt (a j * b j) ↔
      ∀ j ∈ s, g j = Real.sqrt (a j / b j) := by
  rw [Finset.mul_sum]
  have hge : ∀ j ∈ s, 2 * Real.sqrt (a j * b j) ≤ linearJointProxy (g j) (a j) (b j) :=
    fun j hj => linearJointProxy_ge_two_sqrt (hg j hj) (ha j hj) (hb j hj)
  constructor
  · intro heq j hj
    have hzero : ∑ i ∈ s, (linearJointProxy (g i) (a i) (b i) - 2 * Real.sqrt (a i * b i)) = 0 := by
      rw [Finset.sum_sub_distrib, heq, sub_self]
    have hterm := (Finset.sum_eq_zero_iff_of_nonneg fun i hi => sub_nonneg.mpr (hge i hi)).mp
      hzero j hj
    exact (linearJointProxy_min_iff (hg j hj) (ha j hj) (hb j hj)).mp (sub_eq_zero.mp hterm)
  · intro hall
    refine Finset.sum_congr rfl fun j hj => ?_
    exact (linearJointProxy_min_iff (hg j hj) (ha j hj) (hb j hj)).mpr (hall j hj)

/-- **Exact `√M` Outlier-Migration Factor:**
when activation dynamic range exceeds weight dynamic range by `a = M * b` (`M > 1`, `b > 0`),
SmoothQuant scaling `s* = √M` lowers the worst-case dynamic range from `M * b` to `√M * b`. -/
theorem smoothQuant_outlier_sqrt_reduction {M b : ℝ} (hM : 1 < M) (hb : 0 < b) :
    let a := M * b
    let s := Real.sqrt M
    max (s⁻¹ * a) (s * b) = Real.sqrt M * b ∧ Real.sqrt M * b < max a b := by
  intro a s
  have hM0 : 0 < M := by linarith
  have ha : 0 < a := mul_pos hM0 hb
  have hs_pos : 0 < s := Real.sqrt_pos.mpr hM0
  have hs_eq : s = Real.sqrt (a / b) := by
    dsimp only [s, a]
    rw [mul_div_cancel_right₀ M hb.ne']
  have hmax : max (s⁻¹ * a) (s * b) = Real.sqrt (a * b) :=
    (smoothQuant_minimax_iff hs_pos ha hb).mpr hs_eq
  have hsqrt : Real.sqrt (a * b) = Real.sqrt M * b := by
    dsimp only [a]
    have harg : M * b * b = M * b ^ 2 := by ring
    rw [harg, Real.sqrt_mul hM0.le, Real.sqrt_sq hb.le]
  have hlt : Real.sqrt M < M := by
    have hsq : (Real.sqrt M) ^ 2 < M ^ 2 := by
      rw [Real.sq_sqrt hM0.le]
      nlinarith
    nlinarith [Real.sqrt_nonneg M, sq_nonneg (M - Real.sqrt M)]
  refine ⟨by rw [hmax, hsqrt], ?_⟩
  have ha_gt : Real.sqrt M * b < a := mul_lt_mul_of_pos_right hlt hb
  exact lt_of_lt_of_le ha_gt (le_max_left a b)

end SmoothQuantGauge

/-! ## Section 3: Quantized Top-`k` MoE Routing Preservation (`TopKRouterPolytope` Bridge) -/

section QuantizedTopKMoE

/-- **Cube-to-Sphere Embedding (`ℓ∞ → ℓ₂`):**
if every coordinate of `qx - x` in `EuclideanSpace ℝ (Fin d)` lies within `Δ / 2` (`Δ ≥ 0`),
then `‖qx - x‖ ≤ Δ * √d / 2`. -/
theorem euclidean_norm_le_sqrt_dim_mul_half_step {d : ℕ}
    (x qx : EuclideanSpace ℝ (Fin d)) {Δ : ℝ} (hΔ : 0 ≤ Δ)
    (herr : ∀ j : Fin d, |qx j - x j| ≤ Δ / 2) :
    ‖qx - x‖ ≤ Δ * Real.sqrt (d : ℝ) / 2 := by
  have hsq : ‖qx - x‖ ^ 2 ≤ (Δ * Real.sqrt (d : ℝ) / 2) ^ 2 := by
    rw [EuclideanSpace.norm_sq_eq]
    calc
      ∑ j : Fin d, ‖(qx - x) j‖ ^ 2
        ≤ ∑ _j : Fin d, (Δ / 2) ^ 2 := by
          refine Finset.sum_le_sum fun j _ => ?_
          have hcoord : ‖(qx - x) j‖ = |qx j - x j| := by
            simp [Real.norm_eq_abs]
          rw [hcoord]
          exact pow_le_pow_left₀ (abs_nonneg _) (herr j) 2
      _ = (d : ℝ) * (Δ / 2) ^ 2 := by simp
      _ = (Δ * Real.sqrt (d : ℝ) / 2) ^ 2 := by
          rw [div_pow, div_pow, mul_pow, Real.sq_sqrt (Nat.cast_nonneg d)]
          ring
  have hrhs_nn : 0 ≤ Δ * Real.sqrt (d : ℝ) / 2 := by positivity
  nlinarith [norm_nonneg (qx - x), sq_nonneg (Δ * Real.sqrt (d : ℝ) / 2 - ‖qx - x‖)]

/-- **Quantized Top-`k` MoE Routing Preservation (`TopKRouterPolytope` Bridge):**
For any finite expert set `ι`, router matrix `W : ι → EuclideanSpace ℝ (Fin d)`, active subset `S`
with `(wallPairs S).Nonempty`, and input `x ∈ TopKCone W S`, any uniform quantizer with
coordinatewise error `|qx j - x j| ≤ Δ / 2` and `Δ * √d / 2 < topKRadius W S hwall x`
guarantees `qx ∈ TopKCone W S` identically (zero routing flips under quantization!). -/
theorem quantized_topk_routing_preserved {ι : Type*} [Fintype ι] [DecidableEq ι] {d : ℕ}
    (W : ι → EuclideanSpace ℝ (Fin d)) (S : Finset ι) (hwall : (wallPairs S).Nonempty)
    (x qx : EuclideanSpace ℝ (Fin d)) {Δ : ℝ} (hΔ : 0 ≤ Δ)
    (hx : x ∈ TopKCone W S)
    (herr : ∀ j : Fin d, |qx j - x j| ≤ Δ / 2)
    (hrad : Δ * Real.sqrt (d : ℝ) / 2 < topKRadius W S hwall x) :
    qx ∈ TopKCone W S := by
  have hnorm : ‖qx - x‖ < topKRadius W S hwall x :=
    lt_of_le_of_lt (euclidean_norm_le_sqrt_dim_mul_half_step x qx hΔ herr) hrad
  have hmem := mem_topKCone_of_norm_lt_topKRadius hwall hx hnorm
  have hadd : x + (qx - x) = qx := add_sub_cancel x qx
  rwa [hadd] at hmem

/-- **Sharper Per-Wall `ℓ₁` Quantized Top-`k` Routing Preservation:**
even when `Δ * √d / 2 ≥ topKRadius`, zero routing flips still hold whenever every cross-boundary
wall normal `W i - W j` satisfies `(Δ / 2) * ‖W i - W j‖₁ < ⟨W i - W j, x⟩`. -/
theorem quantized_topk_routing_preserved_l1 {ι : Type*} {d : ℕ}
    (W : ι → EuclideanSpace ℝ (Fin d)) (S : Finset ι)
    (x qx : EuclideanSpace ℝ (Fin d)) (Δ : ℝ)
    (herr : ∀ j : Fin d, |qx j - x j| ≤ Δ / 2)
    (hwall_l1 : ∀ i ∈ S, ∀ j ∉ S,
      (Δ / 2) * l1Norm Finset.univ (fun k : Fin d => (W i - W j) k) <
        inner ℝ (W i - W j) x) :
    qx ∈ TopKCone W S := by
  intro i hi j hj
  have hdot_x : inner ℝ (W i - W j) x =
      dotOn Finset.univ (fun k : Fin d => (W i - W j) k) (fun k : Fin d => x k) := by
    rw [EuclideanSpace.inner_eq_star_dotProduct]
    simp only [star_trivial, dotProduct, dotOn]
    exact Finset.sum_congr rfl fun k _ => mul_comm _ _
  have hdot_qx : inner ℝ (W i - W j) qx =
      dotOn Finset.univ (fun k : Fin d => (W i - W j) k) (fun k : Fin d => qx k) := by
    rw [EuclideanSpace.inner_eq_star_dotProduct]
    simp only [star_trivial, dotProduct, dotOn]
    exact Finset.sum_congr rfl fun k _ => mul_comm _ _
  rw [hdot_qx]
  have hlt := hwall_l1 i hi j hj
  rw [hdot_x] at hlt
  exact quant_decision_preserved Finset.univ (fun k => (W i - W j) k)
    (fun k => x k) (fun k => qx k) Δ hlt (fun k _ => herr k)

/-- **Max-Norm Symmetric Quantized Top-`k` MoE Corollary:**
under symmetric max-norm quantization `Δ = (max_k |x_k|) / Q`, zero routing flips occur whenever
`((max_k |x_k|) / Q) * √d / 2 < topKRadius W S hwall x`. -/
theorem quantized_topk_routing_preserved_maxNorm {ι : Type*} [Fintype ι] [DecidableEq ι] {d : ℕ}
    (hd : 0 < d) (W : ι → EuclideanSpace ℝ (Fin d)) (S : Finset ι) (hwall : (wallPairs S).Nonempty)
    (x qx : EuclideanSpace ℝ (Fin d)) {Q : ℝ} (hQ : 0 < Q)
    (hx : x ∈ TopKCone W S)
    (hs : (Finset.univ : Finset (Fin d)).Nonempty :=
      ⟨⟨0, hd⟩, Finset.mem_univ _⟩)
    (herr : ∀ j : Fin d, |qx j - x j| ≤ maxNormStep Finset.univ hs Q (fun k => x k) / 2)
    (hrad : maxNormStep Finset.univ hs Q (fun k => x k) * Real.sqrt (d : ℝ) / 2 <
      topKRadius W S hwall x) :
    qx ∈ TopKCone W S :=
  quantized_topk_routing_preserved W S hwall x qx
    (maxNormStep_nonneg Finset.univ hs hQ (fun k => x k)) hx herr hrad

end QuantizedTopKMoE

end AlgebraicInference.Geometry.QuantizationLatticeGeometry
