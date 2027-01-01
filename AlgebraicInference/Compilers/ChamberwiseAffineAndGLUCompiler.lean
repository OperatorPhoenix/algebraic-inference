import Mathlib
import AlgebraicInference.Foundations.ZaslavskyAndDepthL
import AlgebraicInference.Foundations.Sharpness2D
import AlgebraicInference.Foundations.ReLUArbitraryDimWall
import AlgebraicInference.Foundations.FiniteStoneZaslavskyCore
import AlgebraicInference.Foundations.UnitSumGates
import AlgebraicInference.Foundations.ParityCollapseAndMatrix
import AlgebraicInference.Foundations.GaugeOptimality

/-!
# Constructive Compilation of Chamberwise-Affine and Spectral Quadratic RDT Datasheets

Machine-checked, `0 sorry` formalization (`[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) establishing exact constructive compilers and architectural boundary
criteria from polyhedral (`ChamberwiseAffineSubmodule`) and symmetric quadratic RDT datasheets to
ReLU, clipped-ramp ReGLU, and antipodal-paired GLU / Pre-Norm networks:

1. **1-Layer ReLU Wall-Jump Rank-1 Cocycle & Constructive Recovery (`ENS1`):**
   - Across any two sign profiles `Function.update σ i₀ true` and `Function.update σ i₀ false`
     differing at a single hyperplane `i₀`, the effective slope and intercept jumps of
     `relu1Layer c u a b w` are strictly locked to `(a i₀ • w i₀, a i₀ * b i₀)` independently of
     all other sign bits (`relu1Layer_wall_slope_jump_rank1`, `relu1Layer_wall_bias_jump_rank1`),
     forcing every 2-hyperplane 4-chamber mixed slope difference to vanish.
   - Conversely, whenever a chamberwise-affine specification satisfies this additive wall-jump
     expansion, `relu1Layer` realizes it with zero error across every `ClosedSignCell`
     (`relu1Layer_constructive_synthesis_exact`).
2. **4-Chamber Quadrant Gating Obstruction (`ENS2`):**
   - The 2-D gated quadrant datasheet `quadrantGateDatasheet(x₀, x₁) = if x₀ > 0 ∧ x₁ > 0 then x₁ else 0`
     belongs to `ChamberwiseAffineSubmodule (orthCoordNormals 2) 0`, yet admits **no** 1-layer ReLU
     realization on the coordinate axes for any biases `b : Fin 2 → ℝ`
     (`quadrantGate_not_1layer_relu_on_axes`, `quadrantGate_not_1layer_relu_any_axis_bias`).
3. **Exact `δ`-Slab Clipped-Ramp ReGLU Chamber Compiler (`ENS3`):**
   - The 2-ReLU clipped indicator `rampGate δ z = (max(z + δ, 0) - max(z - δ, 0)) / (2 δ)` lies in
     `[0, 1]` everywhere and equals `1` on `[δ, ∞)` and `0` on `(-∞, -δ]`.
   - Product-gated chamber patching `chamberRampPatch` compiles **every** chamberwise-affine
     datasheet with `0.0` approximation error across all `δ`-cleared chamber interiors
     (`chamberRampPatch_compiles_exact_outside_slab`).
4. **Spectral Antipodal-Paired GLU & Pre-Norm Quadratic RDT Compiler (`ENS4`):**
   - Building on `antipodal_twin_eq_bilinear`, `2k` antipodal-paired unit-sum GLU neurons
     (`SwiGLU`, `GeGLU`, `ReGLU`) synthesize any symmetric eigensystem `∑_r λ_r ⟨q_r, x⟩²` globally
     with zero odd-part / Taylor error (`spectralAntipodalGLU_eq_quadratic`), preserve exact output
     under AM-GM norm balancing (`balancedAntipodalGLU_eq_quadratic`), and realize the exact
     scale-invariant quadratic cone `{x | 0 < ∑_r λ_r ⟨q_r, x⟩²}` under Pre-Norm denominator scaling
     (`prenorm_spectralAntipodalGLU_pos_iff`).
-/

set_option autoImplicit false

namespace AlgebraicInference.Compilers.ChamberwiseAffineAndGLUCompiler

open scoped BigOperators
open Finset
open VerificationKernel.Mechanics.Recovered
open AlgebraicInference.Foundations.ZaslavskyAndDepthL
open AlgebraicInference.Foundations.Sharpness2D
open AlgebraicInference.Foundations.ReLUArbitraryDimWall
open AlgebraicInference.Foundations.FiniteStoneZaslavskyCore
open AlgebraicInference.Foundations.UnitSumGates
open AlgebraicInference.Foundations.ParityCollapseAndMatrix
open AlgebraicInference.Foundations.GaugeOptimality

noncomputable section

/-! ## Section 1: 1-Layer ReLU Wall-Jump Rank-1 Cocycle & Constructive Synthesis (`ENS1`) -/

section ReLUWallJumpCocycle

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Effective slope vector `u + ∑_{σ_i = true} a_i • w_i` of `relu1Layer` on sign chamber `σ`. -/
def relu1LayerEffectiveSlope {m : ℕ} (u : E) (a : Fin m → ℝ) (w : Fin m → E)
    (σ : Fin m → Bool) : E :=
  u + ∑ i : Fin m, if σ i then a i • w i else 0

/-- Effective scalar intercept `c + ∑_{σ_i = true} a_i b_i` of `relu1Layer` on sign chamber `σ`. -/
def relu1LayerEffectiveBias {m : ℕ} (c : ℝ) (a b : Fin m → ℝ) (σ : Fin m → Bool) : ℝ :=
  c + ∑ i : Fin m, if σ i then a i * b i else 0

/-- On every `ClosedSignCell w b σ`, `relu1Layer` equals its effective affine functional. -/
theorem relu1Layer_eq_effective_on_closedSignCell {m : ℕ} (c : ℝ) (u : E)
    (a b : Fin m → ℝ) (w : Fin m → E) (σ : Fin m → Bool) {x : E}
    (hx : x ∈ ClosedSignCell w b σ) :
    relu1Layer c u a b w x =
      relu1LayerEffectiveBias c a b σ + inner ℝ (relu1LayerEffectiveSlope u a w σ) x := by
  unfold relu1Layer relu1LayerEffectiveBias relu1LayerEffectiveSlope
  rw [inner_add_left, sum_inner]
  have hterm : ∀ i : Fin m,
      a i * max (inner ℝ (w i) x + b i) 0 =
        (if σ i then a i * b i else 0) + inner ℝ (if σ i then a i • w i else 0) x := fun i => by
    have hi := hx i
    cases hσ : σ i
    · simp only [hσ, Bool.false_eq_true, ↓reduceIte, inner_zero_left, add_zero] at hi ⊢
      rw [max_eq_right hi, mul_zero]
    · simp only [hσ, ↓reduceIte] at hi ⊢
      rw [max_eq_left hi, real_inner_smul_left]
      ring
  simp_rw [hterm, Finset.sum_add_distrib]
  ring

/-- **1-Layer ReLU Wall-Slope Jump Cocycle (`ENS1a`):** flipping hyperplane `i₀` from `false` to
`true` jumps the effective slope by `a i₀ • w i₀`, independently of all other sign coordinates. -/
theorem relu1Layer_wall_slope_jump_rank1 {m : ℕ} (u : E) (a : Fin m → ℝ) (w : Fin m → E)
    (σ : Fin m → Bool) (i₀ : Fin m) :
    relu1LayerEffectiveSlope u a w (Function.update σ i₀ true) -
      relu1LayerEffectiveSlope u a w (Function.update σ i₀ false) = a i₀ • w i₀ := by
  unfold relu1LayerEffectiveSlope
  rw [add_sub_add_left_eq_sub, ← Finset.sum_sub_distrib]
  rw [Finset.sum_eq_single i₀]
  · simp
  · intro j _ hji
    simp [Function.update_of_ne hji]
  · intro hi₀
    exact absurd (Finset.mem_univ i₀) hi₀

/-- **1-Layer ReLU Wall-Intercept Jump Cocycle (`ENS1b`):** flipping hyperplane `i₀` from `false`
to `true` jumps the effective bias by `a i₀ * b i₀`, independently of all other sign coordinates. -/
theorem relu1Layer_wall_bias_jump_rank1 {m : ℕ} (c : ℝ) (a b : Fin m → ℝ)
    (σ : Fin m → Bool) (i₀ : Fin m) :
    relu1LayerEffectiveBias c a b (Function.update σ i₀ true) -
      relu1LayerEffectiveBias c a b (Function.update σ i₀ false) = a i₀ * b i₀ := by
  unfold relu1LayerEffectiveBias
  rw [add_sub_add_left_eq_sub, ← Finset.sum_sub_distrib]
  rw [Finset.sum_eq_single i₀]
  · simp
  · intro j _ hji
    simp [Function.update_of_ne hji]
  · intro hi₀
    exact absurd (Finset.mem_univ i₀) hi₀

/-- **Constructive 1-Layer ReLU Synthesis Theorem:** whenever a chamberwise-affine datasheet
`(C_spec, U_spec)` decomposes via rank-1 hyperplane jumps `(a_i * b_i, a_i • w_i)` from base `(c, u)`,
`relu1Layer c u a b w` realizes it identically on every `ClosedSignCell w b σ`. -/
theorem relu1Layer_constructive_synthesis_exact {m : ℕ}
    (C_spec : (Fin m → Bool) → ℝ) (U_spec : (Fin m → Bool) → E)
    (c : ℝ) (u : E) (a b : Fin m → ℝ) (w : Fin m → E)
    (hC : ∀ σ, C_spec σ = relu1LayerEffectiveBias c a b σ)
    (hU : ∀ σ, U_spec σ = relu1LayerEffectiveSlope u a w σ)
    (σ : Fin m → Bool) {x : E} (hx : x ∈ ClosedSignCell w b σ) :
    relu1Layer c u a b w x = C_spec σ + inner ℝ (U_spec σ) x := by
  rw [hC σ, hU σ]
  exact relu1Layer_eq_effective_on_closedSignCell c u a b w σ hx

end ReLUWallJumpCocycle

/-! ## Section 2: 4-Chamber Quadrant Gating Obstruction (`ENS2`) -/

section QuadrantGateObstruction

/-- 2-D gated quadrant datasheet: outputs `x 1` on the positive quadrant `{0 < x 0 ∧ 0 < x 1}` and
`0` on the remaining three quadrants. -/
def quadrantGateDatasheet (x : EuclideanSpace ℝ (Fin 2)) : ℝ :=
  if 0 < x 0 ∧ 0 < x 1 then x 1 else 0

/-- `quadrantGateDatasheet` restricted to `HyperplaneComplement (orthCoordNormals 2) 0` belongs to
`ChamberwiseAffineSubmodule`: it equals `⟨e₁, x⟩` on `(+, +)` and `0` on the other 3 quadrants. -/
theorem quadrantGateDatasheet_mem_chamberwiseAffine :
    (fun x : HyperplaneComplement (orthCoordNormals 2) (fun _ => (0 : ℝ)) =>
      quadrantGateDatasheet x.1) ∈
      ChamberwiseAffineSubmodule (orthCoordNormals 2) (fun _ => (0 : ℝ)) := by
  intro q
  induction q using Quotient.inductionOn with
  | _ x₀ =>
    have hcoord : ∀ (z : EuclideanSpace ℝ (Fin 2)) (i : Fin 2),
        inner ℝ (orthCoordNormals 2 i) z + 0 = z i := fun z i => by
      rw [add_zero, orthCoordNormals, EuclideanSpace.inner_single_left]
      simp
    by_cases hpos : signProfile (orthCoordNormals 2) (fun _ => (0 : ℝ)) x₀ 0 = true ∧
        signProfile (orthCoordNormals 2) (fun _ => (0 : ℝ)) x₀ 1 = true
    · refine ⟨0, orthCoordNormals 2 1, fun x hx => ?_⟩
      have hs := (mem_classCell_hyperplaneGuard_iff_strict_signs
        (orthCoordNormals 2) (fun _ => (0 : ℝ)) x₀ x).1 hx
      have h0 := hs 0; have h1 := hs 1
      simp only [hpos.1, ↓reduceIte, hcoord x.1 0] at h0
      simp only [hpos.2, ↓reduceIte, hcoord x.1 1] at h1
      have h1' := hcoord x.1 1; rw [add_zero] at h1'
      simp [quadrantGateDatasheet, h0, h1, h1']
    · refine ⟨0, 0, fun x hx => ?_⟩
      have hs := (mem_classCell_hyperplaneGuard_iff_strict_signs
        (orthCoordNormals 2) (fun _ => (0 : ℝ)) x₀ x).1 hx
      have hnot : ¬ (0 < x.1 0 ∧ 0 < x.1 1) := by
        rintro ⟨hx0, hx1⟩
        apply hpos
        constructor
        · by_contra h0f
          have h0 := hs 0
          have hb : signProfile (orthCoordNormals 2) (fun _ => (0 : ℝ)) x₀ 0 = false :=
            Bool.eq_false_iff.mpr h0f
          simp only [hb, Bool.false_eq_true, ↓reduceIte, hcoord x.1 0] at h0
          linarith
        · by_contra h1f
          have h1 := hs 1
          have hb : signProfile (orthCoordNormals 2) (fun _ => (0 : ℝ)) x₀ 1 = false :=
            Bool.eq_false_iff.mpr h1f
          simp only [hb, Bool.false_eq_true, ↓reduceIte, hcoord x.1 1] at h1
          linarith
      simp [quadrantGateDatasheet, hnot]

/-- Construct a 2-D `EuclideanSpace` point from explicit coordinates `(x₀, x₁)`. -/
def vec2 (x₀ x₁ : ℝ) : EuclideanSpace ℝ (Fin 2) :=
  (EuclideanSpace.equiv (Fin 2) ℝ).symm ![x₀, x₁]

@[simp] private lemma vec2_zero (x₀ x₁ : ℝ) : vec2 x₀ x₁ 0 = x₀ := rfl
@[simp] private lemma vec2_one (x₀ x₁ : ℝ) : vec2 x₀ x₁ 1 = x₁ := rfl

private lemma inner_orthCoord2 (i : Fin 2) (x : EuclideanSpace ℝ (Fin 2)) :
    inner ℝ (orthCoordNormals 2 i) x = x i := by
  rw [orthCoordNormals, EuclideanSpace.inner_single_left]
  simp

/-- **4-Chamber Quadrant Gating 1-Layer ReLU Obstruction (`ENS2`, Arbitrary Axis Biases):**
for ANY biases `b : Fin 2 → ℝ`, NO 1-layer ReLU network `relu1Layer c u a b (orthCoordNormals 2)`
can agree with `quadrantGateDatasheet` across `x 0 ≠ 0 ∧ x 1 ≠ 0`. -/
theorem quadrantGate_not_1layer_relu_any_axis_bias (b : Fin 2 → ℝ) :
    ¬ ∃ (c : ℝ) (u : EuclideanSpace ℝ (Fin 2)) (a : Fin 2 → ℝ),
      ∀ x : EuclideanSpace ℝ (Fin 2), x 0 ≠ 0 → x 1 ≠ 0 →
        relu1Layer c u a b (orthCoordNormals 2) x = quadrantGateDatasheet x := by
  rintro ⟨c, u, a, h⟩
  let R : ℝ := |b 0| + |b 1| + 1
  have hR_pos : 0 < R := by positivity
  have hR_ne : R ≠ 0 := ne_of_gt hR_pos
  have hmR_ne : -R ≠ 0 := neg_ne_zero.mpr hR_ne
  have hb0_pos : 0 ≤ R + b 0 := by linarith [neg_abs_le (b 0), abs_nonneg (b 1)]
  have hb0_neg : -R + b 0 ≤ 0 := by linarith [le_abs_self (b 0), abs_nonneg (b 1)]
  have hb1_pos : 0 ≤ R + b 1 := by linarith [abs_nonneg (b 0), neg_abs_le (b 1)]
  have hb1_neg : -R + b 1 ≤ 0 := by linarith [abs_nonneg (b 0), le_abs_self (b 1)]
  have heval : ∀ x₀ x₁ : ℝ,
      relu1Layer c u a b (orthCoordNormals 2) (vec2 x₀ x₁) =
        c + (u 0 * x₀ + u 1 * x₁) + (a 0 * max (x₀ + b 0) 0 + a 1 * max (x₁ + b 1) 0) := by
    intro x₀ x₁
    unfold relu1Layer
    have hin : inner ℝ u (vec2 x₀ x₁) = u 0 * x₀ + u 1 * x₁ := by
      simp only [EuclideanSpace.inner_eq_star_dotProduct, dotProduct, Fin.sum_univ_two,
        star_trivial, vec2_zero, vec2_one]
      ring
    rw [hin, Fin.sum_univ_two, inner_orthCoord2 0, inner_orthCoord2 1, vec2_zero, vec2_one]
  have hpp := h (vec2 R R) hR_ne hR_ne
  have hmp := h (vec2 (-R) R) hmR_ne hR_ne
  have hpm := h (vec2 R (-R)) hR_ne hmR_ne
  have hmm := h (vec2 (-R) (-R)) hmR_ne hmR_ne
  rw [heval, max_eq_left hb0_pos, max_eq_left hb1_pos] at hpp
  rw [heval, max_eq_right hb0_neg, max_eq_left hb1_pos] at hmp
  rw [heval, max_eq_left hb0_pos, max_eq_right hb1_neg] at hpm
  rw [heval, max_eq_right hb0_neg, max_eq_right hb1_neg] at hmm
  have hq_pp : quadrantGateDatasheet (vec2 R R) = R := by simp [quadrantGateDatasheet, hR_pos]
  have hq_mp : quadrantGateDatasheet (vec2 (-R) R) = 0 := by
    simp [quadrantGateDatasheet, not_lt.mpr (neg_nonpos.mpr hR_pos.le)]
  have hq_pm : quadrantGateDatasheet (vec2 R (-R)) = 0 := by
    simp [quadrantGateDatasheet, not_lt.mpr (neg_nonpos.mpr hR_pos.le)]
  have hq_mm : quadrantGateDatasheet (vec2 (-R) (-R)) = 0 := by
    simp [quadrantGateDatasheet, not_lt.mpr (neg_nonpos.mpr hR_pos.le)]
  rw [hq_pp] at hpp; rw [hq_mp] at hmp; rw [hq_pm] at hpm; rw [hq_mm] at hmm
  linarith

/-- Zero-bias axis specialization matching collided statement `ENS2`. -/
theorem quadrantGate_not_1layer_relu_on_axes :
    ¬ ∃ (c : ℝ) (u : EuclideanSpace ℝ (Fin 2)) (a : Fin 2 → ℝ),
      ∀ x : EuclideanSpace ℝ (Fin 2), x 0 ≠ 0 → x 1 ≠ 0 →
        relu1Layer c u a (fun _ => (0 : ℝ)) (orthCoordNormals 2) x =
          (if 0 < x 0 ∧ 0 < x 1 then x 1 else 0) :=
  quadrantGate_not_1layer_relu_any_axis_bias (fun _ => (0 : ℝ))

end QuadrantGateObstruction

/-! ## Section 3: Exact `δ`-Slab Clipped-Ramp ReGLU Chamber Compiler (`ENS3`) -/

section ClippedRampChamberCompiler

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- 2-ReLU clipped indicator gate `(max(z + δ, 0) - max(z - δ, 0)) / (2 δ)`. -/
def rampGate (δ z : ℝ) : ℝ :=
  (max (z + δ) 0 - max (z - δ) 0) / (2 * δ)

/-- Above `+δ`, `rampGate δ z` saturates to exact `1` (`ENS3a`). -/
theorem rampGate_eq_one_of_le {δ z : ℝ} (hδ : 0 < δ) (hz : δ ≤ z) :
    rampGate δ z = 1 := by
  unfold rampGate
  rw [max_eq_left (by linarith : 0 ≤ z + δ), max_eq_left (by linarith : 0 ≤ z - δ)]
  have hne : 2 * δ ≠ 0 := by positivity
  field_simp
  ring

/-- Below `-δ`, `rampGate δ z` saturates to exact `0` (`ENS3b`). -/
theorem rampGate_eq_zero_of_le_neg {δ z : ℝ} (hδ : 0 < δ) (hz : z ≤ -δ) :
    rampGate δ z = 0 := by
  unfold rampGate
  rw [max_eq_right (by linarith : z + δ ≤ 0), max_eq_right (by linarith : z - δ ≤ 0)]
  simp

/-- `rampGate δ z` is non-negative everywhere for `0 < δ`. -/
theorem rampGate_nonneg {δ : ℝ} (hδ : 0 < δ) (z : ℝ) : 0 ≤ rampGate δ z := by
  unfold rampGate
  apply div_nonneg _ (by positivity)
  have hle : max (z - δ) 0 ≤ max (z + δ) 0 :=
    max_le_max (by linarith) le_rfl
  linarith

/-- `rampGate δ z ≤ 1` everywhere for `0 < δ`. -/
theorem rampGate_le_one {δ : ℝ} (hδ : 0 < δ) (z : ℝ) : rampGate δ z ≤ 1 := by
  unfold rampGate
  rw [div_le_one (by positivity : 0 < 2 * δ)]
  rcases le_total (z + δ) 0 with h1 | h1
  · rw [max_eq_right h1, max_eq_right (by linarith : z - δ ≤ 0)]
    linarith
  · rw [max_eq_left h1]
    rcases le_total (z - δ) 0 with h2 | h2
    · rw [max_eq_right h2]
      linarith
    · rw [max_eq_left h2]
      linarith

/-- Product ramp indicator of sign chamber `σ` on hyperplane arrangement `(w, b)` at margin `δ`. -/
def chamberRampIndicator {m : ℕ} (δ : ℝ) (w : Fin m → E) (b : Fin m → ℝ)
    (σ : Fin m → Bool) (x : E) : ℝ :=
  ∏ i : Fin m,
    if σ i then rampGate δ (inner ℝ (w i) x + b i)
    else rampGate δ (-(inner ℝ (w i) x + b i))

/-- Constructive ReGLU-patched chamberwise-affine compiler over realized chamber set `S`. -/
def chamberRampPatch {m : ℕ} (δ : ℝ) (w : Fin m → E) (b : Fin m → ℝ)
    (S : Finset (Fin m → Bool)) (C_spec : (Fin m → Bool) → ℝ) (U_spec : (Fin m → Bool) → E)
    (x : E) : ℝ :=
  ∑ σ ∈ S, chamberRampIndicator δ w b σ x * (C_spec σ + inner ℝ (U_spec σ) x)

/-- Point `x` lies in the `δ`-cleared interior of sign chamber `σ`. -/
def InSlabClearedChamber {m : ℕ} (δ : ℝ) (w : Fin m → E) (b : Fin m → ℝ)
    (σ : Fin m → Bool) (x : E) : Prop :=
  ∀ i : Fin m, if σ i then δ ≤ inner ℝ (w i) x + b i else inner ℝ (w i) x + b i ≤ -δ

theorem chamberRampIndicator_self_eq_one {m : ℕ} {δ : ℝ} (hδ : 0 < δ)
    (w : Fin m → E) (b : Fin m → ℝ) (σ : Fin m → Bool) {x : E}
    (hx : InSlabClearedChamber δ w b σ x) :
    chamberRampIndicator δ w b σ x = 1 := by
  unfold chamberRampIndicator
  apply Finset.prod_eq_one
  intro i _
  have hi := hx i
  cases hσ : σ i <;> simp only [hσ, Bool.false_eq_true, ↓reduceIte] at hi ⊢
  · exact rampGate_eq_one_of_le hδ (by linarith)
  · exact rampGate_eq_one_of_le hδ hi

theorem chamberRampIndicator_other_eq_zero {m : ℕ} {δ : ℝ} (hδ : 0 < δ)
    (w : Fin m → E) (b : Fin m → ℝ) {σ τ : Fin m → Bool} (hne : τ ≠ σ) {x : E}
    (hx : InSlabClearedChamber δ w b σ x) :
    chamberRampIndicator δ w b τ x = 0 := by
  have hex : ∃ i₀ : Fin m, τ i₀ ≠ σ i₀ := by
    by_contra hall
    push Not at hall
    exact hne (funext hall)
  obtain ⟨i₀, hi₀⟩ := hex
  unfold chamberRampIndicator
  apply Finset.prod_eq_zero (Finset.mem_univ i₀)
  have hx0 := hx i₀
  cases hσ : σ i₀ <;> cases hτ : τ i₀ <;>
    simp only [hσ, hτ, Bool.false_eq_true, ↓reduceIte, ne_eq, not_true_eq_false] at hi₀ hx0 ⊢
  · exact rampGate_eq_zero_of_le_neg hδ hx0
  · exact rampGate_eq_zero_of_le_neg hδ (by linarith)

/-- **Exact Clipped-Ramp Chamberwise-Affine Patch Compilation (`ENS3`):**
on every `δ`-cleared interior point `x` of any chamber `σ ∈ S`, `chamberRampPatch` evaluates
with **zero error** (`residual = 0`) to the target affine law `C_spec σ + ⟨U_spec σ, x⟩`. -/
theorem chamberRampPatch_compiles_exact_outside_slab {m : ℕ} {δ : ℝ} (hδ : 0 < δ)
    (w : Fin m → E) (b : Fin m → ℝ) (S : Finset (Fin m → Bool))
    (C_spec : (Fin m → Bool) → ℝ) (U_spec : (Fin m → Bool) → E)
    {σ : Fin m → Bool} (hσ : σ ∈ S) {x : E} (hx : InSlabClearedChamber δ w b σ x) :
    chamberRampPatch δ w b S C_spec U_spec x = C_spec σ + inner ℝ (U_spec σ) x := by
  unfold chamberRampPatch
  rw [Finset.sum_eq_single σ]
  · rw [chamberRampIndicator_self_eq_one hδ w b σ hx, one_mul]
  · intro τ _ hne
    rw [chamberRampIndicator_other_eq_zero hδ w b hne hx, zero_mul]
  · intro hnot
    exact absurd hσ hnot

end ClippedRampChamberCompiler

/-! ## Section 4: Spectral Antipodal-Paired GLU & Pre-Norm Quadratic RDT Compiler (`ENS4`) -/

section SpectralAntipodalGLUCompiler

variable {U D : Type*} [NormedAddCommGroup U] [InnerProductSpace ℝ U]
  [NormedAddCommGroup D] [NormedSpace ℝ D]

/-- `2k`-neuron antipodal-paired unit-sum GLU block synthesizing eigensystem `(lam, q)` along `d₀`. -/
def spectralAntipodalGLU {k : ℕ} (ψ : ℝ → ℝ) (lam : Fin k → ℝ) (q : Fin k → U)
    (d₀ : D) (x : U) : D :=
  ∑ r : Fin k,
    (EditGauge.gluWrite (gatedAct ψ) (q r) (lam r • q r) d₀ x +
      EditGauge.gluWrite (gatedAct ψ) (-(q r)) (-(lam r • q r)) d₀ x)

/-- Gauge-balanced `2k`-neuron antipodal-paired GLU block with per-mode positive scale `α_r`. -/
def balancedAntipodalGLU {k : ℕ} (ψ : ℝ → ℝ) (lam α : Fin k → ℝ) (q : Fin k → U)
    (d₀ : D) (x : U) : D :=
  ∑ r : Fin k,
    (EditGauge.gluWrite (gatedAct ψ) (q r) ((lam r / α r) • q r) (α r • d₀) x +
      EditGauge.gluWrite (gatedAct ψ) (-(q r)) (-((lam r / α r) • q r)) (α r • d₀) x)

/-- **Constructive Spectral Antipodal GLU Quadratic Synthesis (`ENS4`):**
for ANY unit-sum gate `ψ` (`SwiGLU`, `GeGLU`, `ReGLU`), `spectralAntipodalGLU` evaluates globally
to `(∑_r λ_r ⟨q_r, x⟩²) • d₀` across all `x : U`, with identically zero odd-part residual. -/
theorem spectralAntipodalGLU_eq_quadratic {k : ℕ} {ψ : ℝ → ℝ} (hψ : UnitSumGate ψ)
    (lam : Fin k → ℝ) (q : Fin k → U) (d₀ : D) (x : U) :
    spectralAntipodalGLU ψ lam q d₀ x =
      (∑ r : Fin k, lam r * (inner ℝ (q r) x) ^ 2) • d₀ := by
  unfold spectralAntipodalGLU
  rw [Finset.sum_smul]
  refine Finset.sum_congr rfl fun r _ => ?_
  rw [antipodal_twin_eq_bilinear hψ (q r) (lam r • q r) d₀ x]
  unfold bilinearUnit
  rw [real_inner_smul_left]
  congr 1
  ring

/-- AM-GM per-mode rescaling `α_r ≠ 0` preserves exact global quadratic synthesis verbatim. -/
theorem balancedAntipodalGLU_eq_quadratic {k : ℕ} {ψ : ℝ → ℝ} (hψ : UnitSumGate ψ)
    (lam α : Fin k → ℝ) (hα : ∀ r : Fin k, α r ≠ 0) (q : Fin k → U) (d₀ : D) (x : U) :
    balancedAntipodalGLU ψ lam α q d₀ x =
      (∑ r : Fin k, lam r * (inner ℝ (q r) x) ^ 2) • d₀ := by
  unfold balancedAntipodalGLU
  rw [Finset.sum_smul]
  refine Finset.sum_congr rfl fun r _ => ?_
  rw [antipodal_twin_eq_bilinear hψ (q r) ((lam r / α r) • q r) (α r • d₀) x]
  unfold bilinearUnit
  rw [real_inner_smul_left, smul_smul]
  congr 1
  have hne := hα r
  field_simp

/-- **Pre-Norm Projective Quadratic Cone RDT Realization:**
evaluating scalar `spectralAntipodalGLU` (`d₀ = (1 : ℝ)`) after RMSNorm scaling
`x ↦ (1 / √(ε + ‖x‖² / dimScale)) • x` (`ε > 0`, `dimScale > 0`) has strictly positive output
**if and only if** `0 < ∑_r λ_r ⟨q_r, x⟩²`. -/
theorem prenorm_spectralAntipodalGLU_pos_iff {k : ℕ} {ψ : ℝ → ℝ} (hψ : UnitSumGate ψ)
    (lam : Fin k → ℝ) (q : Fin k → U) {ε dimScale : ℝ} (hε : 0 < ε) (hdim : 0 < dimScale)
    (x : U) :
    let scale := (Real.sqrt (ε + ‖x‖ ^ 2 / dimScale))⁻¹
    0 < spectralAntipodalGLU ψ lam q (1 : ℝ) (scale • x) ↔
      0 < ∑ r : Fin k, lam r * (inner ℝ (q r) x) ^ 2 := by
  intro scale
  have hden_pos : 0 < ε + ‖x‖ ^ 2 / dimScale := by positivity
  have hsqrt_pos : 0 < Real.sqrt (ε + ‖x‖ ^ 2 / dimScale) := Real.sqrt_pos.mpr hden_pos
  have hscale_pos : 0 < scale := inv_pos.mpr hsqrt_pos
  have hscale_sq_pos : 0 < scale ^ 2 := sq_pos_of_pos hscale_pos
  rw [spectralAntipodalGLU_eq_quadratic hψ lam q (1 : ℝ) (scale • x), smul_eq_mul, mul_one]
  have hrew : (∑ r : Fin k, lam r * (inner ℝ (q r) (scale • x)) ^ 2) =
      scale ^ 2 * (∑ r : Fin k, lam r * (inner ℝ (q r) x) ^ 2) := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun r _ => ?_
    rw [real_inner_smul_right]
    ring
  rw [hrew]
  exact mul_pos_iff_of_pos_left hscale_sq_pos

end SpectralAntipodalGLUCompiler

end

end AlgebraicInference.Compilers.ChamberwiseAffineAndGLUCompiler
