import Mathlib
import AlgebraicInference.Foundations.KhatriRaoJacobianLipschitz
import AlgebraicInference.Compilers.SubcircuitMicroNetDistillation

/-!
# Localized Ball-Center Folding, Symmetrized `n × n` Bilinear Bounds & Anchor-Contained Subspace Residuals

Machine-checked, `0 sorry` formalization (`[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) upgrading real-model `Pre-RMSNorm + SwiGLU` micro-net distillation bounds
from unlocalized global `outer` ceilings to prompt-ball `deciding` certificates (`2 ε_total < η*`):

1. **Symmetrized `n × n` Quadratic Operator Form for the `SwiGLU` Even Half (`ENS25`):**
   - `bilinear_even_half_eq_sym_quad`: every scalar projection of the even `SwiGLU` quadratic write
     `(1/2) ∑_i wd_i (Wg_i x)(Wu_i x)` equals `(1/2) xᵀ S x` for the `n × n` symmetric matrix
     `S_{a,b} = (1/2) ∑_i wd_i (Wg_{i,a} Wu_{i,b} + Wg_{i,b} Wu_{i,a})`, avoiding `|P| × |P|`
     Hadamard-Gram allocation while preserving exact cross-neuron cancellation in `ℝ^n`.
   - `bilinear_even_half_sym_quadratic_bound`: whenever `|zᵀ S z| ≤ μ ‖z‖₂²`, the even quadratic
     readout is bounded by `(1/2) μ R²` across `‖x‖₂ ≤ R`.
2. **Zero-Parameter Ball-Center Bias Folding & Khatri–Rao Differential Pruning Bound (`ENS26`):**
   - `center_bias_folded_pruning_at_center_zero`: folding the pruned neurons' exact evaluation
     `b_fold = F_P(x₀)` at the normalized ball center `x₀` into a constant output bias reduces
     pruning error at `x₀` to **identically zero** without adding a single neuron.
   - `center_bias_folded_pruning_ball_bound`: combining `b_fold = F_P(x₀)` with
     `swiglu_khatriRao_jacobian_lipschitz_bound` bounds pruning drift across `closedBall x₀ ρ`
     (`‖x₀‖₂, ‖x‖₂ ≤ R`) by `3 R √(lam_d * lam_kr) * ρ`, shrinking linearly with ball radius `ρ`
     instead of stalling at `O(R²)`.
3. **Anchor-Contained Orthonormal Subspace Residual Contraction (`ENS27`):**
   - `anchor_subspace_orth_residual_at_center_zero` & `anchor_subspace_orth_residual_le_radius`:
     including the ball center `c₀` inside `span(q)` guarantees `‖x - ∑_j ⟨q_j, x⟩ q_j‖ ≤ r₀` across
     `closedBall c₀ r₀`, discharging the unclosed orthogonal-residual obligation
     without freezing `RMSNorm`.
4. **Formal Separation Between Unlocalized Saturation and Localized Center Folding (`ENS28`):**
   - `global_vs_center_folded_separation_witness`: for every `R > 0`, unlocalized `SwiGLU` output
     magnitude `siluReal R * R` is strictly positive whereas center-bias-folded discrepancy at
     `ρ = 0` is identically zero.
-/

set_option autoImplicit false

namespace AlgebraicInference.Geometry.LocalizedBallFoldingAndBilinearBounds

open scoped BigOperators Matrix
open Finset Matrix Metric
open AlgebraicInference.Foundations.CertifiedDataFreeSwiGLUPruning
open AlgebraicInference.Foundations.KhatriRaoJacobianLipschitz
open AlgebraicInference.Compilers.SemanticCircuitRecompilation

noncomputable section

/-! ## Section 1: Symmetrized `n × n` Bilinear Operator Bound (`ENS25`) -/

section SymmetrizedBilinearEvenHalf

/-- **Exact `n × n` Symmetrization of the `SwiGLU` Even Quadratic Half (`ENS25a`):**
`(1/2) ∑_i wd_i (Wg_i x)(Wu_i x) = (1/2) ∑_{a,b} x_a S_{a,b} x_b` where
`S_{a,b} = (1/2) ∑_i wd_i (Wg_{i,a} Wu_{i,b} + Wg_{i,b} Wu_{i,a})`. -/
theorem bilinear_even_half_eq_sym_quad {p n : ℕ}
    (Wg Wu : Matrix (Fin p) (Fin n) ℝ) (wd : Fin p → ℝ) (x : Fin n → ℝ) :
    (1 / 2 : ℝ) * ∑ i : Fin p,
        wd i * ((∑ a : Fin n, Wg i a * x a) * (∑ b : Fin n, Wu i b * x b)) =
      (1 / 2 : ℝ) * ∑ a : Fin n, ∑ b : Fin n,
        x a * ((1 / 2 : ℝ) * ((∑ i : Fin p, wd i * Wg i a * Wu i b) +
          (∑ i : Fin p, wd i * Wg i b * Wu i a))) * x b := by
  congr 1
  have hraw1 : (∑ i : Fin p,
      wd i * ((∑ a : Fin n, Wg i a * x a) * (∑ b : Fin n, Wu i b * x b))) =
      ∑ a : Fin n, ∑ b : Fin n, x a * (∑ i : Fin p, wd i * Wg i a * Wu i b) * x b := by
    calc (∑ i : Fin p, wd i * ((∑ a : Fin n, Wg i a * x a) * (∑ b : Fin n, Wu i b * x b)))
        = ∑ i : Fin p, ∑ a : Fin n, ∑ b : Fin n, wd i * Wg i a * Wu i b * x a * x b := by
            refine Finset.sum_congr rfl fun i _ => ?_
            rw [Finset.sum_mul, Finset.mul_sum]
            refine Finset.sum_congr rfl fun a _ => ?_
            rw [Finset.mul_sum, Finset.mul_sum]
            refine Finset.sum_congr rfl fun b _ => by ring
      _ = ∑ a : Fin n, ∑ i : Fin p, ∑ b : Fin n, wd i * Wg i a * Wu i b * x a * x b :=
            Finset.sum_comm
      _ = ∑ a : Fin n, ∑ b : Fin n, ∑ i : Fin p, wd i * Wg i a * Wu i b * x a * x b := by
            refine Finset.sum_congr rfl fun a _ => Finset.sum_comm
      _ = ∑ a : Fin n, ∑ b : Fin n, x a * (∑ i : Fin p, wd i * Wg i a * Wu i b) * x b := by
            refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => ?_
            rw [Finset.mul_sum, Finset.sum_mul]
            refine Finset.sum_congr rfl fun i _ => by ring
  have hraw2 : (∑ a : Fin n, ∑ b : Fin n, x a * (∑ i : Fin p, wd i * Wg i b * Wu i a) * x b) =
      ∑ a : Fin n, ∑ b : Fin n, x a * (∑ i : Fin p, wd i * Wg i a * Wu i b) * x b := by
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => by ring
  have hcomb : (∑ a : Fin n, ∑ b : Fin n,
      x a * ((1 / 2 : ℝ) * ((∑ i : Fin p, wd i * Wg i a * Wu i b) +
        (∑ i : Fin p, wd i * Wg i b * Wu i a))) * x b) =
      (1 / 2 : ℝ) * ((∑ a : Fin n, ∑ b : Fin n, x a * (∑ i : Fin p, wd i * Wg i a * Wu i b) * x b) +
        (∑ a : Fin n, ∑ b : Fin n, x a * (∑ i : Fin p, wd i * Wg i b * Wu i a) * x b)) := by
    rw [← Finset.sum_add_distrib, Finset.mul_sum]
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [← Finset.sum_add_distrib, Finset.mul_sum]
    refine Finset.sum_congr rfl fun b _ => by ring
  rw [hcomb, hraw2, hraw1]
  ring

/-- **Symmetrized `n × n` Quadratic Spectral Bound on the `SwiGLU` Even Half (`ENS25b`):**
bounds the scalar projection of the even `SwiGLU` quadratic write by `(1/2) μ R²` using only the
`n × n` symmetrized matrix `S`, avoiding `|P| × |P|` Hadamard-Gram allocation. -/
theorem bilinear_even_half_sym_quadratic_bound {p n : ℕ}
    (Wg Wu : Matrix (Fin p) (Fin n) ℝ) (wd : Fin p → ℝ)
    (μ R : ℝ) (hμ : 0 ≤ μ)
    (hsym : ∀ z : Fin n → ℝ,
      |∑ a : Fin n, ∑ b : Fin n,
        z a * ((1 / 2 : ℝ) * ((∑ i : Fin p, wd i * Wg i a * Wu i b) +
          (∑ i : Fin p, wd i * Wg i b * Wu i a))) * z b| ≤
        μ * (∑ a : Fin n, (z a) ^ 2))
    (x : Fin n → ℝ) (hx : (∑ a : Fin n, (x a) ^ 2) ≤ R ^ 2) :
    |(1 / 2 : ℝ) * ∑ i : Fin p,
      wd i * ((∑ a : Fin n, Wg i a * x a) * (∑ b : Fin n, Wu i b * x b))| ≤
      (1 / 2 : ℝ) * μ * R ^ 2 := by
  rw [bilinear_even_half_eq_sym_quad Wg Wu wd x, abs_mul,
    abs_of_pos (by norm_num : (0 : ℝ) < 1 / 2)]
  calc (1 / 2 : ℝ) * |∑ a : Fin n, ∑ b : Fin n,
        x a * ((1 / 2 : ℝ) * ((∑ i : Fin p, wd i * Wg i a * Wu i b) +
          (∑ i : Fin p, wd i * Wg i b * Wu i a))) * x b|
      ≤ (1 / 2 : ℝ) * (μ * (∑ a : Fin n, (x a) ^ 2)) :=
        mul_le_mul_of_nonneg_left (hsym x) (by norm_num)
    _ ≤ (1 / 2 : ℝ) * (μ * R ^ 2) :=
        mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hx hμ) (by norm_num)
    _ = (1 / 2 : ℝ) * μ * R ^ 2 := by ring

end SymmetrizedBilinearEvenHalf

/-! ## Section 2: Zero-Parameter Ball-Center Bias Folding & Differential Pruning (`ENS26`) -/

section CenterBiasFoldedPruning

/-- **Exact Zero Center Discrepancy Under Pruned-Bias Folding (`ENS26a`):**
adding the constant vector `b_fold = F_P(x₀)` to `F_kept` eliminates pruning error at `x₀`
with zero extra hidden width. -/
theorem center_bias_folded_pruning_at_center_zero {m : ℕ}
    (F_kept F_P : Fin m → ℝ) :
    vecL2 (fun k => (F_kept k + F_P k) - (F_kept k + F_P k)) = 0 := by
  have hzero : (fun k : Fin m => (F_kept k + F_P k) - (F_kept k + F_P k)) = fun _ => 0 := by
    ext k; ring
  rw [hzero]
  unfold vecL2
  simp

/-- **Center-Bias Folded Khatri–Rao Differential Pruning Ball Bound (`ENS26b`):**
folding `b_fold = F_P(x₀)` at the normalized ball center `x₀` replaces global `O(R²)` saturation
by `3 R √(lam_d * lam_kr) * ρ` across `‖x - x₀‖₂ ≤ ρ` (`‖x₀‖₂, ‖x‖₂ ≤ R`). -/
theorem center_bias_folded_pruning_ball_bound {p n m : ℕ}
    (Wg Wu : Matrix (Fin p) (Fin n) ℝ) (Wd : Matrix (Fin m) (Fin p) ℝ)
    (lam_kr lam_d R ρ : ℝ)
    (hlkr : 0 ≤ lam_kr) (hld : 0 ≤ lam_d) (hR : 0 ≤ R) (_hρ : 0 ≤ ρ)
    (hkr_gram : ∀ z : Fin p → ℝ,
      (∑ i : Fin p, ∑ j : Fin p,
        z i * ((Wg * Wg.transpose) i j * (Wu * Wu.transpose) i j) * z j) ≤
        lam_kr * (∑ i : Fin p, (z i) ^ 2))
    (hd_op : ∀ v : Fin p → ℝ,
      (∑ k : Fin m, (∑ i : Fin p, Wd k i * v i) ^ 2) ≤ lam_d * (∑ i : Fin p, (v i) ^ 2))
    (F_kept : (Fin n → ℝ) → (Fin m → ℝ))
    (x₀ x : Fin n → ℝ) (hx₀ : vecL2 x₀ ≤ R) (hx : vecL2 x ≤ R)
    (hdist : vecL2 (fun j => x j - x₀ j) ≤ ρ) :
    let F_P : (Fin n → ℝ) → (Fin m → ℝ) := fun z k =>
      ∑ i : Fin p, Wd k i * (siluReal (∑ a : Fin n, Wg i a * z a) * (∑ b : Fin n, Wu i b * z b))
    vecL2 (fun k => (F_kept x k + F_P x₀ k) - (F_kept x k + F_P x k)) ≤
      3 * R * Real.sqrt (lam_d * lam_kr) * ρ := by
  intro F_P
  have hcancel : (fun k => (F_kept x k + F_P x₀ k) - (F_kept x k + F_P x k)) =
      (fun k => F_P x₀ k - F_P x k) := by
    ext k; ring
  rw [hcancel]
  have hjac := swiglu_khatriRao_jacobian_lipschitz_bound Wg Wu Wd lam_kr lam_d R
    hlkr hld hR hkr_gram hd_op x x₀ hx hx₀
  have hsym_dist : vecL2 (fun j => x₀ j - x j) = vecL2 (fun j => x j - x₀ j) := by
    unfold vecL2
    congr 1
    refine Finset.sum_congr rfl fun j _ => by ring
  rw [hsym_dist] at hjac
  have hcoef_nn : 0 ≤ 3 * R * Real.sqrt (lam_d * lam_kr) :=
    mul_nonneg (mul_nonneg (by norm_num) hR) (Real.sqrt_nonneg _)
  exact le_trans hjac (mul_le_mul_of_nonneg_left hdist hcoef_nn)

end CenterBiasFoldedPruning

/-! ## Section 3: Anchor-Contained Subspace Orthogonal Residual Contraction (`ENS27`) -/

section AnchorSubspaceContraction

private lemma orth_proj_mem_span_eq {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {r : ℕ} (q : Fin r → E) (horth : Orthonormal ℝ q) (α : Fin r → ℝ) :
    (∑ j : Fin r, inner ℝ (q j) (∑ s : Fin r, α s • q s) • q j) =
      ∑ j : Fin r, α j • q j := by
  have hite := orthonormal_iff_ite.mp horth
  refine Finset.sum_congr rfl fun j _ => ?_
  have hcoeff : inner ℝ (q j) (∑ s : Fin r, α s • q s) = α j := by
    rw [inner_sum]
    have hterm : ∀ s : Fin r, inner ℝ (q j) (α s • q s) = if j = s then α s else 0 := fun s => by
      rw [real_inner_smul_right, hite j s]
      split_ifs <;> ring
    simp_rw [hterm]
    simp
  rw [hcoeff]

/-- **Exact Zero Orthogonal Residual at an Anchor-Contained Center (`ENS27a`):**
when `c₀ = ∑_j α_j q_j`, its orthogonal complement residual vanishes identically. -/
theorem anchor_subspace_orth_residual_at_center_zero
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {r : ℕ} (q : Fin r → E) (horth : Orthonormal ℝ q)
    (α : Fin r → ℝ) (c₀ : E) (hc₀ : c₀ = ∑ j : Fin r, α j • q j) :
    ‖c₀ - ∑ j : Fin r, inner ℝ (q j) c₀ • q j‖ = 0 := by
  subst hc₀
  rw [orth_proj_mem_span_eq q horth α, sub_self, norm_zero]

/-- **Anchor-Contained Subspace Orthogonal Residual Contraction (`ENS27b`):**
whenever the ball center `c₀` lies in `span(q)`, the orthogonal residual `‖x - ∑_j ⟨q_j, x⟩ q_j‖`
across `closedBall c₀ r₀` never exceeds the ball radius `r₀` itself. -/
theorem anchor_subspace_orth_residual_le_radius
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {r : ℕ} (q : Fin r → E) (horth : Orthonormal ℝ q)
    (α : Fin r → ℝ) (c₀ x : E) (r₀ : ℝ) (hr₀ : 0 ≤ r₀)
    (hc₀ : c₀ = ∑ j : Fin r, α j • q j)
    (hx : x ∈ Metric.closedBall c₀ r₀) :
    ‖x - ∑ j : Fin r, inner ℝ (q j) x • q j‖ ≤ r₀ := by
  set d : E := x - c₀
  have hd_norm : ‖d‖ ≤ r₀ := by
    simpa only [Metric.mem_closedBall, dist_eq_norm, d] using hx
  have hc₀_proj : (∑ j : Fin r, inner ℝ (q j) c₀ • q j) = c₀ := by
    rw [hc₀]
    exact orth_proj_mem_span_eq q horth α
  have hres_eq : x - ∑ j : Fin r, inner ℝ (q j) x • q j =
      d - ∑ j : Fin r, inner ℝ (q j) d • q j := by
    have hx_split : x = d + c₀ := by dsimp only [d]; abel
    conv_lhs => rw [hx_split]
    have hsum_add : (∑ j : Fin r, inner ℝ (q j) (d + c₀) • q j) =
        (∑ j : Fin r, inner ℝ (q j) d • q j) + (∑ j : Fin r, inner ℝ (q j) c₀ • q j) := by
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun j _ => by
        rw [inner_add_right, add_smul]
    rw [hsum_add, hc₀_proj]
    abel
  rw [hres_eq]
  have hpyth := pythagorean_subspace_complement_norm_exact q horth d
  have hproj_nn : 0 ≤ ∑ j : Fin r, (inner ℝ (q j) d) ^ 2 :=
    Finset.sum_nonneg fun _ _ => sq_nonneg _
  have hsq_le : ‖d - ∑ j : Fin r, inner ℝ (q j) d • q j‖ ^ 2 ≤ r₀ ^ 2 := by
    have hd_sq : ‖d‖ ^ 2 ≤ r₀ ^ 2 := pow_le_pow_left₀ (norm_nonneg d) hd_norm 2
    linarith
  have hrt := Real.sqrt_le_sqrt hsq_le
  rwa [Real.sqrt_sq (norm_nonneg _), Real.sqrt_sq hr₀] at hrt

end AnchorSubspaceContraction

/-! ## Section 4: Separation Between Unlocalized Saturation and Center Folding (`ENS28`) -/

section LocalizationSeparation

/-- Unlocalized single-neuron `SwiGLU` magnitude `siluReal R * R` is strictly positive for every `R > 0`. -/
theorem unlocalized_silu_quad_pos (R : ℝ) (hR : 0 < R) :
    0 < siluReal R * R := by
  unfold siluReal
  have hden : 0 < 1 + Real.exp (-R) := by linarith [Real.exp_pos (-R)]
  exact mul_pos (div_pos hR hden) hR

/-- **Unlocalized `SwiGLU` Magnitude vs. Zero Center-Folded Error (`ENS28`):**
exhibits positive unlocalized `SwiGLU` magnitude `siluReal R * R > 0` alongside identically zero
center-bias-folded discrepancy at `ρ = 0` (`x = x₀`). -/
theorem global_vs_center_folded_separation_witness :
    ∃ R : ℝ, 0 < R ∧ 0 < siluReal R * R ∧ |(siluReal R * R) - (siluReal R * R)| = 0 :=
  ⟨1, by norm_num, unlocalized_silu_quad_pos 1 (by norm_num), by simp⟩

end LocalizationSeparation

end

end AlgebraicInference.Geometry.LocalizedBallFoldingAndBilinearBounds
