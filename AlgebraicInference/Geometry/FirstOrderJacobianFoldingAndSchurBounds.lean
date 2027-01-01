import Mathlib
import AlgebraicInference.Geometry.LocalizedBallFoldingAndBilinearBounds

/-!
# First-Order Jacobian-Folded `O(ρ²)` `SwiGLU` Pruning & Schur Hadamard-Diagonal Majorization

Machine-checked, `0 sorry` formalization (`[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) advancing localized `SwiGLU` micro-net decompilation from `O(ρ)` 0-th
order bias folding (`ENS26`) to **`O(ρ²)` 1st-order affine Taylor folding** and `O(n³)`
allocation-free Khatri–Rao spectral bounds for arbitrary hidden width `p`:

1. **Global `1`-Lipschitzness of `silu'` & Quadratic Taylor Remainder (`ENS37`):**
   - `siluDerivReal z := (1 + exp(-z) + z exp(-z)) / (1 + exp(-z))²` is the exact derivative of
     `siluReal` (`hasDerivAt_siluReal`), has second derivative bounded in magnitude by `1` globally
     on `ℝ`, satisfies `|siluDerivReal z' - siluDerivReal z| ≤ |z' - z|` (`siluDerivReal_global_one_lipschitz`),
     and yields the global quadratic Taylor remainder
     `|siluReal z' - siluReal z - siluDerivReal z * (z' - z)| ≤ (1 / 2) * (z' - z)²`
     (`siluReal_quadratic_taylor_remainder`).
2. **First-Order Jacobian-Folded `SwiGLU` Pruning Bound (`ENS38` — `O(ρ²)` Contraction):**
   - `first_order_jacobian_folded_pruning_sq_bound`: folding both `b_fold = F_P(x₀)` and the exact
     directional Jacobian `J_fold = DF_P(x₀)` of pruned `SwiGLU` neurons into an affine skip
     cancels both 0-th and 1st-order errors identically at `x₀`, collapsing squared readout drift to
     `lam_d * ∑_i ((1/2) |u₀_i| (g_i - g₀_i)² + 2 |g_i - g₀_i| |u_i - u₀_i|)² = O(‖x - x₀‖⁴)`
     (`O(ρ²)` in Euclidean norm!).
3. **Schur PSD Hadamard-Diagonal Majorization (`ENS39`):**
   - `schur_hadamard_diag_gram_bound`: proves `∑_{i,j} z_i ((Wg Wgᵀ)_{ij} (Wu Wuᵀ)_{ij}) z_j ≤ (lam_g * M_u_sq) ∑_i z_i²`
     directly from the `n × n` operator bound `‖Wg‖_op² ≤ lam_g` and max squared row norm
     `max_i ‖Wu_i‖₂² ≤ M_u_sq`, completely eliminating `p × p` Hadamard-Gram allocation at `70B` widths.
4. **Explicit Single-Neuron `O(δ²)` Affine-Folded Remainder (`ENS40`):**
   - `single_neuron_first_order_quadratic_remainder`: bounds
     `|silu(z₀ + δ)(z₀ + δ) - (silu(z₀)z₀ + (silu'(z₀)z₀ + silu(z₀))δ)| ≤ (½ |z₀| + 2) δ²`.
-/

set_option autoImplicit false

namespace AlgebraicInference.Geometry.FirstOrderJacobianFoldingAndSchurBounds

open scoped BigOperators Matrix
open Finset Matrix
open AlgebraicInference.Foundations.CertifiedDataFreeSwiGLUPruning
open AlgebraicInference.Foundations.KhatriRaoJacobianLipschitz
open AlgebraicInference.Foundations.PostTrainingSwiGLUDiffDecomposition

noncomputable section

/-! ## Section 1: Exact `silu` Derivative, `1`-Lipschitzness of `silu'` & Quadratic Taylor Bound (`ENS37`) -/

section SiluQuadraticTaylor

/-- Exact first derivative `(1 + e^{-z} + z e^{-z}) / (1 + e^{-z})²` of `siluReal`. -/
def siluDerivReal (z : ℝ) : ℝ :=
  (1 + Real.exp (-z) + z * Real.exp (-z)) / (1 + Real.exp (-z)) ^ 2

/-- `HasDerivAt` certificate for `siluReal` at every `z ∈ ℝ`. -/
theorem hasDerivAt_siluReal (z : ℝ) : HasDerivAt siluReal (siluDerivReal z) z := by
  unfold siluReal siluDerivReal
  have hden : 0 < 1 + Real.exp (-z) := by linarith [Real.exp_pos (-z)]
  have hnum_d : HasDerivAt (fun x : ℝ => x) 1 z := hasDerivAt_id' z
  have hden_d : HasDerivAt (fun x : ℝ => 1 + Real.exp (-x)) (0 + Real.exp (-z) * (-1)) z :=
    (hasDerivAt_const z (1 : ℝ)).add ((hasDerivAt_neg z).exp)
  have hquot := hnum_d.div hden_d hden.ne'
  have heq : (1 * (1 + Real.exp (-z)) - z * (0 + Real.exp (-z) * (-1))) / (1 + Real.exp (-z)) ^ 2 =
      (1 + Real.exp (-z) + z * Real.exp (-z)) / (1 + Real.exp (-z)) ^ 2 := by
    ring
  rwa [heq] at hquot

private lemma hasDerivAt_siluDerivReal (z : ℝ) :
    HasDerivAt siluDerivReal
      (Real.exp (-z) * (2 + 2 * Real.exp (-z) - z + z * Real.exp (-z)) /
        (1 + Real.exp (-z)) ^ 3) z := by
  unfold siluDerivReal
  have hden : 0 < 1 + Real.exp (-z) := by linarith [Real.exp_pos (-z)]
  have hden2 : (1 + Real.exp (-z)) ^ 2 ≠ 0 := pow_ne_zero 2 hden.ne'
  have hexp : HasDerivAt (fun x : ℝ => Real.exp (-x)) (Real.exp (-z) * (-1)) z :=
    (hasDerivAt_neg z).exp
  have hprod : HasDerivAt (fun x : ℝ => x * Real.exp (-x))
      (1 * Real.exp (-z) + z * (Real.exp (-z) * (-1))) z :=
    (hasDerivAt_id' z).mul hexp
  have hnum : HasDerivAt (fun x : ℝ => 1 + Real.exp (-x) + x * Real.exp (-x))
      ((0 + Real.exp (-z) * (-1)) + (1 * Real.exp (-z) + z * (Real.exp (-z) * (-1)))) z :=
    ((hasDerivAt_const z (1 : ℝ)).add hexp).add hprod
  have hbase : HasDerivAt (fun x : ℝ => 1 + Real.exp (-x)) (0 + Real.exp (-z) * (-1)) z :=
    (hasDerivAt_const z (1 : ℝ)).add hexp
  have hsq : HasDerivAt (fun x : ℝ => (1 + Real.exp (-x)) ^ 2)
      (((2 : ℕ) : ℝ) * (1 + Real.exp (-z)) ^ (2 - 1) * (0 + Real.exp (-z) * (-1))) z :=
    hbase.pow 2
  have hquot := hnum.div hsq hden2
  have heq :
      (((0 + Real.exp (-z) * (-1)) + (1 * Real.exp (-z) + z * (Real.exp (-z) * (-1)))) *
          (1 + Real.exp (-z)) ^ 2 -
        (1 + Real.exp (-z) + z * Real.exp (-z)) *
          (((2 : ℕ) : ℝ) * (1 + Real.exp (-z)) ^ (2 - 1) * (0 + Real.exp (-z) * (-1)))) /
        ((1 + Real.exp (-z)) ^ 2) ^ 2 =
      Real.exp (-z) * (2 + 2 * Real.exp (-z) - z + z * Real.exp (-z)) /
        (1 + Real.exp (-z)) ^ 3 := by
    norm_num
    field_simp [hden.ne']
    ring
  rwa [heq] at hquot

private lemma siluSecondDeriv_abs_le_one (z : ℝ) :
    |Real.exp (-z) * (2 + 2 * Real.exp (-z) - z + z * Real.exp (-z)) /
      (1 + Real.exp (-z)) ^ 3| ≤ 1 := by
  set e : ℝ := Real.exp (-z)
  have he_pos : 0 < e := Real.exp_pos (-z)
  have hd_pos : 0 < 1 + e := by linarith
  have hd3_pos : 0 < (1 + e) ^ 3 := pow_pos hd_pos 3
  rw [abs_div, abs_of_pos hd3_pos, div_le_one hd3_pos, abs_le]
  constructor
  · -- Lower bound: `-(1 + e)^3 ≤ e * (2 + 2 * e - z + z * e)`
    rcases le_total 0 z with hz | hz
    · -- `z ≥ 0`: `e = exp(-z) ≤ 1`, `(z + 1) * e ≤ 1`, so `z * e * (1 - e) ≤ 1`
      have he_le1 : e ≤ 1 := by
        dsimp only [e]
        exact Real.exp_le_one_iff.mpr (by linarith)
      have hz1 : z + 1 ≤ Real.exp z := by linarith [Real.add_one_le_exp z]
      have hmul_inv : Real.exp z * e = 1 := by
        dsimp only [e]
        rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
      have hze_le1 : z * e ≤ 1 := by
        have hm := mul_le_mul_of_nonneg_right hz1 he_pos.le
        linarith
      have hprod_le1 : z * e * (1 - e) ≤ 1 := by
        calc z * e * (1 - e)
            ≤ 1 * (1 - e) := mul_le_mul_of_nonneg_right hze_le1 (by linarith)
          _ ≤ 1 := by linarith
      nlinarith [pow_pos he_pos 2, pow_pos he_pos 3]
    · -- `z ≤ 0`: let `w = -z ≥ 0`, then `w ≤ e - 1`, so `(-z) * e * (e - 1) ≤ e^3`
      have hw_nn : 0 ≤ -z := by linarith
      have hw_le : -z + 1 ≤ e := by
        dsimp only [e]
        linarith [Real.add_one_le_exp (-z)]
      have he_ge1 : 1 ≤ e := by linarith
      have hprod_le_e3 : (-z) * e * (e - 1) ≤ e ^ 3 := by
        have h1 : (-z) ≤ e := by linarith
        have h2 : e - 1 ≤ e := by linarith
        have hm1 : (-z) * e ≤ e * e := mul_le_mul_of_nonneg_right h1 he_pos.le
        have hm2 : ((-z) * e) * (e - 1) ≤ (e * e) * e :=
          mul_le_mul hm1 h2 (by linarith) (mul_nonneg he_pos.le he_pos.le)
        linarith
      nlinarith [pow_pos he_pos 2]
  · -- Upper bound: `e * (2 + 2 * e - z + z * e) ≤ (1 + e)^3`
    have hsign : z * (e - 1) ≤ 0 := by
      rcases le_total 0 z with hz | hz
      · have he_le1 : e ≤ 1 := by
          dsimp only [e]
          exact Real.exp_le_one_iff.mpr (by linarith)
        exact mul_nonpos_of_nonneg_of_nonpos hz (by linarith)
      · have he_ge1 : 1 ≤ e := by
          dsimp only [e]
          exact Real.one_le_exp (by linarith)
        exact mul_nonpos_of_nonpos_of_nonneg hz (by linarith)
    have hze : z * e * (e - 1) ≤ 0 := by
      have h := mul_le_mul_of_nonneg_left hsign he_pos.le
      linarith
    nlinarith [pow_pos he_pos 2, pow_pos he_pos 3]

/-- **Global `1`-Lipschitzness of `siluDerivReal` (`ENS37a`):**
`|siluDerivReal z' - siluDerivReal z| ≤ |z' - z|` for all `z, z' ∈ ℝ`. -/
theorem siluDerivReal_global_one_lipschitz (z z' : ℝ) :
    |siluDerivReal z' - siluDerivReal z| ≤ |z' - z| := by
  let ψ_pos : ℝ → ℝ := fun x => x - siluDerivReal x
  let ψ_neg : ℝ → ℝ := fun x => x + siluDerivReal x
  have hd_pos : ∀ x : ℝ, HasDerivAt ψ_pos
      (1 - Real.exp (-x) * (2 + 2 * Real.exp (-x) - x + x * Real.exp (-x)) /
        (1 + Real.exp (-x)) ^ 3) x :=
    fun x => (hasDerivAt_id' x).sub (hasDerivAt_siluDerivReal x)
  have hd_neg : ∀ x : ℝ, HasDerivAt ψ_neg
      (1 + Real.exp (-x) * (2 + 2 * Real.exp (-x) - x + x * Real.exp (-x)) /
        (1 + Real.exp (-x)) ^ 3) x :=
    fun x => (hasDerivAt_id' x).add (hasDerivAt_siluDerivReal x)
  have hmono_pos : Monotone ψ_pos := by
    apply monotone_of_deriv_nonneg (fun x => (hd_pos x).differentiableAt)
    intro x
    rw [(hd_pos x).deriv]
    linarith [(abs_le.mp (siluSecondDeriv_abs_le_one x)).2]
  have hmono_neg : Monotone ψ_neg := by
    apply monotone_of_deriv_nonneg (fun x => (hd_neg x).differentiableAt)
    intro x
    rw [(hd_neg x).deriv]
    linarith [(abs_le.mp (siluSecondDeriv_abs_le_one x)).1]
  rcases le_total z z' with hle | hle
  · rw [abs_of_nonneg (sub_nonneg.mpr hle), abs_le]
    have h1 := hmono_pos hle
    have h2 := hmono_neg hle
    dsimp only [ψ_pos, ψ_neg] at h1 h2
    exact ⟨by linarith, by linarith⟩
  · rw [abs_sub_comm, abs_sub_comm z' z, abs_of_nonneg (sub_nonneg.mpr hle), abs_le]
    have h1 := hmono_pos hle
    have h2 := hmono_neg hle
    dsimp only [ψ_pos, ψ_neg] at h1 h2
    exact ⟨by linarith, by linarith⟩

/-- **Global Quadratic Taylor Remainder for `siluReal` (`ENS37b`):**
`|siluReal z' - siluReal z - siluDerivReal z * (z' - z)| ≤ (1 / 2) * (z' - z)²` for ALL `z, z' ∈ ℝ`. -/
theorem siluReal_quadratic_taylor_remainder (z z' : ℝ) :
    |siluReal z' - siluReal z -
      ((1 + Real.exp (-z) + z * Real.exp (-z)) / (1 + Real.exp (-z)) ^ 2) * (z' - z)| ≤
      (1 / 2 : ℝ) * (z' - z) ^ 2 := by
  change |siluReal z' - siluReal z - siluDerivReal z * (z' - z)| ≤ (1 / 2 : ℝ) * (z' - z) ^ 2
  let R_pos : ℝ → ℝ := fun x =>
    (1 / 2 : ℝ) * (x - z) ^ 2 - (siluReal x - siluReal z - siluDerivReal z * (x - z))
  let R_neg : ℝ → ℝ := fun x =>
    (1 / 2 : ℝ) * (x - z) ^ 2 + (siluReal x - siluReal z - siluDerivReal z * (x - z))
  have hd_quad : ∀ x : ℝ, HasDerivAt (fun y : ℝ => (1 / 2 : ℝ) * (y - z) ^ 2) (x - z) x := fun x => by
    have h1 := ((hasDerivAt_id' x).sub_const z).pow 2
    have h2 := h1.const_mul (1 / 2 : ℝ)
    have heq : (1 / 2 : ℝ) * (((2 : ℕ) : ℝ) * (x - z) ^ (2 - 1) * 1) = x - z := by
      norm_num
      ring
    rwa [heq] at h2
  have hd_lin : ∀ x : ℝ,
      HasDerivAt (fun y : ℝ => siluReal y - siluReal z - siluDerivReal z * (y - z))
        (siluDerivReal x - siluDerivReal z) x := fun x => by
    have h1 := (hasDerivAt_siluReal x).sub_const (siluReal z)
    have h2 := ((hasDerivAt_id' x).sub_const z).const_mul (siluDerivReal z)
    have h3 := h1.sub h2
    have heq : siluDerivReal x - siluDerivReal z * 1 = siluDerivReal x - siluDerivReal z := by ring
    rwa [heq] at h3
  have hRp_deriv : ∀ x : ℝ, HasDerivAt R_pos ((x - z) - (siluDerivReal x - siluDerivReal z)) x :=
    fun x => (hd_quad x).sub (hd_lin x)
  have hRn_deriv : ∀ x : ℝ, HasDerivAt R_neg ((x - z) + (siluDerivReal x - siluDerivReal z)) x :=
    fun x => (hd_quad x).add (hd_lin x)
  have hRp_diff : Differentiable ℝ R_pos := fun x => (hRp_deriv x).differentiableAt
  have hRn_diff : Differentiable ℝ R_neg := fun x => (hRn_deriv x).differentiableAt
  rcases le_total z z' with hle | hle
  · have hmono_p : MonotoneOn R_pos (Set.Ici z) := by
      apply monotoneOn_of_deriv_nonneg (convex_Ici z) hRp_diff.continuous.continuousOn
        hRp_diff.differentiableOn
      intro x hx
      rw [interior_Ici, Set.mem_Ioi] at hx
      rw [(hRp_deriv x).deriv]
      have hlip := siluDerivReal_global_one_lipschitz z x
      rw [abs_of_nonneg (by linarith : 0 ≤ x - z)] at hlip
      linarith [(abs_le.mp hlip).2]
    have hmono_n : MonotoneOn R_neg (Set.Ici z) := by
      apply monotoneOn_of_deriv_nonneg (convex_Ici z) hRn_diff.continuous.continuousOn
        hRn_diff.differentiableOn
      intro x hx
      rw [interior_Ici, Set.mem_Ioi] at hx
      rw [(hRn_deriv x).deriv]
      have hlip := siluDerivReal_global_one_lipschitz z x
      rw [abs_of_nonneg (by linarith : 0 ≤ x - z)] at hlip
      linarith [(abs_le.mp hlip).1]
    have hp0 : R_pos z ≤ R_pos z' := hmono_p Set.self_mem_Ici hle hle
    have hn0 : R_neg z ≤ R_neg z' := hmono_n Set.self_mem_Ici hle hle
    dsimp only [R_pos, R_neg] at hp0 hn0
    rw [abs_le]
    exact ⟨by linarith, by linarith⟩
  · have hanti_p : AntitoneOn R_pos (Set.Iic z) := by
      apply antitoneOn_of_deriv_nonpos (convex_Iic z) hRp_diff.continuous.continuousOn
        hRp_diff.differentiableOn
      intro x hx
      rw [interior_Iic, Set.mem_Iio] at hx
      rw [(hRp_deriv x).deriv]
      have hlip := siluDerivReal_global_one_lipschitz z x
      rw [abs_of_nonpos (by linarith : x - z ≤ 0)] at hlip
      linarith [(abs_le.mp hlip).1]
    have hanti_n : AntitoneOn R_neg (Set.Iic z) := by
      apply antitoneOn_of_deriv_nonpos (convex_Iic z) hRn_diff.continuous.continuousOn
        hRn_diff.differentiableOn
      intro x hx
      rw [interior_Iic, Set.mem_Iio] at hx
      rw [(hRn_deriv x).deriv]
      have hlip := siluDerivReal_global_one_lipschitz z x
      rw [abs_of_nonpos (by linarith : x - z ≤ 0)] at hlip
      linarith [(abs_le.mp hlip).2]
    have hp0 : R_pos z ≤ R_pos z' := hanti_p hle Set.self_mem_Iic hle
    have hn0 : R_neg z ≤ R_neg z' := hanti_n hle Set.self_mem_Iic hle
    dsimp only [R_pos, R_neg] at hp0 hn0
    rw [abs_le]
    exact ⟨by linarith, by linarith⟩

end SiluQuadraticTaylor

/-! ## Section 2: First-Order Jacobian-Folded `O(ρ²)` `SwiGLU` Pruning Bound (`ENS38` & `ENS40`) -/

section FirstOrderJacobianFolding

/-- **First-Order Jacobian-Folded `SwiGLU` Pruning Bound (`ENS38`):**
folding both `b_fold = F_P(x₀)` and the directional Jacobian `J_fold = DF_P(x₀)` of pruned `SwiGLU`
neurons eliminates 0-th and 1st-order errors identically at `x₀`, bounding squared readout drift by
`lam_d * ∑_i ((1/2) |u₀_i| (g_i - g₀_i)² + 2 |g_i - g₀_i| |u_i - u₀_i|)² = O(‖x - x₀‖⁴)`. -/
theorem first_order_jacobian_folded_pruning_sq_bound {p n m : ℕ}
    (Wg Wu : Matrix (Fin p) (Fin n) ℝ) (Wd : Fin m → Fin p → ℝ)
    (lam_d : ℝ) (hld : 0 ≤ lam_d)
    (hd_op : ∀ v : Fin p → ℝ,
      (∑ k : Fin m, (∑ i : Fin p, Wd k i * v i) ^ 2) ≤ lam_d * (∑ i : Fin p, (v i) ^ 2))
    (F_kept : (Fin n → ℝ) → (Fin m → ℝ))
    (x₀ x : Fin n → ℝ) :
    let g₀ : Fin p → ℝ := fun i => ∑ a : Fin n, Wg i a * x₀ a
    let u₀ : Fin p → ℝ := fun i => ∑ b : Fin n, Wu i b * x₀ b
    let g : Fin p → ℝ := fun i => ∑ a : Fin n, Wg i a * x a
    let u : Fin p → ℝ := fun i => ∑ b : Fin n, Wu i b * x b
    let d_silu₀ : Fin p → ℝ := fun i =>
      (1 + Real.exp (-(g₀ i)) + g₀ i * Real.exp (-(g₀ i))) / (1 + Real.exp (-(g₀ i))) ^ 2
    (∑ k : Fin m,
      ((F_kept x k + ∑ i : Fin p,
          Wd k i * (siluReal (g₀ i) * u₀ i + d_silu₀ i * u₀ i * (g i - g₀ i) +
            siluReal (g₀ i) * (u i - u₀ i))) -
        (F_kept x k + ∑ i : Fin p, Wd k i * (siluReal (g i) * u i))) ^ 2) ≤
      lam_d * ∑ i : Fin p,
        ((1 / 2 : ℝ) * |u₀ i| * (g i - g₀ i) ^ 2 + 2 * |g i - g₀ i| * |u i - u₀ i|) ^ 2 := by
  intro g₀ u₀ g u d_silu₀
  let r_vec : Fin p → ℝ := fun i =>
    (siluReal (g₀ i) * u₀ i + d_silu₀ i * u₀ i * (g i - g₀ i) +
      siluReal (g₀ i) * (u i - u₀ i)) - siluReal (g i) * u i
  have hlhs : (∑ k : Fin m,
      ((F_kept x k + ∑ i : Fin p,
          Wd k i * (siluReal (g₀ i) * u₀ i + d_silu₀ i * u₀ i * (g i - g₀ i) +
            siluReal (g₀ i) * (u i - u₀ i))) -
        (F_kept x k + ∑ i : Fin p, Wd k i * (siluReal (g i) * u i))) ^ 2) =
      ∑ k : Fin m, (∑ i : Fin p, Wd k i * r_vec i) ^ 2 := by
    refine Finset.sum_congr rfl fun k _ => ?_
    congr 1
    have hsub : (F_kept x k + ∑ i : Fin p,
          Wd k i * (siluReal (g₀ i) * u₀ i + d_silu₀ i * u₀ i * (g i - g₀ i) +
            siluReal (g₀ i) * (u i - u₀ i))) -
        (F_kept x k + ∑ i : Fin p, Wd k i * (siluReal (g i) * u i)) =
        (∑ i : Fin p, Wd k i * (siluReal (g₀ i) * u₀ i + d_silu₀ i * u₀ i * (g i - g₀ i) +
            siluReal (g₀ i) * (u i - u₀ i))) -
          (∑ i : Fin p, Wd k i * (siluReal (g i) * u i)) := by ring
    rw [hsub, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun i _ => by dsimp only [r_vec]; ring
  rw [hlhs]
  have hr_sq : ∀ i : Fin p,
      (r_vec i) ^ 2 ≤
        ((1 / 2 : ℝ) * |u₀ i| * (g i - g₀ i) ^ 2 + 2 * |g i - g₀ i| * |u i - u₀ i|) ^ 2 := fun i => by
    have hsplit : -r_vec i =
        (siluReal (g i) - siluReal (g₀ i) - d_silu₀ i * (g i - g₀ i)) * u₀ i +
          (siluReal (g i) - siluReal (g₀ i)) * (u i - u₀ i) := by
      dsimp only [r_vec]
      ring
    have habs : |r_vec i| ≤
        (1 / 2 : ℝ) * |u₀ i| * (g i - g₀ i) ^ 2 + 2 * |g i - g₀ i| * |u i - u₀ i| := by
      rw [← abs_neg, hsplit]
      have htri := abs_add_le
        ((siluReal (g i) - siluReal (g₀ i) - d_silu₀ i * (g i - g₀ i)) * u₀ i)
        ((siluReal (g i) - siluReal (g₀ i)) * (u i - u₀ i))
      rw [abs_mul, abs_mul] at htri
      have htay := siluReal_quadratic_taylor_remainder (g₀ i) (g i)
      have h1 : |siluReal (g i) - siluReal (g₀ i) - d_silu₀ i * (g i - g₀ i)| * |u₀ i| ≤
          ((1 / 2 : ℝ) * (g i - g₀ i) ^ 2) * |u₀ i| :=
        mul_le_mul_of_nonneg_right htay (abs_nonneg _)
      have h2 : |siluReal (g i) - siluReal (g₀ i)| * |u i - u₀ i| ≤
          (2 * |g i - g₀ i|) * |u i - u₀ i| :=
        mul_le_mul_of_nonneg_right (siluReal_global_two_lipschitz (g i) (g₀ i)) (abs_nonneg _)
      linarith
    have hpow := pow_le_pow_left₀ (abs_nonneg (r_vec i)) habs 2
    rwa [sq_abs] at hpow
  calc (∑ k : Fin m, (∑ i : Fin p, Wd k i * r_vec i) ^ 2)
      ≤ lam_d * (∑ i : Fin p, (r_vec i) ^ 2) := hd_op r_vec
    _ ≤ lam_d * ∑ i : Fin p,
          ((1 / 2 : ℝ) * |u₀ i| * (g i - g₀ i) ^ 2 + 2 * |g i - g₀ i| * |u i - u₀ i|) ^ 2 :=
        mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun i _ => hr_sq i) hld

/-- **Explicit Single-Neuron `O(δ²)` Affine-Folded Remainder (`ENS40`):**
subtracting both `siluReal z₀ * z₀` and `(silu'(z₀) z₀ + siluReal z₀) δ` bounds the remainder by
`((1/2) |z₀| + 2) * δ²` for all `z₀, δ ∈ ℝ`. -/
theorem single_neuron_first_order_quadratic_remainder (z₀ δ : ℝ) :
    |(siluReal (z₀ + δ) * (z₀ + δ)) -
      (siluReal z₀ * z₀ +
        (((1 + Real.exp (-z₀) + z₀ * Real.exp (-z₀)) / (1 + Real.exp (-z₀)) ^ 2) * z₀ +
          siluReal z₀) * δ)| ≤
      ((1 / 2 : ℝ) * |z₀| + 2) * δ ^ 2 := by
  set d₀ : ℝ := (1 + Real.exp (-z₀) + z₀ * Real.exp (-z₀)) / (1 + Real.exp (-z₀)) ^ 2
  have hsplit : (siluReal (z₀ + δ) * (z₀ + δ)) -
      (siluReal z₀ * z₀ + (d₀ * z₀ + siluReal z₀) * δ) =
      (siluReal (z₀ + δ) - siluReal z₀ - d₀ * δ) * z₀ +
        (siluReal (z₀ + δ) - siluReal z₀) * δ := by ring
  rw [hsplit]
  have htri := abs_add_le
    ((siluReal (z₀ + δ) - siluReal z₀ - d₀ * δ) * z₀)
    ((siluReal (z₀ + δ) - siluReal z₀) * δ)
  rw [abs_mul, abs_mul] at htri
  have htay := siluReal_quadratic_taylor_remainder z₀ (z₀ + δ)
  have hsub : (z₀ + δ) - z₀ = δ := by ring
  rw [hsub] at htay
  have h1 : |siluReal (z₀ + δ) - siluReal z₀ - d₀ * δ| * |z₀| ≤
      ((1 / 2 : ℝ) * δ ^ 2) * |z₀| :=
    mul_le_mul_of_nonneg_right htay (abs_nonneg z₀)
  have hlip := siluReal_global_two_lipschitz (z₀ + δ) z₀
  rw [hsub] at hlip
  have h2 : |siluReal (z₀ + δ) - siluReal z₀| * |δ| ≤ (2 * |δ|) * |δ| :=
    mul_le_mul_of_nonneg_right hlip (abs_nonneg δ)
  have hsq : |δ| * |δ| = δ ^ 2 := by rw [← sq, sq_abs]
  linarith

end FirstOrderJacobianFolding

/-! ## Section 3: Schur PSD Hadamard-Diagonal Majorization (`ENS39`) -/

section SchurHadamardMajorization

/-- **Schur PSD Hadamard-Diagonal Majorization (`ENS39`):**
bounds the `p × p` Hadamard-Gram quadratic form `zᵀ ((Wg Wgᵀ) ∘ (Wu Wuᵀ)) z` by
`(lam_g * M_u_sq) ‖z‖₂²` using only the `n × n` operator norm `‖Wg‖_op² ≤ lam_g` and max row norm
`max_i ‖Wu_i‖₂² ≤ M_u_sq`, avoiding `p × p` allocation at arbitrary hidden width `p`. -/
theorem schur_hadamard_diag_gram_bound {p n : ℕ}
    (Wg Wu : Matrix (Fin p) (Fin n) ℝ)
    (lam_g M_u_sq : ℝ) (hlg : 0 ≤ lam_g) (_hMu : 0 ≤ M_u_sq)
    (hg_op : ∀ v : Fin n → ℝ,
      (∑ i : Fin p, (∑ a : Fin n, Wg i a * v a) ^ 2) ≤ lam_g * (∑ a : Fin n, (v a) ^ 2))
    (hu_row : ∀ i : Fin p, (∑ b : Fin n, (Wu i b) ^ 2) ≤ M_u_sq)
    (z : Fin p → ℝ) :
    (∑ i : Fin p, ∑ j : Fin p,
      z i * ((Wg * Wg.transpose) i j * (Wu * Wu.transpose) i j) * z j) ≤
      (lam_g * M_u_sq) * (∑ i : Fin p, (z i) ^ 2) := by
  -- Dualize `hg_op` (`Wgᵀ * Wg` Gram bound) to `∀ w : Fin p → ℝ, ‖Wgᵀ w‖₂² ≤ lam_g ‖w‖₂²`
  have hg_gram : ∀ v : Fin n → ℝ,
      (∑ a1 : Fin n, ∑ a2 : Fin n, v a1 * (Wg.transpose * Wg) a1 a2 * v a2) ≤
        lam_g * (∑ a : Fin n, (v a) ^ 2) := fun v => by
    have heq : (∑ a1 : Fin n, ∑ a2 : Fin n,
        v a1 * (Wg.transpose * Wg) a1 a2 * v a2) =
        ∑ i : Fin p, (∑ a : Fin n, Wg i a * v a) ^ 2 := by
      calc (∑ a1 : Fin n, ∑ a2 : Fin n, v a1 * (Wg.transpose * Wg) a1 a2 * v a2)
          = ∑ a1 : Fin n, ∑ a2 : Fin n, v a1 * (∑ i : Fin p, Wg i a1 * Wg i a2) * v a2 := by
              refine Finset.sum_congr rfl fun a1 _ => Finset.sum_congr rfl fun a2 _ => ?_
              simp [Matrix.mul_apply, Matrix.transpose_apply]
        _ = ∑ a1 : Fin n, ∑ i : Fin p, ∑ a2 : Fin n, (Wg i a1 * v a1) * (Wg i a2 * v a2) := by
              refine Finset.sum_congr rfl fun a1 _ => ?_
              simp_rw [Finset.mul_sum, Finset.sum_mul]
              rw [Finset.sum_comm]
              refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun a2 _ => by ring
        _ = ∑ i : Fin p, ∑ a1 : Fin n, ∑ a2 : Fin n, (Wg i a1 * v a1) * (Wg i a2 * v a2) :=
              Finset.sum_comm
        _ = ∑ i : Fin p, (∑ a : Fin n, Wg i a * v a) ^ 2 := by
              refine Finset.sum_congr rfl fun i _ => ?_
              rw [sq, Finset.sum_mul]
              refine Finset.sum_congr rfl fun a1 _ => (Finset.mul_sum _ _ _).symm
    rw [heq]
    exact hg_op v
  have hg_dual : ∀ w : Fin p → ℝ,
      (∑ a : Fin n, (∑ i : Fin p, Wg i a * w i) ^ 2) ≤ lam_g * (∑ i : Fin p, (w i) ^ 2) :=
    transpose_op_norm_sq_le_of_gram_le Wg lam_g hlg hg_gram
  -- Expand `(Wu * Wuᵀ)_{ij} = ∑_b Wu_{ib} Wu_{jb}` and pull `∑_{b : Fin n}` outside
  have hlhs_eq :
      (∑ i : Fin p, ∑ j : Fin p,
        z i * ((Wg * Wg.transpose) i j * (Wu * Wu.transpose) i j) * z j) =
      ∑ b : Fin n, ∑ a : Fin n, (∑ i : Fin p, Wg i a * (z i * Wu i b)) ^ 2 := by
    calc (∑ i : Fin p, ∑ j : Fin p,
          z i * ((Wg * Wg.transpose) i j * (Wu * Wu.transpose) i j) * z j)
        = ∑ i : Fin p, ∑ j : Fin p,
            z i * ((∑ a : Fin n, Wg i a * Wg j a) * (∑ b : Fin n, Wu i b * Wu j b)) * z j := by
            refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
            simp [Matrix.mul_apply, Matrix.transpose_apply]
      _ = ∑ i : Fin p, ∑ b : Fin n, ∑ j : Fin p, ∑ a : Fin n,
            (Wg i a * (z i * Wu i b)) * (Wg j a * (z j * Wu j b)) := by
            refine Finset.sum_congr rfl fun i _ => ?_
            rw [Finset.sum_comm]
            refine Finset.sum_congr rfl fun j _ => ?_
            have hpush : z i * ((∑ a : Fin n, Wg i a * Wg j a) * (∑ b : Fin n, Wu i b * Wu j b)) * z j =
                ∑ b : Fin n, ∑ a : Fin n,
                  (Wg i a * (z i * Wu i b)) * (Wg j a * (z j * Wu j b)) := by
              have h1 : z i * ((∑ a : Fin n, Wg i a * Wg j a) * (∑ b : Fin n, Wu i b * Wu j b)) * z j =
                  (∑ b : Fin n, Wu i b * Wu j b) * ((∑ a : Fin n, Wg i a * Wg j a) * (z i * z j)) := by ring
              rw [h1, Finset.sum_mul]
              refine Finset.sum_congr rfl fun b _ => ?_
              have h2 : (Wu i b * Wu j b) * ((∑ a : Fin n, Wg i a * Wg j a) * (z i * z j)) =
                  (∑ a : Fin n, Wg i a * Wg j a) * (Wu i b * Wu j b * (z i * z j)) := by ring
              rw [h2, Finset.sum_mul]
              refine Finset.sum_congr rfl fun a _ => by ring
            exact hpush
      _ = ∑ b : Fin n, ∑ i : Fin p, ∑ j : Fin p, ∑ a : Fin n,
            (Wg i a * (z i * Wu i b)) * (Wg j a * (z j * Wu j b)) := Finset.sum_comm
      _ = ∑ b : Fin n, ∑ a : Fin n, (∑ i : Fin p, Wg i a * (z i * Wu i b)) ^ 2 := by
            refine Finset.sum_congr rfl fun b _ => ?_
            calc (∑ i : Fin p, ∑ j : Fin p, ∑ a : Fin n,
                  (Wg i a * (z i * Wu i b)) * (Wg j a * (z j * Wu j b)))
                = ∑ i : Fin p, ∑ a : Fin n, ∑ j : Fin p,
                    (Wg i a * (z i * Wu i b)) * (Wg j a * (z j * Wu j b)) := by
                    refine Finset.sum_congr rfl fun i _ => Finset.sum_comm
              _ = ∑ a : Fin n, ∑ i : Fin p, ∑ j : Fin p,
                    (Wg i a * (z i * Wu i b)) * (Wg j a * (z j * Wu j b)) := Finset.sum_comm
              _ = ∑ a : Fin n, (∑ i : Fin p, Wg i a * (z i * Wu i b)) ^ 2 := by
                    refine Finset.sum_congr rfl fun a _ => ?_
                    rw [sq, Finset.sum_mul]
                    refine Finset.sum_congr rfl fun i _ => (Finset.mul_sum _ _ _).symm
  rw [hlhs_eq]
  calc (∑ b : Fin n, ∑ a : Fin n, (∑ i : Fin p, Wg i a * (z i * Wu i b)) ^ 2)
      ≤ ∑ b : Fin n, lam_g * (∑ i : Fin p, (z i * Wu i b) ^ 2) :=
        Finset.sum_le_sum fun b _ => hg_dual (fun i => z i * Wu i b)
    _ = lam_g * ∑ i : Fin p, (z i) ^ 2 * (∑ b : Fin n, (Wu i b) ^ 2) := by
        rw [← Finset.mul_sum, Finset.sum_comm]
        congr 1
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun b _ => mul_pow (z i) (Wu i b) 2
    _ ≤ lam_g * ∑ i : Fin p, (z i) ^ 2 * M_u_sq := by
        refine mul_le_mul_of_nonneg_left ?_ hlg
        exact Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (hu_row i) (sq_nonneg _)
    _ = (lam_g * M_u_sq) * (∑ i : Fin p, (z i) ^ 2) := by
        rw [← Finset.sum_mul]
        ring

end SchurHadamardMajorization

end

end AlgebraicInference.Geometry.FirstOrderJacobianFoldingAndSchurBounds
