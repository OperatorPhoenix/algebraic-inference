import Mathlib
import AlgebraicInference.Compilers.TropicalMaxMinZeroSlabCompiler

/-!
# Low-Rank `O(D r)` Jacobian Folding, Subspace-Split Curvature & Tropical Path-Cover Gluing

Machine-checked, `0 sorry` formalization (`[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) closing the `O(D²)` dense block-Jacobian memory overhead and `O(10⁻⁶)`
uniform scalar curvature bottleneck of multi-block directional decompilation (`ENS41–ENS46`):

1. **Rank-`r_J` SVD Jacobian-Folded Stage Discrepancy Law (`ENS49`):**
   - `low_rank_jacobian_folded_stage_discrepancy_bound`: replaces dense `D × D` first-order block
     discrepancy matrices `J - J_core` (`O(D²)` storage) with a rank-`r_J` factored operator
     `J_low` (`O(D r_J)` storage) satisfying `‖(J - J_core) - J_low‖ ≤ σ_tail`, proving the exact
     ball discrepancy envelope `σ_tail * R + ½ (H_g + H_core) R² + η_fl`.
2. **Subspace-Split Directional Quadratic Curvature Majorization (`ENS50`):**
   - `subspace_split_directional_curvature_bound`: decomposes second-order Taylor curvature along
     complementary continuous linear operators `(P, Q_comp)` applied to the directional affine tube
     `x - c = M (x₀ - c₀) + e`, replacing isotropic worst-case `½ H_all R²` with directional norms
     `‖P.comp M‖ r₀ + ‖P‖ δ` and `‖Q_comp.comp M‖ r₀ + ‖Q_comp‖ δ`.
3. **Continuous Prompt-Segment Grid Cover & Connected Nerve Overlap (`ENS51`):**
   - `segment_grid_ball_cover_and_adjacent_nerve_overlap`: `N + 1` evenly spaced chart centers
     `gridPt k = x_A + (k / N) • (x_B - x_A)` with `‖x_B - x_A‖ / (2 N) ≤ r_chart` cover every
     point `(1 - t) • x_A + t • x_B` (`t ∈ [0, 1]`) and share every adjacent midpoint
     `½ • (gridPt k + gridPt (k + 1))` (`β₀ = 1` connected nerve path).
4. **Glued Multi-Chart Tropical `Max-Min` Pure-`ReLU` Uniform Approximation (`ENS52`):**
   - `glued_tropical_chart_cover_uniform_approx` &
     `glued_tropical_reluLatticeTree_uniform_approx`: connects Ovchinnikov zero-slab `max-min`
     synthesis (`ENS15`) to approximate Taylor charts (`|ℓ_j - f| ≤ ε`), compiling a multi-chart
     cover into a single unified pure-`ReLU` lattice network within `ε` across `K_set` with zero
     runtime chart-lookup branching.
-/

set_option autoImplicit false

namespace AlgebraicInference.Geometry.LowRankJacobianAndPathCoverGluing

open scoped BigOperators
open Finset Metric
open AlgebraicInference.Compilers.TropicalMaxMinZeroSlabCompiler

noncomputable section

/-! ## Section 1: Low-Rank `O(D r_J)` Jacobian-Folded Stage Discrepancy (`ENS49`) -/

section LowRankJacobianFolding

/-- **Low-Rank `O(D r_J)` Jacobian-Folded Stage Discrepancy Bound (`ENS49`):**
approximating `J - J_core` by a rank-`r_J` operator `J_low` with spectral tail
`‖(J - J_core) - J_low‖ ≤ σ_tail` bounds `‖g_hat x - g x‖` on `closedBall c R` by
`σ_tail * R + ½ (H_g + H_core) * R² + η_fl`. -/
theorem low_rank_jacobian_folded_stage_discrepancy_bound
    {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (g g_core g_hat : E → E) (J J_core J_low : E →L[ℝ] E)
    (c : E) (R H_g H_core σ_tail η_fl : ℝ)
    (hR : 0 ≤ R) (hHg : 0 ≤ H_g) (hHc : 0 ≤ H_core) (hσ : 0 ≤ σ_tail)
    (htaylor_g : ∀ x ∈ Metric.closedBall c R,
      ‖g x - (g c + J (x - c))‖ ≤ (1 / 2 : ℝ) * H_g * ‖x - c‖ ^ 2)
    (htaylor_c : ∀ x ∈ Metric.closedBall c R,
      ‖g_core x - (g_core c + J_core (x - c))‖ ≤ (1 / 2 : ℝ) * H_core * ‖x - c‖ ^ 2)
    (hsvd : ‖(J - J_core) - J_low‖ ≤ σ_tail)
    (hfl : ∀ x ∈ Metric.closedBall c R,
      ‖g_hat x - (g_core x + (g c - g_core c) + J_low (x - c))‖ ≤ η_fl) :
    ∀ x ∈ Metric.closedBall c R,
      ‖g_hat x - g x‖ ≤ σ_tail * R + (1 / 2 : ℝ) * (H_g + H_core) * R ^ 2 + η_fl := by
  intro x hx
  set d : E := x - c
  have hd_le : ‖d‖ ≤ R := by
    simpa only [Metric.mem_closedBall, dist_eq_norm, d] using hx
  have hd_sq : ‖d‖ ^ 2 ≤ R ^ 2 := pow_le_pow_left₀ (norm_nonneg d) hd_le 2
  have _ := hR
  set e_fl : E := g_hat x - (g_core x + (g c - g_core c) + J_low d)
  set e_c : E := g_core x - (g_core c + J_core d)
  set e_g : E := g x - (g c + J d)
  set e_svd : E := ((J - J_core) - J_low) d
  have hdecomp : g_hat x - g x = (e_fl + (e_c - e_g)) - e_svd := by
    dsimp only [e_fl, e_c, e_g, e_svd]
    simp only [FunLike.coe_sub, Pi.sub_apply]
    abel
  have hb_fl : ‖e_fl‖ ≤ η_fl := hfl x hx
  have hb_c : ‖e_c‖ ≤ (1 / 2 : ℝ) * H_core * R ^ 2 :=
    le_trans (htaylor_c x hx)
      (mul_le_mul_of_nonneg_left hd_sq (mul_nonneg (by norm_num) hHc))
  have hb_g : ‖e_g‖ ≤ (1 / 2 : ℝ) * H_g * R ^ 2 :=
    le_trans (htaylor_g x hx)
      (mul_le_mul_of_nonneg_left hd_sq (mul_nonneg (by norm_num) hHg))
  have hb_svd : ‖e_svd‖ ≤ σ_tail * R := by
    dsimp only [e_svd]
    calc ‖((J - J_core) - J_low) d‖
        ≤ ‖(J - J_core) - J_low‖ * ‖d‖ := ((J - J_core) - J_low).le_opNorm d
      _ ≤ σ_tail * ‖d‖ := mul_le_mul_of_nonneg_right hsvd (norm_nonneg d)
      _ ≤ σ_tail * R := mul_le_mul_of_nonneg_left hd_le hσ
  have htri1 : ‖(e_fl + (e_c - e_g)) - e_svd‖ ≤ ‖e_fl + (e_c - e_g)‖ + ‖e_svd‖ :=
    norm_sub_le _ _
  have htri2 : ‖e_fl + (e_c - e_g)‖ ≤ ‖e_fl‖ + ‖e_c - e_g‖ := norm_add_le _ _
  have htri3 : ‖e_c - e_g‖ ≤ ‖e_c‖ + ‖e_g‖ := norm_sub_le _ _
  rw [hdecomp]
  linarith

end LowRankJacobianFolding

/-! ## Section 2: Subspace-Split Directional Quadratic Curvature (`ENS50`) -/

section SubspaceSplitCurvature

private lemma proj_directional_tube_norm_le
    {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (A M : E →L[ℝ] E) (c₀ c x₀ x : E) (r₀ δ : ℝ)
    (_hr₀ : 0 ≤ r₀) (_hδ : 0 ≤ δ)
    (hx₀ : x₀ ∈ Metric.closedBall c₀ r₀)
    (htube : ‖x - c - M (x₀ - c₀)‖ ≤ δ) :
    ‖A (x - c)‖ ≤ ‖A.comp M‖ * r₀ + ‖A‖ * δ := by
  set d₀ : E := x₀ - c₀
  set e : E := x - c - M d₀
  have hd₀ : ‖d₀‖ ≤ r₀ := by
    simpa only [Metric.mem_closedBall, dist_eq_norm, d₀] using hx₀
  have hsplit : A (x - c) = (A.comp M) d₀ + A e := by
    have hxc : x - c = M d₀ + e := by dsimp only [e]; abel
    rw [hxc, map_add, ContinuousLinearMap.comp_apply]
  rw [hsplit]
  have hb1 : ‖(A.comp M) d₀‖ ≤ ‖A.comp M‖ * r₀ :=
    le_trans ((A.comp M).le_opNorm d₀) (mul_le_mul_of_nonneg_left hd₀ (norm_nonneg _))
  have hb2 : ‖A e‖ ≤ ‖A‖ * δ :=
    le_trans (A.le_opNorm e) (mul_le_mul_of_nonneg_left htube (norm_nonneg _))
  linarith [norm_add_le ((A.comp M) d₀) (A e)]

/-- **Subspace-Split Directional Quadratic Curvature Bound (`ENS50`):**
replaces isotropic `½ H_all R²` with directional subspace norms `‖P.comp M‖ r₀ + ‖P‖ δ` and
`‖Q_comp.comp M‖ r₀ + ‖Q_comp‖ δ`. -/
theorem subspace_split_directional_curvature_bound
    {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (P Q_comp M : E →L[ℝ] E) (c₀ c x₀ x : E)
    (r₀ δ H_par H_cross H_perp : ℝ)
    (hr₀ : 0 ≤ r₀) (hδ : 0 ≤ δ)
    (hH1 : 0 ≤ H_par) (hH2 : 0 ≤ H_cross) (hH3 : 0 ≤ H_perp)
    (hx₀ : x₀ ∈ Metric.closedBall c₀ r₀)
    (htube : ‖x - c - M (x₀ - c₀)‖ ≤ δ)
    (F_rem : E → E)
    (hsplit : ‖F_rem x‖ ≤
      (1 / 2 : ℝ) * H_par * ‖P (x - c)‖ ^ 2 +
        H_cross * ‖P (x - c)‖ * ‖Q_comp (x - c)‖ +
        (1 / 2 : ℝ) * H_perp * ‖Q_comp (x - c)‖ ^ 2) :
    ‖F_rem x‖ ≤
      (1 / 2 : ℝ) * H_par * (‖P.comp M‖ * r₀ + ‖P‖ * δ) ^ 2 +
        H_cross * (‖P.comp M‖ * r₀ + ‖P‖ * δ) * (‖Q_comp.comp M‖ * r₀ + ‖Q_comp‖ * δ) +
        (1 / 2 : ℝ) * H_perp * (‖Q_comp.comp M‖ * r₀ + ‖Q_comp‖ * δ) ^ 2 := by
  have hp := proj_directional_tube_norm_le P M c₀ c x₀ x r₀ δ hr₀ hδ hx₀ htube
  have hq := proj_directional_tube_norm_le Q_comp M c₀ c x₀ x r₀ δ hr₀ hδ hx₀ htube
  set B_P : ℝ := ‖P.comp M‖ * r₀ + ‖P‖ * δ
  set B_Q : ℝ := ‖Q_comp.comp M‖ * r₀ + ‖Q_comp‖ * δ
  have hBP_nn : 0 ≤ B_P := le_trans (norm_nonneg _) hp
  have ht1 : (1 / 2 : ℝ) * H_par * ‖P (x - c)‖ ^ 2 ≤ (1 / 2 : ℝ) * H_par * B_P ^ 2 :=
    mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (norm_nonneg _) hp 2)
      (mul_nonneg (by norm_num) hH1)
  have ht2 : H_cross * ‖P (x - c)‖ * ‖Q_comp (x - c)‖ ≤ H_cross * B_P * B_Q := by
    have hm1 : ‖P (x - c)‖ * ‖Q_comp (x - c)‖ ≤ B_P * B_Q :=
      mul_le_mul hp hq (norm_nonneg _) hBP_nn
    have hm2 := mul_le_mul_of_nonneg_left hm1 hH2
    linarith
  have ht3 : (1 / 2 : ℝ) * H_perp * ‖Q_comp (x - c)‖ ^ 2 ≤ (1 / 2 : ℝ) * H_perp * B_Q ^ 2 :=
    mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (norm_nonneg _) hq 2)
      (mul_nonneg (by norm_num) hH3)
  linarith

end SubspaceSplitCurvature

/-! ## Section 3: Prompt-Segment Grid Cover & Connected Nerve Overlap (`ENS51`) -/

section SegmentGridCover

/-- **Continuous Prompt-Segment Grid Cover & Adjacent Midpoint Overlap (`ENS51`):**
`N + 1` evenly spaced grid centers `gridPt k = x_A + (k / N) • (x_B - x_A)` with step radius
`‖x_B - x_A‖ / (2 N) ≤ r_chart` cover `[x_A, x_B]` and pairwise intersect at every midpoint. -/
theorem segment_grid_ball_cover_and_adjacent_nerve_overlap
    {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (x_A x_B : E) (N : ℕ) (hN : 0 < N) (r_chart : ℝ)
    (hr : ‖x_B - x_A‖ / (2 * (N : ℝ)) ≤ r_chart) :
    let gridPt : ℕ → E := fun k => x_A + ((k : ℝ) / (N : ℝ)) • (x_B - x_A)
    (∀ t : ℝ, 0 ≤ t → t ≤ 1 →
      ∃ k ≤ N, (1 - t) • x_A + t • x_B ∈ Metric.closedBall (gridPt k) r_chart) ∧
    (∀ k < N,
      ((1 / 2 : ℝ) • (gridPt k + gridPt (k + 1))) ∈
        Metric.closedBall (gridPt k) r_chart ∩ Metric.closedBall (gridPt (k + 1)) r_chart) := by
  intro gridPt
  have hN_pos : 0 < (N : ℝ) := Nat.cast_pos.mpr hN
  have h2N_pos : 0 < 2 * (N : ℝ) := by linarith
  refine ⟨fun t ht0 ht1 => ?_, fun k _hk => ?_⟩
  · set s : ℝ := t * (N : ℝ) + (1 / 2 : ℝ)
    have hs_nn : 0 ≤ s := by
      dsimp only [s]
      linarith [mul_nonneg ht0 hN_pos.le]
    set k : ℕ := Nat.floor s
    have hk_lt : k < N + 1 := by
      rw [Nat.floor_lt hs_nn]
      push_cast
      have hmul : t * (N : ℝ) ≤ (N : ℝ) := by
        calc t * (N : ℝ) ≤ 1 * (N : ℝ) := mul_le_mul_of_nonneg_right ht1 hN_pos.le
          _ = (N : ℝ) := one_mul _
      dsimp only [s]
      linarith
    have hk_le : k ≤ N := Nat.lt_succ_iff.mp hk_lt
    refine ⟨k, hk_le, ?_⟩
    rw [Metric.mem_closedBall, dist_eq_norm]
    have hfl1 : (k : ℝ) ≤ s := Nat.floor_le hs_nn
    have hfl2 : s < (k : ℝ) + 1 := Nat.lt_floor_add_one s
    have habs_num : |t * (N : ℝ) - (k : ℝ)| ≤ (1 / 2 : ℝ) := by
      rw [abs_le]
      dsimp only [s] at hfl1 hfl2
      constructor <;> linarith
    have hdiff_sc : t - (k : ℝ) / (N : ℝ) = (t * (N : ℝ) - (k : ℝ)) / (N : ℝ) := by
      field_simp [hN_pos.ne']
    have habs_t : |t - (k : ℝ) / (N : ℝ)| ≤ 1 / (2 * (N : ℝ)) := by
      rw [hdiff_sc, abs_div, abs_of_pos hN_pos]
      calc |t * (N : ℝ) - (k : ℝ)| / (N : ℝ)
          ≤ (1 / 2 : ℝ) / (N : ℝ) := div_le_div_of_nonneg_right habs_num hN_pos.le
        _ = 1 / (2 * (N : ℝ)) := by ring
    have hvec : (1 - t) • x_A + t • x_B - gridPt k =
        (t - (k : ℝ) / (N : ℝ)) • (x_B - x_A) := by
      dsimp only [gridPt]
      module
    rw [hvec, norm_smul, Real.norm_eq_abs]
    calc |t - (k : ℝ) / (N : ℝ)| * ‖x_B - x_A‖
        ≤ (1 / (2 * (N : ℝ))) * ‖x_B - x_A‖ :=
          mul_le_mul_of_nonneg_right habs_t (norm_nonneg _)
      _ = ‖x_B - x_A‖ / (2 * (N : ℝ)) := by ring
      _ ≤ r_chart := hr
  · have hstep_vec : gridPt (k + 1) - gridPt k = (1 / (N : ℝ)) • (x_B - x_A) := by
      dsimp only [gridPt]
      push_cast
      have hsc : ((k : ℝ) + 1) / (N : ℝ) - (k : ℝ) / (N : ℝ) = 1 / (N : ℝ) := by
        field_simp [hN_pos.ne']
        ring
      calc (x_A + (((k : ℝ) + 1) / (N : ℝ)) • (x_B - x_A)) -
            (x_A + ((k : ℝ) / (N : ℝ)) • (x_B - x_A))
          = ((((k : ℝ) + 1) / (N : ℝ)) - ((k : ℝ) / (N : ℝ))) • (x_B - x_A) := by module
        _ = (1 / (N : ℝ)) • (x_B - x_A) := by rw [hsc]
    refine ⟨?_, ?_⟩
    · rw [Metric.mem_closedBall, dist_eq_norm]
      have hm1 : (1 / 2 : ℝ) • (gridPt k + gridPt (k + 1)) - gridPt k =
          (1 / 2 : ℝ) • (gridPt (k + 1) - gridPt k) := by module
      rw [hm1, hstep_vec, smul_smul, norm_smul, Real.norm_eq_abs]
      have hpos : 0 ≤ (1 / 2 : ℝ) * (1 / (N : ℝ)) := by positivity
      rw [abs_of_nonneg hpos]
      calc ((1 / 2 : ℝ) * (1 / (N : ℝ))) * ‖x_B - x_A‖
          = ‖x_B - x_A‖ / (2 * (N : ℝ)) := by ring
        _ ≤ r_chart := hr
    · rw [Metric.mem_closedBall, dist_eq_norm]
      have hm2 : (1 / 2 : ℝ) • (gridPt k + gridPt (k + 1)) - gridPt (k + 1) =
          (-(1 / 2 : ℝ)) • (gridPt (k + 1) - gridPt k) := by module
      rw [hm2, hstep_vec, smul_smul, norm_smul, Real.norm_eq_abs]
      have habs : |(-(1 / 2 : ℝ)) * (1 / (N : ℝ))| = (1 / 2 : ℝ) * (1 / (N : ℝ)) := by
        have hpos : 0 ≤ (1 / 2 : ℝ) * (1 / (N : ℝ)) := by positivity
        have hneg : (-(1 / 2 : ℝ)) * (1 / (N : ℝ)) = -((1 / 2 : ℝ) * (1 / (N : ℝ))) := by ring
        rw [hneg, abs_neg, abs_of_nonneg hpos]
      rw [habs]
      calc ((1 / 2 : ℝ) * (1 / (N : ℝ))) * ‖x_B - x_A‖
          = ‖x_B - x_A‖ / (2 * (N : ℝ)) := by ring
        _ ≤ r_chart := hr

end SegmentGridCover

/-! ## Section 4: Glued Multi-Chart Tropical `Max-Min` Uniform Approximation (`ENS52`) -/

section GluedTropicalChartCover

/-- **Glued Multi-Chart Tropical `Max-Min` Uniform Approximation (`ENS52a`):**
given approximate affine chart selectors (`f x - ε ≤ ℓ j x` locally on `Ω c` and global separation
`∃ j ∈ T c, ℓ j x ≤ f x + ε`), the unified tropical `max-of-mins` expression approximates `f`
within `ε` across `K_set` with zero runtime chart-dispatch branching. -/
theorem glued_tropical_chart_cover_uniform_approx
    {E C_ch J_idx : Type*} [DecidableEq C_ch] [DecidableEq J_idx]
    (K_set : Set E) (Ω : C_ch → Set E)
    (C_set : Finset C_ch) (hne_C : C_set.Nonempty)
    (T : C_ch → Finset J_idx) (hne_T : ∀ c : C_ch, (T c).Nonempty)
    (ℓ : J_idx → E → ℝ) (f : E → ℝ) (ε : ℝ)
    (hcov : ∀ x ∈ K_set, ∃ c ∈ C_set, x ∈ Ω c)
    (hdom : ∀ c ∈ C_set, ∀ x ∈ Ω c, ∀ j ∈ T c, f x - ε ≤ ℓ j x)
    (hsep : ∀ x ∈ K_set, ∀ c ∈ C_set, ∃ j ∈ T c, ℓ j x ≤ f x + ε) :
    ∀ x ∈ K_set,
      |C_set.sup' hne_C (fun c => (T c).inf' (hne_T c) (fun j => ℓ j x)) - f x| ≤ ε := by
  intro x hx
  rw [abs_sub_le_iff]
  refine ⟨?_, ?_⟩
  · have hup : C_set.sup' hne_C (fun c => (T c).inf' (hne_T c) (fun j => ℓ j x)) ≤ f x + ε := by
      rw [Finset.sup'_le_iff]
      intro c hc
      obtain ⟨j₀, hj₀, hle⟩ := hsep x hx c hc
      exact le_trans (Finset.inf'_le (fun j => ℓ j x) hj₀) hle
    linarith
  · obtain ⟨c₀, hc₀, hx₀⟩ := hcov x hx
    have hlo_c : f x - ε ≤ (T c₀).inf' (hne_T c₀) (fun j => ℓ j x) := by
      rw [Finset.le_inf'_iff]
      intro j hj
      exact hdom c₀ hc₀ x hx₀ j hj
    have hlo : f x - ε ≤ C_set.sup' hne_C (fun c => (T c).inf' (hne_T c) (fun j => ℓ j x)) :=
      le_trans hlo_c (Finset.le_sup' (fun c => (T c).inf' (hne_T c) (fun j => ℓ j x)) hc₀)
    linarith

private lemma exists_minTree_glued {α : Type*} (A : Finset α) (hA : A.Nonempty) :
    ∃ t : LatticeTree α, ∀ u : α → ℝ, evalExactLattice u t = A.inf' hA u := by
  classical
  induction hA using Finset.Nonempty.cons_induction with
  | singleton a => exact ⟨.leaf a, fun u => by simp [evalExactLattice]⟩
  | cons a B _haB hBne ih =>
    obtain ⟨tB, htB⟩ := ih
    refine ⟨.minNode (.leaf a) tB, fun u => ?_⟩
    rw [Finset.inf'_cons hBne]
    simp only [evalExactLattice, htB u]

private lemma exists_maxOfTrees_glued {I α : Type*} (S : Finset I) (hS : S.Nonempty)
    (sub : I → LatticeTree α) :
    ∃ t : LatticeTree α, ∀ u : α → ℝ,
      evalExactLattice u t = S.sup' hS (fun c => evalExactLattice u (sub c)) := by
  classical
  induction hS using Finset.Nonempty.cons_induction with
  | singleton c => exact ⟨sub c, fun u => by simp⟩
  | cons c B _hcB hBne ih =>
    obtain ⟨tB, htB⟩ := ih
    refine ⟨.maxNode (sub c) tB, fun u => ?_⟩
    rw [Finset.sup'_cons hBne]
    simp only [evalExactLattice, htB u]

/-- **Pure-`ReLU` `LatticeTree` Realization of Glued Multi-Chart Cover (`ENS52b`):**
compiles any glued approximate chart family into a single zero-skip pure-`ReLU` `LatticeTree J_idx`
uniformly within `ε` of `f` on `K_set`. -/
theorem glued_tropical_reluLatticeTree_uniform_approx
    {E C_ch J_idx : Type*} [DecidableEq C_ch] [DecidableEq J_idx]
    (K_set : Set E) (Ω : C_ch → Set E)
    (C_set : Finset C_ch) (hne_C : C_set.Nonempty)
    (T : C_ch → Finset J_idx) (hne_T : ∀ c : C_ch, (T c).Nonempty)
    (ℓ : J_idx → E → ℝ) (f : E → ℝ) (ε : ℝ)
    (hcov : ∀ x ∈ K_set, ∃ c ∈ C_set, x ∈ Ω c)
    (hdom : ∀ c ∈ C_set, ∀ x ∈ Ω c, ∀ j ∈ T c, f x - ε ≤ ℓ j x)
    (hsep : ∀ x ∈ K_set, ∀ c ∈ C_set, ∃ j ∈ T c, ℓ j x ≤ f x + ε) :
    ∃ tree : LatticeTree J_idx, ∀ x ∈ K_set,
      |evalReLULatticeTree (fun j => ℓ j x) tree - f x| ≤ ε := by
  let sub : C_ch → LatticeTree J_idx := fun c => Classical.choose (exists_minTree_glued (T c) (hne_T c))
  have hsub : ∀ (c : C_ch) (u : J_idx → ℝ),
      evalExactLattice u (sub c) = (T c).inf' (hne_T c) u :=
    fun c => Classical.choose_spec (exists_minTree_glued (T c) (hne_T c))
  obtain ⟨maxTree, hmax⟩ := exists_maxOfTrees_glued C_set hne_C sub
  refine ⟨maxTree, fun x hx => ?_⟩
  rw [evalReLULatticeTree_eq_exactLattice, hmax]
  have hrew : (fun c => evalExactLattice (fun j => ℓ j x) (sub c)) =
      (fun c => (T c).inf' (hne_T c) (fun j => ℓ j x)) :=
    funext fun c => hsub c (fun j => ℓ j x)
  rw [hrew]
  exact glued_tropical_chart_cover_uniform_approx K_set Ω C_set hne_C T hne_T ℓ f ε
    hcov hdom hsep x hx

end GluedTropicalChartCover

end

end AlgebraicInference.Geometry.LowRankJacobianAndPathCoverGluing
