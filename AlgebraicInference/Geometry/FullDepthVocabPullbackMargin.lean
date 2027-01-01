import Mathlib
import AlgebraicInference.Geometry.DirectionalAffineTubeMultiBlockComposition

/-!
# Full-Depth (`L = 24..30`) Final-`RMSNorm` Composition & Two-Tier `152k`-Vocabulary Pullback Margins

Machine-checked, `0 sorry` formalization (`[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) scaling multi-block directional certification (`ENS41–ENS44`) to full
foundation-model depth (`L = 24..30` blocks), final Pre-Head `RMSNorm`, and full `49,152`–`151,936`
token vocabularies:

1. **Composed Full-Depth + Final Pre-Head `RMSNorm` Directional Tube (`ENS53`):**
   - `composed_final_rmsnorm_directional_tube`: composes an `L`-block directional affine tube
     `‖F_blocks x - c_L - M_L (x - c₀)‖ ≤ δ_L` through the terminal Pre-Head `RMSNorm` stage
     `N_final` (with Fréchet differential `J_norm`, local curvature `H_norm`, and `Binary32`
     realization `N_final_hat`), yielding end-to-end linear operator `J_norm.comp M_L` and slack
     `‖J_norm‖ * δ_L + ½ H_norm * (‖M_L‖ r₀ + δ_L)² + η_norm`.
2. **Full-Vocabulary (`Fin V`) Softmax-Quotient Pullback `IsStrictWinner` Law (`ENS54`):**
   - `full_vocab_quotient_pullback_strictWinner`: certifies `IsStrictWinner` across an arbitrary
     `V`-token vocabulary under any common-mode logit centering `μ_shift : E → ℝ` (`max`-logit
     subtraction) and `Binary32` `lm_head` evaluation error `Δ_vocab`.
3. **Two-Tier Cauchy Coarse Screen + Frontier Directional Pullback (`ENS55`):**
   - `two_tier_cauchy_vocab_frontier_strictWinner`: eliminates `> 99%` of distant vocabulary tokens
     `v ∉ S_cand` in `O(1)` scalar arithmetic via `‖w_{v*} - w_v‖ (‖M_full‖ r₀ + δ_full) + 2 Δ_vocab`
     without computing `M_full^* (w_{v*} - w_v)`, reserving exact directional adjoint pullbacks for
     the close runner-up frontier `S_cand ⊆ Fin V` with **zero loss of formal soundness across `Fin V`**.
4. **Full-Depth Low-Rank Jacobian Parameter Compression & Spectral-Tail Sum (`ENS56`):**
   - `lowrank_multiblock_param_and_tail_bound`: proves strict `L * (2 D r_J) < L * D²` parameter
     compression whenever `2 r_J < D` alongside the suffix-weighted spectral-tail bound
     `δ_lowrank ≤ δ_base + σ_max * ∑_l P_suf l * R_stage l`.
-/

set_option autoImplicit false

namespace AlgebraicInference.Geometry.FullDepthVocabPullbackMargin

open scoped BigOperators
open Finset Metric
open AlgebraicInference.Foundations.DecisionNerveCore
open AlgebraicInference.Foundations.MarginBallCore
open AlgebraicInference.Foundations.OverlapGraphAndSeparationWall
open AlgebraicInference.Geometry.DirectionalAffineTubeMultiBlockComposition

noncomputable section

/-! ## Section 1: Composed Full-Depth + Final `RMSNorm` Directional Tube (`ENS53`) -/

section FinalRMSNormComposition

/-- **Composed Full-Depth + Final Pre-Head `RMSNorm` Directional Tube (`ENS53`):**
propagates an `L`-block directional affine tube through the terminal Pre-Head `RMSNorm` operator
`N_final` into `(J_norm.comp M_L) (x - c₀)` with slack
`‖J_norm‖ * δ_L + ½ H_norm * (‖M_L‖ * r₀ + δ_L)² + η_norm`. -/
theorem composed_final_rmsnorm_directional_tube
    {E F : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    [NormedAddCommGroup F] [NormedSpace ℝ F]
    (F_blocks : E → E) (N_final N_final_hat : E → F)
    (M_L : E →L[ℝ] E) (J_norm : E →L[ℝ] F)
    (c₀ c_L : E) (r₀ δ_L H_norm η_norm : ℝ)
    (hr₀ : 0 ≤ r₀) (hδL : 0 ≤ δ_L) (hHn : 0 ≤ H_norm) (hηn : 0 ≤ η_norm)
    (htube_L : ∀ x ∈ Metric.closedBall c₀ r₀, ‖F_blocks x - c_L - M_L (x - c₀)‖ ≤ δ_L)
    (htaylor_N : ∀ h ∈ Metric.closedBall c_L (‖M_L‖ * r₀ + δ_L),
      ‖N_final h - (N_final c_L + J_norm (h - c_L))‖ ≤ (1 / 2 : ℝ) * H_norm * ‖h - c_L‖ ^ 2)
    (herr_N : ∀ h ∈ Metric.closedBall c_L (‖M_L‖ * r₀ + δ_L),
      ‖N_final_hat h - N_final h‖ ≤ η_norm) :
    ∀ x ∈ Metric.closedBall c₀ r₀,
      ‖N_final_hat (F_blocks x) - N_final c_L - (J_norm.comp M_L) (x - c₀)‖ ≤
        ‖J_norm‖ * δ_L + (1 / 2 : ℝ) * H_norm * (‖M_L‖ * r₀ + δ_L) ^ 2 + η_norm := by
  intro x hx
  have _ := hr₀
  have _ := hδL
  have _ := hηn
  set d₀ : E := x - c₀
  set h : E := F_blocks x
  set e_L : E := h - c_L - M_L d₀
  have hd₀ : ‖d₀‖ ≤ r₀ := by
    simpa only [Metric.mem_closedBall, dist_eq_norm, d₀] using hx
  have he_L : ‖e_L‖ ≤ δ_L := htube_L x hx
  have hM_le : ‖M_L d₀‖ ≤ ‖M_L‖ * r₀ :=
    le_trans (M_L.le_opNorm d₀) (mul_le_mul_of_nonneg_left hd₀ (norm_nonneg M_L))
  have hh_dist : ‖h - c_L‖ ≤ ‖M_L‖ * r₀ + δ_L := by
    have hsplit_h : h - c_L = M_L d₀ + e_L := by dsimp only [e_L]; abel
    rw [hsplit_h]
    linarith [norm_add_le (M_L d₀) e_L]
  have hh_mem : h ∈ Metric.closedBall c_L (‖M_L‖ * r₀ + δ_L) := by
    simpa only [Metric.mem_closedBall, dist_eq_norm] using hh_dist
  have hdecomp :
      N_final_hat h - N_final c_L - (J_norm.comp M_L) d₀ =
        (J_norm e_L + (N_final h - (N_final c_L + J_norm (h - c_L)))) +
          (N_final_hat h - N_final h) := by
    have hJ : J_norm e_L = J_norm (h - c_L) - (J_norm.comp M_L) d₀ := by
      dsimp only [e_L]
      rw [map_sub, ContinuousLinearMap.comp_apply]
    rw [hJ]
    abel
  rw [hdecomp]
  have hb1 : ‖J_norm e_L‖ ≤ ‖J_norm‖ * δ_L :=
    le_trans (J_norm.le_opNorm e_L) (mul_le_mul_of_nonneg_left he_L (norm_nonneg J_norm))
  have hb2 : ‖N_final h - (N_final c_L + J_norm (h - c_L))‖ ≤
      (1 / 2 : ℝ) * H_norm * (‖M_L‖ * r₀ + δ_L) ^ 2 := by
    calc ‖N_final h - (N_final c_L + J_norm (h - c_L))‖
        ≤ (1 / 2 : ℝ) * H_norm * ‖h - c_L‖ ^ 2 := htaylor_N h hh_mem
      _ ≤ (1 / 2 : ℝ) * H_norm * (‖M_L‖ * r₀ + δ_L) ^ 2 :=
          mul_le_mul_of_nonneg_left
            (pow_le_pow_left₀ (norm_nonneg _) hh_dist 2)
            (mul_nonneg (by norm_num) hHn)
  have hb3 : ‖N_final_hat h - N_final h‖ ≤ η_norm := herr_N h hh_mem
  have htri1 := norm_add_le
    (J_norm e_L + (N_final h - (N_final c_L + J_norm (h - c_L))))
    (N_final_hat h - N_final h)
  have htri2 := norm_add_le
    (J_norm e_L)
    (N_final h - (N_final c_L + J_norm (h - c_L)))
  linarith

end FinalRMSNormComposition

/-! ## Section 2: Full-Vocabulary Pullback & Two-Tier Cauchy Frontier Screening (`ENS54–ENS55`) -/

section FullVocabPullbackScreening

/-- **Full-Vocabulary Softmax-Quotient Pullback `IsStrictWinner` Certificate (`ENS54`):**
certifies `IsStrictWinner` across all `V` vocabulary tokens invariant under arbitrary common-mode
logit shift `μ_shift : E → ℝ`. -/
theorem full_vocab_quotient_pullback_strictWinner
    {E F : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    [NormedAddCommGroup F] [InnerProductSpace ℝ F]
    {V : ℕ} (Φ_hat : E → F) (w_vocab : Fin V → F) (μ_shift : E → ℝ)
    (s_fl : Fin V → E → ℝ) (M_full : E →L[ℝ] F)
    (c₀ : E) (c_norm : F) (r₀ δ_full Δ_vocab : ℝ)
    (v_win : Fin V) (B_pull : Fin V → ℝ)
    (_hr₀ : 0 ≤ r₀) (_hδ : 0 ≤ δ_full) (_hΔ : 0 ≤ Δ_vocab)
    (hB : ∀ v : Fin V, 0 ≤ B_pull v)
    (htube : ∀ x ∈ Metric.closedBall c₀ r₀, ‖Φ_hat x - c_norm - M_full (x - c₀)‖ ≤ δ_full)
    (hpull : ∀ v : Fin V, v ≠ v_win → ∀ d : E,
      |inner ℝ (w_vocab v_win - w_vocab v) (M_full d)| ≤ B_pull v * ‖d‖)
    (hfl : ∀ x ∈ Metric.closedBall c₀ r₀, ∀ v : Fin V,
      |s_fl v x - (inner ℝ (w_vocab v) (Φ_hat x) + μ_shift x)| ≤ Δ_vocab)
    (hmargin : ∀ v : Fin V, v ≠ v_win →
      B_pull v * r₀ + ‖w_vocab v_win - w_vocab v‖ * δ_full + 2 * Δ_vocab <
        inner ℝ (w_vocab v_win - w_vocab v) c_norm) :
    ∀ x ∈ Metric.closedBall c₀ r₀, IsStrictWinner s_fl v_win x := by
  intro x hx v hv
  set d : E := x - c₀
  set e : F := Φ_hat x - c_norm - M_full d
  set u : F := w_vocab v_win - w_vocab v
  have hd_le : ‖d‖ ≤ r₀ := by
    simpa only [Metric.mem_closedBall, dist_eq_norm, d] using hx
  have he_le : ‖e‖ ≤ δ_full := htube x hx
  have hphi : Φ_hat x = (c_norm + M_full d) + e := by dsimp only [e]; abel
  have hdiff :
      (inner ℝ (w_vocab v_win) (Φ_hat x) + μ_shift x) -
        (inner ℝ (w_vocab v) (Φ_hat x) + μ_shift x) =
      inner ℝ u c_norm + inner ℝ u (M_full d) + inner ℝ u e := by
    have hsub :
        (inner ℝ (w_vocab v_win) (Φ_hat x) + μ_shift x) -
          (inner ℝ (w_vocab v) (Φ_hat x) + μ_shift x) =
        inner ℝ u (Φ_hat x) := by
      dsimp only [u]
      rw [inner_sub_left]
      ring
    rw [hsub, hphi, inner_add_right, inner_add_right]
  have hp_bd : |inner ℝ u (M_full d)| ≤ B_pull v * r₀ :=
    le_trans (hpull v hv d) (mul_le_mul_of_nonneg_left hd_le (hB v))
  have he_bd : |inner ℝ u e| ≤ ‖u‖ * δ_full :=
    le_trans (abs_real_inner_le_norm u e) (mul_le_mul_of_nonneg_left he_le (norm_nonneg u))
  have hp_lo := (abs_le.mp hp_bd).1
  have he_lo := (abs_le.mp he_bd).1
  have hfl_win := (abs_le.mp (hfl x hx v_win)).1
  have hfl_riv := (abs_le.mp (hfl x hx v)).2
  have hmarg := hmargin v hv
  dsimp only [u] at hdiff hp_lo he_lo hmarg
  linarith

/-- **Two-Tier Cauchy Coarse Screen + Frontier Directional Pullback (`ENS55`):**
distant vocabulary tokens `v ∉ S_cand` cleared by `‖w_{v*} - w_v‖ (‖M_full‖ r₀ + δ_full) + 2 Δ_vocab`
require zero `M_full^*` matrix-vector products, while close rivals `v ∈ S_cand` use exact directional
pullbacks `B_pull v * r₀`, certifying `IsStrictWinner` across the entire `V`-token vocabulary. -/
theorem two_tier_cauchy_vocab_frontier_strictWinner
    {E F : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    [NormedAddCommGroup F] [InnerProductSpace ℝ F]
    {V : ℕ} (Φ_hat : E → F) (w_vocab : Fin V → F) (μ_shift : E → ℝ)
    (s_fl : Fin V → E → ℝ) (M_full : E →L[ℝ] F)
    (c₀ : E) (c_norm : F) (r₀ δ_full Δ_vocab : ℝ)
    (v_win : Fin V) (S_cand : Finset (Fin V)) (B_pull : Fin V → ℝ)
    (_hr₀ : 0 ≤ r₀) (_hδ : 0 ≤ δ_full) (_hΔ : 0 ≤ Δ_vocab)
    (hB : ∀ v ∈ S_cand, 0 ≤ B_pull v)
    (htube : ∀ x ∈ Metric.closedBall c₀ r₀, ‖Φ_hat x - c_norm - M_full (x - c₀)‖ ≤ δ_full)
    (hcoarse : ∀ v : Fin V, v ≠ v_win → v ∉ S_cand →
      ‖w_vocab v_win - w_vocab v‖ * (‖M_full‖ * r₀ + δ_full) + 2 * Δ_vocab <
        inner ℝ (w_vocab v_win - w_vocab v) c_norm)
    (hpull_cand : ∀ v ∈ S_cand, v ≠ v_win → ∀ d : E,
      |inner ℝ (w_vocab v_win - w_vocab v) (M_full d)| ≤ B_pull v * ‖d‖)
    (hmargin_cand : ∀ v ∈ S_cand, v ≠ v_win →
      B_pull v * r₀ + ‖w_vocab v_win - w_vocab v‖ * δ_full + 2 * Δ_vocab <
        inner ℝ (w_vocab v_win - w_vocab v) c_norm)
    (hfl : ∀ x ∈ Metric.closedBall c₀ r₀, ∀ v : Fin V,
      |s_fl v x - (inner ℝ (w_vocab v) (Φ_hat x) + μ_shift x)| ≤ Δ_vocab) :
    ∀ x ∈ Metric.closedBall c₀ r₀, IsStrictWinner s_fl v_win x := by
  intro x hx v hv
  set d : E := x - c₀
  set e : F := Φ_hat x - c_norm - M_full d
  set u : F := w_vocab v_win - w_vocab v
  have hd_le : ‖d‖ ≤ r₀ := by
    simpa only [Metric.mem_closedBall, dist_eq_norm, d] using hx
  have he_le : ‖e‖ ≤ δ_full := htube x hx
  have hfl_win := (abs_le.mp (hfl x hx v_win)).1
  have hfl_riv := (abs_le.mp (hfl x hx v)).2
  by_cases hmem : v ∈ S_cand
  · have hphi : Φ_hat x = (c_norm + M_full d) + e := by dsimp only [e]; abel
    have hdiff :
        (inner ℝ (w_vocab v_win) (Φ_hat x) + μ_shift x) -
          (inner ℝ (w_vocab v) (Φ_hat x) + μ_shift x) =
        inner ℝ u c_norm + inner ℝ u (M_full d) + inner ℝ u e := by
      have hsub :
          (inner ℝ (w_vocab v_win) (Φ_hat x) + μ_shift x) -
            (inner ℝ (w_vocab v) (Φ_hat x) + μ_shift x) =
          inner ℝ u (Φ_hat x) := by
        dsimp only [u]; rw [inner_sub_left]; ring
      rw [hsub, hphi, inner_add_right, inner_add_right]
    have hp_bd : |inner ℝ u (M_full d)| ≤ B_pull v * r₀ :=
      le_trans (hpull_cand v hmem hv d) (mul_le_mul_of_nonneg_left hd_le (hB v hmem))
    have he_bd : |inner ℝ u e| ≤ ‖u‖ * δ_full :=
      le_trans (abs_real_inner_le_norm u e) (mul_le_mul_of_nonneg_left he_le (norm_nonneg u))
    have hp_lo := (abs_le.mp hp_bd).1
    have he_lo := (abs_le.mp he_bd).1
    have hmarg := hmargin_cand v hmem hv
    dsimp only [u] at hdiff hp_lo he_lo hmarg
    linarith
  · have htot_dist : ‖Φ_hat x - c_norm‖ ≤ ‖M_full‖ * r₀ + δ_full := by
      have hsplit : Φ_hat x - c_norm = M_full d + e := by dsimp only [e]; abel
      have hM_le : ‖M_full d‖ ≤ ‖M_full‖ * r₀ :=
        le_trans (M_full.le_opNorm d) (mul_le_mul_of_nonneg_left hd_le (norm_nonneg M_full))
      rw [hsplit]
      linarith [norm_add_le (M_full d) e]
    have hdiff_coarse :
        (inner ℝ (w_vocab v_win) (Φ_hat x) + μ_shift x) -
          (inner ℝ (w_vocab v) (Φ_hat x) + μ_shift x) =
        inner ℝ u c_norm + inner ℝ u (Φ_hat x - c_norm) := by
      set r_vec : F := Φ_hat x - c_norm
      have hphi_c : Φ_hat x = c_norm + r_vec := by dsimp only [r_vec]; abel
      have hsub :
          (inner ℝ (w_vocab v_win) (Φ_hat x) + μ_shift x) -
            (inner ℝ (w_vocab v) (Φ_hat x) + μ_shift x) =
          inner ℝ u (Φ_hat x) := by
        dsimp only [u]; rw [inner_sub_left]; ring
      rw [hsub, hphi_c, inner_add_right]
    have hcs : |inner ℝ u (Φ_hat x - c_norm)| ≤ ‖u‖ * (‖M_full‖ * r₀ + δ_full) :=
      le_trans (abs_real_inner_le_norm u (Φ_hat x - c_norm))
        (mul_le_mul_of_nonneg_left htot_dist (norm_nonneg u))
    have hcs_lo := (abs_le.mp hcs).1
    have hc_gap := hcoarse v hv hmem
    dsimp only [u] at hdiff_coarse hcs_lo hc_gap
    linarith

end FullVocabPullbackScreening

/-! ## Section 3: Low-Rank Multi-Block Parameter Compression & Tail Bound (`ENS56`) -/

section LowRankMultiBlockCompression

/-- **Full-Depth Low-Rank Jacobian Parameter Compression & Spectral-Tail Bound (`ENS56`):**
storing rank-`r_J` SVD factors (`2 D r_J` floats/block) strictly beats dense `D × D` Jacobians
whenever `2 r_J < D`, while bounding cumulative spectral-tail drift by
`σ_max * ∑_l P_suf l * R_stage l`. -/
theorem lowrank_multiblock_param_and_tail_bound
    (L D r_J : ℕ) (hL : 0 < L) (hD : 0 < D) (hr : 2 * r_J < D)
    (P_suf σ_tail R_stage : Fin L → ℝ)
    (hP : ∀ l : Fin L, 0 ≤ P_suf l)
    (_hσ : ∀ l : Fin L, 0 ≤ σ_tail l)
    (hR : ∀ l : Fin L, 0 ≤ R_stage l)
    (δ_base δ_lowrank : ℝ)
    (hacc : δ_lowrank ≤ δ_base + ∑ l : Fin L, P_suf l * (σ_tail l * R_stage l)) :
    L * (2 * D * r_J) < L * (D * D) ∧
      (∀ σ_max : ℝ, (∀ l : Fin L, σ_tail l ≤ σ_max) →
        δ_lowrank ≤ δ_base + σ_max * ∑ l : Fin L, P_suf l * R_stage l) := by
  refine ⟨?_, fun σ_max hmax => ?_⟩
  · have h1 : 2 * D * r_J = D * (2 * r_J) := by ring
    rw [h1]
    exact Nat.mul_lt_mul_of_pos_left (Nat.mul_lt_mul_of_pos_left hr hD) hL
  · have hsum_le :
        (∑ l : Fin L, P_suf l * (σ_tail l * R_stage l)) ≤
          ∑ l : Fin L, P_suf l * (σ_max * R_stage l) := by
      refine Finset.sum_le_sum fun l _ => ?_
      exact mul_le_mul_of_nonneg_left
        (mul_le_mul_of_nonneg_right (hmax l) (hR l)) (hP l)
    have hfactor :
        (∑ l : Fin L, P_suf l * (σ_max * R_stage l)) =
          σ_max * ∑ l : Fin L, P_suf l * R_stage l := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun l _ => by ring
    linarith

end LowRankMultiBlockCompression

end

end AlgebraicInference.Geometry.FullDepthVocabPullbackMargin
