import Mathlib
import AlgebraicInference.Geometry.FullDepthVocabPullbackMargin

/-!
# Stratified Multi-Chart Čech Tube Descent (`O11`) & Curvature Folding-Crease Obstruction

Machine-checked (`0 sorry`, standard axioms `[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) lifting `FullDepthVocabPullbackMargin` (`ENS54`) from single tiny
`r₀ = 10⁻⁸` prompt balls to finite/indexed multi-chart Čech covers over curved semantic regions:

1. **Local Directional Charts & Overlap Frame-Transition Defect (`MC1`):**
   - `LocalDirectionalChart`: a directional affine tube centered at `c : E` of radius `r ≥ 0`
     with linear differential `M : E →L[ℝ] F`, output center `y : F`, and nonlinear/quantization
     slack `δ ≥ 0`.
   - `overlap_frame_defect_bound`: on any overlap point `x ∈ U_i ∩ U_j`, the affine frame
     transition defect `‖(y_i + M_i (x - c_i)) - (y_j + M_j (x - c_j))‖` is bounded by `δ_i + δ_j`.
   - `triple_overlap_cocycle_bound`: the 2-cocycle of frame transitions closes to exact `0`
     (`g_{ij}(x) + g_{jk}(x) + g_{ki}(x) = 0`) on every triple overlap.
2. **Multi-Chart Čech Winner & DPO Preference Descent (`MC2`, `MC3`):**
   - `multi_chart_cech_tube_descent_winner`: glues chartwise `full_vocab_quotient_pullback_strictWinner`
     certificates across any indexed cover `{U_i}` of a region `S ⊆ ⋃ i, U_i` into a global
     `IsStrictWinner` warranty on all of `S`.
   - `connected_cover_overlap_consistency_forces_global_winner`: on any overlap-connected cover
     graph, local overlap consistency (`(U_i ∩ U_j).Nonempty → win i = win j`) automatically forces
     all charts to share a single global winner (`H⁰` Čech descent).
   - `multi_chart_cech_tube_descent_dpo`: glues local DPO log-ratio preference margins across a
     multi-chart cover with zero overlap relaxation loss.
3. **Quadratic Curvature-Budget Tightening (`MC4`):**
   - `geodesic_chart_partition_curvature_tightening`: partitioning radius `R` into `N ≥ 1` equal
     sub-charts of radius `R / N` cuts quadratic Taylor curvature slack `(1/2) H (R / N)²` by exact
     factor `N²`.
4. **Converse — Curvature Folding-Crease `H¹` Obstruction (`MC5`):**
   - `folding_crease_h1_obstruction_converse`: when two overlapping charts on a connected real
     interval certify opposite winners for a continuous score contrast `g`, the intermediate value
     theorem forces an interior zero-margin crease `∃ x*, g x* = 0` obstructing global descent.
-/

set_option autoImplicit false

namespace AlgebraicInference.Geometry.MultiChartCechTubeDescent

open scoped BigOperators
open Finset Metric
open AlgebraicInference.Foundations.DecisionNerveCore
open AlgebraicInference.Foundations.MarginBallCore
open AlgebraicInference.Foundations.OverlapGraphAndSeparationWall
open AlgebraicInference.Geometry.FullDepthVocabPullbackMargin

noncomputable section

/-! ## Section 1: Local Directional Charts & Overlap Frame Transitions (`MC1`) -/

/-- A local directional affine-tube chart for a map `Φ_hat : E → F` on `closedBall center radius`. -/
structure LocalDirectionalChart (E F : Type*)
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    [NormedAddCommGroup F] [NormedSpace ℝ F] where
  center : E
  radius : ℝ
  outCenter : F
  diff : E →L[ℝ] F
  slack : ℝ
  radius_nonneg : 0 ≤ radius
  slack_nonneg : 0 ≤ slack

/-- Affine approximation assigned to input `x` by chart `C`. -/
def LocalDirectionalChart.affineEval {E F : Type*}
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    [NormedAddCommGroup F] [NormedSpace ℝ F]
    (C : LocalDirectionalChart E F) (x : E) : F :=
  C.outCenter + C.diff (x - C.center)

/-- Soundness predicate: `Φ_hat` lies within `C.slack` of `C.affineEval` on `closedBall`. -/
def LocalDirectionalChart.SoundFor {E F : Type*}
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    [NormedAddCommGroup F] [NormedSpace ℝ F]
    (C : LocalDirectionalChart E F) (Φ_hat : E → F) : Prop :=
  ∀ x ∈ Metric.closedBall C.center C.radius,
    ‖Φ_hat x - C.outCenter - C.diff (x - C.center)‖ ≤ C.slack

/-- Overlap frame-transition defect between charts `C_i` and `C_j` at point `x`. -/
def overlapFrameDefect {E F : Type*}
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    [NormedAddCommGroup F] [NormedSpace ℝ F]
    (C_i C_j : LocalDirectionalChart E F) (x : E) : F :=
  C_i.affineEval x - C_j.affineEval x

/-- **Overlap Frame-Transition Defect Bound (`MC1a`):**
on any overlap point `x ∈ U_i ∩ U_j`, two sound local charts agree up to `δ_i + δ_j`. -/
theorem overlap_frame_defect_bound {E F : Type*}
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    [NormedAddCommGroup F] [NormedSpace ℝ F]
    (Φ_hat : E → F) (C_i C_j : LocalDirectionalChart E F)
    (hi : C_i.SoundFor Φ_hat) (hj : C_j.SoundFor Φ_hat)
    {x : E} (hxi : x ∈ Metric.closedBall C_i.center C_i.radius)
    (hxj : x ∈ Metric.closedBall C_j.center C_j.radius) :
    ‖overlapFrameDefect C_i C_j x‖ ≤ C_i.slack + C_j.slack := by
  have h1 : ‖Φ_hat x - C_i.affineEval x‖ ≤ C_i.slack := by
    simpa only [LocalDirectionalChart.affineEval, sub_add_eq_sub_sub] using hi x hxi
  have h2 : ‖Φ_hat x - C_j.affineEval x‖ ≤ C_j.slack := by
    simpa only [LocalDirectionalChart.affineEval, sub_add_eq_sub_sub] using hj x hxj
  have hrew : overlapFrameDefect C_i C_j x =
      (Φ_hat x - C_j.affineEval x) - (Φ_hat x - C_i.affineEval x) := by
    unfold overlapFrameDefect; abel
  rw [hrew]
  calc ‖(Φ_hat x - C_j.affineEval x) - (Φ_hat x - C_i.affineEval x)‖
      ≤ ‖Φ_hat x - C_j.affineEval x‖ + ‖Φ_hat x - C_i.affineEval x‖ := norm_sub_le _ _
    _ ≤ C_j.slack + C_i.slack := add_le_add h2 h1
    _ = C_i.slack + C_j.slack := add_comm _ _

/-- **Exact Triple-Overlap Frame 2-Cocycle Identity (`MC1b`):**
frame transitions satisfy `g_{ij}(x) + g_{jk}(x) + g_{ki}(x) = 0` identically. -/
theorem triple_overlap_cocycle_zero {E F : Type*}
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    [NormedAddCommGroup F] [NormedSpace ℝ F]
    (C_i C_j C_k : LocalDirectionalChart E F) (x : E) :
    overlapFrameDefect C_i C_j x + overlapFrameDefect C_j C_k x +
      overlapFrameDefect C_k C_i x = 0 := by
  unfold overlapFrameDefect
  abel

/-! ## Section 2: Multi-Chart Čech Winner & DPO Preference Descent (`MC2`, `MC3`) -/

/-- **Multi-Chart Čech Tube Winner Descent (`MC2`):**
if a semantic region `S ⊆ ⋃ i, closedBall (C i).center (C i).radius` is covered by sound
directional charts each certifying `v_win` via `full_vocab_quotient_pullback_strictWinner`,
then `IsStrictWinner s_fl v_win x` holds across the entire union `S`. -/
theorem multi_chart_cech_tube_descent_winner
    {ι E F : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    [NormedAddCommGroup F] [InnerProductSpace ℝ F]
    {V : ℕ} (Φ_hat : E → F) (w_vocab : Fin V → F) (μ_shift : E → ℝ)
    (s_fl : Fin V → E → ℝ) (C : ι → LocalDirectionalChart E F)
    (S : Set E) (v_win : Fin V) (Δ_vocab : ℝ) (B_pull : ι → Fin V → ℝ)
    (hΔ : 0 ≤ Δ_vocab)
    (hcover : S ⊆ ⋃ i : ι, Metric.closedBall (C i).center (C i).radius)
    (hsound : ∀ i : ι, (C i).SoundFor Φ_hat)
    (hB : ∀ i : ι, ∀ v : Fin V, 0 ≤ B_pull i v)
    (hpull : ∀ i : ι, ∀ v : Fin V, v ≠ v_win → ∀ d : E,
      |inner ℝ (w_vocab v_win - w_vocab v) ((C i).diff d)| ≤ B_pull i v * ‖d‖)
    (hfl : ∀ i : ι, ∀ x ∈ Metric.closedBall (C i).center (C i).radius, ∀ v : Fin V,
      |s_fl v x - (inner ℝ (w_vocab v) (Φ_hat x) + μ_shift x)| ≤ Δ_vocab)
    (hmargin : ∀ i : ι, ∀ v : Fin V, v ≠ v_win →
      B_pull i v * (C i).radius + ‖w_vocab v_win - w_vocab v‖ * (C i).slack + 2 * Δ_vocab <
        inner ℝ (w_vocab v_win - w_vocab v) (C i).outCenter) :
    ∀ x ∈ S, IsStrictWinner s_fl v_win x := by
  intro x hx
  rcases Set.mem_iUnion.mp (hcover hx) with ⟨i, hxi⟩
  exact full_vocab_quotient_pullback_strictWinner Φ_hat w_vocab μ_shift s_fl
    (C i).diff (C i).center (C i).outCenter (C i).radius (C i).slack Δ_vocab
    v_win (B_pull i) (C i).radius_nonneg (C i).slack_nonneg hΔ
    (hB i) (hsound i) (hpull i) (hfl i) (hmargin i) x hxi

/-- Overlap-adjacency relation on an indexed cover `{U i}`. -/
def CoverOverlap {ι E : Type*} (U : ι → Set E) (i j : ι) : Prop :=
  (U i ∩ U j).Nonempty

/-- **Overlap-Connected `H⁰` Čech Descent (`MC2b`):**
local winner agreement on every nonempty chart overlap automatically forces a single global
winner across all charts of a connected cover nerve (`Relation.ReflTransGen (CoverOverlap U)`). -/
theorem connected_cover_overlap_consistency_forces_global_winner
    {ι E Y : Type*} (U : ι → Set E) (win : ι → Y)
    (hconn : ∀ i j : ι, Relation.ReflTransGen (CoverOverlap U) i j)
    (hlocal : ∀ i j : ι, CoverOverlap U i j → win i = win j) :
    ∀ i j : ι, win i = win j := by
  intro i j
  induction hconn i j with
  | refl => rfl
  | tail _ hstep ih => exact ih.trans (hlocal _ _ hstep)

/-- **Multi-Chart Čech DPO Preference Descent (`MC3`):**
glues strict local DPO log-ratio margins `β_dpo * (⟨w_pref - w_rej, y_i⟩ - B_i r_i - ‖Δw‖ δ_i - 2 Δ) > margin_ref`
across every chart of a cover `S ⊆ ⋃ i, U_i` into a global DPO preference warranty on `S`. -/
theorem multi_chart_cech_tube_descent_dpo
    {ι E F : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    [NormedAddCommGroup F] [InnerProductSpace ℝ F]
    (Φ_hat : E → F) (w_pref w_rej : F) (μ_shift : E → ℝ)
    (s_pref s_rej : E → ℝ) (C : ι → LocalDirectionalChart E F)
    (S : Set E) (Δ_vocab : ℝ) (B_pull : ι → ℝ) (τ_ref : E → ℝ)
    (hcover : S ⊆ ⋃ i : ι, Metric.closedBall (C i).center (C i).radius)
    (hsound : ∀ i : ι, (C i).SoundFor Φ_hat)
    (hB : ∀ i : ι, 0 ≤ B_pull i)
    (hpull : ∀ i : ι, ∀ d : E,
      |inner ℝ (w_pref - w_rej) ((C i).diff d)| ≤ B_pull i * ‖d‖)
    (hfl_pref : ∀ i : ι, ∀ x ∈ Metric.closedBall (C i).center (C i).radius,
      |s_pref x - (inner ℝ w_pref (Φ_hat x) + μ_shift x)| ≤ Δ_vocab)
    (hfl_rej : ∀ i : ι, ∀ x ∈ Metric.closedBall (C i).center (C i).radius,
      |s_rej x - (inner ℝ w_rej (Φ_hat x) + μ_shift x)| ≤ Δ_vocab)
    (hmargin : ∀ i : ι, ∀ x ∈ Metric.closedBall (C i).center (C i).radius,
      τ_ref x + B_pull i * (C i).radius + ‖w_pref - w_rej‖ * (C i).slack + 2 * Δ_vocab <
        inner ℝ (w_pref - w_rej) (C i).outCenter) :
    ∀ x ∈ S, τ_ref x < s_pref x - s_rej x := by
  intro x hx
  rcases Set.mem_iUnion.mp (hcover hx) with ⟨i, hxi⟩
  set d : E := x - (C i).center
  set e : F := Φ_hat x - (C i).outCenter - (C i).diff d
  set u : F := w_pref - w_rej
  have hd_le : ‖d‖ ≤ (C i).radius := by
    simpa only [Metric.mem_closedBall, dist_eq_norm, d] using hxi
  have he_le : ‖e‖ ≤ (C i).slack := hsound i x hxi
  have hphi : Φ_hat x = ((C i).outCenter + (C i).diff d) + e := by dsimp only [e]; abel
  have hdiff :
      (inner ℝ w_pref (Φ_hat x) + μ_shift x) - (inner ℝ w_rej (Φ_hat x) + μ_shift x) =
      inner ℝ u (C i).outCenter + inner ℝ u ((C i).diff d) + inner ℝ u e := by
    have hsub :
        (inner ℝ w_pref (Φ_hat x) + μ_shift x) - (inner ℝ w_rej (Φ_hat x) + μ_shift x) =
        inner ℝ u (Φ_hat x) := by
      dsimp only [u]; rw [inner_sub_left]; ring
    rw [hsub, hphi, inner_add_right, inner_add_right]
  have hp_bd : |inner ℝ u ((C i).diff d)| ≤ B_pull i * (C i).radius :=
    le_trans (hpull i d) (mul_le_mul_of_nonneg_left hd_le (hB i))
  have he_bd : |inner ℝ u e| ≤ ‖u‖ * (C i).slack :=
    le_trans (abs_real_inner_le_norm u e) (mul_le_mul_of_nonneg_left he_le (norm_nonneg u))
  have hp_lo := (abs_le.mp hp_bd).1
  have he_lo := (abs_le.mp he_bd).1
  have hfp := (abs_le.mp (hfl_pref i x hxi)).1
  have hfr := (abs_le.mp (hfl_rej i x hxi)).2
  have hmarg := hmargin i x hxi
  dsimp only [u] at hdiff hp_lo he_lo hmarg
  linarith

/-! ## Section 3: `O(N²)` Geodesic Curvature Tightening & Folding-Crease Converse (`MC4`, `MC5`) -/

/-- **Quadratic Geodesic Partition Tightening (`MC4`):**
partitioning a geodesic radius `R` into `N ≥ 1` equal sub-charts of radius `R / N` divides the
quadratic Taylor curvature slack `(1/2) H r²` by exact factor `N²`. -/
theorem geodesic_chart_partition_curvature_tightening
    (H R : ℝ) (N : ℕ) (hN : 0 < N) :
    (1 / 2 : ℝ) * H * (R / (N : ℝ)) ^ 2 = ((1 / 2 : ℝ) * H * R ^ 2) / ((N : ℝ) ^ 2) := by
  have hNr : (N : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.pos_iff_ne_zero.mp hN)
  field_simp [hNr]

/-- **Folding-Crease `H¹` Obstruction Converse (`MC5`):**
if a continuous logit contrast `g : ℝ → ℝ` takes strictly negative value at chart-0 center `a`
and strictly positive value at chart-1 center `b` (`a ≤ b`), then NO single constant winner can
descend across `[a, b]` because a mandatory zero-margin crease `∃ x* ∈ [a, b], g x* = 0` exists. -/
theorem folding_crease_h1_obstruction_converse
    (g : ℝ → ℝ) (a b : ℝ) (hab : a ≤ b)
    (hcont : ContinuousOn g (Set.Icc a b))
    (ha : g a < 0) (hb : 0 < g b) :
    (∃ x ∈ Set.Icc a b, g x = 0) ∧
    (¬ ∀ x ∈ Set.Icc a b, 0 < g x) ∧
    (¬ ∀ x ∈ Set.Icc a b, g x < 0) := by
  have h0 : (0 : ℝ) ∈ Set.Icc (g a) (g b) := ⟨ha.le, hb.le⟩
  have hmem := intermediate_value_Icc hab hcont h0
  refine ⟨hmem, ?_, ?_⟩
  · intro hall
    have := hall a ⟨le_rfl, hab⟩
    linarith
  · intro hall
    have := hall b ⟨hab, le_rfl⟩
    linarith

end

end AlgebraicInference.Geometry.MultiChartCechTubeDescent
