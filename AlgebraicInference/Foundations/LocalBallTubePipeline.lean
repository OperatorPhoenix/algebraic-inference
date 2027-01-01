import Mathlib
import AlgebraicInference.Foundations.MarginBallCore
import AlgebraicInference.Foundations.OverlapGraphAndSeparationWall

/-!
# Local Ball-Tube Pipeline & Multi-Stage Strict-Winner Cover Core

Pure Mathlib + MarginBallCore foundation leaf extracted for `AlgebraicInference`.
-/

namespace AlgebraicInference.Foundations.LocalBallTubePipeline

open scoped BigOperators
open Finset
open AlgebraicInference.Foundations.MarginBallCore
open AlgebraicInference.Foundations.OverlapGraphAndSeparationWall

noncomputable section

section LocalBallTubePipeline

/-- Sequential evaluation of a `K`-stage pipeline `g : Fin K → (E → E)` from input `x₀`. -/
def stageChainEval {E : Type*} : ∀ {K : ℕ}, (Fin K → (E → E)) → E → E
  | 0, _, x₀ => x₀
  | K + 1, g, x₀ =>
      g (Fin.last K) (stageChainEval (fun i : Fin K => g i.castSucc) x₀)

private lemma tube_radius_nonneg :
    ∀ {K : ℕ} (R : Fin (K + 1) → ℝ) (L η : Fin K → ℝ),
      0 ≤ R 0 →
      (∀ k : Fin K, 0 ≤ L k) →
      (∀ k : Fin K, 0 ≤ η k) →
      (∀ k : Fin K, R k.succ = L k * R k.castSucc + η k) →
      ∀ j : Fin (K + 1), 0 ≤ R j
  | 0, R, _, _, hR0, _, _, _, j => by
      have hj : j = 0 := Fin.ext (by omega)
      rwa [hj]
  | K + 1, R, L, η, hR0, hL, hη, hR_step, j => by
      refine Fin.lastCases ?_ (fun i => ?_) j
      · have hprev := tube_radius_nonneg
          (fun i : Fin (K + 1) => R i.castSucc)
          (fun i : Fin K => L i.castSucc)
          (fun i : Fin K => η i.castSucc)
          hR0 (fun i => hL i.castSucc) (fun i => hη i.castSucc)
          (fun i => by
            have hs := hR_step i.castSucc
            simpa only [Fin.succ_castSucc] using hs)
          (Fin.last K)
        have hlast : Fin.last (K + 1) = (Fin.last K).succ := (Fin.succ_last K).symm
        rw [hlast, hR_step (Fin.last K)]
        exact add_nonneg (mul_nonneg (hL (Fin.last K)) hprev) (hη (Fin.last K))
      · exact tube_radius_nonneg
          (fun m : Fin (K + 1) => R m.castSucc)
          (fun m : Fin K => L m.castSucc)
          (fun m : Fin K => η m.castSucc)
          hR0 (fun m => hL m.castSucc) (fun m => hη m.castSucc)
          (fun m => by
            have hs := hR_step m.castSucc
            simpa only [Fin.succ_castSucc] using hs)
          i

/-- **Forwarded Ball-Tube Containment for the Ideal Datasheet Pipeline (`ENS17a`):**
every stage output `stageChainEval g x₀` stays inside `closedBall (c_K) (R_K)`. -/
theorem stageChainEval_ideal_mem_tube {E : Type*} [NormedAddCommGroup E] :
    ∀ {K : ℕ} (g : Fin K → E → E) (c : Fin (K + 1) → E) (R : Fin (K + 1) → ℝ)
      (L η : Fin K → ℝ),
      0 ≤ R 0 →
      (∀ k : Fin K, 0 ≤ L k) →
      (∀ k : Fin K, 0 ≤ η k) →
      (∀ k : Fin K, c k.succ = g k (c k.castSucc)) →
      (∀ k : Fin K, R k.succ = L k * R k.castSucc + η k) →
      (∀ k : Fin K, ∀ x y : E,
        x ∈ Metric.closedBall (c k.castSucc) (R k.castSucc) →
        y ∈ Metric.closedBall (c k.castSucc) (R k.castSucc) →
        ‖g k x - g k y‖ ≤ L k * ‖x - y‖) →
      ∀ {x₀ : E}, x₀ ∈ Metric.closedBall (c 0) (R 0) →
        stageChainEval g x₀ ∈ Metric.closedBall (c (Fin.last K)) (R (Fin.last K))
  | 0, _, _, _, _, _, _, _, _, _, _, _, _, hx₀ => hx₀
  | K + 1, g, c, R, L, η, hR0, hL, hη, hc_step, hR_step, hLip, x₀, hx₀ => by
      let g' : Fin K → E → E := fun i => g i.castSucc
      let c' : Fin (K + 1) → E := fun i => c i.castSucc
      let R' : Fin (K + 1) → ℝ := fun i => R i.castSucc
      let L' : Fin K → ℝ := fun i => L i.castSucc
      let η' : Fin K → ℝ := fun i => η i.castSucc
      have hc' : ∀ i : Fin K, c' i.succ = g' i (c' i.castSucc) := fun i => by
        dsimp only [c', g']
        rw [Fin.castSucc_succ]
        exact hc_step i.castSucc
      have hR' : ∀ i : Fin K, R' i.succ = L' i * R' i.castSucc + η' i := fun i => by
        dsimp only [R', L', η']
        rw [Fin.castSucc_succ]
        exact hR_step i.castSucc
      have hLip' : ∀ i : Fin K, ∀ x y : E,
          x ∈ Metric.closedBall (c' i.castSucc) (R' i.castSucc) →
          y ∈ Metric.closedBall (c' i.castSucc) (R' i.castSucc) →
          ‖g' i x - g' i y‖ ≤ L' i * ‖x - y‖ :=
        fun i x y hx hy => hLip i.castSucc x y hx hy
      have hz_mem : stageChainEval g' x₀ ∈
          Metric.closedBall (c (Fin.last K).castSucc) (R (Fin.last K).castSucc) :=
        stageChainEval_ideal_mem_tube g' c' R' L' η' hR0
          (fun i => hL i.castSucc) (fun i => hη i.castSucc) hc' hR' hLip' hx₀
      have hRK_nn : 0 ≤ R (Fin.last K).castSucc :=
        tube_radius_nonneg R L η hR0 hL hη hR_step (Fin.last K).castSucc
      have hc_mem : c (Fin.last K).castSucc ∈
          Metric.closedBall (c (Fin.last K).castSucc) (R (Fin.last K).castSucc) :=
        Metric.mem_closedBall_self hRK_nn
      rw [Metric.mem_closedBall, dist_eq_norm] at hz_mem ⊢
      have hlast_c : c (Fin.last (K + 1)) = g (Fin.last K) (c (Fin.last K).castSucc) := by
        rw [← Fin.succ_last K]
        exact hc_step (Fin.last K)
      have hlast_R : R (Fin.last (K + 1)) =
          L (Fin.last K) * R (Fin.last K).castSucc + η (Fin.last K) := by
        rw [← Fin.succ_last K]
        exact hR_step (Fin.last K)
      rw [stageChainEval, hlast_c, hlast_R]
      have hstep := hLip (Fin.last K) (stageChainEval g' x₀) (c (Fin.last K).castSucc)
        (by rwa [Metric.mem_closedBall, dist_eq_norm]) hc_mem
      have hmul := mul_le_mul_of_nonneg_left hz_mem (hL (Fin.last K))
      linarith [hη (Fin.last K)]

/-- **Forwarded Ball-Tube Containment for the Compiled `Binary32` Pipeline (`ENS17b`):**
every perturbed output `stageChainEval g_hat x₀` also remains inside `closedBall (c_K) (R_K)`. -/
theorem stageChainEval_pert_mem_tube {E : Type*} [NormedAddCommGroup E] :
    ∀ {K : ℕ} (g g_hat : Fin K → E → E) (c : Fin (K + 1) → E) (R : Fin (K + 1) → ℝ)
      (L η : Fin K → ℝ),
      0 ≤ R 0 →
      (∀ k : Fin K, 0 ≤ L k) →
      (∀ k : Fin K, 0 ≤ η k) →
      (∀ k : Fin K, c k.succ = g k (c k.castSucc)) →
      (∀ k : Fin K, R k.succ = L k * R k.castSucc + η k) →
      (∀ k : Fin K, ∀ x y : E,
        x ∈ Metric.closedBall (c k.castSucc) (R k.castSucc) →
        y ∈ Metric.closedBall (c k.castSucc) (R k.castSucc) →
        ‖g k x - g k y‖ ≤ L k * ‖x - y‖) →
      (∀ k : Fin K, ∀ x ∈ Metric.closedBall (c k.castSucc) (R k.castSucc),
        ‖g_hat k x - g k x‖ ≤ η k) →
      ∀ {x₀ : E}, x₀ ∈ Metric.closedBall (c 0) (R 0) →
        stageChainEval g_hat x₀ ∈ Metric.closedBall (c (Fin.last K)) (R (Fin.last K))
  | 0, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hx₀ => hx₀
  | K + 1, g, g_hat, c, R, L, η, hR0, hL, hη, hc_step, hR_step, hLip, herr, x₀, hx₀ => by
      let g' : Fin K → E → E := fun i => g i.castSucc
      let gh' : Fin K → E → E := fun i => g_hat i.castSucc
      let c' : Fin (K + 1) → E := fun i => c i.castSucc
      let R' : Fin (K + 1) → ℝ := fun i => R i.castSucc
      let L' : Fin K → ℝ := fun i => L i.castSucc
      let η' : Fin K → ℝ := fun i => η i.castSucc
      have hc' : ∀ i : Fin K, c' i.succ = g' i (c' i.castSucc) := fun i => by
        dsimp only [c', g']
        rw [Fin.castSucc_succ]
        exact hc_step i.castSucc
      have hR' : ∀ i : Fin K, R' i.succ = L' i * R' i.castSucc + η' i := fun i => by
        dsimp only [R', L', η']
        rw [Fin.castSucc_succ]
        exact hR_step i.castSucc
      have hzh_mem : stageChainEval gh' x₀ ∈
          Metric.closedBall (c (Fin.last K).castSucc) (R (Fin.last K).castSucc) :=
        stageChainEval_pert_mem_tube g' gh' c' R' L' η' hR0
          (fun i => hL i.castSucc) (fun i => hη i.castSucc) hc' hR'
          (fun i x y hx hy => hLip i.castSucc x y hx hy)
          (fun i x hx => herr i.castSucc x hx) hx₀
      have hRK_nn : 0 ≤ R (Fin.last K).castSucc :=
        tube_radius_nonneg R L η hR0 hL hη hR_step (Fin.last K).castSucc
      have hc_mem : c (Fin.last K).castSucc ∈
          Metric.closedBall (c (Fin.last K).castSucc) (R (Fin.last K).castSucc) :=
        Metric.mem_closedBall_self hRK_nn
      have hlast_c : c (Fin.last (K + 1)) = g (Fin.last K) (c (Fin.last K).castSucc) := by
        rw [← Fin.succ_last K]
        exact hc_step (Fin.last K)
      have hlast_R : R (Fin.last (K + 1)) =
          L (Fin.last K) * R (Fin.last K).castSucc + η (Fin.last K) := by
        rw [← Fin.succ_last K]
        exact hR_step (Fin.last K)
      rw [Metric.mem_closedBall, dist_eq_norm, stageChainEval, hlast_c, hlast_R]
      have htri : ‖g_hat (Fin.last K) (stageChainEval gh' x₀) -
            g (Fin.last K) (c (Fin.last K).castSucc)‖ ≤
          ‖g_hat (Fin.last K) (stageChainEval gh' x₀) -
            g (Fin.last K) (stageChainEval gh' x₀)‖ +
          ‖g (Fin.last K) (stageChainEval gh' x₀) -
            g (Fin.last K) (c (Fin.last K).castSucc)‖ := by
        simpa only [sub_add_sub_cancel] using
          norm_add_le
            (g_hat (Fin.last K) (stageChainEval gh' x₀) - g (Fin.last K) (stageChainEval gh' x₀))
            (g (Fin.last K) (stageChainEval gh' x₀) - g (Fin.last K) (c (Fin.last K).castSucc))
      have he := herr (Fin.last K) (stageChainEval gh' x₀) hzh_mem
      have hl := hLip (Fin.last K) (stageChainEval gh' x₀) (c (Fin.last K).castSucc) hzh_mem hc_mem
      rw [Metric.mem_closedBall, dist_eq_norm] at hzh_mem
      have hmul := mul_le_mul_of_nonneg_left hzh_mem (hL (Fin.last K))
      linarith

/-- **Local Ball-Tube Heterogeneous Suffix Drift Telescope (`ENS17c`):**
bounds `‖stageChainEval g_hat x₀ - stageChainEval g x₀‖` using purely ball-local Lipschitz and
discrepancy bounds along the forwarded tube `(c_k, R_k)`. -/
theorem stageChainEval_local_tube_drift_bound {E : Type*} [NormedAddCommGroup E] :
    ∀ {K : ℕ} (g g_hat : Fin K → E → E) (c : Fin (K + 1) → E) (R : Fin (K + 1) → ℝ)
      (L η : Fin K → ℝ),
      0 ≤ R 0 →
      (∀ k : Fin K, 0 ≤ L k) →
      (∀ k : Fin K, 0 ≤ η k) →
      (∀ k : Fin K, c k.succ = g k (c k.castSucc)) →
      (∀ k : Fin K, R k.succ = L k * R k.castSucc + η k) →
      (∀ k : Fin K, ∀ x y : E,
        x ∈ Metric.closedBall (c k.castSucc) (R k.castSucc) →
        y ∈ Metric.closedBall (c k.castSucc) (R k.castSucc) →
        ‖g k x - g k y‖ ≤ L k * ‖x - y‖) →
      (∀ k : Fin K, ∀ x ∈ Metric.closedBall (c k.castSucc) (R k.castSucc),
        ‖g_hat k x - g k x‖ ≤ η k) →
      ∀ {x₀ : E}, x₀ ∈ Metric.closedBall (c 0) (R 0) →
        ‖stageChainEval g_hat x₀ - stageChainEval g x₀‖ ≤
          ∑ k : Fin K, η k * (∏ j ∈ Finset.univ.filter (fun j : Fin K => k < j), L j)
  | 0, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _ => by simp [stageChainEval]
  | K + 1, g, g_hat, c, R, L, η, hR0, hL, hη, hc_step, hR_step, hLip, herr, x₀, hx₀ => by
      let g' : Fin K → E → E := fun i => g i.castSucc
      let gh' : Fin K → E → E := fun i => g_hat i.castSucc
      let c' : Fin (K + 1) → E := fun i => c i.castSucc
      let R' : Fin (K + 1) → ℝ := fun i => R i.castSucc
      let L' : Fin K → ℝ := fun i => L i.castSucc
      let η' : Fin K → ℝ := fun i => η i.castSucc
      have hc' : ∀ i : Fin K, c' i.succ = g' i (c' i.castSucc) := fun i => by
        dsimp only [c', g']
        rw [Fin.castSucc_succ]
        exact hc_step i.castSucc
      have hR' : ∀ i : Fin K, R' i.succ = L' i * R' i.castSucc + η' i := fun i => by
        dsimp only [R', L', η']
        rw [Fin.castSucc_succ]
        exact hR_step i.castSucc
      have hz_mem : stageChainEval g' x₀ ∈
          Metric.closedBall (c (Fin.last K).castSucc) (R (Fin.last K).castSucc) :=
        stageChainEval_ideal_mem_tube g' c' R' L' η' hR0
          (fun i => hL i.castSucc) (fun i => hη i.castSucc) hc' hR'
          (fun i x y hx hy => hLip i.castSucc x y hx hy) hx₀
      have hzh_mem : stageChainEval gh' x₀ ∈
          Metric.closedBall (c (Fin.last K).castSucc) (R (Fin.last K).castSucc) :=
        stageChainEval_pert_mem_tube g' gh' c' R' L' η' hR0
          (fun i => hL i.castSucc) (fun i => hη i.castSucc) hc' hR'
          (fun i x y hx hy => hLip i.castSucc x y hx hy)
          (fun i x hx => herr i.castSucc x hx) hx₀
      have ih := stageChainEval_local_tube_drift_bound g' gh' c' R' L' η' hR0
        (fun i => hL i.castSucc) (fun i => hη i.castSucc) hc' hR'
        (fun i x y hx hy => hLip i.castSucc x y hx hy)
        (fun i x hx => herr i.castSucc x hx) hx₀
      have hstep : ‖stageChainEval g_hat x₀ - stageChainEval g x₀‖ ≤
          L (Fin.last K) * ‖stageChainEval gh' x₀ - stageChainEval g' x₀‖ + η (Fin.last K) := by
        rw [stageChainEval, stageChainEval]
        have htri : ‖g_hat (Fin.last K) (stageChainEval gh' x₀) -
              g (Fin.last K) (stageChainEval g' x₀)‖ ≤
            ‖g_hat (Fin.last K) (stageChainEval gh' x₀) -
              g (Fin.last K) (stageChainEval gh' x₀)‖ +
            ‖g (Fin.last K) (stageChainEval gh' x₀) -
              g (Fin.last K) (stageChainEval g' x₀)‖ := by
          simpa only [sub_add_sub_cancel] using
            norm_add_le
              (g_hat (Fin.last K) (stageChainEval gh' x₀) - g (Fin.last K) (stageChainEval gh' x₀))
              (g (Fin.last K) (stageChainEval gh' x₀) - g (Fin.last K) (stageChainEval g' x₀))
        linarith [herr (Fin.last K) (stageChainEval gh' x₀) hzh_mem,
          hLip (Fin.last K) (stageChainEval gh' x₀) (stageChainEval g' x₀) hzh_mem hz_mem]
      have hmul := mul_le_mul_of_nonneg_left ih (hL (Fin.last K))
      have hsum_eq :
          (∑ k : Fin (K + 1),
              η k * (∏ j ∈ Finset.univ.filter (fun j : Fin (K + 1) => k < j), L j)) =
            L (Fin.last K) *
              (∑ i : Fin K,
                η i.castSucc *
                  (∏ j ∈ Finset.univ.filter (fun j : Fin K => i < j), L j.castSucc)) +
              η (Fin.last K) := by
        rw [Fin.sum_univ_castSucc,
          show Finset.univ.filter (fun j : Fin (K + 1) => Fin.last K < j) = ∅ by
            ext j; simp [not_lt.mpr (Fin.le_last j)],
          Finset.prod_empty, mul_one, Finset.mul_sum]
        congr 1
        refine Finset.sum_congr rfl fun i _ => ?_
        have hfilt : Finset.univ.filter (fun j : Fin (K + 1) => i.castSucc < j) =
            insert (Fin.last K)
              ((Finset.univ.filter (fun j : Fin K => i < j)).map Fin.castSuccEmb) := by
          ext j
          refine Fin.lastCases ?_ (fun m => ?_) j
          · simp [Fin.castSucc_lt_last]
          · simp [Fin.castSucc_ne_last]
        rw [hfilt, Finset.prod_insert (by simp [Fin.castSucc_ne_last]), Finset.prod_map]
        simp only [Fin.castSuccEmb_apply]
        ring
      rw [hsum_eq]
      linarith

end LocalBallTubePipeline

/-- **Global `BallCover` RDT Preservation for `Binary32.project` + Tree-Rounded Classifiers:**
wiring `b32_quantized_tree_dot_error_envelope` into `multiclass_score_perturbation_stability`
certifies `IsStrictWinner s_fl (C.label i) x` across every ball `i ∈ S` whenever the per-class
quantization + tree-rounding envelope clears `coverStabilityRadius / 2`. -/
theorem b32_quantized_tree_cover_strictWinner
    {E Y I : Type*} [NormedAddCommGroup E] [Fintype Y] [DecidableEq Y]
    {s_ideal s_fl : Y → E → ℝ} {C : BallCover E Y I} {S : Finset I} (hS : S.Nonempty)
    (hy : ∀ y : Y, (Finset.univ.erase y).Nonempty)
    {L_s ε_fl : ℝ} (hL : 0 ≤ L_s)
    (hLip : ∀ c : Y, ∀ x₁ x₂ : E, |s_ideal c x₁ - s_ideal c x₂| ≤ L_s * ‖x₁ - x₂‖)
    (herr : ∀ i ∈ S, ∀ x ∈ Metric.closedBall (C.center i) (C.radius i), ∀ c : Y,
      |s_fl c x - s_ideal c x| ≤ ε_fl)
    (hbudget : ε_fl <
      coverStabilityRadius (fun j => winnerMargin s_ideal (C.label j) (hy (C.label j)))
        (2 * L_s) C S hS / 2) :
    ∀ i ∈ S, ∀ x ∈ Metric.closedBall (C.center i) (C.radius i),
      IsStrictWinner s_fl (C.label i) x :=
  multiclass_score_perturbation_stability hS hy hL hLip
    (fun i hi x hx c => lt_of_le_of_lt (herr i hi x hx c) hbudget)

section MultiStageCoverWarranty

/-- **End-to-End Multi-Stage `Binary32` `BallCover` Strict-Winner Certificate (`ENS19`):**
couples multi-stage representation drift `Δ_pipe` with quantized `Binary32` Hahn–Jordan tree
readout error `Δ_head` to certify `IsStrictWinner` across every ball of `(S, C)`. -/
theorem multistage_b32_pipeline_cover_strictWinner
    {E₀ E_K Y I : Type*} [NormedAddCommGroup E₀] [NormedAddCommGroup E_K]
    [Fintype Y] [DecidableEq Y]
    {F_ideal F_b32 : E₀ → E_K} {s_head s_fl : Y → E_K → ℝ}
    {C : BallCover E₀ Y I} {S : Finset I} (hS : S.Nonempty)
    (hy : ∀ y : Y, (Finset.univ.erase y).Nonempty)
    {L_pipe L_head Δ_pipe Δ_head : ℝ} (hLp : 0 ≤ L_pipe) (hLh : 0 ≤ L_head)
    (hLip_pipe : ∀ x₁ x₂ : E₀, ‖F_ideal x₁ - F_ideal x₂‖ ≤ L_pipe * ‖x₁ - x₂‖)
    (hLip_head : ∀ c : Y, ∀ z₁ z₂ : E_K, |s_head c z₁ - s_head c z₂| ≤ L_head * ‖z₁ - z₂‖)
    (herr_pipe : ∀ i ∈ S, ∀ x ∈ Metric.closedBall (C.center i) (C.radius i),
      ‖F_b32 x - F_ideal x‖ ≤ Δ_pipe)
    (herr_head : ∀ i ∈ S, ∀ x ∈ Metric.closedBall (C.center i) (C.radius i), ∀ c : Y,
      |s_fl c (F_b32 x) - s_head c (F_b32 x)| ≤ Δ_head)
    (hbudget : L_head * Δ_pipe + Δ_head <
      coverStabilityRadius
        (fun j => winnerMargin (fun c x => s_head c (F_ideal x)) (C.label j) (hy (C.label j)))
        (2 * (L_head * L_pipe)) C S hS / 2) :
    ∀ i ∈ S, ∀ x ∈ Metric.closedBall (C.center i) (C.radius i),
      IsStrictWinner (fun c z => s_fl c (F_b32 z)) (C.label i) x := by
  have hLip_comp : ∀ c : Y, ∀ x₁ x₂ : E₀,
      |s_head c (F_ideal x₁) - s_head c (F_ideal x₂)| ≤ (L_head * L_pipe) * ‖x₁ - x₂‖ :=
    fun c x₁ x₂ => by
      calc |s_head c (F_ideal x₁) - s_head c (F_ideal x₂)|
          ≤ L_head * ‖F_ideal x₁ - F_ideal x₂‖ := hLip_head c (F_ideal x₁) (F_ideal x₂)
        _ ≤ L_head * (L_pipe * ‖x₁ - x₂‖) :=
            mul_le_mul_of_nonneg_left (hLip_pipe x₁ x₂) hLh
        _ = (L_head * L_pipe) * ‖x₁ - x₂‖ := by ring
  have herr_comp : ∀ i ∈ S, ∀ x ∈ Metric.closedBall (C.center i) (C.radius i), ∀ c : Y,
      |s_fl c (F_b32 x) - s_head c (F_ideal x)| ≤ L_head * Δ_pipe + Δ_head :=
    fun i hi x hx c => by
      have htri : |s_fl c (F_b32 x) - s_head c (F_ideal x)| ≤
          |s_fl c (F_b32 x) - s_head c (F_b32 x)| +
            |s_head c (F_b32 x) - s_head c (F_ideal x)| := by
        simpa only [sub_add_sub_cancel] using
          abs_add_le (s_fl c (F_b32 x) - s_head c (F_b32 x))
            (s_head c (F_b32 x) - s_head c (F_ideal x))
      have hh := herr_head i hi x hx c
      have hp := le_trans (hLip_head c (F_b32 x) (F_ideal x))
        (mul_le_mul_of_nonneg_left (herr_pipe i hi x hx) hLh)
      linarith
  exact b32_quantized_tree_cover_strictWinner hS hy (mul_nonneg hLh hLp) hLip_comp herr_comp hbudget

end MultiStageCoverWarranty

/-- **Dual-Deployment Active-Cone Certified Target Winner Flip (`ENS35`):**
inside an active ball `closedBall c_act r_act` where `Q x ≥ τ > 0`, contrast satisfies
`d_patch y_new - d_patch y ≥ α > 0` for all `y ≠ y_new`, base deficit is at most `B_def`, and
`B_def + 2 * ε_err < τ * α`, the deployed network certifies `IsStrictWinner s_patched y_new x`. -/
theorem dual_deployment_active_cone_certified_flip
    {E Y : Type*} [NormedAddCommGroup E] [DecidableEq Y]
    {s_base s_patched : Y → E → ℝ} {Q : E → ℝ} {d_patch : Y → ℝ}
    {c_act : E} {r_act τ α B_def ε_err : ℝ} {y_new : Y}
    (hτ : 0 < τ) (hα : 0 < α)
    (hcone : ∀ x ∈ Metric.closedBall c_act r_act, τ ≤ Q x)
    (hpatch : ∀ y : Y, y ≠ y_new → α ≤ d_patch y_new - d_patch y)
    (hdef : ∀ x ∈ Metric.closedBall c_act r_act, ∀ y : Y, y ≠ y_new →
      s_base y x - s_base y_new x ≤ B_def)
    (herr : ∀ x ∈ Metric.closedBall c_act r_act, ∀ c : Y,
      |s_patched c x - (s_base c x + Q x * d_patch c)| ≤ ε_err)
    (hflip : B_def + 2 * ε_err < τ * α) :
    ∀ x ∈ Metric.closedBall c_act r_act, IsStrictWinner s_patched y_new x := by
  intro x hx y hy
  have hQx : τ ≤ Q x := hcone x hx
  have hpy : α ≤ d_patch y_new - d_patch y := hpatch y hy
  have hgain : τ * α ≤ Q x * (d_patch y_new - d_patch y) := by
    calc τ * α
        ≤ τ * (d_patch y_new - d_patch y) := mul_le_mul_of_nonneg_left hpy hτ.le
      _ ≤ Q x * (d_patch y_new - d_patch y) :=
          mul_le_mul_of_nonneg_right hQx (le_trans hα.le hpy)
  have hgain_exp : Q x * (d_patch y_new - d_patch y) =
      Q x * d_patch y_new - Q x * d_patch y := by ring
  have hd := hdef x hx y hy
  have he_new := (abs_le.mp (herr x hx y_new)).1
  have he_old := (abs_le.mp (herr x hx y)).2
  linarith

end

end AlgebraicInference.Foundations.LocalBallTubePipeline
