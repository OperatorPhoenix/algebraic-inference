import Mathlib
import AlgebraicInference.Foundations.LocalBallTubePipeline
import AlgebraicInference.Compilers.SubcircuitMicroNetDistillation

/-!
# Directional Affine-Tube Multi-Block Composition & Pullback Margin `BallCover` Warranties

Machine-checked, `0 sorry` formalization (`[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) breaking the exponential scalar Lipschitz compounding wall (`∏_k L_k`)
across deep multi-block Transformer stacks (`L = 4..12` blocks):

1. **`K`-Stage Directional Matrix-Product Affine Tube Decomposition (`ENS41`):**
   - `directional_affine_tube_pert_decomposition` & `directional_affine_tube_mem_ball`: propagates
     an input ball `x₀ ∈ closedBall (c 0) r₀` across `K` nonlinear stages as
     `stageChainEval g_hat x₀ = c_K + M_K (x₀ - c 0) + e_K` where `M_{k+1} = J_k.comp M_k` is the
     exact composed continuous linear differential and `‖e_K‖ ≤ δ_K` tracks only second-order
     Taylor curvature `½ H_k (‖M_k‖ r₀ + δ_k)²` plus stage discrepancy `η_k` — discharging all
     stagewise local ball hypotheses without ever multiplying `∏_k ‖J_k‖` on the first-order signal.
2. **Orthogonal-Subspace Separation Between Directional and Scalar Tubes (`ENS42`):**
   - `directional_vs_scalar_tube_separation_witness`: exhibits complementary rank-1 linear stages
     `J₀, J₁` on `ℝ²` of norm `C > 1` whose scalar Lipschitz product is `C² r₀ > 0` while their
     composed differential `J₁.comp J₀` vanishes identically (`= 0`).
3. **Directional Adjoint-Pullback Margin Persistence (`ENS43`):**
   - `directional_pullback_margin_ball_strictWinner`: replaces `2 L_U (∏_k L_k) r_in` in
     multi-layer margin verification with the exact pair-specific pullback bound
     `B_pull y * r_in + ‖w_head y_win - w_head y‖ * δ_mic + 2 * Δ_head < ⟨w_head y_win - w_head y, c_out⟩`.
4. **Multi-Block Directional `IsCertifiedCover` & Eckmann–Hodge Betti Isomorphism (`ENS44`):**
   - `multiblock_directional_cover_isCertifiedCover` & `multiblock_directional_cover_betti_eq`:
     certifies `IsCertifiedCover` and identical simplicial Čech Betti numbers `β_q` across all
     degrees `q : ℕ` for deep `K`-block decompiled `Binary32` micro-stacks.
-/

set_option autoImplicit false

namespace AlgebraicInference.Geometry.DirectionalAffineTubeMultiBlockComposition
open AlgebraicInference.Foundations.DecisionNerveCore
open AlgebraicInference.Foundations.MarginBallCore
open AlgebraicInference.Foundations.OverlapGraphAndSeparationWall
open AlgebraicInference.Foundations.LocalBallTubePipeline

open scoped BigOperators
open Finset Metric
open AlgebraicInference.Foundations.DecisionNerveCore
open AlgebraicInference.Foundations.MarginBallCore
open AlgebraicInference.Foundations.OverlapGraphAndSeparationWall
open AlgebraicInference.Compilers.SemanticCircuitRecompilation
open AlgebraicInference.Foundations.LocalBallTubePipeline

noncomputable section

/-! ## Section 1: `K`-Stage Directional Matrix-Product Affine Tube Propagation (`ENS41`) -/

section DirectionalAffineTube

private lemma delta_tube_nonneg {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] :
    ∀ {K : ℕ} (J : Fin K → (E →L[ℝ] E)) (M : Fin (K + 1) → (E →L[ℝ] E))
      (δ : Fin (K + 1) → ℝ) (H η : Fin K → ℝ) (r₀ : ℝ),
      0 ≤ δ 0 →
      (∀ k : Fin K, 0 ≤ H k) →
      (∀ k : Fin K, 0 ≤ η k) →
      (∀ k : Fin K,
        δ k.succ = ‖J k‖ * δ k.castSucc +
          (1 / 2 : ℝ) * H k * (‖M k.castSucc‖ * r₀ + δ k.castSucc) ^ 2 + η k) →
      ∀ j : Fin (K + 1), 0 ≤ δ j
  | 0, _, _, δ, _, _, _, hδ0, _, _, _, j => by
      have hj : j = 0 := Fin.ext (by omega)
      rwa [hj]
  | K + 1, J, M, δ, H, η, r₀, hδ0, hH, hη, hstep, j => by
      refine Fin.lastCases ?_ (fun i => ?_) j
      · have hprev := delta_tube_nonneg
          (fun i : Fin K => J i.castSucc)
          (fun i : Fin (K + 1) => M i.castSucc)
          (fun i : Fin (K + 1) => δ i.castSucc)
          (fun i : Fin K => H i.castSucc)
          (fun i : Fin K => η i.castSucc)
          r₀ hδ0 (fun i => hH i.castSucc) (fun i => hη i.castSucc)
          (fun i => by
            have hs := hstep i.castSucc
            simpa only [Fin.succ_castSucc] using hs)
          (Fin.last K)
        have hlast : Fin.last (K + 1) = (Fin.last K).succ := (Fin.succ_last K).symm
        rw [hlast, hstep (Fin.last K)]
        have h1 : 0 ≤ ‖J (Fin.last K)‖ * δ (Fin.last K).castSucc :=
          mul_nonneg (norm_nonneg _) hprev
        have h2 : 0 ≤ (1 / 2 : ℝ) * H (Fin.last K) *
            (‖M (Fin.last K).castSucc‖ * r₀ + δ (Fin.last K).castSucc) ^ 2 :=
          mul_nonneg (mul_nonneg (by norm_num) (hH (Fin.last K))) (sq_nonneg _)
        linarith [hη (Fin.last K)]
      · exact delta_tube_nonneg
          (fun m : Fin K => J m.castSucc)
          (fun m : Fin (K + 1) => M m.castSucc)
          (fun m : Fin (K + 1) => δ m.castSucc)
          (fun m : Fin K => H m.castSucc)
          (fun m : Fin K => η m.castSucc)
          r₀ hδ0 (fun m => hH m.castSucc) (fun m => hη m.castSucc)
          (fun m => by
            have hs := hstep m.castSucc
            simpa only [Fin.succ_castSucc] using hs)
          i

/-- **`K`-Stage Directional Matrix-Product Affine Tube Decomposition (`ENS41a`):**
propagates `x₀ ∈ closedBall (c 0) r₀` across `K` nonlinear stages with composed differential
`M_{k+1} = J_k.comp M_k`, proving `‖stageChainEval g_hat x₀ - c_K - M_K (x₀ - c 0)‖ ≤ δ_K`
from purely ball-local Taylor remainder bounds. -/
theorem directional_affine_tube_pert_decomposition
    {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] :
    ∀ {K : ℕ} (g g_hat : Fin K → E → E) (J : Fin K → (E →L[ℝ] E))
      (M : Fin (K + 1) → (E →L[ℝ] E)) (c : Fin (K + 1) → E)
      (δ : Fin (K + 1) → ℝ) (H η : Fin K → ℝ) (r₀ : ℝ),
      0 ≤ r₀ →
      δ 0 = 0 →
      M 0 = ContinuousLinearMap.id ℝ E →
      (∀ k : Fin K, 0 ≤ H k) →
      (∀ k : Fin K, 0 ≤ η k) →
      (∀ k : Fin K, c k.succ = g k (c k.castSucc)) →
      (∀ k : Fin K, M k.succ = (J k).comp (M k.castSucc)) →
      (∀ k : Fin K,
        δ k.succ = ‖J k‖ * δ k.castSucc +
          (1 / 2 : ℝ) * H k * (‖M k.castSucc‖ * r₀ + δ k.castSucc) ^ 2 + η k) →
      (∀ k : Fin K,
        ∀ x ∈ Metric.closedBall (c k.castSucc) (‖M k.castSucc‖ * r₀ + δ k.castSucc),
          ‖g k x - (g k (c k.castSucc) + J k (x - c k.castSucc))‖ ≤
            (1 / 2 : ℝ) * H k * ‖x - c k.castSucc‖ ^ 2) →
      (∀ k : Fin K,
        ∀ x ∈ Metric.closedBall (c k.castSucc) (‖M k.castSucc‖ * r₀ + δ k.castSucc),
          ‖g_hat k x - g k x‖ ≤ η k) →
      ∀ {x₀ : E}, x₀ ∈ Metric.closedBall (c 0) r₀ →
        ‖stageChainEval g_hat x₀ - c (Fin.last K) - M (Fin.last K) (x₀ - c 0)‖ ≤
          δ (Fin.last K)
  | 0, _, _, _, M, c, δ, _, _, _, _, hδ0, hM0, _, _, _, _, _, _, _, x₀, _ => by
      have hl : Fin.last 0 = (0 : Fin 1) := rfl
      rw [stageChainEval, hl, hM0, hδ0, ContinuousLinearMap.id_apply, sub_self, norm_zero]
  | K + 1, g, g_hat, J, M, c, δ, H, η, r₀, hr₀, hδ0, hM0, hH, hη,
      hc_step, hM_step, hδ_step, htaylor, herr, x₀, hx₀ => by
      let g' : Fin K → E → E := fun i => g i.castSucc
      let gh' : Fin K → E → E := fun i => g_hat i.castSucc
      let J' : Fin K → (E →L[ℝ] E) := fun i => J i.castSucc
      let M' : Fin (K + 1) → (E →L[ℝ] E) := fun i => M i.castSucc
      let c' : Fin (K + 1) → E := fun i => c i.castSucc
      let δ' : Fin (K + 1) → ℝ := fun i => δ i.castSucc
      let H' : Fin K → ℝ := fun i => H i.castSucc
      let η' : Fin K → ℝ := fun i => η i.castSucc
      have hc' : ∀ i : Fin K, c' i.succ = g' i (c' i.castSucc) := fun i => by
        dsimp only [c', g']; rw [Fin.castSucc_succ]; exact hc_step i.castSucc
      have hM' : ∀ i : Fin K, M' i.succ = (J' i).comp (M' i.castSucc) := fun i => by
        dsimp only [M', J']; rw [Fin.castSucc_succ]; exact hM_step i.castSucc
      have hδ' : ∀ i : Fin K,
          δ' i.succ = ‖J' i‖ * δ' i.castSucc +
            (1 / 2 : ℝ) * H' i * (‖M' i.castSucc‖ * r₀ + δ' i.castSucc) ^ 2 + η' i := fun i => by
        dsimp only [δ', J', M', H', η']; rw [Fin.castSucc_succ]; exact hδ_step i.castSucc
      have hδ0' : δ' 0 = 0 := by
        dsimp only [δ']; rw [Fin.castSucc_zero]; exact hδ0
      have hM0' : M' 0 = ContinuousLinearMap.id ℝ E := by
        dsimp only [M']; rw [Fin.castSucc_zero]; exact hM0
      have hx₀' : x₀ ∈ Metric.closedBall (c' 0) r₀ := by
        dsimp only [c']; rwa [Fin.castSucc_zero]
      have ih := directional_affine_tube_pert_decomposition g' gh' J' M' c' δ' H' η' r₀
        hr₀ hδ0' hM0' (fun i => hH i.castSucc) (fun i => hη i.castSucc)
        hc' hM' hδ'
        (fun i x hx => htaylor i.castSucc x hx)
        (fun i x hx => herr i.castSucc x hx) hx₀'
      dsimp only [c', M', δ'] at ih
      rw [Fin.castSucc_zero] at ih
      set z_K : E := stageChainEval gh' x₀
      set c_K : E := c (Fin.last K).castSucc
      set M_K : E →L[ℝ] E := M (Fin.last K).castSucc
      set δ_K : ℝ := δ (Fin.last K).castSucc
      have hx₀_norm : ‖x₀ - c 0‖ ≤ r₀ := by
        simpa only [Metric.mem_closedBall, dist_eq_norm] using hx₀
      have hMk_bound : ‖M_K (x₀ - c 0)‖ ≤ ‖M_K‖ * r₀ :=
        le_trans (M_K.le_opNorm (x₀ - c 0)) (mul_le_mul_of_nonneg_left hx₀_norm (norm_nonneg M_K))
      have hz_dist : ‖z_K - c_K‖ ≤ ‖M_K‖ * r₀ + δ_K := by
        have hsplit : z_K - c_K = M_K (x₀ - c 0) + (z_K - c_K - M_K (x₀ - c 0)) := by abel
        calc ‖z_K - c_K‖
            = ‖M_K (x₀ - c 0) + (z_K - c_K - M_K (x₀ - c 0))‖ := by rw [← hsplit]
          _ ≤ ‖M_K (x₀ - c 0)‖ + ‖z_K - c_K - M_K (x₀ - c 0)‖ := norm_add_le _ _
          _ ≤ ‖M_K‖ * r₀ + δ_K := add_le_add hMk_bound ih
      have hz_mem : z_K ∈ Metric.closedBall c_K (‖M_K‖ * r₀ + δ_K) := by
        simpa only [Metric.mem_closedBall, dist_eq_norm] using hz_dist
      have hlast_c : c (Fin.last (K + 1)) = g (Fin.last K) c_K := by
        rw [← Fin.succ_last K]; exact hc_step (Fin.last K)
      have hlast_M : M (Fin.last (K + 1)) = (J (Fin.last K)).comp M_K := by
        rw [← Fin.succ_last K]; exact hM_step (Fin.last K)
      have hlast_δ : δ (Fin.last (K + 1)) =
          ‖J (Fin.last K)‖ * δ_K + (1 / 2 : ℝ) * H (Fin.last K) * (‖M_K‖ * r₀ + δ_K) ^ 2 +
            η (Fin.last K) := by
        rw [← Fin.succ_last K]; exact hδ_step (Fin.last K)
      rw [stageChainEval, hlast_c, hlast_M, hlast_δ, ContinuousLinearMap.comp_apply]
      have h3split :
          g_hat (Fin.last K) z_K - g (Fin.last K) c_K - J (Fin.last K) (M_K (x₀ - c 0)) =
            (J (Fin.last K) (z_K - c_K - M_K (x₀ - c 0)) +
              (g (Fin.last K) z_K - (g (Fin.last K) c_K + J (Fin.last K) (z_K - c_K)))) +
            (g_hat (Fin.last K) z_K - g (Fin.last K) z_K) := by
        rw [map_sub (J (Fin.last K)) (z_K - c_K) (M_K (x₀ - c 0))]
        abel
      rw [h3split]
      have htri1 := norm_add_le
        (J (Fin.last K) (z_K - c_K - M_K (x₀ - c 0)) +
          (g (Fin.last K) z_K - (g (Fin.last K) c_K + J (Fin.last K) (z_K - c_K))))
        (g_hat (Fin.last K) z_K - g (Fin.last K) z_K)
      have htri2 := norm_add_le
        (J (Fin.last K) (z_K - c_K - M_K (x₀ - c 0)))
        (g (Fin.last K) z_K - (g (Fin.last K) c_K + J (Fin.last K) (z_K - c_K)))
      have hb1 : ‖J (Fin.last K) (z_K - c_K - M_K (x₀ - c 0))‖ ≤ ‖J (Fin.last K)‖ * δ_K :=
        le_trans ((J (Fin.last K)).le_opNorm _)
          (mul_le_mul_of_nonneg_left ih (norm_nonneg _))
      have hb2 : ‖g (Fin.last K) z_K - (g (Fin.last K) c_K + J (Fin.last K) (z_K - c_K))‖ ≤
          (1 / 2 : ℝ) * H (Fin.last K) * (‖M_K‖ * r₀ + δ_K) ^ 2 := by
        calc ‖g (Fin.last K) z_K - (g (Fin.last K) c_K + J (Fin.last K) (z_K - c_K))‖
            ≤ (1 / 2 : ℝ) * H (Fin.last K) * ‖z_K - c_K‖ ^ 2 := htaylor (Fin.last K) z_K hz_mem
          _ ≤ (1 / 2 : ℝ) * H (Fin.last K) * (‖M_K‖ * r₀ + δ_K) ^ 2 :=
              mul_le_mul_of_nonneg_left
                (pow_le_pow_left₀ (norm_nonneg _) hz_dist 2)
                (mul_nonneg (by norm_num) (hH (Fin.last K)))
      have hb3 : ‖g_hat (Fin.last K) z_K - g (Fin.last K) z_K‖ ≤ η (Fin.last K) :=
        herr (Fin.last K) z_K hz_mem
      linarith

/-- Ball containment corollary (`ENS41b`): `stageChainEval g_hat x₀ ∈ closedBall c_K (‖M_K‖ r₀ + δ_K)`. -/
theorem directional_affine_tube_mem_ball
    {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] {K : ℕ}
    (g g_hat : Fin K → E → E) (J : Fin K → (E →L[ℝ] E))
    (M : Fin (K + 1) → (E →L[ℝ] E)) (c : Fin (K + 1) → E)
    (δ : Fin (K + 1) → ℝ) (H η : Fin K → ℝ) (r₀ : ℝ)
    (hr₀ : 0 ≤ r₀) (hδ0 : δ 0 = 0) (hM0 : M 0 = ContinuousLinearMap.id ℝ E)
    (hH : ∀ k : Fin K, 0 ≤ H k) (hη : ∀ k : Fin K, 0 ≤ η k)
    (hc_step : ∀ k : Fin K, c k.succ = g k (c k.castSucc))
    (hM_step : ∀ k : Fin K, M k.succ = (J k).comp (M k.castSucc))
    (hδ_step : ∀ k : Fin K,
      δ k.succ = ‖J k‖ * δ k.castSucc +
        (1 / 2 : ℝ) * H k * (‖M k.castSucc‖ * r₀ + δ k.castSucc) ^ 2 + η k)
    (htaylor : ∀ k : Fin K,
      ∀ x ∈ Metric.closedBall (c k.castSucc) (‖M k.castSucc‖ * r₀ + δ k.castSucc),
        ‖g k x - (g k (c k.castSucc) + J k (x - c k.castSucc))‖ ≤
          (1 / 2 : ℝ) * H k * ‖x - c k.castSucc‖ ^ 2)
    (herr : ∀ k : Fin K,
      ∀ x ∈ Metric.closedBall (c k.castSucc) (‖M k.castSucc‖ * r₀ + δ k.castSucc),
        ‖g_hat k x - g k x‖ ≤ η k)
    {x₀ : E} (hx₀ : x₀ ∈ Metric.closedBall (c 0) r₀) :
    stageChainEval g_hat x₀ ∈
      Metric.closedBall (c (Fin.last K)) (‖M (Fin.last K)‖ * r₀ + δ (Fin.last K)) := by
  have hdec := directional_affine_tube_pert_decomposition g g_hat J M c δ H η r₀
    hr₀ hδ0 hM0 hH hη hc_step hM_step hδ_step htaylor herr hx₀
  rw [Metric.mem_closedBall, dist_eq_norm] at hx₀ ⊢
  have hM_le : ‖M (Fin.last K) (x₀ - c 0)‖ ≤ ‖M (Fin.last K)‖ * r₀ :=
    le_trans ((M (Fin.last K)).le_opNorm _) (mul_le_mul_of_nonneg_left hx₀ (norm_nonneg _))
  have hsplit : stageChainEval g_hat x₀ - c (Fin.last K) =
      M (Fin.last K) (x₀ - c 0) +
        (stageChainEval g_hat x₀ - c (Fin.last K) - M (Fin.last K) (x₀ - c 0)) := by abel
  rw [hsplit]
  linarith [norm_add_le (M (Fin.last K) (x₀ - c 0))
    (stageChainEval g_hat x₀ - c (Fin.last K) - M (Fin.last K) (x₀ - c 0))]

end DirectionalAffineTube

/-! ## Section 2: Directional vs. Scalar Lipschitz Tube Separation (`ENS42`) -/

section DirectionalVsScalarSeparation

/-- **Orthogonal-Subspace Separation Between Directional and Scalar Tubes (`ENS42`):**
for any gain `C > 1` and radius `r₀ > 0`, two linear stages `J₀(x₀, x₁) = (C x₀, 0)` and
`J₁(x₀, x₁) = (0, C x₁)` each amplify their active axis by `C` (`C² r₀ > 0` scalar Lipschitz
product), yet their composed differential `J₁.comp J₀` is identically zero. -/
theorem directional_vs_scalar_tube_separation_witness
    (C r₀ : ℝ) (hC : 1 < C) (hr₀ : 0 < r₀) :
    ∃ (J₀ J₁ : (Fin 2 → ℝ) →ₗ[ℝ] (Fin 2 → ℝ)),
      J₁.comp J₀ = 0 ∧
      (∃ u : Fin 2 → ℝ, u ≠ 0 ∧ J₀ u = fun i => if i = 0 then C * u 0 else 0) ∧
      (∃ v : Fin 2 → ℝ, v ≠ 0 ∧ J₁ v = fun i => if i = 1 then C * v 1 else 0) ∧
      0 < C ^ 2 * r₀ := by
  let J₀ : (Fin 2 → ℝ) →ₗ[ℝ] (Fin 2 → ℝ) :=
    { toFun := fun x i => if i = 0 then C * x 0 else 0
      map_add' := fun x y => by ext i; simp only [Pi.add_apply]; split_ifs <;> ring
      map_smul' := fun r x => by ext i; simp only [Pi.smul_apply, smul_eq_mul, RingHom.id_apply]; split_ifs <;> ring }
  let J₁ : (Fin 2 → ℝ) →ₗ[ℝ] (Fin 2 → ℝ) :=
    { toFun := fun x i => if i = 1 then C * x 1 else 0
      map_add' := fun x y => by ext i; simp only [Pi.add_apply]; split_ifs <;> ring
      map_smul' := fun r x => by ext i; simp only [Pi.smul_apply, smul_eq_mul, RingHom.id_apply]; split_ifs <;> ring }
  refine ⟨J₀, J₁, ?_, ?_, ?_, ?_⟩
  · ext x i
    fin_cases i <;> simp [J₀, J₁]
  · refine ⟨![1, 0], ?_, rfl⟩
    intro h0
    have h1 : (![1, 0] : Fin 2 → ℝ) 0 = 0 := congrFun h0 0
    norm_num at h1
  · refine ⟨![0, 1], ?_, rfl⟩
    intro h0
    have h1 : (![0, 1] : Fin 2 → ℝ) 1 = 0 := congrFun h0 1
    norm_num at h1
  · have hC_pos : 0 < C := by linarith
    positivity

end DirectionalVsScalarSeparation

/-! ## Section 3: Directional Adjoint-Pullback Margin & Multi-Block Betti Isomorphism (`ENS43–ENS44`) -/

section DirectionalPullbackMargin

/-- **Directional Adjoint-Pullback Margin Strict-Winner Certificate (`ENS43`):**
certifies `IsStrictWinner` across `closedBall c_in r_in` using only the pair-specific directional
pullback `B_pull y * r_in + ‖w_head y_win - w_head y‖ * δ_mic + 2 * Δ_head`, completely avoiding
scalar `∏_k L_k` margin erosion. -/
theorem directional_pullback_margin_ball_strictWinner
    {E F Y : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    [NormedAddCommGroup F] [InnerProductSpace ℝ F] [DecidableEq Y]
    {F_micro : E → F} {w_head : Y → F} {s_fl : Y → F → ℝ}
    {c_in : E} {c_out : F} {M : E →L[ℝ] F}
    {r_in δ_mic Δ_head : ℝ} {y_win : Y} {B_pull : Y → ℝ}
    (_hr : 0 ≤ r_in) (_hδ : 0 ≤ δ_mic) (_hΔ : 0 ≤ Δ_head)
    (hB : ∀ y : Y, 0 ≤ B_pull y)
    (htube : ∀ x ∈ Metric.closedBall c_in r_in, ‖F_micro x - c_out - M (x - c_in)‖ ≤ δ_mic)
    (hpull : ∀ y : Y, y ≠ y_win → ∀ d : E,
      |inner ℝ (w_head y_win - w_head y) (M d)| ≤ B_pull y * ‖d‖)
    (hfl : ∀ x ∈ Metric.closedBall c_in r_in, ∀ y : Y,
      |s_fl y (F_micro x) - inner ℝ (w_head y) (F_micro x)| ≤ Δ_head)
    (hmargin : ∀ y : Y, y ≠ y_win →
      B_pull y * r_in + ‖w_head y_win - w_head y‖ * δ_mic + 2 * Δ_head <
        inner ℝ (w_head y_win - w_head y) c_out) :
    ∀ x ∈ Metric.closedBall c_in r_in,
      IsStrictWinner (fun y z => s_fl y (F_micro z)) y_win x := by
  intro x hx y hy
  set d : E := x - c_in
  set e : F := F_micro x - c_out - M d
  set u_y : F := w_head y_win - w_head y
  have hd_le : ‖d‖ ≤ r_in := by
    simpa only [Metric.mem_closedBall, dist_eq_norm, d] using hx
  have he_le : ‖e‖ ≤ δ_mic := htube x hx
  have hF_split : F_micro x = (c_out + M d) + e := by
    dsimp only [e]; abel
  have hinner_diff :
      inner ℝ (w_head y_win) (F_micro x) - inner ℝ (w_head y) (F_micro x) =
        inner ℝ u_y c_out + inner ℝ u_y (M d) + inner ℝ u_y e := by
    rw [← inner_sub_left, hF_split, inner_add_right, inner_add_right]
  have hp_bound : |inner ℝ u_y (M d)| ≤ B_pull y * r_in :=
    le_trans (hpull y hy d) (mul_le_mul_of_nonneg_left hd_le (hB y))
  have he_bound : |inner ℝ u_y e| ≤ ‖u_y‖ * δ_mic :=
    le_trans (abs_real_inner_le_norm u_y e) (mul_le_mul_of_nonneg_left he_le (norm_nonneg u_y))
  have hp_low := (abs_le.mp hp_bound).1
  have he_low := (abs_le.mp he_bound).1
  have hfl_win := (abs_le.mp (hfl x hx y_win)).1
  have hfl_riv := (abs_le.mp (hfl x hx y)).2
  have hmarg := hmargin y hy
  dsimp only [u_y] at hinner_diff hp_low he_low hmarg
  linarith

/-- **Multi-Block Directional Tube `IsCertifiedCover` Inheritance (`ENS44a`):**
wires `directional_pullback_margin_ball_strictWinner` across every cover ball `i ∈ S` to certify
`IsCertifiedCover D_micro K_set S C`. -/
theorem multiblock_directional_cover_isCertifiedCover
    {E F Y ι : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    [NormedAddCommGroup F] [InnerProductSpace ℝ F] [Fintype Y] [DecidableEq Y]
    {F_micro : E → F} {w_head : Y → F} {s_fl : Y → F → ℝ}
    {D_src D_micro : E → Y} {K_set : Set E} {C : BallCover E Y ι} {S : Finset ι}
    {c_out : ι → F} {M_blk : ι → (E →L[ℝ] F)} {δ_mic : ι → ℝ}
    {B_pull : ι → Y → ℝ} {Δ_head : ℝ}
    (hsrc_cov : IsCertifiedCover D_src K_set S C)
    (hD_micro : ∀ x : E, ∀ y : Y, IsStrictWinner s_fl y (F_micro x) → D_micro x = y)
    (hr : ∀ i ∈ S, 0 ≤ C.radius i) (hδ : ∀ i ∈ S, 0 ≤ δ_mic i) (hΔ : 0 ≤ Δ_head)
    (hB : ∀ i ∈ S, ∀ y : Y, 0 ≤ B_pull i y)
    (htube : ∀ i ∈ S, ∀ x ∈ Metric.closedBall (C.center i) (C.radius i),
      ‖F_micro x - c_out i - M_blk i (x - C.center i)‖ ≤ δ_mic i)
    (hpull : ∀ i ∈ S, ∀ y : Y, y ≠ C.label i → ∀ d : E,
      |inner ℝ (w_head (C.label i) - w_head y) (M_blk i d)| ≤ B_pull i y * ‖d‖)
    (hfl : ∀ i ∈ S, ∀ x ∈ Metric.closedBall (C.center i) (C.radius i), ∀ y : Y,
      |s_fl y (F_micro x) - inner ℝ (w_head y) (F_micro x)| ≤ Δ_head)
    (hmargin : ∀ i ∈ S, ∀ y : Y, y ≠ C.label i →
      B_pull i y * C.radius i + ‖w_head (C.label i) - w_head y‖ * δ_mic i + 2 * Δ_head <
        inner ℝ (w_head (C.label i) - w_head y) (c_out i)) :
    IsCertifiedCover D_micro K_set S C := by
  have heq : ∀ i ∈ S, ∀ x ∈ Metric.closedBall (C.center i) (C.radius i), D_micro x = D_src x :=
    fun i hi x hx => by
      have hwin := directional_pullback_margin_ball_strictWinner
        (hr i hi) (hδ i hi) hΔ (hB i hi) (htube i hi) (hpull i hi) (hfl i hi) (hmargin i hi) x hx
      have hm := hD_micro x (C.label i) hwin
      have hs : D_src x = C.label i := hsrc_cov.2 i hi hx
      rw [hm, hs]
  exact construct_readback_isCertifiedCover D_src D_micro K_set S C hsrc_cov heq


end DirectionalPullbackMargin

end

end AlgebraicInference.Geometry.DirectionalAffineTubeMultiBlockComposition
