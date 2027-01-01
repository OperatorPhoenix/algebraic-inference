import Mathlib
import AlgebraicInference.Rollout.MultiChartMicroAtlasAndSpeculativeGuard

/-!
# Discrete Argmax Quotient Reset & Inductive Multi-Step Autoregressive KV-Horizon Rollout

Machine-checked, `0 sorry` formalization (`[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) extending full-depth Transformer decompilation from single next-token
forward passes to **closed-loop `S`-token greedy autoregressive generation** with live KV-caches:

1. **Discrete Argmax Quotient Reset Law (`ENS57`):**
   - `discrete_argmax_quotient_reset_zero_perturbation`: whenever a logit map `s_logit` certifies
     `IsStrictWinner s_logit y_win x` across `closedBall c₀ r₀`, greedy decoding maps the entire
     continuous logit ball onto the single discrete token `y_win`, forcing the next generation
     step's bottom-of-stack token embedding error to **exact zero (`‖embed (decode x) - embed (decode c₀)‖ = 0`)**.
2. **Causal KV-Cache Convex-Weighted Horizon Propagation Law (`ENS58`):**
   - `causal_kv_weighted_step_propagation_bound`: at generation step `s ≥ 1`, prompt perturbations
     reach attention outputs via convex-weighted past value drift `∑_t p_t ε_{V,t}`, current-step
     value drift `p_self L_V δ_h` (which vanishes identically at Layer `0` after `ENS57` reset!),
     and attention-weight rotation `∑_t ε_{P,t} ‖v_bar_t‖ + ε_{P,self} ‖v_self_bar‖`.
3. **Inductive `S`-Step Autoregressive Sequence Invariance & Guarded Automaton Exactness (`ENS59`):**
   - `inductive_multistep_autoregressive_rollout_exact_sequence` &
     `speculative_multistep_automaton_guard_exact`: strong induction over horizon `s : Fin S`
     proving that step-by-step prefix-conditioned `IsStrictWinner` certificates lock both the host
     Transformer and the `Binary32` multi-step micro-automaton onto the exact same `S`-token
     sequence `w_star : Fin S → Y` across `closedBall c₀ r₀` (with `100%` global agreement under
     `OUT_OF_ATLAS` host sequence fallback).
4. **Multi-Step Causal Trajectory Surgery & Protected Rollout Shield (`ENS60`):**
   - `multistep_causal_trajectory_flip_and_protected_invariance`: a Step-`0` surgical flip
     `w_old 0 → w_new 0` (`w_new 0 ≠ w_old 0`) deterministically steers the active `S`-token
     continuation to `w_new ≠ traj_base x` on `closedBall c_act r_act` while preserving every
     protected ball's entire `S`-token rollout identically.
-/

set_option autoImplicit false

namespace AlgebraicInference.Rollout.AutoregressiveArgmaxResetAndKVHorizon

open scoped BigOperators
open Finset Metric
open AlgebraicInference.Foundations.DecisionNerveCore
open AlgebraicInference.Foundations.MarginBallCore
open AlgebraicInference.Foundations.OverlapGraphAndSeparationWall
open AlgebraicInference.Rollout.MultiChartMicroAtlasAndSpeculativeGuard

noncomputable section

/-! ## Section 1: Discrete Argmax Quotient Reset Law (`ENS57`) -/

section DiscreteArgmaxReset

/-- **Discrete Argmax Quotient Reset Law (`ENS57`):**
under certified `IsStrictWinner s_logit y_win x` across `closedBall c₀ r₀`, greedy decoding emits
`y_win` identically and resets next-step bottom-of-stack token embedding error to **exact `0`**. -/
theorem discrete_argmax_quotient_reset_zero_perturbation
    {E F Y : Type*} [NormedAddCommGroup E] [NormedAddCommGroup F] [DecidableEq Y]
    (s_logit : Y → E → ℝ) (decode : E → Y) (embed : Y → F)
    (c₀ : E) (r₀ : ℝ) (hr₀ : 0 ≤ r₀) (y_win : Y)
    (hdec : ∀ x ∈ Metric.closedBall c₀ r₀, ∀ y : Y, IsStrictWinner s_logit y x → decode x = y)
    (hwin : ∀ x ∈ Metric.closedBall c₀ r₀, IsStrictWinner s_logit y_win x) :
    ∀ x ∈ Metric.closedBall c₀ r₀,
      decode x = y_win ∧ ‖embed (decode x) - embed (decode c₀)‖ = 0 := by
  have hc₀ : c₀ ∈ Metric.closedBall c₀ r₀ := Metric.mem_closedBall_self hr₀
  have hdec_c₀ : decode c₀ = y_win := hdec c₀ hc₀ y_win (hwin c₀ hc₀)
  intro x hx
  have hdec_x : decode x = y_win := hdec x hx y_win (hwin x hx)
  refine ⟨hdec_x, ?_⟩
  rw [hdec_x, hdec_c₀, sub_self, norm_zero]

end DiscreteArgmaxReset

/-! ## Section 2: Causal KV-Cache Convex-Weighted Horizon Propagation (`ENS58`) -/

section CausalKVHorizonPropagation

/-- **Causal KV-Cache Convex-Weighted Step Propagation Bound (`ENS58`):**
bounds causal attention output drift across past KV positions `Fin T_past` and self position by
`∑_t p_t ε_{V,t} + p_self (L_V δ_h) + ∑_t ε_{P,t} ‖v_bar_t‖ + ε_{P,self} ‖v_self_bar‖`. -/
theorem causal_kv_weighted_step_propagation_bound
    {F : Type*} [NormedAddCommGroup F] [NormedSpace ℝ F]
    {T_past : ℕ} (p p_bar : Fin T_past → ℝ) (p_self p_self_bar : ℝ)
    (v v_bar : Fin T_past → F) (v_self v_self_bar : F)
    (ε_V ε_P : Fin T_past → ℝ) (L_V δ_h ε_P_self : ℝ)
    (hp_nn : ∀ t : Fin T_past, 0 ≤ p t) (hps_nn : 0 ≤ p_self)
    (hv_err : ∀ t : Fin T_past, ‖v t - v_bar t‖ ≤ ε_V t)
    (hvs_err : ‖v_self - v_self_bar‖ ≤ L_V * δ_h)
    (hp_err : ∀ t : Fin T_past, |p t - p_bar t| ≤ ε_P t)
    (hps_err : |p_self - p_self_bar| ≤ ε_P_self) :
    ‖(∑ t : Fin T_past, p t • v t + p_self • v_self) -
        (∑ t : Fin T_past, p_bar t • v_bar t + p_self_bar • v_self_bar)‖ ≤
      (∑ t : Fin T_past, p t * ε_V t) + p_self * (L_V * δ_h) +
        (∑ t : Fin T_past, ε_P t * ‖v_bar t‖) + ε_P_self * ‖v_self_bar‖ := by
  have hterm_past : ∀ t : Fin T_past,
      p t • v t - p_bar t • v_bar t =
        p t • (v t - v_bar t) + (p t - p_bar t) • v_bar t := fun t => by
    rw [smul_sub, sub_smul]
    abel
  have hterm_self :
      p_self • v_self - p_self_bar • v_self_bar =
        p_self • (v_self - v_self_bar) + (p_self - p_self_bar) • v_self_bar := by
    rw [smul_sub, sub_smul]
    abel
  have hsplit :
      (∑ t : Fin T_past, p t • v t + p_self • v_self) -
        (∑ t : Fin T_past, p_bar t • v_bar t + p_self_bar • v_self_bar) =
      ((∑ t : Fin T_past, p t • (v t - v_bar t)) + p_self • (v_self - v_self_bar)) +
        ((∑ t : Fin T_past, (p t - p_bar t) • v_bar t) + (p_self - p_self_bar) • v_self_bar) := by
    have hsum_eq :
        (∑ t : Fin T_past, p t • v t) - (∑ t : Fin T_past, p_bar t • v_bar t) =
          (∑ t : Fin T_past, p t • (v t - v_bar t)) +
            (∑ t : Fin T_past, (p t - p_bar t) • v_bar t) := by
      rw [← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun t _ => hterm_past t
    calc (∑ t : Fin T_past, p t • v t + p_self • v_self) -
          (∑ t : Fin T_past, p_bar t • v_bar t + p_self_bar • v_self_bar)
        = ((∑ t : Fin T_past, p t • v t) - (∑ t : Fin T_past, p_bar t • v_bar t)) +
            (p_self • v_self - p_self_bar • v_self_bar) := by abel
      _ = ((∑ t : Fin T_past, p t • (v t - v_bar t)) + p_self • (v_self - v_self_bar)) +
            ((∑ t : Fin T_past, (p t - p_bar t) • v_bar t) +
              (p_self - p_self_bar) • v_self_bar) := by
          rw [hsum_eq, hterm_self]
          abel
  rw [hsplit]
  have hb1 : ‖∑ t : Fin T_past, p t • (v t - v_bar t)‖ ≤ ∑ t : Fin T_past, p t * ε_V t := by
    calc ‖∑ t : Fin T_past, p t • (v t - v_bar t)‖
        ≤ ∑ t : Fin T_past, ‖p t • (v t - v_bar t)‖ := norm_sum_le _ _
      _ ≤ ∑ t : Fin T_past, p t * ε_V t := by
          refine Finset.sum_le_sum fun t _ => ?_
          rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (hp_nn t)]
          exact mul_le_mul_of_nonneg_left (hv_err t) (hp_nn t)
  have hb2 : ‖p_self • (v_self - v_self_bar)‖ ≤ p_self * (L_V * δ_h) := by
    rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg hps_nn]
    exact mul_le_mul_of_nonneg_left hvs_err hps_nn
  have hb3 : ‖∑ t : Fin T_past, (p t - p_bar t) • v_bar t‖ ≤
      ∑ t : Fin T_past, ε_P t * ‖v_bar t‖ := by
    calc ‖∑ t : Fin T_past, (p t - p_bar t) • v_bar t‖
        ≤ ∑ t : Fin T_past, ‖(p t - p_bar t) • v_bar t‖ := norm_sum_le _ _
      _ ≤ ∑ t : Fin T_past, ε_P t * ‖v_bar t‖ := by
          refine Finset.sum_le_sum fun t _ => ?_
          rw [norm_smul, Real.norm_eq_abs]
          exact mul_le_mul_of_nonneg_right (hp_err t) (norm_nonneg _)
  have hb4 : ‖(p_self - p_self_bar) • v_self_bar‖ ≤ ε_P_self * ‖v_self_bar‖ := by
    rw [norm_smul, Real.norm_eq_abs]
    exact mul_le_mul_of_nonneg_right hps_err (norm_nonneg _)
  have htri_top := norm_add_le
    ((∑ t : Fin T_past, p t • (v t - v_bar t)) + p_self • (v_self - v_self_bar))
    ((∑ t : Fin T_past, (p t - p_bar t) • v_bar t) + (p_self - p_self_bar) • v_self_bar)
  have htri_l := norm_add_le
    (∑ t : Fin T_past, p t • (v t - v_bar t)) (p_self • (v_self - v_self_bar))
  have htri_r := norm_add_le
    (∑ t : Fin T_past, (p t - p_bar t) • v_bar t) ((p_self - p_self_bar) • v_self_bar)
  linarith

end CausalKVHorizonPropagation

/-! ## Section 3: Inductive `S`-Step Autoregressive Rollout & Multi-Step Surgery (`ENS59–ENS60`) -/

section InductiveAutoregressiveRollout

private lemma fin_prefix_strong_induction_eq
    {E Y : Type*} [DecidableEq Y] {S : ℕ}
    (z : Fin S → (Fin S → Y) → Y → E → ℝ)
    (f w_target : Fin S → Y) (x : E)
    (hstep : ∀ s : Fin S, ∀ y : Y, IsStrictWinner (z s f) y x → f s = y)
    (hcert : ∀ s : Fin S, (∀ t : Fin S, t < s → f t = w_target t) →
      IsStrictWinner (z s f) (w_target s) x) :
    f = w_target := by
  have h_nat : ∀ n : ℕ, ∀ s : Fin S, s.1 = n → f s = w_target s := by
    intro n
    induction n using Nat.strong_induction_on with
    | h n ih =>
      intro s hs
      have hprev : ∀ t : Fin S, t < s → f t = w_target t := fun t ht =>
        ih t.1 (by omega) t rfl
      exact hstep s (w_target s) (hcert s hprev)
  exact funext fun s => h_nat s.1 s rfl

/-- **Inductive `S`-Step Autoregressive Rollout Exact Sequence Theorem (`ENS59a`):**
prefix-conditioned `IsStrictWinner` certificates across `s : Fin S` lock both `traj_micro` and
`traj_host` onto the exact same `S`-token sequence `w_star` across `closedBall c₀ r₀`. -/
theorem inductive_multistep_autoregressive_rollout_exact_sequence
    {E Y : Type*} [NormedAddCommGroup E] [DecidableEq Y]
    {S : ℕ} (z_host z_micro : Fin S → (Fin S → Y) → Y → E → ℝ)
    (traj_host traj_micro : E → Fin S → Y)
    (w_star : Fin S → Y) (c₀ : E) (r₀ : ℝ)
    (hstep_host : ∀ x ∈ Metric.closedBall c₀ r₀, ∀ s : Fin S, ∀ y : Y,
      IsStrictWinner (z_host s (traj_host x)) y x → traj_host x s = y)
    (hstep_micro : ∀ x ∈ Metric.closedBall c₀ r₀, ∀ s : Fin S, ∀ y : Y,
      IsStrictWinner (z_micro s (traj_micro x)) y x → traj_micro x s = y)
    (hcert_host : ∀ x ∈ Metric.closedBall c₀ r₀, ∀ s : Fin S,
      (∀ t : Fin S, t < s → traj_host x t = w_star t) →
        IsStrictWinner (z_host s (traj_host x)) (w_star s) x)
    (hcert_micro : ∀ x ∈ Metric.closedBall c₀ r₀, ∀ s : Fin S,
      (∀ t : Fin S, t < s → traj_micro x t = w_star t) →
        IsStrictWinner (z_micro s (traj_micro x)) (w_star s) x) :
    ∀ x ∈ Metric.closedBall c₀ r₀,
      traj_micro x = w_star ∧ traj_host x = w_star ∧ traj_micro x = traj_host x := by
  intro x hx
  have hm : traj_micro x = w_star :=
    fin_prefix_strong_induction_eq z_micro (traj_micro x) w_star x
      (hstep_micro x hx) (hcert_micro x hx)
  have hh : traj_host x = w_star :=
    fin_prefix_strong_induction_eq z_host (traj_host x) w_star x
      (hstep_host x hx) (hcert_host x hx)
  exact ⟨hm, hh, hm.trans hh.symm⟩

/-- **Global Exactness of `OUT_OF_ATLAS`-Guarded Multi-Step Micro-Automaton (`ENS59b`):**
routing in-chart prompts to a certified `S`-step micro-automaton `A_chart m` and `OUT_OF_ATLAS`
prompts to the host `S`-step rollout `traj_host` reproduces `traj_host x` across all `x : E`. -/
theorem speculative_multistep_automaton_guard_exact
    {E Y M : Type*} {S : ℕ}
    (traj_host : E → Fin S → Y) (A_chart : M → E → Fin S → Y)
    (Ω : M → Set E) (M_charts : Finset M)
    (hcert : ∀ m ∈ M_charts, ∀ z ∈ Ω m, A_chart m z = traj_host z)
    (dispatch_seq : E → Fin S → Y) (x : E)
    (hin : (∃ m ∈ M_charts, x ∈ Ω m) →
      ∃ m ∈ M_charts, x ∈ Ω m ∧ dispatch_seq x = A_chart m x)
    (hout : (¬ ∃ m ∈ M_charts, x ∈ Ω m) → dispatch_seq x = traj_host x) :
    dispatch_seq x = traj_host x :=
  speculative_atlas_guard_exact traj_host A_chart Ω M_charts hcert dispatch_seq x hin hout

/-- **Multi-Step Causal Trajectory Surgery & Protected Rollout Shield (`ENS60`):**
flipping Step `0` (`w_new 0 ≠ w_old 0`) steers the entire `S`-token trajectory onto `w_new` across
`closedBall c_act r_act` while preserving every protected ball's `S`-token trajectory identically. -/
theorem multistep_causal_trajectory_flip_and_protected_invariance
    {E Y ι : Type*} [NormedAddCommGroup E] [DecidableEq Y]
    {S : ℕ} (hS : 0 < S)
    (z_edit : Fin S → (Fin S → Y) → Y → E → ℝ)
    (traj_base traj_edit : E → Fin S → Y)
    (c_act : E) (r_act : ℝ) (w_old w_new : Fin S → Y)
    (S_prot : Finset ι) (c_prot : ι → E) (r_prot : ι → ℝ) (w_prot : ι → Fin S → Y)
    (hdiff0 : w_new ⟨0, hS⟩ ≠ w_old ⟨0, hS⟩)
    (hstep_edit : ∀ x : E, ∀ s : Fin S, ∀ y : Y,
      IsStrictWinner (z_edit s (traj_edit x)) y x → traj_edit x s = y)
    (hact_base : ∀ x ∈ Metric.closedBall c_act r_act, traj_base x = w_old)
    (hact_steer : ∀ x ∈ Metric.closedBall c_act r_act, ∀ s : Fin S,
      (∀ t : Fin S, t < s → traj_edit x t = w_new t) →
        IsStrictWinner (z_edit s (traj_edit x)) (w_new s) x)
    (hprot_base : ∀ i ∈ S_prot, ∀ x ∈ Metric.closedBall (c_prot i) (r_prot i),
      traj_base x = w_prot i)
    (hprot_shield : ∀ i ∈ S_prot, ∀ x ∈ Metric.closedBall (c_prot i) (r_prot i), ∀ s : Fin S,
      (∀ t : Fin S, t < s → traj_edit x t = w_prot i t) →
        IsStrictWinner (z_edit s (traj_edit x)) (w_prot i s) x) :
    (∀ x ∈ Metric.closedBall c_act r_act,
      traj_edit x = w_new ∧ traj_edit x ≠ traj_base x) ∧
    (∀ i ∈ S_prot, ∀ x ∈ Metric.closedBall (c_prot i) (r_prot i),
      traj_edit x = traj_base x) := by
  refine ⟨fun x hx => ?_, fun i hi x hx => ?_⟩
  · have hed : traj_edit x = w_new :=
      fin_prefix_strong_induction_eq z_edit (traj_edit x) w_new x
        (hstep_edit x) (hact_steer x hx)
    refine ⟨hed, ?_⟩
    intro heq
    have h0 : w_new ⟨0, hS⟩ = w_old ⟨0, hS⟩ := by
      have hcomb : w_new = w_old := hed.symm.trans (heq.trans (hact_base x hx))
      exact congrFun hcomb ⟨0, hS⟩
    exact hdiff0 h0
  · have hed_p : traj_edit x = w_prot i :=
      fin_prefix_strong_induction_eq z_edit (traj_edit x) (w_prot i) x
        (hstep_edit x) (hprot_shield i hi x hx)
    exact hed_p.trans (hprot_base i hi x hx).symm

end InductiveAutoregressiveRollout

end

end AlgebraicInference.Rollout.AutoregressiveArgmaxResetAndKVHorizon
