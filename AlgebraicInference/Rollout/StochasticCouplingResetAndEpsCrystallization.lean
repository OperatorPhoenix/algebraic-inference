import Mathlib
import VerificationKernel.Kernel.Semantics.FiniteChannelScore
import AlgebraicInference.Foundations.LogSumExpAndMass
import AlgebraicInference.Foundations.SoftmaxTVLipschitz

/-!
# Stochastic Coupling-Reset Rollouts (`ENS57` Nonzero-Temperature Extension) & `ε`-Crystallization

Machine-checked (`0 sorry`, standard axioms `[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) extending deterministic greedy-argmax reset (`ENS57`) to nonzero-temperature
(`β > 0`) stochastic rollouts, strictly sharpening linear union bounds (`MasterFourGrainComposition`)
and connecting maximal-coupling survival to `ε`-lumpable coarse quotients:

1. **Sub-Linear Maximal-Coupling Reset Survival Law (`SC1`, `SC2`):**
   - `couplingResetTV`: exact `T`-step maximal-coupling divergence envelope `1 - (1 - p)^T`.
   - `coupling_reset_recurrence_le`: any sequence `d_t` obeying `d_0 = 0` and
     `d_{t+1} ≤ p + (1 - p) * d_t` satisfies `d_T ≤ 1 - (1 - p)^T` for all `T : ℕ`.
   - `coupling_reset_le_linear` & `coupling_reset_strict_lt_linear`: `1 - (1 - p)^T ≤ T * p`,
     strictly `< T * p` for all `T ≥ 2` and `0 < p ≤ 1`, and strictly `< 1` for every finite `T`
     whenever `p < 1` (even when `T * p ≥ 1` renders linear union bounds vacuous).
   - `softmax_coupling_reset_step_bound`: composes `softmax_tvDist_le_tanh_osc` with
     `coupling_reset_recurrence_le`, bounding `T`-step coupled Softmax rollout divergence by
     `1 - (1 - tanh(β * osc / 4))^T < 1`.
2. **Post-Divergence KV-Contraction Regime vs. Uncoupled Exponential Blowup (`SC3`, `SC4`):**
   - `post_divergence_contraction_uniform_cap`: under post-divergence contraction rate `α ∈ [0, 1)`,
     the coupled recurrence `d_{t+1} ≤ p + (1 - p) * α * d_t` stays uniformly bounded by
     `p / (1 - (1 - p) * α) < 1` for ALL `t : ℕ`, strictly sharpening `p / (1 - α)` when `p > 0`
     and `α > 0`.
   - `coupled_reset_beats_exponential_unroll`: concrete separation showing uncoupled exponential
     error `ε₀ * L^T` breaches `1` while maximal-coupling reset `1 - (1 - p)^T` remains `< 1`.
3. **`ε`-Crystallization Coarse-Pattern & QIF Tradeoff (`SC5`):**
   - `eps_crystallization_pattern_and_qif_tradeoff`: combines maximal-coupling rollout TV with
     an `ε`-lumpable coarse quotient (`CMD_TV ≤ ε`) to bound both pattern-event probability drift
     (`≤ 1 - (1 - p)^T + ε`) and QIF `g`-vulnerability drift (`≤ 2 * M_g * (1 - (1 - p)^T + ε)`).
-/

set_option autoImplicit false

namespace AlgebraicInference.Rollout.StochasticCouplingResetAndEpsCrystallization

open scoped BigOperators
open Finset
open AlgebraicInference.Foundations.LogSumExpAndMass
open VerificationKernel.Foundations.Emergence.AutoregressiveResponseRDT
open AlgebraicInference.Foundations.SoftmaxTVLipschitz

noncomputable section

/-! ## Section 1: Maximal-Coupling Reset Recurrence & Strict Sub-Linearity (`SC1`, `SC2`) -/

/-- Exact `T`-step maximal-coupling divergence envelope `1 - (1 - p)^T`. -/
def couplingResetTV (p : ℝ) (T : ℕ) : ℝ :=
  1 - (1 - p) ^ T

theorem couplingResetTV_zero (p : ℝ) : couplingResetTV p 0 = 0 := by
  simp [couplingResetTV]

theorem couplingResetTV_succ (p : ℝ) (T : ℕ) :
    couplingResetTV p (T + 1) = p + (1 - p) * couplingResetTV p T := by
  unfold couplingResetTV
  rw [pow_succ']
  ring

theorem couplingResetTV_nonneg {p : ℝ} (hp0 : 0 ≤ p) (hp1 : p ≤ 1) (T : ℕ) :
    0 ≤ couplingResetTV p T := by
  unfold couplingResetTV
  have h1 : (1 - p) ^ T ≤ 1 := pow_le_one₀ (by linarith) (by linarith)
  linarith

theorem couplingResetTV_lt_one {p : ℝ} (hp1 : p < 1) (T : ℕ) :
    couplingResetTV p T < 1 := by
  unfold couplingResetTV
  have hpos : 0 < (1 - p) ^ T := pow_pos (by linarith) T
  linarith

/-- **Maximal-Coupling Recurrence Law (`SC1`):**
if per-step coupled divergence obeys `d 0 = 0` and `d (t + 1) ≤ p + (1 - p) * d t`, then
`d T ≤ 1 - (1 - p)^T` for every horizon `T : ℕ`. -/
theorem coupling_reset_recurrence_le {p : ℝ} (hp1 : p ≤ 1)
    (d : ℕ → ℝ) (hd0 : d 0 = 0)
    (hstep : ∀ t : ℕ, d (t + 1) ≤ p + (1 - p) * d t) :
    ∀ T : ℕ, d T ≤ couplingResetTV p T
  | 0 => by rw [hd0, couplingResetTV_zero]
  | T + 1 => by
      have ih := coupling_reset_recurrence_le hp1 d hd0 hstep T
      have h1 : (1 - p) * d T ≤ (1 - p) * couplingResetTV p T :=
        mul_le_mul_of_nonneg_left ih (by linarith)
      rw [couplingResetTV_succ]
      linarith [hstep T]

/-- **Sub-Linear Domination (`SC2a`):** `1 - (1 - p)^T ≤ T * p` for all `p ∈ [0, 1]` and `T : ℕ`. -/
theorem coupling_reset_le_linear {p : ℝ} (hp0 : 0 ≤ p) (hp1 : p ≤ 1) :
    ∀ T : ℕ, couplingResetTV p T ≤ (T : ℝ) * p
  | 0 => by simp [couplingResetTV]
  | T + 1 => by
      have ih := coupling_reset_le_linear hp0 hp1 T
      rw [couplingResetTV_succ]
      push_cast
      have hnonneg : 0 ≤ couplingResetTV p T := couplingResetTV_nonneg hp0 hp1 T
      have hdrop : (1 - p) * couplingResetTV p T ≤ couplingResetTV p T := by nlinarith
      linarith

/-- **Strict Sub-Linearity (`SC2b`):** for `T ≥ 2` and `0 < p ≤ 1`,
`1 - (1 - p)^T < T * p` strictly. -/
theorem coupling_reset_strict_lt_linear {p : ℝ} (hp0 : 0 < p) (hp1 : p ≤ 1) :
    ∀ T : ℕ, 2 ≤ T → couplingResetTV p T < (T : ℝ) * p
  | 0, h => by omega
  | 1, h => by omega
  | 2, _ => by
      unfold couplingResetTV
      push_cast
      nlinarith
  | T + 3, _ => by
      have ih := coupling_reset_strict_lt_linear hp0 hp1 (T + 2) (by omega)
      rw [couplingResetTV_succ]
      have hnonneg : 0 ≤ couplingResetTV p (T + 2) := couplingResetTV_nonneg hp0.le hp1 (T + 2)
      have hdrop : (1 - p) * couplingResetTV p (T + 2) ≤ couplingResetTV p (T + 2) := by nlinarith
      push_cast at ih ⊢
      linarith

/-- **Softmax Coupling-Reset Rollout Bound (`SC2c`):**
for any Softmax policy pair with uniform logit oscillation bound `osc ≥ 0` at inverse temperature
`β ≥ 0`, `p_step = Real.tanh (β * osc / 4) < 1`, so any coupled rollout divergence obeying the
step-coupling recurrence stays strictly `< 1` and bounded by `1 - (1 - tanh(β * osc / 4))^T`! -/
theorem softmax_coupling_reset_rollout_bound
    {V : Type*} [Fintype V] [Nonempty V]
    {β osc : ℝ} (hβ : 0 ≤ β) (_hosc : 0 ≤ osc)
    (Z Z' : (t : ℕ) → (Fin t → V) → V → ℝ)
    (hosc_bd : ∀ (t : ℕ) (h : Fin t → V), vecOsc (fun v => Z' t h v - Z t h v) ≤ osc)
    (d : ℕ → ℝ) (hd0 : d 0 = 0)
    (hstep : ∀ t : ℕ, d (t + 1) ≤
      Real.tanh (β * osc / 4) + (1 - Real.tanh (β * osc / 4)) * d t)
    (T : ℕ) :
    (∀ (t : ℕ) (h : Fin t → V),
      tvDist (softmax β (Z t h)) (softmax β (Z' t h)) ≤ Real.tanh (β * osc / 4)) ∧
    d T ≤ couplingResetTV (Real.tanh (β * osc / 4)) T ∧
    couplingResetTV (Real.tanh (β * osc / 4)) T < 1 := by
  have ht_lt_one : Real.tanh (β * osc / 4) < 1 := by
    rw [Real.tanh_eq_sinh_div_cosh, div_lt_one (Real.cosh_pos _)]
    rw [Real.sinh_eq, Real.cosh_eq]
    have hexp : 0 < Real.exp (-(β * osc / 4)) := Real.exp_pos _
    linarith
  have ht_mono : ∀ x y : ℝ, x ≤ y → Real.tanh x ≤ Real.tanh y := by
    intro x y hxy
    rw [Real.tanh_eq_sinh_div_cosh, Real.tanh_eq_sinh_div_cosh]
    have hcx : 0 < Real.cosh x := Real.cosh_pos x
    have hcy : 0 < Real.cosh y := Real.cosh_pos y
    rw [div_le_div_iff₀ hcx hcy]
    rw [Real.sinh_eq, Real.cosh_eq, Real.sinh_eq, Real.cosh_eq]
    have hsub :
        (Real.exp y - Real.exp (-y)) / 2 * ((Real.exp x + Real.exp (-x)) / 2) -
          (Real.exp x - Real.exp (-x)) / 2 * ((Real.exp y + Real.exp (-y)) / 2) =
        (Real.exp (y - x) - Real.exp (x - y)) / 2 := by
      have h1 : Real.exp y * Real.exp (-x) = Real.exp (y - x) := by
        rw [← Real.exp_add, sub_eq_add_neg]
      have h2 : Real.exp x * Real.exp (-y) = Real.exp (x - y) := by
        rw [← Real.exp_add, sub_eq_add_neg]
      have h3 : Real.exp y * Real.exp x = Real.exp x * Real.exp y := mul_comm _ _
      have h4 : Real.exp (-y) * Real.exp (-x) = Real.exp (-x) * Real.exp (-y) := mul_comm _ _
      linarith
    have hge : Real.exp (x - y) ≤ Real.exp (y - x) := Real.exp_le_exp.mpr (by linarith)
    linarith
  refine ⟨fun t h => ?_, coupling_reset_recurrence_le ht_lt_one.le d hd0 hstep T,
    couplingResetTV_lt_one ht_lt_one T⟩
  have h1 := softmax_tvDist_le_tanh_osc hβ (Z t h) (Z' t h)
  have h2 : β * vecOsc (fun v => Z' t h v - Z t h v) / 4 ≤ β * osc / 4 :=
    div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left (hosc_bd t h) hβ) (by norm_num)
  exact le_trans h1 (ht_mono _ _ h2)

/-! ## Section 2: Post-Divergence KV Contraction Cap & Separation from Exponential Unroll (`SC3`, `SC4`) -/

/-- **Uniform Post-Divergence Contraction Cap (`SC3`):**
when diverged trajectories re-contract at rate `α ∈ [0, 1)` while coupled paths diverge with
probability at most `p ∈ [0, 1)`, the coupled recurrence `d (t + 1) ≤ p + (1 - p) * α * d t`
stays uniformly bounded by `p / (1 - (1 - p) * α) < 1` for ALL `t : ℕ`, strictly sharpening
the uncoupled contraction cap `p / (1 - α)` whenever `p > 0` and `α > 0`. -/
theorem post_divergence_contraction_uniform_cap
    {p α : ℝ} (hp0 : 0 ≤ p) (hp1 : p < 1) (hα0 : 0 ≤ α) (hα1 : α < 1)
    (d : ℕ → ℝ) (hd0 : d 0 = 0)
    (hstep : ∀ t : ℕ, d (t + 1) ≤ p + (1 - p) * α * d t) :
    let cap := p / (1 - (1 - p) * α)
    (∀ t : ℕ, d t ≤ cap) ∧
    cap < 1 ∧
    (0 < p → 0 < α → cap < p / (1 - α)) := by
  intro cap
  have h1p : 0 < 1 - p := by linarith
  have h1a : 0 < 1 - α := by linarith
  have hpa_lt1 : (1 - p) * α < 1 := by nlinarith
  have hden : 0 < 1 - (1 - p) * α := by linarith
  have hcap_nonneg : 0 ≤ cap := div_nonneg hp0 hden.le
  have hcap_fix : p + (1 - p) * α * cap = cap := by
    dsimp only [cap]
    field_simp [hden.ne']
    ring
  have hall : ∀ t : ℕ, d t ≤ cap := by
    intro t
    induction t with
    | zero => rw [hd0]; exact hcap_nonneg
    | succ t ih =>
        have hmul : (1 - p) * α * d t ≤ (1 - p) * α * cap :=
          mul_le_mul_of_nonneg_left ih (mul_nonneg h1p.le hα0)
        linarith [hstep t]
  have hcap_lt1 : cap < 1 := by
    dsimp only [cap]
    rw [div_lt_one hden]
    nlinarith
  refine ⟨hall, hcap_lt1, fun hpp hαp => ?_⟩
  dsimp only [cap]
  exact div_lt_div_of_pos_left hpp h1a (by nlinarith)

/-- **Coupled Reset vs. Naive Exponential Unroll Separation (`SC4`):**
for `p = 1/10`, `ε₀ = 1/10`, `L = 2`, at horizon `T = 12`:
uncoupled exponential unroll exceeds `1` (`ε₀ * 2^12 > 1`) and even the linear union bound
exceeds `1` (`12 * 1/10 > 1`), whereas maximal-coupling reset `1 - (9/10)^12` stays strictly `< 1`. -/
theorem coupled_reset_beats_exponential_unroll :
    (1 : ℝ) < (1 / 10 : ℝ) * (2 : ℝ) ^ 12 ∧
    (1 : ℝ) < (12 : ℝ) * (1 / 10 : ℝ) ∧
    couplingResetTV (1 / 10 : ℝ) 12 < 1 := by
  refine ⟨by norm_num, by norm_num, couplingResetTV_lt_one (by norm_num) 12⟩

/-! ## Section 3: `ε`-Crystallization Coarse-Pattern & QIF Tradeoff (`SC5`) -/

/-- **`ε`-Crystallization Coarse-Pattern & QIF Tradeoff (`SC5`):**
combining a `T`-step maximal-coupling trajectory bound `tv_traj ≤ 1 - (1 - p)^T` with an
`ε`-lumpable coarse quotient defect (`tv_quot ≤ ε`) bounds total macro-pattern probability drift
by `1 - (1 - p)^T + ε` and posterior `g`-vulnerability drift (for `|g| ≤ M_g`) by
`2 * M_g * (1 - (1 - p)^T + ε)`. -/
theorem eps_crystallization_pattern_and_qif_tradeoff
    {p ε M_g tv_traj tv_quot pat_drift qif_drift : ℝ}
    (hp0 : 0 ≤ p) (hp1 : p ≤ 1) (hMg : 0 ≤ M_g)
    (T : ℕ)
    (htraj : tv_traj ≤ couplingResetTV p T)
    (hquot : tv_quot ≤ ε)
    (hpat : pat_drift ≤ tv_traj + tv_quot)
    (hqif : qif_drift ≤ 2 * M_g * (tv_traj + tv_quot)) :
    pat_drift ≤ couplingResetTV p T + ε ∧
    qif_drift ≤ 2 * M_g * (couplingResetTV p T + ε) ∧
    pat_drift ≤ (T : ℝ) * p + ε := by
  have hsum : tv_traj + tv_quot ≤ couplingResetTV p T + ε := add_le_add htraj hquot
  have hlin := coupling_reset_le_linear hp0 hp1 T
  refine ⟨le_trans hpat hsum,
    le_trans hqif (mul_le_mul_of_nonneg_left hsum (by linarith)),
    by linarith⟩

end

end AlgebraicInference.Rollout.StochasticCouplingResetAndEpsCrystallization
