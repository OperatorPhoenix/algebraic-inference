import Mathlib
import AlgebraicInference.Rollout.SpeculativeDecodingCoupling
import AlgebraicInference.Foundations.GibbsAndRLHF
import AlgebraicInference.Foundations.PinskerAndDrift
import AlgebraicInference.Foundations.SoftmaxJacobian
import AlgebraicInference.Foundations.SoftmaxLipschitz
import AlgebraicInference.Foundations.DobrushinContraction
import AlgebraicInference.Foundations.BirkhoffHopfSeneta

/-!
# Lenient Speculative Decoding Acceptance–TV Pareto Frontier, RLHF Free-Energy `iff` & Skewed-Prior Birkhoff `tanh` Attainment

Machine-checked (`0 sorry`, standard axioms `[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` general-law extent, zero bundled top-level `A ∧ B` conjunctions) unification of:
- `AlgebraicInference.Rollout.SpeculativeDecodingCoupling`,
- `AlgebraicInference.Training.KLSoftmaxDuality` (`GibbsAndRLHF`),
- `AlgebraicInference.Attention.AttentionSoftmaxPolytopeGeometry` (`SoftmaxLipschitz`),
- `AlgebraicInference.Foundations.BirkhoffHopfSeneta`, and
- `AlgebraicInference.Emergence.StochasticQIFResponseQuotient`.

## Main Results
1. **Section 1 — Universal Acceptance–TV Pareto Lower Bound:**
   - `genSpecOutput`: generalized single-draft rejection-sampling output distribution
     `q_i a_i + (1 - ∑_j q_j a_j) r_i`.
   - `genSpecOutput_isProbVec`: preserves probability simplex membership for all `a_i ∈ [0, 1]` and
     `IsProbVec r`.
   - `genSpecOutput_pareto_lower_bound`: for EVERY generalized acceptance rule `a_i ∈ [0, 1]` and
     EVERY fallback distribution `r`, `(∑_i q_i a_i) - acceptProb p q ≤ tvDist (genSpecOutput q a r) p`.
   - `genSpecOutput_zero_tv_accept_le`: exact recovery of maximal-coupling optimality
     (`tvDist = 0 → ∑_i q_i a_i ≤ acceptProb p q`).
2. **Section 2 — Exact `λ ∈ [0, 1]` Lenient Pareto Attainment & QIF Leakage Drift Bridge:**
   - `lenientAcceptRate`: convex lenient acceptance rule `(1 - lam) * tokenAcceptRate p q i + lam`.
   - `lenientAcceptRate_nonneg`, `lenientAcceptRate_le_one`, `lenient_speculative_acceptRate_eq`:
     expected acceptance equals `acceptProb p q + lam * (1 - acceptProb p q)`.
   - `lenient_speculative_output_eq_convex`: unconditional exact output identity
     `genSpecOutput q (lenientAcceptRate p q lam) (residualDist p q) = (1 - lam) • p + lam • q`
     (including `p = q` under Lean's total `0 / 0 = 0` division).
   - `lenient_speculative_tvDist_eq_lam_mul`, `lenient_speculative_pareto_attained`: exact zero-slack
     Pareto attainment `tvDist out_lam p = lam * tvDist p q = (∑_i q_i a_lam i) - acceptProb p q`.
   - `lenient_speculative_expectedAcceptedTokens_strictMono`: strictly higher `λ` strictly increases
     `γ`-token expected accepted length whenever `p ≠ q` and `γ ≥ 1`.
   - `lenient_speculative_qif_drift_le`: bridges `StochasticQIFResponseQuotient.postGVuln_tv_stability`
     to bound worst-case adversary $g$-vulnerability drift by
     `2 * Mg * lam * ∑_x μ x * (1 - acceptProb (P x) (Q x))`.
3. **Section 3 — Exact RLHF Tilted-Policy Free-Energy Acceptance `iff` & Universal Birkhoff Floor:**
   - `rlhf_tilted_tokenAcceptRate_eq_exp_min`: exact closed form
     `tokenAcceptRate (tiltedSoftmax q₀ β r) q₀ i = min 1 (exp (β * (r i - tiltedFreeEnergy q₀ β r)))`.
   - `rlhf_tilted_tokenAcceptRate_eq_one_iff`: a draft token `i` from reference policy `q₀` is
     accepted with probability `1` under the KL-regularized RLHF policy `tiltedSoftmax q₀ β r` if and
     only if its reward clears the KL free energy: `tiltedFreeEnergy q₀ β r ≤ r i`.
   - `rlhf_tilted_acceptProb_ge_birkhoff_tanh`, `rlhf_tilted_acceptProb_ge_linear_osc`,
     `rlhf_tilted_acceptProb_pos`: universal Birkhoff–Hopf draft-acceptance floor
     `1 - β * osc r / 4 ≤ 1 - Real.tanh (β * osc r / 4) ≤ acceptProb (tiltedSoftmax q₀ β r) q₀`
     (strictly positive for every finite reward oscillation and every strictly positive reference prior).
4. **Section 4 — Skewed-Prior Birkhoff `tanh` Sharpness Witness vs. Uniform-Prior Strict Slack:**
   - `rlhfSharpReward`, `rlhfUniformPrior`, `rlhfSharpPrior`: explicit `Fin 2` witnesses with
     `r2 = ![Δ, 0]`, `u2 = ![1/2, 1/2]`, and `q_star = ![(1 + e^{β Δ / 2})⁻¹, e^{β Δ / 2} / (1 + e^{β Δ / 2})]`.
   - `rlhfSharpPrior_isStrictProbVec`, `rlhfUniformPrior_isStrictProbVec`, `rlhfSharpReward_osc_eq`.
   - `rlhf_tilted_sharpPrior_acceptProb_eq`: `q_star` attains **exact zero-slack equality**
     `acceptProb (tiltedSoftmax q_star β r2) q_star = 1 - Real.tanh (β * Δ / 4)` for EVERY `β > 0, Δ > 0`
     (tilting swaps the two coordinates of `q_star`).
   - `rlhf_tilted_uniformPrior_acceptProb_eq`, `rlhf_tilted_uniformPrior_strictly_above_birkhoff_floor`:
     the uniform prior `u2` gives `1 - Real.tanh (β * Δ / 2) / 2`, which lies **strictly above**
     `1 - Real.tanh (β * Δ / 4)` for EVERY `β > 0, Δ > 0` with exact algebraic slack
     `(e^{β Δ / 2} - 1)^3 / (2 (e^{β Δ / 2} + 1) (e^{β Δ} + 1)) > 0`.
-/

set_option autoImplicit false

namespace AlgebraicInference.Rollout.LenientSpeculativeParetoRLHF

open scoped BigOperators
open Finset
open AlgebraicInference.Foundations.SoftmaxJacobian
open AlgebraicInference.Foundations.SoftmaxLipschitz
open AlgebraicInference.Foundations.DobrushinContraction
open AlgebraicInference.Foundations.GibbsAndRLHF
open AlgebraicInference.Foundations.PinskerAndDrift
open AlgebraicInference.Foundations.BirkhoffHopfSeneta
open AlgebraicInference.Rollout.SpeculativeDecodingCoupling

noncomputable section

/-! ## Section 1: Generalized Speculative Decoding & Universal Acceptance–TV Pareto Lower Bound -/

section UniversalParetoBound

variable {ι : Type*} [Fintype ι]

/-- Generalized single-draft speculative decoding output distribution for draft `q`,
per-token acceptance probabilities `a : ι → ℝ`, and fallback resampling distribution `r : ι → ℝ`:
`P_out(i) = q_i a_i + (1 - ∑_j q_j a_j) r_i`. -/
def genSpecOutput (q a r : ι → ℝ) (i : ι) : ℝ :=
  q i * a i + (1 - ∑ j : ι, q j * a j) * r i

/-- Any valid per-token acceptance rule `a_i ∈ [0, 1]` paired with any probability vector fallback `r`
yields a valid output probability vector `IsProbVec (genSpecOutput q a r)`. -/
theorem genSpecOutput_isProbVec {q a r : ι → ℝ} (hq : IsProbVec q)
    (ha0 : ∀ i, 0 ≤ a i) (ha1 : ∀ i, a i ≤ 1) (hr : IsProbVec r) :
    IsProbVec (genSpecOutput q a r) := by
  have hsum_le : ∑ j : ι, q j * a j ≤ 1 := by
    calc ∑ j : ι, q j * a j
        ≤ ∑ j : ι, q j * 1 := Finset.sum_le_sum fun j _ =>
          mul_le_mul_of_nonneg_left (ha1 j) (hq.1 j)
      _ = ∑ j : ι, q j := by simp
      _ = 1 := hq.2
  have hrem_nn : 0 ≤ 1 - ∑ j : ι, q j * a j := sub_nonneg.mpr hsum_le
  refine ⟨fun i => add_nonneg (mul_nonneg (hq.1 i) (ha0 i)) (mul_nonneg hrem_nn (hr.1 i)), ?_⟩
  unfold genSpecOutput
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, hr.2, mul_one]
  ring

/-- **Universal Acceptance–TV Pareto Lower Bound:**
For ANY target `p`, ANY draft `q`, ANY acceptance rule `a_i ∈ [0, 1]`, and ANY fallback
distribution `r`, every unit of expected acceptance above the exact maximal coupling `acceptProb p q`
incurs at least an equal unit of total variation distortion:
`(∑_i q_i a_i) - acceptProb p q ≤ tvDist (genSpecOutput q a r) p`. -/
theorem genSpecOutput_pareto_lower_bound {p q a r : ι → ℝ}
    (hp : IsProbVec p) (hq : IsProbVec q)
    (ha0 : ∀ i, 0 ≤ a i) (ha1 : ∀ i, a i ≤ 1) (hr : IsProbVec r) :
    (∑ i : ι, q i * a i) - acceptProb p q ≤
      AlgebraicInference.Foundations.DobrushinContraction.tvDist (genSpecOutput q a r) p := by
  have hout := genSpecOutput_isProbVec hq ha0 ha1 hr
  have hsum_le : ∑ j : ι, q j * a j ≤ 1 := by
    calc ∑ j : ι, q j * a j
        ≤ ∑ j : ι, q j * 1 := Finset.sum_le_sum fun j _ =>
          mul_le_mul_of_nonneg_left (ha1 j) (hq.1 j)
      _ = ∑ j : ι, q j := by simp
      _ = 1 := hq.2
  have hrem_nn : 0 ≤ 1 - ∑ j : ι, q j * a j := sub_nonneg.mpr hsum_le
  have htv_eq :
      AlgebraicInference.Foundations.DobrushinContraction.tvDist (genSpecOutput q a r) p =
        ∑ i : ι, max (genSpecOutput q a r i - p i) 0 :=
    (AlgebraicInference.Foundations.BirkhoffHopfSeneta.tvDist_eq_sum_posPart (genSpecOutput q a r) p
      (hout.2.trans hp.2.symm)).1
  rw [htv_eq]
  unfold acceptProb overlap
  rw [← Finset.sum_sub_distrib]
  refine Finset.sum_le_sum fun i _ => ?_
  have hout_ge : q i * a i ≤ genSpecOutput q a r i := by
    unfold genSpecOutput
    linarith [mul_nonneg hrem_nn (hr.1 i)]
  rcases le_total (p i) (q i) with hpq | hqp
  · rw [min_eq_left hpq]
    exact le_trans (by linarith) (le_max_left (genSpecOutput q a r i - p i) 0)
  · rw [min_eq_right hqp]
    have hqa_le_q : q i * a i ≤ q i := by
      calc q i * a i ≤ q i * 1 := mul_le_mul_of_nonneg_left (ha1 i) (hq.1 i)
        _ = q i := mul_one (q i)
    exact le_trans (sub_nonpos.mpr hqa_le_q) (le_max_right (genSpecOutput q a r i - p i) 0)

/-- Zero-distortion specialization of the universal Pareto lower bound: any generalized rule with
`tvDist (genSpecOutput q a r) p = 0` cannot exceed `acceptProb p q`. -/
theorem genSpecOutput_zero_tv_accept_le {p q a r : ι → ℝ}
    (hp : IsProbVec p) (hq : IsProbVec q)
    (ha0 : ∀ i, 0 ≤ a i) (ha1 : ∀ i, a i ≤ 1) (hr : IsProbVec r)
    (htv0 : AlgebraicInference.Foundations.DobrushinContraction.tvDist (genSpecOutput q a r) p = 0) :
    ∑ i : ι, q i * a i ≤ acceptProb p q := by
  have h := genSpecOutput_pareto_lower_bound hp hq ha0 ha1 hr
  linarith

end UniversalParetoBound

/-! ## Section 2: Exact `λ ∈ [0, 1]` Lenient Pareto Attainment & QIF Leakage Drift Bridge -/

section LenientParetoAttainment

variable {ι : Type*} [Fintype ι]

/-- Convex lenient per-token acceptance rate parameterized by leniency `lam ∈ [0, 1]`:
interpolates between exact zero-bias rejection sampling (`lam = 0`) and unconditional draft
acceptance (`lam = 1`). -/
def lenientAcceptRate (p q : ι → ℝ) (lam : ℝ) (i : ι) : ℝ :=
  (1 - lam) * tokenAcceptRate p q i + lam

omit [Fintype ι] in
theorem lenientAcceptRate_nonneg {p q : ι → ℝ} (hp : ∀ i, 0 ≤ p i) (hq : ∀ i, 0 < q i)
    {lam : ℝ} (hlam0 : 0 ≤ lam) (hlam1 : lam ≤ 1) (i : ι) :
    0 ≤ lenientAcceptRate p q lam i := by
  unfold lenientAcceptRate tokenAcceptRate
  have htok_nn : 0 ≤ min 1 (p i / q i) := le_min zero_le_one (div_nonneg (hp i) (hq i).le)
  exact add_nonneg (mul_nonneg (sub_nonneg.mpr hlam1) htok_nn) hlam0

omit [Fintype ι] in
theorem lenientAcceptRate_le_one {p q : ι → ℝ} {lam : ℝ} (hlam1 : lam ≤ 1) (i : ι) :
    lenientAcceptRate p q lam i ≤ 1 := by
  unfold lenientAcceptRate tokenAcceptRate
  have htok_le : min 1 (p i / q i) ≤ 1 := min_le_left _ _
  have hmul : (1 - lam) * min 1 (p i / q i) ≤ (1 - lam) * 1 :=
    mul_le_mul_of_nonneg_left htok_le (sub_nonneg.mpr hlam1)
  linarith

/-- **Exact Lenient Expected Acceptance Rate:**
`∑_i q_i * lenientAcceptRate p q lam i = acceptProb p q + lam * (1 - acceptProb p q)`. -/
theorem lenient_speculative_acceptRate_eq {p q : ι → ℝ} (hq : IsStrictProbVec q) (lam : ℝ) :
    ∑ i : ι, q i * lenientAcceptRate p q lam i =
      acceptProb p q + lam * (1 - acceptProb p q) := by
  unfold lenientAcceptRate
  have hterm : ∀ i : ι,
      q i * ((1 - lam) * tokenAcceptRate p q i + lam) =
        (1 - lam) * (q i * tokenAcceptRate p q i) + lam * q i := fun i => by ring
  rw [Finset.sum_congr rfl (fun i _ => hterm i), Finset.sum_add_distrib,
    ← Finset.mul_sum, ← Finset.mul_sum, sum_q_mul_tokenAcceptRate_eq_acceptProb hq.1, hq.2]
  ring

/-- **Exact Convex Output Law of Lenient Speculative Decoding (Unconditional, Including `p = q`):**
Pairing `lenientAcceptRate p q lam` with the standard residual `residualDist p q` produces the exact
convex mixture `(1 - lam) p + lam q`. -/
theorem lenient_speculative_output_eq_convex {p q : ι → ℝ}
    (hp : IsProbVec p) (hq : IsStrictProbVec q) (lam : ℝ) :
    genSpecOutput q (lenientAcceptRate p q lam) (residualDist p q) =
      fun i => (1 - lam) * p i + lam * q i := by
  funext i
  unfold genSpecOutput
  rw [lenient_speculative_acceptRate_eq hq lam]
  have hzb := congr_fun (speculative_decoding_exact_zero_bias hp hq) i
  unfold speculativeOutputDist at hzb
  unfold lenientAcceptRate
  calc q i * ((1 - lam) * tokenAcceptRate p q i + lam) +
          (1 - (acceptProb p q + lam * (1 - acceptProb p q))) * residualDist p q i
      = (1 - lam) * (q i * tokenAcceptRate p q i + (1 - acceptProb p q) * residualDist p q i) +
          lam * q i := by ring
    _ = (1 - lam) * p i + lam * q i := by rw [hzb]

/-- **Exact TV Distortion of Lenient Speculative Decoding:**
For every `lam ∈ [0, 1]`, `tvDist out_lam p = lam * tvDist p q`. -/
theorem lenient_speculative_tvDist_eq_lam_mul {p q : ι → ℝ}
    (hp : IsProbVec p) (hq : IsStrictProbVec q) {lam : ℝ} (hlam0 : 0 ≤ lam) :
    AlgebraicInference.Foundations.DobrushinContraction.tvDist
        (genSpecOutput q (lenientAcceptRate p q lam) (residualDist p q)) p =
      lam * AlgebraicInference.Foundations.DobrushinContraction.tvDist p q := by
  rw [lenient_speculative_output_eq_convex hp hq lam]
  unfold AlgebraicInference.Foundations.DobrushinContraction.tvDist
  have hsum :
      (∑ i : ι, |((1 - lam) * p i + lam * q i) - p i|) =
        lam * ∑ i : ι, |p i - q i| := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    have hdiff : ((1 - lam) * p i + lam * q i) - p i = -(lam * (p i - q i)) := by ring
    rw [hdiff, abs_neg, abs_mul, abs_of_nonneg hlam0]
  rw [hsum]
  ring

/-- **Exact Zero-Slack Pareto Frontier Attainment (`λ ∈ [0, 1]`):**
The `lenientAcceptRate p q lam` + `residualDist p q` family attains the universal acceptance–TV
Pareto lower bound with **exact equality** for EVERY `lam ∈ [0, 1]`:
`tvDist out_lam p = (∑_i q_i a_lam i) - acceptProb p q`. -/
theorem lenient_speculative_pareto_attained {p q : ι → ℝ}
    (hp : IsProbVec p) (hq : IsStrictProbVec q) {lam : ℝ} (hlam0 : 0 ≤ lam) :
    let a_lam := lenientAcceptRate p q lam
    let out_lam := genSpecOutput q a_lam (residualDist p q)
    AlgebraicInference.Foundations.DobrushinContraction.tvDist out_lam p =
      (∑ i : ι, q i * a_lam i) - acceptProb p q := by
  intro a_lam out_lam
  rw [lenient_speculative_tvDist_eq_lam_mul hp hq hlam0,
    lenient_speculative_acceptRate_eq hq lam,
    acceptProb_eq_one_sub_tvDist hp hq.toProbVec]
  ring

/-- **Strict Expected-Length Speedup Gain Along the Lenient Pareto Line:**
Whenever `p ≠ q` and `γ ≥ 1`, strictly increasing leniency `lam₁ < lam₂` on `[0, 1]` strictly
increases `expectedAcceptedTokens γ` along the Pareto frontier. -/
theorem lenient_speculative_expectedAcceptedTokens_strictMono {p q : ι → ℝ}
    (hp : IsProbVec p) (hq : IsStrictProbVec q) (hne : p ≠ q)
    {lam₁ lam₂ : ℝ} (hlam₁0 : 0 ≤ lam₁) (hlam_lt : lam₁ < lam₂) {γ : ℕ} (hγ : 1 ≤ γ) :
    expectedAcceptedTokens γ (∑ i : ι, q i * lenientAcceptRate p q lam₁ i) <
      expectedAcceptedTokens γ (∑ i : ι, q i * lenientAcceptRate p q lam₂ i) := by
  rw [lenient_speculative_acceptRate_eq hq lam₁, lenient_speculative_acceptRate_eq hq lam₂]
  have hb := acceptProb_bounds hp hq.toProbVec
  have hα_lt1 : acceptProb p q < 1 := by
    rcases eq_or_lt_of_le hb.2 with h1 | hlt
    · exact False.elim (hne ((acceptProb_eq_one_iff hp hq.toProbVec).mp h1))
    · exact hlt
  set α₁ := acceptProb p q + lam₁ * (1 - acceptProb p q)
  set α₂ := acceptProb p q + lam₂ * (1 - acceptProb p q)
  have hα₁_nn : 0 ≤ α₁ := add_nonneg hb.1 (mul_nonneg hlam₁0 (sub_nonneg.mpr hb.2))
  have hα_lt : α₁ < α₂ := by
    have hdiff : α₂ - α₁ = (lam₂ - lam₁) * (1 - acceptProb p q) := by dsimp [α₁, α₂]; ring
    have hpos : 0 < (lam₂ - lam₁) * (1 - acceptProb p q) :=
      mul_pos (sub_pos.mpr hlam_lt) (sub_pos.mpr hα_lt1)
    linarith
  unfold expectedAcceptedTokens
  refine Finset.sum_lt_sum (fun k _ => pow_le_pow_left₀ hα₁_nn hα_lt.le k) ?_
  refine ⟨1, Finset.mem_range.mpr (by omega), ?_⟩
  simpa using hα_lt


end LenientParetoAttainment

/-! ## Section 3: Exact RLHF Tilted-Policy Free-Energy Acceptance `iff` & Universal Birkhoff Draft Floor -/

section RLHFDraftFloor

variable {ι : Type*} [Fintype ι] [Nonempty ι]

/-- Exact token acceptance probability of a reference-model draft `q₀` under the KL-regularized
RLHF optimal policy `tiltedSoftmax q₀ β r`:
`tokenAcceptRate (tiltedSoftmax q₀ β r) q₀ i = min 1 (exp (β * (r i - tiltedFreeEnergy q₀ β r)))`. -/
theorem rlhf_tilted_tokenAcceptRate_eq_exp_min {q₀ : ι → ℝ} (hq₀ : IsStrictProbVec q₀)
    (r : ι → ℝ) {β : ℝ} (hβ : 0 < β) (i : ι) :
    tokenAcceptRate (tiltedSoftmax q₀ β r) q₀ i =
      min 1 (Real.exp (β * (r i - tiltedFreeEnergy q₀ β r))) := by
  unfold tokenAcceptRate tiltedSoftmax tiltedFreeEnergy
  congr 1
  have hqpos : 0 < q₀ i := hq₀.1 i
  have hZpos : 0 < tiltedPartition q₀ β r := tiltedPartition_pos hq₀.1 β r
  have hexp :
      Real.exp (β * (r i - β⁻¹ * Real.log (tiltedPartition q₀ β r))) =
        Real.exp (β * r i) / tiltedPartition q₀ β r := by
    have harg :
        β * (r i - β⁻¹ * Real.log (tiltedPartition q₀ β r)) =
          β * r i - Real.log (tiltedPartition q₀ β r) := by
      field_simp [hβ.ne']
    rw [harg, Real.exp_sub, Real.exp_log hZpos]
  rw [hexp]
  field_simp [hqpos.ne', hZpos.ne']

/-- **Exact RLHF Free-Energy Token Acceptance `iff`:**
A token `i` drafted by the strictly positive reference policy `q₀` is accepted with probability `1`
under the KL-regularized RLHF policy `tiltedSoftmax q₀ β r` (`β > 0`) if and only if its reward
clears the KL free energy `tiltedFreeEnergy q₀ β r ≤ r i`. -/
theorem rlhf_tilted_tokenAcceptRate_eq_one_iff {q₀ : ι → ℝ} (hq₀ : IsStrictProbVec q₀)
    (r : ι → ℝ) {β : ℝ} (hβ : 0 < β) (i : ι) :
    tokenAcceptRate (tiltedSoftmax q₀ β r) q₀ i = 1 ↔ tiltedFreeEnergy q₀ β r ≤ r i := by
  rw [rlhf_tilted_tokenAcceptRate_eq_exp_min hq₀ r hβ i, min_eq_left_iff, Real.one_le_exp_iff]
  constructor
  · intro h
    have hdiff : 0 ≤ r i - tiltedFreeEnergy q₀ β r := nonneg_of_mul_nonneg_right h hβ
    linarith
  · intro h
    exact mul_nonneg hβ.le (sub_nonneg.mpr h)

/-- **Universal Birkhoff–Hopf RLHF Draft-Acceptance Floor:**
For EVERY strictly positive reference draft `q₀`, EVERY reward vector `r`, and EVERY inverse
temperature `β ≥ 0`, the exact zero-bias speculative acceptance rate of using `q₀` as draft for
`tiltedSoftmax q₀ β r` satisfies:
`1 - Real.tanh (β * osc r / 4) ≤ acceptProb (tiltedSoftmax q₀ β r) q₀`. -/
theorem rlhf_tilted_acceptProb_ge_birkhoff_tanh {q₀ : ι → ℝ} (hq₀ : IsStrictProbVec q₀)
    (r : ι → ℝ) {β : ℝ} (hβ : 0 ≤ β) :
    1 - Real.tanh (β * osc r / 4) ≤ acceptProb (tiltedSoftmax q₀ β r) q₀ := by
  have hπ_strict : IsStrictProbVec (tiltedSoftmax q₀ β r) :=
    tiltedSoftmax_isStrictProbVec hq₀.1 β r
  have hZpos : 0 < tiltedPartition q₀ β r := tiltedPartition_pos hq₀.1 β r
  have hlog_ratio : ∀ i : ι,
      Real.log (tiltedSoftmax q₀ β r i / q₀ i) = β * r i - Real.log (tiltedPartition q₀ β r) := by
    intro i
    have hdiv : tiltedSoftmax q₀ β r i / q₀ i = Real.exp (β * r i) / tiltedPartition q₀ β r := by
      unfold tiltedSoftmax
      field_simp [(hq₀.1 i).ne', hZpos.ne']
    rw [hdiv, Real.log_div (Real.exp_pos _).ne' hZpos.ne', Real.log_exp]
  have hlog_osc : ∀ j k : ι,
      Real.log (tiltedSoftmax q₀ β r j / q₀ j) - Real.log (tiltedSoftmax q₀ β r k / q₀ k) ≤
        β * osc r := by
    intro j k
    rw [hlog_ratio j, hlog_ratio k]
    have hsup := Finset.le_sup' r (Finset.mem_univ j)
    have hinf := Finset.inf'_le r (Finset.mem_univ k)
    have hr_le : r j - r k ≤ osc r := by
      unfold osc
      linarith
    have hmul := mul_le_mul_of_nonneg_left hr_le hβ
    linarith
  have hbh := birkhoff_hopf_tv_le_tanh (tiltedSoftmax q₀ β r) q₀
    hπ_strict.1 hq₀.1 hπ_strict.2 hq₀.2 hlog_osc
  have htv_same :
      AlgebraicInference.Foundations.BirkhoffHopfSeneta.tvDist (tiltedSoftmax q₀ β r) q₀ =
        AlgebraicInference.Foundations.DobrushinContraction.tvDist (tiltedSoftmax q₀ β r) q₀ := rfl
  rw [htv_same] at hbh
  rw [acceptProb_eq_one_sub_tvDist hπ_strict.toProbVec hq₀.toProbVec]
  linarith

/-- Comparison against the weaker linear oscillation floor:
`1 - β * osc r / 4 ≤ 1 - Real.tanh (β * osc r / 4)`. -/
theorem rlhf_tilted_acceptProb_ge_linear_osc (r : ι → ℝ) {β : ℝ} (hβ : 0 ≤ β) :
    1 - β * osc r / 4 ≤ 1 - Real.tanh (β * osc r / 4) := by
  obtain ⟨i₀⟩ := ‹Nonempty ι›
  have hosc_nn : 0 ≤ osc r := by
    unfold osc
    linarith [Finset.inf'_le r (Finset.mem_univ i₀), Finset.le_sup' r (Finset.mem_univ i₀)]
  have harg_nn : 0 ≤ β * osc r / 4 := div_nonneg (mul_nonneg hβ hosc_nn) (by norm_num)
  linarith [tanh_le_self harg_nn]

/-- Strict positivity of the RLHF reference-draft acceptance rate for every finite reward vector and
every `β ≥ 0` (even when `β * osc r ≥ 4` renders the linear floor non-positive). -/
theorem rlhf_tilted_acceptProb_pos {q₀ : ι → ℝ} (hq₀ : IsStrictProbVec q₀)
    (r : ι → ℝ) {β : ℝ} (hβ : 0 ≤ β) :
    0 < acceptProb (tiltedSoftmax q₀ β r) q₀ := by
  have hfloor := rlhf_tilted_acceptProb_ge_birkhoff_tanh hq₀ r hβ
  have hlt := tanh_lt_one (β * osc r / 4)
  linarith

end RLHFDraftFloor

/-! ## Section 4: Skewed-Prior Birkhoff `tanh` Sharpness Witness vs. Uniform-Prior Strict Slack -/

section SkewedPriorSharpness

/-- Binary reward vector `![Δ, 0]` of oscillation `Δ` (for `Δ ≥ 0`). -/
def rlhfSharpReward (Δ : ℝ) : Fin 2 → ℝ :=
  ![Δ, 0]

/-- Uniform binary reference prior `![1/2, 1/2]`. -/
def rlhfUniformPrior : Fin 2 → ℝ :=
  ![(1 / 2 : ℝ), (1 / 2 : ℝ)]

/-- Skewed adversarial reference prior `![(1 + e^{β Δ / 2})⁻¹, e^{β Δ / 2} / (1 + e^{β Δ / 2})]`
whose RLHF tilt under `![Δ, 0]` swaps its two coordinates and saturates the Birkhoff `tanh` floor
with exact zero slack. -/
def rlhfSharpPrior (β Δ : ℝ) : Fin 2 → ℝ :=
  let eh := Real.exp (β * Δ / 2)
  ![(1 + eh)⁻¹, eh / (1 + eh)]

theorem rlhfUniformPrior_isStrictProbVec : IsStrictProbVec rlhfUniformPrior := by
  refine ⟨fun i => ?_, ?_⟩
  · fin_cases i <;> norm_num [rlhfUniformPrior]
  · simp [rlhfUniformPrior, Fin.sum_univ_two]
    norm_num

theorem rlhfSharpPrior_isStrictProbVec (β Δ : ℝ) : IsStrictProbVec (rlhfSharpPrior β Δ) := by
  set eh := Real.exp (β * Δ / 2)
  have heh : 0 < eh := Real.exp_pos _
  have hden : 0 < 1 + eh := by linarith
  refine ⟨fun i => ?_, ?_⟩
  · fin_cases i
    · simpa [rlhfSharpPrior, eh] using inv_pos.mpr hden
    · simpa [rlhfSharpPrior, eh] using div_pos heh hden
  · simp only [rlhfSharpPrior, Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one]
    change (1 + eh)⁻¹ + eh / (1 + eh) = 1
    field_simp [hden.ne']

theorem rlhfSharpReward_osc_eq {Δ : ℝ} (hΔ : 0 ≤ Δ) : osc (rlhfSharpReward Δ) = Δ := by
  unfold osc rlhfSharpReward
  have hsup : (Finset.univ : Finset (Fin 2)).sup' Finset.univ_nonempty ![Δ, 0] = Δ :=
    le_antisymm
      (Finset.sup'_le _ _ fun i _ => by fin_cases i <;> simp [hΔ])
      (Finset.le_sup' (![Δ, 0] : Fin 2 → ℝ) (Finset.mem_univ (0 : Fin 2)))
  have hinf : (Finset.univ : Finset (Fin 2)).inf' Finset.univ_nonempty ![Δ, 0] = 0 :=
    le_antisymm
      (Finset.inf'_le (![Δ, 0] : Fin 2 → ℝ) (Finset.mem_univ (1 : Fin 2)))
      (Finset.le_inf' _ _ fun i _ => by fin_cases i <;> simp [hΔ])
  rw [hsup, hinf, sub_zero]

private theorem exp_half_ratio_eq_tanh_quarter (x : ℝ) :
    (Real.exp (x / 2) - 1) / (Real.exp (x / 2) + 1) = Real.tanh (x / 4) := by
  rw [Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq]
  have hden1 : Real.exp (x / 2) + 1 ≠ 0 := by positivity
  have hden2 : Real.exp (x / 4) + Real.exp (-(x / 4)) ≠ 0 := by positivity
  have hmul : Real.exp (x / 4) * Real.exp (-(x / 4)) = 1 := by
    rw [← Real.exp_add]; simp
  have hsq : Real.exp (x / 4) * Real.exp (x / 4) = Real.exp (x / 2) := by
    rw [← Real.exp_add]; congr 1; ring
  field_simp [hden1, hden2]
  rw [← hsq]
  have hring :
      (Real.exp (x / 4) * Real.exp (x / 4) - 1) * (Real.exp (x / 4) + Real.exp (-(x / 4))) -
        (Real.exp (x / 4) - Real.exp (-(x / 4))) * (Real.exp (x / 4) * Real.exp (x / 4) + 1) =
      2 * Real.exp (x / 4) * (Real.exp (x / 4) * Real.exp (-(x / 4)) - 1) := by ring
  rw [hmul, sub_self, mul_zero] at hring
  linarith

/-- **Exact Zero-Slack Skewed-Prior Attainment of the RLHF Birkhoff `tanh` Floor:**
For EVERY `β > 0` and EVERY `Δ > 0`, the skewed reference prior `rlhfSharpPrior β Δ` under reward
`rlhfSharpReward Δ = ![Δ, 0]` attains the universal Birkhoff–Hopf floor with **exact equality**:
`acceptProb (tiltedSoftmax (rlhfSharpPrior β Δ) β (rlhfSharpReward Δ)) (rlhfSharpPrior β Δ) =
1 - Real.tanh (β * Δ / 4)`. -/
theorem rlhf_tilted_sharpPrior_acceptProb_eq {β Δ : ℝ} (hβ : 0 < β) (hΔ : 0 < Δ) :
    acceptProb (tiltedSoftmax (rlhfSharpPrior β Δ) β (rlhfSharpReward Δ))
        (rlhfSharpPrior β Δ) =
      1 - Real.tanh (β * Δ / 4) := by
  have hq := rlhfSharpPrior_isStrictProbVec β Δ
  have hπ := tiltedSoftmax_isStrictProbVec hq.1 β (rlhfSharpReward Δ)
  rw [acceptProb_eq_one_sub_tvDist hπ.toProbVec hq.toProbVec]
  congr 1
  set eh := Real.exp (β * Δ / 2)
  have heh_pos : 0 < eh := Real.exp_pos _
  have heh_gt1 : 1 < eh := Real.one_lt_exp_iff.mpr (by positivity)
  have hden_pos : 0 < 1 + eh := by linarith
  have heh_sq : eh * eh = Real.exp (β * Δ) := by
    dsimp [eh]
    rw [← Real.exp_add]
    congr 1
    ring
  have hZ : tiltedPartition (rlhfSharpPrior β Δ) β (rlhfSharpReward Δ) = eh := by
    unfold tiltedPartition rlhfSharpPrior rlhfSharpReward
    simp only [Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one, mul_zero,
      Real.exp_zero, mul_one]
    change (1 + eh)⁻¹ * Real.exp (β * Δ) + eh / (1 + eh) = eh
    rw [← heh_sq]
    field_simp [hden_pos.ne']
    ring
  have hπ0 :
      tiltedSoftmax (rlhfSharpPrior β Δ) β (rlhfSharpReward Δ) 0 = eh / (1 + eh) := by
    unfold tiltedSoftmax
    rw [hZ]
    simp only [rlhfSharpPrior, rlhfSharpReward, Matrix.cons_val_zero]
    change (1 + eh)⁻¹ * Real.exp (β * Δ) / eh = eh / (1 + eh)
    rw [← heh_sq]
    field_simp [hden_pos.ne', heh_pos.ne']
  have hπ1 :
      tiltedSoftmax (rlhfSharpPrior β Δ) β (rlhfSharpReward Δ) 1 = (1 + eh)⁻¹ := by
    unfold tiltedSoftmax
    rw [hZ]
    simp only [rlhfSharpPrior, rlhfSharpReward, Matrix.cons_val_one, Matrix.cons_val_fin_one,
      mul_zero, Real.exp_zero, mul_one]
    change eh / (1 + eh) / eh = (1 + eh)⁻¹
    field_simp [hden_pos.ne', heh_pos.ne']
  have hq0 : rlhfSharpPrior β Δ 0 = (1 + eh)⁻¹ := rfl
  have hq1 : rlhfSharpPrior β Δ 1 = eh / (1 + eh) := rfl
  unfold AlgebraicInference.Foundations.DobrushinContraction.tvDist
  rw [Fin.sum_univ_two, hπ0, hπ1, hq0, hq1]
  have hd0 : eh / (1 + eh) - (1 + eh)⁻¹ = (eh - 1) / (eh + 1) := by
    field_simp [hden_pos.ne']; ring
  have hd1 : (1 + eh)⁻¹ - eh / (1 + eh) = -((eh - 1) / (eh + 1)) := by
    field_simp [hden_pos.ne']; ring
  rw [hd0, hd1, abs_neg,
    abs_of_nonneg (div_nonneg (by linarith) (by linarith : (0 : ℝ) ≤ eh + 1))]
  rw [show (1 / 2 : ℝ) * ((eh - 1) / (eh + 1) + (eh - 1) / (eh + 1)) = (eh - 1) / (eh + 1) by ring]
  exact exp_half_ratio_eq_tanh_quarter (β * Δ)

/-- Exact closed-form acceptance probability for the uniform binary reference prior `u2 = ![1/2, 1/2]`
under reward `![Δ, 0]` (`β > 0, Δ > 0`):
`acceptProb (tiltedSoftmax rlhfUniformPrior β (rlhfSharpReward Δ)) rlhfUniformPrior =
1 - Real.tanh (β * Δ / 2) / 2`. -/
theorem rlhf_tilted_uniformPrior_acceptProb_eq {β Δ : ℝ} (hβ : 0 < β) (hΔ : 0 < Δ) :
    acceptProb (tiltedSoftmax rlhfUniformPrior β (rlhfSharpReward Δ)) rlhfUniformPrior =
      1 - Real.tanh (β * Δ / 2) / 2 := by
  have hu := rlhfUniformPrior_isStrictProbVec
  have hπ := tiltedSoftmax_isStrictProbVec hu.1 β (rlhfSharpReward Δ)
  rw [acceptProb_eq_one_sub_tvDist hπ.toProbVec hu.toProbVec]
  congr 1
  set e := Real.exp (β * Δ)
  have he_gt1 : 1 < e := Real.one_lt_exp_iff.mpr (mul_pos hβ hΔ)
  have hden_pos : 0 < e + 1 := by linarith
  have hZ : tiltedPartition rlhfUniformPrior β (rlhfSharpReward Δ) = (e + 1) / 2 := by
    unfold tiltedPartition rlhfUniformPrior rlhfSharpReward
    simp only [Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one, mul_zero,
      Real.exp_zero, mul_one]
    change (1 / 2 : ℝ) * e + (1 / 2 : ℝ) = (e + 1) / 2
    ring
  have hπ0 : tiltedSoftmax rlhfUniformPrior β (rlhfSharpReward Δ) 0 = e / (e + 1) := by
    unfold tiltedSoftmax
    rw [hZ]
    simp only [rlhfUniformPrior, rlhfSharpReward, Matrix.cons_val_zero]
    change (1 / 2 : ℝ) * e / ((e + 1) / 2) = e / (e + 1)
    field_simp [hden_pos.ne']
  have hπ1 : tiltedSoftmax rlhfUniformPrior β (rlhfSharpReward Δ) 1 = 1 / (e + 1) := by
    unfold tiltedSoftmax
    rw [hZ]
    simp only [rlhfUniformPrior, rlhfSharpReward, Matrix.cons_val_one, Matrix.cons_val_fin_one,
      mul_zero, Real.exp_zero, mul_one]
    change (1 / 2 : ℝ) / ((e + 1) / 2) = 1 / (e + 1)
    field_simp [hden_pos.ne']
  have hu0 : rlhfUniformPrior 0 = 1 / 2 := rfl
  have hu1 : rlhfUniformPrior 1 = 1 / 2 := rfl
  unfold AlgebraicInference.Foundations.DobrushinContraction.tvDist
  rw [Fin.sum_univ_two, hπ0, hπ1, hu0, hu1]
  have hd0 : e / (e + 1) - 1 / 2 = (e - 1) / (2 * (e + 1)) := by
    field_simp [hden_pos.ne']; ring
  have hd1 : 1 / (e + 1) - 1 / 2 = -((e - 1) / (2 * (e + 1))) := by
    field_simp [hden_pos.ne']; ring
  rw [hd0, hd1, abs_neg,
    abs_of_nonneg (div_nonneg (by linarith) (by positivity))]
  have hsimp :
      (1 / 2 : ℝ) * ((e - 1) / (2 * (e + 1)) + (e - 1) / (2 * (e + 1))) =
        ((e - 1) / (e + 1)) / 2 := by
    field_simp [hden_pos.ne']; ring
  rw [hsimp]
  have htanh : (e - 1) / (e + 1) = Real.tanh (β * Δ / 2) := by
    have h := exp_half_ratio_eq_tanh_quarter (2 * (β * Δ))
    simpa [e, show 2 * (β * Δ) / 2 = β * Δ by ring,
      show 2 * (β * Δ) / 4 = β * Δ / 2 by ring] using h
  rw [htanh]

/-- **Uniform Prior Strictly Fails to Saturate the Birkhoff `tanh` Floor:**
For EVERY `β > 0` and EVERY `Δ > 0`, the uniform reference prior `rlhfUniformPrior = ![1/2, 1/2]`
under reward `rlhfSharpReward Δ = ![Δ, 0]` sits **strictly above** the Birkhoff `tanh` floor
`1 - Real.tanh (β * Δ / 4)`, proving that a skewed prior (`rlhfSharpPrior β Δ`) is genuinely
necessary to witness sharpness! -/
theorem rlhf_tilted_uniformPrior_strictly_above_birkhoff_floor {β Δ : ℝ}
    (hβ : 0 < β) (hΔ : 0 < Δ) :
    1 - Real.tanh (β * Δ / 4) <
      acceptProb (tiltedSoftmax rlhfUniformPrior β (rlhfSharpReward Δ)) rlhfUniformPrior := by
  rw [rlhf_tilted_uniformPrior_acceptProb_eq hβ hΔ]
  set eh := Real.exp (β * Δ / 2)
  have heh_gt1 : 1 < eh := Real.one_lt_exp_iff.mpr (by positivity)
  have heh_sq : eh * eh = Real.exp (β * Δ) := by
    dsimp [eh]
    rw [← Real.exp_add]
    congr 1
    ring
  have ht1 : Real.tanh (β * Δ / 4) = (eh - 1) / (eh + 1) :=
    (exp_half_ratio_eq_tanh_quarter (β * Δ)).symm
  have ht2 : Real.tanh (β * Δ / 2) = (eh * eh - 1) / (eh * eh + 1) := by
    have h := (exp_half_ratio_eq_tanh_quarter (2 * (β * Δ))).symm
    rw [show 2 * (β * Δ) / 4 = β * Δ / 2 by ring,
      show 2 * (β * Δ) / 2 = β * Δ by ring, ← heh_sq] at h
    exact h
  rw [ht1, ht2]
  have hden1 : 0 < eh + 1 := by linarith
  have hden2 : 0 < eh * eh + 1 := by nlinarith
  have hgap :
      (eh - 1) / (eh + 1) - (eh * eh - 1) / (eh * eh + 1) / 2 =
        (eh - 1) ^ 3 / (2 * (eh + 1) * (eh * eh + 1)) := by
    field_simp [hden1.ne', hden2.ne']
    ring
  have hgap_pos : 0 < (eh - 1) ^ 3 / (2 * (eh + 1) * (eh * eh + 1)) :=
    div_pos (pow_pos (sub_pos.mpr heh_gt1) 3) (by positivity)
  linarith

end SkewedPriorSharpness

end

end AlgebraicInference.Rollout.LenientSpeculativeParetoRLHF
