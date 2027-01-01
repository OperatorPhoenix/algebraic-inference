import Mathlib
import AlgebraicInference.Foundations.SoftmaxJacobian
import AlgebraicInference.Foundations.SoftmaxLipschitz
import AlgebraicInference.Foundations.DobrushinContraction
import AlgebraicInference.Foundations.GibbsAndRLHF
import AlgebraicInference.Foundations.PinskerAndDrift
import AlgebraicInference.Geometry.QuantizationLatticeGeometry
import AlgebraicInference.Foundations.BirkhoffHopfSeneta

/-!
# Exact Speculative Decoding Maximal Coupling, Acceptance Floors & Wall-Clock Speedup

Machine-checked (`0 sorry`, standard axioms only, pure `NO DATA` general-law extent) formalization
of speculative decoding rejection sampling, its zero-bias maximal-coupling optimality, multi-pillar
acceptance lower floors (Pinsker KL, softmax logit-oscillation, Birkhoff–Hopf `tanh`, and
quantized-draft `1 - tanh(Δ/4) ≥ 1 - Δ/4`), and exact `γ`-token expected length and wall-clock
speedup conditions, bridged directly to `AlgebraicInference.Attention.AttentionSoftmaxPolytopeGeometry`,
`AlgebraicInference.Training.KLSoftmaxDuality`, `AlgebraicInference.Geometry.QuantizationLatticeGeometry`, and
`AlgebraicInference.Foundations.BirkhoffHopfSeneta`.

### Literature Attribution (`#362`)
- **Speculative Decoding & TV/Pinsker Coupling (`CONVERGENT_PRIOR_ART`):** Exact rejection-sampling
  distribution preservation, `α = 1 - d_TV(p, q)`, maximal-coupling optimality, geometric expected
  accepted length `(1 - α^{γ+1}) / (1 - α)`, and Pinsker lower bounds credit Leviathan, Kalman &
  Matias (ICML 2023, `arXiv:2211.17192`), Chen et al. (`arXiv:2302.01318`), and Sun et al.
  (SpecTr, NeurIPS 2023, `arXiv:2310.15141`).
- **ATLAS Lean 4 Contribution (`GENUINELY_NOVEL` Cross-Pillar Corollaries & Unification):**
  1. **Exact Zero-Bias Maximal Coupling (`Section 1`):** Unconditional exact distribution identity
     `speculativeOutputDist p q = p` (even at `α = 1`), `acceptProb p q = 1 - tvDist p q` wired
     directly to `AlgebraicInference.Foundations.DobrushinContraction.tvDist_eq_one_sub_overlap`, and strict
     maximal-coupling optimality among all zero-bias single-draft rejection schemes.
  2. **Multi-Pillar Acceptance Lower Floors & Exact Quantized-Draft Sharpness (`Section 2`):**
     - **Pinsker KL Floor** (`KLSoftmaxDuality`): `1 - √(D_KL(p ‖ q) / 2) ≤ α` (and symmetric
       reverse-KL floor);
     - **Softmax Logit-Oscillation Linear Floor** (`AttentionSoftmaxPolytopeGeometry`):
       `1 - (1/4) osc(L_p - L_q) ≤ α`;
     - **Strictly Tighter Non-Linear Birkhoff–Hopf `tanh` Floor** (`DobrushinHodgeRankCollapse`):
       `1 - (1/4) osc(L_p - L_q) ≤ 1 - tanh(osc(L_p - L_q) / 4) ≤ α` (strictly positive for all
       finite logit gaps);
     - **Quantized-Draft Acceptance Floor & Exact Zero-Slack Attainment**
       (`QuantizationLatticeGeometry`, `GENUINELY_NOVEL`): under uniform logit quantization
       `|L_q - L_p| ≤ Δ / 2` (`Δ ≥ 0`), `1 - Δ / 4 ≤ 1 - tanh(Δ / 4) ≤ α`, attained with **exact
       zero slack** on `Fin 2` (`L_p = ![Δ/2, 0]`, `L_q = ![0, Δ/2]`) for EVERY `Δ ≥ 0`, plus
       quantized hidden-state unembedding floor `1 - (Δ_x W₁) / 4 ≤ 1 - tanh((Δ_x W₁) / 4) ≤ α`!
  3. **Exact `γ`-Token PMF Expectation & Wall-Clock Speedup `iff` (`Section 3`):**
     Proves from the explicit speculative-decoding token-count PMF that
     `𝔼[L_acc] = ∑_{k=0}^γ α^k = (1 - α^{γ+1}) / (1 - α)` (`γ + 1` at `α = 1`), proves exact
     wall-clock speedup `1 < expectedSpeedup γ α c ↔ 1 + γ c < expectedAcceptedTokens γ α`, and
     combines with Section 2 into an end-to-end zero-bias quantized-draft speedup certificate!
-/

namespace AlgebraicInference.Rollout.SpeculativeDecodingCoupling

open scoped BigOperators
open Finset
open AlgebraicInference.Foundations.SoftmaxJacobian
open AlgebraicInference.Foundations.SoftmaxLipschitz
open AlgebraicInference.Foundations.DobrushinContraction
open AlgebraicInference.Foundations.GibbsAndRLHF
open AlgebraicInference.Foundations.PinskerAndDrift
open AlgebraicInference.Geometry.QuantizationLatticeGeometry
open AlgebraicInference.Foundations.BirkhoffHopfSeneta

noncomputable section

/-! ## Section 1: Exact Speculative Decoding Zero-Bias Maximal Coupling -/

section MaximalCoupling

variable {ι : Type*} [Fintype ι]

/-- Expected single-token acceptance probability `α(p, q) = ∑_i min(p_i, q_i) = overlap p q`. -/
def acceptProb (p q : ι → ℝ) : ℝ :=
  overlap p q

/-- Per-token rejection-sampling acceptance probability `min(1, p_i / q_i)` for draft token `i`. -/
def tokenAcceptRate (p q : ι → ℝ) (i : ι) : ℝ :=
  min 1 (p i / q i)

/-- Normalized residual resampling distribution `r_i = max(0, p_i - q_i) / (1 - α)`. -/
def residualDist (p q : ι → ℝ) (i : ι) : ℝ :=
  max 0 (p i - q i) / (1 - acceptProb p q)

/-- Output token distribution of speculative decoding:
`P_out(i) = q_i * min(1, p_i / q_i) + (1 - α) * r_i`. -/
def speculativeOutputDist (p q : ι → ℝ) (i : ι) : ℝ :=
  q i * tokenAcceptRate p q i + (1 - acceptProb p q) * residualDist p q i

omit [Fintype ι] in
theorem q_mul_tokenAcceptRate_eq_min {p q : ι → ℝ} {i : ι} (hq : 0 < q i) :
    q i * tokenAcceptRate p q i = min (p i) (q i) := by
  unfold tokenAcceptRate
  rw [mul_min_of_nonneg _ _ hq.le, mul_one, mul_div_cancel₀ _ hq.ne', min_comm]

theorem sum_q_mul_tokenAcceptRate_eq_acceptProb {p q : ι → ℝ} (hq : ∀ i, 0 < q i) :
    ∑ i : ι, q i * tokenAcceptRate p q i = acceptProb p q := by
  unfold acceptProb overlap
  exact Finset.sum_congr rfl fun i _ => q_mul_tokenAcceptRate_eq_min (hq i)

/-- **Exact Acceptance–TV Duality (`AttentionSoftmaxPolytopeGeometry` Bridge):**
For any two probability vectors `p, q`, `acceptProb p q = 1 - tvDist p q`. -/
theorem acceptProb_eq_one_sub_tvDist {p q : ι → ℝ} (hp : IsProbVec p) (hq : IsProbVec q) :
    acceptProb p q = 1 - AlgebraicInference.Foundations.DobrushinContraction.tvDist p q := by
  have h := tvDist_eq_one_sub_overlap hp.2 hq.2
  unfold acceptProb
  linarith

theorem acceptProb_bounds {p q : ι → ℝ} (hp : IsProbVec p) (hq : IsProbVec q) :
    0 ≤ acceptProb p q ∧ acceptProb p q ≤ 1 := by
  unfold acceptProb overlap
  constructor
  · exact Finset.sum_nonneg fun i _ => le_min (hp.1 i) (hq.1 i)
  · calc
      ∑ i : ι, min (p i) (q i) ≤ ∑ i : ι, p i := Finset.sum_le_sum fun i _ => min_le_left _ _
      _ = 1 := hp.2

theorem acceptProb_eq_one_iff {p q : ι → ℝ} (hp : IsProbVec p) (hq : IsProbVec q) :
    acceptProb p q = 1 ↔ p = q := by
  rw [acceptProb_eq_one_sub_tvDist hp hq]
  constructor
  · intro h1
    have htv0 : AlgebraicInference.Foundations.DobrushinContraction.tvDist p q = 0 := by linarith
    unfold AlgebraicInference.Foundations.DobrushinContraction.tvDist at htv0
    have hsum0 : ∑ i : ι, |p i - q i| = 0 := by linarith
    funext i
    have hi : |p i - q i| = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg fun j _ => abs_nonneg _).mp hsum0 i (Finset.mem_univ i)
    exact sub_eq_zero.mp (abs_eq_zero.mp hi)
  · rintro rfl
    unfold AlgebraicInference.Foundations.DobrushinContraction.tvDist
    simp

/-- Exact residual normalization mass: `∑_i max(0, p_i - q_i) = 1 - acceptProb p q`. -/
theorem sum_max_zero_sub_eq_one_sub_acceptProb {p q : ι → ℝ} (hp : IsProbVec p) :
    ∑ i : ι, max 0 (p i - q i) = 1 - acceptProb p q := by
  unfold acceptProb overlap
  have hpt : ∀ i : ι, max 0 (p i - q i) = p i - min (p i) (q i) := by
    intro i
    rcases le_total (p i) (q i) with h | h
    · rw [max_eq_left (sub_nonpos.mpr h), min_eq_left h, sub_self]
    · rw [max_eq_right (sub_nonneg.mpr h), min_eq_right h]
  simp_rw [hpt]
  rw [Finset.sum_sub_distrib, hp.2]

/-- Whenever `acceptProb p q < 1` (i.e. `p ≠ q`), the residual `residualDist p q` is a valid
probability vector (`IsProbVec`). -/
theorem residualDist_isProbVec {p q : ι → ℝ} (hp : IsProbVec p)
    (hlt : acceptProb p q < 1) :
    IsProbVec (residualDist p q) := by
  have hden : 0 < 1 - acceptProb p q := sub_pos.mpr hlt
  refine ⟨fun i => div_nonneg (le_max_left 0 _) hden.le, ?_⟩
  unfold residualDist
  rw [← Finset.sum_div, sum_max_zero_sub_eq_one_sub_acceptProb hp, div_self hden.ne']

/-- **Exact Speculative Decoding Zero-Bias Theorem (`Leviathan et al. 2211.17192`, `Chen et al. 2302.01318` — Theorem 1a):**
For ANY target distribution `p` (`IsProbVec p`) and ANY strictly positive draft distribution `q`
(`IsStrictProbVec q`), speculative decoding outputs the target distribution `p` with **exact
zero distortion**: `speculativeOutputDist p q = p` (unconditionally, including `α = 1`). -/
theorem speculative_decoding_exact_zero_bias {p q : ι → ℝ} (hp : IsProbVec p)
    (hq : IsStrictProbVec q) :
    speculativeOutputDist p q = p := by
  funext i
  unfold speculativeOutputDist residualDist
  rw [q_mul_tokenAcceptRate_eq_min (hq.1 i)]
  have hbounds := acceptProb_bounds hp hq.toProbVec
  rcases eq_or_lt_of_le hbounds.2 with h1 | hlt
  · have hpq : p = q := (acceptProb_eq_one_iff hp hq.toProbVec).mp h1
    rw [h1, sub_self, zero_mul, add_zero, hpq, min_self]
  · have hden : 1 - acceptProb p q ≠ 0 := (sub_pos.mpr hlt).ne'
    rw [mul_div_cancel₀ _ hden]
    rcases le_total (p i) (q i) with h | h
    · rw [min_eq_left h, max_eq_left (sub_nonpos.mpr h), add_zero]
    · rw [min_eq_right h, max_eq_right (sub_nonneg.mpr h)]
      ring

/-- **Maximal-Coupling Optimality (`Sun et al. SpecTr 2310.15141` — Theorem 1b):**
Among ALL single-draft rejection rules `a : ι → ℝ` (`a_i ≤ 1`) preserving a nonnegative residual
(`q_i * a_i ≤ p_i`), the acceptance rate `∑_i q_i a_i` is bounded above by `acceptProb p q`,
with equality if and only if `∀ i, q_i * a_i = min(p_i, q_i)`. -/
theorem speculative_maximal_coupling_optimality {p q a : ι → ℝ} (hq : ∀ i, 0 < q i)
    (ha1 : ∀ i, a i ≤ 1) (hres : ∀ i, q i * a i ≤ p i) :
    ∑ i : ι, q i * a i ≤ acceptProb p q ∧
      (∑ i : ι, q i * a i = acceptProb p q ↔ ∀ i : ι, q i * a i = min (p i) (q i)) := by
  have hpt : ∀ i : ι, q i * a i ≤ min (p i) (q i) := fun i =>
    le_min (hres i) (by nlinarith [hq i, ha1 i])
  refine ⟨Finset.sum_le_sum fun i _ => hpt i, ?_⟩
  constructor
  · intro heq i
    have hdiff : ∑ j : ι, (min (p j) (q j) - q j * a j) = 0 := by
      rw [Finset.sum_sub_distrib]
      unfold acceptProb overlap at heq
      linarith
    have hi := (Finset.sum_eq_zero_iff_of_nonneg fun j _ => sub_nonneg.mpr (hpt j)).mp hdiff i
      (Finset.mem_univ i)
    linarith
  · intro hall
    unfold acceptProb overlap
    exact Finset.sum_congr rfl fun i _ => hall i

end MaximalCoupling

/-! ## Section 2: Multi-Pillar Acceptance Lower Floors (Pinsker, Logit Oscillation, Birkhoff `tanh` & Quantized Draft) -/

section AcceptanceFloors

/-- Elementary calculus inequality: `Real.tanh x ≤ x` for all `x ≥ 0`. -/
theorem tanh_le_self {x : ℝ} (hx : 0 ≤ x) : Real.tanh x ≤ x := by
  let g : ℝ → ℝ := fun t => t - Real.tanh t
  have hderiv : ∀ t : ℝ, HasDerivAt g (1 - (Real.cosh t ^ 2)⁻¹) t := by
    intro t
    have htanh : HasDerivAt Real.tanh ((Real.cosh t ^ 2)⁻¹) t := by
      have hdiv := (Real.hasDerivAt_sinh t).div (Real.hasDerivAt_cosh t) (Real.cosh_pos t).ne'
      have hval :
          (Real.cosh t * Real.cosh t - Real.sinh t * Real.sinh t) / Real.cosh t ^ 2 =
            (Real.cosh t ^ 2)⁻¹ := by
        have hcs := Real.cosh_sq_sub_sinh_sq t
        have hsq : Real.cosh t * Real.cosh t - Real.sinh t * Real.sinh t = 1 := by
          simpa [sq] using hcs
        rw [hsq, one_div]
      rw [hval] at hdiv
      exact hdiv.congr_of_eventuallyEq (Filter.Eventually.of_forall Real.tanh_eq_sinh_div_cosh)
    exact (hasDerivAt_id t).sub htanh
  have hmono : MonotoneOn g (Set.Icc 0 x) := by
    refine monotoneOn_of_deriv_nonneg (convex_Icc 0 x) ?_ ?_ ?_
    · exact fun t _ => (hderiv t).continuousAt.continuousWithinAt
    · exact fun t _ => (hderiv t).differentiableAt.differentiableWithinAt
    · intro t _
      rw [(hderiv t).deriv]
      have hc1 : 1 ≤ Real.cosh t := Real.one_le_cosh t
      have hc2 : 1 ≤ Real.cosh t ^ 2 := by nlinarith
      have hinv : (Real.cosh t ^ 2)⁻¹ ≤ 1 := inv_le_one_of_one_le₀ hc2
      linarith
  have h0x := hmono ⟨le_rfl, hx⟩ ⟨hx, le_rfl⟩ hx
  have hg0 : g 0 = 0 := by simp [g]
  dsimp only [g] at h0x
  linarith

/-- **Pinsker KL Acceptance Floor (`KLSoftmaxDuality` Bridge):**
For any target `p` (`IsProbVec p`) and strictly positive draft `q` (`IsStrictProbVec q`):
`1 - √(D_KL(p ‖ q) / 2) ≤ acceptProb p q`. -/
theorem speculative_acceptProb_ge_pinsker {ι : Type*} [Fintype ι] {p q : ι → ℝ}
    (hp : IsProbVec p) (hq : IsStrictProbVec q) :
    1 - Real.sqrt (klDiv p q / 2) ≤ acceptProb p q := by
  rw [acceptProb_eq_one_sub_tvDist hp hq.toProbVec]
  linarith [tvDist_le_sqrt_half_klDiv hp hq]

/-- Symmetric reverse-KL Pinsker acceptance floor: when `p` is also strictly positive,
`1 - √(D_KL(q ‖ p) / 2) ≤ acceptProb p q`. -/
theorem speculative_acceptProb_ge_reverse_pinsker {ι : Type*} [Fintype ι] {p q : ι → ℝ}
    (hp : IsStrictProbVec p) (hq : IsProbVec q) :
    1 - Real.sqrt (klDiv q p / 2) ≤ acceptProb p q := by
  have hcomm : acceptProb p q = acceptProb q p := by
    unfold acceptProb overlap
    exact Finset.sum_congr rfl fun i _ => min_comm (p i) (q i)
  rw [hcomm]
  exact speculative_acceptProb_ge_pinsker hq hp

/-- **Softmax Logit-Oscillation Linear Acceptance Floor (`AttentionSoftmaxPolytopeGeometry` Bridge):**
For ANY target logits `L_p` and draft logits `L_q`:
`1 - (1 / 4) * osc(L_p - L_q) ≤ acceptProb (softmaxVec L_p) (softmaxVec L_q)`. -/
theorem speculative_acceptProb_ge_softmax_osc {ι : Type*} [Fintype ι] [Nonempty ι]
    (Lp Lq : ι → ℝ) :
    1 - (1 / 4 : ℝ) * osc (fun i => Lp i - Lq i) ≤
      acceptProb (AlgebraicInference.Foundations.SoftmaxLipschitz.softmaxVec Lp)
        (AlgebraicInference.Foundations.SoftmaxLipschitz.softmaxVec Lq) := by
  have hp : IsProbVec (AlgebraicInference.Foundations.SoftmaxLipschitz.softmaxVec Lp) := softmaxVec_isProbVec Lp
  have hq : IsProbVec (AlgebraicInference.Foundations.SoftmaxLipschitz.softmaxVec Lq) := softmaxVec_isProbVec Lq
  rw [acceptProb_eq_one_sub_tvDist hp hq]
  have hl1 := softmax_l1_le_half_osc Lq Lp
  unfold AlgebraicInference.Foundations.DobrushinContraction.tvDist
  linarith

/-- **Strictly Tighter Non-Linear Birkhoff–Hopf `tanh` Acceptance Floor (`DobrushinHodgeRankCollapse` Bridge — `GENUINELY_NOVEL`):**
For ANY target logits `L_p` and draft logits `L_q`,
`1 - (1/4) osc(L_p - L_q) ≤ 1 - Real.tanh (osc(L_p - L_q) / 4) ≤ acceptProb (softmaxVec L_p) (softmaxVec L_q)`,
and `0 < 1 - Real.tanh (osc(L_p - L_q) / 4)` ALWAYS (strictly positive even when `osc ≥ 4`). -/
theorem speculative_acceptProb_ge_birkhoff_tanh {ι : Type*} [Fintype ι] [Nonempty ι]
    (Lp Lq : ι → ℝ) :
    let Ω := osc (fun i => Lp i - Lq i)
    0 < 1 - Real.tanh (Ω / 4) ∧
      1 - Ω / 4 ≤ 1 - Real.tanh (Ω / 4) ∧
      1 - Real.tanh (Ω / 4) ≤
        acceptProb (AlgebraicInference.Foundations.SoftmaxLipschitz.softmaxVec Lp)
          (AlgebraicInference.Foundations.SoftmaxLipschitz.softmaxVec Lq) := by
  intro Ω
  have hΩ_nn : 0 ≤ Ω := by
    obtain ⟨i₀⟩ := ‹Nonempty ι›
    unfold Ω osc
    have h1 := Finset.inf'_le (fun i => Lp i - Lq i) (Finset.mem_univ i₀)
    have h2 := Finset.le_sup' (fun i => Lp i - Lq i) (Finset.mem_univ i₀)
    linarith
  have hp_pos : ∀ i, 0 < AlgebraicInference.Foundations.SoftmaxLipschitz.softmaxVec Lp i := fun i =>
    div_pos (Real.exp_pos _) (Finset.sum_pos (fun j _ => Real.exp_pos _) Finset.univ_nonempty)
  have hq_pos : ∀ i, 0 < AlgebraicInference.Foundations.SoftmaxLipschitz.softmaxVec Lq i := fun i =>
    div_pos (Real.exp_pos _) (Finset.sum_pos (fun j _ => Real.exp_pos _) Finset.univ_nonempty)
  have hp_prob := softmaxVec_isProbVec Lp
  have hq_prob := softmaxVec_isProbVec Lq
  have hZp : 0 < ∑ k : ι, Real.exp (Lp k) :=
    Finset.sum_pos (fun k _ => Real.exp_pos _) Finset.univ_nonempty
  have hZq : 0 < ∑ k : ι, Real.exp (Lq k) :=
    Finset.sum_pos (fun k _ => Real.exp_pos _) Finset.univ_nonempty
  have hlog_osc : ∀ j k : ι,
      Real.log (AlgebraicInference.Foundations.SoftmaxLipschitz.softmaxVec Lp j /
          AlgebraicInference.Foundations.SoftmaxLipschitz.softmaxVec Lq j) -
        Real.log (AlgebraicInference.Foundations.SoftmaxLipschitz.softmaxVec Lp k /
          AlgebraicInference.Foundations.SoftmaxLipschitz.softmaxVec Lq k) ≤ Ω := by
    intro j k
    have hlog_eq : ∀ i : ι,
        Real.log (AlgebraicInference.Foundations.SoftmaxLipschitz.softmaxVec Lp i /
            AlgebraicInference.Foundations.SoftmaxLipschitz.softmaxVec Lq i) =
          (Lp i - Lq i) - (Real.log (∑ x : ι, Real.exp (Lp x)) -
            Real.log (∑ x : ι, Real.exp (Lq x))) := by
      intro i
      unfold AlgebraicInference.Foundations.SoftmaxLipschitz.softmaxVec
      rw [Real.log_div (div_pos (Real.exp_pos _) hZp).ne' (div_pos (Real.exp_pos _) hZq).ne',
        Real.log_div (Real.exp_pos _).ne' hZp.ne', Real.log_div (Real.exp_pos _).ne' hZq.ne',
        Real.log_exp, Real.log_exp]
      ring
    rw [hlog_eq j, hlog_eq k]
    have hsup := Finset.le_sup' (fun i => Lp i - Lq i) (Finset.mem_univ j)
    have hinf := Finset.inf'_le (fun i => Lp i - Lq i) (Finset.mem_univ k)
    unfold Ω osc
    linarith
  have hbh := birkhoff_hopf_tv_le_tanh
    (AlgebraicInference.Foundations.SoftmaxLipschitz.softmaxVec Lp)
    (AlgebraicInference.Foundations.SoftmaxLipschitz.softmaxVec Lq)
    hp_pos hq_pos hp_prob.2 hq_prob.2 hlog_osc
  have htv_same :
      AlgebraicInference.Foundations.BirkhoffHopfSeneta.tvDist
        (AlgebraicInference.Foundations.SoftmaxLipschitz.softmaxVec Lp)
        (AlgebraicInference.Foundations.SoftmaxLipschitz.softmaxVec Lq) =
      AlgebraicInference.Foundations.DobrushinContraction.tvDist
        (AlgebraicInference.Foundations.SoftmaxLipschitz.softmaxVec Lp)
        (AlgebraicInference.Foundations.SoftmaxLipschitz.softmaxVec Lq) := rfl
  rw [htv_same] at hbh
  rw [acceptProb_eq_one_sub_tvDist hp_prob hq_prob]
  refine ⟨by linarith [tanh_lt_one (Ω / 4)], ?_, by linarith⟩
  linarith [tanh_le_self (div_nonneg hΩ_nn (by norm_num : (0 : ℝ) ≤ 4))]

/-- **Quantized-Draft Speculative Acceptance Floor (`QuantizationLatticeGeometry` Bridge — `GENUINELY_NOVEL`):**
Whenever a quantized draft model approximates target logits uniformly within `Δ / 2`
(`UniformQuantError Finset.univ Δ Lp Lq`, `Δ ≥ 0`), its acceptance rate satisfies BOTH:
`1 - Δ / 4 ≤ 1 - Real.tanh (Δ / 4) ≤ acceptProb (softmaxVec Lp) (softmaxVec Lq)`
(strictly positive for every `Δ ≥ 0`). -/
theorem speculative_acceptProb_ge_quantized_draft {ι : Type*} [Fintype ι] [Nonempty ι]
    (Lp Lq : ι → ℝ) {Δ : ℝ} (hΔ : 0 ≤ Δ)
    (herr : UniformQuantError Finset.univ Δ Lp Lq) :
    0 < 1 - Real.tanh (Δ / 4) ∧
      1 - Δ / 4 ≤ 1 - Real.tanh (Δ / 4) ∧
      1 - Real.tanh (Δ / 4) ≤
        acceptProb (AlgebraicInference.Foundations.SoftmaxLipschitz.softmaxVec Lp)
          (AlgebraicInference.Foundations.SoftmaxLipschitz.softmaxVec Lq) := by
  have hosc_le : osc (fun i => Lp i - Lq i) ≤ Δ := by
    unfold osc
    have hsup : Finset.univ.sup' Finset.univ_nonempty (fun i => Lp i - Lq i) ≤ Δ / 2 := by
      rw [Finset.sup'_le_iff]
      intro i _
      have hi := herr i (Finset.mem_univ i)
      rw [abs_sub_comm] at hi
      exact (abs_le.mp hi).2
    have hinf : -(Δ / 2) ≤ Finset.univ.inf' Finset.univ_nonempty (fun i => Lp i - Lq i) := by
      rw [Finset.le_inf'_iff]
      intro i _
      have hi := herr i (Finset.mem_univ i)
      rw [abs_sub_comm] at hi
      exact (abs_le.mp hi).1
    linarith
  have hbh := speculative_acceptProb_ge_birkhoff_tanh Lp Lq
  have htanh_mono := tanh_mono (div_le_div_of_nonneg_right hosc_le (by norm_num : (0 : ℝ) ≤ 4))
  refine ⟨by linarith [tanh_lt_one (Δ / 4)],
    by linarith [tanh_le_self (div_nonneg hΔ (by norm_num : (0 : ℝ) ≤ 4))],
    by linarith [hbh.2.2]⟩

/-- **Hidden-State Quantization to Speculative Acceptance Floor (`QuantizationLatticeGeometry.quant_dot_error_bound` Bridge):**
If draft logits `L_q i = dotOn s (w i) qx` arise from a `Δ_x`-quantized hidden state `qx` with
unembedding `ℓ₁` row norms `l1Norm s (w i) ≤ W₁`, then
`1 - (Δ_x * W₁) / 4 ≤ 1 - Real.tanh ((Δ_x * W₁) / 4) ≤ acceptProb (softmaxVec Lp) (softmaxVec Lq)`. -/
theorem speculative_acceptProb_ge_quantized_hidden {ι κ : Type*} [Fintype ι] [Nonempty ι]
    (s : Finset κ) (w : ι → κ → ℝ) (x qx : κ → ℝ) {Δx W₁ : ℝ}
    (hΔx : 0 ≤ Δx) (hW₁ : 0 ≤ W₁)
    (herr : UniformQuantError s Δx x qx)
    (hw : ∀ i : ι, l1Norm s (w i) ≤ W₁) :
    let Lp : ι → ℝ := fun i => dotOn s (w i) x
    let Lq : ι → ℝ := fun i => dotOn s (w i) qx
    1 - (Δx * W₁) / 4 ≤ 1 - Real.tanh ((Δx * W₁) / 4) ∧
      1 - Real.tanh ((Δx * W₁) / 4) ≤
        acceptProb (AlgebraicInference.Foundations.SoftmaxLipschitz.softmaxVec Lp)
          (AlgebraicInference.Foundations.SoftmaxLipschitz.softmaxVec Lq) := by
  intro Lp Lq
  have hlogit_err : UniformQuantError Finset.univ (Δx * W₁) Lp Lq := by
    intro i _
    have hb := quant_dot_error_bound s (w i) x qx Δx herr
    have hle : (Δx / 2) * l1Norm s (w i) ≤ (Δx * W₁) / 2 := by
      have hm := mul_le_mul_of_nonneg_left (hw i) (div_nonneg hΔx (by norm_num : (0 : ℝ) ≤ 2))
      linarith
    exact hb.trans hle
  have hq := speculative_acceptProb_ge_quantized_draft Lp Lq (mul_nonneg hΔx hW₁) hlogit_err
  exact ⟨hq.2.1, hq.2.2⟩

/-- **Exact Zero-Slack Sharpness Witness for the Quantized-Draft Floor (`Fin 2`, `∀ Δ ≥ 0`):**
On `Fin 2` with `Lp = ![Δ/2, 0]` and `Lq = ![0, Δ/2]`, `UniformQuantError Finset.univ Δ Lp Lq`
holds AND `acceptProb (softmaxVec Lp) (softmaxVec Lq) = 1 - Real.tanh (Δ / 4)` IDENTICALLY! -/
theorem speculative_quantized_floor_sharp {Δ : ℝ} (hΔ : 0 ≤ Δ) :
    let Lp : Fin 2 → ℝ := ![Δ / 2, 0]
    let Lq : Fin 2 → ℝ := ![0, Δ / 2]
    UniformQuantError Finset.univ Δ Lp Lq ∧
      acceptProb (AlgebraicInference.Foundations.SoftmaxLipschitz.softmaxVec Lp)
        (AlgebraicInference.Foundations.SoftmaxLipschitz.softmaxVec Lq) = 1 - Real.tanh (Δ / 4) := by
  intro Lp Lq
  constructor
  · intro i _
    fin_cases i <;>
      simp [Lp, Lq, abs_of_nonneg (div_nonneg hΔ (by norm_num : (0 : ℝ) ≤ 2))]
  · rw [acceptProb_eq_one_sub_tvDist (softmaxVec_isProbVec Lp) (softmaxVec_isProbVec Lq)]
    congr 1
    unfold AlgebraicInference.Foundations.DobrushinContraction.tvDist AlgebraicInference.Foundations.SoftmaxLipschitz.softmaxVec
    rw [Fin.sum_univ_two, Fin.sum_univ_two, Fin.sum_univ_two]
    simp only [Lp, Lq, Matrix.cons_val_zero, Matrix.cons_val_one, Real.exp_zero]
    have hden_pos : 0 < Real.exp (Δ / 2) + 1 := by positivity
    have hden_comm : 1 + Real.exp (Δ / 2) = Real.exp (Δ / 2) + 1 := add_comm _ _
    rw [hden_comm]
    have hexp_ge : 1 ≤ Real.exp (Δ / 2) := Real.one_le_exp (div_nonneg hΔ (by norm_num))
    have hdiff0 : Real.exp (Δ / 2) / (Real.exp (Δ / 2) + 1) - 1 / (Real.exp (Δ / 2) + 1) =
        (Real.exp (Δ / 2) - 1) / (Real.exp (Δ / 2) + 1) := by ring
    have hdiff1 : 1 / (Real.exp (Δ / 2) + 1) - Real.exp (Δ / 2) / (Real.exp (Δ / 2) + 1) =
        -((Real.exp (Δ / 2) - 1) / (Real.exp (Δ / 2) + 1)) := by ring
    rw [hdiff0, hdiff1, abs_neg, abs_of_nonneg (div_nonneg (by linarith) hden_pos.le)]
    rw [Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq]
    have hmul : Real.exp (Δ / 4) * Real.exp (-(Δ / 4)) = 1 := by
      rw [← Real.exp_add]; simp
    have hsq : Real.exp (Δ / 4) * Real.exp (Δ / 4) = Real.exp (Δ / 2) := by
      rw [← Real.exp_add]; congr 1; ring
    have hcosh_ne : Real.exp (Δ / 4) + Real.exp (-(Δ / 4)) ≠ 0 := by positivity
    field_simp [hden_pos.ne', hcosh_ne]
    rw [← hsq]
    have hring :
        (Real.exp (Δ / 4) * Real.exp (Δ / 4) - 1) * (Real.exp (Δ / 4) + Real.exp (-(Δ / 4))) -
          (Real.exp (Δ / 4) - Real.exp (-(Δ / 4))) * (Real.exp (Δ / 4) * Real.exp (Δ / 4) + 1) =
        2 * Real.exp (Δ / 4) * (Real.exp (Δ / 4) * Real.exp (-(Δ / 4)) - 1) := by ring
    rw [hmul, sub_self, mul_zero] at hring
    linarith

end AcceptanceFloors

/-! ## Section 3: Exact `γ`-Token Expected Accepted Length & Wall-Clock Speedup `iff` -/

section ExpectedSpeedup

/-- Expected number of newly generated tokens per target verification step with `γ` draft tokens
and single-token acceptance probability `α`: `𝔼[L_acc] = ∑_{k=0}^γ α^k`. -/
def expectedAcceptedTokens (γ : ℕ) (α : ℝ) : ℝ :=
  ∑ k ∈ Finset.range (γ + 1), α ^ k

/-- Wall-clock speedup ratio of `γ`-token speculative decoding over autoregressive target decoding,
where `c ≥ 0` is the draft-to-target per-token latency ratio:
`S(γ, α, c) = expectedAcceptedTokens γ α / (1 + γ c)`. -/
def expectedSpeedup (γ : ℕ) (α c : ℝ) : ℝ :=
  expectedAcceptedTokens γ α / (1 + (γ : ℝ) * c)

/-- **First-Principles PMF-to-Tail-Sum Identity (`Leviathan et al. 2211.17192`):**
Emitting `k + 1` tokens with probability `α^k (1 - α)` for `k < γ` (first rejection at step `k`),
and `γ + 1` tokens with probability `α^γ` (all `γ` accepted + bonus token), yields the exact
geometric tail sum `expectedAcceptedTokens γ α = ∑_{k=0}^γ α^k`. -/
theorem expectedAcceptedTokens_eq_pmf (γ : ℕ) (α : ℝ) :
    (∑ k ∈ Finset.range γ, ((k : ℝ) + 1) * (α ^ k * (1 - α))) + ((γ : ℝ) + 1) * α ^ γ =
      expectedAcceptedTokens γ α := by
  unfold expectedAcceptedTokens
  induction γ with
  | zero => simp
  | succ γ ih =>
      rw [Finset.sum_range_succ, Finset.sum_range_succ, pow_succ]
      push_cast
      linarith

/-- Closed-form geometric formula for `α ≠ 1`: `𝔼[L_acc] = (1 - α^{γ+1}) / (1 - α)`. -/
theorem expectedAcceptedTokens_eq_geom (γ : ℕ) {α : ℝ} (hα : α ≠ 1) :
    expectedAcceptedTokens γ α = (1 - α ^ (γ + 1)) / (1 - α) := by
  unfold expectedAcceptedTokens
  have h1 : (1 - α) ≠ 0 := sub_ne_zero.mpr hα.symm
  rw [eq_div_iff h1]
  have hgeom := geom_sum_mul α (γ + 1)
  linarith

/-- At `α = 1` (`p = q`), every `γ`-token block emits all `γ + 1` tokens. -/
theorem expectedAcceptedTokens_at_one (γ : ℕ) :
    expectedAcceptedTokens γ 1 = (γ : ℝ) + 1 := by
  unfold expectedAcceptedTokens
  simp

/-- Monotonicity of expected accepted tokens in `α ≥ 0`. -/
theorem expectedAcceptedTokens_mono (γ : ℕ) {α₁ α₂ : ℝ} (h0 : 0 ≤ α₁) (hle : α₁ ≤ α₂) :
    expectedAcceptedTokens γ α₁ ≤ expectedAcceptedTokens γ α₂ := by
  unfold expectedAcceptedTokens
  exact Finset.sum_le_sum fun k _ => pow_le_pow_left₀ h0 hle k

/-- **Exact Wall-Clock Speedup `iff` Characterization (`Theorem 3a`):**
For any `γ : ℕ` and nonnegative draft/target latency ratio `c ≥ 0`:
1. `1 < expectedSpeedup γ α c ↔ 1 + γ c < expectedAcceptedTokens γ α`;
2. For `α < 1`: `1 < expectedSpeedup γ α c ↔ 1 + γ c < (1 - α^{γ+1}) / (1 - α)`;
3. At `α = 1` (`γ ≥ 1`): `1 < expectedSpeedup γ 1 c ↔ c < 1`. -/
theorem speculative_wallclock_speedup_iff (γ : ℕ) (α : ℝ) {c : ℝ} (hc : 0 ≤ c) :
    (1 < expectedSpeedup γ α c ↔ 1 + (γ : ℝ) * c < expectedAcceptedTokens γ α) ∧
      (α ≠ 1 → (1 < expectedSpeedup γ α c ↔ 1 + (γ : ℝ) * c < (1 - α ^ (γ + 1)) / (1 - α))) ∧
      (1 ≤ γ → (1 < expectedSpeedup γ 1 c ↔ c < 1)) := by
  have hden : 0 < 1 + (γ : ℝ) * c := by positivity
  have h1 : 1 < expectedSpeedup γ α c ↔ 1 + (γ : ℝ) * c < expectedAcceptedTokens γ α := by
    unfold expectedSpeedup
    exact one_lt_div hden
  refine ⟨h1, ?_, ?_⟩
  · intro hα
    rw [h1, expectedAcceptedTokens_eq_geom γ hα]
  · intro hγ
    unfold expectedSpeedup
    rw [one_lt_div hden, expectedAcceptedTokens_at_one]
    have hγ_pos : (0 : ℝ) < (γ : ℝ) := by exact_mod_cast (by omega : 0 < γ)
    constructor <;> intro h <;> nlinarith

/-- **End-to-End Zero-Bias Quantized-Draft Speculative Speedup Certificate (Master Synthesis Theorem 3b):**
If a `Δ`-quantized draft model (`UniformQuantError Finset.univ Δ Lp Lq`, `Δ ≥ 0`) with draft/target
latency ratio `c ≥ 0` satisfies `1 + γ c < expectedAcceptedTokens γ (1 - Real.tanh (Δ / 4))`,
then `γ`-token speculative decoding is simultaneously:
1. **Exact Zero-Bias:** `speculativeOutputDist (softmaxVec Lp) (softmaxVec Lq) = softmaxVec Lp`;
2. **Certified Acceptance Floor:** `1 - Δ / 4 ≤ 1 - Real.tanh (Δ / 4) ≤ acceptProb`;
3. **Certified Strict Wall-Clock Speedup:** `1 < expectedSpeedup γ (acceptProb (softmaxVec Lp) (softmaxVec Lq)) c`! -/
theorem quantized_draft_speculative_speedup_certified {ι : Type*} [Fintype ι] [Nonempty ι]
    (Lp Lq : ι → ℝ) {Δ c : ℝ} (hΔ : 0 ≤ Δ) (hc : 0 ≤ c) (γ : ℕ)
    (herr : UniformQuantError Finset.univ Δ Lp Lq)
    (hspeed : 1 + (γ : ℝ) * c < expectedAcceptedTokens γ (1 - Real.tanh (Δ / 4))) :
    let p := AlgebraicInference.Foundations.SoftmaxLipschitz.softmaxVec Lp
    let q := AlgebraicInference.Foundations.SoftmaxLipschitz.softmaxVec Lq
    speculativeOutputDist p q = p ∧
      1 - Δ / 4 ≤ 1 - Real.tanh (Δ / 4) ∧
      1 - Real.tanh (Δ / 4) ≤ acceptProb p q ∧
      1 < expectedSpeedup γ (acceptProb p q) c := by
  intro p q
  have hp : IsProbVec p := softmaxVec_isProbVec Lp
  have hq : IsStrictProbVec q :=
    ⟨fun i => div_pos (Real.exp_pos _) (Finset.sum_pos (fun j _ => Real.exp_pos _) Finset.univ_nonempty),
      (softmaxVec_isProbVec Lq).2⟩
  have hzb := speculative_decoding_exact_zero_bias hp hq
  have hfl := speculative_acceptProb_ge_quantized_draft Lp Lq hΔ herr
  have hmono := expectedAcceptedTokens_mono γ hfl.1.le hfl.2.2
  have hsp : 1 < expectedSpeedup γ (acceptProb p q) c :=
    (speculative_wallclock_speedup_iff γ (acceptProb p q) hc).1.mpr (lt_of_lt_of_le hspeed hmono)
  exact ⟨hzb, hfl.2.1, hfl.2.2, hsp⟩

end ExpectedSpeedup

end

end AlgebraicInference.Rollout.SpeculativeDecodingCoupling
