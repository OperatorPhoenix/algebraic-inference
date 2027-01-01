import Mathlib

/-!
# Birkhoff-Hopf-Seneta Total Variation and Hyperbolic Tangent Contraction Core

Pure Mathlib foundation leaf extracted for `AlgebraicInference`.
-/

namespace AlgebraicInference.Foundations.BirkhoffHopfSeneta

open scoped BigOperators
open Finset

noncomputable section

section BirkhoffHopfSeneta

variable {K : Type*} [Fintype K]

/-- Total variation distance `d_TV(p, q) = (1/2) ∑_j |p_j - q_j|`. -/
noncomputable def tvDist (p q : K → ℝ) : ℝ :=
  (1 / 2 : ℝ) * ∑ j : K, |p j - q j|

theorem tvDist_nonneg (p q : K → ℝ) : 0 ≤ tvDist p q :=
  mul_nonneg (by norm_num) (Finset.sum_nonneg fun _ _ => abs_nonneg _)

theorem tvDist_symm (p q : K → ℝ) : tvDist p q = tvDist q p := by
  unfold tvDist
  congr 1
  exact Finset.sum_congr rfl fun j _ => abs_sub_comm (p j) (q j)

theorem tvDist_self (p : K → ℝ) : tvDist p p = 0 := by
  simp [tvDist]

theorem tvDist_eq_zero_iff (p q : K → ℝ) : tvDist p q = 0 ↔ p = q := by
  unfold tvDist
  constructor
  · intro h
    have hsum : ∑ j : K, |p j - q j| = 0 := by linarith
    have hall := (Finset.sum_eq_zero_iff_of_nonneg fun j _ => abs_nonneg (p j - q j)).mp hsum
    funext j
    exact sub_eq_zero.mp (abs_eq_zero.mp (hall j (Finset.mem_univ j)))
  · rintro rfl; simp

/-- Positive-part and negative-part representations of total variation distance for any two
vectors with equal sum (`∑ p = ∑ q`). -/
theorem tvDist_eq_sum_posPart (p q : K → ℝ) (heq : ∑ j : K, p j = ∑ j : K, q j) :
    tvDist p q = ∑ j : K, max (p j - q j) 0 ∧ tvDist p q = ∑ j : K, max (q j - p j) 0 := by
  have hdiff_zero : ∑ j : K, (p j - q j) = 0 := by
    rw [Finset.sum_sub_distrib, heq, sub_self]
  have hpos_id : ∀ x : ℝ, x + |x| = 2 * max x 0 := by
    intro x
    rcases le_total 0 x with hx | hx
    · rw [abs_of_nonneg hx, max_eq_left hx]; ring
    · rw [abs_of_nonpos hx, max_eq_right hx]; ring
  have hneg_id : ∀ x : ℝ, |x| - x = 2 * max (-x) 0 := by
    intro x
    rcases le_total 0 x with hx | hx
    · rw [abs_of_nonneg hx, max_eq_right (neg_nonpos.mpr hx)]; ring
    · rw [abs_of_nonpos hx, max_eq_left (neg_nonneg.mpr hx)]; ring
  have h1 : 2 * ∑ j : K, max (p j - q j) 0 = ∑ j : K, |p j - q j| := by
    rw [Finset.mul_sum]
    have hs : ∑ j : K, 2 * max (p j - q j) 0 = ∑ j : K, ((p j - q j) + |p j - q j|) :=
      Finset.sum_congr rfl fun j _ => (hpos_id (p j - q j)).symm
    rw [hs, Finset.sum_add_distrib, hdiff_zero, zero_add]
  have h2 : 2 * ∑ j : K, max (q j - p j) 0 = ∑ j : K, |p j - q j| := by
    rw [Finset.mul_sum]
    have hs : ∑ j : K, 2 * max (q j - p j) 0 = ∑ j : K, (|p j - q j| - (p j - q j)) :=
      Finset.sum_congr rfl fun j _ => by
        have : q j - p j = -(p j - q j) := by ring
        rw [this, ← hneg_id (p j - q j)]
    rw [hs, Finset.sum_sub_distrib, hdiff_zero, sub_zero]
  unfold tvDist
  exact ⟨by linarith, by linarith⟩

/-- **Birkhoff–Seneta Linear Ratio TV Bound:**
for probability vectors `p, q` (`∑ p = ∑ q = 1`, `q ≥ 0`) satisfying `m q_j ≤ p_j ≤ M q_j` with
`m < M`, `d_TV(p, q) ≤ (M - 1) * (1 - m) / (M - m)`. -/
theorem birkhoff_tv_ratio_bound (p q : K → ℝ) {m M : ℝ} (hmM : m < M)
    (hp : ∑ j : K, p j = 1) (hq : ∑ j : K, q j = 1)
    (hlo : ∀ j : K, m * q j ≤ p j) (hhi : ∀ j : K, p j ≤ M * q j) :
    tvDist p q ≤ (M - 1) * (1 - m) / (M - m) := by
  classical
  have hm1 : m ≤ 1 := by
    have hs : ∑ j : K, m * q j ≤ ∑ j : K, p j := Finset.sum_le_sum fun j _ => hlo j
    rw [← Finset.mul_sum, hq, hp, mul_one] at hs
    exact hs
  have h1M : 1 ≤ M := by
    have hs : ∑ j : K, p j ≤ ∑ j : K, M * q j := Finset.sum_le_sum fun j _ => hhi j
    rw [← Finset.mul_sum, hq, hp, mul_one] at hs
    exact hs
  let S : Finset K := Finset.univ.filter (fun j => q j ≤ p j)
  let a : ℝ := ∑ j ∈ S, q j
  have hcompl : ∑ j ∈ Sᶜ, q j = 1 - a := by
    have hadd := Finset.sum_add_sum_compl S q
    rw [hq] at hadd
    dsimp [a]
    linarith
  have htv_S : tvDist p q ≤ (M - 1) * a := by
    rw [(tvDist_eq_sum_posPart p q (hp.trans hq.symm)).1]
    have hsplit : ∑ j : K, max (p j - q j) 0 = ∑ j ∈ S, (p j - q j) := by
      rw [← Finset.sum_add_sum_compl S]
      have hS : ∑ j ∈ S, max (p j - q j) 0 = ∑ j ∈ S, (p j - q j) :=
        Finset.sum_congr rfl fun j hj =>
          max_eq_left (sub_nonneg.mpr (Finset.mem_filter.mp hj).2)
      have hSc : ∑ j ∈ Sᶜ, max (p j - q j) 0 = 0 :=
        Finset.sum_eq_zero fun j hj => by
          have hlt : p j < q j := by
            have := Finset.mem_compl.mp hj
            simp only [S, Finset.mem_filter, Finset.mem_univ, true_and, not_le] at this
            exact this
          exact max_eq_right (sub_nonpos.mpr hlt.le)
      rw [hS, hSc, add_zero]
    rw [hsplit]
    dsimp [a]
    rw [Finset.mul_sum]
    exact Finset.sum_le_sum fun j _ => by linarith [hhi j]
  have htv_Sc : tvDist p q ≤ (1 - m) * (1 - a) := by
    rw [(tvDist_eq_sum_posPart p q (hp.trans hq.symm)).2]
    have hsplit : ∑ j : K, max (q j - p j) 0 = ∑ j ∈ Sᶜ, (q j - p j) := by
      rw [← Finset.sum_add_sum_compl S]
      have hS : ∑ j ∈ S, max (q j - p j) 0 = 0 :=
        Finset.sum_eq_zero fun j hj =>
          max_eq_right (sub_nonpos.mpr (Finset.mem_filter.mp hj).2)
      have hSc : ∑ j ∈ Sᶜ, max (q j - p j) 0 = ∑ j ∈ Sᶜ, (q j - p j) :=
        Finset.sum_congr rfl fun j hj => by
          have hlt : p j < q j := by
            have := Finset.mem_compl.mp hj
            simp only [S, Finset.mem_filter, Finset.mem_univ, true_and, not_le] at this
            exact this
          exact max_eq_left (sub_nonneg.mpr hlt.le)
      rw [hS, hSc, zero_add]
    rw [hsplit, ← hcompl, Finset.mul_sum]
    exact Finset.sum_le_sum fun j _ => by linarith [hlo j]
  have hcomb : (M - m) * tvDist p q ≤ (M - 1) * (1 - m) := by
    have h1 := mul_le_mul_of_nonneg_left htv_S (sub_nonneg.mpr hm1)
    have h2 := mul_le_mul_of_nonneg_left htv_Sc (sub_nonneg.mpr h1M)
    linarith
  exact (le_div_iff₀ (sub_pos.mpr hmM)).mpr (by linarith)

/-- **Sharp AM-GM Step of Birkhoff–Hopf–Seneta:**
for `0 < m < M`, `(M - 1)(1 - m) / (M - m) ≤ (√(M / m) - 1) / (√(M / m) + 1)` via the exact
square excess `(√M - √m)² - (M - 1)(1 - m) = (√(M * m) - 1)² ≥ 0`. -/
theorem birkhoff_amgm_ratio {m M : ℝ} (hm : 0 < m) (hmM : m < M) :
    (M - 1) * (1 - m) / (M - m) ≤ (Real.sqrt (M / m) - 1) / (Real.sqrt (M / m) + 1) := by
  have hM : 0 < M := lt_trans hm hmM
  have hsm : 0 < Real.sqrt m := Real.sqrt_pos.mpr hm
  have hsM : 0 < Real.sqrt M := Real.sqrt_pos.mpr hM
  have hsqrt_div : Real.sqrt (M / m) = Real.sqrt M / Real.sqrt m := Real.sqrt_div hM.le m
  have hrhs_eq : (Real.sqrt (M / m) - 1) / (Real.sqrt (M / m) + 1) =
      (Real.sqrt M - Real.sqrt m) ^ 2 / (M - m) := by
    rw [hsqrt_div]
    have hsum_pos : 0 < Real.sqrt M + Real.sqrt m := add_pos hsM hsm
    have hdiff_sq : (Real.sqrt M - Real.sqrt m) * (Real.sqrt M + Real.sqrt m) = M - m := by
      have : (Real.sqrt M) ^ 2 - (Real.sqrt m) ^ 2 = M - m := by
        rw [Real.sq_sqrt hM.le, Real.sq_sqrt hm.le]
      linarith
    have h1 : (Real.sqrt M / Real.sqrt m - 1) / (Real.sqrt M / Real.sqrt m + 1) =
        (Real.sqrt M - Real.sqrt m) / (Real.sqrt M + Real.sqrt m) := by
      field_simp [hsm.ne', hsum_pos.ne']
    rw [h1, div_eq_div_iff hsum_pos.ne' (sub_pos.mpr hmM).ne']
    nlinarith
  rw [hrhs_eq]
  apply div_le_div_of_nonneg_right _ (sub_pos.mpr hmM).le
  have hexcess : (Real.sqrt M - Real.sqrt m) ^ 2 - (M - 1) * (1 - m) =
      (Real.sqrt M * Real.sqrt m - 1) ^ 2 := by
    have hsqM : Real.sqrt M ^ 2 = M := Real.sq_sqrt hM.le
    have hsqm : Real.sqrt m ^ 2 = m := Real.sq_sqrt hm.le
    nlinarith
  nlinarith [sq_nonneg (Real.sqrt M * Real.sqrt m - 1)]

/-- **Exact `Real.tanh` Identity:** for every `R > 0`,
`(√R - 1) / (√R + 1) = Real.tanh (Real.log R / 4)`. -/
theorem sqrt_ratio_eq_tanh_log {R : ℝ} (hR : 0 < R) :
    (Real.sqrt R - 1) / (Real.sqrt R + 1) = Real.tanh (Real.log R / 4) := by
  set t := Real.log R / 4
  have het_pos : 0 < Real.exp t := Real.exp_pos t
  have hsqrt_eq : Real.sqrt R = Real.exp (2 * t) := by
    have h2t : 2 * t = Real.log R / 2 := by dsimp [t]; ring
    rw [h2t]
    have hsq : Real.exp (Real.log R / 2) ^ 2 = R := by
      rw [← Real.exp_nat_mul]
      have : (2 : ℕ) * (Real.log R / 2) = Real.log R := by push_cast; ring
      rw [this, Real.exp_log hR]
    have hnn : 0 ≤ Real.exp (Real.log R / 2) := (Real.exp_pos _).le
    exact (Real.sqrt_eq_iff_eq_sq hR.le hnn).mpr hsq.symm
  rw [hsqrt_eq, Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq]
  have hexp2 : Real.exp (2 * t) = Real.exp t * Real.exp t := by
    rw [← Real.exp_add]; congr 1; ring
  have hexpneg : Real.exp (-t) = (Real.exp t)⁻¹ := Real.exp_neg t
  rw [hexp2, hexpneg]
  field_simp [het_pos.ne']

/-- Monotonicity of `Real.tanh` on `ℝ`. -/
theorem tanh_mono {x y : ℝ} (hxy : x ≤ y) : Real.tanh x ≤ Real.tanh y := by
  rw [Real.tanh_eq_sinh_div_cosh, Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq,
    Real.sinh_eq, Real.cosh_eq]
  have hcx : 0 < (Real.exp x + Real.exp (-x)) / 2 := by positivity
  have hcy : 0 < (Real.exp y + Real.exp (-y)) / 2 := by positivity
  rw [div_le_div_iff₀ hcx hcy]
  have h1 : Real.exp x ≤ Real.exp y := Real.exp_le_exp.mpr hxy
  have h2 : Real.exp (-y) ≤ Real.exp (-x) := Real.exp_le_exp.mpr (by linarith)
  have hprod : Real.exp x * Real.exp (-y) ≤ Real.exp y * Real.exp (-x) :=
    mul_le_mul h1 h2 (Real.exp_pos _).le (Real.exp_pos _).le
  linarith

/-- Strict `< 1` bound for `Real.tanh` on all of `ℝ`. -/
theorem tanh_lt_one (x : ℝ) : Real.tanh x < 1 := by
  rw [Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq]
  have hc : 0 < (Real.exp x + Real.exp (-x)) / 2 := by positivity
  rw [div_lt_one hc]
  linarith [Real.exp_pos (-x)]

/-- **Birkhoff–Hopf–Seneta TV Contraction Theorem (`birkhoff_hopf_tv_le_tanh`):**
for any positive probability distributions `p, q` on finite nonempty `K` whose log-ratio
oscillation satisfies `∀ j k, log (p_j / q_j) - log (p_k / q_k) ≤ Ω`,
`d_TV(p, q) ≤ Real.tanh (Ω / 4)`. -/
theorem birkhoff_hopf_tv_le_tanh [Nonempty K] (p q : K → ℝ) {Ω : ℝ}
    (hp0 : ∀ j : K, 0 < p j) (hq0 : ∀ j : K, 0 < q j)
    (hp : ∑ j : K, p j = 1) (hq : ∑ j : K, q j = 1)
    (hosc : ∀ j k : K, Real.log (p j / q j) - Real.log (p k / q k) ≤ Ω) :
    tvDist p q ≤ Real.tanh (Ω / 4) := by
  obtain ⟨j_min, _, hj_min⟩ := Finset.exists_min_image Finset.univ (fun j => p j / q j)
    Finset.univ_nonempty
  obtain ⟨j_max, _, hj_max⟩ := Finset.exists_max_image Finset.univ (fun j => p j / q j)
    Finset.univ_nonempty
  set m := p j_min / q j_min
  set M := p j_max / q j_max
  have hm : 0 < m := div_pos (hp0 j_min) (hq0 j_min)
  have hM : 0 < M := div_pos (hp0 j_max) (hq0 j_max)
  have hlo : ∀ j : K, m * q j ≤ p j := fun j =>
    (le_div_iff₀ (hq0 j)).mp (hj_min j (Finset.mem_univ j))
  have hhi : ∀ j : K, p j ≤ M * q j := fun j =>
    (div_le_iff₀ (hq0 j)).mp (hj_max j (Finset.mem_univ j))
  have hmM_le : m ≤ M := hj_min j_max (Finset.mem_univ j_max)
  have hlogR : Real.log (M / m) ≤ Ω := by
    rw [Real.log_div hM.ne' hm.ne']
    exact hosc j_max j_min
  rcases eq_or_lt_of_le hmM_le with heq | hmM
  · -- Constant ratio m = M = 1 ⇒ p = q ⇒ tvDist = 0 ≤ tanh (Ω / 4)
    have hΩ0 : 0 ≤ Ω := by
      have := hosc j_min j_min
      linarith
    have hm1 : m = 1 := by
      have hs1 : ∑ j : K, m * q j ≤ ∑ j : K, p j := Finset.sum_le_sum fun j _ => hlo j
      have hs2 : ∑ j : K, p j ≤ ∑ j : K, M * q j := Finset.sum_le_sum fun j _ => hhi j
      rw [← Finset.mul_sum, hq, hp, mul_one] at hs1 hs2
      linarith
    have hpq : p = q := by
      funext j
      have h1 := hlo j
      have h2 := hhi j
      rw [← heq] at h2
      rw [hm1, one_mul] at h1 h2
      linarith
    rw [hpq, tvDist_self]
    have h0 : Real.tanh 0 = 0 := by simp [Real.tanh_eq_sinh_div_cosh]
    rw [← h0]
    exact tanh_mono (by linarith)
  · have h1 := birkhoff_tv_ratio_bound p q hmM hp hq hlo hhi
    have h2 := birkhoff_amgm_ratio hm hmM
    have h3 := sqrt_ratio_eq_tanh_log (div_pos hM hm)
    have h4 := tanh_mono (div_le_div_of_nonneg_right hlogR (by norm_num : (0 : ℝ) ≤ 4))
    linarith

end BirkhoffHopfSeneta

end

end AlgebraicInference.Foundations.BirkhoffHopfSeneta
