import Mathlib

/-!
# Algebraic `E₈` Root-Lattice Nested Planes, Zero-Transcendental Activation Envelopes & Wave-Residual Parity

Machine-checked (`0 sorry`, standard axioms `[propext, Classical.choice, Quot.sound]` only, pure
`NO DATA` / `law` extent) formalization of the exact algebraic foundations underlying zero-codebook
`E₈` root-lattice quantization, zero-transcendental rational/tropical activation replacement, and
boundary-plus-wave positional decomposition:

1. **`A1a` — `E₈` Self-Similar Nested Sublattice Closure & Bit-Exact Refinement:**
   - `InE8 c`: membership in the Conway–Sloane root lattice
     `E₈ = {z ∈ ℤ⁸ : Even (∑ z_i)} ∪ {z + (1/2)⁸ : z ∈ ℤ⁸, Even (∑ z_i)}`.
   - `e8_add_closed`, `e8_self_similar_nested_sublattice_closure`: for every `c₁, c₂ ∈ E₈` and
     every `k ≥ 1`, `2^k • c₁ + c₂ ∈ E₈`, so any two-plane nested `E₈` representation
     `s (c₁ + 2^{-k} c₂)` lands strictly in the refined lattice `(s 2^{-k}) E₈` with zero
     duplicate headers.
   - `e8_bit_exact_dyadic_split`: exact reconstruction identity for the `(b_hi + b_lo)`-bit
     nested coset/integer split.
2. **`A1b` — Exact `E₈` Covering Radius (`R_cov(E₈)² ≤ 1`) Strictly Beating Scalar `ℤ⁸` (`R_cov(ℤ⁸)² = 2`):**
   - `e8_covering_radius_sq_le_one`: for **every** `x : Fin 8 → ℝ`, there exists `c ∈ E₈` with
     `∑ i : Fin 8, (x i - c i)² ≤ 1` (proved via a 4-line elementary pigeonhole/convexity duality
     between `D₈` and `D₈ + (1/2)⁸`).
   - `z8_deep_hole_lower_bound`: at the scalar deep hole `(1/2, ..., 1/2)`, every integer point
     `z : Fin 8 → ℤ` incurs squared error `∑ ((1/2) - z i)² ≥ 2`.
   - `e8_covering_radius_sq_le_one_beats_z8`: exact `2×` worst-case squared-error (`√2` in `ℓ₂`)
     advantage of zero-codebook `E₈` over scalar `ℤ⁸` at identical unit lattice covolume (`det = 1`).
3. **`A2` — Zero-Transcendental Activation Uniform Envelope Propagation:**
   - `algebraic_activation_uniform_envelope_bound`: any algebraic activation `φ_alg` (e.g.,
     rational Padé or zero-slab tropical `ReLU`-hinge) with global `L_∞` error
     `|φ_true t - φ_alg t| ≤ ε_act` perturbs any linear readout `∑ φ(u_j) v_j` by at most
     `ε_act * ∑ |v_j|`.
4. **`A3` — Boundary + Warped-Time Wave + Lattice Residual Contraction:**
   - `wave_plus_lattice_residual_contraction`: quantizing the residual `w - w_wave` on a lattice
     of covering radius `R_cov > 0` with scale `s_res < s_raw` strictly contracts total squared
     reconstruction error below `(s_raw * R_cov)²`.
5. **`A4` — End-to-End Algebraic `GPT-2` Winner Preservation Certificate:**
   - `algebraic_gpt2_end_to_end_winner_certification`: composing lattice error `ε_lat`,
     activation error `ε_act`, and wave-residual error `ε_wave` strictly preserves the exact
     argmax winner across all vocabulary rivals whenever `2 (ε_lat + ε_act + ε_wave) < margin`.
-/

set_option autoImplicit false

namespace AlgebraicInference.Runtime.AlgebraicE8LatticeWavePadeParityAtlas

open scoped BigOperators
open Finset

/-! ## Section 1 (`A1a`): `E₈` Root Lattice & Self-Similar Nested Sublattice Closure -/

section E8NestedClosure

/-- Membership in the `E₈` root lattice in `ℝ⁸`:
`E₈ = {z ∈ ℤ⁸ : Even (∑ z_i)} ∪ {z + (1/2)⁸ : z ∈ ℤ⁸, Even (∑ z_i)}`. -/
def InE8 (c : Fin 8 → ℝ) : Prop :=
  (∃ z : Fin 8 → ℤ, (∀ i, c i = (z i : ℝ)) ∧ Even (∑ i : Fin 8, z i)) ∨
  (∃ z : Fin 8 → ℤ, (∀ i, c i = (z i : ℝ) + (1 / 2 : ℝ)) ∧ Even (∑ i : Fin 8, z i))

private theorem even_two_pow_mul_int (k : ℕ) (hk : 1 ≤ k) (n : ℤ) :
    Even (((2 ^ k : ℕ) : ℤ) * n) := by
  obtain ⟨m, rfl⟩ := Nat.exists_eq_add_of_le' hk
  refine ⟨((2 ^ m : ℕ) : ℤ) * n, ?_⟩
  push_cast [pow_succ]
  ring

private theorem even_sum_const_eight (a : ℤ) : Even (∑ _i : Fin 8, a) := by
  refine ⟨4 * a, ?_⟩
  simp [Finset.sum_const]
  ring

/-- `E₈` is closed under addition (`E₈ + E₈ ⊆ E₈`). -/
theorem e8_add_closed (c1 c2 : Fin 8 → ℝ) (h1 : InE8 c1) (h2 : InE8 c2) :
    InE8 (fun i => c1 i + c2 i) := by
  rcases h1 with ⟨z1, hz1, he1⟩ | ⟨z1, hz1, he1⟩ <;>
  rcases h2 with ⟨z2, hz2, he2⟩ | ⟨z2, hz2, he2⟩
  · left
    refine ⟨fun i => z1 i + z2 i, fun i => by dsimp only; rw [hz1 i, hz2 i]; push_cast; ring, ?_⟩
    rw [Finset.sum_add_distrib]
    exact he1.add he2
  · right
    refine ⟨fun i => z1 i + z2 i, fun i => by dsimp only; rw [hz1 i, hz2 i]; push_cast; ring, ?_⟩
    rw [Finset.sum_add_distrib]
    exact he1.add he2
  · right
    refine ⟨fun i => z1 i + z2 i, fun i => by dsimp only; rw [hz1 i, hz2 i]; push_cast; ring, ?_⟩
    rw [Finset.sum_add_distrib]
    exact he1.add he2
  · left
    refine ⟨fun i => z1 i + z2 i + 1, fun i => by dsimp only; rw [hz1 i, hz2 i]; push_cast; ring, ?_⟩
    have hsum : (∑ i : Fin 8, (z1 i + z2 i + 1)) =
        (∑ i : Fin 8, z1 i) + (∑ i : Fin 8, z2 i) + (∑ _i : Fin 8, (1 : ℤ)) := by
      simp [Finset.sum_add_distrib]
    rw [hsum]
    exact (he1.add he2).add (even_sum_const_eight 1)

/-- **`A1a` — `E₈` Self-Similar Nested Sublattice Closure:**
For every `c₁, c₂ ∈ E₈` and `k ≥ 1`, `2^k • c₁ + c₂ ∈ E₈` (so any nested 2-plane `E₈` code
`s (c₁ + 2^{-k} c₂)` lies strictly inside `(s 2^{-k}) E₈` with zero duplicate headers). -/
theorem e8_self_similar_nested_sublattice_closure
    (c1 c2 : Fin 8 → ℝ) (k : ℕ)
    (hc1 : InE8 c1) (hc2 : InE8 c2) (hk : 1 ≤ k) :
    InE8 (fun i => ((2 ^ k : ℕ) : ℝ) * c1 i + c2 i) := by
  have hscaled : InE8 (fun i => ((2 ^ k : ℕ) : ℝ) * c1 i) := by
    left
    rcases hc1 with ⟨z1, hz1, _⟩ | ⟨z1, hz1, _⟩
    · refine ⟨fun i => ((2 ^ k : ℕ) : ℤ) * z1 i, fun i => by dsimp only; rw [hz1 i]; push_cast; ring, ?_⟩
      rw [← Finset.mul_sum]
      exact even_two_pow_mul_int k hk _
    · obtain ⟨m, rfl⟩ := Nat.exists_eq_add_of_le' hk
      refine ⟨fun i => ((2 ^ (m + 1) : ℕ) : ℤ) * z1 i + ((2 ^ m : ℕ) : ℤ), fun i => ?_, ?_⟩
      · dsimp only
        rw [hz1 i]
        push_cast [pow_succ]
        ring
      · rw [Finset.sum_add_distrib, ← Finset.mul_sum]
        exact (even_two_pow_mul_int (m + 1) (by omega) _).add (even_sum_const_eight _)
  exact e8_add_closed _ _ hscaled hc2

/-- **Bit-Exact Nested Dyadic `E₈` Split Identity:**
Splitting the nonnegative integer coordinate `U = 2^{b_lo} U_hi + U_lo` plus shared coset bit
`coset ∈ {0, 1}` into Plane 1 (MSB `b_hi` bits) and Plane 2 (LSB `b_lo` bits + coset) recovers
the exact fine `E₈` coordinate `U + coset / 2 - off` with zero error. -/
theorem e8_bit_exact_dyadic_split (U_hi U_lo b_lo : ℕ) (coset off mid qsc : ℝ) :
    let shift : ℝ := ((2 ^ b_lo : ℕ) : ℝ)
    let mid_off : ℝ := (shift - 1) / 2 + 1 / 4
    let c_coarse : ℝ := (U_hi : ℝ) * shift + mid_off - off
    let c_delta : ℝ := (U_lo : ℝ) + coset / 2 - mid_off
    mid + qsc * (c_coarse + c_delta) =
      mid + qsc * ((((2 ^ b_lo * U_hi + U_lo : ℕ) : ℝ)) + coset / 2 - off) := by
  dsimp only
  push_cast
  ring

end E8NestedClosure

/-! ## Section 2 (`A1b`): Exact `E₈` Covering Radius (`R_cov(E₈)² ≤ 1`) vs. Scalar `ℤ⁸` (`2`) -/

section E8CoveringRadius

/-- Key 4-line duality lemma: for any `a : Fin 8 → ℝ` in `[0, 1/2]` with max `A` and min `m`,
either `∑ a_i² + (1 - 2 A) ≤ 1` or `∑ (1/2 - a_i)² + 2 m ≤ 1`. -/
private theorem e8_dual_coset_min_le_one (a : Fin 8 → ℝ)
    (ha0 : ∀ i, 0 ≤ a i) (ha1 : ∀ i, a i ≤ (1 / 2 : ℝ))
    (j_max j_min : Fin 8)
    (hmax : ∀ i, a i ≤ a j_max) (hmin : ∀ i, a j_min ≤ a i) :
    (∑ i : Fin 8, (a i) ^ 2) + (1 - 2 * a j_max) ≤ 1 ∨
    (∑ i : Fin 8, ((1 / 2 : ℝ) - a i) ^ 2) + 2 * a j_min ≤ 1 := by
  by_contra h
  push Not at h
  obtain ⟨h1, h2⟩ := h
  set A : ℝ := a j_max
  set B : ℝ := (1 / 2 : ℝ) - a j_min
  have hsum_a2_gt : 2 * A < ∑ i : Fin 8, (a i) ^ 2 := by linarith
  have hsum_b2_gt : 2 * B < ∑ i : Fin 8, ((1 / 2 : ℝ) - a i) ^ 2 := by
    dsimp only [B]; linarith
  have hsum_a2_le : ∑ i : Fin 8, (a i) ^ 2 ≤ A * ∑ i : Fin 8, a i := by
    rw [Finset.mul_sum]
    exact Finset.sum_le_sum fun i _ => by
      have hi0 := ha0 i
      have him := hmax i
      nlinarith
  have hsum_b2_le : ∑ i : Fin 8, ((1 / 2 : ℝ) - a i) ^ 2 ≤ B * ∑ i : Fin 8, ((1 / 2 : ℝ) - a i) := by
    rw [Finset.mul_sum]
    exact Finset.sum_le_sum fun i _ => by
      have hi1 := ha1 i
      have hib : (1 / 2 : ℝ) - a i ≤ B := by dsimp only [B]; linarith [hmin i]
      nlinarith
  have hA_pos : 0 < A := by
    by_contra hA0
    have hA_eq : A = 0 := le_antisymm (not_lt.mp hA0) (ha0 j_max)
    have hzero : ∑ i : Fin 8, (a i) ^ 2 = 0 := Finset.sum_eq_zero fun i _ => by
      have : a i = 0 := le_antisymm (by linarith [hmax i]) (ha0 i)
      simp [this]
    linarith
  have hB_pos : 0 < B := by
    by_contra hB0
    have hB_eq : B = 0 := le_antisymm (not_lt.mp hB0) (by dsimp only [B]; linarith [ha1 j_min])
    have hzero : ∑ i : Fin 8, ((1 / 2 : ℝ) - a i) ^ 2 = 0 := Finset.sum_eq_zero fun i _ => by
      have hi_eq : (1 / 2 : ℝ) - a i = 0 := le_antisymm (by dsimp only [B] at hB_eq; linarith [hmin i]) (by linarith [ha1 i])
      rw [hi_eq]
      norm_num
    linarith
  have hsum_a_gt : (2 : ℝ) < ∑ i : Fin 8, a i := by nlinarith
  have hsum_b_gt : (2 : ℝ) < ∑ i : Fin 8, ((1 / 2 : ℝ) - a i) := by nlinarith
  have htot : (∑ i : Fin 8, a i) + (∑ i : Fin 8, ((1 / 2 : ℝ) - a i)) = 4 := by
    rw [← Finset.sum_add_distrib]
    have hpt : ∑ i : Fin 8, (a i + ((1 / 2 : ℝ) - a i)) = ∑ _i : Fin 8, (1 / 2 : ℝ) :=
      Finset.sum_congr rfl fun _ _ => by ring
    rw [hpt, Finset.sum_const]
    norm_num
  linarith

/-- For any real `t`, its nearest integer `z = ⌊t + 1/2⌋` satisfies `|t - z| ≤ 1/2`. -/
private theorem abs_sub_nearest_int_le_half (t : ℝ) :
    |t - (⌊t + (1 / 2 : ℝ)⌋ : ℝ)| ≤ (1 / 2 : ℝ) := by
  have h1 : (⌊t + (1 / 2 : ℝ)⌋ : ℝ) ≤ t + (1 / 2 : ℝ) := Int.floor_le _
  have h2 : t + (1 / 2 : ℝ) < (⌊t + (1 / 2 : ℝ)⌋ : ℝ) + 1 := Int.lt_floor_add_one _
  rw [abs_le]
  constructor <;> linarith

/-- **Exact Conway–Sloane `E₈` Covering Radius Theorem (`R_cov(E₈)² ≤ 1`):**
For EVERY `x ∈ ℝ⁸`, there exists an `E₈` lattice point `c ∈ E₈` at squared Euclidean distance
`∑_{i=0}^7 (x_i - c_i)² ≤ 1`! -/
theorem e8_covering_radius_sq_le_one (x : Fin 8 → ℝ) :
    ∃ c : Fin 8 → ℝ, InE8 c ∧ (∑ i : Fin 8, (x i - c i) ^ 2) ≤ 1 := by
  classical
  -- Nearest integer vector `z` and signed residual `u i = x i - z i ∈ [-1/2, 1/2]`
  let z : Fin 8 → ℤ := fun i => ⌊x i + (1 / 2 : ℝ)⌋
  let u : Fin 8 → ℝ := fun i => x i - (z i : ℝ)
  let a : Fin 8 → ℝ := fun i => |u i|
  have ha0 : ∀ i, 0 ≤ a i := fun i => abs_nonneg _
  have ha1 : ∀ i, a i ≤ (1 / 2 : ℝ) := fun i => abs_sub_nearest_int_le_half (x i)
  have hne : (Finset.univ : Finset (Fin 8)).Nonempty := Finset.univ_nonempty
  obtain ⟨j_max, _, hj_max⟩ := Finset.exists_max_image Finset.univ a hne
  obtain ⟨j_min, _, hj_min⟩ := Finset.exists_min_image Finset.univ a hne
  have hmax : ∀ i, a i ≤ a j_max := fun i => hj_max i (Finset.mem_univ i)
  have hmin : ∀ i, a j_min ≤ a i := fun i => hj_min i (Finset.mem_univ i)
  -- Apply the 4-line duality lemma between the `D₈` coset and the `D₈ + (1/2)⁸` coset!
  rcases e8_dual_coset_min_le_one a ha0 ha1 j_max j_min hmax hmin with hd8 | hhalf
  · -- Branch 1: `D₈` integer coset achieves `≤ 1`
    by_cases hev : Even (∑ i : Fin 8, z i)
    · refine ⟨fun i => (z i : ℝ), Or.inl ⟨z, fun _ => rfl, hev⟩, ?_⟩
      have hsq : ∑ i : Fin 8, (x i - (z i : ℝ)) ^ 2 = ∑ i : Fin 8, (a i) ^ 2 :=
        Finset.sum_congr rfl fun i _ => by dsimp only [a, u]; rw [sq_abs]
      rw [hsq]
      linarith [ha1 j_max]
    · -- Flip coordinate `j_max` by `±1` toward `x j_max` to restore even sum!
      let delta : ℤ := if 0 ≤ u j_max then 1 else -1
      let z' : Fin 8 → ℤ := fun i => if i = j_max then z i + delta else z i
      have hev' : Even (∑ i : Fin 8, z' i) := by
        have hsum : (∑ i : Fin 8, z' i) = (∑ i : Fin 8, z i) + delta := by
          rw [← Finset.add_sum_erase _ _ (Finset.mem_univ j_max),
              ← Finset.add_sum_erase _ z (Finset.mem_univ j_max)]
          have hrest : ∑ i ∈ Finset.univ.erase j_max, z' i = ∑ i ∈ Finset.univ.erase j_max, z i :=
            Finset.sum_congr rfl fun i hi => by
              simp [z', (Finset.mem_erase.mp hi).1]
          rw [hrest]
          simp [z']
          ring
        rw [hsum]
        have hodd_z : Odd (∑ i : Fin 8, z i) := Int.not_even_iff_odd.mp hev
        have hodd_d : Odd delta := by
          dsimp only [delta]
          split_ifs
          · exact ⟨0, by omega⟩
          · exact ⟨-1, by omega⟩
        exact hodd_z.add_odd hodd_d
      refine ⟨fun i => (z' i : ℝ), Or.inl ⟨z', fun _ => rfl, hev'⟩, ?_⟩
      have hdiff :
          (∑ i : Fin 8, (x i - (z' i : ℝ)) ^ 2) =
            (∑ i : Fin 8, (a i) ^ 2) + (1 - 2 * a j_max) := by
        rw [← Finset.add_sum_erase _ _ (Finset.mem_univ j_max),
            ← Finset.add_sum_erase _ (fun i => (a i) ^ 2) (Finset.mem_univ j_max)]
        have hrest :
            ∑ i ∈ Finset.univ.erase j_max, (x i - (z' i : ℝ)) ^ 2 =
              ∑ i ∈ Finset.univ.erase j_max, (a i) ^ 2 :=
          Finset.sum_congr rfl fun i hi => by
            simp only [z', (Finset.mem_erase.mp hi).1, ↓reduceIte, a, u]
            rw [sq_abs]
        rw [hrest]
        have hj : (x j_max - (z' j_max : ℝ)) ^ 2 = (a j_max) ^ 2 + (1 - 2 * a j_max) := by
          simp only [z', ↓reduceIte, delta, a, u]
          split_ifs with hu
          · push_cast
            rw [abs_of_nonneg hu]
            ring
          · push_cast
            rw [abs_of_neg (not_le.mp hu)]
            ring
        linarith
      rw [hdiff]
      exact hd8
  · -- Branch 2: `D₈ + (1/2)⁸` half-integer coset achieves `≤ 1`
    -- Nearest half-integer coordinate: `w i + 1/2` where `w i = z i` if `0 ≤ u i` else `z i - 1`
    let w : Fin 8 → ℤ := fun i => if 0 ≤ u i then z i else z i - 1
    have hw_dist : ∀ i, (x i - ((w i : ℝ) + (1 / 2 : ℝ))) ^ 2 = ((1 / 2 : ℝ) - a i) ^ 2 := fun i => by
      dsimp only [w, a, u]
      split_ifs with hu
      · rw [abs_of_nonneg hu]; ring
      · push_cast; rw [abs_of_neg (not_le.mp hu)]; ring
    by_cases hev : Even (∑ i : Fin 8, w i)
    · refine ⟨fun i => (w i : ℝ) + (1 / 2 : ℝ), Or.inr ⟨w, fun _ => rfl, hev⟩, ?_⟩
      have hsq : ∑ i : Fin 8, (x i - ((w i : ℝ) + (1 / 2 : ℝ))) ^ 2 =
          ∑ i : Fin 8, ((1 / 2 : ℝ) - a i) ^ 2 := Finset.sum_congr rfl fun i _ => hw_dist i
      rw [hsq]
      linarith [ha0 j_min]
    · -- Flip coordinate `j_min` (smallest `|u_i|`) by `±1` to restore even sum (`+ 2 * a j_min`)!
      let delta : ℤ := if 0 ≤ u j_min then -1 else 1
      let w' : Fin 8 → ℤ := fun i => if i = j_min then w i + delta else w i
      have hev' : Even (∑ i : Fin 8, w' i) := by
        have hsum : (∑ i : Fin 8, w' i) = (∑ i : Fin 8, w i) + delta := by
          rw [← Finset.add_sum_erase _ _ (Finset.mem_univ j_min),
              ← Finset.add_sum_erase _ w (Finset.mem_univ j_min)]
          have hrest : ∑ i ∈ Finset.univ.erase j_min, w' i = ∑ i ∈ Finset.univ.erase j_min, w i :=
            Finset.sum_congr rfl fun i hi => by simp [w', (Finset.mem_erase.mp hi).1]
          rw [hrest]; simp [w']; ring
        rw [hsum]
        have hodd_w : Odd (∑ i : Fin 8, w i) := Int.not_even_iff_odd.mp hev
        have hodd_d : Odd delta := by
          dsimp only [delta]; split_ifs
          · exact ⟨-1, by omega⟩
          · exact ⟨0, by omega⟩
        exact hodd_w.add_odd hodd_d
      refine ⟨fun i => (w' i : ℝ) + (1 / 2 : ℝ), Or.inr ⟨w', fun _ => rfl, hev'⟩, ?_⟩
      have hdiff :
          (∑ i : Fin 8, (x i - ((w' i : ℝ) + (1 / 2 : ℝ))) ^ 2) =
            (∑ i : Fin 8, ((1 / 2 : ℝ) - a i) ^ 2) + 2 * a j_min := by
        rw [← Finset.add_sum_erase _ _ (Finset.mem_univ j_min),
            ← Finset.add_sum_erase _ (fun i => ((1 / 2 : ℝ) - a i) ^ 2) (Finset.mem_univ j_min)]
        have hrest :
            ∑ i ∈ Finset.univ.erase j_min, (x i - ((w' i : ℝ) + (1 / 2 : ℝ))) ^ 2 =
              ∑ i ∈ Finset.univ.erase j_min, ((1 / 2 : ℝ) - a i) ^ 2 :=
          Finset.sum_congr rfl fun i hi => by
            simp only [w', (Finset.mem_erase.mp hi).1, ↓reduceIte]
            exact hw_dist i
        rw [hrest]
        have hj : (x j_min - ((w' j_min : ℝ) + (1 / 2 : ℝ))) ^ 2 =
            ((1 / 2 : ℝ) - a j_min) ^ 2 + 2 * a j_min := by
          simp only [w', ↓reduceIte, w, delta, a, u]
          split_ifs with hu
          · push_cast; rw [abs_of_nonneg hu]; ring
          · push_cast; rw [abs_of_neg (not_le.mp hu)]; ring
        linarith
      rw [hdiff]
      exact hhalf

/-- **Sharp Scalar `ℤ⁸` Deep-Hole Lower Bound:**
At `x = (1/2, ..., 1/2)`, every integer point `z ∈ ℤ⁸` incurs squared distance `≥ 2`. -/
theorem z8_deep_hole_lower_bound (z : Fin 8 → ℤ) :
    (2 : ℝ) ≤ ∑ i : Fin 8, ((1 / 2 : ℝ) - (z i : ℝ)) ^ 2 := by
  have hterm : ∀ i : Fin 8, (1 / 4 : ℝ) ≤ ((1 / 2 : ℝ) - (z i : ℝ)) ^ 2 := fun i => by
    have hcases : (z i : ℤ) ≤ 0 ∨ 1 ≤ (z i : ℤ) := by omega
    rcases hcases with h0 | h1
    · have h0r : (z i : ℝ) ≤ 0 := by exact_mod_cast h0
      nlinarith
    · have h1r : (1 : ℝ) ≤ (z i : ℝ) := by exact_mod_cast h1
      nlinarith
  have hsum := Finset.sum_le_sum fun i (_ : i ∈ (Finset.univ : Finset (Fin 8))) => hterm i
  have hconst : ∑ _i : Fin 8, (1 / 4 : ℝ) = (2 : ℝ) := by
    simp [Finset.sum_const]; norm_num
  linarith

/-- **`A1b` — Combined `E₈` vs. `ℤ⁸` Covering-Radius Separation (`1` vs. `2`):**
Every `x ∈ ℝ⁸` lies within squared distance `≤ 1` of `E₈`, whereas `ℤ⁸` has worst-case squared
distance `≥ 2` at `(1/2, ..., 1/2)` (exact `2×` squared-error / `√2` `ℓ₂` improvement at equal
unit covolume). -/
theorem e8_covering_radius_sq_le_one_beats_z8 (x : Fin 8 → ℝ) :
    (∃ c : Fin 8 → ℝ, InE8 c ∧ (∑ i : Fin 8, (x i - c i) ^ 2) ≤ 1) ∧
    (∀ z : Fin 8 → ℤ, (2 : ℝ) ≤ ∑ i : Fin 8, ((1 / 2 : ℝ) - (z i : ℝ)) ^ 2) :=
  ⟨e8_covering_radius_sq_le_one x, z8_deep_hole_lower_bound⟩

end E8CoveringRadius

/-! ## Section 3 (`A2`, `A3`, `A4`): Activation Envelope, Wave Residual & End-to-End Parity -/

section AlgebraicGPT2Parity

/-- **`A2` — Zero-Transcendental Activation Uniform Envelope Propagation:**
Replacing `φ_true` (e.g., `GELU`) by an algebraic activation `φ_alg` (e.g., 7-scalar rational
Padé`(3,3)` or zero-slab tropical `ReLU`-hinge) with global error `|φ_true t - φ_alg t| ≤ ε_act`
shifts any neuron projection `∑ φ(u_j) v_j` by at most `ε_act * ∑ |v_j|`. -/
theorem algebraic_activation_uniform_envelope_bound
    {m : ℕ} (phi_true phi_alg : ℝ → ℝ) (u v : Fin m → ℝ) (eps_act : ℝ)
    (hact : ∀ t : ℝ, |phi_true t - phi_alg t| ≤ eps_act) :
    |∑ j : Fin m, phi_true (u j) * v j - ∑ j : Fin m, phi_alg (u j) * v j| ≤
      eps_act * ∑ j : Fin m, |v j| := by
  rw [← Finset.sum_sub_distrib, Finset.mul_sum]
  calc |∑ j : Fin m, (phi_true (u j) * v j - phi_alg (u j) * v j)|
      ≤ ∑ j : Fin m, |phi_true (u j) * v j - phi_alg (u j) * v j| :=
        Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ j : Fin m, eps_act * |v j| := Finset.sum_le_sum fun j _ => by
        rw [← sub_mul, abs_mul]
        exact mul_le_mul_of_nonneg_right (hact (u j)) (abs_nonneg _)

/-- **`A3` — Boundary + Warped-Time Wave + Lattice Residual Contraction:**
When a smooth wave equation `w_wave` captures the dominant positional structure so the residual
`w - w_wave` quantizes at scale `0 ≤ s_res < s_raw` on a lattice of covering radius `R_cov > 0`,
total squared reconstruction error is strictly smaller than direct raw quantization `(s_raw R_cov)²`. -/
theorem wave_plus_lattice_residual_contraction
    {d : ℕ} (w w_wave r_q : Fin d → ℝ) (s_raw s_res R_cov : ℝ)
    (hpos : 0 < R_cov) (hs_nn : 0 ≤ s_res) (hs : s_res < s_raw)
    (hq : ∑ i : Fin d, ((w i - w_wave i) - r_q i) ^ 2 ≤ (s_res * R_cov) ^ 2) :
    ∑ i : Fin d, (w i - (w_wave i + r_q i)) ^ 2 < (s_raw * R_cov) ^ 2 := by
  have heq : ∑ i : Fin d, (w i - (w_wave i + r_q i)) ^ 2 =
      ∑ i : Fin d, ((w i - w_wave i) - r_q i) ^ 2 :=
    Finset.sum_congr rfl fun i _ => by ring
  rw [heq]
  have hprod_lt : s_res * R_cov < s_raw * R_cov := mul_lt_mul_of_pos_right hs hpos
  have hprod_nn : 0 ≤ s_res * R_cov := mul_nonneg hs_nn hpos.le
  have hsq : (s_res * R_cov) ^ 2 < (s_raw * R_cov) ^ 2 := by nlinarith
  exact lt_of_le_of_lt hq hsq

/-- **`A4` — End-to-End Algebraic `GPT-2` Winner Certification:**
Composing nested `E₈` lattice error `ε_lat`, zero-transcendental activation error `ε_act`, and
wave-residual error `ε_wave` strictly preserves the exact FP64 argmax winner `w` over all rivals
`y ≠ w` whenever `2 (ε_lat + ε_act + ε_wave) < s_alg w - s_alg y`. -/
theorem algebraic_gpt2_end_to_end_winner_certification
    {Y : Type*} (s_true s_alg : Y → ℝ) (w : Y) (eps_lat eps_act eps_wave : ℝ)
    (herr : ∀ y : Y, |s_true y - s_alg y| ≤ eps_lat + eps_act + eps_wave)
    (hmargin : ∀ y : Y, y ≠ w → 2 * (eps_lat + eps_act + eps_wave) < s_alg w - s_alg y) :
    ∀ y : Y, y ≠ w → s_true y < s_true w := by
  intro y hy
  have hw := abs_le.mp (herr w)
  have hy' := abs_le.mp (herr y)
  have hm := hmargin y hy
  linarith

end AlgebraicGPT2Parity

end AlgebraicInference.Runtime.AlgebraicE8LatticeWavePadeParityAtlas
