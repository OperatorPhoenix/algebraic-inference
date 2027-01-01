import Mathlib
import VerificationKernel.Kernel.Decisions.ConservedProjection
import AlgebraicInference.Geometry.QuantizationLatticeGeometry
import AlgebraicInference.Foundations.ConeAndWallBall
import AlgebraicInference.Foundations.ControlFlipLaw

/-!
# Sharp `ℓ_∞` Quantized Top-`k` Routing, Orthogonal Router-Gauge Non-Commutativity & SmoothQuant-to-`ControlFlipLaw` Minimax

Machine-checked, `0 sorry` formalization bridging four modules:
- `VerificationKernel.Kernel.Decisions.ConservedProjection` (`gain_commutes_iff`, previously unimported in `AlgebraicInference`),
- `AlgebraicInference.Geometry.QuantizationLatticeGeometry` (`l1Norm`, `dotOn`, `UniformQuantError`,
  `advQuantized`, `maxNormStep`, `smoothAct`, `smoothWeight`, `sharp_uniform_quant_no_flip_iff`),
- `AlgebraicInference.Foundations.ConeAndWallBall` (`TopKCone`, `wallPairs`,
  `wallDist`, `topKRadius`),
- `AlgebraicInference.Foundations.ControlFlipLaw` (`grossMass`, `kappa`, `flipRadius`, `fanMargin`).

## Main Theorems (pure `NO DATA` general-law extent, 3 standard axioms, zero bundled `A ∧ B`)

1. **Sharp `ℓ_∞` Quantized Top-`k` Routing Radius (`topKRadiusL1`) & Exact `↔` Law:**
   - `wallDistL1`, `topKRadiusL1`: exact `ℓ_1`-normalized cross-boundary wall distance
     `⟨W_i - W_j, x⟩ / ‖W_i - W_j‖_1` and its minimum over `wallPairs S`.
   - `advQuantizedVec_hits_wall_at_topKRadiusL1`, `advQuantizedVec_exits_topKCone_of_ge_topKRadiusL1`,
     `advQuantizedVec_strict_flip_of_gt_topKRadiusL1`: explicit grid-alignment adversary exiting
     `TopKCone W S` at `Δ / 2 = topKRadiusL1` and strictly flipping above it.
   - **`sharp_quantized_topk_routing_iff`**: every `Δ`-accurate `ℓ_∞` quantization preserves
     `qx ∈ TopKCone W S` **if and only if** `Δ / 2 < topKRadiusL1 W S hwall x`.
   - **`topKRadiusL1_sandwich_lower`** & **`topKRadiusL1_sandwich_upper`**:
     `topKRadius W S hwall x / √d ≤ topKRadiusL1 W S hwall x ≤ topKRadius W S hwall x`, with exact
     endpoint attainment on 1-sparse walls (`‖v‖_1 = ‖v‖_2`, full `√d` improvement over the loose
     Euclidean cube-to-sphere bound) and flat `(±1, …, ±1)` walls (`‖v‖_1 = √d ‖v‖_2`).
2. **Orthogonal Router-Gauge Non-Commutativity (`ConservedProjection` Closure over `O(d)`):**
   - `diag_gain_commutes_matrix_iff`: `Matrix.mulVec` lift of `ConservedProjection.gain_commutes_iff`.
   - **`diag_gain_commutes_orthogonal_router_iff`**: a diagonal SmoothQuant/RMSNorm gain `diag(g)`
     commutes with every orthogonal router/residual transform `Q ∈ O(d)` (`Qᵀ * Q = 1`)
     **if and only if** `g` is scalar (`∀ i j, g i = g j`).
   - `diag_gain_conj_orthogonal_iff` and `diag_gain_nonscalar_swap_defect`: conjugation form
     `Qᵀ diag(g) Q = diag(g)` and exact `|g_i - g_j|` commutator defect on `swapMatrix i j`.
3. **SmoothQuant-to-`ControlFlipLaw` Minimax Floor, Equality `↔` & Exact `flipRadius`/`kappa` Law:**
   - `smoothQuant_maxNorm_excess_eq`: exact nonnegative excess decomposition of the SmoothQuant
     max-norm worst-case readout error above `(1 / (2 Q)) * grossMass(w ⊙ x)`.
   - **`smoothQuant_maxNorm_minimax_grossMass_le`**: for every positive diagonal gauge `g > 0`,
     `(1 / (2 Q)) * grossMass s (w ⊙ x) ≤ (maxNormStep s hs Q (smoothAct g x) / 2) * ‖smoothWeight g w‖_1`.
   - **`smoothQuant_maxNorm_minimax_grossMass_eq_iff`**: equality holds **if and only if** every
     active coordinate (`w k ≠ 0`) equalizes `|smoothAct g x k| = sup_{j ∈ s} |smoothAct g x j|`.
   - **`smoothQuant_exists_gauge_noFlip_iff_lt_flipRadius`** &
     **`smoothQuant_exists_gauge_noFlip_iff_kappa_lt`**: for any positive readout `0 < dotOn s w x`,
     there exists a positive SmoothQuant diagonal gauge `g > 0` preventing all max-norm
     quantization sign flips **if and only if** `1 / (2 Q) < flipRadius s (w ⊙ x)`
     (equivalently `kappa s (w ⊙ x) < 2 Q`) — unconditionally, even when some coordinates have
     `x k = 0` and `w k ≠ 0`.
   - `smoothQuant_topKCone_iff`: SmoothQuant diagonal rescaling preserves `TopKCone` membership
     identically.
-/

namespace AlgebraicInference.Geometry.QuantizedTopKSmoothQuantMinimax
open VerificationKernel.Foundations.DecisionContracts.ControlFlipLaw

open scoped BigOperators Matrix
open Finset
open AlgebraicInference.Geometry.QuantizationLatticeGeometry
open AlgebraicInference.Foundations.ConeAndWallBall
open AlgebraicInference.Foundations.ControlFlipLaw
open VerificationKernel.Mechanics.Recovered.ConservedProjection

/-! ## Section 1: Sharp `ℓ_∞` Quantized Top-`k` Routing Radius & Euclidean–`ℓ₁` Sandwich -/

section SharpQuantizedTopK

/-- Signed `ℓ_1`-normalized distance from `x` to the wall hyperplane `⟨W_{p.1} - W_{p.2}, ·⟩ = 0`
in `EuclideanSpace ℝ (Fin d)`. -/
noncomputable def wallDistL1 {ι : Type*} {d : ℕ}
    (W : ι → EuclideanSpace ℝ (Fin d)) (x : EuclideanSpace ℝ (Fin d)) (p : ι × ι) : ℝ :=
  inner ℝ (W p.1 - W p.2) x / l1Norm Finset.univ (fun k : Fin d => (W p.1 - W p.2) k)

/-- Exact `ℓ_∞` quantized Top-`k` margin radius
`r_1*(x, S) = min_{i ∈ S, j ∉ S} ⟨W_i - W_j, x⟩ / ‖W_i - W_j‖_1`. -/
noncomputable def topKRadiusL1 {ι : Type*} [Fintype ι] [DecidableEq ι] {d : ℕ}
    (W : ι → EuclideanSpace ℝ (Fin d)) (S : Finset ι) (hwall : (wallPairs S).Nonempty)
    (x : EuclideanSpace ℝ (Fin d)) : ℝ :=
  (wallPairs S).inf' hwall (wallDistL1 W x)

/-- Explicit adversarial `Δ`-quantization of `x` in `EuclideanSpace ℝ (Fin d)` opposing wall `p`. -/
noncomputable def advQuantizedVec {ι : Type*} {d : ℕ}
    (W : ι → EuclideanSpace ℝ (Fin d)) (p : ι × ι) (Δ : ℝ)
    (x : EuclideanSpace ℝ (Fin d)) : EuclideanSpace ℝ (Fin d) :=
  (EuclideanSpace.equiv (Fin d) ℝ).symm
    (advQuantized (fun k : Fin d => (W p.1 - W p.2) k) Δ (fun k : Fin d => x k))

private theorem inner_eq_dotOn {d : ℕ} (v x : EuclideanSpace ℝ (Fin d)) :
    inner ℝ v x = dotOn Finset.univ (fun k : Fin d => v k) (fun k : Fin d => x k) := by
  rw [EuclideanSpace.inner_eq_star_dotProduct]
  simp only [star_trivial, dotProduct, dotOn]
  exact Finset.sum_congr rfl fun _ _ => mul_comm _ _

/-- **Norm Comparison (Lower):** On `ℝ^d`, `‖v‖_2 ≤ ‖v‖_1`. -/
theorem l2_norm_le_l1Norm {d : ℕ} (v : EuclideanSpace ℝ (Fin d)) :
    ‖v‖ ≤ l1Norm Finset.univ (fun k : Fin d => v k) := by
  have h1_nn : 0 ≤ l1Norm Finset.univ (fun k : Fin d => v k) := l1Norm_nonneg _ _
  have hsq : ‖v‖ ^ 2 ≤ (l1Norm Finset.univ (fun k : Fin d => v k)) ^ 2 := by
    rw [EuclideanSpace.norm_sq_eq]
    calc
      ∑ k : Fin d, ‖v k‖ ^ 2
        = ∑ k : Fin d, |v k| * |v k| := by
            refine Finset.sum_congr rfl fun k _ => ?_
            simp [Real.norm_eq_abs, pow_two]
      _ ≤ ∑ k : Fin d, |v k| * l1Norm Finset.univ (fun j : Fin d => v j) := by
            refine Finset.sum_le_sum fun k _ => ?_
            exact mul_le_mul_of_nonneg_left
              (Finset.single_le_sum (f := fun j : Fin d => |v j|)
                (fun _ _ => abs_nonneg _) (Finset.mem_univ k))
              (abs_nonneg _)
      _ = (l1Norm Finset.univ (fun k : Fin d => v k)) ^ 2 := by
            rw [← Finset.sum_mul]
            simp [l1Norm, pow_two]
  nlinarith [norm_nonneg v, sq_nonneg (l1Norm Finset.univ (fun k : Fin d => v k) - ‖v‖)]

/-- **Norm Comparison (Upper / Cauchy–Schwarz):** On `ℝ^d`, `‖v‖_1 ≤ √d · ‖v‖_2`. -/
theorem l1Norm_le_sqrt_dim_mul_l2_norm {d : ℕ} (v : EuclideanSpace ℝ (Fin d)) :
    l1Norm Finset.univ (fun k : Fin d => v k) ≤ Real.sqrt (d : ℝ) * ‖v‖ := by
  have hrhs_nn : 0 ≤ Real.sqrt (d : ℝ) * ‖v‖ := by positivity
  have hsq : (l1Norm Finset.univ (fun k : Fin d => v k)) ^ 2 ≤ (Real.sqrt (d : ℝ) * ‖v‖) ^ 2 := by
    have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin d))
      (fun _ => (1 : ℝ)) (fun k => |v k|)
    have hlhs : (∑ k : Fin d, (1 : ℝ) * |v k|) ^ 2 =
        (l1Norm Finset.univ (fun k : Fin d => v k)) ^ 2 := by
      simp [l1Norm]
    have hrhs : (∑ _k : Fin d, (1 : ℝ) ^ 2) * (∑ k : Fin d, |v k| ^ 2) =
        (Real.sqrt (d : ℝ) * ‖v‖) ^ 2 := by
      rw [mul_pow, Real.sq_sqrt (Nat.cast_nonneg d), EuclideanSpace.norm_sq_eq]
      simp [Real.norm_eq_abs]
    linarith [hcs, hlhs, hrhs]
  nlinarith [l1Norm_nonneg Finset.univ (fun k : Fin d => v k),
    sq_nonneg (Real.sqrt (d : ℝ) * ‖v‖ - l1Norm Finset.univ (fun k : Fin d => v k))]

/-- Exact `ℓ_1 = ℓ_2` attainment on any 1-sparse vector (gives full `√d` advantage for `topKRadiusL1`). -/
theorem l1Norm_eq_l2_norm_of_one_sparse {d : ℕ} (v : EuclideanSpace ℝ (Fin d)) (k₀ : Fin d)
    (hsparse : ∀ k : Fin d, k ≠ k₀ → v k = 0) :
    l1Norm Finset.univ (fun k : Fin d => v k) = ‖v‖ := by
  have hl1 : l1Norm Finset.univ (fun k : Fin d => v k) = |v k₀| := by
    unfold l1Norm
    rw [Finset.sum_eq_single k₀]
    · intro k _ hk; simp [hsparse k hk]
    · intro h; exact absurd (Finset.mem_univ k₀) h
  have hl2_sq : ‖v‖ ^ 2 = |v k₀| ^ 2 := by
    rw [EuclideanSpace.norm_sq_eq, Finset.sum_eq_single k₀]
    · simp [Real.norm_eq_abs]
    · intro k _ hk; simp [hsparse k hk]
    · intro h; exact absurd (Finset.mem_univ k₀) h
  have hl2 : ‖v‖ = |v k₀| := by
    nlinarith [norm_nonneg v, abs_nonneg (v k₀), sq_nonneg (‖v‖ - |v k₀|)]
  rw [hl1, hl2]

/-- Exact `ℓ_1 = √d · ℓ_2` attainment on any flat-magnitude vector `|v k| = c` (`0 ≤ c`). -/
theorem l1Norm_eq_sqrt_dim_mul_l2_norm_of_flat {d : ℕ} (v : EuclideanSpace ℝ (Fin d)) {c : ℝ}
    (hc : 0 ≤ c) (hflat : ∀ k : Fin d, |v k| = c) :
    l1Norm Finset.univ (fun k : Fin d => v k) = Real.sqrt (d : ℝ) * ‖v‖ := by
  have hl1 : l1Norm Finset.univ (fun k : Fin d => v k) = (d : ℝ) * c := by
    unfold l1Norm
    simp [hflat]
  have hl2_sq : ‖v‖ ^ 2 = (d : ℝ) * c ^ 2 := by
    rw [EuclideanSpace.norm_sq_eq]
    have hterm : ∀ k ∈ (Finset.univ : Finset (Fin d)), ‖v k‖ ^ 2 = c ^ 2 := fun k _ => by
      rw [Real.norm_eq_abs, hflat k]
    rw [Finset.sum_congr rfl hterm]
    simp
  have hl2 : ‖v‖ = Real.sqrt (d : ℝ) * c := by
    have hsq : ‖v‖ ^ 2 = (Real.sqrt (d : ℝ) * c) ^ 2 := by
      rw [hl2_sq, mul_pow, Real.sq_sqrt (Nat.cast_nonneg d)]
    have hrhs_nn : 0 ≤ Real.sqrt (d : ℝ) * c := by positivity
    nlinarith [norm_nonneg v, sq_nonneg (‖v‖ - Real.sqrt (d : ℝ) * c)]
  rw [hl1, hl2, ← mul_assoc, Real.mul_self_sqrt (Nat.cast_nonneg d)]

theorem wallNormal_l1Norm_pos_of_mem_topKCone {ι : Type*} {d : ℕ}
    {W : ι → EuclideanSpace ℝ (Fin d)} {S : Finset ι} {x : EuclideanSpace ℝ (Fin d)}
    (hx : x ∈ TopKCone W S) {i j : ι} (hi : i ∈ S) (hj : j ∉ S) :
    0 < l1Norm Finset.univ (fun k : Fin d => (W i - W j) k) :=
  lt_of_lt_of_le (wallNormal_norm_pos_of_mem_topKCone hx hi hj) (l2_norm_le_l1Norm (W i - W j))

theorem dim_pos_of_mem_topKCone {ι : Type*} [Fintype ι] [DecidableEq ι] {d : ℕ}
    {W : ι → EuclideanSpace ℝ (Fin d)} {S : Finset ι} (hwall : (wallPairs S).Nonempty)
    {x : EuclideanSpace ℝ (Fin d)} (hx : x ∈ TopKCone W S) :
    0 < d := by
  obtain ⟨p, hp⟩ := hwall
  have hp' := (mem_wallPairs_iff S p).mp hp
  have hpos := wallNormal_l1Norm_pos_of_mem_topKCone hx hp'.1 hp'.2
  by_contra hd
  have hd0 : d = 0 := Nat.eq_zero_of_not_pos hd
  subst hd0
  simp [l1Norm] at hpos

theorem wallDistL1_pos_of_mem_topKCone {ι : Type*} {d : ℕ}
    {W : ι → EuclideanSpace ℝ (Fin d)} {S : Finset ι} {x : EuclideanSpace ℝ (Fin d)}
    (hx : x ∈ TopKCone W S) {i j : ι} (hi : i ∈ S) (hj : j ∉ S) :
    0 < wallDistL1 W x (i, j) :=
  div_pos (hx i hi j hj) (wallNormal_l1Norm_pos_of_mem_topKCone hx hi hj)

/-- Every interior point `x ∈ TopKCone W S` has strictly positive `ℓ_∞` wall-distance radius. -/
theorem topKRadiusL1_pos {ι : Type*} [Fintype ι] [DecidableEq ι] {d : ℕ}
    {W : ι → EuclideanSpace ℝ (Fin d)} {S : Finset ι} (hwall : (wallPairs S).Nonempty)
    {x : EuclideanSpace ℝ (Fin d)} (hx : x ∈ TopKCone W S) :
    0 < topKRadiusL1 W S hwall x := by
  rw [topKRadiusL1, Finset.lt_inf'_iff]
  intro p hp
  rw [mem_wallPairs_iff] at hp
  exact wallDistL1_pos_of_mem_topKCone hx hp.1 hp.2

/-- Positive homogeneity of `topKRadiusL1` in the input `x`. -/
theorem topKRadiusL1_pos_smul {ι : Type*} [Fintype ι] [DecidableEq ι] {d : ℕ}
    (W : ι → EuclideanSpace ℝ (Fin d)) (S : Finset ι) (hwall : (wallPairs S).Nonempty)
    {α : ℝ} (hα : 0 < α) (x : EuclideanSpace ℝ (Fin d)) :
    topKRadiusL1 W S hwall (α • x) = α * topKRadiusL1 W S hwall x := by
  have hwd : ∀ p : ι × ι, wallDistL1 W (α • x) p = α * wallDistL1 W x p := fun p => by
    simp only [wallDistL1, real_inner_smul_right, mul_div_assoc]
  apply le_antisymm
  · obtain ⟨p, hp, hpeq⟩ := Finset.exists_mem_eq_inf' hwall (wallDistL1 W x)
    calc topKRadiusL1 W S hwall (α • x)
        ≤ wallDistL1 W (α • x) p := Finset.inf'_le _ hp
      _ = α * topKRadiusL1 W S hwall x := by rw [hwd p, ← hpeq]; rfl
  · simp only [topKRadiusL1]
    rw [Finset.le_inf'_iff]
    intro p hp
    rw [hwd p]
    exact mul_le_mul_of_nonneg_left (Finset.inf'_le (wallDistL1 W x) hp) hα.le

theorem advQuantizedVec_coord_err {ι : Type*} {d : ℕ}
    (W : ι → EuclideanSpace ℝ (Fin d)) (p : ι × ι) {Δ : ℝ} (hΔ : 0 ≤ Δ)
    (x : EuclideanSpace ℝ (Fin d)) (k : Fin d) :
    |advQuantizedVec W p Δ x k - x k| ≤ Δ / 2 := by
  have hadm := advQuantized_admissible Finset.univ
    (fun j : Fin d => (W p.1 - W p.2) j) (fun j : Fin d => x j) hΔ k (Finset.mem_univ k)
  simpa [advQuantizedVec] using hadm

theorem advQuantizedVec_inner_eq {ι : Type*} {d : ℕ}
    (W : ι → EuclideanSpace ℝ (Fin d)) (p : ι × ι) (Δ : ℝ)
    (x : EuclideanSpace ℝ (Fin d)) :
    inner ℝ (W p.1 - W p.2) (advQuantizedVec W p Δ x) =
      inner ℝ (W p.1 - W p.2) x - (Δ / 2) * l1Norm Finset.univ (fun k : Fin d => (W p.1 - W p.2) k) := by
  rw [inner_eq_dotOn, inner_eq_dotOn]
  have hcoord : (fun k : Fin d => advQuantizedVec W p Δ x k) =
      advQuantized (fun k : Fin d => (W p.1 - W p.2) k) Δ (fun k : Fin d => x k) := by
    funext k
    simp [advQuantizedVec]
  rw [hcoord, advQuantized_dot_eq]

/-- **Exact Boundary Attainment (`Δ / 2 = topKRadiusL1`):** on an attaining wall pair `p*`,
`advQuantizedVec` collapses the wall margin identically to `0`. -/
theorem advQuantizedVec_hits_wall_at_topKRadiusL1 {ι : Type*} [Fintype ι] [DecidableEq ι] {d : ℕ}
    {W : ι → EuclideanSpace ℝ (Fin d)} {S : Finset ι} (hwall : (wallPairs S).Nonempty)
    {x : EuclideanSpace ℝ (Fin d)} (hx : x ∈ TopKCone W S)
    {p : ι × ι} (hp : p ∈ wallPairs S)
    (hmin : wallDistL1 W x p = topKRadiusL1 W S hwall x) :
    inner ℝ (W p.1 - W p.2) (advQuantizedVec W p (2 * topKRadiusL1 W S hwall x) x) = 0 := by
  have hp' := (mem_wallPairs_iff S p).mp hp
  have hl1_pos := wallNormal_l1Norm_pos_of_mem_topKCone hx hp'.1 hp'.2
  rw [advQuantizedVec_inner_eq, ← hmin, wallDistL1]
  field_simp [hl1_pos.ne']
  ring

/-- **Cone Exit at or Above `topKRadiusL1`:** whenever `topKRadiusL1 ≤ Δ / 2`, the adversarial
quantization on an attaining wall exits `TopKCone W S`. -/
theorem advQuantizedVec_exits_topKCone_of_ge_topKRadiusL1 {ι : Type*} [Fintype ι] [DecidableEq ι]
    {d : ℕ} {W : ι → EuclideanSpace ℝ (Fin d)} {S : Finset ι} (hwall : (wallPairs S).Nonempty)
    {x : EuclideanSpace ℝ (Fin d)} (hx : x ∈ TopKCone W S)
    {p : ι × ι} (hp : p ∈ wallPairs S)
    (hmin : wallDistL1 W x p = topKRadiusL1 W S hwall x)
    {Δ : ℝ} (hge : topKRadiusL1 W S hwall x ≤ Δ / 2) :
    advQuantizedVec W p Δ x ∉ TopKCone W S := by
  intro hmem
  have hp' := (mem_wallPairs_iff S p).mp hp
  have hl1_pos := wallNormal_l1Norm_pos_of_mem_topKCone hx hp'.1 hp'.2
  have hpos := hmem p.1 hp'.1 p.2 hp'.2
  rw [advQuantizedVec_inner_eq] at hpos
  have hge' : wallDistL1 W x p ≤ Δ / 2 := hmin.symm ▸ hge
  rw [wallDistL1, div_le_iff₀ hl1_pos] at hge'
  linarith

/-- **Strict Routing Inversion Above `topKRadiusL1`:** whenever `topKRadiusL1 < Δ / 2`, the
adversarial quantization strictly flips the attaining wall margin negative. -/
theorem advQuantizedVec_strict_flip_of_gt_topKRadiusL1 {ι : Type*} [Fintype ι] [DecidableEq ι]
    {d : ℕ} {W : ι → EuclideanSpace ℝ (Fin d)} {S : Finset ι} (hwall : (wallPairs S).Nonempty)
    {x : EuclideanSpace ℝ (Fin d)} (hx : x ∈ TopKCone W S)
    {p : ι × ι} (hp : p ∈ wallPairs S)
    (hmin : wallDistL1 W x p = topKRadiusL1 W S hwall x)
    {Δ : ℝ} (hgt : topKRadiusL1 W S hwall x < Δ / 2) :
    inner ℝ (W p.1 - W p.2) (advQuantizedVec W p Δ x) < 0 := by
  have hp' := (mem_wallPairs_iff S p).mp hp
  have hl1_pos := wallNormal_l1Norm_pos_of_mem_topKCone hx hp'.1 hp'.2
  rw [advQuantizedVec_inner_eq]
  have hgt' : wallDistL1 W x p < Δ / 2 := hmin.symm ▸ hgt
  rw [wallDistL1, div_lt_iff₀ hl1_pos] at hgt'
  linarith

/-- **Sharp `ℓ_∞` Quantized Top-`k` Routing Characterization (`↔`):**
For any `x ∈ TopKCone W S` and step size `Δ ≥ 0`, every coordinatewise `Δ`-accurate quantization
`qx` (`∀ k, |qx k - x k| ≤ Δ / 2`) preserves strict Top-`k` routing (`qx ∈ TopKCone W S`)
**if and only if** `Δ / 2 < topKRadiusL1 W S hwall x`. -/
theorem sharp_quantized_topk_routing_iff {ι : Type*} [Fintype ι] [DecidableEq ι] {d : ℕ}
    (W : ι → EuclideanSpace ℝ (Fin d)) (S : Finset ι) (hwall : (wallPairs S).Nonempty)
    {x : EuclideanSpace ℝ (Fin d)} (hx : x ∈ TopKCone W S) {Δ : ℝ} (hΔ : 0 ≤ Δ) :
    (∀ qx : EuclideanSpace ℝ (Fin d), (∀ k : Fin d, |qx k - x k| ≤ Δ / 2) → qx ∈ TopKCone W S) ↔
      Δ / 2 < topKRadiusL1 W S hwall x := by
  constructor
  · intro hall
    rw [topKRadiusL1, Finset.lt_inf'_iff]
    intro p hp
    have hp' := (mem_wallPairs_iff S p).mp hp
    have hl1_pos := wallNormal_l1Norm_pos_of_mem_topKCone hx hp'.1 hp'.2
    have hmem := hall (advQuantizedVec W p Δ x) (advQuantizedVec_coord_err W p hΔ x)
    have hpos := hmem p.1 hp'.1 p.2 hp'.2
    rw [advQuantizedVec_inner_eq] at hpos
    rw [wallDistL1, lt_div_iff₀ hl1_pos]
    linarith
  · intro hlt qx herr
    refine quantized_topk_routing_preserved_l1 W S x qx Δ herr ?_
    intro i hi j hj
    have hp : (i, j) ∈ wallPairs S := (mem_wallPairs_iff S (i, j)).mpr ⟨hi, hj⟩
    have hl1_pos := wallNormal_l1Norm_pos_of_mem_topKCone hx hi hj
    have hwall_lt : Δ / 2 < wallDistL1 W x (i, j) :=
      lt_of_lt_of_le hlt (Finset.inf'_le (wallDistL1 W x) hp)
    exact (lt_div_iff₀ hl1_pos).mp hwall_lt

/-- Per-wall lower comparison: `wallDist / √d ≤ wallDistL1`. -/
theorem wallDistL1_ge_wallDist_div_sqrt {ι : Type*} {d : ℕ}
    {W : ι → EuclideanSpace ℝ (Fin d)} {S : Finset ι} {x : EuclideanSpace ℝ (Fin d)}
    (hx : x ∈ TopKCone W S) {p : ι × ι} (hp1 : p.1 ∈ S) (hp2 : p.2 ∉ S) :
    wallDist W x p / Real.sqrt (d : ℝ) ≤ wallDistL1 W x p := by
  have hm : 0 < inner ℝ (W p.1 - W p.2) x := hx p.1 hp1 p.2 hp2
  have hl2 : 0 < ‖W p.1 - W p.2‖ := wallNormal_norm_pos_of_mem_topKCone hx hp1 hp2
  have hl1 : 0 < l1Norm Finset.univ (fun k : Fin d => (W p.1 - W p.2) k) :=
    wallNormal_l1Norm_pos_of_mem_topKCone hx hp1 hp2
  have hle := l1Norm_le_sqrt_dim_mul_l2_norm (W p.1 - W p.2)
  have hsqrt_pos : 0 < Real.sqrt (d : ℝ) := by
    have hprod : 0 < Real.sqrt (d : ℝ) * ‖W p.1 - W p.2‖ := lt_of_lt_of_le hl1 hle
    exact pos_of_mul_pos_left hprod hl2.le
  unfold wallDist wallDistL1
  rw [div_div, mul_comm ‖W p.1 - W p.2‖ (Real.sqrt (d : ℝ))]
  exact div_le_div_of_nonneg_left hm.le hl1 hle

/-- Per-wall upper comparison: `wallDistL1 ≤ wallDist`. -/
theorem wallDistL1_le_wallDist {ι : Type*} {d : ℕ}
    {W : ι → EuclideanSpace ℝ (Fin d)} {S : Finset ι} {x : EuclideanSpace ℝ (Fin d)}
    (hx : x ∈ TopKCone W S) {p : ι × ι} (hp1 : p.1 ∈ S) (hp2 : p.2 ∉ S) :
    wallDistL1 W x p ≤ wallDist W x p := by
  have hm : 0 < inner ℝ (W p.1 - W p.2) x := hx p.1 hp1 p.2 hp2
  have hl2 : 0 < ‖W p.1 - W p.2‖ := wallNormal_norm_pos_of_mem_topKCone hx hp1 hp2
  unfold wallDist wallDistL1
  exact div_le_div_of_nonneg_left hm.le hl2 (l2_norm_le_l1Norm (W p.1 - W p.2))

/-- **Euclidean–`ℓ₁` Radius Sandwich (Lower):**
`topKRadius W S hwall x / √d ≤ topKRadiusL1 W S hwall x`.
Thus the sharp `ℓ_∞` threshold `topKRadiusL1` always improves upon (or matches) the Euclidean
cube-to-sphere threshold `topKRadius / √d` from `quantized_topk_routing_preserved`. -/
theorem topKRadiusL1_sandwich_lower {ι : Type*} [Fintype ι] [DecidableEq ι] {d : ℕ}
    (W : ι → EuclideanSpace ℝ (Fin d)) (S : Finset ι) (hwall : (wallPairs S).Nonempty)
    {x : EuclideanSpace ℝ (Fin d)} (hx : x ∈ TopKCone W S) :
    topKRadius W S hwall x / Real.sqrt (d : ℝ) ≤ topKRadiusL1 W S hwall x := by
  have hd_pos : 0 < d := dim_pos_of_mem_topKCone hwall hx
  have hsqrt_pos : 0 < Real.sqrt (d : ℝ) := Real.sqrt_pos.mpr (Nat.cast_pos.mpr hd_pos)
  rw [topKRadiusL1, Finset.le_inf'_iff]
  intro p hp
  have hp' := (mem_wallPairs_iff S p).mp hp
  calc
    topKRadius W S hwall x / Real.sqrt (d : ℝ)
      ≤ wallDist W x p / Real.sqrt (d : ℝ) :=
        div_le_div_of_nonneg_right (Finset.inf'_le (wallDist W x) hp) hsqrt_pos.le
    _ ≤ wallDistL1 W x p := wallDistL1_ge_wallDist_div_sqrt hx hp'.1 hp'.2

/-- **Euclidean–`ℓ₁` Radius Sandwich (Upper):**
`topKRadiusL1 W S hwall x ≤ topKRadius W S hwall x`. -/
theorem topKRadiusL1_sandwich_upper {ι : Type*} [Fintype ι] [DecidableEq ι] {d : ℕ}
    (W : ι → EuclideanSpace ℝ (Fin d)) (S : Finset ι) (hwall : (wallPairs S).Nonempty)
    {x : EuclideanSpace ℝ (Fin d)} (hx : x ∈ TopKCone W S) :
    topKRadiusL1 W S hwall x ≤ topKRadius W S hwall x := by
  rw [topKRadius, Finset.le_inf'_iff]
  intro p hp
  have hp' := (mem_wallPairs_iff S p).mp hp
  calc
    topKRadiusL1 W S hwall x
      ≤ wallDistL1 W x p := Finset.inf'_le (wallDistL1 W x) hp
    _ ≤ wallDist W x p := wallDistL1_le_wallDist hx hp'.1 hp'.2

end SharpQuantizedTopK

/-! ## Section 2: Orthogonal Router-Gauge Non-Commutativity (`ConservedProjection` Closure) -/

section OrthogonalRouterCommutant

/-- Orthogonal coordinate-swap permutation matrix for `Equiv.swap i j` on `Fin d`. -/
def swapMatrix {d : ℕ} (i j : Fin d) : Matrix (Fin d) (Fin d) ℝ :=
  Matrix.of fun r c => if Equiv.swap i j c = r then (1 : ℝ) else 0

theorem swapMatrix_transpose {d : ℕ} (i j : Fin d) :
    (swapMatrix i j)ᵀ = swapMatrix i j := by
  ext r c
  simp only [Matrix.transpose_apply, swapMatrix, Matrix.of_apply]
  have hiff : Equiv.swap i j r = c ↔ Equiv.swap i j c = r := by
    constructor <;> intro h <;> rw [← h, Equiv.swap_apply_self]
  by_cases h : Equiv.swap i j r = c
  · rw [if_pos h, if_pos (hiff.mp h)]
  · rw [if_neg h, if_neg (fun h' => h (hiff.mpr h'))]

theorem swapMatrix_orthogonal {d : ℕ} (i j : Fin d) :
    (swapMatrix i j)ᵀ * swapMatrix i j = 1 := by
  rw [swapMatrix_transpose]
  ext r c
  simp only [Matrix.mul_apply, swapMatrix, Matrix.of_apply]
  rw [Finset.sum_eq_single (Equiv.swap i j c)]
  · by_cases hrc : r = c
    · subst hrc; simp
    · simp [hrc, Ne.symm hrc]
  · intro k _ hk
    simp [Ne.symm hk]
  · intro h; exact absurd (Finset.mem_univ _) h

theorem swapMatrix_apply_eq_one {d : ℕ} (i j : Fin d) :
    swapMatrix i j i j = 1 := by
  simp [swapMatrix]

/-- Direct `Matrix.mulVec` lift of `VerificationKernel.Mechanics.Recovered.ConservedProjection.gain_commutes_iff`. -/
theorem diag_gain_commutes_matrix_iff {d : ℕ} (Q : Matrix (Fin d) (Fin d) ℝ) (g : Fin d → ℝ) :
    (∀ x : Fin d → ℝ, ∀ i : Fin d, g i * (Q.mulVec x i) = Q.mulVec (fun j => g j * x j) i) ↔
      ∀ i j : Fin d, g i = g j ∨ Q i j = 0 := by
  simpa [Matrix.mulVec, dotProduct] using
    VerificationKernel.Mechanics.Recovered.ConservedProjection.gain_commutes_iff (fun i j => Q i j) g

/-- **Exact Orthogonal Router-Gauge Commutant Closure (`O(d)`):**
Closing `ConservedProjection.gain_commutes_iff` over the full orthogonal group `O(d)`:
a diagonal gain `diag(g)` commutes with every orthogonal matrix `Q` (`Qᵀ * Q = 1`)
**if and only if** `g` is scalar (`∀ i j, g i = g j`). -/
theorem diag_gain_commutes_orthogonal_router_iff {d : ℕ} (g : Fin d → ℝ) :
    (∀ Q : Matrix (Fin d) (Fin d) ℝ, Qᵀ * Q = 1 →
      ∀ x : Fin d → ℝ, ∀ i : Fin d, g i * (Q.mulVec x i) = Q.mulVec (fun j => g j * x j) i) ↔
    ∀ i j : Fin d, g i = g j := by
  constructor
  · intro hall i j
    have hcomm := (diag_gain_commutes_matrix_iff (swapMatrix i j) g).mp
      (hall (swapMatrix i j) (swapMatrix_orthogonal i j)) i j
    rcases hcomm with hEq | hzero
    · exact hEq
    · rw [swapMatrix_apply_eq_one] at hzero
      norm_num at hzero
  · intro hscalar Q _ x i
    exact (diag_gain_commutes_matrix_iff Q g).mpr (fun r c => Or.inl (hscalar r c)) x i

private theorem mul_pi_single_one {d : ℕ} (g : Fin d → ℝ) (j : Fin d) :
    (fun k : Fin d => g k * (Pi.single j (1 : ℝ) : Fin d → ℝ) k) =
      (Pi.single j (g j) : Fin d → ℝ) := by
  funext k
  by_cases hk : k = j
  · subst hk; simp
  · simp [Pi.single_eq_of_ne hk]

/-- **Matrix-Conjugation Form (`Qᵀ diag(g) Q = diag(g)` over `O(d)`):**
a diagonal SmoothQuant/RMSNorm gain matrix `Matrix.diagonal g` is invariant under orthogonal
conjugation `Qᵀ * diag(g) * Q = diag(g)` for all `Q ∈ O(d)` **if and only if** `g` is scalar. -/
theorem diag_gain_conj_orthogonal_iff {d : ℕ} (g : Fin d → ℝ) :
    (∀ Q : Matrix (Fin d) (Fin d) ℝ, Qᵀ * Q = 1 →
      Qᵀ * Matrix.diagonal g * Q = Matrix.diagonal g) ↔
    ∀ i j : Fin d, g i = g j := by
  rw [← diag_gain_commutes_orthogonal_router_iff g]
  constructor
  · intro hconj Q hQ x i
    have hmul : Matrix.diagonal g * Q = Q * Matrix.diagonal g := by
      have hQ' : Q * Qᵀ = 1 := mul_eq_one_comm.mp hQ
      calc
        Matrix.diagonal g * Q = (Q * Qᵀ) * (Matrix.diagonal g * Q) := by
            rw [hQ', Matrix.one_mul]
        _ = Q * (Qᵀ * Matrix.diagonal g * Q) := by
            simp only [Matrix.mul_assoc]
        _ = Q * Matrix.diagonal g := by rw [hconj Q hQ]
    have hvec := congrFun (congrArg (fun M => M.mulVec x) hmul) i
    have hdiag : Matrix.diagonal g *ᵥ x = fun j => g j * x j := by
      ext j; simp [Matrix.mulVec_diagonal]
    rw [← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec, Matrix.mulVec_diagonal, hdiag] at hvec
    exact hvec
  · intro hcomm Q hQ
    have hmul : Matrix.diagonal g * Q = Q * Matrix.diagonal g := by
      ext i j
      have hx := hcomm Q hQ (Pi.single j (1 : ℝ)) i
      rw [mul_pi_single_one g j] at hx
      simpa [Matrix.mulVec_single, Matrix.col_apply, Matrix.diagonal_mul, Matrix.mul_diagonal,
        mul_comm] using hx
    calc
      Qᵀ * Matrix.diagonal g * Q = Qᵀ * (Matrix.diagonal g * Q) := by rw [Matrix.mul_assoc]
      _ = Qᵀ * (Q * Matrix.diagonal g) := by rw [hmul]
      _ = (Qᵀ * Q) * Matrix.diagonal g := by rw [← Matrix.mul_assoc]
      _ = Matrix.diagonal g := by rw [hQ, Matrix.one_mul]

/-- **Explicit `O(d)` Non-Commutativity Defect Witness:**
for any two coordinates `i, j` with `g i ≠ g j`, the orthogonal coordinate swap `swapMatrix i j`
yields exact nonzero commutator defect `g i - g j` on `Pi.single j 1`. -/
theorem diag_gain_nonscalar_swap_defect {d : ℕ} (g : Fin d → ℝ) (i j : Fin d) :
    g i * ((swapMatrix i j).mulVec (Pi.single j (1 : ℝ)) i) -
      (swapMatrix i j).mulVec (fun k => g k * (Pi.single j (1 : ℝ) : Fin d → ℝ) k) i = g i - g j := by
  have h1 : (swapMatrix i j).mulVec (Pi.single j (1 : ℝ)) i = 1 := by
    simp [Matrix.mulVec_single, Matrix.col_apply, swapMatrix_apply_eq_one]
  have h3 : (swapMatrix i j).mulVec (Pi.single j (g j)) i = g j := by
    simp [Matrix.mulVec_single, Matrix.col_apply, swapMatrix_apply_eq_one]
  rw [h1, mul_pi_single_one g j, h3, mul_one]

end OrthogonalRouterCommutant

/-! ## Section 3: SmoothQuant-to-`ControlFlipLaw` Minimax Floor, Equality `↔` & Exact `flipRadius` Law -/

section SmoothQuantControlFlipMinimax

/-- **Exact Nonnegative Excess Decomposition:**
For any positive SmoothQuant gauge `g > 0` on `s`, the excess of the worst-case max-norm
quantization readout error `(Δ(g⁻¹ x) / 2) * ‖g w‖_1` above `(1 / (2 Q)) * grossMass(w ⊙ x)`
is identically `(1 / (2 Q)) * ∑_{k ∈ s} (sup_j |g_j⁻¹ x_j| - |g_k⁻¹ x_k|) * (g_k |w_k|)`. -/
theorem smoothQuant_maxNorm_excess_eq {ι : Type*} (s : Finset ι) (hs : s.Nonempty)
    (w x g : ι → ℝ) (Q : ℝ) (hg : ∀ k ∈ s, 0 < g k) :
    (maxNormStep s hs Q (smoothAct g x) / 2) * l1Norm s (smoothWeight g w) -
        (1 / (2 * Q)) * grossMass s (fun k => w k * x k) =
      (1 / (2 * Q)) * ∑ k ∈ s,
        (s.sup' hs (fun j => |smoothAct g x j|) - |smoothAct g x k|) * (g k * |w k|) := by
  set M_act : ℝ := s.sup' hs (fun j => |smoothAct g x j|)
  have hl1 : l1Norm s (smoothWeight g w) = ∑ k ∈ s, g k * |w k| := by
    unfold l1Norm smoothWeight
    refine Finset.sum_congr rfl fun k hk => ?_
    rw [abs_mul, abs_of_pos (hg k hk)]
  have hgross : grossMass s (fun k => w k * x k) =
      ∑ k ∈ s, |smoothAct g x k| * (g k * |w k|) := by
    unfold grossMass smoothAct
    refine Finset.sum_congr rfl fun k hk => ?_
    have hgk : 0 < g k := hg k hk
    rw [abs_mul, abs_mul, abs_inv, abs_of_pos hgk]
    field_simp [hgk.ne']
  have hstep : maxNormStep s hs Q (smoothAct g x) / 2 = (1 / (2 * Q)) * M_act := by
    unfold maxNormStep
    ring
  rw [hstep, hl1, hgross, mul_assoc, ← mul_sub, Finset.mul_sum, ← Finset.sum_sub_distrib]
  congr 1
  refine Finset.sum_congr rfl fun k _ => ?_
  ring

/-- **SmoothQuant-to-`ControlFlipLaw` Minimax Lower Bound:**
For every positive diagonal SmoothQuant gauge `g > 0` and quantization bin scale `Q > 0`,
the worst-case symmetric max-norm quantization readout error is universally bounded below by
`(1 / (2 Q)) * grossMass s (fun k => w k * x k)`. -/
theorem smoothQuant_maxNorm_minimax_grossMass_le {ι : Type*} (s : Finset ι) (hs : s.Nonempty)
    (w x g : ι → ℝ) {Q : ℝ} (hQ : 0 < Q) (hg : ∀ k ∈ s, 0 < g k) :
    (1 / (2 * Q)) * grossMass s (fun k => w k * x k) ≤
      (maxNormStep s hs Q (smoothAct g x) / 2) * l1Norm s (smoothWeight g w) := by
  have hdiff := smoothQuant_maxNorm_excess_eq s hs w x g Q hg
  have hsum_nn : 0 ≤ ∑ k ∈ s,
      (s.sup' hs (fun j => |smoothAct g x j|) - |smoothAct g x k|) * (g k * |w k|) := by
    refine Finset.sum_nonneg fun k hk => ?_
    have hle : |smoothAct g x k| ≤ s.sup' hs (fun j => |smoothAct g x j|) :=
      Finset.le_sup' (fun j => |smoothAct g x j|) hk
    have hgw : 0 ≤ g k * |w k| := mul_nonneg (hg k hk).le (abs_nonneg _)
    exact mul_nonneg (sub_nonneg.mpr hle) hgw
  have hcoef : 0 ≤ 1 / (2 * Q) := by positivity
  linarith [mul_nonneg hcoef hsum_nn]

/-- **Exact SmoothQuant-to-`ControlFlipLaw` Minimax Equality Characterization (`↔`):**
A positive SmoothQuant diagonal gauge `g > 0` attains the exact `ControlFlipLaw` gross-mass floor
`(1 / (2 Q)) * grossMass s (w ⊙ x)` **if and only if** every active coordinate (`w k ≠ 0`)
equalizes the smoothed activation magnitude `|smoothAct g x k| = sup_{j ∈ s} |smoothAct g x j|`. -/
theorem smoothQuant_maxNorm_minimax_grossMass_eq_iff {ι : Type*} (s : Finset ι) (hs : s.Nonempty)
    (w x g : ι → ℝ) {Q : ℝ} (hQ : 0 < Q) (hg : ∀ k ∈ s, 0 < g k) :
    (maxNormStep s hs Q (smoothAct g x) / 2) * l1Norm s (smoothWeight g w) =
        (1 / (2 * Q)) * grossMass s (fun k => w k * x k) ↔
      ∀ k ∈ s, w k = 0 ∨ |smoothAct g x k| = s.sup' hs (fun j => |smoothAct g x j|) := by
  have hdiff := smoothQuant_maxNorm_excess_eq s hs w x g Q hg
  have hcoef_pos : 0 < 1 / (2 * Q) := by positivity
  have hterm_nn : ∀ k ∈ s,
      0 ≤ (s.sup' hs (fun j => |smoothAct g x j|) - |smoothAct g x k|) * (g k * |w k|) := by
    intro k hk
    exact mul_nonneg (sub_nonneg.mpr (Finset.le_sup' (fun j => |smoothAct g x j|) hk))
      (mul_nonneg (hg k hk).le (abs_nonneg _))
  rw [← sub_eq_zero, hdiff, mul_eq_zero, or_iff_right hcoef_pos.ne',
    Finset.sum_eq_zero_iff_of_nonneg hterm_nn]
  constructor
  · intro hall k hk
    rcases mul_eq_zero.mp (hall k hk) with hsup | hgw
    · exact Or.inr (sub_eq_zero.mp hsup).symm
    · rcases mul_eq_zero.mp hgw with hg0 | hw0
      · exact absurd hg0 (hg k hk).ne'
      · exact Or.inl (abs_eq_zero.mp hw0)
  · intro hall k hk
    rcases hall k hk with hw0 | heq
    · simp [hw0]
    · simp [heq]

/-- **Concrete Attainment on Nonzero Activations:**
Whenever `∀ k ∈ s, x k ≠ 0`, the activation-equalizing gauge `g k = |x k|` achieves the exact
`ControlFlipLaw` minimax floor `(1 / (2 Q)) * grossMass s (w ⊙ x)`. -/
theorem smoothQuant_absAct_gauge_attains_minimax {ι : Type*} (s : Finset ι) (hs : s.Nonempty)
    (w x : ι → ℝ) {Q : ℝ} (hQ : 0 < Q) (hx : ∀ k ∈ s, x k ≠ 0) :
    (maxNormStep s hs Q (smoothAct (fun k => |x k|) x) / 2) *
        l1Norm s (smoothWeight (fun k => |x k|) w) =
      (1 / (2 * Q)) * grossMass s (fun k => w k * x k) := by
  have hg : ∀ k ∈ s, 0 < |x k| := fun k hk => abs_pos.mpr (hx k hk)
  rw [smoothQuant_maxNorm_minimax_grossMass_eq_iff s hs w x (fun k => |x k|) hQ hg]
  have hone : ∀ k ∈ s, |smoothAct (fun j => |x j|) x k| = 1 := fun k hk => by
    unfold smoothAct
    rw [abs_mul, abs_inv, abs_abs, inv_mul_cancel₀ (hg k hk).ne']
  have hsup : s.sup' hs (fun j => |smoothAct (fun i => |x i|) x j|) = 1 := by
    apply le_antisymm
    · exact (Finset.sup'_le_iff hs _).mpr fun j hj => (hone j hj).le
    · rcases hs with ⟨k₀, hk₀⟩
      rw [← hone k₀ hk₀]
      exact Finset.le_sup' (fun j => |smoothAct (fun i => |x i|) x j|) hk₀
  intro k hk
  exact Or.inr (by rw [hone k hk, hsup])

/-- **Necessary `flipRadius` Condition for SmoothQuant No-Flip:**
If a positive SmoothQuant gauge `g > 0` keeps the worst-case max-norm quantization readout error
strictly below a positive margin `0 < dotOn s w x`, then necessarily
`1 / (2 Q) < flipRadius s (fun k => w k * x k)`. -/
theorem smoothQuant_minimax_noFlip_requires_lt_flipRadius {ι : Type*} (s : Finset ι)
    (hs : s.Nonempty) (w x g : ι → ℝ) {Q : ℝ} (hQ : 0 < Q) (hg : ∀ k ∈ s, 0 < g k)
    (hM : 0 < dotOn s w x)
    (hnoflip : (maxNormStep s hs Q (smoothAct g x) / 2) * l1Norm s (smoothWeight g w) <
      dotOn s w x) :
    1 / (2 * Q) < flipRadius s (fun k => w k * x k) := by
  have hM_fan : 0 < fanMargin s (fun k => w k * x k) := hM
  have hG_pos : 0 < grossMass s (fun k => w k * x k) := grossMass_pos_of_margin_pos hM_fan
  have hle := smoothQuant_maxNorm_minimax_grossMass_le s hs w x g hQ hg
  have hlt : (1 / (2 * Q)) * grossMass s (fun k => w k * x k) <
      fanMargin s (fun k => w k * x k) := lt_of_le_of_lt hle hnoflip
  rw [flipRadius_eq_margin_div_grossMass, lt_div_iff₀ hG_pos]
  exact hlt

/-- **Exact SmoothQuant-to-`ControlFlipLaw` Threshold Theorem (`↔`, `flipRadius` form):**
For any positive linear readout `0 < dotOn s w x` and symmetric max-norm quantizer with `Q > 0`,
there exists a positive SmoothQuant diagonal gauge `g > 0` under which EVERY admissible max-norm
quantization preserves the positive sign of the readout **if and only if**
`1 / (2 Q) < flipRadius s (fun k => w k * x k)`.
Holds unconditionally without requiring `x k ≠ 0` (zero-activation coordinates with `w k ≠ 0` are
driven arbitrarily close to the minimax floor by infinitesimal `g k = α > 0`). -/
theorem smoothQuant_exists_gauge_noFlip_iff_lt_flipRadius {ι : Type*} (s : Finset ι)
    (hs : s.Nonempty) (w x : ι → ℝ) {Q : ℝ} (hQ : 0 < Q) (hM : 0 < dotOn s w x) :
    (∃ g : ι → ℝ, (∀ k ∈ s, 0 < g k) ∧
      ∀ qx : ι → ℝ,
        UniformQuantError s (maxNormStep s hs Q (smoothAct g x)) (smoothAct g x) qx →
          0 < dotOn s (smoothWeight g w) qx) ↔
      1 / (2 * Q) < flipRadius s (fun k => w k * x k) := by
  classical
  have hM_fan : 0 < fanMargin s (fun k => w k * x k) := hM
  have hG_pos : 0 < grossMass s (fun k => w k * x k) := grossMass_pos_of_margin_pos hM_fan
  constructor
  · rintro ⟨g, hg, hall⟩
    have hstep_nn : 0 ≤ maxNormStep s hs Q (smoothAct g x) :=
      maxNormStep_nonneg s hs hQ (smoothAct g x)
    have hlt := (sharp_uniform_quant_no_flip_iff s (smoothWeight g w) (smoothAct g x) hstep_nn).mp hall
    rw [smoothQuant_dot_invariant s g w x (fun k hk => (hg k hk).ne')] at hlt
    exact smoothQuant_minimax_noFlip_requires_lt_flipRadius s hs w x g hQ hg hM hlt
  · intro hlt_rad
    rw [flipRadius_eq_margin_div_grossMass, lt_div_iff₀ hG_pos] at hlt_rad
    have h2Q : 0 < 2 * Q := by linarith
    have hslack : 0 < 2 * Q * dotOn s w x - grossMass s (fun k => w k * x k) := by
      have hmul : grossMass s (fun k => w k * x k) < 2 * Q * dotOn s w x := by
        have h1 : (1 / (2 * Q)) * grossMass s (fun k => w k * x k) =
            grossMass s (fun k => w k * x k) / (2 * Q) := by ring
        rw [h1, div_lt_iff₀ h2Q] at hlt_rad
        change grossMass s (fun k => w k * x k) < dotOn s w x * (2 * Q) at hlt_rad
        linarith
      linarith
    have hex_nz : ∃ k₀ ∈ s, x k₀ ≠ 0 := by
      by_contra hno
      push Not at hno
      have hzero : dotOn s w x = 0 := by
        unfold dotOn
        exact Finset.sum_eq_zero fun k hk => by simp [hno k hk]
      linarith
    obtain ⟨k₀, hk₀, hxk₀⟩ := hex_nz
    set ε : ℝ := 2 * Q * dotOn s w x - grossMass s (fun k => w k * x k)
    set W0 : ℝ := ∑ k ∈ s, if x k = 0 then |w k| else 0
    have hW0_nn : 0 ≤ W0 := Finset.sum_nonneg fun k _ => by split_ifs <;> positivity
    set α : ℝ := ε / (2 * (W0 + 1))
    have hα_pos : 0 < α := by
      dsimp only [α]
      positivity
    let g : ι → ℝ := fun k => if x k = 0 then α else |x k|
    have hg : ∀ k ∈ s, 0 < g k := fun k _ => by
      dsimp only [g]
      split_ifs with hxk
      · exact hα_pos
      · exact abs_pos.mpr hxk
    have hact_le : ∀ k ∈ s, |smoothAct g x k| ≤ 1 := fun k _ => by
      dsimp only [smoothAct, g]
      split_ifs with hxk
      · simp [hxk]
      · have hpos : 0 < |x k| := abs_pos.mpr hxk
        rw [abs_mul, abs_inv, abs_abs, inv_mul_cancel₀ hpos.ne']
    have hact_k0 : |smoothAct g x k₀| = 1 := by
      dsimp only [smoothAct, g]
      rw [if_neg hxk₀, abs_mul, abs_inv, abs_abs, inv_mul_cancel₀ (abs_pos.mpr hxk₀).ne']
    have hsup : s.sup' hs (fun j => |smoothAct g x j|) = 1 := by
      apply le_antisymm
      · exact (Finset.sup'_le_iff hs _).mpr hact_le
      · rw [← hact_k0]
        exact Finset.le_sup' (fun j => |smoothAct g x j|) hk₀
    have hstep_eq : maxNormStep s hs Q (smoothAct g x) / 2 = 1 / (2 * Q) := by
      unfold maxNormStep
      rw [hsup]
      ring
    have hl1_eq : l1Norm s (smoothWeight g w) = grossMass s (fun k => w k * x k) + α * W0 := by
      unfold l1Norm smoothWeight grossMass
      have hterm : ∀ k ∈ s, |g k * w k| = |w k * x k| + α * (if x k = 0 then |w k| else 0) := by
        intro k _
        dsimp only [g]
        split_ifs with hxk
        · rw [hxk, mul_zero, abs_zero, zero_add, abs_mul, abs_of_pos hα_pos]
        · rw [mul_zero, add_zero, abs_mul, abs_mul, abs_abs, mul_comm]
      rw [Finset.sum_congr rfl hterm, Finset.sum_add_distrib, ← Finset.mul_sum]
    have hαW0_lt : α * W0 < ε := by
      have hden : 0 < 2 * (W0 + 1) := by linarith
      have h1 : α * W0 = ε * (W0 / (2 * (W0 + 1))) := by dsimp only [α]; ring
      have hfrac : W0 / (2 * (W0 + 1)) < 1 := (div_lt_one hden).mpr (by linarith)
      rw [h1]
      nlinarith
    have herr_lt : (maxNormStep s hs Q (smoothAct g x) / 2) * l1Norm s (smoothWeight g w) <
        dotOn s (smoothWeight g w) (smoothAct g x) := by
      rw [smoothQuant_dot_invariant s g w x (fun k hk => (hg k hk).ne'), hstep_eq, hl1_eq]
      have hlt_num : grossMass s (fun k => w k * x k) + α * W0 < 2 * Q * dotOn s w x := by
        dsimp only [ε] at hαW0_lt
        linarith
      have hrew : (1 / (2 * Q)) * (grossMass s (fun k => w k * x k) + α * W0) =
          (grossMass s (fun k => w k * x k) + α * W0) / (2 * Q) := by ring
      rw [hrew, div_lt_iff₀ h2Q]
      linarith
    have hstep_nn : 0 ≤ maxNormStep s hs Q (smoothAct g x) :=
      maxNormStep_nonneg s hs hQ (smoothAct g x)
    exact ⟨g, hg,
      (sharp_uniform_quant_no_flip_iff s (smoothWeight g w) (smoothAct g x) hstep_nn).mpr herr_lt⟩

/-- **Condition-Number Form (`kappa < 2 Q`):**
A positive SmoothQuant diagonal gauge preventing all max-norm quantization sign flips exists
**if and only if** `kappa s (fun k => w k * x k) < 2 * Q`. -/
theorem smoothQuant_exists_gauge_noFlip_iff_kappa_lt {ι : Type*} (s : Finset ι)
    (hs : s.Nonempty) (w x : ι → ℝ) {Q : ℝ} (hQ : 0 < Q) (hM : 0 < dotOn s w x) :
    (∃ g : ι → ℝ, (∀ k ∈ s, 0 < g k) ∧
      ∀ qx : ι → ℝ,
        UniformQuantError s (maxNormStep s hs Q (smoothAct g x)) (smoothAct g x) qx →
          0 < dotOn s (smoothWeight g w) qx) ↔
      kappa s (fun k => w k * x k) < 2 * Q := by
  rw [smoothQuant_exists_gauge_noFlip_iff_lt_flipRadius s hs w x hQ hM]
  have hM_fan : 0 < fanMargin s (fun k => w k * x k) := hM
  have hkap_pos : 0 < kappa s (fun k => w k * x k) := lt_of_lt_of_le zero_lt_one (one_le_kappa hM_fan)
  have h2Q : 0 < 2 * Q := by linarith
  unfold flipRadius
  rw [one_div, inv_lt_inv₀ h2Q hkap_pos]

/-- SmoothQuant diagonal rescaling of a vector in `EuclideanSpace ℝ (Fin d)`. -/
noncomputable def smoothActVec {d : ℕ} (g : Fin d → ℝ)
    (x : EuclideanSpace ℝ (Fin d)) : EuclideanSpace ℝ (Fin d) :=
  (EuclideanSpace.equiv (Fin d) ℝ).symm (smoothAct g (fun k : Fin d => x k))

/-- SmoothQuant diagonal rescaling of router rows `W : ι → EuclideanSpace ℝ (Fin d)`. -/
noncomputable def smoothWeightRows {ι : Type*} {d : ℕ} (g : Fin d → ℝ)
    (W : ι → EuclideanSpace ℝ (Fin d)) (i : ι) : EuclideanSpace ℝ (Fin d) :=
  (EuclideanSpace.equiv (Fin d) ℝ).symm (smoothWeight g (fun k : Fin d => W i k))

/-- **Exact SmoothQuant Invariance of `TopKCone` Membership:**
Diagonal SmoothQuant rescaling `(W_i, x) ↦ (diag(g) W_i, diag(g)⁻¹ x)` (`∀ k, g k ≠ 0`)
preserves strict Top-`k` routing cones identically. -/
theorem smoothQuant_topKCone_iff {ι : Type*} {d : ℕ} (g : Fin d → ℝ) (hg : ∀ k : Fin d, g k ≠ 0)
    (W : ι → EuclideanSpace ℝ (Fin d)) (S : Finset ι) (x : EuclideanSpace ℝ (Fin d)) :
    smoothActVec g x ∈ TopKCone (smoothWeightRows g W) S ↔ x ∈ TopKCone W S := by
  have hinner : ∀ i j : ι,
      inner ℝ (smoothWeightRows g W i - smoothWeightRows g W j) (smoothActVec g x) =
        inner ℝ (W i - W j) x := fun i j => by
    rw [inner_eq_dotOn, inner_eq_dotOn]
    have hrow : (fun k : Fin d => (smoothWeightRows g W i - smoothWeightRows g W j) k) =
        smoothWeight g (fun k : Fin d => (W i - W j) k) := by
      funext k
      simp [smoothWeightRows, smoothWeight, mul_sub]
    have hact : (fun k : Fin d => smoothActVec g x k) = smoothAct g (fun k : Fin d => x k) := by
      funext k
      simp [smoothActVec]
    rw [hrow, hact]
    exact smoothQuant_dot_invariant Finset.univ g (fun k => (W i - W j) k) (fun k => x k)
      (fun k _ => hg k)
  simp only [TopKCone, Set.mem_setOf_eq, hinner]

end SmoothQuantControlFlipMinimax

end AlgebraicInference.Geometry.QuantizedTopKSmoothQuantMinimax
