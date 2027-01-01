import Mathlib
import AlgebraicInference.Foundations.CertifiedDataFreeSwiGLUPruning
import AlgebraicInference.Foundations.PostTrainingSwiGLUDiffDecomposition

/-!
# Khatri-Rao Differential Jacobian Lipschitz Bound

Pure Mathlib foundation leaf extracted for `AlgebraicInference`.
-/

namespace AlgebraicInference.Foundations.KhatriRaoJacobianLipschitz

open scoped BigOperators
open Finset Matrix
open AlgebraicInference.Foundations.CertifiedDataFreeSwiGLUPruning
open AlgebraicInference.Foundations.PostTrainingSwiGLUDiffDecomposition

noncomputable section

/-- Columnwise Kronecker (Khatri–Rao) product `A ⊙ B : ℝ^{(d₁ × d₂) × k}`. -/
def khatriRao {d₁ d₂ k : Type*} (A : Matrix d₁ k ℝ) (B : Matrix d₂ k ℝ) :
    Matrix (d₁ × d₂) k ℝ :=
  Matrix.of fun pq i => A pq.1 i * B pq.2 i

@[simp] theorem khatriRao_apply {d₁ d₂ k : Type*} (A : Matrix d₁ k ℝ) (B : Matrix d₂ k ℝ)
    (pq : d₁ × d₂) (i : k) :
    khatriRao A B pq i = A pq.1 i * B pq.2 i := rfl

/-- **Exact Khatri–Rao Gram–Hadamard Identity (`KR1`):**
`((A ⊙ B)ᵀ (A ⊙ B))_{i, j} = (Aᵀ A)_{i, j} * (Bᵀ B)_{i, j}`. -/
theorem khatriRao_gram_eq_hadamard {d₁ d₂ k : Type*} [Fintype d₁] [Fintype d₂]
    (A : Matrix d₁ k ℝ) (B : Matrix d₂ k ℝ) (i j : k) :
    ((khatriRao A B)ᵀ * khatriRao A B) i j = (Aᵀ * A) i j * (Bᵀ * B) i j := by
  simp only [Matrix.mul_apply, Matrix.transpose_apply, khatriRao_apply, Fintype.sum_prod_type]
  rw [Finset.sum_mul]
  refine Finset.sum_congr rfl fun p _ => ?_
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun q _ => by ring

/-- **SVD-Free Transpose Operator-Norm Duality (`SP2`):**
for ANY finite index types `M, p` and rectangular `K : Matrix M p ℝ`, an upper bound `lam ≥ 0` on
the `p × p` quadratic form `zᵀ (Kᵀ K) z ≤ lam * ∑ z_i²` immediately implies the dual operator bound
`∑_{i : p} (∑_{m : M} K_{m,i} u_m)² ≤ lam * ∑_{m : M} u_m²` for EVERY `u : M → ℝ`! -/
theorem transpose_op_norm_sq_le_of_gram_le {M p : Type*} [Fintype M] [Fintype p]
    (K : Matrix M p ℝ) (lam : ℝ) (hlam_nn : 0 ≤ lam)
    (hgram : ∀ z : p → ℝ,
      (∑ i : p, ∑ j : p, z i * (K.transpose * K) i j * z j) ≤ lam * (∑ i : p, (z i) ^ 2))
    (u : M → ℝ) :
    (∑ i : p, (∑ m : M, K m i * u m) ^ 2) ≤ lam * (∑ m : M, (u m) ^ 2) := by
  let z : p → ℝ := fun i => ∑ m : M, K m i * u m
  change (∑ i : p, (z i) ^ 2) ≤ lam * (∑ m : M, (u m) ^ 2)
  by_cases hz0 : (∑ i : p, (z i) ^ 2) = 0
  · rw [hz0]
    exact mul_nonneg hlam_nn (Finset.sum_nonneg fun _ _ => sq_nonneg _)
  · have hz_pos : 0 < ∑ i : p, (z i) ^ 2 :=
      lt_of_le_of_ne (Finset.sum_nonneg fun _ _ => sq_nonneg _) (Ne.symm hz0)
    -- Swap sum to write `∑_i z_i² = ∑_m (∑_i K_{m,i} z_i) * u_m`
    have hinner : (∑ i : p, (z i) ^ 2) = ∑ m : M, (∑ i : p, K m i * z i) * u m := by
      calc (∑ i : p, (z i) ^ 2)
          = ∑ i : p, z i * (∑ m : M, K m i * u m) := by
              refine Finset.sum_congr rfl fun i _ => sq (z i)
        _ = ∑ i : p, ∑ m : M, z i * (K m i * u m) := by
              refine Finset.sum_congr rfl fun i _ => Finset.mul_sum _ _ _
        _ = ∑ m : M, ∑ i : p, z i * (K m i * u m) := Finset.sum_comm
        _ = ∑ m : M, (∑ i : p, K m i * z i) * u m := by
              refine Finset.sum_congr rfl fun m _ => ?_
              rw [Finset.sum_mul]
              refine Finset.sum_congr rfl fun i _ => by ring
    -- Also `∑_m (∑_i K_{m,i} z_i)² = ∑_i ∑_j z_i (Kᵀ K)_{i,j} z_j`
    have hKz_sq :
        (∑ m : M, (∑ i : p, K m i * z i) ^ 2) =
          ∑ i : p, ∑ j : p, z i * (K.transpose * K) i j * z j := by
      simp only [Matrix.mul_apply, Matrix.transpose_apply, sq]
      calc (∑ m : M, (∑ i : p, K m i * z i) * (∑ j : p, K m j * z j))
          = ∑ m : M, ∑ i : p, ∑ j : p, (K m i * z i) * (K m j * z j) := by
              refine Finset.sum_congr rfl fun m _ => ?_
              rw [Finset.sum_mul]
              refine Finset.sum_congr rfl fun i _ => Finset.mul_sum _ _ _
        _ = ∑ i : p, ∑ m : M, ∑ j : p, (K m i * z i) * (K m j * z j) := Finset.sum_comm
        _ = ∑ i : p, ∑ j : p, ∑ m : M, (K m i * z i) * (K m j * z j) := by
              refine Finset.sum_congr rfl fun i _ => Finset.sum_comm
        _ = ∑ i : p, ∑ j : p, z i * (∑ m : M, K m i * K m j) * z j := by
              refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
              have hms := Finset.mul_sum (Finset.univ : Finset M) (fun m => K m i * K m j) (z i)
              have hsm := Finset.sum_mul (Finset.univ : Finset M)
                (fun m => z i * (K m i * K m j)) (z j)
              rw [hms, hsm]
              refine Finset.sum_congr rfl fun m _ => by ring
    have hcs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ
      (fun m : M => ∑ i : p, K m i * z i) u
    rw [← hinner, hKz_sq] at hcs
    have hstep : ((∑ i : p, (z i) ^ 2)) ^ 2 ≤
        (lam * (∑ i : p, (z i) ^ 2)) * (∑ m : M, (u m) ^ 2) :=
      hcs.trans (mul_le_mul_of_nonneg_right (hgram z) (Finset.sum_nonneg fun _ _ => sq_nonneg _))
    have hrewrite : (lam * (∑ i : p, (z i) ^ 2)) * (∑ m : M, (u m) ^ 2) =
        (∑ i : p, (z i) ^ 2) * (lam * (∑ m : M, (u m) ^ 2)) := by ring
    rw [sq, hrewrite] at hstep
    exact le_of_mul_le_mul_left hstep hz_pos

section KhatriRaoJacobianLipschitz

private lemma kron_pair_norm_sq {n : ℕ} (u v : Fin n → ℝ) :
    (∑ ab : Fin n × Fin n, (u ab.1 * v ab.2) ^ 2) =
      (∑ a : Fin n, (u a) ^ 2) * (∑ b : Fin n, (v b) ^ 2) := by
  rw [Fintype.sum_prod_type]
  calc (∑ a : Fin n, ∑ b : Fin n, (u a * v b) ^ 2)
      = ∑ a : Fin n, ∑ b : Fin n, (u a) ^ 2 * (v b) ^ 2 := by
          refine Finset.sum_congr rfl fun a _ =>
            Finset.sum_congr rfl fun b _ => mul_pow (u a) (v b) 2
    _ = ∑ a : Fin n, (u a) ^ 2 * (∑ b : Fin n, (v b) ^ 2) := by
          refine Finset.sum_congr rfl fun a _ => (Finset.mul_sum _ _ _).symm
    _ = (∑ a : Fin n, (u a) ^ 2) * (∑ b : Fin n, (v b) ^ 2) := (Finset.sum_mul _ _ _).symm

/-- **Khatri–Rao Differential Jacobian Lipschitz Bound (`CH3`):**
across ALL `‖x‖₂ ≤ R, ‖x'‖₂ ≤ R`, `‖F(x') - F(x)‖₂ ≤ 3 R √(lam_d * lam_kr) ‖x' - x‖₂` —
replacing `‖Wg‖_op ‖Wu‖_op` in multi-layer `L_unit` with the much smaller Hadamard-Gram `√lam_kr`! -/
theorem swiglu_khatriRao_jacobian_lipschitz_bound {p n m : ℕ}
    (Wg Wu : Matrix (Fin p) (Fin n) ℝ) (Wd : Fin m → Fin p → ℝ)
    (lam_kr lam_d R : ℝ) (hlkr : 0 ≤ lam_kr) (hld : 0 ≤ lam_d) (hR : 0 ≤ R)
    (hkr_gram : ∀ z : Fin p → ℝ,
      (∑ i : Fin p, ∑ j : Fin p,
        z i * ((Wg * Wg.transpose) i j * (Wu * Wu.transpose) i j) * z j) ≤
        lam_kr * (∑ i : Fin p, (z i) ^ 2))
    (hd_op : ∀ v : Fin p → ℝ,
      (∑ k : Fin m, (∑ i : Fin p, Wd k i * v i) ^ 2) ≤ lam_d * (∑ i : Fin p, (v i) ^ 2))
    (x x' : Fin n → ℝ) (hx : vecL2 x ≤ R) (hx' : vecL2 x' ≤ R) :
    vecL2 (fun k =>
      (∑ i : Fin p, Wd k i * (siluReal (∑ a : Fin n, Wg i a * x' a) * (∑ b : Fin n, Wu i b * x' b))) -
      (∑ i : Fin p, Wd k i * (siluReal (∑ a : Fin n, Wg i a * x a) * (∑ b : Fin n, Wu i b * x b)))) ≤
      3 * R * Real.sqrt (lam_d * lam_kr) * vecL2 (fun j => x' j - x j) := by
  let δ : Fin n → ℝ := fun j => x' j - x j
  have hx_sq : (∑ j : Fin n, (x j) ^ 2) ≤ R ^ 2 := by
    rw [← vecL2_sq x]
    exact pow_le_pow_left₀ (vecL2_nonneg x) hx 2
  have hx'_sq : (∑ j : Fin n, (x' j) ^ 2) ≤ R ^ 2 := by
    rw [← vecL2_sq x']
    exact pow_le_pow_left₀ (vecL2_nonneg x') hx' 2
  have hδ_sq : (∑ j : Fin n, (δ j) ^ 2) = (vecL2 δ) ^ 2 := (vecL2_sq δ).symm
  let K : Matrix (Fin n × Fin n) (Fin p) ℝ := khatriRao Wg.transpose Wu.transpose
  have hK_gram : ∀ z : Fin p → ℝ,
      (∑ i : Fin p, ∑ j : Fin p, z i * (K.transpose * K) i j * z j) ≤
        lam_kr * (∑ i : Fin p, (z i) ^ 2) := by
    intro z
    have hEq : (∑ i : Fin p, ∑ j : Fin p, z i * (K.transpose * K) i j * z j) =
        ∑ i : Fin p, ∑ j : Fin p,
          z i * ((Wg * Wg.transpose) i j * (Wu * Wu.transpose) i j) * z j := by
      refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
      have hkr := khatriRao_gram_eq_hadamard Wg.transpose Wu.transpose i j
      simp only [Matrix.transpose_transpose] at hkr
      rw [hkr]
    rw [hEq]
    exact hkr_gram z
  have hK_dot_pair : ∀ (u v : Fin n → ℝ) (i : Fin p),
      (∑ ab : Fin n × Fin n, K ab i * (u ab.1 * v ab.2)) =
        (∑ a : Fin n, Wg i a * u a) * (∑ b : Fin n, Wu i b * v b) := by
    intro u v i
    dsimp [K]
    rw [Fintype.sum_prod_type, Finset.sum_mul]
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun b _ => by ring
  let f1 : Fin m → ℝ := fun k => ∑ i : Fin p,
    Wd k i * (siluReal (∑ a : Fin n, Wg i a * x' a) * (∑ b : Fin n, Wu i b * δ b))
  let f2 : Fin m → ℝ := fun k => ∑ i : Fin p,
    Wd k i * ((siluReal (∑ a : Fin n, Wg i a * x' a) - siluReal (∑ a : Fin n, Wg i a * x a)) *
      (∑ b : Fin n, Wu i b * x b))
  have hsplit : (fun k =>
      (∑ i : Fin p, Wd k i * (siluReal (∑ a : Fin n, Wg i a * x' a) * (∑ b : Fin n, Wu i b * x' b))) -
      (∑ i : Fin p, Wd k i * (siluReal (∑ a : Fin n, Wg i a * x a) * (∑ b : Fin n, Wu i b * x b)))) =
      fun k => f1 k + f2 k := by
    ext k
    dsimp [f1, f2]
    rw [← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    have hwu_diff : (∑ b : Fin n, Wu i b * x' b) - (∑ b : Fin n, Wu i b * x b) =
        ∑ b : Fin n, Wu i b * δ b := by
      dsimp [δ]
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun b _ => by ring
    rw [← hwu_diff]
    ring
  rw [hsplit]
  -- Bound `vecL2 f1 ≤ R * √(lam_d * lam_kr) * vecL2 δ`
  let u1 : Fin n × Fin n → ℝ := fun ab => x' ab.1 * δ ab.2
  have hdual1 := transpose_op_norm_sq_le_of_gram_le K lam_kr hlkr hK_gram u1
  have hu1_sq : (∑ ab : Fin n × Fin n, (u1 ab) ^ 2) ≤ R ^ 2 * (vecL2 δ) ^ 2 := by
    dsimp [u1]
    rw [kron_pair_norm_sq x' δ, hδ_sq]
    exact mul_le_mul_of_nonneg_right hx'_sq (sq_nonneg _)
  have hf1_sq : (∑ k : Fin m, (f1 k) ^ 2) ≤ (R * vecL2 δ) ^ 2 * (lam_d * lam_kr) := by
    let v1 : Fin p → ℝ := fun i =>
      siluReal (∑ a : Fin n, Wg i a * x' a) * (∑ b : Fin n, Wu i b * δ b)
    have hv1 : (∑ i : Fin p, (v1 i) ^ 2) ≤ ∑ i : Fin p, (∑ ab : Fin n × Fin n, K ab i * u1 ab) ^ 2 := by
      refine Finset.sum_le_sum fun i _ => ?_
      rw [hK_dot_pair x' δ i]
      dsimp [v1]
      rw [mul_pow, mul_pow]
      exact mul_le_mul_of_nonneg_right (siluReal_sq_le_sq _) (sq_nonneg _)
    calc (∑ k : Fin m, (f1 k) ^ 2)
        ≤ lam_d * (∑ i : Fin p, (v1 i) ^ 2) := hd_op v1
      _ ≤ lam_d * (∑ i : Fin p, (∑ ab : Fin n × Fin n, K ab i * u1 ab) ^ 2) :=
          mul_le_mul_of_nonneg_left hv1 hld
      _ ≤ lam_d * (lam_kr * (∑ ab : Fin n × Fin n, (u1 ab) ^ 2)) :=
          mul_le_mul_of_nonneg_left hdual1 hld
      _ ≤ lam_d * (lam_kr * (R ^ 2 * (vecL2 δ) ^ 2)) :=
          mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hu1_sq hlkr) hld
      _ = (R * vecL2 δ) ^ 2 * (lam_d * lam_kr) := by ring
  have hf1_l2 : vecL2 f1 ≤ R * Real.sqrt (lam_d * lam_kr) * vecL2 δ := by
    have hrt := Real.sqrt_le_sqrt hf1_sq
    have hrhs : Real.sqrt ((R * vecL2 δ) ^ 2 * (lam_d * lam_kr)) =
        R * Real.sqrt (lam_d * lam_kr) * vecL2 δ := by
      rw [Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq (mul_nonneg hR (vecL2_nonneg δ))]
      ring
    rwa [hrhs] at hrt
  -- Bound `vecL2 f2 ≤ 2 * R * √(lam_d * lam_kr) * vecL2 δ`
  let u2 : Fin n × Fin n → ℝ := fun ab => δ ab.1 * x ab.2
  have hdual2 := transpose_op_norm_sq_le_of_gram_le K lam_kr hlkr hK_gram u2
  have hu2_sq : (∑ ab : Fin n × Fin n, (u2 ab) ^ 2) ≤ (vecL2 δ) ^ 2 * R ^ 2 := by
    dsimp [u2]
    rw [kron_pair_norm_sq δ x, hδ_sq]
    exact mul_le_mul_of_nonneg_left hx_sq (sq_nonneg _)
  have hf2_sq : (∑ k : Fin m, (f2 k) ^ 2) ≤ (2 * R * vecL2 δ) ^ 2 * (lam_d * lam_kr) := by
    let v2 : Fin p → ℝ := fun i =>
      (siluReal (∑ a : Fin n, Wg i a * x' a) - siluReal (∑ a : Fin n, Wg i a * x a)) *
        (∑ b : Fin n, Wu i b * x b)
    have hv2 : (∑ i : Fin p, (v2 i) ^ 2) ≤
        4 * ∑ i : Fin p, (∑ ab : Fin n × Fin n, K ab i * u2 ab) ^ 2 := by
      rw [Finset.mul_sum]
      refine Finset.sum_le_sum fun i _ => ?_
      rw [hK_dot_pair δ x i]
      dsimp [v2]
      have hwg_diff : (∑ a : Fin n, Wg i a * x' a) - (∑ a : Fin n, Wg i a * x a) =
          ∑ a : Fin n, Wg i a * δ a := by
        dsimp [δ]
        rw [← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl fun a _ => by ring
      have hlip := siluReal_global_two_lipschitz
        (∑ a : Fin n, Wg i a * x' a) (∑ a : Fin n, Wg i a * x a)
      rw [hwg_diff] at hlip
      have hlip_sq := pow_le_pow_left₀ (abs_nonneg _) hlip 2
      rw [sq_abs, mul_pow, sq_abs] at hlip_sq
      calc ((siluReal (∑ a, Wg i a * x' a) - siluReal (∑ a, Wg i a * x a)) * (∑ b, Wu i b * x b)) ^ 2
          = (siluReal (∑ a, Wg i a * x' a) - siluReal (∑ a, Wg i a * x a)) ^ 2 * (∑ b, Wu i b * x b) ^ 2 :=
            mul_pow _ _ 2
        _ ≤ (2 ^ 2 * (∑ a, Wg i a * δ a) ^ 2) * (∑ b, Wu i b * x b) ^ 2 :=
            mul_le_mul_of_nonneg_right hlip_sq (sq_nonneg _)
        _ = 4 * ((∑ a, Wg i a * δ a) * (∑ b, Wu i b * x b)) ^ 2 := by ring
    calc (∑ k : Fin m, (f2 k) ^ 2)
        ≤ lam_d * (∑ i : Fin p, (v2 i) ^ 2) := hd_op v2
      _ ≤ lam_d * (4 * ∑ i : Fin p, (∑ ab : Fin n × Fin n, K ab i * u2 ab) ^ 2) :=
          mul_le_mul_of_nonneg_left hv2 hld
      _ ≤ lam_d * (4 * (lam_kr * (∑ ab : Fin n × Fin n, (u2 ab) ^ 2))) :=
          mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hdual2 (by norm_num)) hld
      _ ≤ lam_d * (4 * (lam_kr * ((vecL2 δ) ^ 2 * R ^ 2))) :=
          mul_le_mul_of_nonneg_left
            (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hu2_sq hlkr) (by norm_num)) hld
      _ = (2 * R * vecL2 δ) ^ 2 * (lam_d * lam_kr) := by ring
  have hf2_l2 : vecL2 f2 ≤ 2 * R * Real.sqrt (lam_d * lam_kr) * vecL2 δ := by
    have hrt := Real.sqrt_le_sqrt hf2_sq
    have hrhs : Real.sqrt ((2 * R * vecL2 δ) ^ 2 * (lam_d * lam_kr)) =
        2 * R * Real.sqrt (lam_d * lam_kr) * vecL2 δ := by
      rw [Real.sqrt_mul (sq_nonneg _),
        Real.sqrt_sq (mul_nonneg (mul_nonneg (by norm_num) hR) (vecL2_nonneg δ))]
      ring
    rwa [hrhs] at hrt
  have htri := vecL2_add_le f1 f2
  linarith

end KhatriRaoJacobianLipschitz

end

end AlgebraicInference.Foundations.KhatriRaoJacobianLipschitz
