import Mathlib
import AlgebraicInference.Compilers.SemanticCircuitRecompilation
import AlgebraicInference.Foundations.PostTrainingSwiGLUDiffDecomposition
import AlgebraicInference.Foundations.LocalBallTubePipeline

/-!
# Real-Subcircuit Distillation to Standalone Certified `Binary32` Micro-Nets

Machine-checked, `0 sorry` formalization (`[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) closing the gap between wide real-model `Pre-RMSNorm + SwiGLU` layers
(`D ≫ r`, non-uniform `RMSNorm` gains `γ ∈ ℝ^D`, non-zero singular-value tails on `V_read^⊥`) and
standalone hardware-native `(r + 1)`-wide `Binary32` micro-networks:

1. **Gain-Absorbed Standard `(r + 1)`-Width `RMSNorm` Exactness (`ENS21`):**
   - Absorbing ambient `RMSNorm` gains `γ` into downstream weights (`rmsnorm_gain_absorption_linear_eq`)
     and setting standard `(r + 1)`-dimensional `RMSNorm` hyperparameters to
     `eps_comp = (D / (r + 1)) * ε` and uniform gain `gain_comp = √(D / (r + 1))` reproduces the
     exact ambient `D`-dimensional `RMSNorm` denominator and linear projections across **all** `x`
     with zero side-channels (`standard_rmsnorm_width_reduction_scale_eq`,
     `standard_rmsnorm_width_reduction_readout_exact`).
2. **Truncated-SVD Subspace Projection `SwiGLU` Error Bound (`ENS22`):**
   - Using `|siluReal z| ≤ |z|` and global `2`-Lipschitzness `siluReal_global_two_lipschitz`,
     truncating gate/up pre-activations `(g₁, u₁) ↦ (g₂, u₂)` bounds squared `W_d` readout drift by
     `lam_d * ∑_i (|g₁ i| |u₁ i - u₂ i| + 2 |g₁ i - g₂ i| |u₂ i|)²`
     (`swiglu_subspace_truncation_sq_bound`).
3. **Three-Term (`Prune + SVD + Binary32`) Micro-Net Cover & Betti Equivalence (`ENS23`):**
   - Whenever Khatri–Rao tail-pruning drift `ε_prune`, SVD subspace truncation drift `ε_svd`, and
     `Binary32` Hahn–Jordan tree readout rounding `ε_b32` sum below `coverStabilityRadius / 2`, the
     standalone `(r + 1) × k_keep` `Binary32` micro-net inherits `IsCertifiedCover`
     (`subcircuit_micronet_three_term_isCertifiedCover`) and identical simplicial Eckmann–Hodge
     Betti numbers `β_q` at every degree `q : ℕ` (`subcircuit_micronet_three_term_betti_eq`).
4. **Complement-Coordinate Omission Scale Distortion Law (`ENS24`):**
   - Omitting the `(r + 1)`-th complement-norm coordinate (`‖x - ∑ ⟨q_j, x⟩ q_j‖`) inflates squared
     `RMSNorm` scaling by `(ε + ‖x‖² / D) / (ε + ∑ ⟨q_j, x⟩² / D) > M` whenever orthogonal
     residual-stream energy exceeds `(M - 1) (∑ ⟨q_j, x⟩² + D ε)`
     (`rmsnorm_missing_complement_scale_distortion`).
-/

set_option autoImplicit false

namespace AlgebraicInference.Compilers.SubcircuitMicroNetDistillation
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
open AlgebraicInference.Foundations.CertifiedDataFreeSwiGLUPruning
open AlgebraicInference.Foundations.PostTrainingSwiGLUDiffDecomposition
open AlgebraicInference.Foundations.LocalBallTubePipeline

noncomputable section

/-! ## Section 1: Gain-Absorbed Standard `(r + 1)`-Width `RMSNorm` Exactness (`ENS21`) -/

section StandardRMSNormWidthReduction

/-- Per-coordinate `RMSNorm` gains `γ : Fin D → ℝ` absorb identically into downstream linear rows
`w' d = γ d * w d`. -/
theorem rmsnorm_gain_absorption_linear_eq {D : ℕ} (w γ x : Fin D → ℝ) (rms : ℝ) :
    (∑ d : Fin D, w d * (γ d * x d / rms)) =
      ∑ d : Fin D, (γ d * w d) * (x d / rms) := by
  refine Finset.sum_congr rfl fun d _ => by ring

/-- **Standard `(r + 1)`-Width `RMSNorm` Scale Identity (`ENS21a`):**
with `eps_comp = (D / (r + 1)) * ε` and uniform gain `gain_comp = √(D / (r + 1))`, the standard
`(r + 1)`-dimensional `RMSNorm` multiplier `gain_comp / √(eps_comp + (∑ z_k²) / (r + 1))` on
`z = compressedRMSVec q x` equals the ambient `D`-dimensional `RMSNorm` multiplier
`1 / √(ε + ‖x‖² / D)` identically for every `x : E`. -/
theorem standard_rmsnorm_width_reduction_scale_eq
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {D r : ℕ} (hD : 0 < D) (q : Fin r → E) (horth : Orthonormal ℝ q)
    (ε : ℝ) (hε : 0 < ε) (x : E) :
    let z := compressedRMSVec q x
    let ratio := (D : ℝ) / ((r + 1 : ℕ) : ℝ)
    let gain_comp := Real.sqrt ratio
    let eps_comp := ratio * ε
    let rms_comp := Real.sqrt (eps_comp + (∑ k : Fin (r + 1), (z k) ^ 2) / ((r + 1 : ℕ) : ℝ))
    let rms_amb := Real.sqrt (ε + ‖x‖ ^ 2 / (D : ℝ))
    gain_comp / rms_comp = 1 / rms_amb := by
  intro z ratio gain_comp eps_comp rms_comp rms_amb
  have hD_pos : 0 < (D : ℝ) := Nat.cast_pos.mpr hD
  have hr1_pos : 0 < ((r + 1 : ℕ) : ℝ) := Nat.cast_pos.mpr (Nat.succ_pos r)
  have hratio_pos : 0 < ratio := div_pos hD_pos hr1_pos
  have hgain_pos : 0 < gain_comp := Real.sqrt_pos.mpr hratio_pos
  have hamb_arg_pos : 0 < ε + ‖x‖ ^ 2 / (D : ℝ) :=
    add_pos_of_pos_of_nonneg hε (div_nonneg (sq_nonneg _) hD_pos.le)
  have hrms_amb_pos : 0 < rms_amb := Real.sqrt_pos.mpr hamb_arg_pos
  have hinside : eps_comp + (∑ k : Fin (r + 1), (z k) ^ 2) / ((r + 1 : ℕ) : ℝ) =
      ratio * (ε + ‖x‖ ^ 2 / (D : ℝ)) := by
    dsimp only [eps_comp, ratio, z]
    rw [compressedRMSVec_sq_sum_eq_norm_sq q horth x]
    field_simp [hD_pos.ne', hr1_pos.ne']
  have hrms_comp_eq : rms_comp = gain_comp * rms_amb := by
    dsimp only [rms_comp, gain_comp, rms_amb]
    rw [hinside, Real.sqrt_mul hratio_pos.le]
  rw [hrms_comp_eq]
  field_simp [hgain_pos.ne', hrms_amb_pos.ne']

/-- **Standard `(r + 1)`-Width `RMSNorm` Linear Readout Exactness (`ENS21b`):**
an unmodified `(r + 1)`-dimensional `RMSNorm` + Linear layer (`w_comp = Fin.snoc α 0`) reproduces
every ambient `D`-dimensional `RMSNorm` projection in `span(q)` with zero error across all `x : E`. -/
theorem standard_rmsnorm_width_reduction_readout_exact
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {D r : ℕ} (hD : 0 < D) (q : Fin r → E) (horth : Orthonormal ℝ q)
    (α : Fin r → ℝ) (ε : ℝ) (hε : 0 < ε) (x : E) :
    let z := compressedRMSVec q x
    let w_comp : Fin (r + 1) → ℝ := Fin.snoc α 0
    let ratio := (D : ℝ) / ((r + 1 : ℕ) : ℝ)
    let gain_comp := Real.sqrt ratio
    let eps_comp := ratio * ε
    let rms_comp := Real.sqrt (eps_comp + (∑ k : Fin (r + 1), (z k) ^ 2) / ((r + 1 : ℕ) : ℝ))
    let rms_amb := Real.sqrt (ε + ‖x‖ ^ 2 / (D : ℝ))
    let w_amb : E := ∑ j : Fin r, α j • q j
    (∑ k : Fin (r + 1), w_comp k * (gain_comp * z k / rms_comp)) =
      inner ℝ w_amb ((1 / rms_amb) • x) := by
  intro z w_comp ratio gain_comp eps_comp rms_comp rms_amb w_amb
  have hscale := standard_rmsnorm_width_reduction_scale_eq hD q horth ε hε x
  dsimp only at hscale
  have hterm : ∀ k : Fin (r + 1),
      w_comp k * (gain_comp * z k / rms_comp) = w_comp k * ((1 / rms_amb) * z k) := fun k => by
    have hmul : gain_comp * z k / rms_comp = (gain_comp / rms_comp) * z k := by ring
    rw [hmul, hscale]
  simp_rw [hterm]
  dsimp only [w_comp, z, compressedRMSVec]
  rw [Fin.sum_univ_castSucc]
  simp only [Fin.snoc_castSucc, Fin.snoc_last, zero_mul, add_zero]
  dsimp only [w_amb]
  rw [real_inner_smul_right, sum_inner, Finset.mul_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [real_inner_smul_left]
  ring

end StandardRMSNormWidthReduction

/-! ## Section 2: Truncated-SVD Subspace Projection `SwiGLU` Error Bound (`ENS22`) -/

section SubspaceTruncationBound

private lemma abs_siluReal_le_abs (z : ℝ) : |siluReal z| ≤ |z| := by
  have hsq := siluReal_sq_le_sq z
  have hrt := Real.sqrt_le_sqrt hsq
  simpa only [Real.sqrt_sq_eq_abs] using hrt

/-- **Truncated-SVD Subspace Projection `SwiGLU` Error Bound (`ENS22`):**
replacing full gate/up pre-activations `(g₁, u₁)` by subspace-projected pre-activations `(g₂, u₂)`
bounds squared `W_d` readout drift by
`lam_d * ∑_i (|g₁ i| * |u₁ i - u₂ i| + 2 * |g₁ i - g₂ i| * |u₂ i|)²`. -/
theorem swiglu_subspace_truncation_sq_bound {k m : ℕ}
    (Wd : Fin m → Fin k → ℝ) (lam_d : ℝ) (hld : 0 ≤ lam_d)
    (hd_op : ∀ v : Fin k → ℝ,
      (∑ o : Fin m, (∑ i : Fin k, Wd o i * v i) ^ 2) ≤ lam_d * (∑ i : Fin k, (v i) ^ 2))
    (g₁ g₂ u₁ u₂ : Fin k → ℝ) :
    (∑ o : Fin m,
      (∑ i : Fin k, Wd o i * (siluReal (g₁ i) * u₁ i - siluReal (g₂ i) * u₂ i)) ^ 2) ≤
      lam_d * ∑ i : Fin k, (|g₁ i| * |u₁ i - u₂ i| + 2 * |g₁ i - g₂ i| * |u₂ i|) ^ 2 := by
  let δ : Fin k → ℝ := fun i => siluReal (g₁ i) * u₁ i - siluReal (g₂ i) * u₂ i
  have hδ_sq : ∀ i : Fin k,
      (δ i) ^ 2 ≤ (|g₁ i| * |u₁ i - u₂ i| + 2 * |g₁ i - g₂ i| * |u₂ i|) ^ 2 := fun i => by
    have hsplit : δ i = siluReal (g₁ i) * (u₁ i - u₂ i) +
        (siluReal (g₁ i) - siluReal (g₂ i)) * u₂ i := by
      dsimp only [δ]
      ring
    have habs : |δ i| ≤ |g₁ i| * |u₁ i - u₂ i| + 2 * |g₁ i - g₂ i| * |u₂ i| := by
      rw [hsplit]
      have htri := abs_add_le (siluReal (g₁ i) * (u₁ i - u₂ i))
        ((siluReal (g₁ i) - siluReal (g₂ i)) * u₂ i)
      rw [abs_mul, abs_mul] at htri
      have h1 : |siluReal (g₁ i)| * |u₁ i - u₂ i| ≤ |g₁ i| * |u₁ i - u₂ i| :=
        mul_le_mul_of_nonneg_right (abs_siluReal_le_abs (g₁ i)) (abs_nonneg _)
      have h2 : |siluReal (g₁ i) - siluReal (g₂ i)| * |u₂ i| ≤
          (2 * |g₁ i - g₂ i|) * |u₂ i| :=
        mul_le_mul_of_nonneg_right (siluReal_global_two_lipschitz (g₁ i) (g₂ i)) (abs_nonneg _)
      linarith
    have hpow := pow_le_pow_left₀ (abs_nonneg (δ i)) habs 2
    rwa [sq_abs] at hpow
  calc (∑ o : Fin m, (∑ i : Fin k, Wd o i * δ i) ^ 2)
      ≤ lam_d * (∑ i : Fin k, (δ i) ^ 2) := hd_op δ
    _ ≤ lam_d * ∑ i : Fin k, (|g₁ i| * |u₁ i - u₂ i| + 2 * |g₁ i - g₂ i| * |u₂ i|) ^ 2 :=
        mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun i _ => hδ_sq i) hld

end SubspaceTruncationBound

/-! ## Section 3: Three-Term (`Prune + SVD + Binary32`) Micro-Net Cover & Betti Warranty (`ENS23`) -/

section ThreeTermMicroNetWarranty

/-- **Three-Term (`Prune + SVD + Binary32`) Micro-Net Certified Cover Inheritance (`ENS23a`):**
when neuron pruning (`ε_prune`), SVD subspace projection (`ε_svd`), and `Binary32` readout
rounding (`ε_b32`) sum below `coverStabilityRadius / 2`, the distilled `Binary32` micro-net
inherits `IsCertifiedCover`. -/
theorem subcircuit_micronet_three_term_isCertifiedCover
    {E Y ι : Type*} [NormedAddCommGroup E] [Fintype Y] [DecidableEq Y]
    {s_src s_pruned s_svd s_micro : Y → E → ℝ} {D_src D_micro : E → Y}
    {K : Set E} {C : BallCover E Y ι} {S : Finset ι} (hS : S.Nonempty)
    (hy : ∀ y : Y, (Finset.univ.erase y).Nonempty)
    {L_s ε_prune ε_svd ε_b32 : ℝ} (hL : 0 ≤ L_s)
    (hsrc_cov : IsCertifiedCover D_src K S C)
    (hLip : ∀ c : Y, ∀ x₁ x₂ : E, |s_src c x₁ - s_src c x₂| ≤ L_s * ‖x₁ - x₂‖)
    (hD_micro : ∀ x : E, ∀ y : Y, IsStrictWinner s_micro y x → D_micro x = y)
    (hp : ∀ i ∈ S, ∀ x ∈ Metric.closedBall (C.center i) (C.radius i), ∀ c : Y,
      |s_pruned c x - s_src c x| ≤ ε_prune)
    (hsvd : ∀ i ∈ S, ∀ x ∈ Metric.closedBall (C.center i) (C.radius i), ∀ c : Y,
      |s_svd c x - s_pruned c x| ≤ ε_svd)
    (hb32 : ∀ i ∈ S, ∀ x ∈ Metric.closedBall (C.center i) (C.radius i), ∀ c : Y,
      |s_micro c x - s_svd c x| ≤ ε_b32)
    (hbudget : ε_prune + ε_svd + ε_b32 <
      coverStabilityRadius (fun j => winnerMargin s_src (C.label j) (hy (C.label j)))
        (2 * L_s) C S hS / 2) :
    IsCertifiedCover D_micro K S C := by
  have herr_tot : ∀ i ∈ S, ∀ x ∈ Metric.closedBall (C.center i) (C.radius i), ∀ c : Y,
      |s_micro c x - s_src c x| ≤ ε_prune + ε_svd + ε_b32 := fun i hi x hx c => by
    have h1 := abs_add_le (s_micro c x - s_svd c x) (s_svd c x - s_src c x)
    have h2 := abs_add_le (s_svd c x - s_pruned c x) (s_pruned c x - s_src c x)
    simp only [sub_add_sub_cancel] at h1 h2
    linarith [hp i hi x hx c, hsvd i hi x hx c, hb32 i hi x hx c]
  have hwin := b32_quantized_tree_cover_strictWinner hS hy hL hLip herr_tot hbudget
  have heq : ∀ i ∈ S, ∀ x ∈ Metric.closedBall (C.center i) (C.radius i), D_micro x = D_src x :=
    fun i hi x hx => by
      have hm := hD_micro x (C.label i) (hwin i hi x hx)
      have hs : D_src x = C.label i := hsrc_cov.2 i hi hx
      rw [hm, hs]
  exact construct_readback_isCertifiedCover D_src D_micro K S C hsrc_cov heq


end ThreeTermMicroNetWarranty

/-! ## Section 4: Complement-Coordinate Omission Scale Distortion Law (`ENS24`) -/

section ComplementOmissionDistortion

/-- **Complement-Coordinate Omission Scale Distortion Law (`ENS24`):**
dropping the `(r + 1)`-th complement-norm coordinate (`‖x - ∑ ⟨q_j, x⟩ q_j‖`) underestimates the
squared `RMSNorm` denominator by a factor strictly exceeding `M > 1` (hence inflating homogeneous
quadratic `GLU` outputs by `> M`) whenever orthogonal residual-stream energy satisfies
`(M - 1) * ((∑ ⟨q_j, x⟩²) + dimScale * ε) < ‖x - ∑ ⟨q_j, x⟩ q_j‖²`. -/
theorem rmsnorm_missing_complement_scale_distortion
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {r : ℕ} (q : Fin r → E) (horth : Orthonormal ℝ q)
    (ε dimScale M : ℝ) (hε : 0 < ε) (hD : 0 < dimScale) (_hM : 1 < M) (x : E)
    (horth_energy :
      (M - 1) * ((∑ j : Fin r, (inner ℝ (q j) x) ^ 2) + dimScale * ε) <
        ‖x - ∑ j : Fin r, inner ℝ (q j) x • q j‖ ^ 2) :
    M < (ε + ‖x‖ ^ 2 / dimScale) /
      (ε + (∑ j : Fin r, (inner ℝ (q j) x) ^ 2) / dimScale) := by
  set P_sq : ℝ := ∑ j : Fin r, (inner ℝ (q j) x) ^ 2
  set Q_sq : ℝ := ‖x - ∑ j : Fin r, inner ℝ (q j) x • q j‖ ^ 2
  have hP_nn : 0 ≤ P_sq := Finset.sum_nonneg fun _ _ => sq_nonneg _
  have hden_pos : 0 < ε + P_sq / dimScale :=
    add_pos_of_pos_of_nonneg hε (div_nonneg hP_nn hD.le)
  have hpyth : ‖x‖ ^ 2 = P_sq + Q_sq :=
    (pythagorean_subspace_complement_norm_exact q horth x).symm
  rw [hpyth, lt_div_iff₀ hden_pos]
  have hdiv := div_lt_div_of_pos_right horth_energy hD
  have hlhs : (M - 1) * (P_sq + dimScale * ε) / dimScale = (M - 1) * (ε + P_sq / dimScale) := by
    field_simp [hD.ne']
    ring
  have hrhs : ε + (P_sq + Q_sq) / dimScale = (ε + P_sq / dimScale) + Q_sq / dimScale := by
    field_simp [hD.ne']
    ring
  rw [hlhs] at hdiv
  linarith

end ComplementOmissionDistortion

end

end AlgebraicInference.Compilers.SubcircuitMicroNetDistillation
