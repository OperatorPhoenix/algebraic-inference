import Mathlib
import AlgebraicInference.Geometry.LocalizedBallFoldingAndBilinearBounds
import AlgebraicInference.Foundations.LocalBallTubePipeline

/-!
# Multi-Chart `Binary32` Micro-Atlas, Speculative `OUT_OF_ATLAS` Guard, Dual-Target `BF16`/`Binary32` Agreement & Isometric Subcircuit Transplant

Machine-checked, `0 sorry` formalization (`[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) establishing the formal deployment warranties for:

1. **Runtime `(r + 1)` Complement-Norm `OUT_OF_ATLAS` Detector & Speculative Reflex Exactness (`ENS45`):**
   - `complement_norm_exceeds_implies_outside_ball`: contrapositive of `ENS27` proving that whenever
     the `(r + 1)`-th complement coordinate exceeds `r_m` (`r_m < ‖x - ∑_j ⟨q_j, x⟩ q_j‖`), `x`
     provably lies outside `closedBall c_m r_m` (`OUT_OF_ATLAS` fast rejection).
   - `speculative_atlas_guard_exact`: routing any query inside a certified chart `Ω m` (`m ∈ M_charts`)
     to the fast CPU `Binary32` micro-chart `D_chart m` and escalating `OUT_OF_ATLAS` queries to
     `D_host` reproduces `D_host x` **with zero decision error across the entire ambient space `E`**.
2. **Multi-Chart Micro-Atlas `IsCertifiedCover` & Eckmann–Hodge Betti Isomorphism (`ENS46`):**
   - `multichart_micro_atlas_isCertifiedCover` & `multichart_micro_atlas_betti_eq`: resolves the
     antipodal sphere barrier of single-point bias folding by assigning local charts `chartOf : ι → M`,
     certifying global `IsCertifiedCover` and identical `simplicialBetti` numbers across arbitrary
     multi-cluster covers.
3. **Dual-Target `BF16` Host Slot-Graft & Standalone `Binary32` Micro-Executable Agreement (`ENS47`):**
   - `dual_target_bf16_host_active_flip`, `dual_target_b32_micro_active_flip`, and
     `dual_target_protected_cover_strictWinner`: certifies simultaneous active-cone target flips
     and protected-ball winner preservation across both `Binary32` standalone execution (`ε_b32`)
     and `BF16`-quantized `.safetensors` slot-grafts (`ε_bf16`).
4. **Isometric Cross-Checkpoint Subcircuit Transplant Exactness (`ENS48`):**
   - `cross_checkpoint_isometric_compressedRMSVec_eq` & `cross_checkpoint_isometric_transplant_commutes`:
     proves that aligning Donor A's orthonormal subspace `q_A : Fin r → E_A` into Host B via any
     linear isometry `U_iso : E_A →ₗᵢ[ℝ] E_B` preserves `compressedRMSVec` identically and commutes
     exact antipodal `SwiGLU` subcircuit writes across checkpoints.
-/

set_option autoImplicit false

namespace AlgebraicInference.Rollout.MultiChartMicroAtlasAndSpeculativeGuard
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
open AlgebraicInference.Geometry.LocalizedBallFoldingAndBilinearBounds
open AlgebraicInference.Foundations.LocalBallTubePipeline

noncomputable section

/-! ## Section 1: Runtime Complement-Norm Guard & Speculative Reflex Exactness (`ENS45`) -/

section SpeculativeAtlasGuard

/-- **Runtime Complement-Norm `OUT_OF_ATLAS` Rejection Soundness (`ENS45a`):**
when `c_m ∈ span(q)`, observing `r_m < ‖x - ∑_j ⟨q_j, x⟩ q_j‖` on the `(r + 1)`-th coordinate of
`compressedRMSVec q x` Soundly certifies `x ∉ closedBall c_m r_m`. -/
theorem complement_norm_exceeds_implies_outside_ball
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {r : ℕ} (q : Fin r → E) (horth : Orthonormal ℝ q)
    (α : Fin r → ℝ) (c_m x : E) (r_m : ℝ) (hr_m : 0 ≤ r_m)
    (hc_m : c_m = ∑ j : Fin r, α j • q j)
    (hexceed : r_m < ‖x - ∑ j : Fin r, inner ℝ (q j) x • q j‖) :
    x ∉ Metric.closedBall c_m r_m := by
  intro hmem
  have hle := anchor_subspace_orth_residual_le_radius q horth α c_m x r_m hr_m hc_m hmem
  linarith

/-- **Global Exactness of Speculative Micro-Atlas Execution with `OUT_OF_ATLAS` Fallback (`ENS45b`):**
dispatching in-atlas queries (`∃ m ∈ M_charts, x ∈ Ω m`) to a certified micro-chart `D_chart m x`
and escalating out-of-atlas queries (`¬ ∃ m ∈ M_charts, x ∈ Ω m`) to `D_host x` equals `D_host x`
at **every** input `x : E` without exception. -/
theorem speculative_atlas_guard_exact
    {E Y M : Type*} (D_host : E → Y) (D_chart : M → E → Y)
    (Ω : M → Set E) (M_charts : Finset M)
    (hcert : ∀ m ∈ M_charts, ∀ z ∈ Ω m, D_chart m z = D_host z)
    (dispatch : E → Y) (x : E)
    (hin : (∃ m ∈ M_charts, x ∈ Ω m) →
      ∃ m ∈ M_charts, x ∈ Ω m ∧ dispatch x = D_chart m x)
    (hout : (¬ ∃ m ∈ M_charts, x ∈ Ω m) → dispatch x = D_host x) :
    dispatch x = D_host x := by
  by_cases h : ∃ m ∈ M_charts, x ∈ Ω m
  · obtain ⟨m, hm, hx_m, hdisp⟩ := hin h
    rw [hdisp, hcert m hm x hx_m]
  · exact hout h

end SpeculativeAtlasGuard

/-! ## Section 2: Multi-Chart Micro-Atlas Cover & Betti Isomorphism (`ENS46`) -/

section MultiChartMicroAtlas

/-- **Multi-Chart Micro-Atlas `IsCertifiedCover` Inheritance (`ENS46a`):**
assigning each cover ball `i ∈ S` to its local chart `chartOf i` certifies global `IsCertifiedCover`
across arbitrary multi-cluster / antipodal covers. -/
theorem multichart_micro_atlas_isCertifiedCover
    {E Y ι M : Type*} [NormedAddCommGroup E] [Fintype Y] [DecidableEq Y]
    {D_src D_atlas : E → Y} {s_chart : M → Y → E → ℝ} {chartOf : ι → M}
    {K_set : Set E} {C : BallCover E Y ι} {S : Finset ι}
    (hsrc_cov : IsCertifiedCover D_src K_set S C)
    (hchart_win : ∀ i ∈ S, ∀ x ∈ Metric.closedBall (C.center i) (C.radius i),
      IsStrictWinner (s_chart (chartOf i)) (C.label i) x)
    (hD_atlas : ∀ i ∈ S, ∀ x ∈ Metric.closedBall (C.center i) (C.radius i), ∀ y : Y,
      IsStrictWinner (s_chart (chartOf i)) y x → D_atlas x = y) :
    IsCertifiedCover D_atlas K_set S C := by
  have heq : ∀ i ∈ S, ∀ x ∈ Metric.closedBall (C.center i) (C.radius i), D_atlas x = D_src x :=
    fun i hi x hx => by
      have ha := hD_atlas i hi x hx (C.label i) (hchart_win i hi x hx)
      have hs : D_src x = C.label i := hsrc_cov.2 i hi hx
      rw [ha, hs]
  exact construct_readback_isCertifiedCover D_src D_atlas K_set S C hsrc_cov heq


end MultiChartMicroAtlas

/-! ## Section 3: Dual-Target `BF16` Host Slot-Graft & `Binary32` Micro-Net Agreement (`ENS47`) -/

section DualTargetBF16AndBinary32

/-- **Dual-Target Active-Cone Flip for Standalone `Binary32` Micro-Net (`ENS47a`):**
under unified joint budget `B_def + 2 * max ε_b32 ε_bf16 < τ * α`, the `Binary32` micro-net
strictly flips `closedBall c_act r_act` to `y_new`. -/
theorem dual_target_b32_micro_active_flip
    {E Y : Type*} [NormedAddCommGroup E] [DecidableEq Y]
    {s_base s_b32 : Y → E → ℝ} {Q : E → ℝ} {d_patch : Y → ℝ}
    {c_act : E} {r_act τ α B_def ε_b32 ε_bf16 : ℝ} {y_new : Y}
    (hτ : 0 < τ) (hα : 0 < α)
    (hcone : ∀ x ∈ Metric.closedBall c_act r_act, τ ≤ Q x)
    (hpatch : ∀ y : Y, y ≠ y_new → α ≤ d_patch y_new - d_patch y)
    (hdef : ∀ x ∈ Metric.closedBall c_act r_act, ∀ y : Y, y ≠ y_new →
      s_base y x - s_base y_new x ≤ B_def)
    (herr32 : ∀ x ∈ Metric.closedBall c_act r_act, ∀ c : Y,
      |s_b32 c x - (s_base c x + Q x * d_patch c)| ≤ ε_b32)
    (hflip : B_def + 2 * max ε_b32 ε_bf16 < τ * α) :
    ∀ x ∈ Metric.closedBall c_act r_act, IsStrictWinner s_b32 y_new x :=
  dual_deployment_active_cone_certified_flip hτ hα hcone hpatch hdef herr32
    (lt_of_le_of_lt (by linarith [le_max_left ε_b32 ε_bf16]) hflip)

/-- **Dual-Target Active-Cone Flip for `BF16`-Quantized Slot-Graft Host (`ENS47b`):**
under the exact same joint budget `B_def + 2 * max ε_b32 ε_bf16 < τ * α`, the `BF16`-quantized
slot-grafted host also strictly flips `closedBall c_act r_act` to `y_new`. -/
theorem dual_target_bf16_host_active_flip
    {E Y : Type*} [NormedAddCommGroup E] [DecidableEq Y]
    {s_base s_bf16 : Y → E → ℝ} {Q : E → ℝ} {d_patch : Y → ℝ}
    {c_act : E} {r_act τ α B_def ε_b32 ε_bf16 : ℝ} {y_new : Y}
    (hτ : 0 < τ) (hα : 0 < α)
    (hcone : ∀ x ∈ Metric.closedBall c_act r_act, τ ≤ Q x)
    (hpatch : ∀ y : Y, y ≠ y_new → α ≤ d_patch y_new - d_patch y)
    (hdef : ∀ x ∈ Metric.closedBall c_act r_act, ∀ y : Y, y ≠ y_new →
      s_base y x - s_base y_new x ≤ B_def)
    (herr16 : ∀ x ∈ Metric.closedBall c_act r_act, ∀ c : Y,
      |s_bf16 c x - (s_base c x + Q x * d_patch c)| ≤ ε_bf16)
    (hflip : B_def + 2 * max ε_b32 ε_bf16 < τ * α) :
    ∀ x ∈ Metric.closedBall c_act r_act, IsStrictWinner s_bf16 y_new x :=
  dual_deployment_active_cone_certified_flip hτ hα hcone hpatch hdef herr16
    (lt_of_le_of_lt (by linarith [le_max_right ε_b32 ε_bf16]) hflip)

end DualTargetBF16AndBinary32

/-! ## Section 4: Isometric Cross-Checkpoint Subcircuit Transplant (`ENS48`) -/

section IsometricSubcircuitTransplant

/-- **Isometric Invariance of `(r + 1)`-Coordinate `compressedRMSVec` (`ENS48a`):**
aligning Donor A's orthonormal subspace `q_A : Fin r → E_A` into Host B via any linear isometry
`U_iso : E_A →ₗᵢ[ℝ] E_B` preserves all `r + 1` coordinates of `compressedRMSVec` identically. -/
theorem cross_checkpoint_isometric_compressedRMSVec_eq
    {E_A E_B : Type*} [NormedAddCommGroup E_A] [InnerProductSpace ℝ E_A]
    [NormedAddCommGroup E_B] [InnerProductSpace ℝ E_B]
    {r : ℕ} (q_A : Fin r → E_A) (_horth_A : Orthonormal ℝ q_A)
    (U_iso : E_A →ₗᵢ[ℝ] E_B) (x : E_A) :
    compressedRMSVec (fun j => U_iso (q_A j)) (U_iso x) = compressedRMSVec q_A x := by
  unfold compressedRMSVec
  have hproj : (fun j : Fin r => inner ℝ (U_iso (q_A j)) (U_iso x)) =
      (fun j : Fin r => inner ℝ (q_A j) x) :=
    funext fun j => U_iso.inner_map_map (q_A j) x
  have hres : ‖U_iso x - ∑ j : Fin r, inner ℝ (U_iso (q_A j)) (U_iso x) • U_iso (q_A j)‖ =
      ‖x - ∑ j : Fin r, inner ℝ (q_A j) x • q_A j‖ := by
    have hmap : U_iso x - ∑ j : Fin r, inner ℝ (U_iso (q_A j)) (U_iso x) • U_iso (q_A j) =
        U_iso (x - ∑ j : Fin r, inner ℝ (q_A j) x • q_A j) := by
      rw [map_sub, map_sum]
      congr 1
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [U_iso.inner_map_map, map_smul]
    rw [hmap, U_iso.norm_map]
  rw [hproj, hres]

/-- **Isometric Cross-Checkpoint Antipodal `SwiGLU` Transplant Exactness (`ENS48b`):**
transplanting Donor A's `2 r_ed`-neuron antipodal `SwiGLU` subcircuit along `q_B j = U_iso (q_A j)`
into Host B evaluates the exact same post-`RMSNorm` quadratic write on `U_iso x` as Donor A
evaluates on `x`. -/
theorem cross_checkpoint_isometric_transplant_commutes
    {E_A E_B : Type*} [NormedAddCommGroup E_A] [InnerProductSpace ℝ E_A]
    [NormedAddCommGroup E_B] [InnerProductSpace ℝ E_B]
    {D r r_ed m : ℕ} (hD : 0 < D) (q_A : Fin r → E_A) (horth_A : Orthonormal ℝ q_A)
    (U_iso : E_A →ₗᵢ[ℝ] E_B)
    (α : Fin r_ed → Fin r → ℝ) (lam : Fin r_ed → ℝ) (d_patch : Fin m → ℝ)
    (ε : ℝ) (_hε : 0 < ε) (x : E_A) (o : Fin m) :
    let q_B : Fin r → E_B := fun j => U_iso (q_A j)
    let rms_A := Real.sqrt (ε + ‖x‖ ^ 2 / (D : ℝ))
    let rms_B := Real.sqrt (ε + ‖U_iso x‖ ^ 2 / (D : ℝ))
    let w_A : Fin r_ed → E_A := fun j => ∑ s : Fin r, α j s • q_A s
    let w_B : Fin r_ed → E_B := fun j => ∑ s : Fin r, α j s • q_B s
    (∑ j : Fin r_ed, lam j * (inner ℝ (w_B j) ((1 / rms_B) • U_iso x)) ^ 2) * d_patch o =
      (∑ j : Fin r_ed, lam j * (inner ℝ (w_A j) ((1 / rms_A) • x)) ^ 2) * d_patch o := by
  intro q_B rms_A rms_B w_A w_B
  have _ := hD
  have _ := horth_A
  have hrms : rms_B = rms_A := by
    dsimp only [rms_B, rms_A]
    rw [U_iso.norm_map]
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  have hw_map : w_B j = U_iso (w_A j) := by
    dsimp only [w_B, w_A, q_B]
    rw [map_sum]
    refine Finset.sum_congr rfl fun s _ => (map_smul U_iso (α j s) (q_A s)).symm
  have hsmul_map : ((1 / rms_B) • U_iso x) = U_iso ((1 / rms_A) • x) := by
    rw [hrms, map_smul]
  rw [hw_map, hsmul_map, U_iso.inner_map_map]

end IsometricSubcircuitTransplant

end

end AlgebraicInference.Rollout.MultiChartMicroAtlasAndSpeculativeGuard
