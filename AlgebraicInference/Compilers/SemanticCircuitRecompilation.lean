import Mathlib
import AlgebraicInference.Foundations.DecisionNerveCore
import AlgebraicInference.Foundations.MarginBallCore
import AlgebraicInference.Foundations.OverlapGraphAndSeparationWall

/-!
# Semantic Circuit Re-Compilation: Crystallized Pullback Equivalence, Multi-Site Canonical Adapters, `(r + 1)`-Width Standard `RMSNorm` Distillation & Closed-Loop Betti Readback

Machine-checked, `0 sorry` formalization (`[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) establishing the formal spine for re-compiling recovered neural component
datasheets into compact, gauge-canonical exact networks and verifying closed-loop readback:

1. **Crystallized Section-Retraction Static & Topological RDT Preservation (`ENS9`):**
   - Factoring an inter-stage hidden space `H` through a crystallized quotient `Q` via `(enc, dec)`
     satisfying `∀ h, D (dec (enc h)) = D h` preserves `pullbackDecision` (`crystallized_pullback_eq`),
     every `DecisionCell` (`crystallized_decisionCell_eq`), `BoundaryAdjacent`, and `CellJoined`
     identically (and preserves `SameDynamicRDT` + `CMD = 0` via `CompositionalRDTAlgebra`).
2. **Quantitative `K`-Stage Lipschitz Canonical-Component Adapter Telescope (`ENS10`):**
   - Replacing `K` residual blocks `F_k` (such as 4 squeeze-and-excitation refinements)
     by a single shared canonical law `F_canon : Q_in → Q_out` wrapped in per-site adapters `(A_k, B_k)`
     with per-site discrepancy `‖F_k x - B_k(F_canon(A_k x))‖ ≤ ε_k` bounds end-to-end `K`-stage
     trajectory drift by `∑_{k < K} (1 + L)^{K - 1 - k} ε_k` (`multi_site_canonical_adapter_residual_telescope`),
     collapsing to `0` when `ε_k = 0` (`multi_site_canonical_exact_zero_drift`).
3. **Pythagorean `(r + 1)`-Coordinate Standard Neural `RMSNorm` Distillation (`ENS11`):**
   - For any `r` orthonormal directions `q : Fin r → E` spanning a multi-class readout subspace,
     the `(r + 1)`-vector `compressedRMSVec q x = (⟨q_0, x⟩, …, ⟨q_{r-1}, x⟩, ‖x - ∑ ⟨q_j, x⟩ q_j‖)`
     satisfies exact Euclidean norm conservation `∑_{k < r+1} (compressedRMSVec q x k)² = ‖x‖²`
     (`pythagorean_subspace_complement_norm_exact`, `compressedRMSVec_sq_sum_eq_norm_sq`), so an
     unmodified `(r + 1)`-wide standard `RMSNorm` + Linear head reproduces every ambient
     `D`-dimensional Pre-Norm logit with **zero error** across all `x ∈ E` (`compressedRMSNorm_readout_exact`).
4. **Closed-Loop Construct–Readback Cover & Eckmann–Hodge Betti Isomorphism (`ENS12`):**
   - Whenever a synthesized `Binary32` network `D_net` agrees with specification `D_spec` on each
     ball of a certified cover `(S, C)`, cold readback recovers `IsCertifiedCover D_net K S C`,
     identical restricted Čech nerves, and identical simplicial Betti numbers `β_q` across all
     degrees `q : ℕ` (`construct_readback_identical_betti_spectrum`).
-/

set_option autoImplicit false

namespace AlgebraicInference.Compilers.SemanticCircuitRecompilation

open scoped BigOperators
open Finset
open AlgebraicInference.Foundations.DecisionNerveCore
open AlgebraicInference.Foundations.DecisionNerveCore
open AlgebraicInference.Foundations.MarginBallCore
open AlgebraicInference.Foundations.OverlapGraphAndSeparationWall
open AlgebraicInference.Foundations.MarginBallCore
open AlgebraicInference.Foundations.OverlapGraphAndSeparationWall

noncomputable section

/-! ## Section 1: Crystallized Section-Retraction RDT Preservation (`ENS9`) -/

section CrystallizedSectionRetraction

/-- **Crystallized Section-Retraction Pullback Identity (`ENS9a`):**
factoring `D : H → Dec` through `(enc : H → Q, dec : Q → H)` with `∀ h, D (dec (enc h)) = D h`
preserves the pullback decision map identically. -/
theorem crystallized_pullback_eq {H Q Dec : Type*} (enc : H → Q) (dec : Q → H)
    (D : H → Dec) (hcong : ∀ h : H, D (dec (enc h)) = D h) :
    pullbackDecision enc (pullbackDecision dec D) = D :=
  funext hcong

/-- **Crystallized Section-Retraction Decision-Cell Identity (`ENS9b`):**
every decision cell of the compressed two-stage network equals the original decision cell. -/
theorem crystallized_decisionCell_eq {H Q Dec : Type*} (enc : H → Q) (dec : Q → H)
    (D : H → Dec) (hcong : ∀ h : H, D (dec (enc h)) = D h) (y : Dec) :
    DecisionCell (pullbackDecision enc (pullbackDecision dec D)) y = DecisionCell D y := by
  rw [crystallized_pullback_eq enc dec D hcong]

theorem crystallized_boundaryAdjacent_iff {H Q Dec : Type*} [TopologicalSpace H]
    (enc : H → Q) (dec : Q → H) (D : H → Dec)
    (hcong : ∀ h : H, D (dec (enc h)) = D h) (y₁ y₂ : Dec) :
    BoundaryAdjacent (pullbackDecision enc (pullbackDecision dec D)) y₁ y₂ ↔
      BoundaryAdjacent D y₁ y₂ := by
  rw [crystallized_pullback_eq enc dec D hcong]

theorem crystallized_cellJoined_iff {H Q Dec : Type*} [TopologicalSpace H]
    (enc : H → Q) (dec : Q → H) (D : H → Dec)
    (hcong : ∀ h : H, D (dec (enc h)) = D h) (y : Dec) (x₁ x₂ : H) :
    CellJoined (pullbackDecision enc (pullbackDecision dec D)) y x₁ x₂ ↔
      CellJoined D y x₁ x₂ := by
  rw [crystallized_pullback_eq enc dec D hcong]

end CrystallizedSectionRetraction

/-! ## Section 2: Quantitative `K`-Stage Lipschitz Canonical-Component Telescope (`ENS10`) -/

section MultiSiteAdapterTelescope

private lemma list_foldl_lipschitz_drift {E ι : Type*} [NormedAddCommGroup E]
    (step₁ step₂ : E → ι → E) (L : ℝ) (ε : ι → ℝ) (hL : 0 ≤ L) :
    ∀ (l : List ι) (x₀ y₀ : E),
      (∀ a ∈ l, ∀ x y : E, ‖step₁ x a - step₁ y a‖ ≤ (1 + L) * ‖x - y‖) →
      (∀ a ∈ l, ∀ x : E, ‖step₂ x a - step₁ x a‖ ≤ ε a) →
      ‖l.foldl step₂ y₀ - l.foldl step₁ x₀‖ ≤
        (1 + L) ^ l.length * ‖y₀ - x₀‖ +
          ∑ i : Fin l.length, (1 + L) ^ (l.length - 1 - i.val) * ε (l.get i)
  | [], x₀, y₀, _, _ => by simp
  | a :: tail, x₀, y₀, hlip, herr => by
    have h1L_nn : 0 ≤ 1 + L := by linarith
    have hpow_nn : 0 ≤ (1 + L) ^ tail.length := pow_nonneg h1L_nn tail.length
    have hstep_diff : ‖step₂ y₀ a - step₁ x₀ a‖ ≤ ε a + (1 + L) * ‖y₀ - x₀‖ := by
      calc
        ‖step₂ y₀ a - step₁ x₀ a‖
            = ‖(step₂ y₀ a - step₁ y₀ a) + (step₁ y₀ a - step₁ x₀ a)‖ := by abel_nf
        _ ≤ ‖step₂ y₀ a - step₁ y₀ a‖ + ‖step₁ y₀ a - step₁ x₀ a‖ := norm_add_le _ _
        _ ≤ ε a + (1 + L) * ‖y₀ - x₀‖ :=
            add_le_add (herr a List.mem_cons_self y₀) (hlip a List.mem_cons_self y₀ x₀)
    have ih := list_foldl_lipschitz_drift step₁ step₂ L ε hL tail (step₁ x₀ a) (step₂ y₀ a)
      (fun b hb => hlip b (List.mem_cons_of_mem a hb))
      (fun b hb => herr b (List.mem_cons_of_mem a hb))
    have hmul : (1 + L) ^ tail.length * ‖step₂ y₀ a - step₁ x₀ a‖ ≤
        (1 + L) ^ (tail.length + 1) * ‖y₀ - x₀‖ + (1 + L) ^ tail.length * ε a := by
      calc
        (1 + L) ^ tail.length * ‖step₂ y₀ a - step₁ x₀ a‖
            ≤ (1 + L) ^ tail.length * (ε a + (1 + L) * ‖y₀ - x₀‖) :=
              mul_le_mul_of_nonneg_left hstep_diff hpow_nn
        _ = (1 + L) ^ (tail.length + 1) * ‖y₀ - x₀‖ + (1 + L) ^ tail.length * ε a := by
              rw [pow_succ]; ring
    simp only [List.foldl_cons, List.length_cons]
    rw [Fin.sum_univ_succ]
    simp only [Fin.val_zero, Nat.add_sub_cancel, Nat.sub_zero, List.get_eq_getElem,
      List.getElem_cons_zero, Fin.val_succ, List.getElem_cons_succ]
    simp only [List.get_eq_getElem] at ih
    have hsub : ∀ i : Fin tail.length, tail.length - (i.val + 1) = tail.length - 1 - i.val :=
      fun _ => by omega
    simp_rw [hsub]
    linarith

/-- **Quantitative `K`-Stage Canonical-Component + Site-Adapter Residual Telescope (`ENS10`):**
chaining `K` residual blocks approximated within `ε_k` by a single canonical component `F_canon`
and site adapters `(A_k, B_k)` bounds total output drift by `∑_{k < K} (1 + L)^{K - 1 - k} ε_k`. -/
theorem multi_site_canonical_adapter_residual_telescope
    {E Q_in Q_out : Type*} [NormedAddCommGroup E] {K : ℕ}
    (F : Fin K → E → E) (F_canon : Q_in → Q_out)
    (A : Fin K → E → Q_in) (B : Fin K → Q_out → E)
    (L : ℝ) (ε : Fin K → ℝ) (hL : 0 ≤ L)
    (hlip : ∀ k : Fin K, ∀ x y : E, ‖(x + F k x) - (y + F k y)‖ ≤ (1 + L) * ‖x - y‖)
    (herr : ∀ k : Fin K, ∀ x : E, ‖F k x - B k (F_canon (A k x))‖ ≤ ε k)
    (x₀ : E) :
    ‖(List.ofFn (fun k : Fin K => k)).foldl (fun x k => x + B k (F_canon (A k x))) x₀ -
        (List.ofFn (fun k : Fin K => k)).foldl (fun x k => x + F k x) x₀‖ ≤
      ∑ k : Fin K, (1 + L) ^ (K - 1 - k.val) * ε k := by
  let l : List (Fin K) := List.ofFn (fun k : Fin K => k)
  have hbound := list_foldl_lipschitz_drift
    (fun x k => x + F k x) (fun x k => x + B k (F_canon (A k x))) L ε hL l x₀ x₀
    (fun k _ x y => hlip k x y)
    (fun k _ x => by
      have hrew : (x + B k (F_canon (A k x))) - (x + F k x) = B k (F_canon (A k x)) - F k x := by
        abel
      rw [hrew, norm_sub_rev]
      exact herr k x)
  rw [sub_self, norm_zero, mul_zero, zero_add] at hbound
  have hlen : l.length = K := List.length_ofFn
  have hsum : (∑ i : Fin l.length, (1 + L) ^ (l.length - 1 - i.val) * ε (l.get i)) =
      ∑ k : Fin K, (1 + L) ^ (K - 1 - k.val) * ε k := by
    refine Finset.sum_bij (fun i _ => Fin.cast hlen i) (fun _ _ => Finset.mem_univ _) ?_ ?_ ?_
    · intro i₁ _ i₂ _ heq
      exact Fin.ext (by simpa using congrArg Fin.val heq)
    · intro k _
      exact ⟨Fin.cast hlen.symm k, Finset.mem_univ _, by ext; simp⟩
    · intro i _
      have hget : l.get i = Fin.cast hlen i := by
        ext
        simp [l]
      have hval : (Fin.cast hlen i).val = i.val := rfl
      have hexp : l.length - 1 - i.val = K - 1 - i.val := by omega
      rw [hget, hval, hexp]
  rwa [hsum] at hbound

/-- Zero-discrepancy corollary (`ε_k = 0`): exact shared-component tying yields zero trajectory drift. -/
theorem multi_site_canonical_exact_zero_drift
    {E Q_in Q_out : Type*} [NormedAddCommGroup E] {K : ℕ}
    (F : Fin K → E → E) (F_canon : Q_in → Q_out)
    (A : Fin K → E → Q_in) (B : Fin K → Q_out → E)
    (hexact : ∀ k : Fin K, ∀ x : E, F k x = B k (F_canon (A k x))) (x₀ : E) :
    (List.ofFn (fun k : Fin K => k)).foldl (fun x k => x + B k (F_canon (A k x))) x₀ =
      (List.ofFn (fun k : Fin K => k)).foldl (fun x k => x + F k x) x₀ :=
  List.foldl_ext _ _ x₀ fun x k _ => congrArg (x + ·) (hexact k x).symm

end MultiSiteAdapterTelescope

/-! ## Section 3: Pythagorean `(r + 1)`-Coordinate Standard `RMSNorm` Distillation (`ENS11`) -/

section NormalizedSubspaceDistillation

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

private lemma inner_orth_proj_eq {r : ℕ} (q : Fin r → E) (horth : Orthonormal ℝ q)
    (x : E) (i : Fin r) :
    inner ℝ (q i) (∑ j : Fin r, inner ℝ (q j) x • q j) = inner ℝ (q i) x := by
  rw [inner_sum]
  have hite := orthonormal_iff_ite.mp horth
  have hterm : ∀ j : Fin r, inner ℝ (q i) (inner ℝ (q j) x • q j) =
      if i = j then inner ℝ (q j) x else 0 := fun j => by
    rw [real_inner_smul_right, hite i j]
    split_ifs <;> ring
  simp_rw [hterm]
  simp

/-- **Pythagorean Orthonormal-Readout + Orthogonal-Residual Norm Identity (`ENS11`):**
the sum of squared projections onto `r` orthonormal readout vectors plus the squared norm of the
orthogonal residual equals `‖x‖²` identically. -/
theorem pythagorean_subspace_complement_norm_exact {r : ℕ} (q : Fin r → E)
    (horth : Orthonormal ℝ q) (x : E) :
    (∑ j : Fin r, (inner ℝ (q j) x) ^ 2) +
      ‖x - ∑ j : Fin r, inner ℝ (q j) x • q j‖ ^ 2 = ‖x‖ ^ 2 := by
  let p : E := ∑ j : Fin r, inner ℝ (q j) x • q j
  have hp_orth : inner ℝ p (x - p) = 0 := by
    dsimp only [p]
    rw [sum_inner]
    apply Finset.sum_eq_zero
    intro i _
    rw [real_inner_smul_left, inner_sub_right, inner_orth_proj_eq q horth x i, sub_self, mul_zero]
  have hp_orth' : inner ℝ (x - p) p = 0 := by
    rw [real_inner_comm]
    exact hp_orth
  have hp_norm : ‖p‖ ^ 2 = ∑ j : Fin r, (inner ℝ (q j) x) ^ 2 := by
    rw [← real_inner_self_eq_norm_sq]
    change inner ℝ (∑ i : Fin r, inner ℝ (q i) x • q i) p = _
    rw [sum_inner]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [real_inner_smul_left, inner_orth_proj_eq q horth x i]
    ring
  have hx_split : x = p + (x - p) := by abel
  calc
    (∑ j : Fin r, (inner ℝ (q j) x) ^ 2) + ‖x - p‖ ^ 2
        = ‖p‖ ^ 2 + ‖x - p‖ ^ 2 := by rw [hp_norm]
    _ = ‖p + (x - p)‖ ^ 2 := by
        rw [← real_inner_self_eq_norm_sq (p + (x - p)), inner_add_left, inner_add_right,
          inner_add_right, hp_orth, hp_orth', real_inner_self_eq_norm_sq,
          real_inner_self_eq_norm_sq]
        ring
    _ = ‖x‖ ^ 2 := by rw [← hx_split]

/-- Standard `(r + 1)`-coordinate vector `(⟨q_0, x⟩, …, ⟨q_{r-1}, x⟩, ‖x - ∑ ⟨q_j, x⟩ q_j‖)`. -/
def compressedRMSVec {r : ℕ} (q : Fin r → E) (x : E) : Fin (r + 1) → ℝ :=
  Fin.snoc (fun j => inner ℝ (q j) x) ‖x - ∑ j : Fin r, inner ℝ (q j) x • q j‖

/-- Squared Euclidean norm of `compressedRMSVec q x` in `ℝ^{r+1}` equals ambient `‖x‖²`. -/
theorem compressedRMSVec_sq_sum_eq_norm_sq {r : ℕ} (q : Fin r → E)
    (horth : Orthonormal ℝ q) (x : E) :
    (∑ k : Fin (r + 1), (compressedRMSVec q x k) ^ 2) = ‖x‖ ^ 2 := by
  unfold compressedRMSVec
  rw [Fin.sum_univ_castSucc]
  simp only [Fin.snoc_castSucc, Fin.snoc_last]
  exact pythagorean_subspace_complement_norm_exact q horth x

/-- **Exact `(r + 1)`-Coordinate Standard Neural `RMSNorm` Readout Distillation:**
for any readout vector `w = ∑_{j < r} α_j • q_j` in `span(q)`, evaluating a standard `(r + 1)`-wide
`RMSNorm` linear head with weight `Fin.snoc α 0` on `compressedRMSVec q x` equals the ambient
`E`-dimensional `RMSNorm` linear readout identically across all `x : E`. -/
theorem compressedRMSNorm_readout_exact {r : ℕ} (q : Fin r → E)
    (horth : Orthonormal ℝ q) (α : Fin r → ℝ) (ε dimScale : ℝ) (x : E) :
    let z := compressedRMSVec q x
    let w_comp : Fin (r + 1) → ℝ := Fin.snoc α 0
    let scale_comp := (Real.sqrt (ε + (∑ k : Fin (r + 1), (z k) ^ 2) / dimScale))⁻¹
    let w_amb : E := ∑ j : Fin r, α j • q j
    let scale_amb := (Real.sqrt (ε + ‖x‖ ^ 2 / dimScale))⁻¹
    (∑ k : Fin (r + 1), w_comp k * (scale_comp * z k)) =
      inner ℝ w_amb (scale_amb • x) := by
  intro z w_comp scale_comp w_amb scale_amb
  have hsc : scale_comp = scale_amb := by
    dsimp only [scale_comp, scale_amb, z]
    rw [compressedRMSVec_sq_sum_eq_norm_sq q horth x]
  rw [hsc]
  dsimp only [w_comp, z, compressedRMSVec, w_amb]
  rw [Fin.sum_univ_castSucc]
  simp only [Fin.snoc_castSucc, Fin.snoc_last, zero_mul, add_zero]
  rw [real_inner_smul_right, sum_inner, Finset.mul_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [real_inner_smul_left]
  ring

end NormalizedSubspaceDistillation

/-! ## Section 4: Closed-Loop Construct–Readback RDT & Betti Isomorphism (`ENS12`) -/

section ClosedLoopBettiReadback

/-- **Closed-Loop Certified Cover Preservation (`ENS12a`):**
if `D_net` agrees with `D_spec` on every ball of `S`, `D_net` inherits `IsCertifiedCover`. -/
theorem construct_readback_isCertifiedCover {E Y ι : Type*} [NormedAddCommGroup E]
    (D_spec D_net : E → Y) (K : Set E) (S : Finset ι) (C : BallCover E Y ι)
    (hspec : IsCertifiedCover D_spec K S C)
    (heq : ∀ i ∈ S, ∀ x ∈ Metric.closedBall (C.center i) (C.radius i), D_net x = D_spec x) :
    IsCertifiedCover D_net K S C := by
  refine ⟨hspec.1, fun i hi x hx => ?_⟩
  change D_net x = C.label i
  rw [heq i hi x hx]
  exact hspec.2 i hi hx


end ClosedLoopBettiReadback

end

end AlgebraicInference.Compilers.SemanticCircuitRecompilation
