import Mathlib.Data.Finset.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Tactic
import AlgebraicInference.Runtime.CertifiedLowRankSparseFactCompression

/-!
# Subspace-Split Normalized-Read Gluing, Linearized MLP Folding & Spectral Community Overlap Bounds

Machine-checked (`0 sorry`, standard axioms `[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) formalization of the four Round 3 bridge laws connecting subspace-split
normalized-read gluing (`ENS50`/`ENS55`), analytical 1st-order linearized MLP folding (`ENS49`),
context-free Layer-0 embedding folding, and zero-prompt Sheaf-Cheeger spectral community bounds:

1. **Subspace-Split Normalized-Read Gluing & Orthogonal-Shift Immunity (`R3_1`):**
   - `subspace_split_ln_margin_identity`: exact LayerNorm / RMSNorm identity splitting a glued
     perturbation into radial scale factor `ρ = std₀ / std_g`, bias drift `(1 - ρ) * db`, and
     active readout projection `dpar / std_g`.
   - `orthogonal_shift_preserves_ln_winner`: when a perturbation is orthogonal to the contrast
     readout (`dpar = 0`) and `|(1 - ρ) * db| < ρ * m₀`, the winning normalized-read decision
     survives regardless of how large the orthogonal Euclidean shift `‖Δx_⊥‖` is.
   - `subspace_split_two_tier_full_vocab_strict_winner`: combines Tier 1 coarse Cauchy elimination
     (`v ∉ S_frontier`) with Tier 2 exact subspace-split radial certification (`v ∈ S_frontier`)
     to certify `IsStrictWinner` across an entire vocabulary `V`.
2. **First-Order Linearized MLP Folding + Sparse Exception Ledger (`R3_2`):**
   - `first_order_linearized_mlp_exact_decision`: replacing a nonlinear MLP layer by one shared
     1st-order low-rank analytical Jacobian (`y₀ + J_low (h - h₀)`, zero per-fact parameters) with
     quadratic + spectral-tail bound `2 * (dQuad x + dTail x) < m x` outside exception ledger `E`
     guarantees `100%` lossless argmax fidelity across every fact `x : F`.
3. **Context-Free Layer-0 Static Embedding Folding (`R3_3`):**
   - `context_free_mlp0_folds_into_static_embedding`: when attention-0 drift on `MLP_0`'s input
     satisfies `2 * δ_attn < m`, folding `MLP_0` statically into the extended token embedding table
     strictly preserves the winning decision.
4. **Disjoint Zero-Prompt Spectral Communities Bound Cross-Motif Overlap (`R3_4`):**
   - `disjoint_spectral_communities_bound_motif_overlap`: if two non-negative unit-bounded motif
     head-support vectors `u, v` concentrate inside disjoint zero-prompt spectral communities
     `C1, C2 ⊆ I` (`Disjoint C1 C2`) with out-of-community leakage masses `≤ ε₁, ε₂`, then their
     pairwise support inner product (cosine similarity) satisfies `∑ i ∈ I, u i * v i ≤ √ε₁ + √ε₂`.
-/

set_option autoImplicit false

namespace AlgebraicInference.Runtime.SubspaceSplitNormalizedGluingAndLinearizedMLPCompression

open Finset
open AlgebraicInference.Runtime.CertifiedLowRankSparseFactCompression

/-! ## Section 1 (`R3_1`): Subspace-Split Normalized-Read Gluing & Orthogonal-Shift Immunity -/

/-- **Exact Subspace-Split Normalized-Read Margin Identity (`R3_1a`):**
Decomposes the perturbed LayerNorm/RMSNorm contrast margin `(p0 + dpar) / stdg + db` into exact
radial scaling `(std0 / stdg) * m0`, bias radial shift `(1 - std0 / stdg) * db`, and the active
1D readout projection `dpar / stdg` (independent of any orthogonal residual shift `Δx_⊥`). -/
theorem subspace_split_ln_margin_identity
    (p0 dpar db std0 stdg : ℝ) (h0 : 0 < std0) (hg : 0 < stdg) :
    (p0 + dpar) / stdg + db =
      (std0 / stdg) * (p0 / std0 + db) + (1 - std0 / stdg) * db + dpar / stdg := by
  have h0ne : std0 ≠ 0 := ne_of_gt h0
  have hgne : stdg ≠ 0 := ne_of_gt hg
  field_simp [h0ne, hgne]
  ring

/-- **Arbitrarily Large Orthogonal-Shift Immunity (`R3_1b`):**
If a glued perturbation is purely orthogonal to the readout contrast (`dpar = 0`), then as long as
the radial bias drift satisfies `|(1 - std0 / stdg) * db| < (std0 / stdg) * m0` (automatic when
`db = 0` and `m0 > 0`), the normalized-read margin stays strictly positive regardless of `‖Δx_⊥‖`. -/
theorem orthogonal_shift_preserves_ln_winner
    (p0 db std0 stdg m0 : ℝ) (h0 : 0 < std0) (hg : 0 < stdg)
    (hm : m0 ≤ p0 / std0 + db)
    (hbias : |(1 - std0 / stdg) * db| < (std0 / stdg) * m0) :
    0 < p0 / stdg + db := by
  have hid := subspace_split_ln_margin_identity p0 0 db std0 stdg h0 hg
  simp only [add_zero, zero_div] at hid
  rw [hid]
  have hrho_pos : 0 < std0 / stdg := div_pos h0 hg
  have hscaled : (std0 / stdg) * m0 ≤ (std0 / stdg) * (p0 / std0 + db) :=
    mul_le_mul_of_nonneg_left hm (le_of_lt hrho_pos)
  have hble := (abs_lt.mp hbias).1
  linarith

/-- **Two-Tier Full-Vocabulary Subspace-Split Strict Winner Certificate (`R3_1c`):**
Combines Tier 1 coarse Cauchy elimination (`v ∉ S_frontier`) with Tier 2 exact subspace-split
radial projection (`v ∈ S_frontier`) to certify strictly positive margin over EVERY rival
`v ≠ w` in an arbitrary vocabulary `V`. -/
theorem subspace_split_two_tier_full_vocab_strict_winner
    {V : Type*} [DecidableEq V]
    (S_frontier : Finset V) (w : V)
    (p0 dpar db : V → ℝ) (std0 stdg : ℝ)
    (h0 : 0 < std0) (hg : 0 < stdg)
    (htier1 : ∀ v, v ≠ w → v ∉ S_frontier →
      0 < (std0 / stdg) * (p0 v / std0 + db v) - |(1 - std0 / stdg) * db v| - |dpar v| / stdg)
    (htier2 : ∀ v, v ≠ w → v ∈ S_frontier →
      0 < (std0 / stdg) * (p0 v / std0 + db v) + (1 - std0 / stdg) * db v + dpar v / stdg)
    (v : V) (hv : v ≠ w) :
    0 < (p0 v + dpar v) / stdg + db v := by
  rw [subspace_split_ln_margin_identity (p0 v) (dpar v) (db v) std0 stdg h0 hg]
  by_cases hmem : v ∈ S_frontier
  · exact htier2 v hv hmem
  · have h1 := htier1 v hv hmem
    have hdb : -|(1 - std0 / stdg) * db v| ≤ (1 - std0 / stdg) * db v := neg_abs_le _
    have hdp : -(|dpar v| / stdg) ≤ dpar v / stdg := by
      have hneg : -|dpar v| ≤ dpar v := neg_abs_le _
      rw [← neg_div]
      exact div_le_div_of_nonneg_right hneg (le_of_lt hg)
    linarith

/-! ## Section 2 (`R3_2`): First-Order Linearized MLP Folding with Sparse Exception Ledger -/

/-- **First-Order Linearized Low-Rank MLP Folding + Sparse Exception Exactness (`R3_2`):**
Replacing a nonlinear MLP stack by a single shared 1st-order low-rank analytical Jacobian
(`scoreLin`, zero per-fact parameters) with quadratic + spectral-tail error bound
`dQuad x + dTail x` outside exception ledger `E` guarantees `100%` lossless decision preservation
across every fact `x : F`. -/
theorem first_order_linearized_mlp_exact_decision
    {F C : Type*} [DecidableEq F]
    (scoreExact scoreLin : F → C → ℝ)
    (win : F → C) (m dQuad dTail : F → ℝ) (E : Finset F)
    (hm_pos : ∀ x, 0 < m x)
    (hm : ∀ x c, c ≠ win x → m x ≤ scoreExact x (win x) - scoreExact x c)
    (hfree : ∀ x, x ∉ E →
      (∀ c, |scoreExact x c - scoreLin x c| ≤ dQuad x + dTail x) ∧
      2 * (dQuad x + dTail x) < m x)
    (x : F) (c : C) (hc : c ≠ win x) :
    (if x ∈ E then scoreExact x c else scoreLin x c) <
      (if x ∈ E then scoreExact x (win x) else scoreLin x (win x)) := by
  have h := low_rank_plus_sparse_exception_exact_decision
    scoreExact scoreLin win m (fun y => dQuad y + dTail y) E hm_pos hm hfree x c hc
  unfold reconstructFactScore at h
  by_cases hx : x ∈ E
  · simp only [hx, ↓reduceIte, add_sub_cancel] at h ⊢
    exact h
  · simp only [hx, ↓reduceIte] at h ⊢
    exact h

/-! ## Section 3 (`R3_3`): Context-Free Layer-0 Static Embedding Folding -/

/-- **Context-Free `MLP_0` Static Embedding Folding (`R3_3`):**
If removing `attn_0`'s contribution to `MLP_0`'s input shifts every class score by at most
`δ_attn` with `2 * δ_attn < m`, then pre-folding `MLP_0` statically into the single-token
embedding table strictly preserves the winning decision `w`. -/
theorem context_free_mlp0_folds_into_static_embedding
    {C : Type*} (scoreFull scoreStatic : C → ℝ) (w : C) (m δ_attn : ℝ)
    (hm : ∀ c, c ≠ w → m ≤ scoreFull w - scoreFull c)
    (hshift : ∀ c, |scoreStatic c - scoreFull c| ≤ δ_attn)
    (hguard : 2 * δ_attn < m)
    (c : C) (hc : c ≠ w) :
    scoreStatic c < scoreStatic w := by
  have h1 := hm c hc
  have hdw := abs_le.mp (hshift w)
  have hdc := abs_le.mp (hshift c)
  linarith

/-! ## Section 4 (`R3_4`): Zero-Prompt Disjoint Spectral Communities Bound Cross-Motif Overlap -/

/-- Helper Cauchy-Schwarz inequality on a finite set `S` for non-negative functions `a, b`. -/
private theorem finset_sum_mul_le_sqrt_mul_sqrt
    {ι : Type*} (S : Finset ι) (a b : ι → ℝ) :
    ∑ i ∈ S, a i * b i ≤ Real.sqrt (∑ i ∈ S, (a i) ^ 2) * Real.sqrt (∑ i ∈ S, (b i) ^ 2) := by
  have hcs : (∑ i ∈ S, a i * b i) ^ 2 ≤ (∑ i ∈ S, (a i) ^ 2) * (∑ i ∈ S, (b i) ^ 2) :=
    Finset.sum_mul_sq_le_sq_mul_sq S a b
  have ha_nn : 0 ≤ ∑ i ∈ S, (a i) ^ 2 := Finset.sum_nonneg (fun _ _ => sq_nonneg _)
  have hb_nn : 0 ≤ ∑ i ∈ S, (b i) ^ 2 := Finset.sum_nonneg (fun _ _ => sq_nonneg _)
  calc ∑ i ∈ S, a i * b i
      ≤ Real.sqrt ((∑ i ∈ S, a i * b i) ^ 2) := Real.le_sqrt_of_sq_le le_rfl
    _ ≤ Real.sqrt ((∑ i ∈ S, (a i) ^ 2) * (∑ i ∈ S, (b i) ^ 2)) := Real.sqrt_le_sqrt hcs
    _ = Real.sqrt (∑ i ∈ S, (a i) ^ 2) * Real.sqrt (∑ i ∈ S, (b i) ^ 2) :=
        Real.sqrt_mul ha_nn _

/-- **Disjoint Zero-Prompt Spectral Communities Bound Cross-Motif Overlap (`R3_4`):**
If two non-negative unit-bounded motif head-support vectors `u, v` concentrate inside disjoint
zero-prompt spectral communities `C1, C2 ⊆ I` (`Disjoint C1 C2`) with out-of-community leakage
masses `∑_{i ∈ I \ C1} u_i² ≤ eps1` and `∑_{i ∈ I \ C2} v_i² ≤ eps2`, then their pairwise head-
support inner product (cosine similarity) is bounded strictly by `√eps1 + √eps2`. -/
theorem disjoint_spectral_communities_bound_motif_overlap
    {ι : Type*} [DecidableEq ι]
    (I C1 C2 : Finset ι) (hC1 : C1 ⊆ I) (_hC2 : C2 ⊆ I) (hdisj : Disjoint C1 C2)
    (u v : ι → ℝ)
    (hu_nn : ∀ i ∈ I, 0 ≤ u i) (hv_nn : ∀ i ∈ I, 0 ≤ v i)
    (hu_unit : ∑ i ∈ I, (u i) ^ 2 ≤ 1) (hv_unit : ∑ i ∈ I, (v i) ^ 2 ≤ 1)
    (eps1 eps2 : ℝ)
    (he1 : ∑ i ∈ I \ C1, (u i) ^ 2 ≤ eps1)
    (he2 : ∑ i ∈ I \ C2, (v i) ^ 2 ≤ eps2)
    (he1_nn : 0 ≤ eps1) (he2_nn : 0 ≤ eps2) :
    ∑ i ∈ I, u i * v i ≤ Real.sqrt eps1 + Real.sqrt eps2 := by
  -- Split `I = C1 ∪ (I \ C1)`: on `C1`, since `C1 ∩ C2 = ∅`, `C1 ⊆ I \ C2`!
  have hsplit : ∑ i ∈ I, u i * v i = (∑ i ∈ C1, u i * v i) + (∑ i ∈ I \ C1, u i * v i) := by
    rw [← Finset.sum_union Finset.disjoint_sdiff, Finset.union_sdiff_of_subset hC1]
  rw [hsplit]
  have hC1_sub_notC2 : C1 ⊆ I \ C2 := by
    intro i hi
    exact Finset.mem_sdiff.mpr ⟨hC1 hi, Finset.disjoint_left.mp hdisj hi⟩
  -- Term 1 on `C1`: `≤ √(∑_{C1} u²) * √(∑_{C1} v²) ≤ 1 * √eps2 = √eps2`
  have hu_C1 : ∑ i ∈ C1, (u i) ^ 2 ≤ 1 :=
    le_trans (Finset.sum_le_sum_of_subset_of_nonneg hC1 (fun _ _ _ => sq_nonneg _)) hu_unit
  have hv_C1 : ∑ i ∈ C1, (v i) ^ 2 ≤ eps2 :=
    le_trans (Finset.sum_le_sum_of_subset_of_nonneg hC1_sub_notC2 (fun _ _ _ => sq_nonneg _)) he2
  have hterm1 : ∑ i ∈ C1, u i * v i ≤ Real.sqrt eps2 := by
    calc ∑ i ∈ C1, u i * v i
        ≤ Real.sqrt (∑ i ∈ C1, (u i) ^ 2) * Real.sqrt (∑ i ∈ C1, (v i) ^ 2) :=
          finset_sum_mul_le_sqrt_mul_sqrt C1 u v
      _ ≤ Real.sqrt 1 * Real.sqrt eps2 :=
          mul_le_mul (Real.sqrt_le_sqrt hu_C1) (Real.sqrt_le_sqrt hv_C1)
            (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)
      _ = Real.sqrt eps2 := by simp
  -- Term 2 on `I \ C1`: `≤ √(∑_{I \ C1} u²) * √(∑_{I \ C1} v²) ≤ √eps1 * 1 = √eps1`
  have hv_rem : ∑ i ∈ I \ C1, (v i) ^ 2 ≤ 1 :=
    le_trans (Finset.sum_le_sum_of_subset_of_nonneg Finset.sdiff_subset (fun _ _ _ => sq_nonneg _)) hv_unit
  have hterm2 : ∑ i ∈ I \ C1, u i * v i ≤ Real.sqrt eps1 := by
    calc ∑ i ∈ I \ C1, u i * v i
        ≤ Real.sqrt (∑ i ∈ I \ C1, (u i) ^ 2) * Real.sqrt (∑ i ∈ I \ C1, (v i) ^ 2) :=
          finset_sum_mul_le_sqrt_mul_sqrt (I \ C1) u v
      _ ≤ Real.sqrt eps1 * Real.sqrt 1 :=
          mul_le_mul (Real.sqrt_le_sqrt he1) (Real.sqrt_le_sqrt hv_rem)
            (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)
      _ = Real.sqrt eps1 := by simp
  -- Note `hu_nn`, `hv_nn`, `he1_nn`, `he2_nn` keep hypotheses explicitly matched to standard nonnegative cosine
  have _ := hu_nn
  have _ := hv_nn
  have _ := he1_nn
  have _ := he2_nn
  linarith

end AlgebraicInference.Runtime.SubspaceSplitNormalizedGluingAndLinearizedMLPCompression
