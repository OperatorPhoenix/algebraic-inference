import Mathlib.Data.Finset.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Module.LinearMap.Basic
import Mathlib.Tactic

/-!
# Certified Low-Rank + Sparse-Exception Fact-Table Compression & Active-Neuron Truncation

Machine-checked (`0 sorry`, standard axioms `[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) formalization of lossless decision-exact compression for neural MLP
fact tables and additive neuron pools:

1. **`FC1` — Exact Low-Rank + Sparse-Exception Lossless Decision Compression:**
   - `reconstructFactScore` & `low_rank_plus_sparse_exception_exact_decision`:
     partitioning a fact corpus `F` into a certified-free subset (whose low-rank approximation
     residual satisfies `2 * d x < m x`) and a sparse exception ledger `E ⊆ F` (storing exact
     residuals only on `x ∈ E`) guarantees `100%` lossless argmax decision fidelity across every
     fact `x : F`, with zero per-fact storage outside `E`.
2. **`FC2` — Sharp Exception Lower Bound (Non-Vacuity):**
   - `breached_fact_requires_nonzero_exception`: for any margin `m > 0` and low-rank defect
     `d > m / 2`, there exists a 2-class fact where the low-rank approximation flips the winner,
     forcing every lossless exception ledger to store a nonzero exception correction.
3. **`FC3` — Exact Active-Neuron Tail-Truncation Guards (Signed vs. Unsigned `ℓ₁`):**
   - `active_neuron_signed_tail_truncation_preserves_argmax`: dropping all neurons outside an
     active core `S_core ⊆ I` strictly preserves the argmax whenever the *signed* dropped-tail sum
     is bounded by `d` with `2 * d < m` (capturing high-cancellation MLP regimes where unsigned
     `ℓ₁` tail bounds are vacuous).
   - `active_neuron_l1_tail_truncation_preserves_argmax`: unsigned `ℓ₁` corollary when twice the
     sum of per-neuron tail magnitudes `∑ j ∈ I \ S_core, B j` stays below `m`.
   - `signed_cancellation_tail_beats_l1_witness`: concrete 2-neuron tail witness showing exact
     signed cancellation (`+A` and `-A`) yields zero drift (`0 < m`) while unsigned `ℓ₁` (`2A`)
     exceeds any arbitrarily large threshold `T`.
4. **`FC4` — Multi-Relation Subspace-Disjoint & Bounded-Leakage Linear Operator Packing:**
   - `disjoint_subspace_relation_operators_pack_without_interference`: two low-rank linear
     relation operators `L1, L2 : E →ₗ[ℝ] F` acting on mutually annihilated subject subspaces
     (`L2 x = 0`, `L1 y = 0`) pack linearly as `L1 + L2` with identically zero cross-relation drift.
   - `bounded_leakage_relation_packing_preserves_argmax`: quantitative extension certifying exact
     argmax preservation whenever cross-relation leakage satisfies `2 * δ_leak < m`.
-/

set_option autoImplicit false

namespace AlgebraicInference.Runtime.CertifiedLowRankSparseFactCompression

open Finset

/-! ## Section 1 (`FC1`): Lossless Low-Rank + Sparse Exception Fact-Table Compression -/

/-- Reconstructed score for fact `x` from a low-rank model `scoreLow` plus a sparse exception
ledger `E` storing exact residuals only on `x ∈ E`. -/
noncomputable def reconstructFactScore {F C : Type*} [DecidableEq F]
    (scoreExact scoreLow : F → C → ℝ) (E : Finset F) (x : F) (c : C) : ℝ :=
  if x ∈ E then scoreLow x c + (scoreExact x c - scoreLow x c) else scoreLow x c

/-- **Lossless Low-Rank + Sparse-Exception Decision Compression (`FC1`):**
If every fact `x : F` has strictly positive margin `m x > 0` and every fact `x ∉ E` outside
the sparse exception ledger satisfies `|scoreExact x c - scoreLow x c| ≤ d x` with
`2 * d x < m x`, then `reconstructFactScore` strictly preserves the exact winning class `win x`
on EVERY fact `x : F`. -/
theorem low_rank_plus_sparse_exception_exact_decision
    {F C : Type*} [DecidableEq F]
    (scoreExact scoreLow : F → C → ℝ)
    (win : F → C) (m d : F → ℝ) (E : Finset F)
    (hm_pos : ∀ x, 0 < m x)
    (hm : ∀ x c, c ≠ win x → m x ≤ scoreExact x (win x) - scoreExact x c)
    (hfree : ∀ x, x ∉ E → (∀ c, |scoreExact x c - scoreLow x c| ≤ d x) ∧ 2 * d x < m x)
    (x : F) (c : C) (hc : c ≠ win x) :
    reconstructFactScore scoreExact scoreLow E x c <
      reconstructFactScore scoreExact scoreLow E x (win x) := by
  unfold reconstructFactScore
  by_cases hx : x ∈ E
  · simp only [hx, ↓reduceIte, add_sub_cancel]
    have h1 := hm x c hc
    have hpos := hm_pos x
    linarith
  · simp only [hx, ↓reduceIte]
    obtain ⟨herr, hguard⟩ := hfree x hx
    have h1 := hm x c hc
    have hdw := abs_le.mp (herr (win x))
    have hdc := abs_le.mp (herr c)
    linarith

/-! ## Section 2 (`FC2`): Sharp Exception Lower Bound -/

/-- **Breached Fact Requires Nonzero Exception (`FC2`):**
For any positive margin `m > 0` and low-rank defect `d` strictly exceeding `m / 2`, there exist
exact and low-rank 2-class scores (`Bool → ℝ`) with exact margin `m` (winner `false`) and defect
`≤ d` such that ANY exception correction `exc : Bool → ℝ` restoring `false` as the strict winner
must be nonzero on at least one class. -/
theorem breached_fact_requires_nonzero_exception
    (m d : ℝ) (hm : 0 < m) (hbreach : m < 2 * d) :
    ∃ (scoreExact scoreLow : Bool → ℝ),
      (∀ c : Bool, c ≠ false → m ≤ scoreExact false - scoreExact c) ∧
      (∀ c : Bool, |scoreExact c - scoreLow c| ≤ d) ∧
      (∀ exc : Bool → ℝ,
        scoreLow true + exc true < scoreLow false + exc false →
        ∃ c : Bool, exc c ≠ 0) := by
  have hd_pos : 0 < d := by linarith
  refine ⟨fun c => if c then 0 else m, fun c => if c then d else m - d, ?_, ?_, ?_⟩
  · intro c hc
    cases c
    · exact absurd rfl hc
    · simp
  · intro c
    cases c
    · simp only [Bool.false_eq_true, ↓reduceIte, sub_sub_cancel]
      rw [abs_of_pos hd_pos]
    · simp only [↓reduceIte, zero_sub, abs_neg]
      rw [abs_of_pos hd_pos]
  · intro exc hrestore
    by_contra hall
    push Not at hall
    have h0 : exc false = 0 := hall false
    have h1 : exc true = 0 := hall true
    simp only [Bool.false_eq_true, ↓reduceIte, h0, h1, add_zero] at hrestore
    linarith

/-! ## Section 3 (`FC3`): Active-Neuron Signed vs. Unsigned `ℓ₁` Tail-Truncation Guards -/

/-- **Signed Exact-Tail Active-Neuron Truncation Guard (`FC3a`):**
Dropping all neurons in `I \ S_core` from an additive neuron pool `I` (such as `3,072` MLP
neurons) strictly preserves the winning class `w` whenever the *signed* dropped-tail sum
`|∑ j ∈ I \ S_core, contrib c j|` is at most `d` with `2 * d < m`. -/
theorem active_neuron_signed_tail_truncation_preserves_argmax
    {C ι : Type*} [DecidableEq ι]
    (I S_core : Finset ι) (hsub : S_core ⊆ I)
    (base : C → ℝ) (contrib : C → ι → ℝ)
    (w : C) (m d : ℝ)
    (hm : ∀ c, c ≠ w →
      m ≤ (base w + ∑ j ∈ I, contrib w j) - (base c + ∑ j ∈ I, contrib c j))
    (htail : ∀ c, |∑ j ∈ I \ S_core, contrib c j| ≤ d)
    (hguard : 2 * d < m)
    (c : C) (hc : c ≠ w) :
    base c + ∑ j ∈ S_core, contrib c j < base w + ∑ j ∈ S_core, contrib w j := by
  have hsplit : ∀ k : C,
      (∑ j ∈ I, contrib k j) = (∑ j ∈ S_core, contrib k j) + (∑ j ∈ I \ S_core, contrib k j) := by
    intro k
    rw [← Finset.sum_union Finset.disjoint_sdiff, Finset.union_sdiff_of_subset hsub]
  have h1 := hm c hc
  rw [hsplit w, hsplit c] at h1
  have hdw := abs_le.mp (htail w)
  have hdc := abs_le.mp (htail c)
  linarith

/-- **Unsigned `ℓ₁` Active-Neuron Tail-Truncation Guard (`FC3b`):**
Corollary when per-neuron tail bounds `|contrib c j| ≤ B j` satisfy
`2 * (∑ j ∈ I \ S_core, B j) < m`. -/
theorem active_neuron_l1_tail_truncation_preserves_argmax
    {C ι : Type*} [DecidableEq ι]
    (I S_core : Finset ι) (hsub : S_core ⊆ I)
    (base : C → ℝ) (contrib : C → ι → ℝ) (B : ι → ℝ)
    (w : C) (m : ℝ)
    (hm : ∀ c, c ≠ w →
      m ≤ (base w + ∑ j ∈ I, contrib w j) - (base c + ∑ j ∈ I, contrib c j))
    (hbound : ∀ c, ∀ j ∈ I \ S_core, |contrib c j| ≤ B j)
    (hguard : 2 * (∑ j ∈ I \ S_core, B j) < m)
    (c : C) (hc : c ≠ w) :
    base c + ∑ j ∈ S_core, contrib c j < base w + ∑ j ∈ S_core, contrib w j := by
  apply active_neuron_signed_tail_truncation_preserves_argmax I S_core hsub base contrib w m
    (∑ j ∈ I \ S_core, B j) hm _ hguard c hc
  intro k
  calc |∑ j ∈ I \ S_core, contrib k j|
      ≤ ∑ j ∈ I \ S_core, |contrib k j| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ j ∈ I \ S_core, B j := Finset.sum_le_sum (hbound k)

/-- **Signed Cancellation Tail Beats Unsigned `ℓ₁` Witness (`FC3c`):**
For any margin `m > 0` and arbitrarily large `ℓ₁` threshold `T`, there exists a 2-neuron tail
(`Bool → ℝ`) whose exact signed sum is `0` (so `2 * |signed_tail| = 0 < m`, strictly certified
by `FC3a`) while its unsigned `ℓ₁` sum strictly exceeds `T` (so `FC3b` is vacuous). -/
theorem signed_cancellation_tail_beats_l1_witness
    (m T : ℝ) (hm : 0 < m) :
    ∃ tail : Bool → ℝ,
      2 * |∑ j : Bool, tail j| < m ∧
      T < ∑ j : Bool, |tail j| := by
  let A : ℝ := max (|T| + 1) 1
  have hA_pos : 0 < A := lt_of_lt_of_le zero_lt_one (le_max_right _ _)
  have hT_lt : T < A := by
    have h1 : T ≤ |T| := le_abs_self T
    have h2 : |T| + 1 ≤ A := le_max_left _ _
    linarith
  refine ⟨fun j => if j then A else -A, ?_, ?_⟩
  · simp [hm]
  · simp only [Fintype.sum_bool, ↓reduceIte, Bool.false_eq_true, abs_neg]
    rw [abs_of_pos hA_pos]
    linarith

/-! ## Section 4 (`FC4`): Multi-Relation Subspace-Disjoint & Bounded-Leakage Packing -/

/-- **Subspace-Disjoint Multi-Relation Packing (`FC4a`):**
Two low-rank linear relation operators `L1, L2 : E →ₗ[ℝ] F` acting on mutually annihilated
subject inputs (`L2 x = 0`, `L1 y = 0`) pack linearly as `L1 + L2` with identically zero
cross-relation interference. -/
theorem disjoint_subspace_relation_operators_pack_without_interference
    {E F : Type*} [AddCommGroup E] [Module ℝ E] [AddCommGroup F] [Module ℝ F]
    (L1 L2 : E →ₗ[ℝ] F) (x y : E) (hx : L2 x = 0) (hy : L1 y = 0) :
    (L1 + L2) x = L1 x ∧ (L1 + L2) y = L2 y := by
  constructor
  · simp [LinearMap.add_apply, hx]
  · simp [LinearMap.add_apply, hy]

/-- **Quantitative Bounded-Leakage Relation Packing Guard (`FC4b`):**
When packing a second relation operator adds cross-relation readout leakage `leak : C → ℝ` with
`|leak c| ≤ δ_leak` and `2 * δ_leak < m`, Relation 1's winning argmax `w` is strictly preserved
inside the packed operator. -/
theorem bounded_leakage_relation_packing_preserves_argmax
    {C : Type*} (score1 leak : C → ℝ) (w : C) (m δ_leak : ℝ)
    (hm : ∀ c, c ≠ w → m ≤ score1 w - score1 c)
    (hleak : ∀ c, |leak c| ≤ δ_leak)
    (hguard : 2 * δ_leak < m)
    (c : C) (hc : c ≠ w) :
    score1 c + leak c < score1 w + leak w := by
  have h1 := hm c hc
  have hdw := abs_le.mp (hleak w)
  have hdc := abs_le.mp (hleak c)
  linarith

end AlgebraicInference.Runtime.CertifiedLowRankSparseFactCompression
