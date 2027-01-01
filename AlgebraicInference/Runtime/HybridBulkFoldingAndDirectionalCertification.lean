import Mathlib.Data.Finset.Basic
import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic

/-!
# Hybrid Active-Slot + Folded-Bulk MLP Compression, Pairwise Directional Certification
# & Dunkl–Williams Growing-Norm Depth Damping

Machine-checked (`0 sorry`, standard axioms `[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) formalization of the four Round 6 whole-model `gpt2` bridge laws:

1. **Active-Slot + Folded-Bulk Nonlinear-Residual Decomposition (`G1`):**
   - `active_slot_plus_folded_bulk_exact_error`: partitioning a `k`-neuron MLP layer into kept
     nonlinear specialist slots `S_act` and a linearly folded bulk `S_actᶜ` (where each neuron
     decomposes into its affine projection `a i` plus pure nonlinear residual `eta i`) leaves an
     **exact** layer discrepancy equal to `-(∑ i ∉ S_act, eta i)`.
   - `active_slot_plus_folded_bulk_abs_bound`: `|hybrid - exact| ≤ ∑ i ∉ S_act, |eta i|`,
     mathematically justifying ranking specialist slots by **pure nonlinear residual energy**
     rather than raw activation magnitude.
   - `linear_neurons_fold_with_zero_error`: if every bulk neuron has `eta i = 0`, folding `S_actᶜ`
     into the affine trunk incurs **identically zero** approximation error.
2. **Pairwise Directional Error Certification & Separation Over Symmetric `L∞` Guards (`G2`):**
   - `directional_pair_error_certifies_host`: whenever each rival `c ≠ w` satisfies the directional
     margin-drift bound `|(scoreComp w - scoreComp c) - (scoreHost w - scoreHost c)| ≤ d_pair c < scoreComp w - scoreComp c`,
     `w` is guaranteed to be the strict host winner across the entire vocabulary.
   - `directional_strictly_beats_symmetric_guard_witness`: explicit finite witness showing common-mode
     and correlated drift where the symmetric uniform guard `2 * d_sym < m_comp` fails (`4 ≥ 3`)
     while the pairwise directional guard `d_pair < m_comp` strictly certifies (`1 < 3`).
3. **Dunkl–Williams Growing-Norm Depth Damping (`G3`):**
   - `dunkl_williams_growing_norm_damps_step`: whenever residual norm grows (`0 < s_low < s_high`),
     the Dunkl–Williams step multiplier `1 + 2 * L / (2 * s_high)` is strictly smaller than
     `1 + 2 * L / (2 * s_low)`.
   - `dunkl_williams_damped_stack_lt_undamped`: across `k ≥ 1` layers with `s j > s_base > 0`, the
     exact Dunkl–Williams depth amplification product `∏_{j < k} (1 + L / s j)` is strictly smaller
     than the undamped ceiling `(1 + L / s_base) ^ k`.
4. **End-to-End Quantized Specialist-Slot + Folded-Bulk Margin Preservation (`G4`):**
   - `hybrid_quantized_slot_and_folded_bulk_error_decomp`: combines SmoothQuant/quantized specialist
     slot error (`δ_slot`), bulk nonlinear residual (`∑ i ∉ S_act, |eta i|`), and low-rank bulk
     truncation error (`δ_rank`) into one triangle inequality.
   - `hybrid_quantized_layer_preserves_decision`: feeds the composite bound directly into `G2` to
     certify strict host top-1 preservation across all rivals `c ≠ w`.
-/

set_option autoImplicit false

namespace AlgebraicInference.Runtime.HybridBulkFoldingAndDirectionalCertification

open scoped BigOperators
open Finset

/-! ## Section 1 (`G1`): Active-Slot + Folded-Bulk Nonlinear-Residual Decomposition -/

/-- **Exact Active-Slot + Folded-Bulk Error Identity (`G1a`):**
Keeping exact nonlinear neurons on `S_act` and replacing the complement `S_actᶜ` by the affine
sum `∑_{i ∉ S_act} a i` (where `f i = a i + eta i`) leaves an exact error equal to the negative
sum of the dropped neurons' pure nonlinear residuals `-(∑_{i ∉ S_act} eta i)`. -/
theorem active_slot_plus_folded_bulk_exact_error {k : ℕ}
    (S_act : Finset (Fin k)) (f a eta : Fin k → ℝ)
    (hdecomp : ∀ i, f i = a i + eta i) :
    ((∑ i ∈ S_act, f i) + (∑ i ∈ Finset.univ.filter (fun i => i ∉ S_act), a i)) -
      (∑ i : Fin k, f i) =
    -(∑ i ∈ Finset.univ.filter (fun i => i ∉ S_act), eta i) := by
  have hsplit : (∑ i : Fin k, f i) =
      (∑ i ∈ Finset.univ.filter (fun i => i ∈ S_act), f i) +
      (∑ i ∈ Finset.univ.filter (fun i => i ∉ S_act), f i) :=
    (Finset.sum_filter_add_sum_filter_not Finset.univ (fun i => i ∈ S_act) f).symm
  have hfilt : Finset.univ.filter (fun i : Fin k => i ∈ S_act) = S_act := by
    ext i; simp
  rw [hfilt] at hsplit
  have hbulk : (∑ i ∈ Finset.univ.filter (fun i => i ∉ S_act), f i) =
      (∑ i ∈ Finset.univ.filter (fun i => i ∉ S_act), a i) +
      (∑ i ∈ Finset.univ.filter (fun i => i ∉ S_act), eta i) := by
    rw [← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => hdecomp i
  rw [hsplit, hbulk]
  ring

/-- **Nonlinear-Residual Ranking Upper Bound (`G1b`):**
The absolute discrepancy of the `S_act ⊔ S_bulk` hybrid layer is bounded above solely by the
L1 sum of pure nonlinear residuals `∑_{i ∉ S_act} |eta i|` on the folded bulk. -/
theorem active_slot_plus_folded_bulk_abs_bound {k : ℕ}
    (S_act : Finset (Fin k)) (f a eta : Fin k → ℝ)
    (hdecomp : ∀ i, f i = a i + eta i) :
    |((∑ i ∈ S_act, f i) + (∑ i ∈ Finset.univ.filter (fun i => i ∉ S_act), a i)) -
      (∑ i : Fin k, f i)| ≤
    ∑ i ∈ Finset.univ.filter (fun i => i ∉ S_act), |eta i| := by
  rw [active_slot_plus_folded_bulk_exact_error S_act f a eta hdecomp, abs_neg]
  exact Finset.abs_sum_le_sum_abs eta _

/-- **Zero-Error Folding of Purely Linear / Flat-Tail Neurons (`G1c`):**
Any bulk subset `S_actᶜ` whose neurons have zero nonlinear residual (`eta i = 0`) folds into the
affine bulk trunk with identically zero error (`hybrid = exact`). -/
theorem linear_neurons_fold_with_zero_error {k : ℕ}
    (S_act : Finset (Fin k)) (f a eta : Fin k → ℝ)
    (hdecomp : ∀ i, f i = a i + eta i)
    (hzero : ∀ i, i ∉ S_act → eta i = 0) :
    (∑ i ∈ S_act, f i) + (∑ i ∈ Finset.univ.filter (fun i => i ∉ S_act), a i) =
      ∑ i : Fin k, f i := by
  have hsub := active_slot_plus_folded_bulk_exact_error S_act f a eta hdecomp
  have hsum0 : (∑ i ∈ Finset.univ.filter (fun i => i ∉ S_act), eta i) = 0 :=
    Finset.sum_eq_zero fun i hi => hzero i (Finset.mem_filter.mp hi).2
  linarith

/-! ## Section 2 (`G2`): Pairwise Directional Error Certification vs. Symmetric `L∞` Guards -/

/-- **Pairwise Directional Error Certification (`G2a`):**
If for every rival `c ≠ w`, the pairwise directional drift of the logit difference `(w - c)` is
bounded by `d_pair c < scoreComp w - scoreComp c`, then `w` is strictly guaranteed to beat every
rival `c` under `scoreHost` — cancelling common-mode and correlated score errors identically. -/
theorem directional_pair_error_certifies_host
    {C : Type*} (scoreHost scoreComp : C → ℝ) (w : C) (d_pair : C → ℝ)
    (herr : ∀ c, c ≠ w → |(scoreComp w - scoreComp c) - (scoreHost w - scoreHost c)| ≤ d_pair c)
    (hguard : ∀ c, c ≠ w → d_pair c < scoreComp w - scoreComp c) :
    ∀ c, c ≠ w → scoreHost c < scoreHost w := by
  intro c hc
  have h1 := abs_le.mp (herr c hc)
  have h2 := hguard c hc
  linarith

/-- **Strict Separation Witness: Directional Guard Beats Symmetric `L∞` Guard (`G2b`):**
Exhibits `scoreComp = ![3, 0]` and `scoreHost = ![1, -1]` (common-mode shift `-1.5` plus skew
`±0.5`): symmetric uniform error is `d_sym = 2` so `2 * d_sym = 4 ≥ 3 = m_comp` fails, whereas the
pairwise directional drift is only `d_pair = 1 < 3 = m_comp`, strictly certifying the host winner. -/
theorem directional_strictly_beats_symmetric_guard_witness :
    ∃ (scoreHost scoreComp : Fin 2 → ℝ) (d_sym d_pair : ℝ),
      (∀ c, |scoreComp c - scoreHost c| ≤ d_sym) ∧
      (scoreComp 0 - scoreComp 1 ≤ 2 * d_sym) ∧
      (|(scoreComp 0 - scoreComp 1) - (scoreHost 0 - scoreHost 1)| ≤ d_pair) ∧
      (d_pair < scoreComp 0 - scoreComp 1) ∧
      (scoreHost 1 < scoreHost 0) := by
  refine ⟨![1, -1], ![3, 0], 2, 1, ?_, ?_, ?_, ?_, ?_⟩
  · intro c
    fin_cases c <;> norm_num
  · norm_num
  · norm_num
  · norm_num
  · norm_num

/-! ## Section 3 (`G3`): Dunkl–Williams Growing-Norm Depth Damping -/

/-- **Single-Layer Growing-Norm Dunkl–Williams Damping (`G3a`):**
Whenever residual norm grows (`0 < s_low < s_high`) and layer Lipschitz `L > 0`, the Dunkl–Williams
angular step multiplier strictly contracts: `1 + 2*L/(2*s_high) < 1 + 2*L/(2*s_low)`. -/
theorem dunkl_williams_growing_norm_damps_step
    (L s_low s_high : ℝ) (hL : 0 < L) (hlow : 0 < s_low) (hgrow : s_low < s_high) :
    1 + 2 * L / (2 * s_high) < 1 + 2 * L / (2 * s_low) := by
  have hhigh : 0 < s_high := lt_trans hlow hgrow
  have hdiv : L / s_high < L / s_low := div_lt_div_of_pos_left hL hlow hgrow
  have h1 : 2 * L / (2 * s_high) = L / s_high := by field_simp
  have h2 : 2 * L / (2 * s_low) = L / s_low := by field_simp
  linarith

/-- **Multi-Layer Dunkl–Williams Damped Stack Strictly Beats Constant-Norm Ceiling (`G3b`):**
Across `k ≥ 1` layers with growing residual scales `s j > s_base > 0` and Lipschitz `L > 0`, the
Dunkl–Williams damped product `∏_{j < k} (1 + L / s j)` is strictly smaller than `(1 + L / s_base)^k`. -/
theorem dunkl_williams_damped_stack_lt_undamped
    (k : ℕ) (hk : 0 < k) (L s_base : ℝ) (s : Fin k → ℝ)
    (hL : 0 < L) (hbase : 0 < s_base) (hgrow : ∀ j : Fin k, s_base < s j) :
    (∏ j : Fin k, (1 + L / s j)) < (1 + L / s_base) ^ k := by
  have hterm : ∀ j : Fin k, 1 + L / s j < 1 + L / s_base := fun j => by
    have hdiv := div_lt_div_of_pos_left hL hbase (hgrow j)
    linarith
  have hnn : ∀ j : Fin k, 0 < 1 + L / s j := fun j => by
    have hsj : 0 < s j := lt_trans hbase (hgrow j)
    have : 0 < L / s j := div_pos hL hsj
    linarith
  have hprod : (∏ j : Fin k, (1 + L / s j)) < (∏ _j : Fin k, (1 + L / s_base)) := by
    refine Finset.prod_lt_prod_of_nonempty (fun j _ => hnn j) (fun j _ => hterm j) ?_
    exact Finset.univ_nonempty_iff.mpr ⟨⟨0, hk⟩⟩
  simpa using hprod

/-! ## Section 4 (`G4`): Composite Quantized Specialist-Slot + Folded-Bulk Margin Preservation -/

/-- **Composite Quantized-Slot + Folded-Bulk + Rank-Truncation Error Bound (`G4a`):**
Decomposes any quantized hybrid layer approximation (`quantSlots + lowRankBulk`) against the exact
`k`-neuron sum `∑ f i` into three additive budgets: specialist-slot quantization error `δ_slot`,
bulk nonlinear residual `∑_{i ∉ S_act} |eta i|`, and bulk low-rank truncation error `δ_rank`. -/
theorem hybrid_quantized_slot_and_folded_bulk_error_decomp {k : ℕ}
    (S_act : Finset (Fin k)) (f a eta : Fin k → ℝ)
    (hdecomp : ∀ i, f i = a i + eta i)
    (quantSlots lowRankBulk δ_slot δ_rank : ℝ)
    (hslot : |quantSlots - ∑ i ∈ S_act, f i| ≤ δ_slot)
    (hrank : |lowRankBulk - ∑ i ∈ Finset.univ.filter (fun i => i ∉ S_act), a i| ≤ δ_rank) :
    |(quantSlots + lowRankBulk) - ∑ i : Fin k, f i| ≤
      δ_slot + (∑ i ∈ Finset.univ.filter (fun i => i ∉ S_act), |eta i|) + δ_rank := by
  have hbulk := active_slot_plus_folded_bulk_abs_bound S_act f a eta hdecomp
  have hrew : (quantSlots + lowRankBulk) - ∑ i : Fin k, f i =
      (quantSlots - ∑ i ∈ S_act, f i) +
      (((∑ i ∈ S_act, f i) + (∑ i ∈ Finset.univ.filter (fun i => i ∉ S_act), a i)) - ∑ i : Fin k, f i) +
      (lowRankBulk - ∑ i ∈ Finset.univ.filter (fun i => i ∉ S_act), a i) := by ring
  rw [hrew]
  have h1 := abs_add_le
    ((quantSlots - ∑ i ∈ S_act, f i) +
      (((∑ i ∈ S_act, f i) + (∑ i ∈ Finset.univ.filter (fun i => i ∉ S_act), a i)) - ∑ i : Fin k, f i))
    (lowRankBulk - ∑ i ∈ Finset.univ.filter (fun i => i ∉ S_act), a i)
  have h2 := abs_add_le
    (quantSlots - ∑ i ∈ S_act, f i)
    (((∑ i ∈ S_act, f i) + (∑ i ∈ Finset.univ.filter (fun i => i ∉ S_act), a i)) - ∑ i : Fin k, f i)
  linarith

/-- **End-to-End Quantized Hybrid Layer Decision Preservation (`G4b`):**
Whenever every rival `c ≠ w` has pairwise directional drift bounded by the composite quantized-slot
plus folded-bulk budget `δ_slot c + bulk_nl c + δ_rank c < scoreComp w - scoreComp c`, the
quantized hybrid layer strictly preserves the exact host winner `w` across all `c ≠ w`. -/
theorem hybrid_quantized_layer_preserves_decision
    {C : Type*} (scoreHost scoreComp : C → ℝ) (w : C)
    (δ_slot bulk_nl δ_rank : C → ℝ)
    (herr : ∀ c, c ≠ w →
      |(scoreComp w - scoreComp c) - (scoreHost w - scoreHost c)| ≤ δ_slot c + bulk_nl c + δ_rank c)
    (hguard : ∀ c, c ≠ w → δ_slot c + bulk_nl c + δ_rank c < scoreComp w - scoreComp c) :
    ∀ c, c ≠ w → scoreHost c < scoreHost w :=
  directional_pair_error_certifies_host scoreHost scoreComp w
    (fun c => δ_slot c + bulk_nl c + δ_rank c) herr hguard

end AlgebraicInference.Runtime.HybridBulkFoldingAndDirectionalCertification
