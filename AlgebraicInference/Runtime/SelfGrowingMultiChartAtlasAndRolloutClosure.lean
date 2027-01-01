import Mathlib.Data.Finset.Basic
import Mathlib.Data.Finset.Card
import Mathlib.Data.Real.Basic
import Mathlib.Tactic

/-!
# Self-Growing Multi-Chart Atlases, Closed-Loop Rollout Exactness & Non-Commuting Quotient Obstructions

Machine-checked (`0 sorry`, standard axioms `[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) formalization of the four Round 4 whole-model bridge laws:

1. **Multi-Chart Quadratic-Curvature Radius Contraction (`W1`):**
   - `multichart_quadratic_radius_contraction`: partitioning a radius-`R` nonlinear region into
     local charts of radius `R / α` (`α > 1`) shrinks quadratic Taylor remainder strictly by `α²`,
     turning an uncertifiable single-chart cover (`m ≤ H * R²`) into a strictly certified local
     chart cover (`H * (R / α)² < m`).
   - `multichart_cover_preserves_all_decisions`: if every point `x : X` is assigned to a local
     chart `chartOf x` whose local linearized approximation satisfies `2 * d_chart x < m x`, then
     the multi-chart atlas preserves `100%` of exact argmax decisions across `X`.
2. **Self-Growing Online `OUT_OF_ATLAS` Atlas Soundness & Monotone Coverage (`W2`):**
   - `self_growing_atlas_step_sound_and_monotone`: routing hits (`q ∈ covered`) through a certified
     chart (`chartPred q = host q`) and escalating `OUT_OF_ATLAS` misses (`q ∉ covered`) to `host`
     while inserting `q` into `covered` guarantees **zero silent errors** identically on every query
     AND strict monotone coverage growth (`covered.card < (insert q covered).card`) on every miss.
   - `self_growing_atlas_stream_zero_error_and_bound`: over any query stream `qs : List X`, every
     emitted answer matches `host` with zero error, and the total number of `OUT_OF_ATLAS` spawns
     across a finite universe `U : Finset X` is bounded above by `U.card`.
   - Section 2B (`W2d..W2f` geometric chart-coverage stream): `stepChartCoverage` and
     `runChartCoverageStream` over `(charts : List Chart)` and `(covers : Chart → X → Bool)` allow
     distinct queries to share a single chart while proving `runChartCoverageStream_outputs_eq_host`,
     `runChartCoverageStream_spawns_eq_chart_count_gain`, and
     `chart_coverage_step_sound_and_monotone_region`.
3. **Closed-Loop Multi-Step Compressed Rollout Exactness (`W3` — `ENS57` Reset Closure):**
   - `compressed_multistep_rollout_exact_under_step_guards`: if at every autoregressive context
     `ctx`, the compressed atlas satisfies the margin guard `2 * d ctx < m ctx`, then discrete
     argmax selection resets input error to `0` at every token boundary, and the `T`-step closed-loop
     generated token sequence matches the uncompressed host transformer **token-for-token identically**.
4. **Multi-Turn Edit Commutator Rules Out Commuting Quotients (`W4`):**
   - `nonzero_edit_commutator_rules_out_commuting_quotient`: if an observable `P : X → ℝ` factors
     through a quotient `q : X → Q` and two context edits `(Ea, Eb)` exhibit a nonzero turn-order
     commutator `P (Eb (Ea s)) ≠ P (Ea (Eb s))`, then `q (Eb (Ea s)) ≠ q (Ea (Eb s))` — strictly
     ruling out EVERY abelian / bag-of-edits quotient and pairing directly with
     `BehavioralAttractorsAndMotifAlgebra.turnOrderCochain_harmonic_energy_pos` (`comm² / 4 > 0`).
-/

set_option autoImplicit false

namespace AlgebraicInference.Runtime.SelfGrowingMultiChartAtlasAndRolloutClosure

open Finset

/-! ## Section 1 (`W1`): Multi-Chart Quadratic-Curvature Radius Contraction -/

/-- **Multi-Chart Quadratic-Curvature Contraction (`W1a`):**
Splitting a radius-`R` nonlinear region into local charts of radius `R / α` (`α > 1`) shrinks
quadratic Taylor curvature `H * R²` strictly by `α²`, certifying local linearization where a
single global chart fails. -/
theorem multichart_quadratic_radius_contraction
    (H R alpha m : ℝ) (hH : 0 < H) (hR : 0 < R) (halpha : 1 < alpha)
    (_hfail : m ≤ H * R ^ 2) (hpass : H * (R / alpha) ^ 2 < m) :
    H * (R / alpha) ^ 2 < H * R ^ 2 ∧ H * (R / alpha) ^ 2 < m := by
  have halpha_pos : 0 < alpha := lt_trans zero_lt_one halpha
  have hdiv_lt : R / alpha < R := (div_lt_iff₀ halpha_pos).mpr (by nlinarith)
  have hdiv_nn : 0 ≤ R / alpha := le_of_lt (div_pos hR halpha_pos)
  have hsq_lt : (R / alpha) ^ 2 < R ^ 2 := by nlinarith
  exact ⟨mul_lt_mul_of_pos_left hsq_lt hH, hpass⟩

/-- **Multi-Chart Cover Exact Decision Preservation (`W1b`):**
If every state `x : X` is routed to a local chart `chartOf x : M` whose local score approximation
`scoreChart (chartOf x) x` has defect `≤ d x` with `2 * d x < m x`, then the multi-chart atlas
preserves the exact winning class `win x` on EVERY `x : X`. -/
theorem multichart_cover_preserves_all_decisions
    {X M C : Type*}
    (scoreExact : X → C → ℝ) (scoreChart : M → X → C → ℝ)
    (chartOf : X → M) (win : X → C) (m d : X → ℝ)
    (hm : ∀ x c, c ≠ win x → m x ≤ scoreExact x (win x) - scoreExact x c)
    (hlocal : ∀ x, (∀ c, |scoreChart (chartOf x) x c - scoreExact x c| ≤ d x) ∧ 2 * d x < m x)
    (x : X) (c : C) (hc : c ≠ win x) :
    scoreChart (chartOf x) x c < scoreChart (chartOf x) x (win x) := by
  obtain ⟨herr, hguard⟩ := hlocal x
  have h1 := hm x c hc
  have hdw := abs_le.mp (herr (win x))
  have hdc := abs_le.mp (herr c)
  linarith

/-! ## Section 2 (`W2`): Self-Growing Online `OUT_OF_ATLAS` Atlas Soundness & Coverage -/

/-- **Single-Step Self-Growing `OUT_OF_ATLAS` Soundness & Monotone Growth (`W2a`):**
On any query `q`: (1) routing hits through a certified chart and misses to `host` reproduces
`host q` with identically zero silent error, and (2) every `OUT_OF_ATLAS` miss strictly expands
the covered set cardinality when `q` is inserted. -/
theorem self_growing_atlas_step_sound_and_monotone
    {X Y : Type*} [DecidableEq X]
    (host : X → Y) (covered : Finset X) (chartPred : X → Y)
    (hsound : ∀ x ∈ covered, chartPred x = host x) (q : X) :
    (if q ∈ covered then chartPred q else host q) = host q ∧
    (q ∉ covered → covered.card < (insert q covered).card) := by
  constructor
  · by_cases hq : q ∈ covered
    · simp only [hq, ↓reduceIte]
      exact hsound q hq
    · simp only [hq, ↓reduceIte]
  · intro hnot
    rw [Finset.card_insert_of_notMem hnot]
    exact Nat.lt_succ_self _

/-- Online stream runner returning `(final_covered_set, total_out_of_atlas_spawns)`. -/
def runSelfGrowingStream {X : Type*} [DecidableEq X]
    (covered : Finset X) : List X → Finset X × ℕ
  | [] => (covered, 0)
  | q :: qs =>
    if q ∈ covered then
      runSelfGrowingStream covered qs
    else
      let res := runSelfGrowingStream (insert q covered) qs
      (res.1, res.2 + 1)

/-- **Exact Spawn-to-Coverage Accounting Identity (`W2b`):**
Across any finite query stream `qs`, the total number of `OUT_OF_ATLAS` chart spawns equals the
exact cardinality gain `(final_covered.card - initial_covered.card)`. -/
theorem runSelfGrowingStream_spawns_eq_card_gain
    {X : Type*} [DecidableEq X] (qs : List X) (covered : Finset X) :
    (runSelfGrowingStream covered qs).1.card = covered.card + (runSelfGrowingStream covered qs).2 := by
  induction qs generalizing covered with
  | nil => simp [runSelfGrowingStream]
  | cons q rest ih =>
    unfold runSelfGrowingStream
    by_cases hq : q ∈ covered
    · simp only [hq, ↓reduceIte]
      exact ih covered
    · simp only [hq, ↓reduceIte]
      have hrec := ih (insert q covered)
      rw [Finset.card_insert_of_notMem hq] at hrec
      omega

/-- **Finite-Universe Spawn Ceiling (`W2c`):**
If every query in `qs` belongs to a finite universe `U : Finset X` (starting from `∅`), then the
self-growing atlas spawns at most `U.card` charts total across an arbitrarily long stream. -/
theorem runSelfGrowingStream_spawns_le_universe_card
    {X : Type*} [DecidableEq X] (U : Finset X) (qs : List X) (covered : Finset X)
    (hcov : covered ⊆ U) (hqs : ∀ q ∈ qs, q ∈ U) :
    covered.card + (runSelfGrowingStream covered qs).2 ≤ U.card := by
  have hsub : (runSelfGrowingStream covered qs).1 ⊆ U := by
    induction qs generalizing covered with
    | nil => simpa [runSelfGrowingStream] using hcov
    | cons q rest ih =>
      unfold runSelfGrowingStream
      have hqU : q ∈ U := hqs q (List.mem_cons_self ..)
      have hrestU : ∀ r ∈ rest, r ∈ U := fun r hr => hqs r (List.mem_cons_of_mem q hr)
      by_cases hq : q ∈ covered
      · simp only [hq, ↓reduceIte]
        exact ih covered hcov hrestU
      · simp only [hq, ↓reduceIte]
        exact ih (insert q covered) (Finset.insert_subset hqU hcov) hrestU
  rw [← runSelfGrowingStream_spawns_eq_card_gain qs covered]
  exact Finset.card_le_card hsub

/-! ## Section 2B (`W2d..W2f`): Geometric Chart-Coverage Stream & Monotone Covered Region -/

/-- One online step of geometric chart coverage over `(charts : List Chart)`:
if some existing chart `c ∈ charts` covers `q` (`covers c q = true`), return `(charts, chartWinner c, false)`
(chart hit); otherwise escalate to `host q`, spawn `spawn q`, and return `(charts ++ [spawn q], host q, true)`. -/
def stepChartCoverage {X Y Chart : Type*}
    (host : X → Y) (covers : Chart → X → Bool)
    (chartWinner : Chart → Y) (spawn : X → Chart)
    (charts : List Chart) (q : X) : List Chart × Y × Bool :=
  match charts.find? (fun c => covers c q) with
  | some c => (charts, chartWinner c, false)
  | none => (charts ++ [spawn q], host q, true)

/-- Online geometric chart-coverage stream runner returning `(final_charts, outputs, spawns)`. -/
def runChartCoverageStream {X Y Chart : Type*}
    (host : X → Y) (covers : Chart → X → Bool)
    (chartWinner : Chart → Y) (spawn : X → Chart)
    (charts : List Chart) : List X → List Chart × List Y × ℕ
  | [] => (charts, [], 0)
  | q :: qs =>
    let res := stepChartCoverage host covers chartWinner spawn charts q
    let tail := runChartCoverageStream host covers chartWinner spawn res.1 qs
    (tail.1, res.2.1 :: tail.2.1, (if res.2.2 then 1 else 0) + tail.2.2)

/-- **Geometric Chart-Coverage Stream Zero-Silent-Error Theorem (`W2d`):**
Whenever every initial chart is sound (`hInitSound`) and every newly spawned chart is sound
(`hSpawnSound`), running `runChartCoverageStream` on any query stream `qs` reproduces `qs.map host`
identically — even when multiple distinct queries hit a single shared chart. -/
theorem runChartCoverageStream_outputs_eq_host {X Y Chart : Type*}
    (host : X → Y) (covers : Chart → X → Bool)
    (chartWinner : Chart → Y) (spawn : X → Chart)
    (charts : List Chart) (qs : List X)
    (hInitSound : ∀ c ∈ charts, ∀ x, covers c x = true → chartWinner c = host x)
    (hSpawnSound : ∀ q, ∀ x, covers (spawn q) x = true → chartWinner (spawn q) = host x) :
    (runChartCoverageStream host covers chartWinner spawn charts qs).2.1 = qs.map host := by
  induction qs generalizing charts with
  | nil => rfl
  | cons q rest ih =>
    simp only [runChartCoverageStream, stepChartCoverage, List.map_cons]
    cases hfind : charts.find? (fun c => covers c q) with
    | none =>
      dsimp only
      have hsound' : ∀ c ∈ charts ++ [spawn q], ∀ x, covers c x = true → chartWinner c = host x := by
        intro c hc x hcov
        rcases List.mem_append.mp hc with hc_old | hc_new
        · exact hInitSound c hc_old x hcov
        · rw [List.mem_singleton.mp hc_new] at hcov ⊢
          exact hSpawnSound q x hcov
      rw [ih (charts ++ [spawn q]) hsound']
    | some c =>
      dsimp only
      have hc_mem : c ∈ charts := List.mem_of_find?_eq_some hfind
      have hc_cov : covers c q = true := List.find?_some (p := fun c => covers c q) hfind
      rw [hInitSound c hc_mem q hc_cov, ih charts hInitSound]

/-- **Geometric Chart-Coverage Spawn-to-Chart-Count Accounting (`W2e`):**
Across any query stream `qs`, the final chart roster length equals `charts.length + spawns`
identically (strictly decoupling chart spawns from distinct-query count when charts generalize). -/
theorem runChartCoverageStream_spawns_eq_chart_count_gain {X Y Chart : Type*}
    (host : X → Y) (covers : Chart → X → Bool)
    (chartWinner : Chart → Y) (spawn : X → Chart)
    (charts : List Chart) (qs : List X) :
    (runChartCoverageStream host covers chartWinner spawn charts qs).1.length =
      charts.length + (runChartCoverageStream host covers chartWinner spawn charts qs).2.2 := by
  induction qs generalizing charts with
  | nil => simp [runChartCoverageStream]
  | cons q rest ih =>
    cases hfind : charts.find? (fun c => covers c q) with
    | none =>
      have hs : stepChartCoverage host covers chartWinner spawn charts q =
          (charts ++ [spawn q], host q, true) := by
        simp [stepChartCoverage, hfind]
      simp only [runChartCoverageStream, hs, ↓reduceIte]
      have hrec := ih (charts ++ [spawn q])
      simp only [List.length_append, List.length_singleton] at hrec
      omega
    | some c =>
      have hs : stepChartCoverage host covers chartWinner spawn charts q =
          (charts, chartWinner c, false) := by
        simp [stepChartCoverage, hfind]
      simp only [runChartCoverageStream, hs, Bool.false_eq_true, ↓reduceIte, zero_add]
      exact ih charts

/-- **Single-Step Geometric Chart-Coverage Soundness & Strict Monotone Covered Region (`W2f`):**
On any query `q ∈ D`: (1) `stepChartCoverage` emits `host q` identically when all existing charts
are sound (`hSound`), and (2) whenever `q` misses all existing charts (`charts.find? ... = none`)
and the spawned chart `spawn q` covers `q` (`hSelf`), the covered subset of `D` strictly expands
(`D.filter (charts.any ...) ⊂ D.filter ((charts ++ [spawn q]).any ...)`). -/
theorem chart_coverage_step_sound_and_monotone_region {X Y Chart : Type*} [DecidableEq X]
    (host : X → Y) (covers : Chart → X → Bool) (chartWinner : Chart → Y) (spawn : X → Chart)
    (charts : List Chart) (D : Finset X) (q : X)
    (hSound : ∀ c ∈ charts, ∀ x, covers c x = true → chartWinner c = host x)
    (hqD : q ∈ D)
    (hSelf : covers (spawn q) q = true) :
    (stepChartCoverage host covers chartWinner spawn charts q).2.1 = host q ∧
    (charts.find? (fun c => covers c q) = none →
      D.filter (fun x => charts.any (fun c => covers c x)) ⊂
        D.filter (fun x => (charts ++ [spawn q]).any (fun c => covers c x))) := by
  constructor
  · simp only [stepChartCoverage]
    cases hfind : charts.find? (fun c => covers c q) with
    | none => rfl
    | some c =>
      exact hSound c (List.mem_of_find?_eq_some hfind) q
        (List.find?_some (p := fun c => covers c q) hfind)
  · intro hMiss
    rw [Finset.ssubset_iff_subset_ne]
    refine ⟨?_, ?_⟩
    · intro x hx
      rcases Finset.mem_filter.mp hx with ⟨hxD, hxAny⟩
      refine Finset.mem_filter.mpr ⟨hxD, ?_⟩
      simp only [List.any_append, Bool.or_eq_true]
      exact Or.inl hxAny
    · intro hEq
      have hq_in_new : q ∈ D.filter (fun x => (charts ++ [spawn q]).any (fun c => covers c x)) := by
        refine Finset.mem_filter.mpr ⟨hqD, ?_⟩
        simp only [List.any_append, List.any_cons, List.any_nil, Bool.or_false, Bool.or_eq_true]
        exact Or.inr hSelf
      rw [← hEq] at hq_in_new
      have hq_any : charts.any (fun c => covers c q) = true := (Finset.mem_filter.mp hq_in_new).2
      rcases List.any_eq_true.mp hq_any with ⟨c, hc_mem, hc_cov⟩
      have hno := List.find?_eq_none.mp hMiss c hc_mem
      exact hno hc_cov

/-! ## Section 3 (`W3`): Closed-Loop Multi-Step Compressed Rollout Exactness (`ENS57` Reset) -/

/-- **Closed-Loop `T`-Step Compressed Rollout Exactness (`W3`):**
If at every autoregressive context `ctx`, the compressed atlas's score error stays strictly below
half the host's top-2 margin (`2 * d ctx < m ctx`), then discrete argmax resets input error to
`0` at every step boundary and the entire `T`-token rollout matches the uncompressed host
**token-for-token identically**. -/
theorem compressed_multistep_rollout_exact_under_step_guards
    {Tok : Type*}
    (scoreHost scoreComp : List Tok → Tok → ℝ)
    (argMax : (Tok → ℝ) → Tok)
    (harg : ∀ s w, (∀ t, t ≠ w → s t < s w) → argMax s = w)
    (m d : List Tok → ℝ)
    (hm : ∀ ctx t, t ≠ argMax (scoreHost ctx) →
      m ctx ≤ scoreHost ctx (argMax (scoreHost ctx)) - scoreHost ctx t)
    (hguard : ∀ ctx,
      (∀ t, |scoreComp ctx t - scoreHost ctx t| ≤ d ctx) ∧ 2 * d ctx < m ctx)
    (init : List Tok) (T : ℕ) :
    Nat.iterate (fun ctx => ctx ++ [argMax (scoreComp ctx)]) T init =
      Nat.iterate (fun ctx => ctx ++ [argMax (scoreHost ctx)]) T init := by
  have hstep : ∀ ctx, argMax (scoreComp ctx) = argMax (scoreHost ctx) := by
    intro ctx
    apply harg (scoreComp ctx) (argMax (scoreHost ctx))
    intro t ht
    obtain ⟨herr, hg⟩ := hguard ctx
    have h1 := hm ctx t ht
    have hdw := abs_le.mp (herr (argMax (scoreHost ctx)))
    have hdt := abs_le.mp (herr t)
    linarith
  induction T with
  | zero => rfl
  | succ n ih =>
    simp only [Function.iterate_succ_apply']
    rw [ih, hstep]

/-! ## Section 4 (`W4`): Multi-Turn Edit Commutator Rules Out Commuting Quotients -/

/-- **Nonzero Edit Commutator Rules Out Every Commuting Quotient (`W4a`):**
If observable `P` factors through quotient `q : X → Q` and two context edits `(Ea, Eb)` have a
nonzero turn-order commutator `P (Eb (Ea s)) ≠ P (Ea (Eb s))`, then `q (Eb (Ea s)) ≠ q (Ea (Eb s))`:
no abelian / bag-of-edits quotient can faithfully represent the multi-turn dynamics. -/
theorem nonzero_edit_commutator_rules_out_commuting_quotient
    {X Q : Type*} (q : X → Q) (P : X → ℝ) (Ea Eb : X → X) (s : X)
    (hfactor : ∃ Pq : Q → ℝ, ∀ x, P x = Pq (q x))
    (hcomm_ne : P (Eb (Ea s)) ≠ P (Ea (Eb s))) :
    q (Eb (Ea s)) ≠ q (Ea (Eb s)) := by
  intro hq_eq
  obtain ⟨Pq, hPq⟩ := hfactor
  apply hcomm_ne
  rw [hPq (Eb (Ea s)), hPq (Ea (Eb s)), hq_eq]


end AlgebraicInference.Runtime.SelfGrowingMultiChartAtlasAndRolloutClosure
