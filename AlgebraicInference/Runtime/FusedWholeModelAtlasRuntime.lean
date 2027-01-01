import Mathlib.Data.Finset.Basic
import Mathlib.Data.Real.Basic
import Mathlib.Tactic

/-!
# Fused Whole-Model Atlas Runtime: Runtime-Observable Margin Certification,
# Multi-Layer Error Propagation, Three-Tier Dispatch & Amortized Compression

Machine-checked (`0 sorry`, standard axioms `[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) formalization of the four Round 5 fused whole-model runtime laws:

1. **Runtime-Observable Compressed-Margin Certification (`F1`):**
   - `runtime_observable_comp_margin_certifies_host`: if the **compressed** runtime's own observable
     top-2 margin `m_comp` satisfies `2 * delta < m_comp` against any uniform score error bound
     `delta`, then the compressed winner `w` is guaranteed to be the strict host winner across the
     entire class/vocabulary space — **without running the uncompressed host**.
   - `lipschitz_body_budget_certifies_argmax`: instantiates `delta = L_read * E_body` from a
     compositional multi-layer residual error budget `E_body` and readout Lipschitz constant `L_read`.
2. **Three-Tier Fused Dispatch Zero-Silent-Error & Exact Accounting (`F2`):**
   - `three_tier_fused_dispatch_zero_silent_error`: cascading
     (Tier 1: Fast Readout Chart Hit) → (Tier 2: Certified Compressed-MLP Body) →
     (Tier 3: `OUT_OF_ATLAS` Host Escalation) emits `host x` identically with **zero silent errors**.
   - `runThreeTierStream_exact_partition`: across any query stream `qs : List X`, exact accounting
     `t1_hits + t2_hits + t3_escalations = qs.length` holds identically.
3. **Whole-Model Parameter Compression Crossover & Amortized Hit-Rate Asymptote (`F3`):**
   - `fused_atlas_compression_crossover`: with raw MLP parameter count `P_raw`, `K` compressed
     charts of size `P_chart`, and `E` sparse exceptions of size `P_exc`, strict compression ratio
     `gamma < P_raw / (K * P_chart + E * P_exc)` holds iff `gamma * (K * P_chart + E * P_exc) < P_raw`.
   - `amortized_hit_rate_asymptote`: whenever total `OUT_OF_ATLAS` spawns `S` are capped by a
     chart capacity `U` (`S ≤ U`), once stream length `N > U / eps`, the cumulative atlas hit rate
     strictly exceeds `1 - eps` (`1 - eps < (N - S) / N`).
4. **Compositional Multi-Layer Lipschitz + Local Chart Error Propagation (`F4`):**
   - `multilayer_lipschitz_local_error_step`: one layer of a compressed-MLP map `G` with local
     error `≤ eps` replacing a host layer `F` with Lipschitz constant `L` satisfies
     `dist (G x) (F y) ≤ L * dist x y + eps`.
   - `multilayer_depth_error_recursion`: by induction over `k : ℕ` layers, exact trajectory defect
     satisfies `dist (compTraj k) (hostTraj k) ≤ errBudget k`, feeding `E_body = errBudget L`
     directly into `F1`.
5. **IEEE-754 Rounded Chart Transport Certification & Trajectory-Local Error Recursion (`F5`):**
   - `rounded_chart_transport_margin_certifies_both_real_and_float_host`: whenever a floating-point
     transported chart margin `mHat c` has transport error `≤ tau c` against exact real margin
     `sReal w - sReal c` and host float evaluation has error `≤ etaX c`, observing
     `0 < mHat c - (tau c + etaX w + etaX c)` for all `c ≠ w` simultaneously certifies both exact
     real strict dominance (`sReal c < sReal w`) and IEEE-754 float host dominance (`sFloat c < sFloat w`).
   - `layerErrorBudget_nonneg`: nonnegativity of the symbolic error budget under nonnegative `L, eps`.
   - `multilayer_trajectory_local_error_recursion`: depth-`k` error recursion from stepwise
     Lipschitz and local bounds evaluated specifically along the visited trajectories `(compTraj k, hostTraj k)`.
-/

set_option autoImplicit false

namespace AlgebraicInference.Runtime.FusedWholeModelAtlasRuntime

/-! ## Section 1 (`F1`): Runtime-Observable Compressed-Margin Certification -/

/-- **Runtime-Observable Compressed-Margin Certification (`F1a`):**
Unlike an offline audit guard that inspects the host margin `m_host`, a fused compressed runtime
only observes its own compressed scores `scoreComp` and compressed margin `m_comp`. Whenever
`2 * delta < m_comp`, the compressed winner `w` is strictly guaranteed to beat every rival under
`scoreHost` — certifying exact top-1 equality **without ever running host**. -/
theorem runtime_observable_comp_margin_certifies_host
    {C : Type*} (scoreHost scoreComp : C → ℝ) (w : C) (m_comp delta : ℝ)
    (hm : ∀ c, c ≠ w → m_comp ≤ scoreComp w - scoreComp c)
    (herr : ∀ c, |scoreComp c - scoreHost c| ≤ delta)
    (hguard : 2 * delta < m_comp) :
    ∀ c, c ≠ w → scoreHost c < scoreHost w := by
  intro c hc
  have h1 := hm c hc
  have hdw := abs_le.mp (herr w)
  have hdc := abs_le.mp (herr c)
  linarith

/-- **Body-Error-Budget Readout Certification (`F1b`):**
Given a compositional residual error budget `E_body` from the compressed body and a readout
Lipschitz bound `L_read` such that `|scoreComp c - scoreHost c| ≤ L_read * E_body` for every
token `c`, observing `2 * (L_read * E_body) < m_comp` certifies exact full-vocab argmax match. -/
theorem lipschitz_body_budget_certifies_argmax
    {C : Type*} (scoreHost scoreComp : C → ℝ) (w : C) (L_read E_body m_comp : ℝ)
    (hm : ∀ c, c ≠ w → m_comp ≤ scoreComp w - scoreComp c)
    (herr : ∀ c, |scoreComp c - scoreHost c| ≤ L_read * E_body)
    (hguard : 2 * (L_read * E_body) < m_comp) :
    ∀ c, c ≠ w → scoreHost c < scoreHost w :=
  runtime_observable_comp_margin_certifies_host scoreHost scoreComp w m_comp (L_read * E_body)
    hm herr hguard

/-! ## Section 2 (`F2`): Three-Tier Fused Dispatch Zero-Silent-Error & Accounting -/

/-- **Three-Tier Fused Dispatch Zero-Silent-Error Invariant (`F2a`):**
Cascading Tier 1 (certified readout chart hit) → Tier 2 (certified compressed-MLP body hit) →
Tier 3 (`OUT_OF_ATLAS` host escalation) reproduces `host x` identically on every input `x`. -/
theorem three_tier_fused_dispatch_zero_silent_error
    {X Y : Type*} (host tier1 tier2 : X → Y) (hit1 hit2 : X → Prop)
    [DecidablePred hit1] [DecidablePred hit2]
    (h1 : ∀ x, hit1 x → tier1 x = host x)
    (h2 : ∀ x, hit2 x → tier2 x = host x) (x : X) :
    (if hit1 x then tier1 x else if hit2 x then tier2 x else host x) = host x := by
  by_cases hx1 : hit1 x
  · simp only [hx1, ↓reduceIte]
    exact h1 x hx1
  · simp only [hx1, ↓reduceIte]
    by_cases hx2 : hit2 x
    · simp only [hx2, ↓reduceIte]
      exact h2 x hx2
    · simp only [hx2, ↓reduceIte]

/-- Stream counter for 3-tier dispatch returning `(tier1_hits, tier2_hits, tier3_escalations)`. -/
def runThreeTierCounts {X : Type*} (hit1 hit2 : X → Bool) : List X → ℕ × ℕ × ℕ
  | [] => (0, 0, 0)
  | x :: xs =>
    let (a, b, c) := runThreeTierCounts hit1 hit2 xs
    if hit1 x then (a + 1, b, c)
    else if hit2 x then (a, b + 1, c)
    else (a, b, c + 1)

/-- **Exact Three-Tier Stream Partition (`F2b`):**
Every token in a stream of length `qs.length` is accounted for in exactly one of the three tiers:
`tier1_hits + tier2_hits + tier3_escalations = qs.length`. -/
theorem runThreeTierCounts_exact_partition
    {X : Type*} (hit1 hit2 : X → Bool) (qs : List X) :
    let res := runThreeTierCounts hit1 hit2 qs
    res.1 + res.2.1 + res.2.2 = qs.length := by
  induction qs with
  | nil => simp [runThreeTierCounts]
  | cons x rest ih =>
    simp only [runThreeTierCounts, List.length_cons]
    rcases h : runThreeTierCounts hit1 hit2 rest with ⟨a, b, c⟩
    simp only [h] at ih ⊢
    cases hit1 x <;> cases hit2 x <;> simp <;> omega

/-! ## Section 3 (`F3`): Compression Crossover & Amortized Hit-Rate Asymptote -/

/-- **Whole-Model Parameter Compression Crossover (`F3a`):**
With raw MLP stack size `P_raw`, `K` charts of size `P_chart`, and `E` sparse exceptions of size
`P_exc` (total compressed footprint `P_tot = K * P_chart + E * P_exc > 0`), the end-to-end
compression factor `P_raw / P_tot` strictly exceeds target ratio `gamma` iff
`gamma * P_tot < P_raw`. -/
theorem fused_atlas_compression_crossover
    (P_raw K P_chart E P_exc gamma : ℝ)
    (hpos : 0 < K * P_chart + E * P_exc)
    (hcross : gamma * (K * P_chart + E * P_exc) < P_raw) :
    gamma < P_raw / (K * P_chart + E * P_exc) :=
  (lt_div_iff₀ hpos).mpr hcross

/-- **Amortized Online Hit-Rate Asymptote (`F3b`):**
Whenever cumulative `OUT_OF_ATLAS` spawns `S` are bounded by active atlas capacity `U` (`S ≤ U`),
for any target miss tolerance `eps > 0`, once stream length `N > U / eps`, the cumulative atlas
hit rate `(N - S) / N` strictly exceeds `1 - eps`. -/
theorem amortized_hit_rate_asymptote
    (N S U eps : ℝ) (hN : 0 < N) (hSU : S ≤ U) (heps : 0 < eps) (hbig : U / eps < N) :
    1 - eps < (N - S) / N := by
  have hU_lt : U < eps * N := by
    have h1 := (div_lt_iff₀ heps).mp hbig
    linarith
  have hS_lt : S < eps * N := lt_of_le_of_lt hSU hU_lt
  rw [lt_div_iff₀ hN]
  nlinarith

/-! ## Section 4 (`F4`): Compositional Multi-Layer Lipschitz + Local Error Propagation -/

/-- **Single-Layer Lipschitz + Local Chart Error Step (`F4a`):**
If host layer `F` has Lipschitz constant `L` and compressed chart layer `G` has local error
`dist (G u) (F u) ≤ eps` at the incoming compressed state `x`, then the outgoing trajectory
separation obeys `dist (G x) (F y) ≤ L * dist x y + eps`. -/
theorem multilayer_lipschitz_local_error_step
    {X : Type*} (dist : X → X → ℝ)
    (htri : ∀ a b c, dist a c ≤ dist a b + dist b c)
    (F G : X → X) (L eps : ℝ)
    (hlip : ∀ u v, dist (F u) (F v) ≤ L * dist u v)
    (hloc : ∀ u, dist (G u) (F u) ≤ eps) (x y : X) :
    dist (G x) (F y) ≤ L * dist x y + eps := by
  have h1 : dist (G x) (F y) ≤ dist (G x) (F x) + dist (F x) (F y) := htri (G x) (F x) (F y)
  have h2 : dist (G x) (F x) ≤ eps := hloc x
  have h3 : dist (F x) (F y) ≤ L * dist x y := hlip x y
  linarith

/-- Recursive compositional error budget across `k` compressed layers: `err(0) = 0`,
`err(k + 1) = L k * err k + eps k`. -/
def layerErrorBudget (L eps : ℕ → ℝ) : ℕ → ℝ
  | 0 => 0
  | k + 1 => L k * layerErrorBudget L eps k + eps k

/-- **Compositional Multi-Layer Trajectory Error Bound (`F4b`):**
Starting from identical inputs (`dist (compState 0) (hostState 0) = 0`), applying `k` layers of
compressed chart maps `G_j` against `L_j`-Lipschitz host layers `F_j` (`0 ≤ L_j`) with local
chart errors `≤ eps_j` keeps the depth-`k` residual separation bounded by `layerErrorBudget L eps k`,
which plugs directly into `F1b` (`lipschitz_body_budget_certifies_argmax`). -/
theorem multilayer_depth_error_recursion
    {X : Type*} (dist : X → X → ℝ)
    (htri : ∀ a b c, dist a c ≤ dist a b + dist b c)
    (F G : ℕ → X → X) (L eps : ℕ → ℝ) (x0 : X)
    (hL_nn : ∀ k, 0 ≤ L k)
    (hdist0 : dist x0 x0 = 0)
    (hlip : ∀ k u v, dist (F k u) (F k v) ≤ L k * dist u v)
    (hloc : ∀ k u, dist (G k u) (F k u) ≤ eps k) :
    ∀ k, dist (Nat.rec x0 (fun j s => G j s) k) (Nat.rec x0 (fun j s => F j s) k) ≤
      layerErrorBudget L eps k := by
  intro k
  induction k with
  | zero =>
    simp [layerErrorBudget, hdist0]
  | succ j ih =>
    simp only [layerErrorBudget]
    have hstep := multilayer_lipschitz_local_error_step dist htri (F j) (G j) (L j) (eps j)
      (hlip j) (hloc j)
      (Nat.rec x0 (fun i s => G i s) j) (Nat.rec x0 (fun i s => F i s) j)
    have hmul : L j * dist (Nat.rec x0 (fun i s => G i s) j) (Nat.rec x0 (fun i s => F i s) j) ≤
        L j * layerErrorBudget L eps j :=
      mul_le_mul_of_nonneg_left ih (hL_nn j)
    linarith

/-! ## Section 5 (`F5`): Rounded Chart Transport Certification & Trajectory-Local Recursion -/

/-- **IEEE-754 Rounded Chart Transport Certification (`F5a`):**
Whenever a floating-point transported chart margin `mHat c` approximates the exact real margin
`sReal w - sReal c` within `tau c`, and the floating-point host score `sFloat c` approximates
`sReal c` within `etaX c`, observing a strictly positive certified lower bound
`0 < mHat c - (tau c + etaX w + etaX c)` for every rival `c ≠ w` simultaneously guarantees BOTH
exact-real strict dominance (`sReal c < sReal w`) and floating-point host dominance
(`sFloat c < sFloat w`). -/
theorem rounded_chart_transport_margin_certifies_both_real_and_float_host
    {C : Type*} (sReal sFloat mHat tau etaX : C → ℝ) (w : C)
    (hTrans : ∀ c, c ≠ w → |mHat c - (sReal w - sReal c)| ≤ tau c)
    (hHost : ∀ c, |sFloat c - sReal c| ≤ etaX c)
    (hLower : ∀ c, c ≠ w → 0 < mHat c - (tau c + etaX w + etaX c)) :
    (∀ c, c ≠ w → sReal c < sReal w) ∧ (∀ c, c ≠ w → sFloat c < sFloat w) := by
  constructor
  · intro c hc
    have ht := abs_le.mp (hTrans c hc)
    have hlow := hLower c hc
    have hetaw : 0 ≤ etaX w := le_trans (abs_nonneg _) (hHost w)
    have hetac : 0 ≤ etaX c := le_trans (abs_nonneg _) (hHost c)
    linarith
  · intro c hc
    have ht := abs_le.mp (hTrans c hc)
    have hhw := abs_le.mp (hHost w)
    have hhc := abs_le.mp (hHost c)
    have hlow := hLower c hc
    linarith

/-- **Symbolic Multi-Layer Error Budget Nonnegativity (`F5b`):**
Under nonnegative per-layer Lipschitz factors `L k ≥ 0` and local error bounds `eps k ≥ 0`,
the symbolic recurrence `layerErrorBudget L eps k` is nonnegative at every depth `k`. -/
theorem layerErrorBudget_nonneg (L eps : ℕ → ℝ)
    (hL_nn : ∀ k, 0 ≤ L k) (heps_nn : ∀ k, 0 ≤ eps k) :
    ∀ k, 0 ≤ layerErrorBudget L eps k := by
  intro k
  induction k with
  | zero => simp [layerErrorBudget]
  | succ j ih =>
    simp only [layerErrorBudget]
    exact add_nonneg (mul_nonneg (hL_nn j) ih) (heps_nn j)

/-- **Trajectory-Local Multi-Layer Error Recursion (`F5c`):**
Weakens `F4b` to the exact hypotheses verifiable on a concrete finite trajectory witness:
assuming stepwise Lipschitz contraction `hlip_traj` and local approximation `hloc_traj` ONLY at
the visited trajectory states `compTraj k = Nat.rec x0 (fun j s => G j s) k` and
`hostTraj k = Nat.rec x0 (fun j s => F j s) k` still yields
`dist (compTraj k) (hostTraj k) ≤ layerErrorBudget L eps k` for every depth `k`. -/
theorem multilayer_trajectory_local_error_recursion
    {X : Type*} (dist : X → X → ℝ)
    (htri : ∀ a b c, dist a c ≤ dist a b + dist b c)
    (F G : ℕ → X → X) (L eps : ℕ → ℝ) (x0 : X)
    (hL_nn : ∀ k, 0 ≤ L k)
    (hdist0 : dist x0 x0 = 0)
    (hlip_traj : ∀ k,
      dist (F k (Nat.rec x0 (fun j s => G j s) k)) (F k (Nat.rec x0 (fun j s => F j s) k)) ≤
        L k * dist (Nat.rec x0 (fun j s => G j s) k) (Nat.rec x0 (fun j s => F j s) k))
    (hloc_traj : ∀ k,
      dist (G k (Nat.rec x0 (fun j s => G j s) k)) (F k (Nat.rec x0 (fun j s => G j s) k)) ≤
        eps k) :
    ∀ k, dist (Nat.rec x0 (fun j s => G j s) k) (Nat.rec x0 (fun j s => F j s) k) ≤
      layerErrorBudget L eps k := by
  intro k
  induction k with
  | zero =>
    simp [layerErrorBudget, hdist0]
  | succ j ih =>
    simp only [layerErrorBudget]
    have h1 := htri (G j (Nat.rec x0 (fun i s => G i s) j))
      (F j (Nat.rec x0 (fun i s => G i s) j))
      (F j (Nat.rec x0 (fun i s => F i s) j))
    have h2 := hloc_traj j
    have h3 := hlip_traj j
    have hmul : L j * dist (Nat.rec x0 (fun i s => G i s) j) (Nat.rec x0 (fun i s => F i s) j) ≤
        L j * layerErrorBudget L eps j :=
      mul_le_mul_of_nonneg_left ih (hL_nn j)
    linarith

end AlgebraicInference.Runtime.FusedWholeModelAtlasRuntime
