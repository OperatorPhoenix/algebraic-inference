import Mathlib

/-!
# Decision Cell, Boundary Adjacency, and Pullback Core

Pure Mathlib foundation leaf extracted for `AlgebraicInference`.
-/

namespace AlgebraicInference.Foundations.DecisionNerveCore

open scoped BigOperators

noncomputable section

section DecisionNerveCore

variable {X L : Type*} [TopologicalSpace X]

/-- Decision cell `C_y = {x : X | D x = y}` of a classifier `D : X → L`. -/
def DecisionCell (D : X → L) (y : L) : Set X :=
  {x : X | D x = y}

/-- Whether label `y` is actually realized anywhere on `X`. -/
def LabelOccurs (D : X → L) (y : L) : Prop :=
  (DecisionCell D y).Nonempty

/-- Boundary adjacency nerve edge between labels `y₁` and `y₂`: their closed decision cells meet
(`closure C_{y₁} ∩ closure C_{y₂} ≠ ∅`). -/
def BoundaryAdjacent (D : X → L) (y₁ y₂ : L) : Prop :=
  (closure (DecisionCell D y₁) ∩ closure (DecisionCell D y₂)).Nonempty

/-- Intra-cell path-connectedness predicate: `x₁` and `x₂` are joined by a continuous path lying
entirely inside `DecisionCell D y`. -/
def CellJoined (D : X → L) (y : L) (x₁ x₂ : X) : Prop :=
  JoinedIn (DecisionCell D y) x₁ x₂

omit [TopologicalSpace X] in
theorem mem_decisionCell_iff (D : X → L) (y : L) (x : X) :
    x ∈ DecisionCell D y ↔ D x = y :=
  Iff.rfl

omit [TopologicalSpace X] in
theorem decisionCell_disjoint (D : X → L) {y₁ y₂ : L} (hne : y₁ ≠ y₂) :
    Disjoint (DecisionCell D y₁) (DecisionCell D y₂) := by
  rw [Set.disjoint_left]
  intro x h1 h2
  exact hne (h1.symm.trans h2)

omit [TopologicalSpace X] in
theorem decisionCell_iUnion_eq_univ (D : X → L) :
    (⋃ y : L, DecisionCell D y) = Set.univ := by
  ext x
  simp [DecisionCell]

theorem boundaryAdjacent_symm {D : X → L} {y₁ y₂ : L} (h : BoundaryAdjacent D y₁ y₂) :
    BoundaryAdjacent D y₂ y₁ := by
  unfold BoundaryAdjacent at h ⊢
  rwa [Set.inter_comm]

theorem boundaryAdjacent_refl_of_labelOccurs {D : X → L} {y : L} (h : LabelOccurs D y) :
    BoundaryAdjacent D y y := by
  obtain ⟨x, hx⟩ := h
  exact ⟨x, subset_closure hx, subset_closure hx⟩

theorem cellJoined_refl {D : X → L} {y : L} {x : X} (hx : x ∈ DecisionCell D y) :
    CellJoined D y x x :=
  JoinedIn.refl hx

theorem cellJoined_symm {D : X → L} {y : L} {x₁ x₂ : X} (h : CellJoined D y x₁ x₂) :
    CellJoined D y x₂ x₁ :=
  h.symm

theorem cellJoined_trans {D : X → L} {y : L} {x₁ x₂ x₃ : X}
    (h12 : CellJoined D y x₁ x₂) (h23 : CellJoined D y x₂ x₃) :
    CellJoined D y x₁ x₃ :=
  h12.trans h23

theorem isPathConnected_decisionCell_iff (D : X → L) (y : L) :
    IsPathConnected (DecisionCell D y) ↔
      LabelOccurs D y ∧ ∀ x₁ ∈ DecisionCell D y, ∀ x₂ ∈ DecisionCell D y, CellJoined D y x₁ x₂ := by
  constructor
  · rintro ⟨x₀, hx₀, hall⟩
    exact ⟨⟨x₀, hx₀⟩, fun x₁ hx₁ x₂ hx₂ => (hall hx₁).symm.trans (hall hx₂)⟩
  · rintro ⟨⟨x₀, hx₀⟩, hall⟩
    exact ⟨x₀, hx₀, fun x hx => hall x₀ hx₀ x hx⟩

/-- **IVT Certified Separation-Wall Disconnection Theorem:**
If a continuous scalar functional `φ : X → ℝ` strictly separates `x₁` and `x₂` (`φ x₁ < t < φ x₂`)
and the level wall `{x | φ x = t}` contains NO point of `DecisionCell D y`, then `x₁` and `x₂`
CANNOT be joined by any continuous path inside `DecisionCell D y`! -/
theorem separation_wall_disconnection (D : X → L) (y : L) (φ : X → ℝ) (hφ : Continuous φ)
    (t : ℝ) {x₁ x₂ : X} (h1 : φ x₁ < t) (h2 : t < φ x₂)
    (hwall : ∀ x : X, φ x = t → D x ≠ y) :
    ¬ CellJoined D y x₁ x₂ := by
  rintro ⟨γ, hγ⟩
  let g : ℝ → ℝ := fun s => φ (γ (Set.projIcc (0 : ℝ) 1 zero_le_one s))
  have hg_cont : Continuous g := hφ.comp (γ.continuous.comp continuous_projIcc)
  have hg0 : g 0 = φ x₁ := by
    dsimp only [g]
    have hp0 : Set.projIcc (0 : ℝ) 1 zero_le_one 0 = (0 : unitInterval) := by
      ext; simp [Set.projIcc]
    rw [hp0, γ.source]
  have hg1 : g 1 = φ x₂ := by
    dsimp only [g]
    have hp1 : Set.projIcc (0 : ℝ) 1 zero_le_one 1 = (1 : unitInterval) := by
      ext; simp [Set.projIcc]
    rw [hp1, γ.target]
  have ht_mem : t ∈ Set.Icc (g 0) (g 1) := by
    rw [hg0, hg1]
    exact ⟨h1.le, h2.le⟩
  obtain ⟨s, hs, hgs⟩ := intermediate_value_Icc (zero_le_one : (0 : ℝ) ≤ 1) hg_cont.continuousOn ht_mem
  have hmem_cell : γ (Set.projIcc (0 : ℝ) 1 zero_le_one s) ∈ DecisionCell D y :=
    hγ (Set.projIcc (0 : ℝ) 1 zero_le_one s)
  exact hwall (γ (Set.projIcc (0 : ℝ) 1 zero_le_one s)) hgs hmem_cell

end DecisionNerveCore
/-- Pullback of a decision rule `D : Y → Dec` along a map `F : X → Y`. -/
def pullbackDecision {X Y Dec : Type*} (F : X → Y) (D : Y → Dec) : X → Dec :=
  D ∘ F

theorem pullbackDecision_id {X Dec : Type*} (D : X → Dec) :
    pullbackDecision id D = D := rfl

theorem pullbackDecision_comp {X Y Z Dec : Type*} (G : Y → Z) (F : X → Y) (D : Z → Dec) :
    pullbackDecision (G ∘ F) D = pullbackDecision F (pullbackDecision G D) := rfl

end

end AlgebraicInference.Foundations.DecisionNerveCore
