import SeededWeights

/-!
# Set bound (LaTeX label `thm:set`, the proposition "bit budget" of the paper)

Only the independence of the columns is used. The candidates within a column may depend on each
other: the table of column `j` has any law `τ j` for which every single candidate has law `P j`.
-/

open MeasureTheory Set InformationTheory
open scoped ENNReal

namespace SeededWeights

universe u

variable {W : Type u} [MeasurableSpace W] {n M : ℕ}

/-- The weights of the columns in `A`. -/
def restr (A : Finset (Fin n)) (w : Fin n → W) : A → W := fun j => w j

lemma measurable_restr (A : Finset (Fin n)) : Measurable (restr (W := W) A) :=
  Measurable.of_eval fun _ => measurable_pi_apply _

/-- `P_A`, the product of the laws of the columns in `A`. -/
noncomputable def prodLaw (P : Fin n → Measure W) (A : Finset (Fin n)) : Measure (A → W) :=
  Measure.pi fun j : A => P j

instance (P : Fin n → Measure W) [∀ j, IsProbabilityMeasure (P j)] (A : Finset (Fin n)) :
    IsProbabilityMeasure (prodLaw P A) := by unfold prodLaw; infer_instance

/-- A fixed combination of candidates in the columns `A` has law `P_A`. -/
lemma fixed_combination (P : Fin n → Measure W) [∀ j, IsProbabilityMeasure (P j)]
    (τ : Fin n → Measure (Fin M → W)) [∀ j, IsProbabilityMeasure (τ j)]
    (hτ : ∀ j m, (τ j).map (fun c => c m) = P j) (A : Finset (Fin n)) (y : A → Fin M) :
    (Measure.pi τ).map (fun C (j : A) => C j (y j)) = prodLaw P A := by
  have hm : Measurable fun (C : Fin n → Fin M → W) (j : A) => C j (y j) :=
    Measurable.of_eval fun j => (measurable_pi_apply (y j)).comp (measurable_pi_apply (j : Fin n))
  refine (Measure.pi_eq fun s hs => ?_).symm
  rw [Measure.map_apply hm (MeasurableSet.univ_pi hs)]
  have : (fun (C : Fin n → Fin M → W) (j : A) => C j (y j)) ⁻¹' univ.pi s
      = univ.pi fun j => if hj : j ∈ A then (fun c : Fin M → W => c (y ⟨j, hj⟩)) ⁻¹' s ⟨j, hj⟩
          else univ := by
    ext C
    simp only [mem_preimage, mem_pi, mem_univ, true_implies]
    constructor
    · intro H j
      by_cases hj : j ∈ A
      · simpa [hj] using H ⟨j, hj⟩
      · simp [hj]
    · intro H j; simpa using H j
  rw [this, Measure.pi_pi, ← Finset.prod_subset (Finset.subset_univ A), ← Finset.prod_coe_sort]
  · refine Finset.prod_congr rfl fun j _ => ?_
    simp only [Finset.coe_mem, dite_true, Subtype.coe_eta]
    rw [← hτ j (y j), Measure.map_apply (measurable_pi_apply _) (hs j)]
  · intro j _ hj; simp [hj]

section Rule

variable {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
  {T : Ω → Fin n → Fin M → W} {κ : Ω → Fin n → Fin M}

/-- `Q`, the law of the weights selected by the rule `κ`. -/
noncomputable def selectedLaw (T : Ω → Fin n → Fin M → W) (κ : Ω → Fin n → Fin M) :
    Measure (Fin n → W) := μ.map fun ω => select (T ω) (κ ω)

lemma measurable_selected (hT : Measurable T) (hκ : Measurable κ) :
    Measurable fun ω => select (T ω) (κ ω) := by
  refine Measurable.of_eval fun j => ?_
  have h1 : Measurable fun p : (Fin M → W) × Fin M => p.1 p.2 :=
    measurable_from_prod_countable_left fun m => measurable_pi_apply m
  exact h1.comp (((measurable_pi_apply j).comp hT).prodMk ((measurable_pi_apply j).comp hκ))

omit [IsProbabilityMeasure μ] in
/-- **Set bound (`thm:set`), first claim**: `Q_A ≤ M^|A| P_A`, that is `dQ_A/dP_A ≤ M^|A|`. -/
theorem set_bound_measure (P : Fin n → Measure W) [∀ j, IsProbabilityMeasure (P j)]
    (τ : Fin n → Measure (Fin M → W)) [∀ j, IsProbabilityMeasure (τ j)]
    (hτ : ∀ j m, (τ j).map (fun c => c m) = P j)
    (hT : MeasurePreserving T μ (Measure.pi τ)) (hκ : Measurable κ) (A : Finset (Fin n)) :
    (selectedLaw μ T κ).map (restr A) ≤ ((M : ℝ≥0∞) ^ A.card) • prodLaw P A := by
  have hs := measurable_selected hT.measurable hκ
  refine Measure.le_iff.2 fun B hB => ?_
  rw [selectedLaw, Measure.map_map (measurable_restr A) hs,
    Measure.map_apply ((measurable_restr A).comp hs) hB]
  have hm : ∀ y : A → Fin M, Measurable fun (C : Fin n → Fin M → W) (j : A) => C j (y j) :=
    fun y => Measurable.of_eval fun j =>
      (measurable_pi_apply (y j)).comp (measurable_pi_apply (j : Fin n))
  calc μ ((restr A ∘ fun ω => select (T ω) (κ ω)) ⁻¹' B)
      ≤ μ (⋃ y : A → Fin M, {ω | (fun j : A => T ω j (y j)) ∈ B}) :=
        measure_mono fun ω hω => mem_iUnion.2 ⟨fun j => κ ω j, hω⟩
    _ ≤ ∑ y : A → Fin M, μ {ω | (fun j : A => T ω j (y j)) ∈ B} := measure_iUnion_fintype_le _ _
    _ = ∑ _y : A → Fin M, prodLaw P A B := by
        refine Finset.sum_congr rfl fun y _ => ?_
        rw [← fixed_combination P τ hτ A y, Measure.map_apply (hm y) hB,
          ← hT.measure_preimage (hm y hB).nullMeasurableSet]
        rfl
    _ = _ := by simp

end Rule

/-- A density bounded by `c` bounds the divergence by `log c`. -/
lemma klDiv_le_log {α : Type*} [MeasurableSpace α] (Q P : Measure α) [IsProbabilityMeasure Q]
    [IsProbabilityMeasure P] {c : ℕ} (h : Q ≤ (c : ℝ≥0∞) • P) :
    klDiv Q P ≤ ENNReal.ofReal (Real.log c) := by
  have hac : Q ≪ P := Measure.absolutelyContinuous_of_le_smul h
  have hr : ∀ᵐ a ∂P, Q.rnDeriv P a ≤ c := by
    refine ae_le_of_forall_setLIntegral_le_of_sigmaFinite (Q.measurable_rnDeriv P) fun s hs _ => ?_
    calc _ ≤ Q s := Measure.setLIntegral_rnDeriv_le s
      _ ≤ _ := by simpa using h s
  have hint : Integrable (fun a => (Q.rnDeriv P a).toReal) P := Measure.integrable_toReal_rnDeriv
  have hle : ∀ᵐ a ∂P, klFun (Q.rnDeriv P a).toReal
      ≤ (Q.rnDeriv P a).toReal * Real.log c + 1 - (Q.rnDeriv P a).toReal := by
    filter_upwards [hr] with a ha
    have ha' : (Q.rnDeriv P a).toReal ≤ c := by
      simpa using ENNReal.toReal_mono (ENNReal.natCast_ne_top c) ha
    rw [klFun]
    rcases (ENNReal.toReal_nonneg (a := Q.rnDeriv P a)).eq_or_lt with h0 | h0
    · simp [← h0]
    · gcongr
  rw [klDiv_eq_lintegral_klFun_of_ac hac]
  calc _ ≤ ∫⁻ a, ENNReal.ofReal ((Q.rnDeriv P a).toReal * Real.log c + 1
            - (Q.rnDeriv P a).toReal) ∂P :=
        lintegral_mono_ae (hle.mono fun a ha => ENNReal.ofReal_le_ofReal ha)
    _ = ENNReal.ofReal (∫ a, ((Q.rnDeriv P a).toReal * Real.log c + 1
            - (Q.rnDeriv P a).toReal) ∂P) := by
        rw [ofReal_integral_eq_lintegral_ofReal]
        · exact ((hint.mul_const _).add (integrable_const 1)).sub hint
        · exact hle.mono fun a ha => (klFun_nonneg ENNReal.toReal_nonneg).trans ha
    _ = ENNReal.ofReal (Real.log c) := by
        have h1 : Integrable (fun a => (Q.rnDeriv P a).toReal * Real.log c + 1) P :=
          (hint.mul_const _).add (integrable_const 1)
        have e1 : ∫ a, ((Q.rnDeriv P a).toReal * Real.log c + 1) ∂P
            = ∫ a, (Q.rnDeriv P a).toReal * Real.log c ∂P + ∫ _, (1 : ℝ) ∂P :=
          integral_add (hint.mul_const _) (integrable_const 1)
        rw [integral_sub h1 hint, e1, integral_mul_const, Measure.integral_toReal_rnDeriv hac]
        simp

/-- The laws allowed in the constrained problem: `KL(Q_A ‖ P_A) ≤ |A| log M` for all `A`. -/
def Feasible (M : ℕ) (P : Fin n → Measure W) (Q : Measure (Fin n → W)) : Prop :=
  IsProbabilityMeasure Q ∧ ∀ A : Finset (Fin n),
    klDiv (Q.map (restr A)) (prodLaw P A) ≤ ENNReal.ofReal (A.card * Real.log M)

/-- `V`, the value of the constrained problem. -/
noncomputable def V (M : ℕ) (P : Fin n → Measure W) (ℓ : (Fin n → W) → ℝ) : ℝ≥0∞ :=
  ⨅ (Q : Measure (Fin n → W)) (_ : Feasible M P Q), ∫⁻ w, ENNReal.ofReal (ℓ w) ∂Q

section Rule

variable {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
  {T : Ω → Fin n → Fin M → W} {κ : Ω → Fin n → Fin M}

/-- **Set bound (`thm:set`), second claim**: the divergences of the selected weights are bounded. -/
theorem set_bound_klDiv (P : Fin n → Measure W) [∀ j, IsProbabilityMeasure (P j)]
    (τ : Fin n → Measure (Fin M → W)) [∀ j, IsProbabilityMeasure (τ j)]
    (hτ : ∀ j m, (τ j).map (fun c => c m) = P j)
    (hT : MeasurePreserving T μ (Measure.pi τ)) (hκ : Measurable κ) :
    Feasible M P (selectedLaw μ T κ) := by
  have : IsProbabilityMeasure (selectedLaw μ T κ) :=
    ⟨by rw [selectedLaw, Measure.map_apply (measurable_selected hT.measurable hκ) .univ]; simp⟩
  refine ⟨this, fun A => ?_⟩
  have : IsProbabilityMeasure ((selectedLaw μ T κ).map (restr A)) :=
    ⟨by rw [Measure.map_apply (measurable_restr A) .univ]; simp⟩
  have h := klDiv_le_log _ (prodLaw P A) (c := M ^ A.card)
    (by simpa using set_bound_measure μ P τ hτ hT hκ A)
  simpa using h

/-- **Set bound (`thm:set`), third claim**: `E ℓ(w) ≥ V` for every selection rule. -/
theorem set_bound (P : Fin n → Measure W) [∀ j, IsProbabilityMeasure (P j)]
    (τ : Fin n → Measure (Fin M → W)) [∀ j, IsProbabilityMeasure (τ j)]
    (hτ : ∀ j m, (τ j).map (fun c => c m) = P j)
    (hT : MeasurePreserving T μ (Measure.pi τ)) (hκ : Measurable κ)
    {ℓ : (Fin n → W) → ℝ} (hℓ : Measurable ℓ) :
    V M P ℓ ≤ ∫⁻ ω, ENNReal.ofReal (ℓ (select (T ω) (κ ω))) ∂μ := by
  refine (iInf₂_le _ (set_bound_klDiv μ P τ hτ hT hκ)).trans (le_of_eq ?_)
  exact lintegral_map hℓ.ennreal_ofReal (measurable_selected hT.measurable hκ)

end Rule

end SeededWeights
