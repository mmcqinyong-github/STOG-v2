import Mathlib

open Real BigOperators Finset

/-- A quadratic majorant for the negative exponential on the nonnegative axis. -/
lemma exp_neg_le_quadratic {x : ℝ} (hx : 0 ≤ x) :
    Real.exp (-x) ≤ 1 - x + x ^ 2 := by
  by_cases h : x ≤ 1
  · have hnorm : ‖(-x : ℝ)‖ ≤ 1 := by
      rw [Real.norm_eq_abs, abs_neg, abs_of_nonneg hx]
      exact h
    have he := Real.norm_exp_sub_one_sub_id_le hnorm
    rw [Real.norm_eq_abs, abs_le] at he
    simp only [norm_neg, Real.norm_eq_abs, abs_of_nonneg hx] at he
    linarith [he.2]
  · have hx1 : 1 < x := lt_of_not_ge h
    have hexp : Real.exp (-x) < (1 : ℝ) / 2 := by
      have hmono : Real.exp (-x) < Real.exp (-1) :=
        Real.exp_strictMono (by linarith)
      have htwo : (2 : ℝ) < Real.exp 1 := by
        have := Real.add_one_lt_exp (by norm_num : (1 : ℝ) ≠ 0)
        norm_num at this ⊢
        linarith
      have hinv : Real.exp (-1) < (1 : ℝ) / 2 := by
        rw [Real.exp_neg]
        exact (inv_lt_iff_one_lt_mul₀ (by positivity)).2 (by linarith)
      exact hmono.trans hinv
    have hquad : (1 : ℝ) / 2 ≤ 1 - x + x ^ 2 := by
      nlinarith [sq_nonneg (x - 1)]
    linarith

section ExponentialWeights

variable {ι : Type*} [Fintype ι] [Nonempty ι]

/-- The normalizing constant in one exponential-weights step. -/
noncomputable def normalizer (p : ι → ℝ) (loss : ι → ℝ) (η : ℝ) : ℝ :=
  ∑ i, p i * Real.exp (-η * loss i)

lemma normalizer_pos {p loss : ι → ℝ} {η : ℝ} (hp : ∀ i, 0 < p i) :
    0 < normalizer p loss η := by
  unfold normalizer
  exact Finset.sum_pos (fun i _ => mul_pos (hp i) (Real.exp_pos _)) Finset.univ_nonempty

/-- One-step potential inequality for losses in [0,1]; η need not be small. -/
lemma one_step_log_bound {p loss : ι → ℝ} {η : ℝ}
    (hp : ∀ i, 0 < p i) (hsum : ∑ i, p i = 1)
    (hloss : ∀ i, 0 ≤ loss i ∧ loss i ≤ 1) (hη : 0 < η) :
    ∑ i, p i * loss i ≤ -(Real.log (normalizer p loss η)) / η + η := by
  have hquad : ∀ i, p i * Real.exp (-η * loss i) ≤
      p i * (1 - η * loss i + (η * loss i) ^ 2) := by
    intro i
    apply mul_le_mul_of_nonneg_left _ (hp i).le
    simpa only [neg_mul] using exp_neg_le_quadratic (mul_nonneg hη.le (hloss i).1)
  have hupper : normalizer p loss η ≤
      1 - η * (∑ i, p i * loss i) + η ^ 2 := by
    unfold normalizer
    calc
      _ ≤ ∑ i, p i * (1 - η * loss i + (η * loss i) ^ 2) :=
        Finset.sum_le_sum (fun i _ => hquad i)
      _ ≤ ∑ i, p i * (1 - η * loss i + η ^ 2) := by
        apply Finset.sum_le_sum
        intro i _
        apply mul_le_mul_of_nonneg_left _ (hp i).le
        have hsquare : (η * loss i) ^ 2 ≤ η ^ 2 := by
          rw [mul_pow]
          have hlsq : loss i ^ 2 ≤ 1 := by
            nlinarith [mul_nonneg (hloss i).1 (sub_nonneg.mpr (hloss i).2)]
          nlinarith [mul_nonneg (sq_nonneg η) (sub_nonneg.mpr hlsq)]
        linarith
      _ = 1 - η * (∑ i, p i * loss i) + η ^ 2 := by
        simp_rw [show ∀ i, p i * (1 - η * loss i + η ^ 2) =
          p i - η * (p i * loss i) + p i * η ^ 2 from fun i => by ring]
        rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum,
          ← Finset.sum_mul, hsum]
        ring
  have hright : 0 < 1 - η * (∑ i, p i * loss i) + η ^ 2 :=
    lt_of_lt_of_le (normalizer_pos hp) hupper
  have hlog : Real.log (normalizer p loss η) ≤
      -η * (∑ i, p i * loss i) + η ^ 2 := by
    calc
      _ ≤ normalizer p loss η - 1 := Real.log_le_sub_one_of_pos (normalizer_pos hp)
      _ ≤ -η * (∑ i, p i * loss i) + η ^ 2 := by linarith
  calc
    _ ≤ (-Real.log (normalizer p loss η) + η ^ 2) / η := (le_div_iff₀ hη).2 (by linarith)
    _ = -(Real.log (normalizer p loss η)) / η + η := by field_simp

/-- Cumulative past loss before forecasting at time t. -/
noncomputable def cumulative (loss : ℕ → ι → ℝ) (t : ℕ) (i : ι) : ℝ :=
  ∑ s ∈ Finset.range t, loss s i

/-- Unnormalized exponential weight at time t. -/
noncomputable def rawWeight (initial : ι → ℝ) (loss : ℕ → ι → ℝ) (η : ℝ)
    (t : ℕ) (i : ι) : ℝ :=
  initial i * Real.exp (-η * cumulative loss t i)

noncomputable def totalWeight (initial : ι → ℝ) (loss : ℕ → ι → ℝ) (η : ℝ)
    (t : ℕ) : ℝ :=
  ∑ i, rawWeight initial loss η t i

noncomputable def posterior (initial : ι → ℝ) (loss : ℕ → ι → ℝ) (η : ℝ)
    (t : ℕ) (i : ι) : ℝ :=
  rawWeight initial loss η t i / totalWeight initial loss η t

omit [Fintype ι] [Nonempty ι] in
lemma rawWeight_pos {initial : ι → ℝ} {loss : ℕ → ι → ℝ} {η : ℝ}
    (hinitial : ∀ i, 0 < initial i) (t : ℕ) (i : ι) :
    0 < rawWeight initial loss η t i :=
  mul_pos (hinitial i) (Real.exp_pos _)

lemma totalWeight_pos {initial : ι → ℝ} {loss : ℕ → ι → ℝ} {η : ℝ}
    (hinitial : ∀ i, 0 < initial i) (t : ℕ) :
    0 < totalWeight initial loss η t := by
  unfold totalWeight
  exact Finset.sum_pos (fun i _ => rawWeight_pos hinitial t i) Finset.univ_nonempty

lemma posterior_pos {initial : ι → ℝ} {loss : ℕ → ι → ℝ} {η : ℝ}
    (hinitial : ∀ i, 0 < initial i) (t : ℕ) (i : ι) :
    0 < posterior initial loss η t i :=
  div_pos (rawWeight_pos hinitial t i) (totalWeight_pos hinitial t)

lemma posterior_sum {initial : ι → ℝ} {loss : ℕ → ι → ℝ} {η : ℝ}
    (hinitial : ∀ i, 0 < initial i) (t : ℕ) :
    ∑ i, posterior initial loss η t i = 1 := by
  unfold posterior
  rw [← Finset.sum_div]
  exact div_self (totalWeight_pos hinitial t).ne'

omit [Fintype ι] [Nonempty ι] in
lemma rawWeight_succ {initial : ι → ℝ} {loss : ℕ → ι → ℝ} {η : ℝ}
    (t : ℕ) (i : ι) :
    rawWeight initial loss η (t + 1) i =
      rawWeight initial loss η t i * Real.exp (-η * loss t i) := by
  unfold rawWeight cumulative
  rw [Finset.sum_range_succ, mul_add, Real.exp_add]
  ring

omit [Nonempty ι] in
lemma normalizer_posterior {initial : ι → ℝ} {loss : ℕ → ι → ℝ} {η : ℝ}
    (t : ℕ) :
    normalizer (posterior initial loss η t) (loss t) η =
      totalWeight initial loss η (t + 1) / totalWeight initial loss η t := by
  unfold normalizer posterior totalWeight
  simp_rw [div_mul_eq_mul_div, ← rawWeight_succ, ← Finset.sum_div]

/-- Static-expert regret bound for prequential exponential weights. -/
theorem exponential_weights_regret {initial : ι → ℝ} {loss : ℕ → ι → ℝ} {η : ℝ}
    (hinitial : ∀ i, 0 < initial i) (hsum : ∑ i, initial i = 1)
    (hloss : ∀ t i, 0 ≤ loss t i ∧ loss t i ≤ 1) (hη : 0 < η)
    (T : ℕ) (j : ι) :
    (∑ t ∈ Finset.range T, ∑ i, posterior initial loss η t i * loss t i) ≤
      cumulative loss T j - Real.log (initial j) / η + T * η := by
  have hstep : ∀ t : ℕ,
      (∑ i, posterior initial loss η t i * loss t i) ≤
        -(Real.log (totalWeight initial loss η (t + 1) /
          totalWeight initial loss η t)) / η + η := by
    intro t
    rw [← normalizer_posterior (initial := initial) (loss := loss) (η := η) t]
    exact one_step_log_bound (posterior_pos hinitial t) (posterior_sum hinitial t)
      (hloss t) hη
  have hsteps :
      (∑ t ∈ Finset.range T, ∑ i, posterior initial loss η t i * loss t i) ≤
        ∑ t ∈ Finset.range T,
          (-(Real.log (totalWeight initial loss η (t + 1) /
            totalWeight initial loss η t)) / η + η) :=
    Finset.sum_le_sum (s := Finset.range T) (fun t _ => hstep t)
  have hlogratio : ∀ t : ℕ,
      Real.log (totalWeight initial loss η (t + 1) / totalWeight initial loss η t) =
        Real.log (totalWeight initial loss η (t + 1)) -
          Real.log (totalWeight initial loss η t) := by
    intro t
    exact Real.log_div (totalWeight_pos hinitial (t + 1)).ne'
      (totalWeight_pos hinitial t).ne'
  simp_rw [hlogratio] at hsteps
  have htel := Finset.sum_range_sub
    (fun t => -Real.log (totalWeight initial loss η t) / η) T
  have hsum_steps :
      (∑ t ∈ Finset.range T, ∑ i, posterior initial loss η t i * loss t i) ≤
        -Real.log (totalWeight initial loss η T) / η +
          Real.log (totalWeight initial loss η 0) / η + T * η := by
    calc
      _ ≤ ∑ t ∈ Finset.range T,
          (-((Real.log (totalWeight initial loss η (t + 1))) -
            Real.log (totalWeight initial loss η t)) / η + η) := hsteps
      _ = -Real.log (totalWeight initial loss η T) / η +
          Real.log (totalWeight initial loss η 0) / η + T * η := by
        rw [Finset.sum_add_distrib]
        have hterm : ∀ t : ℕ,
            -((Real.log (totalWeight initial loss η (t + 1))) -
              Real.log (totalWeight initial loss η t)) / η =
            (-Real.log (totalWeight initial loss η (t + 1)) / η) -
              (-Real.log (totalWeight initial loss η t) / η) := by
          intro t; ring
        simp_rw [hterm]
        rw [htel]
        simp only [Finset.sum_const, Finset.card_range, nsmul_eq_mul]
        ring
  have htotal0 : totalWeight initial loss η 0 = 1 := by
    simp [totalWeight, rawWeight, cumulative, hsum]
  rw [htotal0, Real.log_one, zero_div, add_zero] at hsum_steps
  have hterm_pos : 0 < initial j * Real.exp (-η * cumulative loss T j) :=
    mul_pos (hinitial j) (Real.exp_pos _)
  have hleterm : initial j * Real.exp (-η * cumulative loss T j) ≤
      totalWeight initial loss η T := by
    unfold totalWeight rawWeight
    exact Finset.single_le_sum (fun i _ => (rawWeight_pos hinitial T i).le)
      (Finset.mem_univ j)
  have hlogle : Real.log (initial j * Real.exp (-η * cumulative loss T j)) ≤
      Real.log (totalWeight initial loss η T) :=
    Real.log_le_log hterm_pos hleterm
  have hlogterm : Real.log (initial j * Real.exp (-η * cumulative loss T j)) =
      Real.log (initial j) - η * cumulative loss T j := by
    rw [Real.log_mul (hinitial j).ne' (Real.exp_pos _).ne', Real.log_exp]
    ring
  rw [hlogterm] at hlogle
  calc
    _ ≤ -Real.log (totalWeight initial loss η T) / η + T * η := hsum_steps
    _ ≤ cumulative loss T j - Real.log (initial j) / η + T * η := by
      have hquot : -Real.log (totalWeight initial loss η T) / η ≤
          -(Real.log (initial j) - η * cumulative loss T j) / η := by
        gcongr
      have hid : -(Real.log (initial j) - η * cumulative loss T j) / η =
          cumulative loss T j - Real.log (initial j) / η := by
        field_simp
        ring
      linarith

/-- Uniform-prior specialization used by the standard Hedge baseline. -/
theorem uniform_exponential_weights_regret {n : ℕ} {loss : ℕ → Fin n → ℝ} {η : ℝ}
    (hn : 0 < n) (hloss : ∀ t i, 0 ≤ loss t i ∧ loss t i ≤ 1) (hη : 0 < η)
    (T : ℕ) (j : Fin n) :
    (∑ t ∈ Finset.range T, ∑ i,
      posterior (fun _ => (1 : ℝ) / n) loss η t i * loss t i) ≤
      cumulative loss T j + Real.log n / η + T * η := by
  letI : Nonempty (Fin n) := Fin.pos_iff_nonempty.mp hn
  have hinitial : ∀ i : Fin n, 0 < (1 : ℝ) / n := by
    intro i
    positivity
  have hsum : ∑ _i : Fin n, (1 : ℝ) / n = 1 := by
    simp [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, hn.ne']
  have h := exponential_weights_regret hinitial hsum hloss hη T j
  simp only [one_div, Real.log_inv] at h
  convert h using 1 <;> ring

end ExponentialWeights
