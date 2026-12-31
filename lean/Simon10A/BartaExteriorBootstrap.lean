import Mathlib

/-!
# Four-Line Barta Exterior Dirichlet Lemma and All-Sector Bootstrap (Theorem 7)

Formally verified real-calculus and variational theorems underlying the exterior
dianion bootstrap in *The Convexity Conjecture*:

1. `barta_exterior_dirichlet_pointwise`: genuine real-calculus (`HasDerivAt`) proof
   that the reduced radial Dirichlet trial function `u(r) = r (r - R) exp(-α r)` on
   `(R, ∞)` with `α = max (q / 2) (1 / R)` satisfies `u(r) > 0`, `u(R) = 0`, and
   `(- (1/2) u''(r) - (q / r) u(r)) / u(r) ≥ - (1/2) α² = - max (q² / 8) (1 / (2 R²))`
   pointwise for EVERY `r > R`.
2. `allsector_conditional_core_bootstrap`: exact all-sector `(p₀, p₁, p₂, p_{≥3})`
   conditional-core `W_SR` lower bound for dianion elimination.
3. `borromean_markov_sector3_bound`: exact Borromean energy-budget upper bounds on
   both the two-exterior excitation energy `dE₂` and the `k ≥ 3` sector weight `p_{≥3}`.
-/

namespace Simon10A.BartaExteriorBootstrap

/-- Reduced radial Barta exterior Dirichlet trial function `u(r) = r (r - R) exp(-α r)`. -/
noncomputable def bartaTrial (R α r : ℝ) : ℝ :=
  r * (r - R) * Real.exp (-α * r)

/-- Exact first and second derivatives of `bartaTrial R α` via `HasDerivAt`. -/
theorem bartaTrial_derivs (R α r : ℝ) :
    HasDerivAt (bartaTrial R α)
      ((2 * r - R - α * r * (r - R)) * Real.exp (-α * r)) r ∧
    HasDerivAt (fun t => (2 * t - R - α * t * (t - R)) * Real.exp (-α * t))
      ((2 - 2 * α * (2 * r - R) + α ^ 2 * r * (r - R)) * Real.exp (-α * r)) r := by
  have hexp : HasDerivAt (fun t => Real.exp (-α * t)) ((-α) * Real.exp (-α * r)) r := by
    have hlin : HasDerivAt (fun t => -α * t) (-α) r := by
      simpa using (hasDerivAt_id r).const_mul (-α)
    simpa [mul_comm] using hlin.exp
  have hpoly1 : HasDerivAt (fun t => t * (t - R)) (2 * r - R) r := by
    have h1 := (hasDerivAt_id' r).mul ((hasDerivAt_id' r).sub_const R)
    convert h1 using 1
    ring
  have hd1 : HasDerivAt (bartaTrial R α)
      ((2 * r - R - α * r * (r - R)) * Real.exp (-α * r)) r := by
    unfold bartaTrial
    have hmul := hpoly1.mul hexp
    convert hmul using 1
    ring
  have hpoly2 : HasDerivAt (fun t => 2 * t - R - α * t * (t - R))
      (2 - α * (2 * r - R)) r := by
    have hlin : HasDerivAt (fun t => 2 * t - R) 2 r := by
      simpa using ((hasDerivAt_id' r).const_mul (2 : ℝ)).sub_const R
    have hquad : HasDerivAt (fun t => α * (t * (t - R))) (α * (2 * r - R)) r :=
      hpoly1.const_mul α
    have hsub := hlin.sub hquad
    have hfun : (fun t => 2 * t - R - α * t * (t - R))
        = (fun t => (2 * t - R) - α * (t * (t - R))) := by
      funext t; ring
    rw [hfun]
    exact hsub
  have hd2 : HasDerivAt (fun t => (2 * t - R - α * t * (t - R)) * Real.exp (-α * t))
      ((2 - 2 * α * (2 * r - R) + α ^ 2 * r * (r - R)) * Real.exp (-α * r)) r := by
    have hmul := hpoly2.mul hexp
    convert hmul using 1
    ring
  exact ⟨hd1, hd2⟩

/-- **Four-Line Barta Exterior Dirichlet Hydrogenic Lemma (pointwise in `r > R`):**
    For every nuclear screening charge `q > 0`, radius `R > 0`, and decay rate
    `α := max (q / 2) (1 / R)`:
    1. `bartaTrial R α R = 0` (Dirichlet boundary condition) and `bartaTrial R α r > 0` for `r > R`.
    2. For every `r > R`, the local Barta energy satisfies
       `(- (1/2) u''(r) - (q / r) u(r)) / u(r) ≥ - (1/2) α² = - max (q² / 8) (1 / (2 R²))`. -/
theorem barta_exterior_dirichlet_pointwise {q R r : ℝ} (hq : 0 < q) (hR : 0 < R) (hr : R < r) :
    let α := max (q / 2) (1 / R)
    let u := bartaTrial R α r
    let u'' := (2 - 2 * α * (2 * r - R) + α ^ 2 * r * (r - R)) * Real.exp (-α * r)
    bartaTrial R α R = 0 ∧
    0 < u ∧
    (-(1 / 2 : ℝ) * u'' - (q / r) * u) / u ≥ -(1 / 2 : ℝ) * α ^ 2 ∧
    -(1 / 2 : ℝ) * α ^ 2 = -max (q ^ 2 / 8) (1 / (2 * R ^ 2)) := by
  intro α u u''
  have hα_q : q / 2 ≤ α := le_max_left _ _
  have hα_R : 1 / R ≤ α := le_max_right _ _
  have hα_pos : 0 < α := lt_of_lt_of_le (by positivity) hα_q
  have hr_pos : 0 < r := lt_trans hR hr
  have hrmR : 0 < r - R := sub_pos.mpr hr
  have hexp_pos : 0 < Real.exp (-α * r) := Real.exp_pos _
  have hu_pos : 0 < u := by
    dsimp only [u, bartaTrial]
    positivity
  have hbdy : bartaTrial R α R = 0 := by
    simp [bartaTrial]
  -- Exact algebraic identity for the local Barta quotient:
  -- (-1/2 u'' - (q/r) u) / u = -1/2 α² + ((2 α - q) r + (q - α) R - 1) / (r (r - R))
  have hquot : (-(1 / 2 : ℝ) * u'' - (q / r) * u) / u
      = -(1 / 2 : ℝ) * α ^ 2 + ((2 * α - q) * r + (q - α) * R - 1) / (r * (r - R)) := by
    dsimp only [u, u'', bartaTrial]
    field_simp [hr_pos.ne', hrmR.ne', hexp_pos.ne']
    ring
  have hnum_nn : 0 ≤ (2 * α - q) * r + (q - α) * R - 1 := by
    have hslope : 0 ≤ 2 * α - q := by linarith
    have hatR : 0 ≤ α * R - 1 := by
      have hmul := mul_le_mul_of_nonneg_right hα_R hR.le
      rw [one_div_mul_cancel hR.ne'] at hmul
      linarith
    have hrewrite : (2 * α - q) * r + (q - α) * R - 1
        = (2 * α - q) * (r - R) + (α * R - 1) := by ring
    rw [hrewrite]
    exact add_nonneg (mul_nonneg hslope hrmR.le) hatR
  have hfrac_nn : 0 ≤ ((2 * α - q) * r + (q - α) * R - 1) / (r * (r - R)) :=
    div_nonneg hnum_nn (mul_pos hr_pos hrmR).le
  have hge : -(1 / 2 : ℝ) * α ^ 2 ≤ (-(1 / 2 : ℝ) * u'' - (q / r) * u) / u := by
    rw [hquot]
    linarith
  -- Show -(1/2) max(q/2, 1/R)^2 = -max(q^2/8, 1/(2 R^2))
  have hmax : -(1 / 2 : ℝ) * α ^ 2 = -max (q ^ 2 / 8) (1 / (2 * R ^ 2)) := by
    dsimp only [α]
    rcases le_total (q / 2) (1 / R) with hle | hle
    · rw [max_eq_right hle]
      have hsq : q ^ 2 / 8 ≤ 1 / (2 * R ^ 2) := by
        have h1 : (q / 2) ^ 2 ≤ (1 / R) ^ 2 := by nlinarith [show 0 ≤ q / 2 by positivity]
        have h2 : (q / 2) ^ 2 / 2 = q ^ 2 / 8 := by ring
        have h3 : (1 / R) ^ 2 / 2 = 1 / (2 * R ^ 2) := by field_simp [hR.ne']
        linarith
      rw [max_eq_right hsq]
      field_simp [hR.ne']
    · rw [max_eq_left hle]
      have hsq : 1 / (2 * R ^ 2) ≤ q ^ 2 / 8 := by
        have h1 : (1 / R) ^ 2 ≤ (q / 2) ^ 2 := by nlinarith [show 0 ≤ 1 / R by positivity]
        have h2 : (q / 2) ^ 2 / 2 = q ^ 2 / 8 := by ring
        have h3 : (1 / R) ^ 2 / 2 = 1 / (2 * R ^ 2) := by field_simp [hR.ne']
        linarith
      rw [max_eq_left hsq]
      ring
  exact ⟨hbdy, hu_pos, hge, hmax⟩

/-- Exact all-sector conditional-core `W_SR` bootstrap inequality:
    given sector probabilities `p₀ + p₁ + p₂ + p₃ = 1` (`p₀ < 1`), nonnegative susceptibilities
    `f₀, f₁, f₂`, and conditional-core lower bounds
    `W_{N+1} ≥ p₀ (W_{N+1} - f₀) + p₁ (W_N - f₁) + p₂ (W_{N-1} - f₂)`, proves
    `(1 - p₀) (W_{N+1} - W_{N-1}) ≥ p₁ (W_N - W_{N-1}) - p₃ W_{N-1} - (p₀ f₀ + p₁ f₁ + p₂ f₂)`. -/
theorem allsector_conditional_core_bootstrap
    {p0 p1 p2 p3 w_nm1 w_n w_np1 f0 f1 f2 : ℝ}
    (hsum : p0 + p1 + p2 + p3 = 1)
    (hdecomp : p0 * (w_np1 - f0) + p1 * (w_n - f1) + p2 * (w_nm1 - f2) ≤ w_np1) :
    p1 * (w_n - w_nm1) - p3 * w_nm1 - (p0 * f0 + p1 * f1 + p2 * f2)
      ≤ (1 - p0) * (w_np1 - w_nm1) := by
  have hp2 : p2 = 1 - p0 - p1 - p3 := by linarith
  rw [hp2] at hdecomp ⊢
  linarith

/-- Exact Borromean Markov upper bounds on the two-exterior excitation energy `dE₂` and the
    `k ≥ 3` sector weight `p₃`:
    from the IMS energy budget `(1 - p₀) B + p₂ (E_{out,2} + dE₂) + p₃ g_min ≤ IMS`
    with `p₂ > 0`, `g_min > 0`, `dE₂ ≥ 0`, `p₃ ≥ 0`, proves both
    `dE₂ ≤ (IMS - (1 - p₀) B - p₂ E_{out,2}) / p₂` and
    `p₃ ≤ (IMS - (1 - p₀) B - p₂ E_{out,2}) / g_min`. -/
theorem borromean_markov_sector3_bound
    {ims B p0 p2 p3 e_out2 dE2 g_min : ℝ}
    (hp2 : 0 < p2) (hg : 0 < g_min) (hdE2 : 0 ≤ dE2) (hp3 : 0 ≤ p3)
    (hbudget : (1 - p0) * B + p2 * (e_out2 + dE2) + p3 * g_min ≤ ims) :
    let rhs := ims - (1 - p0) * B - p2 * e_out2
    dE2 ≤ rhs / p2 ∧ p3 ≤ rhs / g_min := by
  intro rhs
  have h1 : p2 * dE2 ≤ rhs := by
    dsimp only [rhs]
    nlinarith [mul_nonneg hp3 hg.le]
  have h2 : p3 * g_min ≤ rhs := by
    dsimp only [rhs]
    nlinarith [mul_nonneg hp2.le hdE2]
  exact ⟨(le_div_iff₀ hp2).mpr (by linarith), (le_div_iff₀ hg).mpr (by linarith)⟩

end Simon10A.BartaExteriorBootstrap
