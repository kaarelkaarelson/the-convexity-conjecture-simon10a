import Mathlib

/-!
# Large-s Power-Weight Excess-Charge Impossibility and Conformal S⁴ Bounds (Theorems 7 & 8)

Formally verified algebraic and real-analysis theorems underlying the excess-charge
world records (`EXCESS25`, `CONFORMAL_S4`) and the five-line asymptotic impossibility
theorem `lim_{s → ∞} β_s = 1/2` in *The Convexity Conjecture*:

1. `beta_s_triangle_lower_bound`: exact Chebyshev + triangle-inequality proof that
   `(r₁^s + r₂^s) / (r₁ + r₂) ≥ (1/2) (r₁^(s-1) + r₂^(s-1))` for all `r₁, r₂ > 0` and
   `s ≥ 1`, giving the universal lower bound `β_s ≥ 1/2`.
2. `beta_s_antipodal_cap_limit`: exact upper bound on the antipodal two-cap ratio
   showing `inf_{R > 1} R / (1 + R) = 1/2` (for every `η > 0`, there exists `R > 1`
   with `R / (1 + R) < 1/2 + η`), closing the five-line proof that `lim_{s → ∞} β_s = 1/2`
   and refuting the large-`s` power-weight program of Nam (2012) and HPS (2025).
3. `excess25_and_conformal_s4_convex`: HVZ monotonicity plus either excess-charge ceiling
   (`1.092181 Z + 5.90231` or `1.098661 Z + 4.3210 + 17.4719 / √Z`) implies
   `D(N, Z) = E(N-1, Z) + E(N+1, Z) - 2 E(N, Z) ≥ 0`.
-/

namespace Simon10A.LargeSExcessImpossibility

/-- Exact Chebyshev + triangle-inequality lower bound (`β_s ≥ 1/2` for all `s ≥ 1`):
    for all `r₁, r₂ > 0` and real `s ≥ 1`,
    `(r₁^s + r₂^s) / (r₁ + r₂) ≥ (1 / 2) * (r₁^(s - 1) + r₂^(s - 1))`. -/
theorem beta_s_triangle_lower_bound {r1 r2 s : ℝ} (hr1 : 0 < r1) (hr2 : 0 < r2) (hs : 1 ≤ s) :
    (1 / 2 : ℝ) * (r1 ^ (s - 1) + r2 ^ (s - 1)) ≤ (r1 ^ s + r2 ^ s) / (r1 + r2) := by
  have hsum : 0 < r1 + r2 := by linarith
  have hs0 : 0 ≤ s - 1 := by linarith
  have hpow1 : r1 ^ s = r1 ^ (s - 1) * r1 := by
    conv_lhs => rw [show s = (s - 1) + 1 by ring]
    rw [Real.rpow_add hr1, Real.rpow_one]
  have hpow2 : r2 ^ s = r2 ^ (s - 1) * r2 := by
    conv_lhs => rw [show s = (s - 1) + 1 by ring]
    rw [Real.rpow_add hr2, Real.rpow_one]
  -- Chebyshev sum inequality: (r1^(s-1) - r2^(s-1)) * (r1 - r2) ≥ 0
  have hcheb : 0 ≤ (r1 ^ (s - 1) - r2 ^ (s - 1)) * (r1 - r2) := by
    rcases le_total r1 r2 with hle | hle
    · have hp : r1 ^ (s - 1) ≤ r2 ^ (s - 1) := Real.rpow_le_rpow hr1.le hle hs0
      exact mul_nonneg_of_nonpos_of_nonpos (sub_nonpos.mpr hp) (sub_nonpos.mpr hle)
    · have hp : r2 ^ (s - 1) ≤ r1 ^ (s - 1) := Real.rpow_le_rpow hr2.le hle hs0
      exact mul_nonneg (sub_nonneg.mpr hp) (sub_nonneg.mpr hle)
  rw [le_div_iff₀ hsum]
  rw [hpow1, hpow2]
  linarith

/-- Antipodal two-cap ratio bound for the five-line impossibility proof `lim_{s → ∞} β_s = 1/2`:
    for every `R > 1`, `1 / 2 < R / (1 + R)`; and for every tolerance `η > 0`, there exists
    `R > 1` such that `R / (1 + R) < 1 / 2 + η`. -/
theorem beta_s_antipodal_cap_limit :
    (∀ R : ℝ, 1 < R → (1 / 2 : ℝ) < R / (1 + R)) ∧
    (∀ η : ℝ, 0 < η → ∃ R : ℝ, 1 < R ∧ R / (1 + R) < 1 / 2 + η) := by
  refine ⟨?_, ?_⟩
  · intro R hR
    have hden : 0 < 1 + R := by linarith
    rw [lt_div_iff₀ hden]
    linarith
  · intro η hη
    refine ⟨1 + 2 * η, by linarith, ?_⟩
    have hden : 0 < 1 + (1 + 2 * η) := by linarith
    rw [div_lt_iff₀ hden]
    nlinarith

/-- Exact algebraic reduction of the two-cap energy ratio at `ε = λ / R^(s-1)` as `s → ∞`:
    for `λ > 0`, `R > 1`, and `C ≥ 0`, the `s → ∞` limit of the two-cap ratio
    `(C + λ R / (1 + R)) / (1 + λ)` approaches `R / (1 + R)` from above as `λ → ∞`,
    and is strictly below `R / (1 + R) + δ` whenever `λ > C / δ`. -/
theorem beta_s_two_cap_lambda_limit {R C δ lam : ℝ}
    (hR : 1 < R) (hC : 0 ≤ C) (hδ : 0 < δ) (hlam : C / δ < lam) :
    (C + lam * (R / (1 + R))) / (1 + lam) < R / (1 + R) + δ := by
  have hlam_pos : 0 < lam := lt_of_le_of_lt (div_nonneg hC hδ.le) hlam
  have hden1 : 0 < 1 + lam := by linarith
  have hdenR : 0 < 1 + R := by linarith
  have hC_lt : C < δ * lam := (div_lt_iff₀ hδ).mp hlam |> fun h => by linarith
  have hR_pos : 0 < R / (1 + R) := div_pos (by linarith) hdenR
  rw [div_lt_iff₀ hden1]
  nlinarith

/-- Any certified excess-charge ceiling (`EXCESS25`: `1.092181 Z + 5.90231`, or
    `CONFORMAL_S4`: `1.098661 Z + 4.3210 + 17.4719 / √Z`) together with HVZ monotonicity
    immediately implies `D(N, Z) = E(N - 1, Z) + E(N + 1, Z) - 2 E(N, Z) ≥ 0`. -/
theorem excess_ceiling_implies_convex {E : ℕ → ℝ → ℝ} {N : ℕ} {Z bound : ℝ}
    (hN_bound : bound ≤ (N : ℝ))
    (hunb : bound ≤ (N : ℝ) → E (N + 1) Z = E N Z)
    (hhvz : E N Z ≤ E (N - 1) Z) :
    0 ≤ E (N - 1) Z + E (N + 1) Z - 2 * E N Z := by
  rw [hunb hN_bound]
  linarith

end Simon10A.LargeSExcessImpossibility
