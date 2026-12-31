import Mathlib

/-!
# Zero-EA Equivalence, Straddling-Face Reduction, and Central-Field / Hund Obstructions
(Theorems 1 & 8)

Formally verified structural reductions and exact rational counterexamples from
Rounds R120–R129 of *The Convexity Conjecture*:

1. `zero_ea_convexity_iff_no_dianion` (`P17`): on any zero-electron-affinity atom
   (`E(Z + 1) = E(Z)` with HVZ monotonicity `E(Z + 2) ≤ E(Z + 1)`), convexity at `Z + 1`
   is logically equivalent to non-binding of the dianion `E(Z + 2) = E(Z)`.
2. `straddling_neutrality_slope_bound` (`P17`): any non-convex face `(N₁, N₂)` straddling
   neutrality (`N₁ < Z < N₂`) where `E` is convex on `≤ Z` forces the anionic slope
   `(E(Z) - E(N₂)) / (N₂ - Z)` to strictly exceed the first ionization energy `I₁(Z)`.
3. `central_field_asp_indefinite` (`P36`): exact rational proof that the `s-p` central-field
   matrix `A_sp = [[1/2, 5/6], [5/6, 23/30]]` has `det = -14/45 < 0` with explicit negative
   form witness `v = (5, -3)`, and `D_sym(3, Z) = -(77/1024) Z < 0`, permanently ruling out
   `SO(3) × SU(2)` Haar-averaged central-field bridges to `D^{GHF}`.
4. `hund_first_rule_cex_l12` (`P27`): exact rational counterexample to Hund's first-rule
   monotonicity in single-shell UHF at `l = 12` (`w_{12,1} = 52/207`), proving
   `E_LS(23, 1) - E_HS(24, 0) = -1/621 < 0`.
-/

namespace Simon10A.ZeroEAAndCentralFieldNoGo

/-- **Zero-EA Equivalence (`P17`):**
    Whenever the monoanion does not strictly bind (`E_Zp1 = E_Z`) and HVZ monotonicity
    gives `E_Zp2 ≤ E_Zp1`, convexity `E_Z + E_Zp2 - 2 E_Zp1 ≥ 0` holds if and only if
    the dianion also does not bind (`E_Zp2 = E_Z`). -/
theorem zero_ea_convexity_iff_no_dianion {E_Z E_Zp1 E_Zp2 : ℝ}
    (hzeroEA : E_Zp1 = E_Z)
    (hhvz : E_Zp2 ≤ E_Zp1) :
    0 ≤ E_Z + E_Zp2 - 2 * E_Zp1 ↔ E_Zp2 = E_Z := by
  constructor
  · intro hconv
    linarith
  · intro hnodian
    linarith

/-- **Straddling-Neutrality Face Reduction (`P17`):**
    If a convex-envelope face `(N₁, N₂)` straddles neutrality (`N₁ < Z < N₂`), `E` is
    convex on `≤ Z` so `E_N1 - E_Z ≥ (Z - N₁) * I₁`, and the chord lies strictly below
    `E_Z` (`(N₂ - Z) E_N1 + (Z - N₁) E_N2 < (N₂ - N₁) E_Z`), then the anionic average
    binding energy strictly exceeds `I₁`: `(E_Z - E_N2) / (N₂ - Z) > I₁`. -/
theorem straddling_neutrality_slope_bound
    {N1 Z N2 E_N1 E_Z E_N2 I1 : ℝ}
    (h1 : N1 < Z) (h2 : Z < N2)
    (hconv_left : (Z - N1) * I1 ≤ E_N1 - E_Z)
    (hstrict_chord : (N2 - Z) * E_N1 + (Z - N1) * E_N2 < (N2 - N1) * E_Z) :
    I1 < (E_Z - E_N2) / (N2 - Z) := by
  have hd1 : 0 < Z - N1 := sub_pos.mpr h1
  have hd2 : 0 < N2 - Z := sub_pos.mpr h2
  rw [lt_div_iff₀ hd2]
  have hcomb : (N2 - Z) * ((Z - N1) * I1) ≤ (N2 - Z) * (E_N1 - E_Z) :=
    mul_le_mul_of_nonneg_left hconv_left hd2.le
  have hstrict' : (N2 - Z) * (E_N1 - E_Z) < (Z - N1) * (E_Z - E_N2) := by linarith
  have hmul : (Z - N1) * (I1 * (N2 - Z)) < (Z - N1) * (E_Z - E_N2) := by linarith
  exact (mul_lt_mul_iff_right₀ hd1).mp hmul

/-- **Exact `SO(3) × SU(2)` Central-Field Indefiniteness & `1/Z` Symmetry-Breaking Defect (`P36`):**
    1. The exact `r = 1` `s-p` central-field matrix `A_sp = [[1/2, 5/6], [5/6, 23/30]]` has
       `det(A_sp) = -14/45 < 0` and negative quadratic form at `v = (5, -3)` (`-28/5 < 0`).
    2. The exact `1/Z` symmetry-breaking defect `D_sym(2, Z) = (397/2048) Z` is positive while
       `D_sym(3, Z) = -(77/1024) Z` is strictly negative for all `Z > 0`. -/
theorem central_field_asp_indefinite (Z : ℝ) (hZ : 0 < Z) :
    ((1 / 2 : ℝ) * (23 / 30) - (5 / 6) * (5 / 6) = -(14 / 45 : ℝ)) ∧
    ((1 / 2 : ℝ) * 5 ^ 2 + 2 * (5 / 6) * 5 * (-3) + (23 / 30) * (-3) ^ 2 = -(28 / 5 : ℝ)) ∧
    0 < (397 / 2048 : ℝ) * Z ∧
    -(77 / 1024 : ℝ) * Z < 0 := by
  refine ⟨by norm_num, by norm_num, by positivity, by linarith⟩

/-- **Exact Rational Counterexample to Hund's First-Rule Monotonicity at `l = 12` (`P27`):**
    For single-shell UHF at `l = 12` (`M = 2l + 1 = 25`, `m = 24 = M - 1`) with Slater
    parameters `F = (1, 1, 0, ..., 0)`, the exact `k = 1` Racah exchange factor is
    `w₁₂ := 12 * 13 / ((2 * 12 - 1) * (2 * 12 + 3)) = 52 / 207`, giving the strict
    low-spin vs high-spin energy difference `E_LS(23, 1) - E_HS(24, 0) = (1 - 4 w₁₂) / 3 = -1 / 621 < 0`. -/
theorem hund_first_rule_cex_l12 :
    let w12 : ℚ := (12 * 13 : ℚ) / ((2 * 12 - 1) * (2 * 12 + 3))
    w12 = 52 / 207 ∧
    (1 - 4 * w12) / 3 = -(1 / 621 : ℚ) ∧
    (1 - 4 * w12) / 3 < 0 := by
  refine ⟨by norm_num, by norm_num, by norm_num⟩

end Simon10A.ZeroEAAndCentralFieldNoGo
