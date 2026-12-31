import Mathlib

/-!
# Closed-Shell Electron Count, Discrete k-IMS Partition, and Six-Term SOS (Theorem 3)

Formally verified algebraic identities underlying the all-`n_F` closed-shell full-space
quantum lower bound:
1. Exact closed-shell electron count `∑_{n=1}^{n_F} 2 n² = n_F (n_F + 1) (2 n_F + 1) / 3`.
2. Exact trigonometric discrete `k`-IMS partition of unity `cos² θ + sin² θ = 1` with sharp
   jump-cost bound `(cos θ₁ - cos θ₂)² + (sin θ₁ - sin θ₂)² ≤ (θ₁ - θ₂)²`.
3. Exact six-term sum-of-squares nonnegativity absorbing non-pair excitation terms.
-/

namespace Simon10A.ClosedShellBounds

open Finset

/-- Exact closed-shell electron count identity `3 * ∑_{n=1}^{n_F} 2 n² = n_F (n_F + 1) (2 n_F + 1)`. -/
theorem closed_shell_count_nat (nF : ℕ) :
    3 * (∑ k ∈ Finset.range nF, 2 * (k + 1) ^ 2) = nF * (nF + 1) * (2 * nF + 1) := by
  induction nF with
  | zero => simp
  | succ m ih =>
    rw [Finset.sum_range_succ, mul_add, ih]
    ring

/-- Real-valued closed-shell electron number `N_c(n_F) = (1/3) n_F (n_F + 1) (2 n_F + 1)`. -/
theorem closed_shell_count_real (nF : ℕ) :
    (∑ k ∈ Finset.range nF, (2 : ℝ) * ((k : ℝ) + 1) ^ 2)
      = ((nF : ℝ) * ((nF : ℝ) + 1) * (2 * (nF : ℝ) + 1)) / 3 := by
  have hnat := closed_shell_count_nat nF
  have hcast : ((3 * (∑ k ∈ Finset.range nF, 2 * (k + 1) ^ 2) : ℕ) : ℝ) =
      ((nF * (nF + 1) * (2 * nF + 1) : ℕ) : ℝ) := by exact_mod_cast hnat
  push_cast at hcast
  linarith

/-- Exact trigonometric discrete `k`-IMS partition of unity and sharp jump-cost bound:
    `cos² θ + sin² θ = 1` and `(cos θ₁ - cos θ₂)² + (sin θ₁ - sin θ₂)² ≤ (θ₁ - θ₂)²`. -/
theorem discrete_k_ims_partition (θ₁ θ₂ : ℝ) :
    Real.cos θ₁ ^ 2 + Real.sin θ₁ ^ 2 = 1 ∧
    (Real.cos θ₁ - Real.cos θ₂) ^ 2 + (Real.sin θ₁ - Real.sin θ₂) ^ 2
      ≤ (θ₁ - θ₂) ^ 2 := by
  refine ⟨Real.cos_sq_add_sin_sq θ₁, ?_⟩
  have hid : (Real.cos θ₁ - Real.cos θ₂) ^ 2 + (Real.sin θ₁ - Real.sin θ₂) ^ 2
      = 4 * Real.sin ((θ₁ - θ₂) / 2) ^ 2 := by
    have h1 := Real.cos_sq_add_sin_sq θ₁
    have h2 := Real.cos_sq_add_sin_sq θ₂
    have hdiff : Real.cos (θ₁ - θ₂) = Real.cos θ₁ * Real.cos θ₂ + Real.sin θ₁ * Real.sin θ₂ :=
      Real.cos_sub θ₁ θ₂
    have hdouble : Real.cos (θ₁ - θ₂) = 1 - 2 * Real.sin ((θ₁ - θ₂) / 2) ^ 2 := by
      have := Real.cos_two_mul ((θ₁ - θ₂) / 2)
      have hs := Real.cos_sq_add_sin_sq ((θ₁ - θ₂) / 2)
      have harg : 2 * ((θ₁ - θ₂) / 2) = θ₁ - θ₂ := by ring
      rw [harg] at this
      nlinarith
    nlinarith
  rw [hid]
  have habs : |Real.sin ((θ₁ - θ₂) / 2)| ≤ |(θ₁ - θ₂) / 2| := Real.abs_sin_le_abs
  have hsq : Real.sin ((θ₁ - θ₂) / 2) ^ 2 ≤ ((θ₁ - θ₂) / 2) ^ 2 := by
    nlinarith [sq_abs (Real.sin ((θ₁ - θ₂) / 2)), sq_abs ((θ₁ - θ₂) / 2),
      abs_nonneg (Real.sin ((θ₁ - θ₂) / 2))]
  linarith

/-- Exact six-term sum-of-squares algebraic positivity absorbing all five non-pair
    excitation terms (`V_nopair + (3/2) J_Q + (1/2) J_{P,hole} ≥ 0`) on any Coulomb mode. -/
theorem six_term_vnopair_sos (a b c : ℝ) :
    (a ^ 2 + b ^ 2 + c ^ 2 + 2 * a * b - 2 * a * c - 2 * b * c)
      + (3 / 2 : ℝ) * a ^ 2 + (1 / 2 : ℝ) * b ^ 2
      = (a + b - c) ^ 2 + (3 / 2 : ℝ) * a ^ 2 + (1 / 2 : ℝ) * b ^ 2 ∧
    0 ≤ (a ^ 2 + b ^ 2 + c ^ 2 + 2 * a * b - 2 * a * c - 2 * b * c)
      + (3 / 2 : ℝ) * a ^ 2 + (1 / 2 : ℝ) * b ^ 2 := by
  constructor
  · ring
  · nlinarith [sq_nonneg (a + b - c), sq_nonneg a, sq_nonneg b]

end Simon10A.ClosedShellBounds
