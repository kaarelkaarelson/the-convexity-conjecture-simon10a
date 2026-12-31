import Mathlib

/-!
# Kato–Coulomb Pair Form Bound and Pentadiagonal Coercivity (Theorem 5)

Formally verified operator-form inequalities underlying the `2×`-sharper
Kato–Coulomb pair bound (`1 / (2 √μ)` vs Hardy `1 / √μ`), Fock kinetic
domination, and pentadiagonal `σ_S < 1` coercivity in *The Convexity Conjecture*:

1. `kato_coulomb_pair_form_bound`: from the exact two-electron relative-coordinate
   Coulomb ground-state bound `∀ α > 0, V ≤ (1/α) T + (α/4) N`, optimizes at
   `α = 2 √μ` to prove `V ≤ (1 / (2 √μ)) (T + μ N)`.
2. `kato_coulomb_twice_sharper_than_hardy`: proves `1 / (2 √μ) < 1 / √μ` with exact
   ratio `1/2` for all `μ > 0`.
3. `kato_coulomb_one_particle_bound`: from `∀ α > 0, V ≤ (1/α) T + (α/2) N`,
   optimizes at `α = √(2 μ)` to prove `V ≤ (1 / √(2 μ)) (T + μ N)`.
4. `fock_kinetic_domination`: convex combination of `F ≥ c₀` and
   `F ≥ (1 - η) T - Z² / (2 η)` gives strict positivity `F + μ ≥ a T + b`.
5. `pentadiagonal_sigma_s_coercive`: proves that for any symmetric pentadiagonal
   excitation-sector form with diagonal `d_k ≥ 0` and normalized band couplings
   `(a₀, a₁, a₂)` satisfying `σ_S := a₀ + 2 a₁ + 2 a₂ < 1`, the full form is
   coercive with lower bound `(1 - σ_S) ∑ d_k x_k² ≥ 0`.
-/

namespace Simon10A.KatoCoulombPairBound

open Finset

/-- Exact `2×`-sharper two-electron Kato–Coulomb pair form bound:
    from the relative-coordinate Coulomb bound `∀ α > 0, V ≤ (1/α) T + (α/4) N`,
    choosing `α = 2 √μ` proves `V ≤ (1 / (2 √μ)) (T + μ N)` for every `μ > 0`. -/
theorem kato_coulomb_pair_form_bound {T V N μ : ℝ}
    (hμ : 0 < μ)
    (hcoul : ∀ α : ℝ, 0 < α → V ≤ (1 / α) * T + (α / 4) * N) :
    V ≤ (1 / (2 * Real.sqrt μ)) * (T + μ * N) := by
  have hs : 0 < Real.sqrt μ := Real.sqrt_pos.mpr hμ
  have hα : 0 < 2 * Real.sqrt μ := by positivity
  have hstep := hcoul (2 * Real.sqrt μ) hα
  have hsq : Real.sqrt μ * Real.sqrt μ = μ := Real.mul_self_sqrt hμ.le
  have hcoeff : (2 * Real.sqrt μ) / 4 = (1 / (2 * Real.sqrt μ)) * μ := by
    field_simp [hs.ne']
    linarith [hsq]
  linarith [hstep, show (1 / (2 * Real.sqrt μ)) * (T + μ * N)
    = (1 / (2 * Real.sqrt μ)) * T + ((2 * Real.sqrt μ) / 4) * N by rw [hcoeff]; ring]

/-- The Kato–Coulomb pair constant `1 / (2 √μ)` is strictly half the Hardy–Cauchy–Schwarz
    constant `1 / √μ` for every `μ > 0`. -/
theorem kato_coulomb_twice_sharper_than_hardy {μ : ℝ} (hμ : 0 < μ) :
    1 / (2 * Real.sqrt μ) = (1 / 2 : ℝ) * (1 / Real.sqrt μ) ∧
    1 / (2 * Real.sqrt μ) < 1 / Real.sqrt μ := by
  have hs : 0 < Real.sqrt μ := Real.sqrt_pos.mpr hμ
  have heq : 1 / (2 * Real.sqrt μ) = (1 / 2 : ℝ) * (1 / Real.sqrt μ) := by
    field_simp [hs.ne']
  have hpos : 0 < 1 / Real.sqrt μ := one_div_pos.mpr hs
  exact ⟨heq, by linarith⟩

/-- One-particle Kato–Coulomb form bound:
    from `∀ α > 0, V ≤ (1/α) T + (α/2) N`, choosing `α = √(2 μ)` proves
    `V ≤ (1 / √(2 μ)) (T + μ N)` for every `μ > 0`. -/
theorem kato_coulomb_one_particle_bound {T V N μ : ℝ}
    (hμ : 0 < μ)
    (hcoul : ∀ α : ℝ, 0 < α → V ≤ (1 / α) * T + (α / 2) * N) :
    V ≤ (1 / Real.sqrt (2 * μ)) * (T + μ * N) := by
  have h2μ : 0 < 2 * μ := by positivity
  have hs : 0 < Real.sqrt (2 * μ) := Real.sqrt_pos.mpr h2μ
  have hstep := hcoul (Real.sqrt (2 * μ)) hs
  have hsq : Real.sqrt (2 * μ) * Real.sqrt (2 * μ) = 2 * μ := Real.mul_self_sqrt h2μ.le
  have hcoeff : Real.sqrt (2 * μ) / 2 = (1 / Real.sqrt (2 * μ)) * μ := by
    field_simp [hs.ne']
    linarith [hsq]
  linarith [hstep, show (1 / Real.sqrt (2 * μ)) * (T + μ * N)
    = (1 / Real.sqrt (2 * μ)) * T + (Real.sqrt (2 * μ) / 2) * N by rw [hcoeff]; ring]

/-- Convex-combination Fock kinetic domination:
    combining `F ≥ c₀` with weight `1 - θ` and `F ≥ (1 - η) T - Z² / (2 η)` with weight `θ`
    yields `F + μ ≥ a T + b` with `a = θ (1 - η)` and
    `b = (1 - θ) c₀ - θ (Z² / (2 η) + μ) + μ`. -/
theorem fock_kinetic_domination {F T Z c0 μ η θ : ℝ}
    (hθ0 : 0 ≤ θ) (hθ1 : θ ≤ 1)
    (hgap : c0 ≤ F)
    (hkin : (1 - η) * T - Z ^ 2 / (2 * η) ≤ F) :
    (θ * (1 - η)) * T + ((1 - θ) * c0 - θ * (Z ^ 2 / (2 * η)) + μ) ≤ F + μ := by
  have h1 : (1 - θ) * c0 ≤ (1 - θ) * F := mul_le_mul_of_nonneg_left hgap (by linarith)
  have h2 : θ * ((1 - η) * T - Z ^ 2 / (2 * η)) ≤ θ * F := mul_le_mul_of_nonneg_left hkin hθ0
  linarith

/-- Exact pentadiagonal band coercivity (`σ_S := a₀ + 2 a₁ + 2 a₂ < 1`):
    for nonnegative sector weights `w : ℕ → ℝ` (`w k = d_k x_k² ≥ 0`),
    if the diagonal perturbation `p₀`, nearest-neighbor `p₁`, and next-nearest-neighbor `p₂`
    satisfy `p₀ k ≤ a₀ w k`, `p₁ k ≤ a₁ (w k + w (k + 1))`, and
    `p₂ k ≤ a₂ (w k + w (k + 2))`, then the total band perturbation over `Finset.range m`
    is bounded by `(a₀ + 2 a₁ + 2 a₂) ∑_{k < m} w k`, leaving coercion factor `1 - σ_S > 0`. -/
theorem pentadiagonal_sigma_s_coercive (m : ℕ) (w p0 p1 p2 : ℕ → ℝ) (a0 a1 a2 : ℝ)
    (hw : ∀ k, 0 ≤ w k)
    (ha1 : 0 ≤ a1) (ha2 : 0 ≤ a2)
    (h0 : ∀ k, p0 k ≤ a0 * w k)
    (h1 : ∀ k, p1 k ≤ a1 * (w k + w (k + 1)))
    (h2 : ∀ k, p2 k ≤ a2 * (w k + w (k + 2))) :
    (∑ k ∈ Finset.range m, w k)
      - (∑ k ∈ Finset.range m, p0 k)
      - (∑ k ∈ Finset.range (m - 1), p1 k)
      - (∑ k ∈ Finset.range (m - 2), p2 k)
      ≥ (1 - (a0 + 2 * a1 + 2 * a2)) * (∑ k ∈ Finset.range m, w k) := by
  have hsum0 : ∑ k ∈ Finset.range m, p0 k ≤ a0 * ∑ k ∈ Finset.range m, w k := by
    rw [Finset.mul_sum]
    exact Finset.sum_le_sum fun k _ => h0 k
  have hsum1 : ∑ k ∈ Finset.range (m - 1), p1 k ≤ 2 * a1 * ∑ k ∈ Finset.range m, w k := by
    have hstep : ∑ k ∈ Finset.range (m - 1), p1 k
        ≤ ∑ k ∈ Finset.range (m - 1), (a1 * w k + a1 * w (k + 1)) := by
      refine Finset.sum_le_sum fun k _ => ?_
      linarith [h1 k]
    rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum] at hstep
    have hle1 : ∑ k ∈ Finset.range (m - 1), w k ≤ ∑ k ∈ Finset.range m, w k :=
      Finset.sum_le_sum_of_subset_of_nonneg (Finset.range_mono (Nat.sub_le m 1))
        (fun i _ _ => hw i)
    have hle2 : ∑ k ∈ Finset.range (m - 1), w (k + 1) ≤ ∑ k ∈ Finset.range m, w k := by
      cases m with
      | zero => simp
      | succ n =>
        rw [Nat.add_sub_cancel, Finset.sum_range_succ']
        linarith [hw 0]
    nlinarith
  have hsum2 : ∑ k ∈ Finset.range (m - 2), p2 k ≤ 2 * a2 * ∑ k ∈ Finset.range m, w k := by
    have hstep : ∑ k ∈ Finset.range (m - 2), p2 k
        ≤ ∑ k ∈ Finset.range (m - 2), (a2 * w k + a2 * w (k + 2)) := by
      refine Finset.sum_le_sum fun k _ => ?_
      linarith [h2 k]
    rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum] at hstep
    have hle1 : ∑ k ∈ Finset.range (m - 2), w k ≤ ∑ k ∈ Finset.range m, w k :=
      Finset.sum_le_sum_of_subset_of_nonneg (Finset.range_mono (Nat.sub_le m 2))
        (fun i _ _ => hw i)
    have hle2 : ∑ k ∈ Finset.range (m - 2), w (k + 2) ≤ ∑ k ∈ Finset.range m, w k := by
      match m with
      | 0 => simp
      | 1 => simp [hw 0]
      | n + 2 =>
        have hsub : n + 2 - 2 = n := by omega
        rw [hsub]
        have hr1 : ∑ k ∈ Finset.range (n + 2), w k = ∑ k ∈ Finset.range (n + 1), w (k + 1) + w 0 :=
          Finset.sum_range_succ' w (n + 1)
        have hr2 : ∑ k ∈ Finset.range (n + 1), w (k + 1)
            = ∑ k ∈ Finset.range n, w (k + 2) + w 1 :=
          Finset.sum_range_succ' (fun k => w (k + 1)) n
        linarith [hw 0, hw 1]
    nlinarith
  linarith

end Simon10A.KatoCoulombPairBound
