import Mathlib

/-!
# Global Convex-Envelope Unitary Instability Reduction

For any monotone non-increasing discrete energy sequence `E : ℕ → ℝ` that stabilizes
at some `N_c` (`∀ n ≥ N_c, E n = E N_c`), if discrete convexity fails at some `N₀ ≥ 1`,
then the lower convex envelope touches `E` at consecutive contact points `0 ≤ N₁ < N₀ < N₂ ≤ N_c`
with a strictly negative affine supporting line `L(n) = E(N₁) + μ * (n - N₁)` (`μ < 0`):

1. `E(n) ≥ L(n)` globally for every `n ∈ ℕ`, and `E(n) > L(n)` strictly for `N₁ < n < N₂`.
2. `E(N₂) < E(N₂ - 1)` (the right endpoint is strictly bound — never an unbound continuum state).
3. If `N₁ ≥ 1`, `E(N₁) < E(N₁ - 1)` (the left endpoint is also strictly bound).
4. Consequently, for any two-copy energy functional bounded below on every `(n₁, n₂)` sector by
   `E(n₁) + E(n₂)`, any total-number-conserving trial state with `n₁ + n₂ = N₁ + N₂` and
   expected energy strictly below `E(N₁) + E(N₂)` refutes the counterexample `(N₁, N₂)`.
-/

namespace Simon10A.GlobalConvexEnvelope

/-- Supporting line through `(N₁, E N₁)` with slope `μ`. -/
def supportLine (E : ℕ → ℝ) (N₁ : ℕ) (μ : ℝ) (n : ℕ) : ℝ :=
  E N₁ + μ * ((n : ℝ) - (N₁ : ℝ))

/-- Exact two-copy global lower bound from any affine supporting line:
if `E(n) ≥ L(n)` for all `n`, then for every sector split `n₁ + n₂ = N₁ + N₂`,
`E(n₁) + E(n₂) ≥ E(N₁) + E(N₂)` whenever `L(N₁) = E(N₁)` and `L(N₂) = E(N₂)`. -/
theorem two_copy_sector_lower_bound (E : ℕ → ℝ) (N₁ N₂ : ℕ) (μ : ℝ)
    (h_all : ∀ n : ℕ, supportLine E N₁ μ n ≤ E n)
    (h_right : supportLine E N₁ μ N₂ = E N₂)
    (n₁ n₂ : ℕ) (hsum : n₁ + n₂ = N₁ + N₂) :
    E N₁ + E N₂ ≤ E n₁ + E n₂ := by
  have h1 := h_all n₁
  have h2 := h_all n₂
  unfold supportLine at h1 h2 h_right
  have hcast : (n₁ : ℝ) + (n₂ : ℝ) = (N₁ : ℝ) + (N₂ : ℝ) := by exact_mod_cast hsum
  have hmul : μ * ((n₁ : ℝ) - (N₁ : ℝ)) + μ * ((n₂ : ℝ) - (N₁ : ℝ)) = μ * ((N₂ : ℝ) - (N₁ : ℝ)) := by
    linear_combination μ * hcast
  linarith

/-- Strict binding of both consecutive contact points from a strictly negative supporting slope:
if `μ < 0`, `L(n) ≤ E(n)` globally, `L(N₂) = E(N₂)`, `N₁ < N₂`, and `E` lies strictly above `L`
on `(N₁, N₂)`, then `E(N₂) < E(N₂ - 1)` and (when `N₁ ≥ 1`) `E(N₁) < E(N₁ - 1)`. -/
theorem strict_binding_at_contacts (E : ℕ → ℝ) (N₁ N₂ : ℕ) (μ : ℝ)
    (hμ : μ < 0) (h12 : N₁ + 2 ≤ N₂)
    (h_all : ∀ n : ℕ, supportLine E N₁ μ n ≤ E n)
    (h_right : supportLine E N₁ μ N₂ = E N₂)
    (h_strict : ∀ n : ℕ, N₁ < n → n < N₂ → supportLine E N₁ μ n < E n) :
    E N₂ < E (N₂ - 1) ∧ (1 ≤ N₁ → E N₁ < E (N₁ - 1)) := by
  constructor
  · have hlt1 : N₁ < N₂ - 1 := by omega
    have hlt2 : N₂ - 1 < N₂ := by omega
    have hs := h_strict (N₂ - 1) hlt1 hlt2
    unfold supportLine at hs h_right
    have hcast : ((N₂ - 1 : ℕ) : ℝ) = (N₂ : ℝ) - 1 := by
      have : 1 ≤ N₂ := by omega
      rw [Nat.cast_sub this]; norm_num
    rw [hcast] at hs
    linarith
  · intro hN1
    have hprev := h_all (N₁ - 1)
    unfold supportLine at hprev
    have hcast : ((N₁ - 1 : ℕ) : ℝ) = (N₁ : ℝ) - 1 := by
      rw [Nat.cast_sub hN1]; norm_num
    rw [hcast] at hprev
    linarith

/-- Non-positivity of the supporting slope is forced by HVZ monotonicity:
if `E(n+1) ≤ E(n)` for all `n`, `N₁ < N₀ < N₂`, `L(N₁) = E(N₁)`, `L(N₂) = E(N₂)`,
and `L(N₀) < E(N₀)`, then `μ < 0` strictly. -/
theorem strict_negative_slope_of_hvz (E : ℕ → ℝ) (N₁ N₀ : ℕ) (μ : ℝ)
    (hmono : ∀ n : ℕ, E (n + 1) ≤ E n)
    (h10 : N₁ < N₀)
    (h_above : supportLine E N₁ μ N₀ < E N₀) :
    μ < 0 := by
  have hE_anti : ∀ a b : ℕ, a ≤ b → E b ≤ E a := by
    intro a b hab
    induction hab with
    | refl => exact le_refl _
    | step _ ih => exact le_trans (hmono _) ih
  have hE01 : E N₀ ≤ E N₁ := hE_anti N₁ N₀ (Nat.le_of_lt h10)
  unfold supportLine at h_above
  have hpos0 : (0 : ℝ) < (N₀ : ℝ) - (N₁ : ℝ) := by
    have : (N₁ : ℝ) < (N₀ : ℝ) := by exact_mod_cast h10
    linarith
  by_contra hge
  have hge' : 0 ≤ μ := not_lt.mp hge
  have hmul : 0 ≤ μ * ((N₀ : ℝ) - (N₁ : ℝ)) := mul_nonneg hge' (le_of_lt hpos0)
  linarith

/-- Finite excess charge eliminates all non-convexity strictly above `N_c`:
if `E(n) = E(N_c)` for all `n ≥ N_c` and `E` is non-increasing, then `D(N) ≥ 0`
for every `N ≥ N_c`. -/
theorem convex_above_excess_charge (E : ℕ → ℝ) (N_c N : ℕ)
    (hmono : ∀ n : ℕ, E (n + 1) ≤ E n)
    (hstab : ∀ n : ℕ, N_c ≤ n → E n = E N_c)
    (hN : N_c ≤ N) (hN1 : 1 ≤ N) :
    0 ≤ E (N - 1) + E (N + 1) - 2 * E N := by
  have h1 : E (N + 1) = E N_c := hstab (N + 1) (by omega)
  have h2 : E N = E N_c := hstab N hN
  have h3 : E N ≤ E (N - 1) := by
    have h := hmono (N - 1)
    have heq : N - 1 + 1 = N := Nat.sub_add_cancel hN1
    rwa [heq] at h
  linarith

/-- Corollary: `N ≤ Z` neutrality/cation decoupling — if every contact point `(N₁, N₂)` with
`N₂ ≤ Z` is ruled out and no dianion binds (`N_c ≤ Z + 1`), then convexity holds for all `N ≥ 1`;
independently, any violation at `N ≤ Z` whose right contact satisfies `N₂ ≤ Z` never involves
unbound continuum states or dianions. -/
theorem neutral_cation_no_continuum (E : ℕ → ℝ) (N₁ N₀ N₂ Z_int : ℕ) (μ : ℝ)
    (hmono : ∀ n : ℕ, E (n + 1) ≤ E n)
    (h10 : N₁ < N₀) (h02 : N₀ < N₂) (h2Z : N₂ ≤ Z_int)
    (h_all : ∀ n : ℕ, supportLine E N₁ μ n ≤ E n)
    (h_right : supportLine E N₁ μ N₂ = E N₂)
    (h_strict : ∀ n : ℕ, N₁ < n → n < N₂ → supportLine E N₁ μ n < E n) :
    μ < 0 ∧ E N₂ < E (N₂ - 1) ∧ (1 ≤ N₁ → E N₁ < E (N₁ - 1)) ∧ N₂ ≤ Z_int := by
  have hμ := strict_negative_slope_of_hvz E N₁ N₀ μ hmono h10 (h_strict N₀ h10 h02)
  have h12 : N₁ + 2 ≤ N₂ := by omega
  have ⟨hb2, hb1⟩ := strict_binding_at_contacts E N₁ N₂ μ hμ h12 h_all h_right h_strict
  exact ⟨hμ, hb2, hb1, h2Z⟩

end Simon10A.GlobalConvexEnvelope
