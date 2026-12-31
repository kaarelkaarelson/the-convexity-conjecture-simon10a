import Mathlib

/-!
# Single-Impurity Anderson Rank-1 Hartree–Fock Convexity (Theorem 6)

Six-line variational proof that the Hartree–Fock energy of any single-impurity rank-1
Anderson model is convex in electron number `N` for all `U ≥ 0` and `N ≥ 1`.
-/

namespace Simon10A.AndersonRank1HF

/-- **Single-impurity Anderson rank-1 convexity theorem.**
    For any `U ≥ 0`, let `S(N, λ)` be the sum of the lowest `N` eigenvalues of `h₁ + λ P₀`
    with `P₀` rank 1, so `S(N, λ) - S(N - 1, λ) = μ_N(λ)` is nondecreasing in `N` for each `λ`,
    and let `E(N)` attain the variational infimum
    `E(N) = inf_ρ (sup_λ (S(N, λ) - λ ρ) + U ρ²)`.
    Choosing the midpoint multiplier `λ_* := 2 U ρ_N` where `ρ_N` minimizes `E(N)` gives
    `E(N - 1) + E(N + 1) - 2 E(N) ≥ μ_{N+1}(λ_*) - μ_N(λ_*) ≥ 0` in six lines. -/
theorem anderson_rank1_convex {U ρ_m ρ_0 ρ_p lam : ℝ}
    {E_m E_0 E_p S_m S_0 S_p : ℝ}
    (hU : 0 ≤ U)
    (hlam : lam = 2 * U * ρ_0)
    (h_lb_m : S_m - lam * ρ_m + U * ρ_m ^ 2 ≤ E_m)
    (h_lb_p : S_p - lam * ρ_p + U * ρ_p ^ 2 ≤ E_p)
    (h_eq_0 : E_0 = S_0 - lam * ρ_0 + U * ρ_0 ^ 2)
    (h_eig : S_0 - S_m ≤ S_p - S_0) :
    E_m + E_p - 2 * E_0 ≥ (S_p - S_0) - (S_0 - S_m) ∧
    E_m + E_p - 2 * E_0 ≥ 0 := by
  have hsq_m : 0 ≤ U * (ρ_m - ρ_0) ^ 2 := mul_nonneg hU (sq_nonneg _)
  have hsq_p : 0 ≤ U * (ρ_p - ρ_0) ^ 2 := mul_nonneg hU (sq_nonneg _)
  have hquad_m : -lam * ρ_m + U * ρ_m ^ 2 - (-lam * ρ_0 + U * ρ_0 ^ 2)
      = U * (ρ_m - ρ_0) ^ 2 := by
    rw [hlam]; ring
  have hquad_p : -lam * ρ_p + U * ρ_p ^ 2 - (-lam * ρ_0 + U * ρ_0 ^ 2)
      = U * (ρ_p - ρ_0) ^ 2 := by
    rw [hlam]; ring
  have h1 : E_m + E_p - 2 * E_0 ≥ (S_p - S_0) - (S_0 - S_m) := by
    linarith
  exact ⟨h1, by linarith⟩

end Simon10A.AndersonRank1HF
