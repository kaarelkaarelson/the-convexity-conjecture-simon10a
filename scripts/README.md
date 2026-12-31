# Verification and Counterexample Scripts

Standalone zero-float (`AST=0`) ball-arithmetic verifiers (`python-flint` `arb`/`acb`/`fmpq` + `sympy`) and exact counterexample scripts backing [`preprint.pdf`](../preprint.pdf), grouped by mathematical topic:

- `convex_envelope_and_base/`: Theorem 1 (SU(2) spin-swap halo certification) and Theorem 2 low-Z / low-N closures (Z = 1, 2 all N; N = 3 on (0, 2] via 36,421 leaves).
- `low_n_full_l2/`: Theorem 2 full-L² closures for N = 3 (Z ≥ 250), N = 4..9 (Z ≥ [44, 70, 96, 120, 171, 228]), and N = 10 (`heavylo26/` down to Z ≥ 55 via Palsson 2026 C<sub>LO</sub> = 1.4508; core-projected BH Z ≥ 112).
- `closed_shells/`: Theorem 3 all-n<sub>F</sub> closed-shell full-space lower bound (Z ≥ 266.251 N<sub>c</sub><sup>4/3</sup>, arbitrary UHF/GHF, zero Sturmians).
- `core_splitting/`: Theorem 3 hydrogenic core-screened subshell splitting (off-diagonal exchange n ≥ 500; off-diagonal Q<sub>2,32</sub> dual bound n ≥ 200,000; pure core gap l ≥ 4 and l ≤ 3 tails).
- `open_subshells/`: Theorem 3 all-N energy bound (Z ≥ 97.186 N<sup>4/3</sup>), infinite-family alkali open-shell theorem, and single-electron/hole subshells (n ≤ 8, all-n Layzer floors).
- `circular_shells/`: Theorem 4 all-l non-circular single-subshell convexity (l = 0..8 and bulk 9 ≤ l ≤ 0.97 n − 0.5, universal 2-RDM ≥ 7/9 F<sup>0</sup>), exhaustive 0 ≤ l ≤ 1081 circular single-shell closure, and uniform erf-split for m ≤ 12 (l ≥ 1082).
- `near_neutral_hf/`: Theorem 5 3D non-spherical HF density ceiling, Perthame–Vega Morrey bound, multi-scale virial, dyadic core coercivity, virtual-sector splits, three-block (P, M, H) Schur, 2×-sharper Kato–Coulomb form bound, and three-line Coulomb two-electron doubles resolvent.
- `hartree_fock/`: Theorem 6 uniform I<sub>1</sub><sup>HF</sup> ≥ c<sub>0</sub> and J<sub>hh</sub> ≥ c<sub>J</sub>, 3D-continuum global GHF uniqueness (N = 2 down to Z > 1.49214, N = 4, N = 10), and exact l = 0 concavity/virial bounds.
- `excess_charge/`: Theorem 7 & 8 global excess-charge ceilings (`excess25/` N<sub>c</sub>(Z) < 1.092181 Z + 5.90231, unitary S⁴ Kelvin inversion with zero Z<sup>1/3</sup> error), exact-rational records across Z = 3..50 (`weakmono_be3_b3/` proving Be<sup>3−</sup> and B<sup>3−</sup> non-binding, `anion2/`, `paulianion/`), and exact-rational disproof of HPS Remark 4.6 at s = 6.
- `dianions/`: Theorem 7 certified multianion exclusions (C<sup>3−</sup>, S<sup>5−</sup>, Ca<sup>6−</sup>, Sc<sup>6−</sup>), self-contained all-ℝ<sup>12</sup> He<sup>2−</sup> SOS proof, four-line Barta exterior Dirichlet lemma, and exact 1s² Dalgarno–Lewis polarization kernel.
- `obstructions/`: Theorem 8 exact-diagonalization counterexamples disproving C = 3 radial-monopole convexity (general v and pure Coulomb v = −Z/r) and the 2e Fermi-pseudopotential counterexample proving Coulomb/Poisson structure is strictly necessary beyond F<sub>trip</sub> ≥ 0.

See [`../docs/REPRODUCE.md`](../docs/REPRODUCE.md) for the exact command, runtime, and expected output of every script.
