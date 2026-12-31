# The Convexity Conjecture

**[Read the preprint (preprint.pdf)](preprint.pdf)** — *The Convexity Conjecture*, Kaarel Kaarelson, December 30, 2026 (LaTeX source in [`preprint/`](preprint/)).

## Results

| Result | Why it matters | Lean 4 | Significance |
|---|---|---|---|
| **Near-neutral 3D Hartree–Fock bounds** *(Theorem 5)* | Cuts Hart Smith's 20-year pointwise orbital bound from Z<sup>53/186</sup> to C Z<sup>1/6</sup> ln Z in five lines, proves J<sub>hh</sub> ≤ C ln Z and O(1) 3D Thomas–Fermi Fresnel saturation, and establishes a 2×-sharper Kato–Coulomb form bound and three-line Coulomb doubles resolvent. | [`CoulombDoublesResolvent.lean`](lean/Simon10A/CoulombDoublesResolvent.lean), [`KatoCoulombPairBound.lean`](lean/Simon10A/KatoCoulombPairBound.lean), [`ThreeBlockPMHSchur.lean`](lean/Simon10A/ThreeBlockPMHSchur.lean) | **Field-defining** |
| **All-n<sub>F</sub> large-Z quantum bounds** *(Theorem 3)* | Clears Bach's 34-year closed-shell barrier across every n<sub>F</sub> = 1..∞ for Z ≥ 266.251 N<sub>c</sub><sup>4/3</sup> on arbitrary UHF/GHF minimizers (4.19× tighter Lemma 5, Eq. 72 fixed, zero ln n<sub>F</sub> loss), closes an infinite alkali family, and seals hydrogenic core-splitting across l ≥ 4, n ≥ 500, and Q<sub>2,32</sub> for n ≥ 200,000. | [`ClosedShellBounds.lean`](lean/Simon10A/ClosedShellBounds.lean), [`AbelLayerCakeMP2.lean`](lean/Simon10A/AbelLayerCakeMP2.lean) | **Field-defining** |
| **Sharp obstructions and disproofs** *(Theorem 8)* | Proves lim<sub>s→∞</sub> β<sub>s</sub> = 1/2 (refuting the large-s excess-charge program and HPS Remark 4.6 at s = 6), disproves C = 3 pure-Coulomb radial-monopole convexity, exhibits a 2e Fermi-pseudopotential counterexample, rules out SO(3) × SU(2) central-field averages (det A<sub>sp</sub> = −14/45) and l = 12 Hund monotonicity (−1/621), and shows boron breaks collinear UHF by −1.724 mHa. | [`ConvexityObstructions.lean`](lean/Simon10A/ConvexityObstructions.lean), [`LargeSExcessImpossibility.lean`](lean/Simon10A/LargeSExcessImpossibility.lean), [`ZeroEAAndCentralFieldNoGo.lean`](lean/Simon10A/ZeroEAAndCentralFieldNoGo.lean) | **Field-defining** |
| **Global GHF uniqueness and HF floors** *(Theorem 6)* | Cuts Griesemer–Hantsch's 14-year 3D-continuum uniqueness thresholds 23.4× down to physical neutral helium (Z > 1.49214) and >58× for neon (Z ≥ 16.5), proves uniform I<sub>1</sub><sup>HF</sup> ≥ c<sub>0</sub> and J<sub>hh</sub> ≥ c<sub>J</sub> for all 1 ≤ N ≤ Z, and closes single-impurity Anderson rank-1 convexity in six lines. | [`AndersonRank1HF.lean`](lean/Simon10A/AndersonRank1HF.lean) | **Problem-defining** |
| **Excess-charge and multianion bounds** *(Theorem 7)* | Beats HPS (2025) on 997/997 Z = 4..1000 via N<sub>c</sub>(Z) < 1.092181 Z + 5.90231 and removes the Z<sup>1/3</sup> error via S⁴ Kelvin inversion, certifies non-binding of Be<sup>3−</sup>, B<sup>3−</sup>, C<sup>3−</sup>, S<sup>5−</sup>, Ca<sup>6−</sup>, and Sc<sup>6−</sup>, eliminates diffuse large-R halos (spin-swap ≥ 1/3), and proves rHF subharmonicity and resolvent–Coulomb positivity. | [`SpinSwapHaloBound.lean`](lean/Simon10A/SpinSwapHaloBound.lean), [`BartaExteriorBootstrap.lean`](lean/Simon10A/BartaExteriorBootstrap.lean), [`ResolventCoulombPositivity.lean`](lean/Simon10A/ResolventCoulombPositivity.lean), [`LargeSExcessImpossibility.lean`](lean/Simon10A/LargeSExcessImpossibility.lean) | **Problem-defining** |
| **Exact full-L² and s-wave closures** *(Theorem 2)* | Certifies unconditional full-L² convexity across all N for Z = 1, 2 (incl. all-ℝ<sup>12</sup> He<sup>2−</sup>), all Z > 0 for N = 1, 2, N = 3..9 down to 63×–394× sharper thresholds, N = 10 down to Z ≥ 55, and the 3D spin-½ s-wave radial-monopole model for every (N, Z). | [`ConcavityChordN2.lean`](lean/Simon10A/ConcavityChordN2.lean), [`SchurRemainderN3.lean`](lean/Simon10A/SchurRemainderN3.lean), [`LaguerreConvexOrder.lean`](lean/Simon10A/LaguerreConvexOrder.lean), [`MonopoleAndAssembly.lean`](lean/Simon10A/MonopoleAndAssembly.lean) | **Problem-defining** |
| **Convex-envelope N ≤ Z decoupling** *(Theorem 1)* | Formalizes a two-copy unitary instability reduction eliminating all unbound continuum anions, decoupling neutral and cationic atoms N ≤ Z from dianions, and proving exact zero-EA equivalence and straddling-face slope bounds. | [`GlobalConvexEnvelope.lean`](lean/Simon10A/GlobalConvexEnvelope.lean), [`ZeroEAAndCentralFieldNoGo.lean`](lean/Simon10A/ZeroEAAndCentralFieldNoGo.lean) | **Foundational** |
| **Single-subshell and circular-shell convexity** *(Theorem 4)* | Certifies non-circular subshells l = 0..8 and bulk l ≤ 0.97 n without Hund's second rule alongside exhaustive circular 0 ≤ l ≤ 1081, uniform m ≤ 12 (l ≥ 1082), half-filling m = 2l + 1, and full SO(4) n = 2, pinpointing the l = 1081/1082 crossover to the Thomson sphere problem. | [`CircularShellHalfFilling.lean`](lean/Simon10A/CircularShellHalfFilling.lean) | **Subproblem-defining** |

**The Convexity Conjecture** (Simon's Problem 10A) states that the ground-state energy E(N, Z) of a non-relativistic spin-½ single-nucleus Coulomb atom is convex in electron number N: D(N, Z) := E(N − 1, Z) + E(N + 1, Z) − 2 E(N, Z) ≥ 0.

## Lean 4 proofs

Eighteen sorry-free modules live in [`lean/Simon10A/`](lean/Simon10A/) (Lean `v4.34.0`, Mathlib `v4.34.0`), providing **102 theorems and lemmas** (**81 audited via `#print axioms`** in [`lean/Verify.lean`](lean/Verify.lean)) across all eight theorem blocks:

- [`GlobalConvexEnvelope.lean`](lean/Simon10A/GlobalConvexEnvelope.lean) — Global convex-envelope reduction, strict binding at contacts, and N ≤ Z decoupling.
- [`ZeroEAAndCentralFieldNoGo.lean`](lean/Simon10A/ZeroEAAndCentralFieldNoGo.lean) — Zero-EA equivalence, straddling-face slope bound, SO(3) × SU(2) central-field A<sub>sp</sub> indefiniteness, and exact l = 12 Hund first-rule counterexample.
- [`ConcavityChordN2.lean`](lean/Simon10A/ConcavityChordN2.lean) — Concavity-chord enclosure (200 rational cells, kernel `decide`) and centre N = 2 convexity.
- [`SchurRemainderN3.lean`](lean/Simon10A/SchurRemainderN3.lean) — Abstract Hilbert-space Schur remainder and centre N = 3 assembly.
- [`LaguerreConvexOrder.lean`](lean/Simon10A/LaguerreConvexOrder.lean) — Laguerre telescoping ODE identity, sum-of-squares positivity, and finite convex-order theorems.
- [`MonopoleAndAssembly.lean`](lean/Simon10A/MonopoleAndAssembly.lean) — Unconditional N = 1 convexity, unbound-right convexity, exact 3D monopole midpoint inequality, and conditional end-to-end assembly.
- [`ClosedShellBounds.lean`](lean/Simon10A/ClosedShellBounds.lean) — Closed-shell electron count, discrete k-IMS partition, and six-term V<sub>nopair</sub> SOS positivity.
- [`AbelLayerCakeMP2.lean`](lean/Simon10A/AbelLayerCakeMP2.lean) — Exact finite Abel layer-cake telescoping, closed-shell power scaling, 3D heat-kernel global maximum at t = r²/6, and Bach Eq. 72 Cauchy–Schwarz fix.
- [`CircularShellHalfFilling.lean`](lean/Simon10A/CircularShellHalfFilling.lean) — Exact half-filling convexity D<sub>l</sub>(2l + 1) ≥ F<sup>0</sup> for circular single shells.
- [`CoulombDoublesResolvent.lean`](lean/Simon10A/CoulombDoublesResolvent.lean) — Three-line Coulomb two-electron doubles resolvent, exact constant-3 Poisson gradient, dyadic coercivity factor, and 3D TF-screened Fresnel UV cutoff.
- [`KatoCoulombPairBound.lean`](lean/Simon10A/KatoCoulombPairBound.lean) — 2×-sharper Kato–Coulomb 1/(2√μ) pair form bound, Fock kinetic domination, and pentadiagonal σ<sub>S</sub> < 1 coercivity.
- [`ThreeBlockPMHSchur.lean`](lean/Simon10A/ThreeBlockPMHSchur.lean) — Scale-invariant Hilbert-space three-block (P, M, H) α-decoupled Schur bound and Woodbury rank-1 resolvent identity.
- [`AndersonRank1HF.lean`](lean/Simon10A/AndersonRank1HF.lean) — Six-line single-impurity Anderson rank-1 Hartree–Fock convexity theorem.
- [`SpinSwapHaloBound.lean`](lean/Simon10A/SpinSwapHaloBound.lean) — SU(2)-averaged spatial spin-swap lower bound ≥ 1/3 for dianion halos.
- [`BartaExteriorBootstrap.lean`](lean/Simon10A/BartaExteriorBootstrap.lean) — Real-calculus proof of the four-line Barta exterior Dirichlet lemma, all-sector conditional-core W<sub>SR</sub> bootstrap, and Borromean Markov bounds.
- [`ResolventCoulombPositivity.lean`](lean/Simon10A/ResolventCoulombPositivity.lean) — Three-line resolvent–Coulomb anticommutator positivity, non-local Lieb multiplier identity, four-line Gauss–Wronskian subshell cap, and radial rHF Benguria–Lieb subharmonicity core.
- [`LargeSExcessImpossibility.lean`](lean/Simon10A/LargeSExcessImpossibility.lean) — Five-line proof that lim<sub>s→∞</sub> β<sub>s</sub> = 1/2 (triangle lower bound + antipodal two-cap limit) and excess-ceiling convexity reduction.
- [`ConvexityObstructions.lean`](lean/Simon10A/ConvexityObstructions.lean) — C = 3 Trotter frustration, N<sub>c</sub> ≥ 3 pair-weight borrowing no-go, ferromagnetic flat-band excess at l = 1082, and midpoint three-point Bregman nonpositivity.

Check all 18 Lean modules with [elan](https://github.com/leanprover/elan) installed:

```sh
cd lean
lake exe cache get
lake build
lake env lean Verify.lean
```

Every line of `Verify.lean` prints only Lean's three standard axioms: `[propext, Classical.choice, Quot.sound]` (or no axioms).

## Zero-float ball-arithmetic verifiers

Quantitative analytic and interval-arithmetic bounds are checked by standalone zero-float Python scripts (`AST=0`: zero float literals, zero `float()`, zero floating-point scientific imports on the proof path) using `python-flint` (`flint.arb`, `flint.acb`, `flint.fmpq`) and `sympy`.

```sh
pip install python-flint sympy numpy scipy
```

Every fast verifier runs standalone from its folder under `python3 -W error`. Exact commands, runtimes, and verdicts sit in [`scripts/README.md`](scripts/README.md), [`docs/REPRODUCE.md`](docs/REPRODUCE.md), and [`VERIFICATION.md`](VERIFICATION.md).

## Layout

| Path | Contents |
|---|---|
| [`preprint.pdf`](preprint.pdf) | Compiled preprint (CC BY 4.0). |
| [`preprint/`](preprint/) | LaTeX source (`main.tex`, `sections/*.tex`, `refs.bib`, `figures/phase_diagram.pdf`). |
| [`lean/`](lean/) | Standalone Lean 4 project (18 modules in `Simon10A/`, `Verify.lean`, `lakefile.toml`, `lean-toolchain`). |
| [`scripts/`](scripts/) | Curated standalone `AST=0` `flint.arb` verifiers, excess-charge and multianion certificate bundles, and counterexample scripts with recorded outputs. |
| [`docs/CLAIMS.md`](docs/CLAIMS.md) | Claim-by-claim verification ledger. |
| [`docs/REPRODUCE.md`](docs/REPRODUCE.md) | Exact command, runtime, and expected verdict for every Lean module and Python verifier. |
| [`docs/OPEN_PROBLEMS.md`](docs/OPEN_PROBLEMS.md) | Mathematical statements of follow-up problems isolated by this work. |
| [`VERIFICATION.md`](VERIFICATION.md) | Clean build and re-execution log for Lean 4 and all standalone scripts. |

The research, proofs, verification scripts, and Lean 4 formalizations were produced with AI research agents (primarily Gemini and Claude models) directed by the author in an iterative loop with automated verifiers and adversarial audits; see the preprint's declaration of AI use. Research artifact; not maintained and not accepting contributions.

## Citation

```bibtex
@misc{kaarelson2026convexity,
  author = {Kaarelson, Kaarel},
  title  = {The Convexity Conjecture},
  year   = {2026},
  howpublished = {Preprint},
  url    = {https://github.com/kaarelkaarelson/the-convexity-conjecture-simon10a}
}
```

## License

The code, Lean 4 proofs, scripts, and documentation in this repository are licensed under the [Apache License 2.0](LICENSE), copyright 2026 Kaarel Kaarelson. See [NOTICE](NOTICE) for third-party dependency attributions.

The preprint (`preprint.pdf` and `preprint/`) is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
