# Reproducibility Guide

Every Lean 4 module and standalone Python verifier can be reproduced from a clean clone.

## Prerequisites

- **Lean 4:** `elan` with toolchain `leanprover/lean4:v4.34.0` (automatically read from `lean/lean-toolchain`).
- **Python 3.11+:** `pip install python-flint sympy numpy scipy`.

## 1. Lean 4 verification (~1–2 minutes with Mathlib cache)

```sh
cd lean
lake exe cache get
lake build
lake env lean Verify.lean
```

**Expected output:** Zero errors, zero `sorry`, and all 81 `#print axioms` lines across the 18 modules print only `[propext, Classical.choice, Quot.sound]` (or no axioms).

## 2. Fast standalone zero-float verifiers and counterexamples (all under `python3 -W error`)

Run each command from its directory (or from repo root as shown):

| Script | Claim verified | Typical runtime | Expected verdict |
|---|---|---:|---|
| `scripts/convex_envelope_and_base/cert_r113_l5.py` | Theorem 1 & 7: SU(2)-averaged spin-swap halo bound (`fmpq 1/3`) | `0.1s` | `ALL CHECKS PASSED` |
| `scripts/convex_envelope_and_base/check_z12_weighted_lo.py` | Theorem 2: Z = 1, 2 (all N) and N = 2 (Z ≥ 40) | `0.5s` | `PASS` |
| `scripts/convex_envelope_and_base/check_n3_low_z.py` | Theorem 2: N = 3 full L² on Z ∈ (0, 2] (`36,421` leaves) | `~35s` | `PASS` (`eps_min=0.030403`) |
| `scripts/low_n_full_l2/check_n3_z250.py` | Theorem 2: N = 3 full L² on Z ≥ 250 | `0.3s` | `PASS` (`12/12` NCs) |
| `scripts/low_n_full_l2/master_u5_complete.py` | Theorem 2: N = 4..9 full L² on [44..228, ∞) | `~15s` | `PASS` (`12/12` NCs) |
| `scripts/low_n_full_l2/heavylo26/checker.py` | Theorem 2: N = 10 full L² down to Z ≥ 55 (Palsson 2026 C<sub>LO</sub> = 1.4508) | `~25s` | `PASS` |
| `scripts/closed_shells/checker.py` | Theorem 3: All-n<sub>F</sub> closed shells Z ≥ 266.251 N<sub>c</sub><sup>4/3</sup> | `0.6s` | `PASS` (`32/32` NCs) |
| `scripts/open_subshells/check_all_n_energy_and_qstrip.py` | Theorem 3: All-N energy bound (Z ≥ 97.186 N<sup>4/3</sup>) and Q-strip | `0.6s` | `PASS` (`16/16` NCs) |
| `scripts/open_subshells/check_alkali_infinite_family.py` | Theorem 3: Infinite-family alkali open-shell theorem | `5.0s` | `CROSSMIX PASS` (`15/15` NCs) |
| `scripts/core_splitting/check_o2_mp2_alln.py` | Theorem 3: Core-splitting off-diagonal exchange (n ≥ 500) | `0.7s` | `PASS` (`28/28` NCs) |
| `scripts/core_splitting/check_o4_pure_core_gap.py` | Theorem 3: Pure core-gap positivity (l ≥ 4 and l ≤ 3 tails) | `1.3s` | `PASS` (`30/30` NCs) |
| `scripts/open_subshells/checker.py` | Theorem 3: Single-electron/hole subshells (n ≤ 8, all-n Layzer) | `1.1s` | `PASS` (`29/29` NCs) |
| `scripts/circular_shells/checker.py` | Theorem 4: Circular shells 0 ≤ l ≤ 1081 and `erf`-split m ≤ 12 | `1.8s` | `PASS` (`8/8` NCs) |
| `scripts/circular_shells/check_subshell_conv.py` | Theorem 4: All-l non-circular single subshells (l = 0..8, bulk l ≤ 0.97 n − 0.5) | `140s` | `SUBSHELLCONV PASS` (`15/15` NCs) |
| `scripts/circular_shells/check_circular_sub.py` | Theorem 4: Universal 2-RDM single-subshell floor ≥ 7/9 F<sup>0</sup> | `~10s` | `PASS` |
| `scripts/near_neutral_hf/check_perthame_vega_multiscale.py` | Theorem 5: 3D HF ceiling, Perthame–Vega, multi-scale virial | `0.2s` | `PASS` (`37/37` NCs) |
| `scripts/near_neutral_hf/check_dyadic_p47b.py` | Theorem 5: Dyadic energy-shell core coercivity to o(Z<sup>1/6</sup>) | `0.1s` | `PASS` (`26/26` NCs) |
| `scripts/near_neutral_hf/check_o2_outer_o7_o5.py` | Theorem 5: Spectral split, outer-region LT, strong-cation virtual closure | `0.1s` | `PASS` (`36/36` NCs) |
| `scripts/near_neutral_hf/check_3block_pmh_schur.py` | Theorem 5: Three-block (P, M, H) scale-invariant Schur theorem | `0.4s` | `PASS` (`18/18` NCs) |
| `scripts/near_neutral_hf/check_kato_coulomb_sigma_s.py` | Theorem 5: 2×-sharper Kato–Coulomb 1/(2√μ) and σ<sub>S</sub> < 1 | `0.3s` | `PASS` (`12/12` NCs) |
| `scripts/near_neutral_hf/check_coulomb_resolvent.py` | Theorem 5: 3-line Coulomb two-electron doubles resolvent | `0.02s` | `PASS` (`22/22` NCs) |
| `scripts/hartree_fock/check_hf_i1_and_jhh_floor.py` | Theorem 6: Uniform I<sub>1</sub><sup>HF</sup> ≥ c<sub>0</sub> and J<sub>hh</sub> ≥ c<sub>J</sub> (1 ≤ N ≤ Z) | `0.05s` | `PASS` (`20/20` NCs) |
| `scripts/hartree_fock/check_ghf_uniqueness.py` | Theorem 6: Global GHF uniqueness (N = 2, 4, 10) and D<sup>UHF</sup>(3, Z) > 0 | `0.4s` | `PASS` (`18/18` NCs) |
| `scripts/hartree_fock/check_heavy_coord_hf.py` | Theorem 6: Global GHF uniqueness for N = 2 down to Z > 1.49214 | `8.8s` | `HEAVY_COORD PASS` (`12/12` NCs) |
| `scripts/hartree_fock/check_ell0_concavity_virial.py` | Theorem 6: Exact l = 0 concavity/virial and Thouless stabilization | `1.5s` | `PASS` (`12/12` NCs) |
| `scripts/excess_charge/excess25/checker.py` | Theorem 7: Global ceiling N<sub>c</sub>(Z) < 1.092181 Z + 5.90231 (beats HPS on 997/997 Z) | `13s` | `EXCESS25 PASS` (`14/14` NCs) |
| `scripts/excess_charge/check_conformal_s4.py` | Theorem 7: Unitary 3D Kelvin inversion on S⁴ (zero Z<sup>1/3</sup> error) | `~5s` | `PASS` |
| `scripts/excess_charge/verify_s4_psd_exact.py` | Theorem 7 & 8: Exact-rational S⁴ PSD verification and HPS Remark 4.6 s = 6 disproof | `~3s` | `PASS` |
| `scripts/excess_charge/weakmono_be3_b3/checker.py` | Theorem 7: Be<sup>3−</sup>, B<sup>3−</sup> non-binding and 48/48 Z ∈ [3, 50] records | `~15s` | `PASS` |
| `scripts/excess_charge/anion2/checker.py` | Theorem 7: Exact-rational records at Z = 9, 10, 13, 14, 18, 22, 26 | `~5s` | `PASS` |
| `scripts/excess_charge/paulianion/checker.py` | Theorem 7: Exact-rational Pauli-anion records across Z = 15..50 | `~15s` | `PASS` |
| `scripts/dianions/checker.py` | Theorem 7: Exact 1s² Dalgarno–Lewis kernel (Z<sub>crit</sub><sup>DL</sup> = 0.935) | `0.5s` | `PASS` (`12/12` NCs) |
| `scripts/dianions/check_barta_exterior_bootstrap.py` | Theorem 7: 4-line Barta exterior Dirichlet lemma (38.2× tail drop) | `0.5s` | `PASS` (`12/12` NCs) |
| `scripts/obstructions/gate1_verify_c3_counterexample.py` | Theorem 8: C = 3 radial-monopole disproof (D(5) = −0.048506) | `0.2s` | `D(5) = -0.048506` |
| `scripts/obstructions/gate1_check_coulomb_and_exactness.py` | Theorem 8: Pure-Coulomb C = 3 disproof (D(2) = −6.20 × 10<sup>−5</sup>) | `0.3s` | `D(2) = -6.1979e-5` |
| `scripts/obstructions/check_fermi_pseudopotential_cex.py` | Theorem 8: 2e Fermi-pseudopotential CEX (F<sub>trip</sub> > 0, ⟨r<sup>−1</sup>⟩/J<sub>hh</sub> → ∞) | `~100s` | Diverging ⟨r<sup>−1</sup>⟩/J<sub>hh</sub> |

## 3. Longer full-box and asymptotic ball-arithmetic replays (recorded outputs included)

- `scripts/core_splitting/check_o1_q232_asymp.py` (`140-dps arb` off-diagonal Q<sub>2,32</sub> dual bound across all n ≥ 200,000 and 4 ≤ a<sub>F</sub> ≤ n − 2 plus a<sub>F</sub> = 0 for all n ≥ 17, `~22 min`, `32/32` NCs; recorded output in `o1_q232_out.txt`).
- `scripts/dianions/multianion_c3_s5_ca6_sc6/checker.py` (`504,851` `133-bit arb` boxes certifying C<sup>3−</sup>, S<sup>5−</sup>, Ca<sup>6−</sup>, Sc<sup>6−</sup> non-binding; recorded output in `checker_out.txt`).
- `scripts/dianions/helium_dianion_continuum_sos/checker.py` (`256-bit arb` all-ℝ<sup>12</sup> He<sup>2−</sup> non-binding SOS proof, `~5.5 min`; recorded output in `checker_out.txt`).

## 4. Building `preprint.pdf`

```sh
cd preprint
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```
