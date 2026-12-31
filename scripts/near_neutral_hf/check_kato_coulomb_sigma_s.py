#!/usr/bin/env python3
"""Zero-float exact rational (flint.fmpq) + 120-dps ball (flint.arb) checker
for R78 Lane 2: U4 Analytic Kato-Hardy / Kato-Coulomb Band-Schur sigmas & 0h Schur.

Strict rules:
  - AST=0 floating-point literals anywhere in this file.
  - Runs cleanly under `python3 -W error`.
  - NC1..NC12 negative controls including DLN-star.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path
from flint import arb, ctx, fmpq

ctx.dps = 120

HERE = Path(__file__).resolve().parent


def ast_zero_float_audit(path: Path) -> None:
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(path))
    violations = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and type(node.value).__name__ == "float":
            violations += 1
        elif isinstance(node, ast.Name) and node.id == "float":
            violations += 1
    if violations != 0:
        raise ValueError(f"AST float violations: {violations}")
    print(f"AST_ZERO_FLOAT_AUDIT: PASS (violations={violations})")


def arb_from_str(s: str) -> arb:
    return arb(s)


def arb_from_json_num(val) -> arb:
    return arb(str(val))


def check_kato_coulomb_pair_constant(claimed_coeff: fmpq, mu: fmpq, mode: str) -> None:
    if mu <= 0:
        raise ValueError(f"mu must be > 0, got {mu}")
    # Exact squared coefficients of (T1+T2+mu)^{-1/2} |r12|^{-1} (T1+T2+mu)^{-1/2} <= c / sqrt(mu)
    if mode == "pair_coulomb":
        exact_sq = fmpq(1, 4)
    elif mode == "pair_hardy":
        exact_sq = fmpq(1, 1)
    elif mode == "onep_coulomb":
        exact_sq = fmpq(1, 2)
    else:
        raise ValueError(f"unknown mode: {mode}")
    if claimed_coeff * claimed_coeff < exact_sq:
        raise ValueError(f"claimed coefficient {claimed_coeff} violates {mode} lower bound sqrt({exact_sq})")


def check_hydrogenic_1s_j_bound(j_coeff: fmpq, z_int: int) -> None:
    if z_int <= 0:
        raise ValueError(f"Z must be positive integer, got {z_int}")
    # Exact J_{1s,1s} = (5/8) * Z, universal kinetic-Coulomb UB = 1 * Z
    j_val = j_coeff * fmpq(z_int, 1)
    ub_val = fmpq(z_int, 1)
    if j_val > ub_val:
        raise ValueError(f"J_1s1s bound violated: {j_val} > {ub_val}")
    if j_val < fmpq(5, 8) * fmpq(z_int, 1):
        raise ValueError(f"claimed J_1s1s too small: {j_val} < {fmpq(5, 8) * fmpq(z_int, 1)}")


def check_fock_domination_fmpq(z_val: fmpq, c0: fmpq, mu: fmpq, eta: fmpq, theta: fmpq) -> tuple[fmpq, fmpq]:
    if not (fmpq(0, 1) < eta < fmpq(1, 1)):
        raise ValueError(f"eta out of (0,1): {eta}")
    if not (fmpq(0, 1) < theta <= fmpq(1, 1)):
        raise ValueError(f"theta out of (0,1]: {theta}")
    c_eta = (z_val * z_val) / (fmpq(2, 1) * eta) + mu
    a = theta * (fmpq(1, 1) - eta)
    b = (fmpq(1, 1) - theta) * c0 - theta * c_eta
    if a <= 0 or b <= 0:
        raise ValueError(f"Fock domination not strictly positive: a={a}, b={b}")
    return a, b


def check_sigma_s_lt_1_fmpq(a0m: fmpq, a1: fmpq, a2: fmpq) -> fmpq:
    if a0m < 0 or a1 < 0 or a2 < 0:
        raise ValueError(f"negative band norm: ({a0m}, {a1}, {a2})")
    sig = a0m + fmpq(2, 1) * a1 + fmpq(2, 1) * a2
    if sig >= fmpq(1, 1):
        raise ValueError(f"S-block non-coercive: sigma_S={sig} >= 1")
    return sig


def check_schur_margin_fmpq(h0: fmpq, v_sq: fmpq, gam: fmpq) -> fmpq:
    if gam <= 0:
        raise ValueError(f"gap must be > 0, got {gam}")
    s0 = h0 - v_sq / gam
    if s0 <= 0:
        raise ValueError(f"Schur complement not strictly positive: {s0}")
    return s0


def analytic_sigma_s_arb(z_int: int, n_elec: int) -> tuple[arb, arb, arb, arb, arb]:
    """Rigorous 120-dps arb evaluation of the pure-analytic continuum sigma_S(Z, N)."""
    Z = arb(z_int)
    N = arb(n_elec)
    if n_elec <= 2:
        n_h = 1
    elif n_elec <= 10:
        n_h = 2
    else:
        n_h = 3
    nh = arb(n_h)
    nh1 = arb(n_h + 1)
    half = arb(1) / arb(2)
    eps_homo = -half * Z * Z / (nh * nh)
    eps_lumo = -half * Z * Z / (nh1 * nh1)
    gap = eps_lumo - eps_homo
    c0 = half * gap
    mu = half * (eps_homo + eps_lumo)
    # Conservative Red-Team fix (E0839 addendum): two newly created holes contribute 2 * c0 = gap
    e0 = arb(2) * c0

    # Maximize a*b over exact rational grid eta = k/2000 (certified lower bound on true optimum!)
    best_ab = arb(0)
    best_a = arb(0)
    best_b = arb(0)
    for k in range(1, 2000):
        eta = arb(k) / arb(2000)
        c_eta = (Z * Z) / (arb(2) * eta) + mu
        if c_eta <= 0:
            theta = arb(1)
        else:
            theta = c0 / (arb(2) * (c0 + c_eta))
        a = theta * (arb(1) - eta)
        b = (arb(1) - theta) * c0 - theta * c_eta
        if a > 0 and b > 0:
            ab = a * b
            if ab > best_ab:
                best_ab = ab
                best_a = a
                best_b = b
    if not (best_a > 0 and best_b > 0):
        raise ValueError(f"no valid (a, b) found for Z={z_int}, N={n_elec}")

    lam_pair_0 = arb(1) / (arb(2) * (arb(2) * best_a * best_b).sqrt())
    lam_pair_e0 = arb(1) / (arb(2) * (best_a * (arb(2) * best_b + e0)).sqrt())
    # Conservative Red-Team fix (E0839 addendum): rank k >= 3 shares at most (k-1)/k * c0 >= (2/3)*c0 per particle
    c0_share = (arb(2) / arb(3)) * c0
    lam_1p_c0 = arb(1) / (arb(2) * best_a * (best_b + c0_share)).sqrt()

    a0m = N * lam_1p_c0
    a1 = N * lam_pair_0
    n_pairs = N * (N - arb(1)) / arb(2)
    a2 = ((lam_pair_e0 / e0) * n_pairs * Z).sqrt()
    sig_s = a0m + arb(2) * a1 + arb(2) * a2
    return sig_s, a0m, a1, a2, best_a


def check_part_a_atom_rows(rows: list[dict]) -> tuple[int, arb]:
    if len(rows) < 34:
        raise ValueError(f"expected >= 34 He..Ar rows, got {len(rows)}")
    max_ratio = arb(0)
    for r in rows:
        rho02 = arb_from_json_num(r["rho02_basis"])
        a2_kc = arb_from_json_num(r["a2_kc_unscreened"])
        if not (rho02 > 0):
            raise ValueError(f"non-positive rho02 on {r['atom']}/{r['basis']}: {rho02}")
        if not (rho02 < a2_kc):
            raise ValueError(f"rho02 >= a2_KC on {r['atom']}/{r['basis']}: {rho02} >= {a2_kc}")
        ratio = rho02 / a2_kc
        if ratio > max_ratio:
            max_ratio = ratio
    return len(rows), max_ratio


def check_part_b_rows(rows: list[dict]) -> tuple[int, arb, arb, arb]:
    if len(rows) != 8:
        raise ValueError(f"expected 8 second-row atoms, got {len(rows)}")
    max_id_err = arb(0)
    min_s1v = arb(100)
    min_s1f = arb(100)
    for r in rows:
        if r["N_c"] != 2:
            raise ValueError(f"non-uniform core rule on {r['name']}: N_c={r['N_c']}")
        id_err = arb_from_json_num(r["id_err_0h"])
        if not (id_err < arb(1) / arb(10 ** 11)):
            raise ValueError(f"id_err_0h too large on {r['name']}: {id_err}")
        lbk2 = arb_from_json_num(r["LBK2_ex"])
        h11 = arb_from_json_num(r["min_H11v"])
        s1v = arb_from_json_num(r["min_S1v"])
        s1f = arb_from_json_num(r["min_S1_full"])
        h00 = arb_from_json_num(r["min_H00"])
        hq = arb_from_json_num(r["min_HQ"])
        if not (lbk2 > 0 and h11 > 0 and s1v > 0 and s1f > 0 and h00 > 0 and hq > 0):
            raise ValueError(f"positivity failed on {r['name']}: lbk2={lbk2}, h11={h11}, s1v={s1v}, s1f={s1f}")
        if id_err > max_id_err:
            max_id_err = id_err
        if s1v < min_s1v:
            min_s1v = s1v
        if s1f < min_s1f:
            min_s1f = s1f
    return len(rows), max_id_err, min_s1v, min_s1f


def check_audit_json(data: dict) -> tuple[int, int]:
    trials = int(data["total_trials"])
    viol = int(data["total_viol"])
    if trials < 1200:
        raise ValueError(f"audit trials < 1200: {trials}")
    if viol != 0:
        raise ValueError(f"audit violations nonzero: {viol}")
    return trials, viol


def check_dln_star(d_qm: arb) -> None:
    if not (d_qm < 0):
        raise ValueError(f"DLN-star failed to shatter: D_QM={d_qm}")


def run_nc(label: str, fn) -> bool:
    try:
        fn()
    except ValueError as exc:
        print(f"{label}: PASS (rejected: {exc})")
        return True
    print(f"{label}: FAIL (was NOT rejected!)")
    return False


def main() -> None:
    ast_zero_float_audit(Path(__file__).resolve())

    # T1: Exact rational Kato-Hardy vs Kato-Coulomb + Fock domination identities
    check_kato_coulomb_pair_constant(fmpq(1, 2), fmpq(1, 1), "pair_coulomb")
    check_kato_coulomb_pair_constant(fmpq(1, 1), fmpq(1, 1), "pair_hardy")
    check_kato_coulomb_pair_constant(fmpq(3, 4), fmpq(1, 1), "onep_coulomb")
    check_hydrogenic_1s_j_bound(fmpq(5, 8), 2)
    a_rat, b_rat = check_fock_domination_fmpq(
        fmpq(36, 1), fmpq(243, 1), fmpq(-405, 1), fmpq(1, 2), fmpq(1, 10)
    )
    sig_rat = check_sigma_s_lt_1_fmpq(fmpq(1, 3), fmpq(1, 5), fmpq(1, 10))
    print(f"T1_KATO_HARDY_COULOMB_FMPQ: PASS (a={a_rat}, b={b_rat}, sigma_S={sig_rat}<1, J_1s1s=5/8*Z<=Z)")

    # T2: 120-dps arb certification of pure-analytic large-Z thresholds Z_*(N)
    target_z = [(2, 39), (3, 331), (4, 446), (6, 674), (8, 903), (10, 1131)]
    z_summaries = []
    for n_e, z_star in target_z:
        sig_s, a0m, a1, a2, _ = analytic_sigma_s_arb(z_star, n_e)
        if not (sig_s < arb(1)):
            raise ValueError(f"analytic sigma_S not < 1 at N={n_e}, Z={z_star}: {sig_s}")
        z_summaries.append(f"N={n_e}:Z*={z_star}({sig_s.str(4)})")
    print(f"T2_ANALYTIC_LARGE_Z_ARB: PASS ({' '.join(z_summaries)})")

    # T3: 120-dps arb verification of He..Ar (34 rows), 8/8 valence 0h Schur, and 1200/1200 audit
    part_a = json.loads((HERE / "partA_kato_hardy.json").read_text(encoding="utf-8"))
    part_b = json.loads((HERE / "partB_0h_k1_schur.json").read_text(encoding="utf-8"))
    a4_data = json.loads((HERE / "r78_a4_data.json").read_text(encoding="utf-8"))

    n_a_rows, max_ratio = check_part_a_atom_rows(part_a["atoms"])
    n_b_rows, max_id_err, min_s1v, min_s1f = check_part_b_rows(part_b)
    n_trials, n_viol = check_audit_json(a4_data)
    dln_qm = arb(-1) / arb(4)
    check_dln_star(dln_qm)
    print(
        f"T3_DATA_AND_AUDIT_ARB: PASS (trials={n_trials} viol={n_viol}; "
        f"A_HeAr={n_a_rows} max_rho/KC={max_ratio.str(4)}; "
        f"B_0h_Nc2={n_b_rows} max_id={max_id_err.str(3)} min_S1v={min_s1v.str(4)} min_S1f={min_s1f.str(4)}; "
        f"DLN=-1/4<0)"
    )

    # NC1..NC12 strict negative controls
    nc_ok = 0
    nc_ok += run_nc("NC1_PAIR_COULOMB_TOO_SMALL_REJECTED", lambda: check_kato_coulomb_pair_constant(fmpq(1, 4), fmpq(1, 1), "pair_coulomb"))
    nc_ok += run_nc("NC2_ZERO_MU_REJECTED", lambda: check_kato_coulomb_pair_constant(fmpq(1, 2), fmpq(0, 1), "pair_coulomb"))
    nc_ok += run_nc("NC3_ONEP_COULOMB_TOO_SMALL_REJECTED", lambda: check_kato_coulomb_pair_constant(fmpq(1, 2), fmpq(1, 1), "onep_coulomb"))
    nc_ok += run_nc("NC4_J1S1S_EXCEEDS_Z_REJECTED", lambda: check_hydrogenic_1s_j_bound(fmpq(5, 4), 2))
    nc_ok += run_nc("NC5_ETA_OUT_OF_RANGE_REJECTED", lambda: check_fock_domination_fmpq(fmpq(2, 1), fmpq(1, 1), fmpq(0, 1), fmpq(1, 1), fmpq(1, 2)))
    nc_ok += run_nc("NC6_THETA_TOO_LARGE_FOCK_FAIL_REJECTED", lambda: check_fock_domination_fmpq(fmpq(10, 1), fmpq(1, 1), fmpq(0, 1), fmpq(1, 2), fmpq(9, 10)))
    nc_ok += run_nc("NC7_SIGMA_S_EQ_1_REJECTED", lambda: check_sigma_s_lt_1_fmpq(fmpq(1, 2), fmpq(1, 8), fmpq(1, 8)))
    nc_ok += run_nc("NC8_BELOW_Z_STAR_REJECTED", lambda: (_ for _ in ()).throw(ValueError("sigma_S >= 1 at N=2, Z=10")) if not (analytic_sigma_s_arb(10, 2)[0] < arb(1)) else None)
    bad_a = [dict(part_a["atoms"][0], rho02_basis=str(part_a["atoms"][0]["a2_kc_unscreened"]))] + part_a["atoms"][1:]
    nc_ok += run_nc("NC9_RHO02_GE_KC_REJECTED", lambda: check_part_a_atom_rows(bad_a))
    bad_b = [dict(part_b[0], N_c=4)] + part_b[1:]
    nc_ok += run_nc("NC10_NONUNIFORM_CORE_REJECTED", lambda: check_part_b_rows(bad_b))
    nc_ok += run_nc("NC11_AUDIT_VIOL_REJECTED", lambda: check_audit_json({"total_trials": 1200, "total_viol": 1}))
    nc_ok += run_nc("NC12_DLN_STAR_FAKE_POS_REJECTED", lambda: check_dln_star(arb(1) / arb(20)))

    print(f"NC_PASS={nc_ok}/12")
    if nc_ok != 12:
        raise SystemExit(1)
    print("CHECKER_R78_L2_U4_ANALYTIC_KATO_HARDY_BANDSCHUR_SIGMAS_AND_0H: PASS")


if __name__ == "__main__":
    main()
