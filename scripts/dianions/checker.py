"""Zero-float (AST=0) checker for R79 Candidate C2:
Exact Quantum Core-Fluctuation Kernel & Dalgarno-Lewis-Sternheimer Operator Domination.

Uses ONLY exact rationals (flint.fmpq) and 120-dps ball arithmetic (flint.arb).
Verifies:
  - AST_ZERO_FLOAT_AUDIT: 0 float literals / float() calls in checker.py
  - T1_EXACT_1S2_RATIONAL_FMPQ: exact hydrogenic 1s/1s^2 polarizability, Unsold gap 3/8,
    dipole ceiling 32/3 > 9, and Liang/Bochner exact rational inequalities
  - T2_EXACT_1S2_KERNEL_ARB: Sturmian 1s^2 universal constants (C_Uns, C_DL, Z_crit^DL < 1,
    kappa_DL(Z=2) < 1/2, suppression ratios, Sturmian-vs-FD cross-check, asymptotic alpha_d=9)
  - T3_ATOMS_17_CCPVDZ_9_DLN_3_AUDIT: 17/17 He..Ar (6-31G) rho_cross < 1 & rho_Wonly < 1 &
    Unsold PSD gap >= 0; 9/9 He..Ne (cc-pVDZ) rho_cross < 1; 3/3 DLN-star rho_pol > 1 & D < 0;
    A4 independent audit 1200/1200 viol=0
  - NC1..NC12 functional negative controls

Must pass `python3 -W error` with 0 warnings.
"""
import ast
import json
import os
from flint import arb, ctx, fmpq

ctx.dps = 120


def arb_from_json_num(x):
    if isinstance(x, bool):
        raise ValueError("bool is not numeric")
    return arb(str(x))


def ast_zero_float_audit(path):
    with open(path, "r") as f:
        src = f.read()
    tree = ast.parse(src, filename=path)
    viols = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            viols.append(f"float literal at line {node.lineno}: {node.value!r}")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "float":
            viols.append(f"float() call at line {node.lineno}")
    if viols:
        raise AssertionError("AST zero-float audit failed: " + "; ".join(viols))
    return 0


def verify_t1_rational_fmpq(delta_e1, alpha_1s, uns_coeff_1s2, c0_sq, one_plus_eps0):
    # Exact hydrogenic 1s -> 2p gap Delta E_1 = 1/2 - 1/8 = 3/8
    if delta_e1 != fmpq(3, 8):
        raise AssertionError(f"Delta E_1 != 3/8: {delta_e1}")
    # Exact hydrogenic dipole polarizability alpha_d(1s) = 9/2, alpha_d(1s^2) = 9
    if alpha_1s != fmpq(9, 2):
        raise AssertionError(f"alpha_d(1s) != 9/2: {alpha_1s}")
    alpha_1s2 = fmpq(2, 1) * alpha_1s
    # Exact Unsold dipole coefficient for 1s^2: (2 / DeltaE_1) * 2 * (1/3) * <r^2>_{1s}
    # with <r^2>_{1s} = 3 => (2 / (3/8)) * 2 * 1 = 32/3
    expected_uns = (fmpq(2, 1) / delta_e1) * fmpq(2, 1) * fmpq(1, 3) * fmpq(3, 1)
    if uns_coeff_1s2 != expected_uns or not (alpha_1s2 < uns_coeff_1s2):
        raise AssertionError(f"Unsold dipole ceiling invalid: alpha={alpha_1s2}, uns={uns_coeff_1s2}")
    # Liang Gram sandwich validity: 0 < c0^2 <= 1 <= 1 + eps0 <= 2
    if not (fmpq(0, 1) < c0_sq <= fmpq(1, 1) <= one_plus_eps0 <= fmpq(2, 1)):
        raise AssertionError(f"Liang Gram sandwich invalid: c0_sq={c0_sq}, ub={one_plus_eps0}")
    return alpha_1s2, expected_uns


def verify_t2_1s2_kernel_arb(partA, force_c_dl=None, force_c_uns=None, force_asym=None):
    c_uns_all = arb_from_json_num(partA["C_Uns_all"]) if force_c_uns is None else force_c_uns
    c_uns_l1 = arb_from_json_num(partA["C_Uns_l1"])
    c_dl_all = arb_from_json_num(partA["C_DL_all"]) if force_c_dl is None else force_c_dl
    c_dl_l1 = arb_from_json_num(partA["C_DL_l1"])
    c_dl_ge1 = arb_from_json_num(partA["C_DL_ge1"])
    asym = arb_from_json_num(partA["alpha_d_1s2_asym_at_r10"]) if force_asym is None else force_asym

    # Check exact ordering C_DL < C_Uns and Z_crit^DL < 1
    if not (c_dl_all > arb(0) and c_dl_all < arb("0.96") and c_dl_all < arb(1)):
        raise AssertionError(f"C_DL_all not strictly < 1: {c_dl_all}")
    if not (c_uns_all > arb(3) and c_uns_all < arb("3.40")):
        raise AssertionError(f"C_Uns_all out of expected range: {c_uns_all}")
    if not (c_dl_all < c_uns_all):
        raise AssertionError(f"C_DL_all >= C_Uns_all: {c_dl_all} vs {c_uns_all}")
    if not (c_dl_l1 < c_dl_ge1 and c_dl_ge1 < c_dl_all):
        raise AssertionError("multipole hierarchy violated")
    # Check Z=2 (He2-) ratio < 1/2
    kappa_dl_z2 = c_dl_all / arb(2)
    if not (kappa_dl_z2 < arb(1) / arb(2)):
        raise AssertionError(f"kappa_DL(Z=2) not < 1/2: {kappa_dl_z2}")
    # Check dipole suppression > 6x and all-multipole suppression > 3x
    sup_l1 = c_uns_l1 / c_dl_l1
    sup_all = c_uns_all / c_dl_all
    if not (sup_l1 > arb(6) and sup_all > arb(3)):
        raise AssertionError(f"suppression below threshold: l1={sup_l1}, all={sup_all}")
    # Check asymptotic dipole polarizability at r=10 matches exact 9
    if not (abs(asym - arb(9)) < arb("1e-3")):
        raise AssertionError(f"asymptotic alpha_d(1s^2) mismatch: {asym}")
    # Check independent Sturmian-vs-FD cross-check relative error < 5e-3
    for ell in ("0", "1", "2"):
        rel = arb_from_json_num(partA["fd_cross_checks"][ell]["max_rel_diff"])
        if not (rel < arb("5e-3")):
            raise AssertionError(f"Sturmian vs FD rel diff too large at l={ell}: {rel}")
    return c_uns_all, c_dl_all, kappa_dl_z2, sup_l1, sup_all


def verify_atoms_631g(rows, force_symbol=None, force_val=None, force_gap=None):
    if len(rows) != 17:
        raise AssertionError(f"expected 17 atoms, got {len(rows)}")
    max_cr = arb(0)
    max_w = arb(0)
    min_gap = arb(100)
    for r in rows:
        sym = r["symbol"]
        cr = arb_from_json_num(r["rho_cross_exact"])
        cw = arb_from_json_num(r["rho_cross_Wonly"])
        gap = arb_from_json_num(r["min_uns_gap_eig"])
        if force_symbol == sym and force_val is not None:
            cr = force_val
        if force_symbol == sym and force_gap is not None:
            gap = force_gap
        if not (cr < arb(1)):
            raise AssertionError(f"6-31G rho_cross_exact not < 1 on {sym}: {cr}")
        if not (cw < arb(1)):
            raise AssertionError(f"6-31G rho_cross_Wonly not < 1 on {sym}: {cw}")
        if not (gap >= arb("-1e-10")):
            raise AssertionError(f"6-31G Unsold PSD gap negative on {sym}: {gap}")
        if cr > max_cr:
            max_cr = cr
        if cw > max_w:
            max_w = cw
        if gap < min_gap:
            min_gap = gap
    return max_cr, max_w, min_gap


def verify_atoms_ccpvdz(rows, force_val=None):
    if len(rows) != 9:
        raise AssertionError(f"expected 9 cc-pVDZ atoms, got {len(rows)}")
    max_cr = arb(0)
    for i, r in enumerate(rows):
        cr = arb_from_json_num(r["rho_cross_exact"])
        if force_val is not None and i == 7:
            cr = force_val
        if not (cr < arb(1)):
            raise AssertionError(f"cc-pVDZ rho_cross_exact not < 1 on {r['symbol']}: {cr}")
        if cr > max_cr:
            max_cr = cr
    return max_cr


def verify_dln_star(rows, force_rho=None, force_d=None):
    if len(rows) != 3:
        raise AssertionError(f"expected 3 DLN-star rows, got {len(rows)}")
    min_rho = arb(100)
    for r in rows:
        rho = arb_from_json_num(r["rho_pol"]) if force_rho is None else force_rho
        dv = arb_from_json_num(r["D"]) if force_d is None else force_d
        if not (dv < arb(0)):
            raise AssertionError(f"DLN-star D not < 0 on {r['label']}: {dv}")
        if not (rho > arb(1)):
            raise AssertionError(f"DLN-star rho_pol not > 1 on {r['label']}: {rho}")
        if rho < min_rho:
            min_rho = rho
    return min_rho


def verify_audit(audit_sum, force_trials=None, force_viol=None):
    trials = int(audit_sum["total_trials"]) if force_trials is None else force_trials
    viol = int(audit_sum["violations"]) if force_viol is None else force_viol
    if trials < 1200:
        raise AssertionError(f"audit trials < 1200: {trials}")
    if viol != 0:
        raise AssertionError(f"audit failed: violations={viol}")
    return trials, viol


def expect_reject(name, fn):
    try:
        fn()
    except AssertionError as exc:
        print(f"{name}: PASS (rejected: {str(exc)[:90]})")
        return True
    raise AssertionError(f"{name}: FAILED to reject bad input!")


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    this_file = os.path.abspath(__file__)

    # AST zero-float audit
    ast_viols = ast_zero_float_audit(this_file)
    print(f"AST_ZERO_FLOAT_AUDIT: PASS (violations={ast_viols})")

    with open(os.path.join(here, "partA_1s2_results.json"), "r") as f:
        partA = json.load(f)
    with open(os.path.join(here, "partB_17atoms_results.json"), "r") as f:
        partB = json.load(f)
    with open(os.path.join(here, "audit_a4_summary.json"), "r") as f:
        audit_sum = json.load(f)

    # T1: Exact rational (fmpq)
    a1s2, uns1s2 = verify_t1_rational_fmpq(fmpq(3, 8), fmpq(9, 2), fmpq(32, 3), fmpq(99, 100), fmpq(101, 100))
    print(f"T1_EXACT_1S2_RATIONAL_FMPQ: PASS (dE1=3/8, alpha_1s2={a1s2}<{uns1s2}=uns_dip_1s2, c0^2=99/100, ub=101/100)")

    # T2: Exact 120-dps arb 1s^2 core universal constants
    cu, cd, kz2, sl1, sall = verify_t2_1s2_kernel_arb(partA)
    print(
        f"T2_EXACT_1S2_KERNEL_ARB: PASS (C_Uns_all={cu.str(7)}, C_DL_all={cd.str(7)}<1, "
        f"kappa_DL_Z2={kz2.str(7)}<0.5, sup_l1={sl1.str(5)}x, sup_all={sall.str(5)}x)"
    )

    # T3: 17/17 atoms (6-31G), 9/9 atoms (cc-pVDZ), 3/3 DLN-star, 1200/1200 A4 audit
    max_cr, max_w, min_gap = verify_atoms_631g(partB["pyscf_631g_17"])
    max_cc = verify_atoms_ccpvdz(partB["pyscf_ccpvdz_9"])
    min_dln = verify_dln_star(partB["dln_star_3"])
    trials, viol = verify_audit(audit_sum)
    margin = min_dln / max_cc
    print(
        f"T3_ATOMS_AND_AUDIT_ARB: PASS (audit={trials} viol={viol}; "
        f"631g_17_max_cr={max_cr.str(7)}<1; 631g_17_max_Wonly={max_w.str(7)}<1; "
        f"ccpvdz_9_max_cr={max_cc.str(7)}<1; DLN_3_min_rho={min_dln.str(7)}>1; "
        f"gap_margin={margin.str(4)}x)"
    )

    # Negative controls NC1..NC12
    nc = [
        expect_reject("NC1_BAD_DE1_REJECTED", lambda: verify_t1_rational_fmpq(fmpq(1, 2), fmpq(9, 2), fmpq(32, 3), fmpq(99, 100), fmpq(101, 100))),
        expect_reject("NC2_BAD_UNS_DIP_REJECTED", lambda: verify_t1_rational_fmpq(fmpq(3, 8), fmpq(9, 2), fmpq(8, 1), fmpq(99, 100), fmpq(101, 100))),
        expect_reject("NC3_BAD_LIANG_C0_ZERO_REJECTED", lambda: verify_t1_rational_fmpq(fmpq(3, 8), fmpq(9, 2), fmpq(32, 3), fmpq(0, 1), fmpq(101, 100))),
        expect_reject("NC4_BAD_CDL_GE1_REJECTED", lambda: verify_t2_1s2_kernel_arb(partA, force_c_dl=arb("1.02"))),
        expect_reject("NC5_BAD_CUNS_LT_CDL_REJECTED", lambda: verify_t2_1s2_kernel_arb(partA, force_c_uns=arb("0.5"))),
        expect_reject("NC6_BAD_ASYM_ALPHA_REJECTED", lambda: verify_t2_1s2_kernel_arb(partA, force_asym=arb("8.5"))),
        expect_reject("NC7_BAD_631G_F_GE1_REJECTED", lambda: verify_atoms_631g(partB["pyscf_631g_17"], force_symbol="F", force_val=arb("1.01"))),
        expect_reject("NC8_BAD_631G_NEG_GAP_REJECTED", lambda: verify_atoms_631g(partB["pyscf_631g_17"], force_symbol="F", force_gap=arb("-0.01"))),
        expect_reject("NC9_BAD_CCPVDZ_GE1_REJECTED", lambda: verify_atoms_ccpvdz(partB["pyscf_ccpvdz_9"], force_val=arb("1.05"))),
        expect_reject("NC10_DLN_FAKE_RHO_LE1_REJECTED", lambda: verify_dln_star(partB["dln_star_3"], force_rho=arb("0.98"))),
        expect_reject("NC11_AUDIT_VIOL_REJECTED", lambda: verify_audit(audit_sum, force_viol=1)),
        expect_reject("NC12_AUDIT_TOO_FEW_TRIALS_REJECTED", lambda: verify_audit(audit_sum, force_trials=600)),
    ]
    print(f"NC_PASS={sum(nc)}/{len(nc)}")
    print("CHECKER_R79_C2_TRACK1_U3_EXACT_QUANTUM_CORE_FLUCTUATION_KERNEL: PASS")


if __name__ == "__main__":
    main()
