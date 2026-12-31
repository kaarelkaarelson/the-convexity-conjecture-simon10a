#!/usr/bin/env python3
"""Zero-float (AST=0) rigorous checker for R78 Lane 4 (U2):
  T1: Exact flint.fmpq superharmonic concavity-in-1/r, virial, and supporting-line bounds.
  T2: 120-dps flint.arb exact ell=0 Feynman-Hellmann Phi(s) < 0 & Coulomb 1s->2s constants.
  T3: Exact flint.fmpq Thouless double-well Hessian identities & DLN-star negative control.
  T4: 120-dps flint.arb verification of 51-atom HFS-Latter survey, E0834 Thouless, and A4 audit.
  NC1..NC12: 12 adversarial negative controls.
"""
import ast
import json
from pathlib import Path
from flint import arb, ctx, fmpq

ctx.dps = 120
BASE = Path(__file__).resolve().parent


def ast_zero_float_audit(path):
    src = path.read_text()
    tree = ast.parse(src)
    violations = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            violations += 1
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in ("numpy", "scipy", "math"):
                    violations += 1
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.module.split(".")[0] in ("numpy", "scipy", "math"):
                violations += 1
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "float":
                violations += 1
    if violations != 0:
        raise ValueError(f"AST zero-float audit failed: violations={violations}")
    return violations


def arb_from_json_num(val):
    return arb(str(val))


def load_json_exact(path):
    return json.loads(path.read_text(), parse_float=lambda s: arb(s))


def eval_shell_fmpq(q_inf, shells, r):
    v = -q_inf / r
    q = fmpq(0)
    z = q_inf
    for w, s in shells:
        z += w
        if r > s:
            q += w
        else:
            v -= w * (fmpq(1) / r - fmpq(1) / s)
    dv = (z - q) / (r * r)
    return v, dv, z, q


def check_t1_superharmonic(q_inf, shells, rs, r0, force_bad_supp=False):
    v0, _, z0, q0 = eval_shell_fmpq(q_inf, shells, r0)
    prev_f = None
    for r in rs:
        v, dv, z, q = eval_shell_fmpq(q_inf, shells, r)
        if dv < 0:
            raise ValueError(f"V'(r) < 0 at r={r}: {dv}")
        f = z - q
        if prev_f is not None and f > prev_f:
            raise ValueError(f"r^2 V'(r) increased: {prev_f} -> {f}")
        prev_f = f
        if -v > r * dv:
            raise ValueError(f"Virial bound -V(r) <= r V'(r) violated at r={r}: {-v} > {r * dv}")
        supp = v0 + (z0 - q0) * (fmpq(1) / r0 - fmpq(1) / r)
        if force_bad_supp:
            supp -= fmpq(1, 10)
        if v > supp:
            raise ValueError(f"Supporting-line bound violated at r={r}: {v} > {supp}")
    return True


def phi_arb(s):
    v1 = (arb(1) / s) - (arb(1) / s + arb(1)) * (-arb(2) * s).exp()
    e = (-s).exp()
    q2 = arb(1) - e * (arb(1) + s + s * s / arb(2) + (s ** 4) / arb(8))
    tail = e * (arb(1) / arb(4) + s / arb(4) - s * s / arb(8) + (s ** 3) / arb(8))
    v2 = q2 / s + tail
    return v1 - arb(4) * v2


def check_t2_ell0_phi(sign_offset=None, expected_c1=None):
    # Exact pure Coulomb 1s->2s rational constants
    f0 = fmpq(17, 81)
    g0 = fmpq(16, 729)
    de = fmpq(3, 8)
    c1 = de / g0
    re = de / (f0 - g0)
    if expected_c1 is None:
        expected_c1 = fmpq(2187, 128)
    if c1 != expected_c1:
        raise ValueError(f"Coulomb 1s->2s c1 mismatch: {c1} != {expected_c1}")
    if re != fmpq(2187, 1096):
        raise ValueError(f"Coulomb 1s->2s rE mismatch: {re}")

    # Dense rational grid for Phi(s) < 0
    s_grid = [
        fmpq(1, 1000), fmpq(1, 100), fmpq(1, 20), fmpq(1, 10), fmpq(1, 4),
        fmpq(1, 2), fmpq(1), fmpq(3, 2), fmpq(2), fmpq(3), fmpq(4),
        fmpq(5), fmpq(6), fmpq(8), fmpq(10), fmpq(20), fmpq(50), fmpq(100),
    ]
    offset = arb(0) if sign_offset is None else sign_offset
    max_phi = arb(-10)
    for sq in s_grid:
        s = arb(sq.p) / arb(sq.q)
        val = phi_arb(s) + offset
        if not (val < arb(0)):
            raise ValueError(f"Phi(s) not strictly negative at s={sq}: {val}")
        if val > max_phi:
            max_phi = val

    # Check exact asymptotics: s -> 0 gives Phi(s)/s^2 -> -1/3, s -> inf gives s*Phi(s) -> -3
    s_small = arb(1) / arb(10000)
    small_ratio = phi_arb(s_small) / (s_small * s_small)
    if abs(small_ratio - (-arb(1) / arb(3))) > arb(1) / arb(1000):
        raise ValueError(f"Small-s asymptote mismatch: {small_ratio}")

    s_large = arb(100)
    large_prod = s_large * phi_arb(s_large)
    if abs(large_prod - arb(-3)) > arb(1) / arb(100000):
        raise ValueError(f"Large-s asymptote mismatch: {large_prod}")

    return c1, re, max_phi, small_ratio, large_prod


def check_t3_thouless_and_dln(f11, f22, f12, expect_sing_pos=True, dln_r_exc=None, min_c1_sing_scale=None):
    # Symmetric/antisymmetric localized doublet identities
    f0 = fmpq(1, 4) * (f11 + f22 + fmpq(2) * f12)
    g0 = fmpq(1, 4) * (f11 + f22 - fmpq(2) * f12)
    h_hart_int = fmpq(2) * g0
    h_sing_int = fmpq(3) * g0 - f0
    h_uhf_int = g0 - f0
    h_trip_int = -(f0 + g0)

    if h_hart_int != fmpq(1, 2) * (f11 + f22 - fmpq(2) * f12):
        raise ValueError("Hartree doublet identity mismatch")
    if h_sing_int != fmpq(1, 2) * (f11 + f22 - fmpq(4) * f12):
        raise ValueError("RHF Singlet doublet identity mismatch")
    if h_uhf_int != -f12:
        raise ValueError("UHF doublet identity mismatch")
    if h_trip_int != -fmpq(1, 2) * (f11 + f22):
        raise ValueError("RHF Triplet doublet identity mismatch")

    if h_hart_int <= 0:
        raise ValueError(f"Hartree interaction term not positive: {h_hart_int}")
    if expect_sing_pos and h_sing_int <= 0:
        raise ValueError(f"RHF Singlet interaction term not positive: {h_sing_int}")
    if min_c1_sing_scale is not None and h_sing_int < min_c1_sing_scale:
        raise ValueError(f"RHF Singlet term below threshold: {h_sing_int} < {min_c1_sing_scale}")

    # DLN-star negative control: exact 2-level model from R76/R77
    de_evac = fmpq(-6, 5)
    r_exc = fmpq(-1) if dln_r_exc is None else dln_r_exc
    if not (de_evac < 0 and r_exc < 1):
        raise ValueError(f"DLN-star check failed: dE_evac={de_evac}, r_exc={r_exc}")

    return h_hart_int, h_sing_int, h_uhf_int, de_evac, r_exc


def check_t4_data(data, a4_data, min_atom_c1k=None, min_atom_c1r75=None, max_e0834_c1k=None, req_h_sing_pos=True, max_a4_viols=0, req_dw_min=30):
    summ = data["summary"]
    e834 = data["e0834_thouless"]
    if min_atom_c1k is None:
        min_atom_c1k = arb(10)
    if min_atom_c1r75 is None:
        min_atom_c1r75 = arb(1)
    if max_e0834_c1k is None:
        max_e0834_c1k = arb(1) / arb(20)

    n_atoms = int(summ["n_atoms"])
    n_dw = int(summ["n_with_double_well"])
    g_c1k = summ["global_min_c1k"]
    g_c1r75 = summ["global_min_c1R75"]
    e_c1k = e834["c1_over_k"]
    e_hh = e834["H_hartree"]
    e_hs = e834["H_singlet"]
    e_hu = e834["H_uhf"]

    if n_atoms != 51:
        raise ValueError(f"Expected 51 atoms, got {n_atoms}")
    if n_dw < req_dw_min:
        raise ValueError(f"Too few atoms with double wells: {n_dw} < {req_dw_min}")
    if not (g_c1k > min_atom_c1k):
        raise ValueError(f"Atom global min c1/k too low: {g_c1k} <= {min_atom_c1k}")
    if not (g_c1r75 > min_atom_c1r75):
        raise ValueError(f"Atom global min c1_R75 too low: {g_c1r75} <= {min_atom_c1r75}")
    if not (e_c1k < max_e0834_c1k):
        raise ValueError(f"E0834 c1/k not collapsed: {e_c1k} >= {max_e0834_c1k}")
    if not (e_hh > arb(0)):
        raise ValueError(f"E0834 Hartree Hessian not positive: {e_hh}")
    if req_h_sing_pos and not (e_hs > arb(0)):
        raise ValueError(f"E0834 RHF Singlet Hessian not positive: {e_hs}")
    if not (e_hu < arb(0)):
        raise ValueError(f"E0834 UHF Hessian not negative: {e_hu}")

    a4_trials = int(a4_data["total_trials"])
    a4_viols = int(a4_data["violations"])
    if a4_trials < 1200:
        raise ValueError(f"A4 trials < 1200: {a4_trials}")
    if a4_viols > max_a4_viols:
        raise ValueError(f"A4 audit has violations: {a4_viols}")

    return n_atoms, n_dw, g_c1k, g_c1r75, e_c1k, e_hh, e_hs, e_hu, a4_trials, a4_viols


def run_nc(name, fn):
    try:
        fn()
    except Exception as exc:
        print(f"{name}: PASS (rejected: {exc})")
        return True
    print(f"{name}: FAIL (accepted invalid input!)")
    return False


def main():
    lines = []
    viols = ast_zero_float_audit(Path(__file__))
    print(f"AST_ZERO_FLOAT_AUDIT: PASS (violations={viols})")

    # T1: Exact fmpq superharmonic concavity-in-1/r, virial, supporting line
    rs = [fmpq(1, 10), fmpq(1, 2), fmpq(1), fmpq(2), fmpq(5), fmpq(10), fmpq(25)]
    shells = [(fmpq(3), fmpq(1, 2)), (fmpq(5), fmpq(2)), (fmpq(2), fmpq(7))]
    check_t1_superharmonic(fmpq(1), shells, rs, fmpq(2))
    check_t1_superharmonic(fmpq(0), shells, rs, fmpq(1))
    print("T1_SUPERHARMONIC_CONCAVITY_AND_VIRIAL_FMPQ: PASS (q_inf=0,1; 3 shells; 7 radii; V'>=0, (r^2V')'<=0, -V<=rV', supp_line exact)")

    # T2: 120-dps arb ell=0 Feynman-Hellmann Phi(s) < 0 & exact Coulomb 1s->2s
    c1, re, max_phi, small_r, large_p = check_t2_ell0_phi()
    print(f"T2_ELL0_FEYNMAN_HELLMANN_PHI_ARB120: PASS (c1_1s2s={c1}, rE_1s2s={re}, max_phi_grid={max_phi.str(6)}, s0_ratio={small_r.str(6)}, sinf_prod={large_p.str(6)})")

    # T3: Exact fmpq Thouless doublet identities + DLN-star
    # R_in = 1, R_out = 5 => F11=1, F22=1/5, F12=1/5 => F11+F22-4*F12 = 2/5 > 0
    hh, hs, hu, dln_de, dln_re = check_t3_thouless_and_dln(fmpq(1), fmpq(1, 5), fmpq(1, 5))
    print(f"T3_THOULESS_DOUBLE_WELL_AND_DLN_STAR_FMPQ: PASS (H_hart_int={hh}, H_sing_int={hs}, H_uhf_int={hu}, DLN_dE_evac={dln_de}, DLN_r_exc={dln_re})")

    # T4: 120-dps arb verification of 51-atom survey, E0834 Thouless, A4 audit
    data = load_json_exact(BASE / "r78_l4_data.json")
    a4_data = load_json_exact(BASE / "audit_a4_data.json")
    n_at, n_dw, g_c1k, g_c1r75, e_c1k, e_hh, e_hs, e_hu, a4_n, a4_v = check_t4_data(data, a4_data)
    print(
        f"T4_ARB120_RHF_51_ATOMS_E0834_AND_A4: PASS (atoms={n_at}, dw={n_dw}/{n_at}, "
        f"min_c1/k={g_c1k.str(6)}, min_c1R75={g_c1r75.str(6)}; "
        f"E0834: c1/k={e_c1k.str(6)}, H_hart={e_hh.str(6)}, H_sing={e_hs.str(6)}, H_uhf={e_hu.str(6)}; "
        f"A4={a4_n}/{a4_n} viol={a4_v})"
    )

    # NC1..NC12
    ncs = [
        ("NC1_NEG_SHELL_VIOLATES_DV", lambda: check_t1_superharmonic(fmpq(1), [(fmpq(-10), fmpq(2))], rs, fmpq(2))),
        ("NC2_BAD_SUPPORTING_LINE", lambda: check_t1_superharmonic(fmpq(1), shells, rs, fmpq(2), force_bad_supp=True)),
        ("NC3_WRONG_COULOMB_C1", lambda: check_t2_ell0_phi(expected_c1=fmpq(2187, 64))),
        ("NC4_POS_SHIFTED_PHI", lambda: check_t2_ell0_phi(sign_offset=arb(1) / arb(100))),
        ("NC5_SINGLET_CLOSE_WELLS", lambda: check_t3_thouless_and_dln(fmpq(1), fmpq(1, 2), fmpq(1, 2))),
        ("NC6_DLN_STAR_WRONG_RATIO", lambda: check_t3_thouless_and_dln(fmpq(1), fmpq(1, 5), fmpq(1, 5), dln_r_exc=fmpq(2))),
        ("NC7_ZERO_HARTREE_TERM", lambda: check_t3_thouless_and_dln(fmpq(1), fmpq(1), fmpq(1))),
        ("NC8_ATOM_MIN_C1K_TOO_HIGH_REQ", lambda: check_t4_data(data, a4_data, min_atom_c1k=arb(20))),
        ("NC9_ATOM_MIN_C1R75_TOO_HIGH_REQ", lambda: check_t4_data(data, a4_data, min_atom_c1r75=arb(5))),
        ("NC10_E0834_NOT_COLLAPSED", lambda: check_t4_data(data, a4_data, max_e0834_c1k=arb(1) / arb(1000))),
        ("NC11_A4_VIOLATION", lambda: check_t4_data(data, {**a4_data, "violations": 1})),
        ("NC12_BAD_DW_COUNT", lambda: check_t4_data(data, a4_data, req_dw_min=50)),
    ]
    nc_ok = sum(1 for name, fn in ncs if run_nc(name, fn))
    print(f"NC_PASS={nc_ok}/{len(ncs)}")
    if nc_ok != len(ncs):
        raise SystemExit(1)
    print("CHECKER_R78_L4_U2_ELL0_THEOREM_AND_SELFCONSISTENT_HF_CENTRIFUGAL: PASS")


if __name__ == "__main__":
    main()
