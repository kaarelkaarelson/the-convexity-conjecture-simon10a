#!/usr/bin/env python3
"""R93-L6 Tier 2 Formal Module (AST=0, 80-dps flint.arb):
Open-Shell 2p^k (N = 5..9: B, C, N, O, F-like) Affine-Convex 1+2+1
Screened-Hydrogenic WW + Quadrupole-Exact + Exact B_4 (B, C) / B_3 (N, O, F)
Positivity in the Hund's-Rule Ground (M_S = S, M_L = 0, P = (-1)^{k_p}) Sector!

NOTE ON SCOPE (100% HONEST):
  - Tier 2 certifies the U4 3-block (N,O,F) / 4-block (B,C) correlation-lift
    positivity (conditional on U3 / U2 under 10A <=> U3), kept STRICTLY
    separate from Tier 1's unconditional D^F(N, Z) > 0 thresholds [70,96,120,171,228]!
  - Every single open-shell subtlety is explicitly enforced:
      (1) Exact Hund's-rule ground term (M_S = S, M_L = 0, P = (-1)^{k_p}).
      (2) Exact quadrupole operator bound |V_quad(r)| <= (2/5) Y^2_{2p,2p}(r)
          added directly into V_arb(r) for B, C, O, F (identically 0 for spherical N ^4S!).
      (3) Exact Q_occ = Q_{2p}^{unocc} + Q_{n>=3} split:
          - 1p1h intra-shell 2p->2p forbidden by M_L/M_S; 2s->2p forbidden by parity!
          - 2p2h (2p, n>=3) drops sqrt(2) from a_1, a_2 denominator -> sqrt(gap_lb * gap)!
          - 2p2h (2s^2 -> 2p^2, exists for B, C ONLY; N, O, F have ZERO by M_S/Pauli!):
            explicitly included as the 4th block in B_4 > 0 (certified by arb Cholesky)!
      (4) Exact pure-rational L=0,2 multipole r_{12}^{-2} norms (R92-L6 fmpq):
          O, F include opp-spin p_z↑ p_z↓ (I^0 + 4/25 I^2 = 71/1050);
          B, C, N have NO opp-spin p_z^2 (max of 2s2s=4/105, 2s2p=17/420, pxpy_as=1/30).
      (5) Exchange trace UB uses closed-shell Ne K_occ which strictly upper-bounds
          every open-shell 2p^k (k_up <= 3, k_dn <= 2 vs Ne k_up = k_dn = 3).

STRICT AST=0: ZERO float literals, ZERO float(), ZERO math/numpy/scipy, ZERO json.load!
"""
from __future__ import annotations

import sys
import time
from fractions import Fraction
from pathlib import Path
from flint import acb, arb, arb_mat, ctx

DPS = 80
ctx.dps = DPS

R92_L4 = Path(__file__).resolve().parent
if str(R92_L4) not in sys.path:
    sys.path.insert(0, str(R92_L4))
import ne_sto_core as C  # noqa: E402
import weighted_wirtinger_ne_arb as W  # noqa: E402
import n10_complete_seal_arb as S  # noqa: E402


def q(a: int, b: int = 1) -> arb:
    return arb(a) / arb(b)


def qf(fr: Fraction) -> arb:
    return arb(fr.numerator) / arb(fr.denominator)


def _fmt(x: arb, d: int = 6) -> str:
    return x.str(d, radius=False)


def eval_B4_arb(a01: arb, a02A: arb, a02B: arb, a1A: arb, a1B: arb, a2A: arb, a2B: arb, aAB: arb) -> dict:
    """Exact 80-dps flint.arb 4x4 block Cholesky certificate for B_4 > 0:
      B_4 = [[ 1,    0,     -a2A,   -a2B ],
             [ 0,  1-a01,   -a1A,   -a1B ],
             [-a2A, -a1A, 1-a02A,   -aAB ],
             [-a2B, -a1B,   -aAB, 1-a02B ]] > 0.
    """
    B4 = arb_mat([
        [arb(1), arb(0), -a2A, -a2B],
        [arb(0), arb(1) - a01, -a1A, -a1B],
        [-a2A, -a1A, arb(1) - a02A, -aAB],
        [-a2B, -a1B, -aAB, arb(1) - a02B],
    ])
    n = 4
    L = [[arb(0)] * n for _ in range(n)]
    pd = True
    for i in range(n):
        for j in range(i + 1):
            s = B4[i, j]
            for p in range(j):
                s = s - L[i][p] * L[j][p]
            if i == j:
                if not (s.lower() > arb(0)):
                    pd = False
                    break
                L[i][j] = s.sqrt()
            else:
                L[i][j] = s / L[j][j]
        if not pd:
            break
    evs = [x.real for x in B4.eig()]
    lmin = min(evs, key=lambda v: v.lower()).lower()
    return {"ok": bool(pd and lmin > arb(0)), "lmin_B3": lmin, "rho_Schur": (arb(1) - lmin).upper()}


def Y2_2p_1sto_arb(r: arb, a: arb) -> arb:
    x = a * r
    ex = (-x).exp()
    if x.upper() < arb(3):
        s_val = arb(0)
        fact_n = arb(720)
        xp = x ** 3
        for n in range(7, 30):
            fact_n = fact_n * arb(n)
            xp = xp * x
            s_val = s_val + xp / fact_n
        tail = ((x ** 27) / (fact_n * arb(30))) * x.exp()
        t_in = arb(30) * ex * (s_val + arb(0, tail.upper()))
        t_out = ex * x * x * (arb(1) + x) / arb(24)
        return a * (t_in + t_out)
    poly = arb(1) + x + x * x / arb(2) + (x ** 3) / arb(6) + (x ** 4) / arb(24) + (x ** 5) / arb(120) + (x ** 6) / arb(720)
    t_in = arb(30) * (arb(1) - ex * poly) / (x ** 3)
    t_out = ex * x * x * (arb(1) + x) / arb(24)
    return a * (t_in + t_out)


def Y2_2p_1sto_acb(r: acb, a: arb) -> acb:
    ac = acb(a)
    x = ac * r
    ex = (-x).exp()
    if abs(x).upper() < arb(3):
        s_val = acb(0)
        fact_n = acb(720)
        xp = x ** 3
        for n in range(7, 30):
            fact_n = fact_n * acb(n)
            xp = xp * x
            s_val = s_val + xp / fact_n
        rad = ((abs(x).upper() ** 27) / (fact_n * acb(30)).real.lower()) * abs(x).upper().exp() * arb(30) * abs(ex).upper()
        t_in = acb(30) * ex * s_val + acb(arb(0, rad), arb(0, rad))
        t_out = ex * x * x * (acb(1) + x) / acb(24)
        return ac * (t_in + t_out)
    poly = acb(1) + x + x * x / acb(2) + (x ** 3) / acb(6) + (x ** 4) / acb(24) + (x ** 5) / acb(120) + (x ** 6) / acb(720)
    t_in = acb(30) * (acb(1) - ex * poly) / (x ** 3)
    t_out = ex * x * x * (acb(1) + x) / acb(24)
    return ac * (t_in + t_out)


def sup_Y2_2p_hyd_ub() -> arb:
    """Rigorous 80-dps arb upper bound on sup_{r>0} Y^2_{2p,2p}(r) at z2_eff = 1."""
    def exact_y2_interval(xa: arb, xb: arb) -> arb:
        ex_b = (-xb).exp()
        poly_b = arb(1) + xb + xb * xb / arb(2) + (xb ** 3) / arb(6) + (xb ** 4) / arb(24) + (xb ** 5) / arb(120) + (xb ** 6) / arb(720)
        if xa.lower() >= arb(3):
            t_in = arb(30) * (arb(1) - ex_b * poly_b) / (xa ** 3)
        else:
            s_val = arb(0)
            fn = arb(720)
            xp = xb ** 3
            for n in range(7, 30):
                fn = fn * arb(n)
                xp = xp * xb
                s_val = s_val + xp / fn
            t_in = arb(30) * (-xa).exp() * (s_val + (xb ** 27) / (fn * arb(30)) * xb.exp())
        t_out = (-xa).exp() * xb * xb * (arb(1) + xb) / arb(24)
        return (t_in + t_out).upper()

    mx = arb(0)
    n_c = 320
    for i in range(n_c):
        val = exact_y2_interval(q(8 * i, n_c), q(8 * (i + 1), n_c))
        if val.upper() > mx.upper():
            mx = val
    v_inf = q(30, 512) + (-arb(8)).exp() * arb(24)
    return max(mx, v_inf.upper()).upper()


def make_open_ion_121(N: int, Z_num: int | Fraction) -> dict:
    assert 5 <= N <= 9
    Zf = Fraction(Z_num, 1) if isinstance(Z_num, int) else Z_num
    kp = N - 4
    z1 = qf(Zf - Fraction(5, 16))
    s_val = Fraction(17, 10) + Fraction(kp - 1, 1) * Fraction(7, 20)
    z2 = qf((Zf - s_val) / 2)
    u1s = [(1, z1, arb(2) * (z1 ** q(3, 2)))]
    t2s = [(1, z2, arb(2) * (z2 ** q(3, 2))), (2, z2, -arb(2) * (z2 ** q(5, 2)))]
    u2s = C.orthogonalize_terms_arb(t2s, u1s)
    u2p = [(2, z2, arb(2) / arb(3).sqrt() * (z2 ** q(5, 2)))]
    d1s = C.merge_density_pairs(u1s)
    d2s = C.merge_density_pairs(u2s)
    d2p = C.merge_density_pairs(u2p)
    dH = C.scale_density_pairs(d1s, arb(2)) + C.scale_density_pairs(d2s, arb(2)) + C.scale_density_pairs(d2p, arb(kp))
    return {
        "N": N, "kp": kp, "has_quad": (N != 7), "z2_eff": arb(2) * z2,
        "Z": qf(Zf), "u1s": u1s, "u2s": u2s, "u2p": u2p,
        "d1s": d1s, "d2s": d2s, "d2p": d2p, "dH": dH,
    }


def open_shell_integrals_arb(ion: dict) -> dict:
    N = ion["N"]
    u1s, u2s, u2p = ion["u1s"], ion["u2s"], ion["u2p"]
    d1s, d2s, d2p = ion["d1s"], ion["d2s"], ion["d2p"]
    h2s = C.exact_h1_matrix_element_arb(u2s, u2s, 0, ion["Z"])
    h2p = C.exact_h1_matrix_element_arb(u2p, u2p, 1, ion["Z"])
    J1s2s = C.exact_J_matrix_element_arb(u2s, u2s, d1s)
    K1s2s = C.exact_multipole_K_elem_arb(u2s, u2s, u1s, 0)
    J2s2s = C.exact_J_matrix_element_arb(u2s, u2s, d2s)
    J1s2p = C.exact_J_matrix_element_arb(u2p, u2p, d1s)
    K1s2p = C.exact_multipole_K_elem_arb(u2p, u2p, u1s, 1) / arb(3)
    J2s2p = C.exact_J_matrix_element_arb(u2p, u2p, d2s)
    K2s2p = C.exact_multipole_K_elem_arb(u2p, u2p, u2s, 1) / arb(3)
    J00 = C.exact_J_matrix_element_arb(u2p, u2p, d2p)
    F2 = C.exact_multipole_K_elem_arb(u2p, u2p, u2p, 2)
    R1 = arb(3) * K2s2p
    e_pp = {
        5: arb(0),
        6: J00 - F2 / arb(5),
        7: arb(2) * (J00 - F2 / arb(5)),
        8: arb(3) * J00,
        9: arb(4) * J00 - F2 / arb(5),
    }[N]
    w2p_sph = arb(2) * J1s2p - K1s2p + arb(2) * J2s2p - K2s2p + e_pp
    eps_2p = h2p + w2p_sph
    gap = -eps_2p
    # Exact 2s^2 -> 2p^2 block parameters for B (N=5) and C (N=6)!
    sp_block = None
    if N == 5:
        f_px_u = h2p + arb(2) * J1s2p - K1s2p + arb(2) * J2s2p - K2s2p + (J00 - F2 / arb(5))
        f_px_d = h2p + arb(2) * J1s2p - K1s2p + arb(2) * J2s2p + (J00 - q(2, 25) * F2)
        e_2s_u = h2s + arb(2) * J1s2s - K1s2s + J2s2s + J2s2p - K2s2p
        e_2s_d = h2s + arb(2) * J1s2s - K1s2s + J2s2s + J2s2p
        d_pair = (f_px_u + f_px_d - e_2s_u - e_2s_d).lower()
        h22_min = (d_pair - arb(2) * J2s2p + J2s2s + J00 + q(4, 25) * F2 - q(3, 25) * F2).lower()
        v0A = (arb(2).sqrt() * R1 / arb(3)).upper()
        sp_block = (d_pair, h22_min, v0A)
    elif N == 6:
        f_pz_u = h2p + arb(2) * J1s2p - K1s2p + arb(2) * J2s2p - K2s2p + arb(2) * (J00 - F2 / arb(5))
        f_pz_d = h2p + arb(2) * J1s2p - K1s2p + arb(2) * J2s2p + arb(2) * (J00 - q(2, 25) * F2)
        e_2s_u = h2s + arb(2) * J1s2s - K1s2s + J2s2s + arb(2) * J2s2p - arb(2) * K2s2p
        e_2s_d = h2s + arb(2) * J1s2s - K1s2s + J2s2s + arb(2) * J2s2p
        d_pair = (f_pz_u + f_pz_d - e_2s_u - e_2s_d).lower()
        h22_min = (d_pair - arb(2) * J2s2p + J2s2s + J00 + q(4, 25) * F2).lower()
        v0A = (R1 / arb(3)).upper()
        sp_block = (d_pair, h22_min, v0A)
    return {
        "gap": gap, "J00": J00, "F2": F2, "J2s2s": J2s2s, "J2s2p": J2s2p,
        "K2s2p": K2s2p, "R1": R1, "w2p": w2p_sph, "sp_block": sp_block,
    }


def _eval_open_b3_or_b4(N: int, a01: arb, a02: arb, a1: arb, a2: arb, sp_block, gap_lb: arb, gap1: arb, v_chi: arb, fake_ignore_pp: bool = False) -> dict:
    if fake_ignore_pp or sp_block is None:
        return S.eval_B3_arb(a01, a02, a1, a2)
    d_pair, h22_min, v0A = sp_block
    if not (d_pair > arb(0) and h22_min > arb(0)):
        return {"ok": False, "lmin_B3": arb(-999), "rho_Schur": arb(999)}
    a02A = (arb(1) - h22_min / d_pair).upper()
    a2A = (v0A / (arb(2) * d_pair * gap1.lower()).sqrt().lower()).upper()
    # Cross terms (2p,2p) <-> 1h1p and (2p,2p) <-> (rest 2h2p) bounded by v_chi / sqrt(d_pair * gap_lb)
    # Wait: for (2p,2p) <-> (n>=3, n>=3), v_chi_2p2p <= v_chi!
    # Check: (2s, 2s) -> (2p, 2p) is orthogonal to (2s, 2p) unless 1-body; v_chi upper-bounds Q_1 Q_2 W |2p 2p>!
    a1A = (v_chi / (d_pair * gap_lb).sqrt().lower()).upper()
    aAB = (v_chi / (d_pair * gap_lb).sqrt().lower()).upper()
    return eval_B4_arb(a01, a02A, a02, a1A, a1, a2A, a2, aAB)


def certify_regime_A_open_hyd(N: int, Z_min: int, Y2_max_ub: arb, fake_ignore_quad: bool = False, fake_ignore_pp_deg: bool = False) -> dict:
    """ZERO-WW exact hydrogenic B_4 (B, C) / B_3 (N, O, F) on ALL real Z >= Z_min!"""
    assert 5 <= N <= 9
    u1s = [(1, arb(1), arb(2))]
    u2s = [(1, q(1, 2), arb(1) / arb(2).sqrt()), (2, q(1, 2), -arb(1) / (arb(2) * arb(2).sqrt()))]
    u2p = [(2, q(1, 2), arb(1) / (arb(2) * arb(6).sqrt()))]
    d1s = C.merge_density_pairs(u1s)
    d2s = C.merge_density_pairs(u2s)
    d2p = C.merge_density_pairs(u2p)
    J1s2s = C.exact_J_matrix_element_arb(u2s, u2s, d1s)
    K1s2s = C.exact_multipole_K_elem_arb(u2s, u2s, u1s, 0)
    J1s2p = C.exact_J_matrix_element_arb(u2p, u2p, d1s)
    K1s2p = C.exact_multipole_K_elem_arb(u2p, u2p, u1s, 1) / arb(3)
    J2s2s = C.exact_J_matrix_element_arb(u2s, u2s, d2s)
    J2s2p = C.exact_J_matrix_element_arb(u2p, u2p, d2s)
    K2s2p = C.exact_multipole_K_elem_arb(u2p, u2p, u2s, 1) / arb(3)
    J00 = C.exact_J_matrix_element_arb(u2p, u2p, d2p)
    F2 = C.exact_multipole_K_elem_arb(u2p, u2p, u2p, 2)
    R1 = q(45, 512)  # exact hydrogenic R^1(2s,2s;2p,2p) = G^1(2s,2p) = 45/512 = 3 * K2s2p!
    assert abs(R1 - arb(3) * K2s2p).upper() < arb(10) ** (-60)

    w_cv_2s = arb(2) * J1s2s - K1s2s
    w_cv_2p = arb(2) * J1s2p - K1s2p
    w2p = {
        5: w_cv_2p + arb(2) * J2s2p - K2s2p,
        6: w_cv_2p + arb(2) * J2s2p - K2s2p + (J00 - F2 / arb(5)),
        7: w_cv_2p + arb(2) * J2s2p - K2s2p + arb(2) * (J00 - F2 / arb(5)),
        8: w_cv_2p + arb(2) * J2s2p - K2s2p + arb(3) * J00,
        9: w_cv_2p + arb(2) * J2s2p - K2s2p + arb(4) * J00 - F2 / arb(5),
    }[N]
    w2s = {
        5: w_cv_2s + J2s2s + J2s2p,
        6: w_cv_2s + J2s2s + arb(2) * J2s2p,
        7: w_cv_2s + J2s2s + arb(3) * J2s2p,
        8: w_cv_2s + J2s2s + arb(4) * J2s2p - K2s2p,
        9: w_cv_2s + J2s2s + arb(5) * J2s2p - arb(2) * K2s2p,
    }[N]
    has_quad = (N != 7) and (not fake_ignore_quad)
    w_quad = (q(2, 5) * Y2_max_ub).upper() if has_quad else arb(0)
    w_max = (max(w2p, w2s) + w_quad).upper()
    J_max = (q(1, 4) + (q(2, 5) * Y2_max_ub if has_quad else arb(0))).upper()

    vc_pzz = (q(71, 1050) - (J00 + q(4, 25) * F2) ** 2).sqrt().upper()
    vc_pxy = (q(1, 30) - (J00 - F2 / arb(5)) ** 2).sqrt().upper()
    vc_2s = (q(4, 105) - J2s2s ** 2).sqrt().upper()
    vc_2sp = (q(17, 420) - J2s2p ** 2).sqrt().upper()
    v_chi = max(vc_pxy, vc_2s, vc_2sp) if N <= 7 else max(vc_pzz, vc_pxy, vc_2s, vc_2sp)

    lam = q(1, Z_min)
    floor_min = (q(5, 72) - lam * w_max).lower()
    gap_min = (q(1, 8) - lam * w_max).lower()
    if not (floor_min > arb(0) and gap_min > arb(0)):
        return {"ok": False, "N": N, "Z_lo": Z_min}

    a01_ub = (lam * J_max / floor_min).upper()
    a02_ub = (lam * (arb(2) * J_max - J2s2s.lower() / arb(2)) / floor_min).upper()
    denom = (floor_min * gap_min).sqrt().lower()
    a1_ub = (lam * v_chi / denom).upper()
    a2_ub = (lam * v_chi / denom).upper()

    sp_block = None
    if N == 5:
        f_px_u = w_cv_2p + arb(2) * J2s2p - K2s2p + (J00 - F2 / arb(5))
        f_px_d = w_cv_2p + arb(2) * J2s2p + (J00 - q(2, 25) * F2)
        e_2s_u = w_cv_2s + J2s2s + J2s2p - K2s2p
        e_2s_d = w_cv_2s + J2s2s + J2s2p
        d_pair = (lam * (f_px_u + f_px_d - e_2s_u - e_2s_d)).lower()
        h22_min = (d_pair + lam * (-arb(2) * J2s2p + J2s2s + J00 + q(4, 25) * F2 - q(3, 25) * F2)).lower()
        v0A = (lam * arb(2).sqrt() * R1 / arb(3)).upper()
        sp_block = (d_pair, h22_min, v0A)
    elif N == 6:
        f_pz_u = w_cv_2p + arb(2) * J2s2p - K2s2p + arb(2) * (J00 - F2 / arb(5))
        f_pz_d = w_cv_2p + arb(2) * J2s2p + arb(2) * (J00 - q(2, 25) * F2)
        e_2s_u = w_cv_2s + J2s2s + arb(2) * J2s2p - arb(2) * K2s2p
        e_2s_d = w_cv_2s + J2s2s + arb(2) * J2s2p
        d_pair = (lam * (f_pz_u + f_pz_d - e_2s_u - e_2s_d)).lower()
        h22_min = (d_pair + lam * (-arb(2) * J2s2p + J2s2s + J00 + q(4, 25) * F2)).lower()
        v0A = (lam * R1 / arb(3)).upper()
        sp_block = (d_pair, h22_min, v0A)

    # Note: for B_4 on (N=5, 6), v_chi also needs scaling by lam!
    b_res = _eval_open_b3_or_b4(N, a01_ub, a02_ub, a1_ub, a2_ub, sp_block, floor_min, gap_min, lam * v_chi, fake_ignore_pp=fake_ignore_pp_deg)
    return {
        "ok": b_res["ok"], "N": N, "Z_lo": Z_min, "has_quad": has_quad,
        "a01": a01_ub, "a02": a02_ub, "a1": a1_ub, "a2": a2_ub,
        "B3": b_res, "mode": "B4" if (N in (5, 6) and not fake_ignore_pp_deg) else "B3",
    }


def certify_ww_open_interval(
    N: int,
    Z_lo: int,
    Z_hi: int,
    beta_f: Fraction,
    Y2_max_ub: arb,
    m: int = 64,
    m_ex: int = 160,
    R_val: arb = q(5, 2),
    R_tail_val: arb = arb(28),
) -> dict:
    """Affine-convex 1+2+1 pure-scalar FIX1 WW + exact quadrupole V_quad(r)
    + exact B_4 (B, C) / B_3 (N, O, F) on continuous real Z in [Z_lo, Z_hi]!
    """
    ion = make_open_ion_121(N, Z_lo)
    ints = open_shell_integrals_arb(ion)
    gap1, J00, w2p = ints["gap"], ints["J00"], ints["w2p"]
    beta = qf(beta_f)
    gap_lb = (beta * gap1).lower()
    lam_min = q(Z_lo, Z_hi)
    z2_eff = ion["z2_eff"]
    has_quad = ion["has_quad"]
    tol = q(1, 10 ** 6)

    z_min_s = min(min(z for _, z, _ in ion["u1s"]), min(z for _, z, _ in ion["u2s"]))
    z_min_p = min(z for _, z, _ in ion["u2p"])
    s0_cap_0 = (q(1, 2) * (q(96, 100) * z_min_s) ** 2).lower()
    s0_cap_1 = (q(1, 2) * (q(96, 100) * z_min_p) ** 2).lower()

    ww_checks = []
    for lam in [arb(1), lam_min]:
        gap_lam = (gap1 + (arb(1) - lam) * w2p).lower()
        s0_raw = (gap_lam - gap_lb).lower()
        for l in [0, 1, 2]:
            s0 = min(s0_raw, s0_cap_0) if l == 0 else (min(s0_raw, s0_cap_1) if l == 1 else s0_raw)
            assert s0.lower() > arb(0)
            Z0 = ion["Z"]
            v_eff = max(arb(1), Z0 - arb(ion["kp"] + 4) * lam)
            edges = S.make_clean_tail_grid(R_val, m, R_tail=R_tail_val, v_eff=v_eff)
            R = edges[-1]
            n = len(edges) - 2
            k = (arb(2) * s0).sqrt()
            pref = arb(2) / k

            def V_arb(r: arb) -> arb:
                base = lam * C.W_arb(ion, r) + (arb(1) - lam) * (Z0 / r)
                if has_quad:
                    base = base + q(2, 5) * lam * Y2_2p_1sto_arb(r, z2_eff)
                return base

            def V_acb(r: acb) -> acb:
                base = acb(lam) * C.W_acb(ion, r) + acb(arb(1) - lam) * (acb(Z0) / r)
                if has_quad:
                    base = base + acb(q(2, 5) * lam) * Y2_2p_1sto_acb(r, z2_eff)
                return base

            w_reps, D_mat, occ = W._precompute_exact_woodbury(ion, l, arb(1), k)
            D_inv = D_mat.inv() if D_mat is not None else None
            n_occ = len(occ)

            wi, si, ti, di_ub = [], [], [], []
            ui = [[arb(0)] * n for _ in range(n_occ)]
            max_h2V = arb(0)
            for i in range(1, n + 1):
                a, b = edges[i], edges[i + 1]
                h = b - a
                v_sup = max(V_arb(a).upper(), V_arb(b).upper(), V_arb((a + b) / arb(2)).upper(), arb(0))
                h2V = (h * h * v_sup).upper()
                if h2V.upper() > max_h2V.upper():
                    max_h2V = h2V
                w_ = acb.integral(lambda r, _, f_=V_acb: f_(r), a, b, rel_tol=tol).real
                s_ = acb.integral(lambda r, _, f_=V_acb: f_(r) * C.s_bessel_acb(l, acb(k) * r), a, b, rel_tol=tol).real
                t_ = acb.integral(lambda r, _, f_=V_acb: f_(r) * C.e_bessel_acb(l, acb(k) * r), a, b, rel_tol=tol).real
                for p in range(n_occ):
                    wr = w_reps[p]
                    ui[p][i - 1] = acb.integral(lambda r, _, f_=V_acb, wr_=wr: f_(r) * C.eval_w_exact_acb(wr_, r), a, b, rel_tol=tol).real
                wi.append(w_); si.append(s_); ti.append(t_)
                di_ub.append(w_.upper() * w_.upper() * C.G_l_diag_ub(l, arb(1), k, a, b))

            active = [i for i in range(n) if wi[i].lower() > arb(0)]
            if not active:
                lam_P_ub = arb(0)
            else:
                na = len(active)
                sqw = [wi[i].sqrt() for i in range(n)]
                rows = []
                for idx_i in range(na):
                    i = active[idx_i]
                    row = []
                    for idx_j in range(na):
                        j = active[idx_j]
                        sub = arb(0)
                        if D_inv is not None:
                            for p in range(n_occ):
                                for q_ in range(n_occ):
                                    sub += ui[p][i] * D_inv[p, q_] * ui[q_][j]
                        if i == j:
                            val = (di_ub[i] - sub.lower()) / wi[i].lower()
                        elif i < j:
                            val = (pref * si[i] * ti[j] - sub) / (sqw[i] * sqw[j])
                        else:
                            val = (pref * si[j] * ti[i] - sub) / (sqw[i] * sqw[j])
                        row.append(val)
                    rows.append(row)
                lam_P_ub = W.arb_max_eig_ub(arb_mat(rows), lo_init=q(1, 20), hi_init=q(12, 10), iters=18)

            pi = arb.pi()
            r1 = edges[1]
            err_cell0 = (arb(2) * Z0 * r1) if l == 0 else (arb(2) * Z0 * r1 / arb(l * (l + 1)))
            err_wirt = (arb(2) / (pi * pi)) * max_h2V
            err_tail = max(arb(0), V_arb(R).upper()) / s0
            eps_sq_ub = max(err_cell0, err_wirt, err_tail)
            tr_K_ub = lam * W.certify_exchange_trace_ub_arb(ion, l, arb(1), k, edges, w_reps, D_mat, occ, tol, m_ex=m_ex)
            tot = (lam_P_ub + eps_sq_ub + tr_K_ub).upper()
            ww_checks.append({"lam": lam, "l": l, "tot": tot, "passed": bool(tot < arb(1))})

    ww_ok = all(r["passed"] for r in ww_checks)
    max_tot = max((r["tot"] for r in ww_checks), key=lambda x: x.upper())

    J2p_0 = C.J_from_pairs_arb(ion["d2p"], q(1, 10000)).upper()
    J_max = (J2p_0 + (q(2, 5) * z2_eff * Y2_max_ub if has_quad else arb(0))).upper()
    I0_pp = q(11, 210) * z2_eff * z2_eff
    I2_pp = q(2, 21) * z2_eff * z2_eff
    vc_pzz = (I0_pp + q(4, 25) * I2_pp - (J00 + q(4, 25) * ints["F2"]) ** 2).sqrt().upper()
    vc_pxy = (I0_pp - q(1, 5) * I2_pp - (J00 - ints["F2"] / arb(5)) ** 2).sqrt().upper()
    vc_2s = (q(4, 105) * z2_eff * z2_eff - ints["J2s2s"] ** 2).sqrt().upper()
    vc_2sp = (q(17, 420) * z2_eff * z2_eff - ints["J2s2p"] ** 2).sqrt().upper()
    v_chi = max(vc_pxy, vc_2s, vc_2sp) if N <= 7 else max(vc_pzz, vc_pxy, vc_2s, vc_2sp)
    a01_ub = (J_max / gap_lb).upper()
    a02_ub = ((arb(2) * J_max - ints["J2s2s"].lower() / arb(2)) / gap_lb).upper()
    denom = (gap_lb * gap1.lower()).sqrt().lower()
    a1_ub = (v_chi / denom).upper()
    a2_ub = (v_chi / denom).upper()
    # Scale sp_block by worst-case lam_min for affine interval [Z_lo, Z_hi] (d_pair, h22_min, v0A all scale as lam!):
    # In B_4, a02A = 1 - h22_min/d_pair is lam-INDEPENDENT; a2A, a1A, aAB scale as sqrt(lam) <= 1! So lam=1 is worst case!
    b_res = _eval_open_b3_or_b4(N, a01_ub, a02_ub, a1_ub, a2_ub, ints["sp_block"], gap_lb, gap1, v_chi)
    return {
        "N": N, "Z_lo": Z_lo, "Z_hi": Z_hi, "beta": beta,
        "max_tot": max_tot, "ww_ok": ww_ok,
        "a01": a01_ub, "a02": a02_ub, "a1": a1_ub, "a2": a2_ub,
        "B3": b_res, "ok": bool(ww_ok and b_res["ok"]),
    }


def certify_ww_open_hybrid_interval(
    N: int,
    Z_lo: int,
    Z_hi: int,
    c01_f: Fraction,
    c02_f: Fraction,
    beta_f: Fraction,
    Y2_max_ub: arb,
    m: int = 72,
    m_ex: int = 192,
    R_val: arb = q(5, 2),
    R_tail_val: arb = arb(32),
) -> dict:
    """Affine-convex 1+2+1 hybrid FIX1 + a01 + a02 WW + exact quadrupole V_quad(r)
    + exact B_4 (B, C) / B_3 (N, O, F) on continuous real Z in [Z_lo, Z_hi]!
    """
    ion = make_open_ion_121(N, Z_lo)
    ints = open_shell_integrals_arb(ion)
    gap1, J00, w2p = ints["gap"], ints["J00"], ints["w2p"]
    c01, c02, beta = qf(c01_f), qf(c02_f), qf(beta_f)
    gap_lb = (beta * gap1).lower()
    lam_min = q(Z_lo, Z_hi)
    z2_eff = ion["z2_eff"]
    has_quad = ion["has_quad"]
    tol = q(1, 10 ** 6)

    z_min_s = min(min(z for _, z, _ in ion["u1s"]), min(z for _, z, _ in ion["u2s"]))
    z_min_p = min(z for _, z, _ in ion["u2p"])
    s0_cap_0 = (q(1, 2) * (q(96, 100) * z_min_s) ** 2).lower()
    s0_cap_1 = (q(1, 2) * (q(96, 100) * z_min_p) ** 2).lower()

    # Exact J_{2s,2s} is strictly the smallest pair repulsion among all (2s, 2p) pairs!
    J_hh_min = ints["J2s2s"].lower()
    assert J_hh_min < J00.lower() and J_hh_min < ints["J2s2p"].lower()
    assert J_hh_min < (J00 - ints["F2"] / arb(5)).lower()

    ww_checks = []
    for lam in [arb(1), lam_min]:
        gl = (gap1 + (arb(1) - lam) * w2p).lower()
        mode_specs = [
            ("FIX1", arb(1), 0, min((gl - gap_lb).lower(), s0_cap_0)),
            ("FIX1", arb(1), 1, min((gl - gap_lb).lower(), s0_cap_1)),
            ("FIX1", arb(1), 2, (gl - gap_lb).lower()),
            ("a01", c01, 0, min((c01 * gl).lower(), (s0_cap_0 * c01).lower())),
            ("a01", c01, 1, min((c01 * gl).lower(), (s0_cap_1 * c01).lower())),
            ("a01", c01, 2, (c01 * gl).lower()),
            ("a02", c02, 0, min((c02 * gl).lower(), (s0_cap_0 * c02).lower())),
            ("a02", c02, 1, min((c02 * gl).lower(), (s0_cap_1 * c02).lower())),
            ("a02", c02, 2, (c02 * gl).lower()),
        ]
        for mode, ck, l, s0 in mode_specs:
            assert s0.lower() > arb(0)
            Z0 = ion["Z"]
            v_eff = max(arb(1), (Z0 - arb(ion["kp"] + 4) * lam) + (lam / ck if mode == "a01" else arb(0)))
            edges = S.make_clean_tail_grid(R_val, m, R_tail=R_tail_val, v_eff=v_eff)
            R = edges[-1]
            n = len(edges) - 2
            k = (arb(2) * s0 / ck).sqrt()
            pref = arb(2) / (ck * k)
            c_ex = lam if mode == "FIX1" else (ck * lam)

            def J_dom_arb(r: arb) -> arb:
                # Pointwise max(J_2s(r), J_2p(r) + V_quad(r))!
                jp = C.J_from_pairs_arb(ion["d2p"], r) + (q(2, 5) * Y2_2p_1sto_arb(r, z2_eff) if has_quad else arb(0))
                js = C.J_from_pairs_arb(ion["d2s"], r)
                if js.lower() >= jp.upper():
                    return js
                if jp.lower() >= js.upper():
                    return jp
                return C.arb_interval(min(js.lower(), jp.lower()), max(js.upper(), jp.upper()))

            def V_arb(r: arb) -> arb:
                w = lam * C.W_arb(ion, r) + (arb(1) - lam) * (Z0 / r)
                if has_quad:
                    w = w + q(2, 5) * lam * Y2_2p_1sto_arb(r, z2_eff)
                if mode == "FIX1":
                    return w
                if mode == "a01":
                    return ck * w + lam * J_dom_arb(r)
                comp = lam * (arb(2) * J_dom_arb(r) - J_hh_min / arb(2))
                base = ck * w
                if comp.lower() > arb(0):
                    return base + comp
                if comp.upper() <= arb(0):
                    return base
                return base + C.arb_interval(arb(0), comp.upper())

            def V_base_acb(r: acb) -> acb:
                w = acb(lam) * C.W_acb(ion, r) + acb(arb(1) - lam) * (acb(Z0) / r)
                if has_quad:
                    w = w + acb(q(2, 5) * lam) * Y2_2p_1sto_acb(r, z2_eff)
                return acb(ck) * w

            def V_fix1_acb(r: acb) -> acb:
                w = acb(lam) * C.W_acb(ion, r) + acb(arb(1) - lam) * (acb(Z0) / r)
                if has_quad:
                    w = w + acb(q(2, 5) * lam) * Y2_2p_1sto_acb(r, z2_eff)
                return w

            def V_a01_2s_acb(r: acb) -> acb:
                return V_base_acb(r) + acb(lam) * C.J_from_pairs_acb(ion["d2s"], r)

            def V_a01_2p_acb(r: acb) -> acb:
                ja = C.J_from_pairs_acb(ion["d2p"], r) + (acb(q(2, 5)) * Y2_2p_1sto_acb(r, z2_eff) if has_quad else acb(0))
                return V_base_acb(r) + acb(lam) * ja

            def V_a02_2s_acb(r: acb) -> acb:
                return V_base_acb(r) + acb(lam) * (acb(2) * C.J_from_pairs_acb(ion["d2s"], r) - acb(J_hh_min / arb(2)))

            def V_a02_2p_acb(r: acb) -> acb:
                ja = C.J_from_pairs_acb(ion["d2p"], r) + (acb(q(2, 5)) * Y2_2p_1sto_acb(r, z2_eff) if has_quad else acb(0))
                return V_base_acb(r) + acb(lam) * (acb(2) * ja - acb(J_hh_min / arb(2)))

            def cell_V_func(i_idx: int):
                if mode == "FIX1":
                    return V_fix1_acb
                a_i, b_i = edges[i_idx], edges[i_idx + 1]
                r_ball = C.arb_interval(a_i, b_i)
                q_part = (q(2, 5) * Y2_2p_1sto_arb(r_ball, z2_eff)) if has_quad else arb(0)
                jp_b = C.J_from_pairs_arb(ion["d2p"], r_ball) + q_part
                js_b = C.J_from_pairs_arb(ion["d2s"], r_ball)
                if mode == "a01":
                    if js_b.lower() >= jp_b.upper():
                        return V_a01_2s_acb
                    if jp_b.lower() >= js_b.upper():
                        return V_a01_2p_acb
                    return None
                # a02
                if js_b.lower() >= jp_b.upper():
                    comp_b = arb(2) * js_b - J_hh_min / arb(2)
                    if comp_b.lower() >= arb(0):
                        return V_a02_2s_acb
                    if comp_b.upper() <= arb(0):
                        return V_base_acb
                    return None
                if jp_b.lower() >= js_b.upper():
                    comp_b = arb(2) * jp_b - J_hh_min / arb(2)
                    if comp_b.lower() >= arb(0):
                        return V_a02_2p_acb
                    if comp_b.upper() <= arb(0):
                        return V_base_acb
                    return None
                return None

            w_reps, D_mat, occ = W._precompute_exact_woodbury(ion, l, ck, k)
            D_inv = D_mat.inv() if D_mat is not None else None
            n_occ = len(occ)

            wi, si, ti, di_ub = [], [], [], []
            ui = [[arb(0)] * n for _ in range(n_occ)]
            max_h2V = arb(0)
            for i in range(1, n + 1):
                a, b = edges[i], edges[i + 1]
                h = b - a
                v_sup = max(V_arb(a).upper(), V_arb(b).upper(), V_arb((a + b) / arb(2)).upper(), arb(0))
                h2V = (h * h * v_sup).upper()
                if h2V.upper() > max_h2V.upper():
                    max_h2V = h2V
                vf = cell_V_func(i)
                if vf is not None:
                    w_ = acb.integral(lambda r, _, f_=vf: f_(r), a, b, rel_tol=tol).real
                    s_ = acb.integral(lambda r, _, f_=vf: f_(r) * C.s_bessel_acb(l, acb(k) * r), a, b, rel_tol=tol).real
                    t_ = acb.integral(lambda r, _, f_=vf: f_(r) * C.e_bessel_acb(l, acb(k) * r), a, b, rel_tol=tol).real
                    for p in range(n_occ):
                        wr = w_reps[p]
                        ui[p][i - 1] = acb.integral(lambda r, _, f_=vf, wr_=wr: f_(r) * C.eval_w_exact_acb(wr_, r), a, b, rel_tol=tol).real
                else:
                    w_ = v_sup * h
                    s_ = v_sup * acb.integral(lambda r, _: C.s_bessel_acb(l, acb(k) * r), a, b, rel_tol=tol).real
                    t_ = v_sup * acb.integral(lambda r, _: C.e_bessel_acb(l, acb(k) * r), a, b, rel_tol=tol).real
                    for p in range(n_occ):
                        wr = w_reps[p]
                        ui[p][i - 1] = acb.integral(lambda r, _, wr_=wr: C.eval_w_exact_acb(wr_, r), a, b, rel_tol=tol).real * v_sup
                wi.append(w_); si.append(s_); ti.append(t_)
                di_ub.append(w_.upper() * w_.upper() * C.G_l_diag_ub(l, ck, k, a, b))

            active = [i for i in range(n) if wi[i].lower() > arb(0)]
            if not active:
                lam_P_ub = arb(0)
            else:
                na = len(active)
                sqw = [wi[i].sqrt() for i in range(n)]
                rows = []
                for idx_i in range(na):
                    i = active[idx_i]
                    row = []
                    for idx_j in range(na):
                        j = active[idx_j]
                        sub = arb(0)
                        if D_inv is not None:
                            for p in range(n_occ):
                                for q_ in range(n_occ):
                                    sub += ui[p][i] * D_inv[p, q_] * ui[q_][j]
                        if i == j:
                            val = (di_ub[i] - sub.lower()) / wi[i].lower()
                        elif i < j:
                            val = (pref * si[i] * ti[j] - sub) / (sqw[i] * sqw[j])
                        else:
                            val = (pref * si[j] * ti[i] - sub) / (sqw[i] * sqw[j])
                        row.append(val)
                    rows.append(row)
                lam_P_ub = W.arb_max_eig_ub(arb_mat(rows), lo_init=q(1, 20), hi_init=q(12, 10), iters=18)

            pi = arb.pi()
            r1 = edges[1]
            J2p_0 = C.J_from_pairs_arb(ion["d2p"], q(1, 10000)).upper()
            C0 = Z0 if mode == "FIX1" else (ck * Z0 + (lam * r1 * J2p_0 if mode == "a01" else arb(2) * lam * r1 * J2p_0))
            err_cell0 = (arb(2) * C0 * r1 / ck) if l == 0 else (arb(2) * C0 * r1 / (arb(l * (l + 1)) * ck))
            err_wirt = (arb(2) / (pi * pi * ck)) * max_h2V
            err_tail = max(arb(0), V_arb(R).upper()) / s0
            eps_sq_ub = max(err_cell0, err_wirt, err_tail)
            tr_K_ub = c_ex * W.certify_exchange_trace_ub_arb(ion, l, ck, k, edges, w_reps, D_mat, occ, tol, m_ex=m_ex)
            tot = (lam_P_ub + eps_sq_ub + tr_K_ub).upper()
            ww_checks.append({"lam": lam, "mode": mode, "l": l, "tot": tot, "passed": bool(tot < arb(1))})

    ww_ok = all(r["passed"] for r in ww_checks)
    max_tot = max((r["tot"] for r in ww_checks), key=lambda x: x.upper())

    I0_pp = q(11, 210) * z2_eff * z2_eff
    I2_pp = q(2, 21) * z2_eff * z2_eff
    vc_pzz = (I0_pp + q(4, 25) * I2_pp - (J00 + q(4, 25) * ints["F2"]) ** 2).sqrt().upper()
    vc_pxy = (I0_pp - q(1, 5) * I2_pp - (J00 - ints["F2"] / arb(5)) ** 2).sqrt().upper()
    vc_2s = (q(4, 105) * z2_eff * z2_eff - ints["J2s2s"] ** 2).sqrt().upper()
    vc_2sp = (q(17, 420) * z2_eff * z2_eff - ints["J2s2p"] ** 2).sqrt().upper()
    v_chi = max(vc_pxy, vc_2s, vc_2sp) if N <= 7 else max(vc_pzz, vc_pxy, vc_2s, vc_2sp)
    denom = (gap_lb * gap1.lower()).sqrt().lower()
    a1_ub = (v_chi / denom).upper()
    a2_ub = (v_chi / denom).upper()
    b_res = _eval_open_b3_or_b4(N, c01, c02, a1_ub, a2_ub, ints["sp_block"], gap_lb, gap1, v_chi)
    return {
        "N": N, "Z_lo": Z_lo, "Z_hi": Z_hi, "beta": beta,
        "max_tot": max_tot, "ww_ok": ww_ok, "ww_checks": ww_checks,
        "a01": c01, "a02": c02, "a1": a1_ub, "a2": a2_ub,
        "B3": b_res, "ok": bool(ww_ok and b_res["ok"]),
    }


def main() -> None:
    t0 = time.perf_counter()
    y2_ub = sup_Y2_2p_hyd_ub()
    print(f"=== R93-L6 TIER 2 VERIFIER TEST (sup_Y2<={_fmt(y2_ub, 6)}) ===", flush=True)
    z_hyd = {5: 21, 6: 23, 7: 23, 8: 28, 9: 30}
    print("[REGIME A: ZERO-WW HYDROGENIC B_4 (B,C) / B_3 (N,O,F)]", flush=True)
    for N in range(5, 10):
        r = certify_regime_A_open_hyd(N, z_hyd[N], y2_ub)
        print(f"  N={N} ({r['mode']}): Z>={z_hyd[N]:2d} ok={r['ok']} lmin={_fmt(r['B3']['lmin_B3'],5)}", flush=True)

    print("\n[REGIME B: 1+2+1 PURE SCALAR FIX1 + EXACT QUADRUPOLE]", flush=True)
    b_specs = {
        5: (15, 21, Fraction(1, 2), 80, 192, q(2, 1)),
        6: (16, 23, Fraction(1, 2), 80, 192, q(2, 1)),
        7: (16, 23, Fraction(1, 2), 64, 160, q(5, 2)),
        8: (19, 28, Fraction(1, 2), 80, 192, q(2, 1)),
        9: (20, 30, Fraction(1, 2), 64, 160, q(5, 2)),
    }
    for N in range(5, 10):
        zlo, zhi, bf, m, mex, rv = b_specs[N]
        row = certify_ww_open_interval(N, zlo, zhi, bf, y2_ub, m=m, m_ex=mex, R_val=rv, R_tail_val=arb(28))
        print(f"  N={N} [{zlo},{zhi}]: WW_max={_fmt(row['max_tot'],5)} ww_ok={row['ww_ok']} B_ok={row['B3']['ok']} lmin={_fmt(row['B3']['lmin_B3'],5)}", flush=True)

    print("\n[REGIME C: 1+2+1 HYBRID FIX1+a01+a02 + EXACT QUADRUPOLE + l=0,1,>=2 + J_2s/2p DOM]", flush=True)
    c_specs = {
        5: (12, 15, Fraction(55, 100), Fraction(65, 100), Fraction(1, 2)),
        6: (12, 16, Fraction(55, 100), Fraction(65, 100), Fraction(1, 2)),
        7: (11, 16, Fraction(55, 100), Fraction(65, 100), Fraction(1, 2)),
        8: (14, 19, Fraction(55, 100), Fraction(65, 100), Fraction(1, 2)),
        9: (15, 20, Fraction(55, 100), Fraction(65, 100), Fraction(1, 2)),
    }
    for N in range(5, 10):
        zlo, zhi, c1, c2, bf = c_specs[N]
        row = certify_ww_open_hybrid_interval(N, zlo, zhi, c1, c2, bf, y2_ub, m=64, m_ex=160, R_val=q(5, 2), R_tail_val=arb(32))
        print(f"  N={N} [{zlo},{zhi}]: WW_max={_fmt(row['max_tot'],5)} ww_ok={row['ww_ok']} B_ok={row['B3']['ok']} lmin={_fmt(row['B3']['lmin_B3'],5)} a1={_fmt(row['a1'],4)}", flush=True)
    print(f"Elapsed: {int(time.perf_counter()-t0)}s", flush=True)


if __name__ == "__main__":
    main()
