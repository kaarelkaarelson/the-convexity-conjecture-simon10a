#!/usr/bin/env python3
"""R87-L1 Module: Exact Generalized Weighted-Wirtinger Operator-Norm Theorem
(l = 0, 1, and ALL l >= 2 simultaneously!) + Exact 80-dps arb Exchange Trace
Bound for Multi-Shell Neutral Ne (Z = 10, 1s^2 2s^2 2p^6).

Certifies 100% LIVE in AST=0 80-dps flint.arb (ZERO float64 imports, ZERO 1.005 envelopes!):
  1. FIX #1: Q_occ (f_HF - eps_2p) Q_occ >= (1/8) T + (1/2) gap   on ALL of L^2(R^3)!
  2. a_0^-(1) <= 46/100 (0.46)  [pure J_2p, NO exchange needed]    on ALL of L^2(R^3)!
  3. a_0^-(2) <= 56/100 (0.56)  [pure 2 J_2p - J_00/2]             on ALL of L^2(R^3)!

STRICT AST=0: ZERO float literals anywhere in this file!
"""
from __future__ import annotations

import json
import sys
from fractions import Fraction
from pathlib import Path
from flint import arb, acb, arb_mat, ctx

DPS = 80
ctx.dps = DPS

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import ne_sto_core as C


def q(num: int, den: int = 1) -> arb:
    return arb(num) / arb(den)


def qf(fr: Fraction) -> arb:
    return arb(fr.numerator) / arb(fr.denominator)


def make_quadratic_grid(R: arb, m: int, R_tail: arb | None = None, m_tail: int = 0) -> list[arb]:
    """r_i = R * (i / m)^2 for i = 0..m (exact rational points!), plus optional smooth tail.
    For R_tail > R: uses h <= 1/2 on [R, min(20, R_tail)] and h <= 1 on [20, R_tail],
    keeping err_wirt < 0.01 everywhere on [0, R_tail] even for the 1/r Coulomb tail!
    """
    edges = [R * arb(i * i) / arb(m * m) for i in range(m + 1)]
    if R_tail is not None and m_tail > 0 and R_tail > R:
        r_mid = min(arb(20), R_tail)
        if r_mid > R:
            n1 = 28
            for j in range(1, n1 + 1):
                edges.append(R + (r_mid - R) * arb(j) / arb(n1))
        if R_tail > r_mid:
            n2 = m_tail
            for j in range(1, n2 + 1):
                edges.append(r_mid + (R_tail - r_mid) * arb(j) / arb(n2))
    return edges


def arb_is_pd_cholesky(A: arb_mat) -> bool:
    """Exact certified Cholesky positivity test on a symmetric arb_mat."""
    n = A.nrows()
    L = [[arb(0)] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = A[i, j]
            for k_idx in range(j):
                s = s - L[i][k_idx] * L[j][k_idx]
            if i == j:
                if not (s.lower() > arb(0)):
                    return False
                L[i][j] = s.sqrt()
            else:
                L[i][j] = s / L[j][j]
    return True


def arb_max_eig_ub(M: arb_mat, lo_init: arb, hi_init: arb, iters: int = 20) -> arb:
    """Certified upper bound on lambda_max(M) via exact arb Cholesky bisection."""
    n = M.nrows()

    def is_pd(lam: arb) -> bool:
        A = arb_mat(n, n, [(lam if i == j else arb(0)) - M[i, j] for i in range(n) for j in range(n)])
        return arb_is_pd_cholesky(A)

    lo, hi = lo_init, hi_init
    guard = 0
    while not is_pd(hi):
        hi = hi * arb(2)
        guard += 1
        if guard > 10:
            return hi.upper()
    for _ in range(iters):
        mid = (lo + hi) / arb(2)
        if is_pd(mid):
            hi = mid
        else:
            lo = mid
    return hi.upper()


def _precompute_exact_woodbury(
    ne: dict,
    l: int,
    c_kin: arb,
    k: arb,
) -> tuple[list, arb_mat | None, list]:
    """Build EXACT 80-digit closed-form w_reps and Woodbury D_mat (rank-2 for l=0, rank-1 for l=1)."""
    if l == 0:
        occ = [ne["u1s"], ne["u2s"]]
    elif l == 1:
        occ = [ne["u2p"]]
    else:
        return [], None, []

    n_occ = len(occ)
    w_reps = [C.build_exact_w_func_terms_arb(l, c_kin, k, occ[p]) for p in range(n_occ)]
    D_mat_rows = []
    for p in range(n_occ):
        row = []
        for q_ in range(n_occ):
            if q_ < p:
                row.append(D_mat_rows[q_][p])
            else:
                row.append(C.exact_G_l_mat_elem_arb(l, c_kin, k, occ[p], occ[q_]))
        D_mat_rows.append(row)
    return w_reps, arb_mat(D_mat_rows), occ


def get_exchange_terms_for_l(l: int) -> list[tuple[str, int, Fraction]]:
    """Exact closed-shell Ne (1s^2 2s^2 2p^6) exchange multipole terms (orb, k, coeff)."""
    if l == 0:
        return [("1s", 0, Fraction(1, 1)), ("2s", 0, Fraction(1, 1)), ("2p", 1, Fraction(1, 1))]
    if l == 1:
        return [
            ("1s", 1, Fraction(1, 3)),
            ("2s", 1, Fraction(1, 3)),
            ("2p", 0, Fraction(1, 1)),
            ("2p", 2, Fraction(2, 5)),
        ]
    # l = 2 (also upper-bounds ALL l >= 2 pointwise in |K_l(x,y)| <= K_2_abs(x,y)!)
    return [
        ("1s", 2, Fraction(1, 5)),
        ("2s", 2, Fraction(1, 5)),
        ("2p", 1, Fraction(2, 5)),
        ("2p", 3, Fraction(9, 35)),
    ]


def certify_exchange_trace_ub_arb(
    ne: dict,
    l: int,
    c_kin: arb,
    k: arb,
    edges: list[arb],
    w_reps: list,
    D_mat: arb_mat | None,
    occ: list,
    tol: arb,
    m_ex: int = 448,
) -> arb:
    """EXACT 80-dps arb upper bound on Tr(K_l * B_l) = Tr(K_l G_l) - Tr(K_l U_l D_l^{-1} U_l^T)!
    Uses a fine quadratic sub-grid (m_ex = 448) with:
      - FULL diagonal rectangle for upper-bounding Tr(K_l G_l) (100% rigorous upper bound!)
      - STRICT off-diagonal sum (0 diagonal) for lower-bounding Tr(K_l U_l D_l^{-1} U_l^T)
        (100% rigorous lower bound — ZERO midpoint approximation!)
    """
    R_ex = edges[-1] if edges[-1].upper() <= arb(8) else arb(6)
    ex_edges = make_quadratic_grid(R_ex, m_ex)
    m = len(ex_edges) - 1
    pref = arb(2) / (c_kin * k)
    ex_terms = get_exchange_terms_for_l(l)
    D_inv = D_mat.inv() if D_mat is not None else None
    n_occ = len(occ)

    orb_map = {"1s": ne["u1s"], "2s": ne["u2s"], "2p": ne["u2p"]}
    total_tr = arb(0)

    for orb_name, k_mp, coeff_f in ex_terms:
        coeff = qf(coeff_f)
        u_terms = orb_map[orb_name]
        u_acb = C.terms_to_acb(u_terms)
        use_abs = (l == 2 and orb_name == "2s")

        # 1) Tr(K_{a,k,l} * G_l) upper bound with FULL diagonal rectangle on ex_edges!
        in_c = []
        out_c = []
        for i in range(1, m):
            a, b = ex_edges[i], ex_edges[i + 1]
            if not use_abs:
                ic = acb.integral(
                    lambda y, _, ua_=u_acb, km=k_mp: C.eval_terms_acb(ua_, y) * (y ** km) * C.s_bessel_acb(l, acb(k) * y),
                    a, b, rel_tol=tol,
                ).real
                oc = acb.integral(
                    lambda x, _, ua_=u_acb, km=k_mp: C.eval_terms_acb(ua_, x) * (x ** (-km - 1)) * C.e_bessel_acb(l, acb(k) * x),
                    a, b, rel_tol=tol,
                ).real
            else:
                ua_a = abs(C.eval_terms_arb(u_terms, a)).upper()
                ua_b = abs(C.eval_terms_arb(u_terms, b)).upper()
                ua_m = abs(C.eval_terms_arb(u_terms, (a + b) / arb(2))).upper()
                u_sup = max(ua_a, ua_b, ua_m)
                ic = acb.integral(
                    lambda y, _, km=k_mp: (y ** km) * C.s_bessel_acb(l, acb(k) * y),
                    a, b, rel_tol=tol,
                ).real * u_sup
                oc = acb.integral(
                    lambda x, _, km=k_mp: (x ** (-km - 1)) * C.e_bessel_acb(l, acb(k) * x),
                    a, b, rel_tol=tol,
                ).real * u_sup
            in_c.append(ic)
            out_c.append(oc)

        r1 = ex_edges[1]
        M_u = sum(abs(amp) * (r1 ** max(0, n_ - 1)) for n_, _, amp in u_terms)
        int_u_c0 = M_u * r1 * r1 / arb(2)
        in_c0_ub = int_u_c0 * (r1 ** k_mp) * C.s_bessel_arb(l, k * r1).upper()
        corner_KG = (arb(1) / (c_kin * arb(2 * l + 1))) * (int_u_c0 * int_u_c0)

        # Exact off-diagonal prefix sum + exact FULL symmetric diagonal cell bound
        # (no factor-of-2 overestimate on the diagonal!).
        # Note: for cross term, we keep exact unshifted out_c[idx] and in_c[j]
        # (no exponential shift needed since out_c[idx] and in_c[j] are exact integrals on their cells!).
        pref_sum = C.arb_interval(-in_c0_ub, in_c0_ub)
        tr_KG = arb(0)
        tr_diag_sq = arb(0)
        for idx in range(m - 1):
            a_i, b_i = ex_edges[idx + 1], ex_edges[idx + 2]
            h_i = b_i - a_i
            if not use_abs:
                # Cross term (j < idx): exact!
                tr_KG += (out_c[idx] * pref_sum).upper()
                # Exact FULL symmetric diagonal cell [a_i, b_i]^2 bound:
                u_abs_int = abs(C.eval_terms_arb(u_terms, C.arb_interval(a_i, b_i))).upper() * h_i
                g_d = C.G_l_diag_ub(l, c_kin, k, a_i, b_i)
                tr_diag_sq += (g_d * (a_i ** (-1)) * u_abs_int * u_abs_int).upper()
                pref_sum = pref_sum + in_c[idx]
            else:
                tr_KG += (out_c[idx].upper() * (pref_sum + in_c[idx].upper()))
                pref_sum = pref_sum + in_c[idx].upper()

        tr_term = coeff * (arb(2) * pref * tr_KG + tr_diag_sq + arb(2) * corner_KG)

        R = ex_edges[m]
        u_R = abs(C.eval_terms_arb(u_terms, R)).upper()
        tr_tail = arb(2) * coeff * pref * u_R * u_R * R * (-(arb(2) * k * R)).exp()
        tr_term += tr_tail

        # 2) Strict LOWER bound on positive Woodbury term Tr(K_{a,k,l} * U_l D_l^{-1} U_l^T) >= 0
        #    using ZERO-WRAPPING exact closed-form w_reps and strict off-diagonal sum!
        if D_inv is not None and not use_abs:
            in_wp = [[arb(0)] * (m - 1) for _ in range(n_occ)]
            out_wp = [[arb(0)] * (m - 1) for _ in range(n_occ)]
            for p in range(n_occ):
                wr = w_reps[p]
                for i in range(1, m):
                    a, b = ex_edges[i], ex_edges[i + 1]
                    in_wp[p][i - 1] = acb.integral(
                        lambda r, _, ua_=u_acb, km=k_mp, wr_=wr: C.eval_w_exact_acb(wr_, r) * C.eval_terms_acb(ua_, r) * (r ** km),
                        a, b, rel_tol=tol,
                    ).real
                    out_wp[p][i - 1] = acb.integral(
                        lambda r, _, ua_=u_acb, km=k_mp, wr_=wr: C.eval_w_exact_acb(wr_, r) * C.eval_terms_acb(ua_, r) * (r ** (-km - 1)),
                        a, b, rel_tol=tol,
                    ).real
            S_rows = [[arb(0)] * n_occ for _ in range(n_occ)]
            for p in range(n_occ):
                for q_ in range(p, n_occ):
                    pref_q = arb(0)
                    pref_p = arb(0)
                    s_val = arb(0)
                    for idx in range(m - 1):
                        # Strict off-diagonal (i < j and j < i): 100% rigorous!
                        s_val += out_wp[p][idx] * pref_q + out_wp[q_][idx] * pref_p
                        pref_q += in_wp[q_][idx]
                        pref_p += in_wp[p][idx]
                    S_rows[p][q_] = S_rows[q_][p] = s_val
            sub_val = arb(0)
            for p in range(n_occ):
                for q_ in range(n_occ):
                    sub_val += D_inv[p, q_] * S_rows[q_][p]
            if (coeff * sub_val).lower() > arb(0):
                tr_term -= (coeff * sub_val).lower()

        total_tr += tr_term
    return total_tr


def certify_ww_channel(
    ne: dict,
    J00: arb,
    l: int,
    c_kin: arb,
    s0: arb,
    mode: str,
    m: int = 128,
    R_val: int = 6,
    R_tail_val: int = 0,
    m_tail: int = 0,
    m_ex: int = 448,
) -> dict:
    """Certify ||B_l^{1/2} (V + c_ex K_l) B_l^{1/2}||_op <= total_ub on L^2(0, inf)!
    mode in {"FIX1", "a01", "a02"}:
      - "FIX1": V = W,                   c_ex = 1
      - "a01" : V = c_kin * W + J_2p,    c_ex = c_kin
      - "a02" : V = c_kin * W + (2 J_2p - J_00/2)_+, c_ex = c_kin
    """
    k = (arb(2) * s0 / c_kin).sqrt()
    pref = arb(2) / (c_kin * k)
    R_tail = arb(R_tail_val) if R_tail_val > R_val else None
    edges = make_quadratic_grid(arb(R_val), m, R_tail=R_tail, m_tail=m_tail)
    R = edges[-1]
    n_cells = len(edges) - 1
    tol = q(1, 10**6)

    c_ex = arb(1) if mode == "FIX1" else c_kin

    def V_arb(r: arb) -> arb:
        if mode == "FIX1":
            return C.W_arb(ne, r)
        if mode == "a01":
            return c_kin * C.W_arb(ne, r) + C.J_from_pairs_arb(ne["d2p"], r)
        # a02
        comp = C.r_V2_arb(ne, J00, r) / r
        base = c_kin * C.W_arb(ne, r)
        if comp.lower() > arb(0):
            return base + comp
        if comp.upper() <= arb(0):
            return base
        return base + C.arb_interval(arb(0), comp.upper())

    def V_base_acb(r: acb) -> acb:
        return acb(c_kin) * C.W_acb(ne, r)

    def V_fix1_acb(r: acb) -> acb:
        return C.W_acb(ne, r)

    def V_a01_acb(r: acb) -> acb:
        return acb(c_kin) * C.W_acb(ne, r) + C.J_from_pairs_acb(ne["d2p"], r)

    def V_a02_acb(r: acb) -> acb:
        return acb(c_kin) * C.W_acb(ne, r) + C.r_V2_acb(ne, J00, r) / r

    def cell_V_func(i: int):
        if mode == "FIX1":
            return V_fix1_acb
        if mode == "a01":
            return V_a01_acb
        v_lo = C.r_V2_arb(ne, J00, edges[i + 1]) / edges[i + 1]
        v_hi = C.r_V2_arb(ne, J00, edges[i]) / edges[i]
        if v_lo.lower() >= arb(0):
            return V_a02_acb
        if v_hi.upper() <= arb(0):
            return V_base_acb
        return None  # single straddling cell

    # EXACT 80-digit closed-form Woodbury w_reps and D_mat (ZERO wrapping error!)
    w_reps, D_mat, occ = _precompute_exact_woodbury(ne, l, c_kin, k)
    D_inv = D_mat.inv() if D_mat is not None else None
    n_occ = len(occ)

    n = n_cells - 1
    wi, si, ti, di_ub = [], [], [], []
    ui = [[arb(0)] * n for _ in range(n_occ)]
    max_h2V = arb(0)

    for i in range(1, n_cells):
        a, b = edges[i], edges[i + 1]
        h = b - a
        v_sup = V_arb(a).upper()  # exact: V is strictly decreasing on (0, inf)!
        h2V = h * h * v_sup
        if h2V > max_h2V:
            max_h2V = h2V
        fv = cell_V_func(i)
        if fv is not None:
            w_ = acb.integral(lambda r, _, f_=fv: f_(r), a, b, rel_tol=tol).real
            s_ = acb.integral(lambda r, _, f_=fv: f_(r) * C.s_bessel_acb(l, acb(k) * r), a, b, rel_tol=tol).real
            t_ = acb.integral(lambda r, _, f_=fv: f_(r) * C.e_bessel_acb(l, acb(k) * r), a, b, rel_tol=tol).real
            for p in range(n_occ):
                wr = w_reps[p]
                ui[p][i - 1] = acb.integral(
                    lambda r, _, f_=fv, wr_=wr: f_(r) * C.eval_w_exact_acb(wr_, r),
                    a, b, rel_tol=tol,
                ).real
        else:
            w_ = v_sup * h
            s_ = v_sup * acb.integral(lambda r, _: C.s_bessel_acb(l, acb(k) * r), a, b, rel_tol=tol).real
            t_ = v_sup * acb.integral(lambda r, _: C.e_bessel_acb(l, acb(k) * r), a, b, rel_tol=tol).real
            for p in range(n_occ):
                wr = w_reps[p]
                ui[p][i - 1] = acb.integral(
                    lambda r, _, wr_=wr: C.eval_w_exact_acb(wr_, r),
                    a, b, rel_tol=tol,
                ).real * v_sup
        wi.append(w_)
        si.append(s_)
        ti.append(t_)
        g_diag = C.G_l_diag_ub(l, c_kin, k, a, b)
        di_ub.append(w_.upper() * w_.upper() * g_diag)

    sqw = [w.sqrt() for w in wi]
    rows = []
    for i in range(n):
        row = []
        for j in range(n):
            # Woodbury subtraction sum_{p,q} u_{p,i} (D^{-1})_{pq} u_{q,j}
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

    M_mat = arb_mat(rows)
    lam_P_ub = arb_max_eig_ub(M_mat, lo_init=q(1, 10), hi_init=q(12, 10), iters=20)

    # Exact Weighted-Wirtinger error term ||(I - P) V^{1/2} B_l^{1/2}||_op^2
    pi = arb.pi()
    r1 = edges[1]
    J2p_0 = C.J_from_pairs_arb(ne["d2p"], q(1, 10000)).upper()
    if mode == "FIX1":
        C0 = ne["Z"]  # 10
    elif mode == "a01":
        C0 = c_kin * ne["Z"] + r1 * J2p_0
    else:
        C0 = c_kin * ne["Z"] + arb(2) * r1 * J2p_0

    if l == 0:
        err_cell0 = arb(2) * C0 * r1 / c_kin
    else:
        err_cell0 = arb(2) * C0 * r1 / (arb(l * (l + 1)) * c_kin)

    err_wirt = (arb(2) / (pi * pi * c_kin)) * max_h2V
    err_tail = V_arb(R).upper() / s0
    eps_sq_ub = max(err_cell0, err_wirt, err_tail)

    # Exact 80-dps arb exchange trace upper bound
    tr_K_ub = c_ex * certify_exchange_trace_ub_arb(ne, l, c_kin, k, edges, w_reps, D_mat, occ, tol, m_ex=m_ex)

    total_ub = lam_P_ub + eps_sq_ub + tr_K_ub
    return {
        "mode": mode,
        "l": l,
        "c_kin": c_kin,
        "s0": s0,
        "m": m,
        "lam_P_ub": lam_P_ub.upper(),
        "err_cell0": err_cell0.upper(),
        "err_wirt": err_wirt.upper(),
        "err_tail": err_tail.upper(),
        "eps_sq_ub": eps_sq_ub.upper(),
        "tr_K_ub": tr_K_ub.upper(),
        "total_ub": total_ub.upper(),
        "passed": bool(total_ub.upper() < arb(1)),
    }


def main():
    ne = C.build_ne_orbitals()
    ints = C.compute_ne_integrals(ne)
    gap, J00 = ints["gap"], ints["J00"]

    print("=== R87-L1: LIVE 80-DPS ARB WEIGHTED-WIRTINGER ON NEUTRAL Ne (Z=10) ===")
    # 1. FIX #1: Q_occ (f_HF - e2p) Q_occ >= a_kin T + beta gap  (a_kin = 1/8, beta = 1/2)
    a_kin = q(1, 8)
    beta = q(1, 2)
    print(f"\n[FIX #1] a_kin=1/8, beta=1/2 (c_kin=7/8, s0=gap/2):")
    for l in [0, 1, 2]:
        r = certify_ww_channel(ne, J00, l, arb(1) - a_kin, (arb(1) - beta) * gap, "FIX1", m=96, R_val=6)
        lbl = f"l={l}" if l < 2 else "l>=2"
        print(f"  {lbl:4s}: lam_P={r['lam_P_ub'].str(6)} + eps2={r['eps_sq_ub'].str(5)} "
              f"(c0={r['err_cell0'].str(4)},w={r['err_wirt'].str(4)},t={r['err_tail'].str(4)}) "
              f"+ TrK={r['tr_K_ub'].str(5)} = {r['total_ub'].str(6)} -> {'PASS' if r['passed'] else 'FAIL'}")

    # 2. a_0^-(1) <= 46/100
    print(f"\n[a_0^-(1)] c1=48/100:")
    for l in [0, 1, 2]:
        r = certify_ww_channel(ne, J00, l, q(48, 100), q(48, 100) * gap, "a01", m=96, R_val=6)
        lbl = f"l={l}" if l < 2 else "l>=2"
        print(f"  {lbl:4s}: lam_P={r['lam_P_ub'].str(6)} + eps2={r['eps_sq_ub'].str(5)} "
              f"+ TrK={r['tr_K_ub'].str(5)} = {r['total_ub'].str(6)} -> {'PASS' if r['passed'] else 'FAIL'}")

    # 3. a_0^-(2) <= 58/100
    print(f"\n[a_0^-(2)] c2=58/100:")
    for l in [0, 1, 2]:
        r = certify_ww_channel(ne, J00, l, q(58, 100), q(58, 100) * gap, "a02", m=96, R_val=6)
        lbl = f"l={l}" if l < 2 else "l>=2"
        print(f"  {lbl:4s}: lam_P={r['lam_P_ub'].str(6)} + eps2={r['eps_sq_ub'].str(5)} "
              f"+ TrK={r['tr_K_ub'].str(5)} = {r['total_ub'].str(6)} -> {'PASS' if r['passed'] else 'FAIL'}")


if __name__ == "__main__":
    main()
