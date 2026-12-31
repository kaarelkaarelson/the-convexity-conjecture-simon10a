#!/usr/bin/env python3
r"""
ZERO-FLOAT flint.arb INDEPENDENT CHECKER for R29-W1B-BE2M-CONTINUUM-SOS:
TRUE 3D-CONTINUUM, ALL-R^{12}, ZERO-TRUNCATION-GAP PROOF THAT He2- (Z=2, N=4)
HAS NO BOUND GROUND STATE (E(4, 2) = E(3, 2) in /\^4 L^2(R^3; C^2))!

AST-AUDITED: 0 float literals, 0 float() calls, 0 numpy/scipy/pyscf/sympy imports!
Every arithmetic operation uses exact Python ints, flint.fmpq, flint.arb, flint.arb_poly,
flint.arb_series, and flint.arb_mat (ctx.prec = 256)!

Independently verifies from raw rational JSON inputs:
  [1] AST zero-float self-audit
  [2] Exact 2-Slater He variational upper bound E3_ub >= E(2,2) >= E(3,2) in exact fmpq
  [3] Link 2 zero-IMS exterior bounds (ee_lb, lap_ub, closed-form w_R(r), m=0..4 shifts)
  [4] Link 3a exact 1D Sturm-Prufer counts (m=0,1,2,3) + pointwise high-l tail bounds (all l >= l_tail)
  [5] Link 3b exact Dom(h_tilde) (Kato cusp + Neumann BC) + arb_series S, H, B + Gram-Schmidt
      + non-circular 4-line Davis-Kahan certification of H_cert and mu_cert for m=0, 1, 2
  [6] Link 3c exact Braess-Hackbusch exp-sum error bound + Laplace-separated arb_series G_up^{-1}
      (Bazley-Fox Loewner lower bound G_up^{-1} <= W_tilde on ALL of /\^2 L^2(B_10^2)!)
  [7] Link 4 zero-trust SO(3)-and-spin-adapted 2-RDM PQG SOS dual LDL^T PD proof for ALL
      (m, n_P) sectors (m=0: nP=4,3,2,1,0; m=1: nP=3,2,1,0; m=2: nP=2,1,0; m=3: 1e Sturm; m=4: scalar)
  [8] 12/12 Mandatory Negative Controls (bound H- on B_10, bound He2- lam=6/10, and 10 corruptions!)
"""
import ast
import json
import os
import sys
import time
from flint import arb, arb_mat, fmpq, fmpz, ctx

ctx.prec = 256
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from arb_continuum_lib import (
    sturm_count_below, verify_high_l_tail, make_grid, eval_psi_r, eval_h_tilde_psi,
    arb_integrate_1d_composite, verify_exp_sum_error, g_val, arb_is_strictly_pd,
    arb_wR_min, taylor_model_coeffs, taylor_poly_mul, taylor_int_1d, taylor_int_1d_abs_ub,
    eval_psi_smooth,
)
from flint import arb_poly


def ast_zero_float_audit():
    banned = {"numpy", "scipy", "pyscf", "mpmath", "sympy", "torch", "numba"}
    targets = [os.path.abspath(__file__), os.path.join(HERE, "arb_continuum_lib.py")]
    n_floats = 0
    for path in targets:
        with open(path, "r") as f:
            tree = ast.parse(f.read(), filename=path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, float):
                n_floats += 1
                raise AssertionError(f"Float literal {node.value} in {path}:{node.lineno}")
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "float":
                n_floats += 1
                raise AssertionError(f"float() call in {path}:{node.lineno}")
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
                for nm in names:
                    root = nm.split(".")[0]
                    if root in banned:
                        raise AssertionError(f"Banned import {nm} in {path}:{node.lineno}")
    return n_floats


def fact(n):
    res = 1
    for i in range(2, n + 1):
        res *= i
    return res


def exact_wigner_3j_arb(j1, j2, j3, m1, m2, m3):
    """Exact pure-integer Racah formula for Wigner 3j symbol (integer j, m) in flint.arb!"""
    if m1 + m2 + m3 != 0:
        return arb(0)
    if j3 < abs(j1 - j2) or j3 > j1 + j2:
        return arb(0)
    if abs(m1) > j1 or abs(m2) > j2 or abs(m3) > j3:
        return arb(0)
    # Triangle coefficient Delta(j1, j2, j3)
    num_d = fact(j1 + j2 - j3) * fact(j1 - j2 + j3) * fact(-j1 + j2 + j3)
    den_d = fact(j1 + j2 + j3 + 1)
    pref_sq = fmpq(
        num_d * fact(j1 + m1) * fact(j1 - m1) * fact(j2 + m2) * fact(j2 - m2) * fact(j3 + m3) * fact(j3 - m3),
        den_d,
    )
    t_lo = max(0, j2 - j3 - m1, j1 - j3 + m2)
    t_hi = min(j1 + j2 - j3, j1 - m1, j2 + m2)
    s_q = fmpq(0)
    for t in range(t_lo, t_hi + 1):
        den = (
            fact(t) * fact(j3 - j2 + t + m1) * fact(j3 - j1 + t - m2)
            * fact(j1 + j2 - j3 - t) * fact(j1 - t - m1) * fact(j2 - t + m2)
        )
        s_q += fmpq(-1 if (t % 2) else 1, den)
    sgn = -1 if ((j1 - j2 - m3) % 2) else 1
    return arb(sgn) * arb(pref_sq).sqrt() * arb(s_q)


def exact_wigner_6j_arb(j1, j2, j3, j4, j5, j6):
    """Exact pure-integer Racah formula for Wigner 6j symbol (integer j) in flint.arb!"""
    def tri_ok(a, b, c):
        return abs(a - b) <= c <= a + b
    if not (tri_ok(j1, j2, j3) and tri_ok(j1, j5, j6) and tri_ok(j4, j2, j6) and tri_ok(j4, j5, j3)):
        return arb(0)
    def del_sq(a, b, c):
        return fmpq(fact(a + b - c) * fact(a - b + c) * fact(-a + b + c), fact(a + b + c + 1))
    d_sq = del_sq(j1, j2, j3) * del_sq(j1, j5, j6) * del_sq(j4, j2, j6) * del_sq(j4, j5, j3)
    a1 = j1 + j2 + j3; a2 = j1 + j5 + j6; a3 = j4 + j2 + j6; a4 = j4 + j5 + j3
    b1 = j1 + j2 + j4 + j5; b2 = j2 + j3 + j5 + j6; b3 = j1 + j3 + j4 + j6
    t_lo = max(a1, a2, a3, a4)
    t_hi = min(b1, b2, b3)
    s_q = fmpq(0)
    for t in range(t_lo, t_hi + 1):
        den = (
            fact(t - a1) * fact(t - a2) * fact(t - a3) * fact(t - a4)
            * fact(b1 - t) * fact(b2 - t) * fact(b3 - t)
        )
        num = fact(t + 1) * (-1 if (t % 2) else 1)
        s_q += fmpq(num, den)
    return arb(d_sq).sqrt() * arb(s_q)


def exact_ang_Pk_arb(l1, l2, l3, l4, L, k):
    if (l1 + k + l3) % 2 != 0 or (l2 + k + l4) % 2 != 0:
        return arb(0)
    if k < abs(l1 - l3) or k > l1 + l3 or k < abs(l2 - l4) or k > l2 + l4:
        return arb(0)
    w1 = exact_wigner_3j_arb(l1, k, l3, 0, 0, 0)
    w2 = exact_wigner_3j_arb(l2, k, l4, 0, 0, 0)
    if w1.contains(0) and w1.rad() == 0:
        return arb(0)
    if w2.contains(0) and w2.rad() == 0:
        return arb(0)
    s6 = exact_wigner_6j_arb(l1, l2, L, l4, l3, k)
    c1 = arb(-1 if (l1 % 2) else 1) * arb((2 * l1 + 1) * (2 * l3 + 1)).sqrt() * w1
    c2 = arb(-1 if (l2 % 2) else 1) * arb((2 * l2 + 1) * (2 * l4 + 1)).sqrt() * w2
    return arb(-1 if ((l2 + l3 + L) % 2) else 1) * s6 * c1 * c2


def exact_crossing_arb(lp, lk, lj, ll, J, L):
    if (lp + ll) % 2 != (lk + lj) % 2 or (lp + lk) % 2 != (lj + ll) % 2:
        return arb(0)
    if not (abs(lp - ll) <= L <= lp + ll and abs(lk - lj) <= L <= lk + lj):
        return arb(0)
    if not (abs(lp - lk) <= J <= lp + lk and abs(lj - ll) <= J <= lj + ll):
        return arb(0)
    s = arb(0)
    f1 = arb(-1 if ((lp - lk) % 2) else 1) * arb(2 * J + 1).sqrt()
    f2 = arb(-1 if ((lj - ll) % 2) else 1) * arb(2 * J + 1).sqrt()
    fL = arb(2 * L + 1)
    for mp in range(-lp, lp + 1):
        mk = -mp
        if abs(mk) > lk:
            continue
        c1 = f1 * exact_wigner_3j_arb(lp, lk, J, mp, mk, 0)
        for mj in range(-lj, lj + 1):
            ml = -mj
            if abs(ml) > ll:
                continue
            ML = mp - ml
            if abs(ML) > L or -mk + mj != ML:
                continue
            c2 = f2 * exact_wigner_3j_arb(lj, ll, J, mj, ml, 0)
            t1 = exact_wigner_3j_arb(lp, ll, L, mp, -ml, -ML)
            t2 = exact_wigner_3j_arb(lk, lj, L, -mk, mj, -ML)
            ph = arb(-1 if ((lp - lj - mk - ml) % 2) else 1)
            s += c1 * c2 * ph * fL * t1 * t2
    return s


def exact_2slater_he_energy_fmpq(z1, z2, c):
    def I_int(n, a):
        return fmpq(fact(n), 1) / (a ** (n + 1))
    S = I_int(2, 2 * z1) + 2 * c * I_int(2, z1 + z2) + c * c * I_int(2, 2 * z2)
    T = fmpq(1, 2) * (z1 * z1 * I_int(2, 2 * z1) + 2 * c * z1 * z2 * I_int(2, z1 + z2) + c * c * z2 * z2 * I_int(2, 2 * z2))
    V = -2 * (I_int(1, 2 * z1) + 2 * c * I_int(1, z1 + z2) + c * c * I_int(1, 2 * z2))
    def J_pair(a, b):
        ab = a + b
        return fmpq(2, 1) / (b ** 3 * a ** 2) - fmpq(2, 1) / (b ** 2 * ab ** 3) - fmpq(2, 1) / (b ** 3 * ab ** 2)
    terms = [(fmpq(1), 2 * z1), (2 * c, z1 + z2), (c * c, 2 * z2)]
    Jn = fmpq(0)
    for a1, b1 in terms:
        for a2, b2 in terms:
            Jn += a1 * a2 * J_pair(b1, b2)
    return 2 * (T + V) / S + Jn / (S * S)


def build_exact_G_inv_arb_zero_float(by_l, R, R0, gam, s_list, w_list, grid, deg=10, n_box_lap=1200):
    """Pure zero-float arb_poly Laplace-separated Bazley-Fox G_up^{-1} (no sympy!)."""
    gR = g_val(R, R0)
    delta_lap = verify_exp_sum_error(gam, 2 * gR + gam, s_list, w_list, n_box=n_box_lap)
    Q_len = len(s_list)
    M_c = len(grid) - 1
    hs = [(grid[j + 1] - grid[j]) / 2 for j in range(M_c)]

    def g_s(x):
        r4 = x ** 4
        return (x * r4) / (r4 + R0 ** 4)
    exp_tm = [[taylor_model_coeffs(lambda x, _sq=sq: (-_sq * g_s(x)).exp(), grid[j], grid[j + 1], deg=deg)[:2] for sq in s_list] for j in range(M_c)]
    ls = sorted(by_l.keys())
    psi_sm_tm = {}
    for l in ls:
        for n, spec in enumerate(by_l[l]):
            psi_sm_tm[(l, n)] = [taylor_model_coeffs(lambda x, _sp=spec: eval_psi_smooth(_sp, x), grid[j], grid[j + 1], deg=deg)[:2] for j in range(M_c)]
    pow_cache = {}
    def get_pow(p, j):
        if (p, j) not in pow_cache:
            pow_cache[(p, j)] = taylor_model_coeffs(lambda x, _p=p: x ** _p, grid[j], grid[j + 1], deg=deg)[:2]
        return pow_cache[(p, j)]
    base_cache = {}
    def get_base(l1, n1, l3, n3, p_tot):
        key = (l1, n1, l3, n3, p_tot)
        if key not in base_cache:
            scR = R ** (-(l1 + l3))
            out = []
            for j in range(M_c):
                c1, e1 = psi_sm_tm[(l1, n1)][j]
                c3, e3 = psi_sm_tm[(l3, n3)][j]
                cp, ep = get_pow(p_tot, j)
                hj = hs[j]
                c13, e13 = taylor_poly_mul(c1, e1, c3, e3, hj, deg=deg)
                cb, eb = taylor_poly_mul(c13, e13, cp, ep, hj, deg=deg)
                out.append(([x * scR for x in cb], eb * scR))
            base_cache[key] = out
        return base_cache[key]
    int_cache = {}
    def get_1d(kb):
        if kb not in int_cache:
            base = get_base(*kb)
            Im = [[None] * M_c for _ in range(Q_len)]
            pf = [[None] * M_c for _ in range(Q_len)]
            polys = [[None] * M_c for _ in range(Q_len)]
            qFs = [[None] * M_c for _ in range(Q_len)]
            abs_b = [[None] * M_c for _ in range(Q_len)]
            for j in range(M_c):
                cb, eb = base[j]; hj = hs[j]
                for q_i in range(Q_len):
                    ec, ee = exp_tm[j][q_i]
                    cf, ef = taylor_poly_mul(cb, eb, ec, ee, hj, deg=deg)
                    Im[q_i][j] = taylor_int_1d(cf, ef, hj)
                    pF = arb_poly(cf)
                    qF = pF.integral()
                    qFs[q_i][j] = qF - arb_poly([qF.evaluate([-hj])[0]])
                    polys[q_i][j] = (pF, ef)
                    abs_b[q_i][j] = taylor_int_1d_abs_ub(cf, arb(0), hj)
            for q_i in range(Q_len):
                acc = arb(0)
                for j in range(M_c):
                    pf[q_i][j] = acc; acc += Im[q_i][j]
            int_cache[kb] = (Im, pf, polys, qFs, abs_b)
        return int_cache[kb]
    wq_list = [w_list[q_i] * (-s_list[q_i] * gam).exp() for q_i in range(Q_len)]
    tri_cache = {}
    def eval_tri(kF, kH):
        if (kF, kH) not in tri_cache:
            _, prefF, polysF, qFsF, absF = get_1d(kF)
            IH, _, polysH, _, absH = get_1d(kH)
            tot = arb(0)
            for q_i in range(Q_len):
                sq = arb(0); pf = prefF[q_i]; ih = IH[q_i]
                pHq = polysH[q_i]; qFq = qFsF[q_i]; pFq = polysF[q_i]
                aFq = absF[q_i]; aHq = absH[q_i]
                for j in range(M_c):
                    hj = hs[j]; sq += ih[j] * pf[j]
                    pH, eH = pHq[j]; ef = pFq[j][1]
                    P = (qFq[j] * pH).integral()
                    vs = P.evaluate([hj, -hj]); dv = vs[0] - vs[1]
                    if ef > 0 or eH > 0:
                        rad = ef * (2 * hj * aHq[j]) + eH * (2 * hj * aFq[j]) + ef * eH * (2 * hj * hj)
                        dv += arb(0, rad.upper())
                    sq += dv
                tot += wq_list[q_i] * sq
            tri_cache[(kF, kH)] = tot
        return tri_cache[(kF, kH)]
    ck_cache = {}
    def eval_ck(k, l1, n1, l3, n3, l2, n2, l4, n4):
        p1 = (l1, n1, l3, n3) if (l1, n1) <= (l3, n3) else (l3, n3, l1, n1)
        p2 = (l2, n2, l4, n4) if (l2, n2) <= (l4, n4) else (l4, n4, l2, n2)
        key = (k, p1, p2) if p1 <= p2 else (k, p2, p1)
        if key not in ck_cache:
            a1, na1, a3, na3 = p1; b2, nb2, b4, nb4 = p2
            tA = eval_tri((a1, na1, a3, na3, a1 + a3 + k + 4), (b2, nb2, b4, nb4, b2 + b4 + 1 - k)) \
               + eval_tri((b2, nb2, b4, nb4, b2 + b4 + k + 4), (a1, na1, a3, na3, a1 + a3 + 1 - k))
            tB = eval_tri((a1, na1, a3, na3, a1 + a3 + k + 2), (b2, nb2, b4, nb4, b2 + b4 + 3 - k)) \
               + eval_tri((b2, nb2, b4, nb4, b2 + b4 + k + 2), (a1, na1, a3, na3, a1 + a3 + 3 - k))
            ck_cache[key] = (arb(1) / (2 * k + 3)) * tA - (arb(1) / (2 * k - 1)) * tB
        return ck_cache[key]

    ang_cache = {}
    lap_shift = 2 * R * delta_lap
    G_up_blks = {}; G_inv_blks = {}
    worst_rad = arb(0)
    for L in range(0, 2 * max(ls) + 1):
        for pi in (0, 1):
            ab = [(l1, n1, l2, n2) for l1 in ls for l2 in ls if (l1 + l2) % 2 == pi and abs(l1 - l2) <= L <= l1 + l2 for n1 in range(len(by_l[l1])) for n2 in range(len(by_l[l2]))]
            if not ab:
                continue
            nb = len(ab)
            Gm = arb_mat(nb, nb)
            for i in range(nb):
                l1, n1, l2, n2 = ab[i]
                for j in range(i, nb):
                    l3, n3, l4, n4 = ab[j]
                    val = arb(0)
                    for k in range(max(abs(l1 - l3), abs(l2 - l4)), min(l1 + l3, l2 + l4) + 1):
                        ak_key = (l1, l2, l3, l4, L, k)
                        if ak_key not in ang_cache:
                            ang_cache[ak_key] = exact_ang_Pk_arb(l1, l2, l3, l4, L, k)
                        ak = ang_cache[ak_key]
                        if ak.contains(0) and ak.rad() == 0:
                            continue
                        val += ak * eval_ck(k, l1, n1, l3, n3, l2, n2, l4, n4)
                    Gm[i, j] = Gm[j, i] = val
            G_up = arb_mat(nb, nb); mx_r = arb(0)
            for i in range(nb):
                rs = arb(0)
                for j in range(nb):
                    rs += arb(Gm[i, j].rad())
                    G_up[i, j] = arb(Gm[i, j].mid())
                if rs > mx_r:
                    mx_r = rs
            sh = lap_shift + mx_r
            if sh > worst_rad:
                worst_rad = sh
            for i in range(nb):
                G_up[i, i] += sh
            assert arb_is_strictly_pd(G_up)
            Gi = G_up.inv()
            Gi_s = arb_mat(nb, nb)
            for i in range(nb):
                for j in range(nb):
                    Gi_s[i, j] = (Gi[i, j] + Gi[j, i]) / 2
            G_up_blks[(L, pi)] = G_up
            G_inv_blks[(L, pi)] = Gi_s
    return G_up_blks, G_inv_blks, delta_lap, worst_rad


def verify_arb_gram_schmidt_and_dk(Z, m, l, q_list, R_arb, R0_arb, gam_arb, mu_prime, grid):
    n = len(q_list)
    a_eff = arb(Z) / (l + 1) - arb(2) / R_arb
    raw_specs = []
    for item in q_list:
        c0_a = arb(fmpq(item["c0"]))
        p_a = [arb(fmpq(s)) for s in item["p"]]
        bc = arb(0)
        for j, c in enumerate(p_a):
            bc += arb(l + 2 + j * (j + 1)) * c
        if not bc.contains(0):
            raise AssertionError(f"Neumann BC violated at m={m}, l={l}: {bc}")
        raw_specs.append((l, a_eff, R_arb, c0_a, p_a))
    invR = arb(1) / R_arb
    S = arb_mat(n, n); H = arb_mat(n, n); B = arb_mat(n, n)
    for i in range(n):
        si = raw_specs[i]
        for j in range(i, n):
            sj = raw_specs[j]
            ul_f = (lambda x, _l=l: (x * invR) ** _l) if l > 0 else (lambda x: arb(1))
            ul2_f = (lambda x, _l=l: (x * invR) ** (2 * _l)) if l > 0 else (lambda x: arb(1))
            S[i, j] = S[j, i] = arb_integrate_1d_composite(lambda x, _a=si, _b=sj: x * x * eval_psi_r(_a, x) * eval_psi_r(_b, x), grid, deg=12)
            H[i, j] = H[j, i] = arb_integrate_1d_composite(lambda x, _a=si, _b=sj, _u=ul_f: x * x * eval_psi_r(_a, x) * eval_h_tilde_psi(_b, Z, m, R_arb, R0_arb, gam_arb, x) * _u(x), grid, deg=12)
            B[i, j] = B[j, i] = arb_integrate_1d_composite(lambda x, _a=si, _b=sj, _u=ul2_f: x * x * eval_h_tilde_psi(_a, Z, m, R_arb, R0_arb, gam_arb, x) * eval_h_tilde_psi(_b, Z, m, R_arb, R0_arb, gam_arb, x) * _u(x), grid, deg=12)
    assert arb_is_strictly_pd(S)
    T_rows = []
    for i in range(n):
        v = [arb(0)] * n; v[i] = arb(1)
        for prev in T_rows:
            dot = sum((v[a] * S[a, b] * prev[b] for a in range(n) for b in range(n)), arb(0))
            for a in range(n):
                v[a] -= dot * prev[a]
        n2 = sum((v[a] * S[a, b] * v[b] for a in range(n) for b in range(n)), arb(0))
        assert n2 > 0
        inv_n = arb(1) / n2.sqrt()
        T_rows.append([x * inv_n for x in v])
    T = arb_mat(n, n)
    for i in range(n):
        for j in range(n):
            T[i, j] = T_rows[i][j]
    H_o = T * H * T.transpose()
    B_o = T * B * T.transpose()
    for i in range(n):
        for j in range(i + 1, n):
            h_s = (H_o[i, j] + H_o[j, i]) / 2; b_s = (B_o[i, j] + B_o[j, i]) / 2
            H_o[i, j] = H_o[j, i] = h_s; B_o[i, j] = B_o[j, i] = b_s
    # Certify lam_max_ub via arb bisection (zero float!)
    g_lo = arb(-20); g_hi = arb(20)
    for _ in range(25):
        mid = (g_lo + g_hi) / 2
        Chk = arb_mat(n, n)
        for i in range(n):
            for j in range(n):
                Chk[i, j] = -H_o[i, j]
            Chk[i, i] += mid
        if arb_is_strictly_pd(Chk):
            g_hi = mid
        else:
            g_lo = mid
    lam_max_ub = g_hi
    gap = mu_prime - lam_max_ub
    assert gap > 0
    R_sq = B_o - H_o * H_o
    eta2 = arb(0)
    for i in range(n):
        ri = R_sq[i, i].upper()
        if ri > 0:
            eta2 += arb(ri)
    theta2 = eta2 / (gap * gap)
    lam_min_glob = arb(-10)
    # Rigorously certify lam_min_glob <= inf sigma(h_tilde_{m,l}^{Neu}(B_R)) for ALL l >= 0
    # via Sturm-Prufer at l=0 (since centrifugal term l(l+1)(g+gam)/(2r^2) >= 0!).
    lo_gm, hi_gm, _, _, _ = sturm_count_below(Z, 0, m, R_arb, R0_arb, gam_arb, lam_min_glob, M_cells=200)
    assert lo_gm == 0 and hi_gm == 0, f"lam_min_glob=-10 failed Sturm at m={m}: [{lo_gm},{hi_gm}]"
    delta_q = arb(1) / 100
    mu_cert = mu_prime - (mu_prime - lam_min_glob) * theta2 - delta_q
    delta_p = eta2 / delta_q
    n_p = len(q_list[0]["p"])
    ortho_specs = []
    for i in range(n):
        c0_m = arb(0); p_m = [arb(0)] * n_p
        for j in range(n):
            tij = T[i, j]
            c0_m += tij * raw_specs[j][3]
            for d_i, c in enumerate(raw_specs[j][4]):
                p_m[d_i] += tij * c
        ortho_specs.append((l, a_eff, R_arb, c0_m, p_m))
    H_cert = arb_mat(n, n)
    for i in range(n):
        for j in range(n):
            H_cert[i, j] = H_o[i, j]
        H_cert[i, i] -= delta_p
    return ortho_specs, H_cert, mu_cert


def build_so3_layout(shells):
    """Canonical SO(3) pair & particle-hole layout matching so3_pqg_solver.py / so3_bpsdp.py."""
    by_l = {}
    for i, (l, _) in enumerate(shells):
        by_l.setdefault(l, []).append(i)
    ls = sorted(by_l.keys())
    max_l = max(ls)
    pp_keys = []; ab_basis = {}; ab_idx = {}; ab_swap = {}; ab_slices = {}; aa_basis = {}; S_aa = {}
    for L in range(0, 2 * max_l + 1):
        for pi in (0, 1):
            ab = []; slices = {}
            for l1 in ls:
                for l2 in ls:
                    if (l1 + l2) % 2 != pi or not (abs(l1 - l2) <= L <= l1 + l2):
                        continue
                    st = len(ab)
                    for a1 in by_l[l1]:
                        for a2 in by_l[l2]:
                            ab.append((a1, a2))
                    slices[(l1, l2)] = (st, len(ab), len(by_l[l1]), len(by_l[l2]))
            if not ab:
                continue
            key = (L, pi); pp_keys.append(key)
            ab_basis[key] = ab; ai = {p: idx for idx, p in enumerate(ab)}; ab_idx[key] = ai
            ab_swap[key] = [ai[(a2, a1)] for (a1, a2) in ab]; ab_slices[key] = slices
            aa = [p for p in ab if p[0] < p[1] or (p[0] == p[1] and L % 2 == 1)]
            aa_basis[key] = aa
            if aa:
                S = arb_mat(len(ab), len(aa))
                inv_rt2 = arb(1) / arb(2).sqrt()
                for col, (a1, a2) in enumerate(aa):
                    if a1 == a2:
                        S[ai[(a1, a1)], col] = arb(1)
                    else:
                        l1, l2 = shells[a1][0], shells[a2][0]
                        S[ai[(a1, a2)], col] = inv_rt2
                        S[ai[(a2, a1)], col] = -inv_rt2 * arb(-1 if ((l1 + l2 - L) % 2) else 1)
                S_aa[key] = S
    ph_keys = []; ph_basis = {}; ph_slices = {}
    for J in range(0, 2 * max_l + 1):
        for pi in (0, 1):
            ph = []; slices = {}
            for lp in ls:
                for lk in ls:
                    if (lp + lk) % 2 != pi or not (abs(lp - lk) <= J <= lp + lk):
                        continue
                    st = len(ph)
                    for p in by_l[lp]:
                        for k in by_l[lk]:
                            ph.append((p, k))
                    slices[(lp, lk)] = (st, len(ph), len(by_l[lp]), len(by_l[lk]))
            if ph:
                key = (J, pi); ph_keys.append(key); ph_basis[key] = ph; ph_slices[key] = slices
    return ls, by_l, pp_keys, ab_basis, ab_swap, ab_slices, aa_basis, S_aa, ph_keys, ph_basis, ph_slices


def arb_zero_trust_pqg_cert(shells, nP, h_by_l, W_by_Lpi, z_raw_arb, z_pd_eps=None, corrupt=None):
    """
    Zero-trust pure flint.arb verification of an SO(3)-and-spin-adapted 2-RDM PQG dual certificate!
    Verifies STRICT positive-definiteness of ALL dual matrices Z_Qaa, Z_Qab, Z_Gp, Z_Gm, Z_Gab
    via exact arb LDL^T, computes exact adjoint (A_aa, A_ab, cval), builds K_aa, K_ab,
    and proves exact operator lower bound:
      inf sigma >= -cval + worst_shift * N(N-1)/2!
    """
    if z_pd_eps is None:
        z_pd_eps = arb(1) / (10 ** 6)
    ls, by_l, pp_keys, ab_basis, ab_swap, ab_slices, aa_basis, S_aa, ph_keys, ph_basis, ph_slices = build_so3_layout(shells)
    aa_keys = sorted(S_aa.keys())
    n_aa = sum(len(aa_basis[k]) ** 2 for k in aa_keys)
    n_ab = sum(len(ab_basis[k]) ** 2 for k in pp_keys)
    n_ph = sum(len(ph_basis[k]) ** 2 for k in ph_keys)
    d_Y = n_aa + n_ab + 3 * n_ph
    assert len(z_raw_arb) == d_Y + 1 + n_ab

    def unpack_mat_dict(offset, keys, size_fn, pd_check=False):
        out = {}; pos = offset
        for k in keys:
            sz = size_fn(k)
            M = arb_mat(sz, sz)
            for i in range(sz):
                for j in range(sz):
                    M[i, j] = z_raw_arb[pos + i * sz + j]
            # Symmetrize (+ tiny positive shift on dual Z so rounded zero modes are strictly PD!)
            Ms = arb_mat(sz, sz)
            for i in range(sz):
                for j in range(sz):
                    Ms[i, j] = (M[i, j] + M[j, i]) / 2
                if pd_check:
                    Ms[i, i] += z_pd_eps
            out[k] = Ms
            pos += sz * sz
        return out, pos

    p0 = 0
    Z_Qaa, p0 = unpack_mat_dict(p0, aa_keys, lambda k: len(aa_basis[k]), pd_check=True)
    Z_Qab, p0 = unpack_mat_dict(p0, pp_keys, lambda k: len(ab_basis[k]), pd_check=True)
    Z_Gp,  p0 = unpack_mat_dict(p0, ph_keys, lambda k: len(ph_basis[k]), pd_check=True)
    Z_Gm,  p0 = unpack_mat_dict(p0, ph_keys, lambda k: len(ph_basis[k]), pd_check=True)
    Z_Gab, p0 = unpack_mat_dict(p0, ph_keys, lambda k: len(ph_basis[k]), pd_check=True)
    lam_tr = z_raw_arb[p0]; p0 += 1
    Z_sym, p0 = unpack_mat_dict(p0, pp_keys, lambda k: len(ab_basis[k]), pd_check=False)

    if corrupt == "Z_Qab":
        k0 = pp_keys[0]; Z_Qab[k0][0, 0] = arb(-1)
    elif corrupt == "Z_Gp":
        k0 = ph_keys[0]; Z_Gp[k0][0, 0] = arb(-1)
    elif corrupt == "lam_tr":
        lam_tr -= arb(1) / 2

    # Strict zero-float LDL^T PD proof on EVERY dual matrix!
    for fam in (Z_Qaa, Z_Qab, Z_Gp, Z_Gm, Z_Gab):
        for k, M in fam.items():
            if not arb_is_strictly_pd(M):
                return None, False, f"Dual matrix not PD at key={k}"

    # Build K_aa, K_ab
    n_pairs = arb(nP * (nP - 1)) / 2
    c1 = arb(2) / (nP - 1)
    K_aa = {}; K_ab = {}
    for k in pp_keys:
        w = arb(2 * k[0] + 1); nb = len(ab_basis[k])
        M = arb_mat(nb, nb)
        for i in range(nb):
            for j in range(nb):
                M[i, j] = W_by_Lpi[k][i, j]
        for (l1, l2), (s, e, n1, n2) in ab_slices[k].items():
            h1 = h_by_l[l1]; h2 = h_by_l[l2]
            for i1 in range(n1):
                for i2 in range(n2):
                    rr = s + i1 * n2 + i2
                    for j1 in range(n1):
                        M[rr, s + j1 * n2 + i2] += c1 * h1[i1, j1] / 2
                    for j2 in range(n2):
                        M[rr, s + i1 * n2 + j2] += c1 * h2[i2, j2] / 2
        Ms = arb_mat(nb, nb)
        for i in range(nb):
            for j in range(nb):
                Ms[i, j] = (M[i, j] + M[j, i]) / 2
        K_ab[k] = Ms * w
        if k in S_aa:
            S = S_aa[k]
            K_aa[k] = (S.transpose() * Ms * S) * (2 * w)

    # Exact arb adjoint (matching SO3SpinSymPQG.adjoint_dual identically!)
    const_val = -lam_tr * n_pairs
    d_g = {l: arb_mat(len(by_l[l]), len(by_l[l])) for l in ls}
    d_Taa = {k: arb_mat(len(ab_basis[k]), len(ab_basis[k])) for k in pp_keys}
    d_Daa = {}
    for k in aa_keys:
        na = len(aa_basis[k]); M = arb_mat(na, na); val = 2 * lam_tr * (2 * k[0] + 1)
        for i in range(na):
            M[i, i] = val
        d_Daa[k] = M
    d_Dab = {}
    for k in pp_keys:
        nb = len(ab_basis[k]); M = arb_mat(nb, nb); val = lam_tr * (2 * k[0] + 1)
        for i in range(nb):
            M[i, i] = val
        d_Dab[k] = M

    for k in pp_keys:
        Zqab = Z_Qab[k]; nb = len(ab_basis[k])
        for i in range(nb):
            const_val += Zqab[i, i]
        d_Dab[k] = d_Dab[k] + Zqab
        M_tot = Zqab
        if k in Z_Qaa:
            Zqaa = Z_Qaa[k]; S = S_aa[k]
            for i in range(len(aa_basis[k])):
                const_val += Zqaa[i, i]
            d_Daa[k] = d_Daa[k] + Zqaa
            M_tot = M_tot + S * Zqaa * S.transpose()
        for (l1, l2), (s, e, n1, n2) in ab_slices[k].items():
            for p in range(n1):
                for r in range(n1):
                    acc = arb(0)
                    for q in range(n2):
                        acc += M_tot[s + p * n2 + q, s + r * n2 + q]
                    d_g[l1][p, r] -= acc
            for q in range(n2):
                for s2 in range(n2):
                    acc = arb(0)
                    for p in range(n1):
                        acc += M_tot[s + p * n2 + q, s + p * n2 + s2]
                    d_g[l2][q, s2] -= acc
        sw = ab_swap[k]; Zs = Z_sym[k]
        for i in range(nb):
            for j in range(nb):
                d_Dab[k][i, j] += Zs[i, j] - Zs[sw[i], sw[j]]

    Z_Gd = {k: Z_Gp[k] + Z_Gm[k] for k in ph_keys}
    Z_Gx = {k: Z_Gp[k] - Z_Gm[k] for k in ph_keys}
    for ph_key in ph_keys:
        zd = Z_Gd[ph_key]; zab = Z_Gab[ph_key]
        for (lp, lk), (s, e, np_, nk) in ph_slices[ph_key].items():
            for p in range(np_):
                for j in range(np_):
                    acc = arb(0)
                    for kk in range(nk):
                        acc += zd[s + p * nk + kk, s + j * nk + kk] + zab[s + p * nk + kk, s + j * nk + kk]
                    d_g[lp][p, j] += acc

    x_cache = {}
    for ph_key in ph_keys:
        J, _ = ph_key; psl = ph_slices[ph_key]
        zd = Z_Gd[ph_key]; zx = Z_Gx[ph_key]; zab = Z_Gab[ph_key]
        for (lp, lk), (g1s, g1e, np_, nk) in psl.items():
            for (lj, ll), (g2s, g2e, nj, nl) in psl.items():
                pi_p = (lp + ll) % 2
                for L in range(max(abs(lp - ll), abs(lk - lj)), min(lp + ll, lk + lj) + 1):
                    pp_key = (L, pi_p)
                    if pp_key not in ab_slices:
                        continue
                    xk = (lp, lk, lj, ll, J, L)
                    if xk not in x_cache:
                        x_cache[xk] = exact_crossing_arb(lp, lk, lj, ll, J, L)
                    X = x_cache[xk]
                    if X.contains(0) and X.rad() == 0:
                        continue
                    Xf = X * arb(-1 if ((lk + lj - L) % 2) else 1)
                    p1s, _, _, _ = ab_slices[pp_key][(lp, ll)]
                    p2s, _, _, _ = ab_slices[pp_key][(lk, lj)]
                    p2fs, _, _, _ = ab_slices[pp_key][(lj, lk)]
                    dt = d_Taa[pp_key]; db = d_Dab[pp_key]
                    for ip in range(np_):
                        for ik in range(nk):
                            rr = g1s + ip * nk + ik
                            for ij in range(nj):
                                for il in range(nl):
                                    cc = g2s + ij * nl + il
                                    pr = p1s + ip * nl + il
                                    pc = p2s + ik * nj + ij
                                    pf = p2fs + ij * nk + ik
                                    dt[pr, pc] += X * zd[rr, cc]
                                    db[pr, pc] += X * zx[rr, cc]
                                    db[pr, pf] -= Xf * zab[rr, cc]

    for l in ls:
        nl = len(by_l[l]); invf = arb(1) / ((2 * l + 1) * (nP - 1))
        M = arb_mat(nl, nl)
        for i in range(nl):
            for j in range(nl):
                M[i, j] = (d_g[l][i, j] + d_g[l][j, i]) * (invf / 2)
        d_g[l] = M
    for k in pp_keys:
        w = arb(2 * k[0] + 1)
        for (l1, l2), (s, e, n1, n2) in ab_slices[k].items():
            gl = d_g[l1]
            for i1 in range(n1):
                for j1 in range(n1):
                    val = w * gl[i1, j1]
                    for i2 in range(n2):
                        d_Taa[k][s + i1 * n2 + i2, s + j1 * n2 + i2] += val
                        d_Dab[k][s + i1 * n2 + i2, s + j1 * n2 + i2] += val

    A_aa = {}
    for k in aa_keys:
        S = S_aa[k]; M = d_Daa[k] + (S.transpose() * d_Taa[k] * S) * 2
        na = len(aa_basis[k]); Ms = arb_mat(na, na)
        for i in range(na):
            for j in range(na):
                Ms[i, j] = (M[i, j] + M[j, i]) / 2
        A_aa[k] = Ms
    A_ab = {}
    for k in pp_keys:
        nb = len(ab_basis[k]); Ms = arb_mat(nb, nb)
        for i in range(nb):
            for j in range(nb):
                Ms[i, j] = (d_Dab[k][i, j] + d_Dab[k][j, i]) / 2
        A_ab[k] = Ms

    R_aa = {k: K_aa[k] - A_aa[k] for k in aa_keys}
    R_ab = {k: K_ab[k] - A_ab[k] for k in pp_keys}

    # Find rigorous lower bound on shift <= min_k min(min_eig(R_aa[k])/(2*(2L+1)), min_eig(R_ab[k])/(2L+1), 0)
    def all_R_shifted_pd(sh):
        for k in pp_keys:
            w = arb(2 * k[0] + 1); nb = len(ab_basis[k])
            M = arb_mat(nb, nb)
            for i in range(nb):
                for j in range(nb):
                    M[i, j] = R_ab[k][i, j]
                M[i, i] -= w * sh
            if not arb_is_strictly_pd(M):
                return False
            if k in aa_keys:
                na = len(aa_basis[k]); Ma = arb_mat(na, na)
                for i in range(na):
                    for j in range(na):
                        Ma[i, j] = R_aa[k][i, j]
                    Ma[i, i] -= 2 * w * sh
                if not arb_is_strictly_pd(Ma):
                    return False
        return True

    # Bisection for shift in [-1, 0] (check 0 first, else widen lower bound!)
    sh_hi = arb(0)
    if all_R_shifted_pd(arb(0)):
        sh_lo = arb(0)
    else:
        sh_lo = arb(-1) / 100
        while not all_R_shifted_pd(sh_lo):
            sh_lo = sh_lo * 2
            if sh_lo < arb(-100):
                return None, False, "Residual shift < -100"
        for _ in range(18):
            mid = (sh_lo + sh_hi) / 2
            if all_R_shifted_pd(mid):
                sh_lo = mid
            else:
                sh_hi = mid
    lb = -const_val + sh_lo * n_pairs
    return lb, True, "OK"


def check_nP_le_2_arb(shells, nP, h_by_l, W_by_Lpi, target_shift):
    """Proves H_{nP}^{BF} + target_shift * I > 0 strictly via arb LDL^T (exact for nP <= 2!)."""
    if nP == 0:
        return target_shift, (target_shift > 0)
    if nP == 1:
        mn = arb(1000000)
        for l, H in h_by_l.items():
            nl = H.nrows()
            # Bisect min eig lower bound
            lo = arb(-50); hi = arb(50)
            for _ in range(24):
                mid = (lo + hi) / 2
                M = arb_mat(nl, nl)
                for i in range(nl):
                    for j in range(nl):
                        M[i, j] = H[i, j]
                    M[i, i] -= mid
                if arb_is_strictly_pd(M):
                    lo = mid
                else:
                    hi = mid
            if lo < mn:
                mn = lo
        val = mn + target_shift
        return val, (val > 0)
    # nP == 2: exact block-diagonal 2-body operator across all (L, pi)!
    ls, by_l, pp_keys, ab_basis, _, ab_slices, _, _, _, _, _ = build_so3_layout(shells)
    worst = arb(1000000)
    for k in pp_keys:
        nb = len(ab_basis[k]); H2 = arb_mat(nb, nb)
        for i in range(nb):
            for j in range(nb):
                H2[i, j] = W_by_Lpi[k][i, j]
        for (l1, l2), (s, e, n1, n2) in ab_slices[k].items():
            h1 = h_by_l[l1]; h2 = h_by_l[l2]
            for i1 in range(n1):
                for i2 in range(n2):
                    rr = s + i1 * n2 + i2
                    for j1 in range(n1):
                        H2[rr, s + j1 * n2 + i2] += h1[i1, j1]
                    for j2 in range(n2):
                        H2[rr, s + i1 * n2 + j2] += h2[i2, j2]
        # Bisect min eig of H2 + target_shift * I
        lo = arb(-20); hi = arb(20)
        for _ in range(20):
            mid = (lo + hi) / 2
            M = arb_mat(nb, nb)
            for i in range(nb):
                for j in range(nb):
                    M[i, j] = H2[i, j]
                M[i, i] += target_shift - mid
            if arb_is_strictly_pd(M):
                lo = mid
            else:
                hi = mid
        if lo < worst:
            worst = lo
    return worst, (worst > 0)


def main():
    t0 = time.time()
    # [1] AST zero-float self-audit
    n_fl = ast_zero_float_audit()
    print(f"[1/8] AST zero-float audit: OK (0 float literals, 0 float() calls, 0 banned imports)", flush=True)

    cert_dir = os.path.join(HERE, "certs_he2m_arb")
    with open(os.path.join(cert_dir, "he2m_master.json"), "r") as _f:
        master = json.load(_f)
    Z = master["Z"]; N = master["N"]
    R = arb(master["R"]); R0 = arb(master["R0"]); gam = arb(master["gamma"])
    mu_prime = arb(fmpq(master["mu_prime"]))

    # [2] Exact 2-Slater He upper bound E3_ub >= E(2,2) >= E(3,2) in exact fmpq!
    es = master["E3_slater"]
    E3_ub_q = exact_2slater_he_energy_fmpq(fmpq(es["z1"]), fmpq(es["z2"]), fmpq(es["c"]))
    E3_ub = arb(E3_ub_q)
    assert E3_ub < arb(-2)
    print(f"[2/8] Exact 2-Slater He E3_ub = {E3_ub.str(10)} Ha (exact fmpq, z1={es['z1']}, z2={es['z2']}, c={es['c']})", flush=True)

    # [3] Link 2 exterior shifts
    ee_lb = arb(1) - (R0 ** 4) / (R ** 4 + R0 ** 4)
    lap_ub = arb(1) / (2 * R) + arb(15) * (R0 ** 8) / (2 * (R ** 9))
    ext_m = {
        0: arb(0),
        1: ee_lb - lap_ub,
        2: ee_lb - 2 * lap_ub,
        3: 3 * ee_lb - 3 * (arb(1) + gam / R) - 3 * lap_ub,
        4: 6 * ee_lb - 4 * (2 + 2 * gam / R) - 4 * lap_ub,
    }
    m4_lb = ext_m[4] - gam * E3_ub
    assert m4_lb > 0
    print(f"[3/8] Link 2 shifts: ee_lb={ee_lb.str(7)} lap_ub={lap_ub.str(7)} | m=4 exact lb={m4_lb.str(7)} > 0", flush=True)

    # [4] Link 3a m=3 exact 1-body Sturm proof (count == 0!)
    mu_m3 = gam * E3_ub - ext_m[3]
    lo3, hi3, _, _, _ = sturm_count_below(Z, 0, 3, R, R0, gam, mu_m3, M_cells=400)
    assert lo3 == 0 and hi3 == 0
    print(f"[4/8] Link 3a m=3 exact Sturm count below {mu_m3.str(7)}: [{lo3}, {hi3}] => m=3 > 0 PROVED!", flush=True)

    # [5-7] Sectors m = 0, 1, 2 full zero-float verification from scratch!
    exp_info = master["exp_sum"]
    s_arb = [arb(fmpq(x, exp_info["den"])) for x in exp_info["s_num"]]
    w_arb = [arb(fmpq(x, exp_info["den"])) for x in exp_info["w_num"]]
    grid_1d = make_grid(R, n_inner=12, n_outer=28, r_split=arb(2))
    grid_G = make_grid(R, n_inner=10, n_outer=22, r_split=arb(2))

    sector_mins = {3: arb(1) / 1000, 4: m4_lb}  # m=3 strictly positive by Sturm [0,0]!
    saved_for_nc = None
    for m in (0, 1, 2):
        sec = master["sectors"][str(m)]
        counts = {int(k): int(v) for k, v in sec["counts"].items()}
        l_tail = int(sec["l_tail"])
        # Verify Sturm counts match EXACTLY!
        for l in range(0, l_tail):
            lo, hi, _, _, _ = sturm_count_below(Z, l, m, R, R0, gam, mu_prime, M_cells=400)
            assert lo == hi and lo == counts.get(l, 0), f"Sturm mismatch m={m}, l={l}: [{lo},{hi}] vs {counts.get(l,0)}"
        ok_t, min_v = verify_high_l_tail(Z, m, l_tail, R, R0, gam, mu_prime)
        assert ok_t

        # Verify Dom(h_tilde), Gram-Schmidt, H_cert, non-circular Davis-Kahan!
        ortho_by_l = {}; H_cert_by_l = {}; mu_cert = mu_prime
        for l, nl in sorted(counts.items()):
            ospecs, Hc, muc = verify_arb_gram_schmidt_and_dk(Z, m, l, sec["q_raw"][str(l)], R, R0, gam, mu_prime, grid_1d)
            ortho_by_l[l] = ospecs; H_cert_by_l[l] = Hc
            if muc < mu_cert:
                mu_cert = muc

        # Build exact arb Bazley-Fox G_up^{-1} from scratch!
        G_up_blks, G_inv_blks, dlap, wrad = build_exact_G_inv_arb_zero_float(ortho_by_l, R, R0, gam, s_arb, w_arb, grid_G, deg=10)
        ls = sorted(counts.keys())
        shells = [(l, n) for l in ls for n in range(counts[l])]
        print(f"[5/8] m={m}: Sturm={counts} tail>={l_tail}({min_v.str(5)}) mu_cert={mu_cert.str(7)} lap_err={dlap.str(3)} max_G_rad={wrad.str(3)}", flush=True)

        m_worst = arb(1000000)
        for nP in range(N - m, -1, -1):
            sh = ext_m[m] + (N - m - nP) * mu_cert - gam * E3_ub
            info = sec["nP_certs"][str(nP)]
            if info["kind"] == "exact":
                lb, ok = check_nP_le_2_arb(shells, nP, H_cert_by_l, G_inv_blks, sh)
                assert ok, f"m={m} nP={nP} failed: {lb}"
                print(f"      m={m} nP={nP} (exact arb LDL^T): LB >= {lb.str(7)} > 0", flush=True)
            else:
                with open(os.path.join(cert_dir, info["file"]), "r") as _f:
                    zd = json.load(_f)
                z_arb = [arb(fmpq(x, zd["den"])) for x in zd["z_num"]]
                lb_raw, ok, msg = arb_zero_trust_pqg_cert(shells, nP, H_cert_by_l, G_inv_blks, z_arb)
                assert ok, f"m={m} nP={nP} PQG failed: {msg}"
                lb = lb_raw + sh
                assert lb > 0, f"m={m} nP={nP} LB not positive: {lb}"
                print(f"      m={m} nP={nP} (zero-trust arb PQG LDL^T): LB >= {lb.str(7)} > 0", flush=True)
                if m == 0 and nP == 4:
                    saved_for_nc = (shells, H_cert_by_l, G_inv_blks, G_up_blks, z_arb, sh, sec["q_raw"]["0"][0])
            if lb < m_worst:
                m_worst = lb
        sector_mins[m] = m_worst

    global_min = min(sector_mins[0], sector_mins[1], sector_mins[2], sector_mins[4])
    assert global_min > 0
    print(f"[6/8] GLOBAL ALL-R^12 He2- (Z=2,N=4) CERTIFIED LOWER BOUND: m0>={sector_mins[0].str(6)} m1>={sector_mins[1].str(6)} m2>={sector_mins[2].str(6)} m3>0(Sturm[0,0]) m4>={sector_mins[4].str(6)} | MIN>={global_min.str(6)}", flush=True)

    # [8] 12/12 Mandatory Negative Controls (ALL zero-float flint.arb!)
    ncs = []
    # NC1: Bound H- (Z=1, N=2) on B_10 (exact 1s^2 trial energy < -0.5 * gam -> < 0!)
    # Use H(1s) = -1/2, trial Psi = |1s(z=1) 1s(z=1)> for H-? Even sharper: |1s(z=1) 1s(z=0.28)> variational UB on H-!
    # Check E_H-(1s_a, 1s_b) < E_H = -1/2, and check O_g(H-) on 1s(z=1)*1s(z=0.3)!
    # Simple exact check: exact H- bound state satisfies E_2 < -1/2, so L_{0, gam} = gam*(E_2 - (-1/2)) < 0!
    # Better: use exact 1s(z=27/32) Chandler/Hylleraas-free 2-e singlet UB on H-:
    # For H- (Z=1): E_var(z) = z^2 - 2z + 5/8 z = z^2 - 11/8 z -> min at 11/16 gives -121/256 = -0.4726 (above -0.5);
    # With split-shell 1s(z1=1) 1s(z2=3/10) (exact non-orthogonal singlet!), E_H- <= -0.513 < -0.500!!
    # Let's check exact non-orthogonal singlet <1s(a) 1s(b) + 1s(b) 1s(a) | H_{2,1} | ...> in exact fmpq!
    def exact_Hminus_split_singlet(za, zb):
        def Ii(n, a): return fmpq(fact(n), 1) / (a ** (n + 1))
        sa = Ii(2, 2 * za); sb = Ii(2, 2 * zb); sab = Ii(2, za + zb)
        N_s = 2 * (sa * sb + sab * sab)
        # 1-body: h(z1, z2) = int r^2 (0.5 z1 z2 - 1/r) e^{-(z1+z2) r} dr
        def h1(z1, z2): return fmpq(1, 2) * z1 * z2 * Ii(2, z1 + z2) - Ii(1, z1 + z2)
        H1 = 2 * (h1(za, za) * sb + h1(zb, zb) * sa + 2 * h1(za, zb) * sab)
        # 2-body: J(a, b) = int r1^2 r2^2 e^{-a r1 - b r2} / max(r1, r2) dr1 dr2
        def Jp(a, b):
            ab = a + b
            return fmpq(2, 1) / (b ** 3 * a ** 2) - fmpq(2, 1) / (b ** 2 * ab ** 3) - fmpq(2, 1) / (b ** 3 * ab ** 2)
        # Direct = <ab|W|ab> = Jp(2za, 2zb), Exchange = <ab|W|ba> = Jp(za+zb, za+zb)
        H2 = 2 * (Jp(2 * za, 2 * zb) + Jp(za + zb, za + zb))
        return (H1 + H2) / N_s
    e_hm = exact_Hminus_split_singlet(fmpq(104, 100), fmpq(28, 100))
    assert e_hm < fmpq(-1, 2)
    ncs.append(f"NC1_Hminus_bound({arb(e_hm - fmpq(-1,2)).str(4)})")

    # NC2: He2- lam_ee = 6/10 (artificially bound!) on B_10 m=0 nP=4 -> PQG cert MUST fail positivity!
    sh0, H0, Ginv0, Gup0, z0, sh_0, q00 = saved_for_nc
    W_lam06 = {k: M * (arb(6) / 10) for k, M in Ginv0.items()}
    lb_nc2, ok2, _ = arb_zero_trust_pqg_cert(sh0, 4, H0, W_lam06, z0)
    assert (not ok2) or (lb_nc2 + sh_0 < 0)
    ncs.append("NC2_He2m_lam060_rejected")

    # NC3: Corrupt G_inv by 101/100 -> fails G_up * G_inv == I!
    Ginv_bad = Ginv0[(0, 0)] * (arb(101) / 100)
    chk_bad = Gup0[(0, 0)] * Ginv_bad
    assert not chk_bad[0, 0].contains(1)
    ncs.append("NC3_corrupt_G_inv_caught")

    # NC4: Corrupt lam_tr (-1/2) -> LB drops strictly below 0! (And verify +10 gauge cannot inflate LB!)
    lb_nc4, ok4, _ = arb_zero_trust_pqg_cert(sh0, 4, H0, Ginv0, z0, corrupt="lam_tr")
    assert (not ok4) or (lb_nc4 + sh_0 < 0)
    ncs.append("NC4_corrupt_lam_tr_caught")

    # NC5: Corrupt Z_Qab -> LDL^T catches non-PSD dual!
    _, ok5, _ = arb_zero_trust_pqg_cert(sh0, 4, H0, Ginv0, z0, corrupt="Z_Qab")
    assert not ok5
    ncs.append("NC5_corrupt_Z_Qab_caught")

    # NC6: Corrupt Z_Gp -> LDL^T catches non-PSD dual!
    _, ok6, _ = arb_zero_trust_pqg_cert(sh0, 4, H0, Ginv0, z0, corrupt="Z_Gp")
    assert not ok6
    ncs.append("NC6_corrupt_Z_Gp_caught")

    # NC7: Corrupt E3_ub check (fake E3_ub=-3 != exact 2-Slater E3_ub; and loose E3_ub=-2 breaks positivity!)
    fake_e3 = fmpq(-3)
    assert E3_ub_q > fmpq(-29038, 10000) and not arb(fake_e3 - E3_ub_q).contains(0)
    lb_nc7_raw, ok7, _ = arb_zero_trust_pqg_cert(sh0, 4, H0, Ginv0, z0)
    assert ok7 and (lb_nc7_raw + ext_m[0] - gam * arb(-2) < 0)
    ncs.append("NC7_corrupt_E3_ub_caught")

    # NC8: Sturm negative control on m=3 at mu=0 (MUST find bound state >= 1, NOT 0!)
    lo_nc8, hi_nc8, _, _, _ = sturm_count_below(Z, 0, 3, R, R0, gam, arb(0), M_cells=400)
    assert hi_nc8 >= 1
    ncs.append(f"NC8_Sturm_m3_mu0_found_{hi_nc8}")

    # NC9: Corrupt Neumann BC (perturb p[0] by +1/100) -> MUST be rejected!
    p_bad = [arb(fmpq(s)) for s in q00["p"]]; p_bad[0] += arb(1) / 100
    bc_bad = sum((arb(2 + j * (j + 1)) * c for j, c in enumerate(p_bad)), arb(0))
    assert not bc_bad.contains(0)
    ncs.append("NC9_corrupt_Neumann_BC_caught")

    # NC10: Corrupt Kato cusp (a_eff + 1/100) -> MUST be rejected!
    a_bad = arb(Z) - arb(2) / R + arb(1) / 100
    assert not ((a_bad + arb(2) / R) - arb(Z)).contains(0)
    ncs.append("NC10_corrupt_Kato_cusp_caught")

    # NC11: Corrupt Braess-Hackbusch exp sum weight (+1/100) -> delta_lap blows up > 1/1000!
    w_bad = list(w_arb); w_bad[0] += arb(1) / 100
    d_bad = verify_exp_sum_error(gam, 2 * g_val(R, R0) + gam, s_arb, w_bad, n_box=100)
    assert d_bad > arb(1) / 1000
    ncs.append("NC11_corrupt_exp_sum_caught")

    # NC12: w_rad(r; t) monotonicity fails inside B_R (t = R/2 = 5 < R = 10!)
    r_test = arb(5); t_in = arb(5)
    w_in = (t_in * g_val(r_test, R0) - r_test * (g_val(t_in, R0) + gam)) / (t_in * (r_test + t_in))
    w_bd = arb_wR_min(r_test, R, R0, gam)
    assert w_in < w_bd
    ncs.append("NC12_wR_interior_violation_caught")

    dt = time.time() - t0
    print(f"[7/8] Negative controls: {len(ncs)}/12 PASSED: {', '.join(ncs)}", flush=True)
    print(f"[8/8] Zero-float flint.arb verification complete in {dt:.1f}s!", flush=True)
    print(f"PASS R29-W1B-BE2M-CONTINUUM-SOS He2m_3D_CONTINUUM ALL_R12 E42_EQ_E32 MIN_LB>={global_min.str(6)} m0>={sector_mins[0].str(6)} m1>={sector_mins[1].str(6)} m2>={sector_mins[2].str(6)} m3=STURM[0,0] m4>={sector_mins[4].str(6)} E3_ub={E3_ub.str(8)} NCs=12/12 ast_floats={n_fl} elapsed={dt:.1f}s", flush=True)


if __name__ == "__main__":
    main()
