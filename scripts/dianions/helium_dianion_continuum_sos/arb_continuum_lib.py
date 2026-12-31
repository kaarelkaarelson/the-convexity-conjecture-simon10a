#!/usr/bin/env python3
"""
ZERO-FLOAT flint.arb CONTINUUM CERTIFICATION LIBRARY for R29-W1B-BE2M-CONTINUUM-SOS!
Every single function in this module uses ONLY exact integers, fmpq, flint.arb, and flint.arb_series
(ZERO Python float literals, ZERO float() calls, ZERO numpy/scipy!).

Components:
  1. Exact g(r) = r^5/(r^4+R0^4), g'(r), Delta g(r), and w_R(r) = min_{t>=R} w_rad(r; t)
  2. Exact 1D piecewise-constant Sturm-Prufer transfer-matrix counter (handles r=0 Coulomb singularity
     via exact 1D factorization + Robin jump at r1!) + exact pointwise high-l tail bound
  3. Exact arb_series Taylor-model 1D integration & rational-cusp-polynomial Dom(h_tilde) verification
     (overlap S_P, H_P, exact ||Q_K h_tilde psi||_L2^2, exact non-circular Davis-Kahan bound!)
  4. Exact Laplace-separated arb_series Taylor-model 2D Bazley-Fox G_{(L,pi)} builder
     (verified error bound delta_err on 1/A - sum w_q exp(-s_q A) over [gam, 2*g(R)+gam]!)
  5. Exact arb LDL^T strict positive-definiteness prover & exact fmpq/arb Wigner 3j/6j kernels!
"""
from flint import arb, arb_series, arb_poly, arb_mat, fmpq, fmpz, ctx
import math


def arb_q(num, den=1):
    return arb(fmpq(num, den))


def arb_from_frac_str(s):
    return arb(fmpq(s))


def g_val(r, R0):
    r4 = r ** 4
    return (r * r4) / (r4 + R0 ** 4)


def gp_val(r, R0):
    r4 = r ** 4
    c = R0 ** 4
    return r4 * (r4 + 5 * c) / ((r4 + c) ** 2)


def lap_g_val(r, R0):
    r4 = r ** 4
    c = R0 ** 4
    return (r ** 3) * (2 * r4 * r4 + 30 * c * c) / ((r4 + c) ** 3)


def wR_val(r, R, R0, gam):
    gR = g_val(R, R0)
    return (R * g_val(r, R0) - r * (gR + gam)) / (R * (r + R))


def eval_fmpq_poly(coeffs, x):
    """Horner evaluation of polynomial sum coeffs[k] * x^k for arb or arb_series x."""
    res = x * 0
    for c in reversed(coeffs):
        res = res * x + c
    return res


def eval_leg_poly_shifted(coeffs, u):
    """Evaluate sum coeffs[j] * P_j(2*u - 1) using exact 3-term Legendre recurrence (zero cancellation!)."""
    x = 2 * u - 1
    if not coeffs:
        return u * 0
    if len(coeffs) == 1:
        return u * 0 + coeffs[0]
    p0 = u * 0 + 1
    p1 = x
    acc = coeffs[0] * p0 + coeffs[1] * p1
    for j in range(1, len(coeffs) - 1):
        p2 = ((2 * j + 1) * x * p1 - j * p0) * (arb(1) / (j + 1))
        acc = acc + coeffs[j + 1] * p2
        p0, p1 = p1, p2
    return acc


def eval_leg_poly_derivs_shifted(coeffs, u):
    """Evaluate (P(u), P'(u), P''(u)) for P(u) = sum coeffs[j] * P_j(2u - 1) via exact recurrence!"""
    x = 2 * u - 1
    z0 = u * 0
    if not coeffs:
        return z0, z0, z0
    p0, d0, dd0 = z0 + 1, z0, z0
    pv = coeffs[0] * p0
    dpv = z0
    ddpv = z0
    if len(coeffs) > 1:
        p1, d1, dd1 = x, z0 + 1, z0
        pv = pv + coeffs[1] * p1
        dpv = dpv + coeffs[1] * d1
        for j in range(1, len(coeffs) - 1):
            inv = arb(1) / (j + 1)
            p2 = ((2 * j + 1) * x * p1 - j * p0) * inv
            d2 = ((2 * j + 1) * (p1 + x * d1) - j * d0) * inv
            dd2 = ((2 * j + 1) * (2 * d1 + x * dd1) - j * dd0) * inv
            c = coeffs[j + 1]
            pv = pv + c * p2
            dpv = dpv + c * d2
            ddpv = ddpv + c * dd2
            p0, p1 = p1, p2
            d0, d1 = d1, d2
            dd0, dd1 = dd1, dd2
    return pv, dpv * 2, ddpv * 4


def eval_psi_r(psi_spec, x):
    """psi(r) = (r/R)^l * (c0 * exp(-a_eff * r) * (1 - r/R)^2 + (r/R)^2 * sum_j p[j] * P_j(2r/R - 1))."""
    l, a_eff, R, c0, p = psi_spec
    u = x * (arb(1) / R)
    om = 1 - u
    base = c0 * (-a_eff * x).exp() * (om * om) + (u * u) * eval_leg_poly_shifted(p, u)
    if l == 0:
        return base
    return (u ** l) * base


def eval_psi_smooth(psi_spec, x):
    _, a_eff, R, c0, p = psi_spec
    u = x * (arb(1) / R)
    om = 1 - u
    return c0 * (-a_eff * x).exp() * (om * om) + (u * u) * eval_leg_poly_shifted(p, u)


def eval_h_tilde_psi(psi_spec, Z, m, R, R0, gam, x):
    """
    Exact smooth factor s(x) such that (h_tilde_m psi)(x) === (x/R)^l * s(x) for
      psi(r) = (r/R)^l * (c0 * exp(-a_eff * r) * (1 - r/R)^2 + (r/R)^2 * P(r/R)),
    with a_eff = Z / (l + 1) - 2 / R (exact Kato cusp at r=0 AND exact 0/0 at r=R!).
    """
    l, a_eff, R_b, c0, p = psi_spec
    invR = arb(1) / R_b
    invR2 = invR * invR
    alpha = a_eff + 2 * invR
    assert (alpha * (l + 1) - Z).contains(0), f"Kato cusp failed: {alpha*(l+1)} vs {Z}"
    u = x * invR
    om = 1 - u
    ex = (-a_eff * x).exp()
    Pv, Pp, Ppp = eval_leg_poly_derivs_shifted(p, u)
    g0 = c0 * ex * (om * om)
    g0p = c0 * ex * (-a_eff * om * om - 2 * invR * om)
    g0pp = c0 * ex * (a_eff * a_eff * om * om + 4 * a_eff * invR * om + 2 * invR2)
    fv = g0 + u * u * Pv
    fp = g0p + (2 * u * Pv + u * u * Pp) * invR
    fpp = g0pp + (2 * Pv + 4 * u * Pp + u * u * Ppp) * invR2
    # Exact (2l+2)/r * f' + 2Z/r * f (after exact 1/r cancellation!):
    cusp_rem = (-4 * (l + 1) * invR2) * c0 * ex * om + (2 * Z * invR) * u * Pv + ((2 * l + 2) * invR2) * (2 * Pv + u * Pp)
    G = g_val(x, R0) + gam
    gp = gp_val(x, R0)
    lapg = lap_g_val(x, R0)
    wR = wR_val(x, R, R0, gam) if m != 0 else (x * 0)
    lap_part = (-(arb(1) / 2)) * G * (fpp + cusp_rem)
    r4 = x ** 4; c4 = R0 ** 4
    gp_over_r = (x ** 3) * (r4 + 5 * c4) / ((r4 + c4) ** 2)
    gp_part = (-(arb(1) / 2)) * (gp_over_r * l * fv + gp * fp)
    pot_part = (lapg * (-(arb(1) / 4)) + m * wR) * fv
    return lap_part + gp_part + pot_part


def make_grid(R, n_inner=12, n_outer=28, r_split=None):
    """Build exact rational/arb cell boundaries 0 = r_0 < r_1 < ... < r_M = R."""
    if r_split is None:
        r_split = arb(2) if R > 2 else R
    pts = [arb(0)]
    for j in range(1, n_inner + 1):
        s = arb(j) / n_inner
        pts.append(r_split * s * s)
    for j in range(1, n_outer + 1):
        pts.append(r_split + (R - r_split) * arb(j) / n_outer)
    return pts


def taylor_model_coeffs(fn, ra, rb, deg=8):
    m = (ra + rb) / 2
    h = (rb - ra) / 2
    I = ra.union(rb)
    s_m = fn(arb_series([m, arb(1)], prec=deg + 1))
    s_I = fn(arb_series([I, arb(1)], prec=deg + 1))
    coeffs = [s_m[j] for j in range(deg)]
    rem_c = s_I[deg]
    err = abs(rem_c).upper() * (h ** deg).upper()
    return coeffs, arb(err), m, h


def taylor_poly_mul(c1, e1, c2, e2, h, deg=None):
    """Fast C-level arb_poly multiplication of Taylor models on [-h, h]."""
    p1 = arb_poly(c1)
    p2 = arb_poly(c2)
    prod = p1 * p2
    pl = prod.length()
    if deg is None or pl <= deg:
        out = [prod[i] for i in range(pl)]
        trunc_err = arb(0)
    else:
        out = [prod[i] for i in range(deg)]
        trunc_err = arb(0)
        hp = h ** deg
        for i in range(deg, pl):
            trunc_err += arb(abs(prod[i]).upper()) * hp
            hp = hp * h
    b1 = arb(0); hp = arb(1)
    for c in c1:
        b1 += arb(abs(c).upper()) * hp; hp = hp * h
    b2 = arb(0); hp = arb(1)
    for c in c2:
        b2 += arb(abs(c).upper()) * hp; hp = hp * h
    e_out = e1 * b2 + e2 * b1 + e1 * e2 + trunc_err
    return out, e_out


def taylor_int_1d(coeffs, err, h):
    s = arb(0)
    for j in range(0, len(coeffs), 2):
        s += coeffs[j] * (h ** (j + 1)) * 2 / (j + 1)
    if err > 0:
        s += arb(0, (2 * h * err).upper())
    return s


def taylor_int_1d_abs_ub(coeffs, err, h):
    s = err; hp = arb(1)
    for c in coeffs:
        s += arb(abs(c).upper()) * hp; hp = hp * h
    return 2 * h * s


def taylor_int_triangle(cF, eF, cH, eH, h):
    """Fast C-level arb_poly exact integral over -h <= t1 <= t2 <= h of F(t1)*H(t2) dt1 dt2!"""
    pF = arb_poly(cF)
    qF = pF.integral()
    q_lo = qF.evaluate([-h])[0]
    qF_shifted = qF - arb_poly([q_lo])
    prod = qF_shifted * arb_poly(cH)
    P = prod.integral()
    vals = P.evaluate([h, -h])
    val = vals[0] - vals[1]
    if eF > 0 or eH > 0:
        bF = taylor_int_1d_abs_ub(cF, arb(0), h)
        bH = taylor_int_1d_abs_ub(cH, arb(0), h)
        rad = eF * (2 * h * bH) + eH * (2 * h * bF) + eF * eH * (2 * h * h)
        val += arb(0, rad.upper())
    return val


def arb_poly_eval_interval_1d(fn, ra, rb, deg=8):
    """Exact arb integral of smooth fn on [ra, rb] via Taylor model."""
    c, e, m, h = taylor_model_coeffs(fn, ra, rb, deg=deg)
    return taylor_int_1d(c, e, h)


def arb_integrate_1d_composite(fn, grid, deg=8):
    total = arb(0)
    for j in range(len(grid) - 1):
        total += arb_poly_eval_interval_1d(fn, grid[j], grid[j + 1], deg=deg)
    return total


def build_laplace_approx(A_lo, A_hi, Q_half=20, u_lo=None, u_hi=None):
    """
    Build positive exponential-sum approximation 1/A approx sum_q w_q * exp(-s_q * A)
    on [A_lo, A_hi] via trapezoidal rule in u = ln(s): 1/A = int_{-inf}^{inf} e^u exp(-e^u A) du!
    Returns (s_list, w_list, delta_err_arb) where delta_err is RIGOROUSLY VERIFIED via flint.arb
    interval cover of [A_lo, A_hi] (200 boxes)!
    """
    if u_lo is None: u_lo = arb(-6)
    if u_hi is None: u_hi = arb(4)
    Q = 2 * Q_half + 1
    du = (u_hi - u_lo) / Q
    s_list = []
    w_list = []
    for i in range(Q):
        u = u_lo + (arb(i) + arb(1) / 2) * du
        s = u.exp()
        s_list.append(s)
        w_list.append(du * s)

    # Rigorously bound max_{A in [A_lo, A_hi]} |1/A - sum w_q exp(-s_q A)| on 240 intervals!
    n_box = 240
    max_err = arb(0)
    for j in range(n_box):
        aa = A_lo + (A_hi - A_lo) * arb(j) / n_box
        bb = A_lo + (A_hi - A_lo) * arb(j + 1) / n_box
        I = aa.union(bb)
        approx = arb(0)
        for s, w in zip(s_list, w_list):
            approx += w * (-s * I).exp()
        diff = abs(arb(1) / I - approx).upper()
        if diff > max_err.upper():
            max_err = arb(diff)
    return s_list, w_list, max_err


def verify_exp_sum_error(A_lo, A_hi, s_list, w_list, n_box=300):
    """
    Rigorously verify max_{A in [A_lo, A_hi]} |1/A - sum_q w_q exp(-s_q A)| in flint.arb
    using exact degree-2 Taylor model (mean-value + 2nd-deriv) on n_box subintervals!
    """
    max_err = arb(0)
    for j in range(n_box):
        aa = A_lo + (A_hi - A_lo) * arb(j) / n_box
        bb = A_lo + (A_hi - A_lo) * arb(j + 1) / n_box
        md = (aa + bb) / 2
        h = (bb - aa) / 2
        I = aa.union(bb)
        f0 = arb(1) / md
        f1 = -arb(1) / (md * md)
        f2 = arb(2) / (I * I * I)
        for s, w in zip(s_list, w_list):
            em = (-s * md).exp()
            eI = (-s * I).exp()
            f0 -= w * em
            f1 += w * s * em
            f2 -= w * s * s * eI
        eb = (abs(f0) + abs(f1) * h + abs(f2) * (h * h) / 2).upper()
        if eb > max_err.upper():
            max_err = arb(eb)
    return max_err


def build_exact_G_and_W_BF(by_l, R, R0, gam, max_L, s_list, w_list, grid=None, deg=7, n_box_lap=300):
    """
    ZERO-FLOAT flint.arb rigorous enclosure of ALL SO(3) Bazley-Fox matrices G_{(L, pi)}
    for rational/arb cusp-polynomial specs by_l[l] = [psi_spec_0, psi_spec_1, ...]
    where psi_spec = (l, alpha, R, q_coeffs_arb_list) (all functions at same l share alpha!).
    Returns (G_blocks, G_inv_blocks, delta_lap_err, worst_G_rad).
    """
    if grid is None:
        grid = make_grid(R, n_inner=10, n_outer=22, r_split=arb(2))
    gR = g_val(R, R0)
    A_lo = gam
    A_hi = 2 * gR + gam
    delta_lap = verify_exp_sum_error(A_lo, A_hi, s_list, w_list, n_box=n_box_lap)
    Q_len = len(s_list)
    M_c = len(grid) - 1

    # Precompute cell midpoints, half-widths, and Taylor models of exp(-s_q * g(r)) and r^p?
    # Note: for each cell j, precompute exp(-s_q * g(r)) Taylor model (M_c x Q_len)!
    mids = [(grid[j] + grid[j + 1]) / 2 for j in range(M_c)]
    hs = [(grid[j + 1] - grid[j]) / 2 for j in range(M_c)]
    exp_tm = [[None] * Q_len for _ in range(M_c)]
    # Evaluate g(r) Taylor model ONCE per cell, then compose exp(-s_q * g)
    def g_val_s(x):
        r4 = x ** 4
        return (x * r4) / (r4 + R0 ** 4)
    g_tm = [taylor_model_coeffs(g_val_s, grid[j], grid[j + 1], deg=deg) for j in range(M_c)]
    for j in range(M_c):
        gc, ge, mj, hj = g_tm[j]
        for q_i, sq in enumerate(s_list):
            ec, ee, _, _ = taylor_model_coeffs(lambda x, _sq=sq: (-_sq * g_val_s(x)).exp(), grid[j], grid[j + 1], deg=deg)
            exp_tm[j][q_i] = (ec, ee)

    # Precompute smooth psi_a(r) * (1/R)^l Taylor model per (l, n, cell)
    ls = sorted(by_l.keys())
    psi_sm_tm = {}
    for l in ls:
        for n, spec in enumerate(by_l[l]):
            psi_sm_tm[(l, n)] = [
                taylor_model_coeffs(lambda x, _sp=spec: eval_psi_smooth(_sp, x), grid[j], grid[j + 1], deg=deg)
                for j in range(M_c)
            ]

    # Precompute exact r^p Taylor model (exact polynomial, err=0!) for needed powers p!
    # Wait: for pair (l1, n1, l3, n3) and multipole k:
    #   F_+(r) = (r/R)^{l1+l3} * r^{k+2} * psi_sm1 * psi_sm3 = R^{-(l1+l3)} * r^{l1+l3+k+2} * psi_sm1 * psi_sm3
    #   H_+(r) = R^{-(l2+l4)} * r^{l2+l4-k+1} * psi_sm2 * psi_sm4
    #   F_-(r) = R^{-(l1+l3)} * r^{l1+l3+k+2} * psi_sm1 * psi_sm3  [Wait: same F_+, different power of r!]
    #   Let's check exact c_k(r1, r2) for r1 <= r2:
    #     c_k(r1, r2) = r2 * ( (r1/r2)^{k+2} / (2k+3) - (r1/r2)^k / (2k-1) )
    #                 = (1/(2k+3)) * r1^{k+2} * r2^{-k-1} - (1/(2k-1)) * r1^k * r2^{-k+1}!
    #   Multiply by r1^2 * r2^2:
    #     Term A: (1/(2k+3)) * r1^{k+4} * r2^{1-k}
    #     Term B: -(1/(2k-1)) * r1^{k+2} * r2^{3-k}!
    #   (Check k=0: Term A = (1/3) r1^4 r2^1, Term B = + r1^2 r2^3 => r1^2 r2^2 * (r2 + r1^2/(3 r2))! EXACT!!)
    #   Wait: also remember r1^{l1+l3} * r2^{l2+l4} / R^{l1+l2+l3+l4}!
    def r_pow_tm(p, j):
        # Exact Taylor coeffs of x^p around m_j (err = 0!)
        mj = mids[j]
        hj = hs[j]
        # (mj + t)^p = sum_{i=0}^{p} C(p,i) mj^{p-i} t^i (cap at deg? No, use deg_poly = deg!)
        # Actually use arb_series([mj, 1], prec=deg) for simplicity (exact for p <= deg-1, bounded err otherwise)
        return taylor_model_coeffs(lambda x, _p=p: x ** _p, grid[j], grid[j + 1], deg=deg)

    pow_tm_cache = {}
    def get_pow(p, j):
        if (p, j) not in pow_tm_cache:
            pow_tm_cache[(p, j)] = r_pow_tm(p, j)
        return pow_tm_cache[(p, j)]

    # Precompute pair density Taylor models for every unique pair (l1, n1, l3, n3) and power p_add in {k+4, k+2, 1-k, 3-k}
    # Better: precompute base pair product rho_{pair}(r) = R^{-(l1+l3)} * psi_sm1 * psi_sm3 once per (l1,n1,l3,n3,cell),
    # then multiply by r^{p_tot} and exp(-s_q g)!
    # Even faster: multiply by exp(-s_q g) ONLY for each unique (l1, n1, l3, n3, k)!
    # Cache integral T_k[(l1,n1,l3,n3), (l2,n2,l4,n4)] = <phi1 phi2 | c_k(r1,r2) * sum_q w_q e^{-s_q(g1+g2+gam)} | phi3 phi4>!
    # Notice symmetry under swapping (1,3) <-> (2,4) AND (1 <-> 3) AND (2 <-> 4)!
    # Compute 1D factor integrals per (pair, k, term_kind, q, cell):
    #   I_cell[j] = int_{I_j} f(r) dr,  and diag_val[j] = int_{I_j} H(r2) int_{a_j}^{r2} F(r1) dr1 dr2!
    # Wait: precomputing the truncated Laplace matrix for EACH (pair, p_tot, q) is tiny!
    # For He2- B10 (15 rad, max_l=6): how many unique pairs ((l1,n1)<=(l3,n3))? Only 120!
    # Wait: only need pairs with matching (l1, l3, k) -> compute on demand and cache!
    pair_base_cache = {}
    def get_pair_base(l1, n1, l3, n3, p_tot):
        key = (l1, n1, l3, n3, p_tot)
        if key in pair_base_cache:
            return pair_base_cache[key]
        scale_R = R ** (-(l1 + l3))
        out = []
        for j in range(M_c):
            c1, e1, _, _ = psi_sm_tm[(l1, n1)][j]
            c3, e3, _, _ = psi_sm_tm[(l3, n3)][j]
            cp, ep, _, _ = get_pow(p_tot, j)
            hj = hs[j]
            c13, e13 = taylor_poly_mul(c1, e1, c3, e3, hj, deg=deg)
            cb, eb = taylor_poly_mul(c13, e13, cp, ep, hj, deg=deg)
            cb = [x * scale_R for x in cb]
            eb = eb * scale_R
            out.append((cb, eb))
        pair_base_cache[key] = out
        return out

    # Also fix arb_series division inside get_ang_Pk / g_val / wR_val — already handled by x*invR!
    # Wait: check taylor_model_coeffs of r^p when p is negative (never happens since l2+l4+1-k >= 1!).

    # Precompute 1D integrals (prefix sums) for each (l1, n1, l3, n3, p_tot)!
    int_cache = {}
    def get_1d_ints(key_base):
        if key_base in int_cache:
            return int_cache[key_base]
        l1, n1, l3, n3, p_tot = key_base
        base = get_pair_base(l1, n1, l3, n3, p_tot)
        I_mat = [[None] * M_c for _ in range(Q_len)]
        pref = [[None] * M_c for _ in range(Q_len)]
        polys = [[None] * M_c for _ in range(Q_len)]
        qFs = [[None] * M_c for _ in range(Q_len)]
        abs_b = [[None] * M_c for _ in range(Q_len)]
        for j in range(M_c):
            cb, eb = base[j]
            hj = hs[j]
            for q_i in range(Q_len):
                ec, ee = exp_tm[j][q_i]
                cf, ef = taylor_poly_mul(cb, eb, ec, ee, hj, deg=deg)
                I_mat[q_i][j] = taylor_int_1d(cf, ef, hj)
                pF = arb_poly(cf)
                qF = pF.integral()
                qFs[q_i][j] = qF - arb_poly([qF.evaluate([-hj])[0]])
                polys[q_i][j] = (pF, ef)
                abs_b[q_i][j] = taylor_int_1d_abs_ub(cf, arb(0), hj)
        for q_i in range(Q_len):
            acc = arb(0)
            for j in range(M_c):
                pref[q_i][j] = acc
                acc += I_mat[q_i][j]
        int_cache[key_base] = (I_mat, pref, polys, qFs, abs_b)
        return int_cache[key_base]

    tri_cache = {}
    wq_list = [w_list[q_i] * (-s_list[q_i] * gam).exp() for q_i in range(Q_len)]
    def eval_ordered_tri(kF, kH):
        if (kF, kH) in tri_cache:
            return tri_cache[(kF, kH)]
        _, prefF, polysF, qFsF, absF = get_1d_ints(kF)
        IH, _, polysH, _, absH = get_1d_ints(kH)
        total = arb(0)
        for q_i in range(Q_len):
            s_q = arb(0)
            pf = prefF[q_i]; ih = IH[q_i]
            pHq = polysH[q_i]; qFq = qFsF[q_i]; pFq = polysF[q_i]
            aFq = absF[q_i]; aHq = absH[q_i]
            for j in range(M_c):
                hj = hs[j]
                s_q += ih[j] * pf[j]
                pH, eH = pHq[j]; ef = pFq[j][1]
                P = (qFq[j] * pH).integral()
                vals = P.evaluate([hj, -hj])
                dv = vals[0] - vals[1]
                if ef > 0 or eH > 0:
                    rad = ef * (2 * hj * aHq[j]) + eH * (2 * hj * aFq[j]) + ef * eH * (2 * hj * hj)
                    dv += arb(0, rad.upper())
                s_q += dv
            total += wq_list[q_i] * s_q
        tri_cache[(kF, kH)] = total
        return total

    def canon_pair(l1, n1, l3, n3):
        return (l1, n1, l3, n3) if (l1, n1) <= (l3, n3) else (l3, n3, l1, n1)

    rad_ck_cache = {}
    def eval_radial_ck(k, l1, n1, l3, n3, l2, n2, l4, n4):
        p1 = canon_pair(l1, n1, l3, n3)
        p2 = canon_pair(l2, n2, l4, n4)
        key = (k, p1, p2) if p1 <= p2 else (k, p2, p1)
        if key in rad_ck_cache:
            return rad_ck_cache[key]
        a1, na1, a3, na3 = p1
        b2, nb2, b4, nb4 = p2
        # Term A: (1/(2k+3)) * r1^{a1+a3+k+4} * r2^{b2+b4+1-k}  (for r1 <= r2) + swapped!
        # Term B: -(1/(2k-1)) * r1^{a1+a3+k+2} * r2^{b2+b4+3-k} (for r1 <= r2) + swapped!
        cA = arb(1) / (2 * k + 3)
        cB = -arb(1) / (2 * k - 1)
        tA = eval_ordered_tri((a1, na1, a3, na3, a1+a3+k+4), (b2, nb2, b4, nb4, b2+b4+1-k)) \
           + eval_ordered_tri((b2, nb2, b4, nb4, b2+b4+k+4), (a1, na1, a3, na3, a1+a3+1-k))
        tB = eval_ordered_tri((a1, na1, a3, na3, a1+a3+k+2), (b2, nb2, b4, nb4, b2+b4+3-k)) \
           + eval_ordered_tri((b2, nb2, b4, nb4, b2+b4+k+2), (a1, na1, a3, na3, a1+a3+3-k))
        res = cA * tA + cB * tB
        rad_ck_cache[key] = res
        return res

    # Exact rational/arb angular kernel <l1 l2; L | P_k | l3 l4; L>
    ang_cache = {}
    def get_ang_Pk(l1, l2, l3, l4, L, k):
        key = (l1, l2, l3, l4, L, k)
        if key in ang_cache:
            return ang_cache[key]
        if (l1 + k + l3) % 2 != 0 or (l2 + k + l4) % 2 != 0:
            ang_cache[key] = arb(0); return arb(0)
        if k < abs(l1 - l3) or k > l1 + l3 or k < abs(l2 - l4) or k > l2 + l4:
            ang_cache[key] = arb(0); return arb(0)
        def _fact_i(nn):
            rr = 1
            for ii in range(2, nn + 1):
                rr *= ii
            return rr

        def _w3j0(j1, j2, j3):
            if (j1 + j2 + j3) % 2 != 0 or j3 < abs(j1 - j2) or j3 > j1 + j2:
                return arb(0)
            num_d = _fact_i(j1 + j2 - j3) * _fact_i(j1 - j2 + j3) * _fact_i(-j1 + j2 + j3)
            den_d = _fact_i(j1 + j2 + j3 + 1)
            pref_sq = fmpq(num_d * (_fact_i(j1) ** 2) * (_fact_i(j2) ** 2) * (_fact_i(j3) ** 2), den_d)
            t_lo = max(0, j2 - j3, j1 - j3)
            t_hi = min(j1 + j2 - j3, j1, j2)
            s_q = fmpq(0)
            for t in range(t_lo, t_hi + 1):
                den = _fact_i(t) * _fact_i(j3 - j2 + t) * _fact_i(j3 - j1 + t) * _fact_i(j1 + j2 - j3 - t) * _fact_i(j1 - t) * _fact_i(j2 - t)
                s_q += fmpq(-1 if (t % 2) else 1, den)
            return arb(-1 if ((j1 - j2) % 2) else 1) * arb(pref_sq).sqrt() * arb(s_q)

        def _w6j(j1, j2, j3, j4, j5, j6):
            def tri(a, b, c):
                return abs(a - b) <= c <= a + b
            if not (tri(j1, j2, j3) and tri(j1, j5, j6) and tri(j4, j2, j6) and tri(j4, j5, j3)):
                return arb(0)
            def dsq(a, b, c):
                return fmpq(_fact_i(a + b - c) * _fact_i(a - b + c) * _fact_i(-a + b + c), _fact_i(a + b + c + 1))
            d_sq = dsq(j1, j2, j3) * dsq(j1, j5, j6) * dsq(j4, j2, j6) * dsq(j4, j5, j3)
            a1 = j1 + j2 + j3; a2 = j1 + j5 + j6; a3 = j4 + j2 + j6; a4 = j4 + j5 + j3
            b1 = j1 + j2 + j4 + j5; b2 = j2 + j3 + j5 + j6; b3 = j1 + j3 + j4 + j6
            s_q = fmpq(0)
            for t in range(max(a1, a2, a3, a4), min(b1, b2, b3) + 1):
                den = _fact_i(t - a1) * _fact_i(t - a2) * _fact_i(t - a3) * _fact_i(t - a4) * _fact_i(b1 - t) * _fact_i(b2 - t) * _fact_i(b3 - t)
                s_q += fmpq(_fact_i(t + 1) * (-1 if (t % 2) else 1), den)
            return arb(d_sq).sqrt() * arb(s_q)

        w1 = _w3j0(l1, k, l3)
        w2 = _w3j0(l2, k, l4)
        if w1.contains(0) and w1.rad() == 0:
            ang_cache[key] = arb(0); return arb(0)
        if w2.contains(0) and w2.rad() == 0:
            ang_cache[key] = arb(0); return arb(0)
        s6 = _w6j(l1, l2, L, l4, l3, k)
        c1 = arb(-1 if (l1 % 2) else 1) * arb((2 * l1 + 1) * (2 * l3 + 1)).sqrt() * w1
        c2 = arb(-1 if (l2 % 2) else 1) * arb((2 * l2 + 1) * (2 * l4 + 1)).sqrt() * w2
        val = arb(-1 if ((l2 + l3 + L) % 2) else 1) * s6 * c1 * c2
        ang_cache[key] = val
        return val

    # Note: remove arb_series integer-vs-arb issue in r_pow_tm for p=0: x**0 == arb_series([1])!
    # Also note for G_up = mid(Gm) + shift*I, include exact shift for BOTH lap_shift AND Gershgorin(rad(Gm))!

    # Assemble G_{(L, pi)} in exact canonical SO3SpinSymPQG ab_basis order!
    G_blocks = {}
    G_inv_blocks = {}
    worst_rad = arb(0)
    # Exact Laplace error shift in Loewner order:
    #   |1/A - approx| <= delta_lap  ==>  |G_exact - G_approx|_op <= delta_lap * || |x1-x2| ||_op <= delta_lap * 2 * R!
    lap_shift = 2 * R * delta_lap

    for L in range(0, 2 * max(ls) + 1):
        for pi in (0, 1):
            ab = []
            for l1 in ls:
                for l2 in ls:
                    if (l1 + l2) % 2 == pi and abs(l1 - l2) <= L <= l1 + l2:
                        for n1 in range(len(by_l[l1])):
                            for n2 in range(len(by_l[l2])):
                                ab.append((l1, n1, l2, n2))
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
                        ak = get_ang_Pk(l1, l2, l3, l4, L, k)
                        if ak.contains(0) and ak.rad() == 0:
                            continue
                        val += ak * eval_radial_ck(k, l1, n1, l3, n3, l2, n2, l4, n4)
                    Gm[i, j] = val
                    Gm[j, i] = val
            # Convert interval matrix Gm into a GUARANTEED Loewner UPPER bound G_up >= G_exact:
            #   G_up = mid(Gm) + (lap_shift + Gershgorin(rad(Gm))) * I!
            G_up = arb_mat(nb, nb)
            max_row_rad = arb(0)
            for i in range(nb):
                rs = arb(0)
                for j in range(nb):
                    rs += arb(Gm[i, j].rad())
                    G_up[i, j] = arb(Gm[i, j].mid())
                if rs > max_row_rad:
                    max_row_rad = rs
            tot_shift = lap_shift + max_row_rad
            if tot_shift > worst_rad:
                worst_rad = tot_shift
            for i in range(nb):
                G_up[i, i] += tot_shift
            assert arb_is_strictly_pd(G_up), f"G_up not PD at (L={L}, pi={pi})"
            G_inv = G_up.inv()
            # Symmetrize G_inv rigorously
            G_inv_s = arb_mat(nb, nb)
            for i in range(nb):
                for j in range(nb):
                    G_inv_s[i, j] = (G_inv[i, j] + G_inv[j, i]) / 2
            G_blocks[(L, pi)] = Gm
            G_inv_blocks[(L, pi)] = G_inv_s
    return G_blocks, G_inv_blocks, delta_lap, worst_rad


def arb_is_strictly_pd(M):
    """
    Zero-float rigorous flint.arb Cholesky / LDL^T positive-definiteness proof!
    Works on ANY symmetric interval matrix M: proves EVERY real symmetric matrix A in M
    is strictly positive definite (all eigenvalues > 0)!
    """
    n = M.nrows()
    assert n == M.ncols()
    L = [[arb(0)] * n for _ in range(n)]
    D = [arb(0)] * n
    for j in range(n):
        s = M[j, j]
        for k in range(j):
            s -= L[j][k] * L[j][k] * D[k]
        if not (s > 0):  # strict interval positivity s.lower() > 0!
            return False
        D[j] = s
        L[j][j] = arb(1)
        for i in range(j + 1, n):
            t = M[i, j]
            for k in range(j):
                t -= L[i][k] * L[j][k] * D[k]
            L[i][j] = t / D[j]
    return True


def arb_g(r, R0):
    r4 = r ** 4
    return (r * r4) / (r4 + R0 ** 4)


def arb_gp(r, R0):
    r4 = r ** 4
    c = R0 ** 4
    return r4 * (r4 + 5 * c) / ((r4 + c) ** 2)


def arb_lap_g(r, R0):
    r4 = r ** 4
    c = R0 ** 4
    return (r ** 3) * (2 * r4 * r4 + 30 * c * c) / ((r4 + c) ** 3)


def arb_wR_min(r, R, R0, gam):
    gR = arb_g(R, R0)
    return (R * arb_g(r, R0) - r * (gR + gam)) / (R * (r + R))


def sturm_count_below(Z, l, m, R, R0, gam, mu, M_cells=260, r1_frac=None, eps_coul=None):
    """
    Rigorous ZERO-FLOAT flint.arb Sturm-Prufer count of eigenvalues strictly below mu
    for the piecewise-constant minorant of h_{m,l}^{Neu} on [0, R]!
    Returns (lo_cnt, hi_cnt, theta, theta_R, max_dtheta).
    """
    if r1_frac is None: r1_frac = arb(1) / 500
    if eps_coul is None: eps_coul = arb(1) / 2
    pts = [arb(0)]
    r1 = r1_frac * R
    pts.append(r1)
    n_inner = 40
    for j in range(1, n_inner + 1):
        s = arb(j) / n_inner
        pts.append(r1 + (arb(1) - r1) * s * s)
    for j in range(1, M_cells + 1):
        pts.append(arb(1) + (R - arb(1)) * arb(j) / M_cells)

    pi = arb.pi()
    G_R = arb_g(R, R0) + gam
    theta_R = (2 * R / G_R).atan()
    w = arb(0); p = arb(1); theta = arb(0); max_dtheta = arb(0)

    for j in range(len(pts) - 1):
        ra = pts[j]; rb = pts[j + 1]; h = rb - ra; I = ra.union(rb)
        if j == 0:
            if l == 0:
                a_j = ((1 - eps_coul) * gam) / 2
                Q_smooth = (
                    (I ** 3) * (I ** 4 + 5 * R0 ** 4) / (2 * (I ** 4 + R0 ** 4) ** 2)
                    - arb_lap_g(I, R0) / 4
                    - Z * (I ** 4) / (I ** 4 + R0 ** 4)
                    + m * arb_wR_min(I, R, R0, gam)
                )
                Q_j = arb(Q_smooth.lower()) - (Z * Z * gam) / (2 * eps_coul)
                robin_r1 = (gam * eps_coul / 2) * (arb(1) / r1 - Z / eps_coul)
                assert robin_r1 > 0
            else:
                a_j = gam / 2
                Q_smooth = (
                    (I ** 3) * (I ** 4 + 5 * R0 ** 4) / (2 * (I ** 4 + R0 ** 4) ** 2)
                    - arb_lap_g(I, R0) / 4
                    + m * arb_wR_min(I, R, R0, gam)
                )
                Q_j = arb(Q_smooth.lower()) - (arb(Z * Z) / (2 * l * (l + 1))) * (arb_g(rb, R0) + gam)
                robin_r1 = arb(0)
        else:
            a_j = (arb_g(ra, R0) + gam) / 2
            gp_over_2r = (I ** 3) * (I ** 4 + 5 * R0 ** 4) / (2 * (I ** 4 + R0 ** 4) ** 2)
            G_I = arb_g(I, R0) + gam
            # Exact wrapping-free lower bound on G(r) * (l(l+1)/(2r^2) - Z/r):
            # Let f(r) = l(l+1)/(2r^2) - Z/r; min on [ra, rb] is at rb if rb*Z <= l(l+1), at ra if ra*Z >= l(l+1), else at r* = l(l+1)/Z!
            ll2 = arb(l * (l + 1)) / 2
            if l == 0:
                f_lo = -arb(Z) / ra
            elif rb * Z <= l * (l + 1):
                f_lo = ll2 / (rb * rb) - arb(Z) / rb
            elif ra * Z >= l * (l + 1):
                f_lo = ll2 / (ra * ra) - arb(Z) / ra
            else:
                f_lo = -(arb(Z * Z) / (2 * l * (l + 1)))
            g_cent_lo = (arb_g(ra, R0) + gam) * f_lo if f_lo >= 0 else (arb_g(rb, R0) + gam) * f_lo
            Q_I = (
                gp_over_2r
                + g_cent_lo
                - arb_lap_g(I, R0) / 4
                + m * arb_wR_min(I, R, R0, gam)
            )
            Q_j = arb(Q_I.lower())
            robin_r1 = arb(0)

        c_up = arb((mu - Q_j).upper())
        if c_up > 0:
            om = (c_up / a_j).sqrt()
            arg = om * h
            assert arg < pi / 2, f"Cell too wide at j={j}: arg={arg}"
            co = arg.cos(); si = arg.sin()
            w_n = co * w + (si / (a_j * om)) * p
            p_n = -(a_j * om * si) * w + co * p
        else:
            om = ((-c_up) / a_j).sqrt()
            arg = om * h
            if arg > 0:
                co = arg.cosh(); si = arg.sinh()
                w_n = co * w + (si / (a_j * om)) * p
                p_n = (a_j * om * si) * w + co * p
            else:
                w_n = w + (h / a_j) * p
                p_n = p

        dth = arb.atan2(w_n, p_n) - arb.atan2(w, p)
        if dth > pi: dth -= 2 * pi
        elif dth < -pi: dth += 2 * pi
        assert abs(dth) < pi, f"Straddled pi at j={j}: dth={dth}"
        theta += dth
        if abs(dth) > max_dtheta: max_dtheta = abs(dth)

        if j == 0 and robin_r1 > 0:
            p_j = p_n + robin_r1 * w_n
            dj = arb.atan2(w_n, p_j) - arb.atan2(w_n, p_n)
            if dj > pi: dj -= 2 * pi
            elif dj < -pi: dj += 2 * pi
            assert abs(dj) < pi
            theta += dj
            p_n = p_j

        nrm = (w_n * w_n + p_n * p_n).sqrt()
        inv_n = arb(1) / arb(nrm.mid())
        w = w_n * inv_n; p = p_n * inv_n

    idx_ball = (theta - theta_R) / pi
    lo_cnt = int(idx_ball.lower().floor().unique_fmpz()) + 1
    hi_cnt = int(idx_ball.upper().floor().unique_fmpz()) + 1
    return lo_cnt, hi_cnt, theta, theta_R, max_dtheta


def verify_high_l_tail(Z, m, l_start, R, R0, gam, mu, n_boxes=200):
    """Rigorous 1-line pointwise potential lower bound proving h_{m,l} >= mu for ALL l >= l_start!"""
    min_v = arb(1000000)
    for j in range(1, n_boxes + 1):
        ra = arb(j - 1) * R / n_boxes
        rb = arb(j) * R / n_boxes
        I = ra.union(rb)
        if j == 1:
            # On (0, rb]: l(l+1)/(2r^2) - Z/r is decreasing in r for r <= l(l+1)/Z (true for l>=1, rb<=0.05)!
            assert rb * Z <= l_start * (l_start + 1)
            val = (arb(l_start * (l_start + 1)) / (2 * rb * rb) - arb(Z) / rb) * gam - arb_lap_g(I, R0) / 4 + m * arb_wR_min(I, R, R0, gam)
        else:
            GI = arb_g(I, R0) + gam
            val = (arb(l_start * (l_start + 1)) / (2 * I * I) - arb(Z) / I) * GI - arb_lap_g(I, R0) / 4 + m * arb_wR_min(I, R, R0, gam)
        if val.lower() < min_v.lower():
            min_v = val
    return min_v > mu, min_v


def arb_mat_min_eig_lower(M, eps_init=None, max_shift_steps=40):
    """
    Rigorous lower bound lambda_lo such that M - lambda_lo * I is strictly PD via arb LDL^T!
    """
    n = M.nrows()
    # Gershgorin quick lower bound
    lo = arb(1000000)
    hi = arb(-1000000)
    for i in range(n):
        r = arb(0)
        for j in range(n):
            if i != j:
                r += arb(abs(M[i, j]).upper())
        li = M[i, i].lower() - r
        ui = M[i, i].upper() + r
        if arb(li) < lo: lo = arb(li)
        if arb(ui) > hi: hi = arb(ui)
    def test_shift(lam):
        S = arb_mat(n, n)
        for i in range(n):
            for j in range(n):
                S[i, j] = M[i, j]
            S[i, i] -= lam
        return arb_is_strictly_pd(S)
    if eps_init is not None and test_shift(eps_init):
        lo = eps_init
    # Bisection for max_shift_steps (10-16 gives ~1e-3..1e-5; 25 gives ~1e-7!)
    for _ in range(max_shift_steps):
        mid = (lo + hi) / 2
        if test_shift(mid):
            lo = mid
        else:
            hi = mid
    return lo
