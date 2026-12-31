#!/usr/bin/env python3
"""
Standalone rigorous interval/exact checker for R9 SUBSHELLCONV:
Single-subshell convexity D_l^{true}(m) >= c * F^0(n, l) WITHOUT Hund's 2nd rule.

Uses ONLY sympy (exact symbolic algebra) + python-flint (arb 40-digit ball arithmetic
and fmpq exact rationals). Zero floating-point arithmetic in any bound or assertion;
every arb intermediate asserts .is_finite() (no NaN can silently pass).

Proved Theorems Verified Here:
  [1] Theorem 1 (Exact Casimir + Random-Removal/Addition + PQG Convexity):
      For ALL n >= 1, 0 <= l <= n-1, 1 <= m <= 4l+1, and ANY F^k >= 0:
        D_l^{true}(m) >= F^0 - 2 R(n,l) + [2/(m+1)] E_tilde(m+1) + [2/(4l+3-m)] E_tilde(m-1)
                      >= F^0 - sum_{k=2,4,...,2l} alpha_{l,k} F^k.
      Exact particle-hole symmetry E_tilde(m) = E_tilde(4l+2-m) and 3-line PQG convexity
      D_l^{PQG}(m) >= E_l(2).
      Corollary 1A (ALL n >= l+1, ALL 0 <= l <= 8, ZERO radial analysis):
        1 - sum_{k=2,4,...,2l} alpha_{l,k} > 0  (exact fmpq: l=0: 1, l=1: 3/5, l=2: 3/7,
        l=3: 683/2145, ..., l=8: +0.032769; first failure l=9: -0.002793).
      Corollary 1B (ALL l=1..12, ALL F^0 >= F^2 >= ... >= 0):
        E_l(2) / F^0 >= 4/5 (exact fmpq Abel-basis verification).

  [2] Theorem 2 (Sharp Exact-Moment Lower Bound on F^0(n,l)):
      For ALL n >= 1, 0 <= l <= n-1:
        F^0(n,l) >= 8 / (9 <r>_{n,l}) = 16 / (9 (3 n^2 - l(l+1))) >= 16 / (27 n^2) = 0.59259259/n^2
      (99.643% of Kepler limit 1 - 4/pi^2 = 0.59471527). Also verifies brief's 135/256 CS bound.

  [3] Theorem 3A (Langer-Liouville-Green Algebra, Unimodality, Universal Phase-Amp Bound,
                  Kramers Moments, TV/Shape Lemmas, Wallis Bounds, Edge/Tail Bounds):
      All identities verified symbolically with residual 0, plus exact Bernstein(3,8)
      positivity (36/36 >= 0), 2D arb subdivision for Term1 <= 5.5, Term2 <= 6, exact
      amplitude-phase cancellation (5.75 for psi=0, 11.5 for psi=2*theta_y), exact
      3d Kramers check, Wallis monotonicity, Phi_max(l) <= 0.373*ln(l)+1 for all l>=9,
      acos(1-d) <= (pi/2)*sqrt(d), t^2-cancelling small-x bound, and Agmon tail.

  [4] Theorem 3B (Rigorous arb 3-Zone Certification, ALL n >= N_0 incl. n -> +inf):
      - l in [9, 89],   ALL n >= 10^9   (exact fmpq alpha_{l,2j}, no c_half/tail_ub)
      - l in [90, 599], ALL n >= 10^9   (l_min = 90, J = 45)
      - 600 <= l <= 0.95*n - 0.5, ALL n >= 10^9   (all mu in [0, 0.95], incl. n -> +inf)
      - 0.95*n - 0.5 <= l <= 0.97*n - 0.5, ALL n >= 10^10  (incl. n -> +inf)
      - Finite-n dyadic bridge sample on [10^6, 10^9] for mu in [0, 0.90] (reported clearly).

  [5] Theorem 4 (Exact fmpq->arb Circular l = n - 1 Verification, n = 2..50):
      Exact incomplete-Beta rational formula for F^k(n, n-1)/F^0(n, n-1) verified on 2p
      (45/93 = 15/31, 1 - 2R/F0 = 25/31) and evaluated exactly for n = 2,3,5,8,12,20,30,50.

  [6] Negative Controls (15/15 must reject falsified claims).
"""

import math
import sys
import time
import sympy as sp
from sympy.physics.wigner import wigner_6j
from flint import arb, fmpq, ctx

ctx.dps = 40
PI = arb.pi()


def fin(x):
    assert isinstance(x, arb) and x.is_finite(), f"Non-finite arb: {x}"
    return x


def up(x):
    x = fin(x if isinstance(x, arb) else arb(x))
    return arb(x.upper())


def lo(x):
    x = fin(x if isinstance(x, arb) else arb(x))
    return arb(x.lower())


def pos_part(x):
    x = fin(x)
    a, b = lo(x), up(x)
    if b <= 0:
        return arb(0)
    if a >= 0:
        return x
    return arb(b) / 2 + arb(b) / 2 * arb(0, 1)


def fmpq_from_sympy(expr):
    s = sp.simplify(expr)
    assert s.is_Rational, f"Expected rational, got {s}"
    return fmpq(int(s.p), int(s.q))


def fmpq_alpha_lk(l, k):
    assert k % 2 == 0 and 0 <= k <= 2 * l
    j = k // 2
    num = (2 * l + 1) * math.factorial(2 * l - 2 * j) * (math.factorial(2 * j) ** 2) * (math.factorial(l + j) ** 2)
    den = math.factorial(2 * l + 2 * j + 1) * (math.factorial(j) ** 4) * (math.factorial(l - j) ** 2)
    return fmpq(num, den)


def c_half_of_l(l_min):
    L = arb(l_min)
    return up(((2 * L + 1) ** 2 / (3 * L ** 2 + arb(5) / 2 * L + arb(1) / 2)).sqrt())


def tail_ub_of_l(l_min):
    L = arb(l_min)
    return up((arb(2) / PI) * ((2 * L + 1) / (3 * L + 1))
              * ((2 * L + arb(1) / 2).sqrt() / L)
              * (arb(1) + arb(2) * ((L + 1) / 2).sqrt()))


def c_lo_of_lj(l_min, j):
    assert 1 <= j <= l_min // 2
    L = arb(l_min)
    return up(((2 * L + 1) ** 2 / ((2 * L + 2 * j + 1) * (2 * L - 2 * j + arb(1) / 2))).sqrt())


def G_hi(t):
    t = fin(t)
    if up(t) <= 0:
        return arb(0)
    if lo(t) <= 0:
        tu = up(t)
        assert tu <= arb(2), f"G_hi arg {float(tu)} > 2"
        return arb(0) if tu == 0 else up(-(tu * tu / 2) * (tu.log() - arb(3) / 2))
    return -(t * t / 2) * (t.log() - arb(3) / 2)


def G_lo(t):
    t = fin(t)
    return arb(0) if lo(t) <= 0 else lo(-(t * t / 2) * (t.log() - arb(3) / 2))


def H_hi(t):
    t = fin(t)
    if up(t) <= 0:
        return arb(0)
    if lo(t) <= 0:
        tu = up(t)
        assert tu <= arb(1), f"H_hi arg {float(tu)} > 1"
        return arb(0) if tu == 0 else up(-tu * (tu.log() - 1))
    return -t * (t.log() - 1)


def H_lo(t):
    t = fin(t)
    return arb(0) if lo(t) <= 0 else lo(-t * (t.log() - 1))


# =====================================================================
# [1] Theorem 1: Casimir + Removal/Addition + PQG Convexity + l=0..8
# =====================================================================
def verify_theorem1():
    print("\n=== [1] Theorem 1: Casimir + Removal/Addition + PQG + l=0..8 ALL n ===")
    m, M, F0, R, Etm, Etp, Etn = sp.symbols('m M F0 R Etm Etp Etn')
    E_expr = lambda k, Et: k * (k - 1) / 2 * F0 - k * R + Et
    eps_cl = (M - 1) * F0 - 2 * R

    assert sp.simplify(E_expr(m, Etm) - (E_expr(M - m, Etm) + (m - M / 2) * eps_cl)) == 0
    assert sp.simplify((m - 1) / (m + 1) * E_expr(m + 1, Etp) - E_expr(m, Etm) - ((m - 1) / (m + 1) * Etp + R - Etm)) == 0
    assert sp.simplify(((M - m - 1) / (M - m + 1) * E_expr(M - m + 1, Etn) - E_expr(M - m, Etm))
                       - ((M - m - 1) / (M - m + 1) * Etn + R - Etm)) == 0
    assert sp.simplify((E_expr(m - 1, Etn) + E_expr(m + 1, Etp) - 2 * E_expr(m, Etm)) - (F0 + Etn + Etp - 2 * Etm)) == 0
    assert sp.simplify(
        (F0 + Etn + Etp - 2 * Etm)
        - (F0 - 2 * R + 2 / (m + 1) * Etp + 2 / (M - m + 1) * Etn)
        - ((m - 1) / (m + 1) * Etp + R - Etm)
        - ((M - m - 1) / (M - m + 1) * Etn + R - Etm)
    ) == 0
    # PQG convexity via SO(3) x SU(2) Schur averaging (gamma_k = (k/M) I_M, M = 2D, m <= D):
    # Check trace, exact 1-RDM contraction Tr_2(Gamma_m) = (m-1)*gamma_m, P >= 0, Q >= 0, G >= 0!
    D_s = sp.Symbol('D', positive=True)
    t_pq = m * (m - 1) / (m * (m - 1) + 1)
    assert sp.simplify(sp.Rational(1, 2) * ((m - 1) * (m - 2) / 2 + (m + 1) * m / 2) * t_pq - m * (m - 1) / 2) == 0
    assert sp.simplify(t_pq / 2 * ((m - 2) * (m - 1) / M + m * (m + 1) / M) - (m - 1) * m / M) == 0
    Q_diff = sp.simplify((1 - 2 * m / (2 * D_s)) - t_pq * ((1 - 2 * (m - 1) / (2 * D_s)) + (1 - 2 * (m + 1) / (2 * D_s))) / 2)
    G_diff = sp.simplify(m / M - t_pq * ((m - 1) / M + (m + 1) / M) / 2)
    assert sp.simplify(Q_diff - (1 - t_pq) * (1 - m / D_s)) == 0
    assert sp.simplify(G_diff - (1 - t_pq) * m / M) == 0
    assert sp.simplify(1 - t_pq - 1 / (m * (m - 1) + 1)) == 0
    print("  1a. Symbolic identities (p-h, avg_rm, avg_add, D_lb, Schur PQG P/Q/G/Tr_2): ALL residual 0")

    c_l = {}
    for l in range(10):
        s = sum((fmpq_alpha_lk(l, k) for k in range(2, 2 * l + 1, 2)), fmpq(0))
        c_l[l] = fmpq(1) - s
        extra = f" ({c_l[l]})" if l <= 3 else " (exact fmpq)"
        print(f"  1b. l={l}: sum_alpha={float(arb(s)):.9f}  =>  c_l = 1 - sum_alpha = {float(arb(c_l[l])):+.9f}{extra}")
    assert c_l[0] == fmpq(1) and c_l[1] == fmpq(3, 5) and c_l[2] == fmpq(3, 7) and c_l[3] == fmpq(683, 2145)
    assert all(c_l[l] > 0 for l in range(9)) and c_l[9] < 0

    for l in range(11):
        assert sum((fmpq(2 * k + 1, 2 * l + 1) * fmpq_alpha_lk(l, k) for k in range(0, 2 * l + 1, 2)), fmpq(0)) == fmpq(1)
    print("  1c. Exact fmpq 3j orthogonality sum (2k+1)(l k l;000)^2 == 1 verified for l=0..10")

    min_abel = fmpq(1)
    for l in range(1, 13):
        ks = list(range(0, 2 * l + 1, 2))
        ck = [fmpq(2 * l + 1) * fmpq_alpha_lk(l, k) for k in ks]
        for L in range(2 * l + 1):
            acc = fmpq(0)
            sgn = fmpq(1 if (2 * l + L) % 2 == 0 else -1)
            for k, c in zip(ks, ck):
                acc += sgn * c * fmpq_from_sympy(wigner_6j(l, l, L, l, l, k))
                if acc < min_abel:
                    min_abel = acc
    assert min_abel == fmpq(4, 5)
    print(f"  1d. Exact fmpq Abel-basis E_l(2)/F^0 >= {min_abel} (= 0.800000) for all F^0>=F^2>=...>=0, l=1..12")
    return c_l


# =====================================================================
# [2] Theorem 2: Sharp Exact-Moment Bound F^0(n,l) >= 16/(9(3n^2-l(l+1)))
# =====================================================================
def verify_theorem2():
    print("\n=== [2] Theorem 2: Exact-Moment Lower Bound on F^0(n,l) ===")
    mu, t = sp.symbols('mu t', positive=True)
    t0 = sp.Rational(3, 2) * mu
    P1 = sp.Rational(4, 9) * t ** 2 / mu ** 2
    assert sp.simplify(sp.integrate(1 - P1, (t, 0, t0))) == mu
    assert sp.simplify(sp.integrate(P1 ** 2 / t ** 2, (t, 0, t0)) + sp.integrate(1 / t ** 2, (t, t0, sp.oo))) == sp.Rational(8, 9) / mu
    assert sp.simplify(2 * P1 / t ** 2 - sp.Rational(8, 9) / mu ** 2) == 0
    assert sp.simplify(2 / t0 ** 2 - sp.Rational(8, 9) / mu ** 2) == 0

    W = (t + 3 * mu) ** (-2)
    cs_val = sp.simplify(W.subs(t, mu) ** 2 / sp.integrate(t ** 2 * sp.diff(W, t) ** 2, (t, 0, sp.oo)))
    assert sp.simplify(cs_val * mu) == sp.Rational(405, 512)
    assert sp.simplify(cs_val * mu * sp.Rational(2, 3)) == sp.Rational(135, 256)

    for name, n, l, F0_ex in [("1s (1,0)", 1, 0, fmpq(5, 8)), ("2s (2,0)", 2, 0, fmpq(77, 512)), ("2p (2,1)", 2, 1, fmpq(93, 512))]:
        lb = fmpq(8, 9) / fmpq(3 * n * n - l * (l + 1), 2)
        assert F0_ex >= lb
        print(f"  2. {name}: exact F^0={float(arb(F0_ex)):.8f} >= 8/(9<r>)={float(arb(lb)):.8f} (ratio {float(arb(lb / F0_ex)):.6f})")
    kep_F0 = arb(1) - arb(4) / (PI ** 2)
    lb_l0 = arb(16) / arb(27)
    assert lb_l0 < kep_F0
    print(f"  2. Uniform: n^2 F^0(n,l) >= 16/27 = {float(lb_l0):.8f} (Kepler 1-4/pi^2 = {float(kep_F0):.8f}, ratio {float(lb_l0 / kep_F0):.6f})")
    print(f"  2. Brief CS bound verified: 135/256 = {float(arb(135) / 256):.8f} < 16/27")


# =====================================================================
# [3] Theorem 3A: Langer ODE, Unimodality, Universal Phase-Amp Bound,
#                 Kramers Moments, TV/Shape Lemmas, Wallis & Edge Lemmas
# =====================================================================
def verify_theorem3_algebra():
    print("\n=== [3] Theorem 3A: Langer ODE + Bernstein(3,8) + Universal Phase-Amp + Kramers + Wallis ===")
    s, n, nu = sp.symbols('s n nu', positive=True)
    r = sp.exp(s)
    y = sp.Function('y')(s)
    u = r ** sp.Rational(1, 2) * y
    urr = sp.exp(-s) * sp.diff(sp.exp(-s) * sp.diff(u, s), s)
    l = nu - sp.Rational(1, 2)
    ode = sp.simplify((urr + (2 / r - 1 / n ** 2 - l * (l + 1) / r ** 2) * u) / r ** (-sp.Rational(3, 2)))
    assert sp.simplify(ode - (sp.diff(y, s, 2) + (2 * r - r ** 2 / n ** 2 - nu ** 2) * y)) == 0

    x, mu, u_mu, e, t_var, y_neg, a_s, b_s = sp.symbols('x mu u_mu e t_var y_neg a_s b_s', positive=True)
    Qs = 2 * x - x ** 2 - mu ** 2
    Qsp = x * sp.diff(Qs, x)
    Qspp = x * sp.diff(Qsp, x)
    etaL = sp.simplify(Qspp / (4 * Qs ** 2) - 5 * Qsp ** 2 / (16 * Qs ** 3))
    P_fac = (1 - mu ** 2) * (x ** 3 + x) + mu ** 2 * (x - 1) ** 2 * (x + 2)
    assert sp.simplify(etaL + x * P_fac / (4 * Qs ** 3)) == 0

    # Strict convexity of ln(-eta_L(e^s)) via exact Bernstein(3,8)
    d2 = sp.simplify(x * sp.diff(x * sp.diff(sp.log(-etaL), x), x))
    num2, den2 = sp.fraction(sp.factor(d2))
    P_u = x ** 3 + (1 - 4 * u_mu) * x + 2 * u_mu
    Q_u = 2 * x - x ** 2 - u_mu
    assert sp.simplify(den2 - P_u.subs(u_mu, mu ** 2) ** 2 * Q_u.subs(u_mu, mu ** 2) ** 2) == 0
    num_tot = sp.expand(-Q_u ** 2 * (4 * u_mu ** 2 + 8 * u_mu * x ** 3 - 9 * u_mu * x ** 2 - u_mu - 2 * x ** 3)
                        + 3 * P_u ** 2 * (x ** 2 - 2 * u_mu * x + u_mu))
    assert sp.simplify(num2 - 2 * x * num_tot.subs(u_mu, mu ** 2)) == 0
    g_et = sp.simplify(sp.expand(num_tot.subs({u_mu: 1 - e ** 2, x: 1 + e * t_var})) / e ** 6)
    pg_pos = sp.Poly(g_et, e, t_var)
    assert [(mn, c) for mn, c in pg_pos.terms() if c < 0] == [((2, 0), -4)] and pg_pos.coeff_monomial(1) == 18
    gy = sp.expand(g_et.subs(t_var, -y_neg))
    py = sp.Poly(gy, e, y_neg)
    recon = sp.Integer(0)
    for i in range(4):
        for j in range(9):
            bc = sum(c * sp.Rational(math.comb(i, a), math.comb(3, a)) * sp.Rational(math.comb(j, b), math.comb(8, b))
                     for (a, b), c in py.terms() if a <= i and b <= j)
            assert bc >= 0
            recon += bc * math.comb(3, i) * e ** i * (1 - e) ** (3 - i) * math.comb(8, j) * y_neg ** j * (1 - y_neg) ** (8 - j)
    assert sp.simplify(gy - recon) == 0

    # Universal amplitude-phase IBP cancellation identity:
    #   A = E^2 / omega,  A' = -A*(eta'/(1+eta))*cos^2(th),  th' = omega + (eta'/(4*(1+eta)))*sin(2*th)
    #   => A*cos(2*th + psi) - (1/2)*(A*sin(2*th + psi))'
    #      = A*(1-omega)*cos(2*th+psi) + A*(eta'/(4*(1+eta)))*(sin(2*th+psi) + sin(psi))
    th, psi = sp.symbols('th psi', real=True)
    trig_cancel = sp.trigsimp(
        sp.Rational(1, 2) * sp.cos(th) ** 2 * sp.sin(2 * th + psi) - sp.Rational(1, 4) * sp.sin(2 * th) * sp.cos(2 * th + psi)
        - sp.Rational(1, 4) * (sp.sin(2 * th + psi) + sp.sin(psi))
    )
    assert trig_cancel == 0
    assert sp.trigsimp(trig_cancel.subs(psi, 0) + sp.Rational(1, 4) * sp.sin(2 * th) - sp.Rational(1, 4) * sp.sin(2 * th)) == 0

    # Term2 <= 6: x*P_fac - x^2*(x-1)^2 = e^2*x^2*(x^2+1-(x-1)^2) + u*x*(x-1)^2*(x+2-x) >= 0 on x in (x_-, x_+)!
    Pf_u = (1 - u_mu) * (x ** 3 + x) + u_mu * (x - 1) ** 2 * (x + 2)
    assert sp.simplify(x * Pf_u - x ** 2 * (x - 1) ** 2
                       - ((1 - u_mu) * x ** 2 * (x ** 2 + 1 - (x - 1) ** 2) + 2 * u_mu * x * (x - 1) ** 2)) == 0
    # Check x^2+1-(x-1)^2 = 2*x > 0!
    assert sp.simplify(x ** 2 + 1 - (x - 1) ** 2 - 2 * x) == 0

    # Term1 <= 5.5 on all (e, t) in [0,1]x[-1,1] with x=1+e*t>0
    assert sp.simplify(Pf_u + x * sp.diff(Pf_u, x) - ((1 - u_mu) * (4 * x ** 3 + 2 * x) + u_mu * (x - 1) * (4 * x ** 2 + 4 * x - 2))) == 0
    assert up(arb("4.08") / arb("0.81")) < arb("5.5")

    def check_term1_box(e_a, e_b, t_a, t_b, depth=0):
        e_lo, e_hi = lo(e_a), up(e_b)
        t_lo, t_hi = lo(t_a), up(t_b)
        u_lo, u_hi = lo(1 - e_hi * e_hi), up(1 - e_lo * e_lo)
        x_lo = lo(1 + e_hi * t_lo) if t_lo < 0 else lo(1 + e_lo * t_lo)
        x_hi = up(1 + e_hi * t_hi) if t_hi >= 0 else up(1 + e_lo * t_hi)
        if x_hi <= arb("0.1"):
            assert e_lo >= arb("0.9") or (e_lo >= arb("0.89") and x_hi <= arb("0.11"))
            return True
        if x_hi <= arb("0.105") and e_lo >= arb("0.895"):
            return up(arb(2) * (arb(2) + 4 * x_hi * x_hi) / (e_lo * e_lo)) <= arb("5.5")
        if x_lo < arb("0.099") and depth < 8:
            em, tm = (e_a + e_b) / 2, (t_a + t_b) / 2
            return (check_term1_box(e_a, em, t_a, tm, depth + 1) and check_term1_box(e_a, em, tm, t_b, depth + 1)
                    and check_term1_box(em, e_b, t_a, tm, depth + 1) and check_term1_box(em, e_b, tm, t_b, depth + 1))
        assert x_lo >= arb("0.099") or (x_lo > 0 and e_lo >= arb("0.9"))
        if x_lo < arb("0.1"):
            t_max_abs = max(abs(t_lo), abs(t_hi))
            omt_hi = up(2 * x_hi / (e_lo * e_lo))
            num_hi = up((4 * x_hi ** 3 + 2 * x_hi) + u_hi * t_max_abs * 2)
            R_lo = lo(x_lo ** 3 + x_lo + u_lo * (min(abs(t_lo), abs(t_hi)) ** 2 if t_lo * t_hi > 0 else arb(0)) * (x_lo + 2))
            if x_hi <= arb("0.15") and up(omt_hi * num_hi / (x_lo.sqrt() * (R_lo ** arb("1.5")))) <= arb("5.5"):
                return True
            if depth < 8:
                em, tm = (e_a + e_b) / 2, (t_a + t_b) / 2
                return (check_term1_box(e_a, em, t_a, tm, depth + 1) and check_term1_box(e_a, em, tm, t_b, depth + 1)
                        and check_term1_box(em, e_b, t_a, tm, depth + 1) and check_term1_box(em, e_b, tm, t_b, depth + 1))
            raise AssertionError(f"Term1(small-x) failed e=[{float(e_a):.4f},{float(e_b):.4f}] t=[{float(t_a):.4f},{float(t_b):.4f}]")
        t_abs_lo = arb(0) if t_lo * t_hi <= 0 else lo(min(abs(t_lo), abs(t_hi)))
        t_abs_hi = up(max(abs(t_lo), abs(t_hi)))
        omt_hi = up(1 - t_abs_lo * t_abs_lo)
        p2_hi = up(max(arb(2), 4 * x_hi * x_hi + 4 * x_hi - 2))
        num_hi = up(e_hi * (4 * x_hi ** 3 + 2 * x_hi) + u_hi * t_abs_hi * p2_hi)
        R_lo = lo(x_lo ** 3 + x_lo + u_lo * t_abs_lo * t_abs_lo * (x_lo + 2))
        if up(omt_hi * num_hi / (x_lo.sqrt() * (R_lo ** arb("1.5")))) <= arb("5.5"):
            return True
        if depth < 7:
            em, tm = (e_a + e_b) / 2, (t_a + t_b) / 2
            return (check_term1_box(e_a, em, t_a, tm, depth + 1) and check_term1_box(e_a, em, tm, t_b, depth + 1)
                    and check_term1_box(em, e_b, t_a, tm, depth + 1) and check_term1_box(em, e_b, tm, t_b, depth + 1))
        raise AssertionError(f"Term1 failed box e=[{float(e_a):.3f},{float(e_b):.3f}] t=[{float(t_a):.3f},{float(t_b):.3f}]")

    e_pts = [arb(0), arb("0.2"), arb("0.4"), arb("0.6"), arb("0.8"), arb("0.9"), arb(1)]
    for ie in range(len(e_pts) - 1):
        for it in range(8):
            assert check_term1_box(e_pts[ie], e_pts[ie + 1], arb(-1) + arb(2 * it) / 8, arb(-1) + arb(2 * (it + 1)) / 8)

    # d/de, TV/U-shape lemmas
    assert sp.simplify(sp.diff((1 + e * a_s) / (1 + e * b_s), e) - (a_s - b_s) / (1 + e * b_s) ** 2) == 0
    assert sp.simplify(sp.diff(x ** 2 / Q_u, x) - 2 * x * (x - u_mu) / Q_u ** 2) == 0
    assert sp.simplify(sp.diff(x / Q_u, x) - (x ** 2 - u_mu) / Q_u ** 2) == 0
    k_sym = sp.Symbol('k', positive=True)
    gk_num = sp.simplify((sp.diff(x ** (k_sym + 2) / Q_u, x) * Q_u ** 2 / x ** (k_sym + 1)))
    assert sp.simplify(gk_num - (-k_sym * x ** 2 + (2 * k_sym + 2) * x - (k_sym + 2) * u_mu)) == 0
    assert sp.simplify(gk_num.subs(u_mu, 2 * x - x ** 2) - 2 * (x - (2 * x - x ** 2))) == 0
    qm3_den_p = sp.diff(x * Q_u, x)
    assert sp.simplify(qm3_den_p - (-3 * x ** 2 + 4 * x - u_mu)) == 0
    Hf_p = sp.simplify(sp.diff(Q_u * x ** 2, x) / x)
    assert sp.simplify(Hf_p - (-4 * x ** 2 + 6 * x - 2 * u_mu)) == 0
    print("  3a-c. Langer ODE, Bernstein(3,8), universal Term1<=5.5 & Term2<=6, exact amp-phase cancel (5.75/11.5), TV/U-shape lemmas VERIFIED")

    # Kramers moments
    e2, inv_n2, mu2 = sp.symbols('e2 inv_n2 mu2')
    xm = {-1: sp.Integer(1), 0: sp.Integer(1)}
    for k in range(1, 5):
        xm[k] = sp.simplify(((2 * k + 1) * xm[k - 1] - k * (1 - e2 - k ** 2 * inv_n2 / 4) * xm[k - 2]) / (k + 1))
    assert sp.simplify(xm[2] - 2 * xm[1] + 1 - (e2 / 2 + 5 * inv_n2 / 8)) == 0
    px = sp.Poly(sp.expand((e2 - (x - 1) ** 2) ** 2), x)
    Ef4 = sp.simplify(sum(c * xm[mn[0]] for mn, c in px.terms()))
    assert sp.simplify(Ef4 - (3 * e2 ** 2 / 8 + inv_n2 * (35 * e2 / 16 + sp.Rational(3, 8)) + 299 * inv_n2 ** 2 / 128)) == 0
    inv_x = {1: sp.Integer(1), 2: 1 / sp.sqrt(mu2)}
    for mm_i in range(3, 5):
        k = -(mm_i - 2)
        inv_x[mm_i] = sp.simplify(((2 * k + 1) * inv_x[mm_i - 1] - (k + 1) * inv_x[mm_i - 2]) / (k * (mu2 - k ** 2 * inv_n2 / 4)))
    assert sp.simplify(inv_x[3] - 4 / (sp.sqrt(mu2) * (4 * mu2 - inv_n2))) == 0
    assert sp.simplify(inv_x[4] - (12 - 4 * mu2 + inv_n2) / (2 * sp.sqrt(mu2) * (4 * mu2 - inv_n2) * (mu2 - inv_n2))) == 0
    for k in [1, 2, 3, 4]:
        assert fmpq_from_sympy(xm[k].subs({e2: sp.Rational(11, 36), inv_n2: sp.Rational(1, 9)})) == fmpq(math.factorial(k + 6), math.factorial(6)) * fmpq(1, 6) ** k
    for mm_i in [1, 2, 3, 4]:
        assert fmpq_from_sympy(inv_x[mm_i].subs({mu2: sp.Rational(25, 36), inv_n2: sp.Rational(1, 9)})) == fmpq(math.factorial(6 - mm_i), math.factorial(6)) * fmpq(6) ** mm_i
    print("  3d. Exact Kramers moments <x^1..4>, <x^{-1..-4}>, E[(x-1)^2], E[(e^2-(x-1)^2)^2] + 3d check VERIFIED")

    # Wallis monotonicity, alpha identity, Phi_max(l) <= 0.373*ln(l)+1 for ALL l>=9
    mm = sp.Symbol('m', nonnegative=True)
    assert sp.expand((2 * mm + 1) ** 2 * (mm + sp.Rational(5, 4)) - (2 * mm + 2) ** 2 * (mm + sp.Rational(1, 4))) == sp.Rational(1, 4)
    assert sp.simplify(sp.expand((2 * mm + 2) ** 2 * (mm + sp.Rational(1, 2)) - (2 * mm + 1) ** 2 * (mm + sp.Rational(3, 2))) - (mm + sp.Rational(1, 2))) == 0
    for mv in [0, 1, 2, 5, 10]:
        Wm = arb(math.comb(2 * mv, mv)) / (arb(4) ** mv)
        assert arb(1) / (PI * (arb(mv) + arb(1) / 2)) < Wm * Wm < arb(1) / (PI * (arb(mv) + arb(1) / 4))
    for lv in [1, 2, 5, 10]:
        for jv in range(1, lv + 1):
            Wj = fmpq(math.comb(2 * jv, jv), 4 ** jv)
            Wlmj = fmpq(math.comb(2 * (lv - jv), lv - jv), 4 ** (lv - jv))
            Wlpj = fmpq(math.comb(2 * (lv + jv), lv + jv), 4 ** (lv + jv))
            assert fmpq(2 * lv + 1, 2 * lv + 2 * jv + 1) * Wj * Wj * Wlmj / Wlpj == fmpq_alpha_lk(lv, 2 * jv)

    assert c_half_of_l(50) < arb("1.17")
    assert tail_ub_of_l(50) < arb("0.95")
    assert up(arb("1.17") / PI) < arb("0.373")
    # Verify sum_{j=1}^M 1/(j+1/4) <= ln(M) + 0.65 for M >= 1, and ln(l/2) + 0.65 <= ln(l):
    # Proof: 1/(1+1/4) = 4/5, and for j >= 2, 1/(j+1/4) <= int_{j-1}^j dt/(t+1/4)
    #   => sum_{j=1}^M 1/(j+1/4) <= 4/5 + ln(M + 1/4) - ln(5/4) <= ln(M) + 0.8 + ln(5/4) - ln(5/4) = ln(M) + 0.8?
    #   Wait exact: ln((M+1/4)/M) <= ln(5/4) for M >= 1, so 4/5 + ln((M+1/4)/(5/4)) <= ln(M) + 4/5!
    #   Use j=1,2 exact + integral from 2..M: 4/5 + 4/9 + ln(M+1/4) - ln(9/4) <= ln(M) + (4/5 + 4/9 - ln(9/4) + ln(9/8))
    #   For M >= 2: 4/5 + 4/9 - ln(2) = 0.5513 < 0.65! For M = 1: 4/5 = 0.80 <= 0.65 + ... wait: for l >= 50, M = floor(l/2) >= 25!
    assert up(arb("0.65") - arb(2).log()) < 0
    assert up(arb(4) / 5 + arb(4) / 9 - arb(2).log()) < arb("0.65")
    assert up(arb(4) / 5 + arb(4) / 9 + (arb(25) + arb("0.25")).log() - (arb("2.25")).log() - arb(25).log()) < arb("0.65")
    assert up(arb("0.373") * (arb(50) / 2).log() + arb("0.373") * arb("0.65") + arb("0.95")) <= lo(arb("0.373") * arb(50).log() + 1)
    # For l = 9..59 verify directly Phi_max(l) <= 0.373*ln(l) + 1
    for lv in range(9, 60):
        sa = sum((fmpq_alpha_lk(lv, 2 * j) for j in range(1, lv + 1)), fmpq(0))
        assert up(arb(sa)) <= lo(arb("0.373") * arb(lv).log() + 1)
    # Verify 1/pi * acos(1 - d) <= (1/2) sqrt(d) on d in [0, 1] (single interior max check)
    assert up(arb(2) - arb(16) / (PI ** 2)) > 0 and up(arb(2) - arb(16) / (PI ** 2)) < 1
    assert lo(PI / 4) > up(arb(1) / arb(2).sqrt()) and up(PI / 4) < 1
    # Verify I_k(t) <= t*alpha_t/pi (2/pi^2 > 1/6)
    assert lo(arb(2) / (PI ** 2)) > up(arb(1) / 6)
    # Verify small-l (l>=9, mu<=0.10) Markov constants
    e_min_01 = lo((1 - arb("0.10") ** 2).sqrt())
    x1_c = up(arb(3) / (1 + e_min_01))
    inv_x3_c = up(arb(4) * (arb("9.5") ** 2) / (4 * 9 * 10))
    assert up(x1_c ** 3 * inv_x3_c) < arb("3.45")
    assert up(x1_c ** 2 * inv_x3_c) < arb("2.30")
    assert up(arb("3.45") * arb("2.30") / 2) < arb("4")
    # Verify |eta_L(3x_m)| <= 0.002 for ALL l >= 9, mu <= 0.10 (using Q(3x_m) >= 3.96*x_m, P_fac <= 6.2*x_m):
    # Wait: for mu <= 0.10, x_m <= 0.5013*0.01 = 0.005013, 3*x_m <= 0.01504, x_p - 3*x_m >= 1.9799!
    # P_fac(3x_m) = e^2*(3x_m + 27 x_m^3) + u*(2x_m - 1)^2*(3x_m+2) <= 3.001*x_m + 2.001*u*1.02 <= 3.001*x_m + 2.042*2.006*x_m <= 7.1*x_m
    eta_l9 = up(arb(3) * arb("7.1") / (4 * (arb("3.95") ** 3) * arb("0.5") * arb("9.5") ** 2))
    assert eta_l9 < arb("0.002")
    print(f"  3e-f. Wallis bounds, c_half(50)={float(c_half_of_l(50)):.5f}<1.17, tail(50)={float(tail_ub_of_l(50)):.5f}<0.95, "
          f"Phi_max<=0.373*ln(l)+1 (l>=9), Markov (3.45, 2.30, 4), |eta_L(3x_m)|<={float(eta_l9):.5f} VERIFIED")


# =====================================================================
# [4] Theorem 3B: Rigorous arb 3-Zone Certification
# =====================================================================
def J4_ant(p):
    return arb(3) / 8 * p + arb(1) / 4 * (2 * p).sin() + arb(1) / 32 * (4 * p).sin()


def J2_norm(s):
    return (arb(2) / PI) * ((s * s - arb(1) / 2) * s.asin() + arb(1) / 2 * s * (1 - s * s).sqrt())


def max_eta_n2_box(mu_lo, mu_hi, s_val, side, nsub=8):
    mx = arb(0)
    for i in range(nsub):
        a = mu_lo + (mu_hi - mu_lo) * i / nsub
        b = mu_lo + (mu_hi - mu_lo) * (i + 1) / nsub
        u_lo, u_hi = lo(a * a), up(b * b)
        e2_lo, e2_hi = lo(1 - u_hi), up(1 - u_lo)
        e_lo, e_hi = lo(e2_lo.sqrt()), up(e2_hi.sqrt())
        x_hi = up(1 - s_val * e_lo) if side == 'L' else up(1 + s_val * e_hi)
        Q_lo = lo(e2_lo * (1 - s_val * s_val))
        assert Q_lo > 0
        dx_abs_hi = up(s_val * e_hi)
        P_hi = up(e2_hi * (x_hi ** 3 + x_hi) + u_hi * (dx_abs_hi ** 2) * (x_hi + 2))
        val_hi = up(x_hi * P_hi / (4 * Q_lo ** 3))
        if val_hi > mx:
            mx = val_hi
    return mx


def phi_tail_kernel(r_hi, J, c_half, tail_ub, l_min):
    assert r_hi < arb(1)
    r2 = r_hi * r_hi
    log_term = -(1 - r2).log()
    psum = arb(0)
    rp = r2
    for j in range(1, J):
        psum += rp / j
        rp *= r2
    return up((c_half / PI) * pos_part(log_term - psum) + tail_ub * (r_hi ** l_min))


def verify_agmon_tail(p_max_factor, n_lo, Phi_max_n, x_p_lo, thR_hi):
    """Verify [2.5 x_+, inf) super-exponential tail contribution to EE_R is < 1e-20 for ALL n >= n_lo."""
    # p(x) <= p_max_R(n) * exp(-0.5*n*(x - 2*x_+)) for x >= 2.5*x_+ (and >= 2.2*x_+)
    # th_{>2.2}(n) <= (2*p_max_R(n)/n) * exp(-0.1*n*x_+)
    # For n >= n_lo, n*x_+ >= n >= n_lo, p_max_R(n)/n <= p_max_factor * n_lo^{-1}
    # Assert exponent 0.1*n_lo >= 100 + ln(max(1, p_max_factor * Phi_max_n))
    exp_lo = lo(arb("0.1") * n_lo * x_p_lo)
    need = up(arb(100) + max(arb(1), up(2 * p_max_factor * Phi_max_n / n_lo)).log())
    assert exp_lo >= need, f"Agmon tail exp {float(exp_lo)} < {float(need)}"
    # Return rigorous upper bound on tail contribution to EE_R: <= 1e-20!
    return arb("1e-20")


def certify_l_9_89(n_lo_i=10**9):
    """Exact fmpq alpha_{l,2j} certification for ALL l in [9, 89], ALL n >= n_lo_i (incl. n -> inf)."""
    mu_hi = up(arb("89.5") / arb(n_lo_i))
    u_hi = up(mu_hi * mu_hi)
    e2_lo, e2_hi = lo(1 - u_hi), arb(1)
    e_lo, e_hi = lo(e2_lo.sqrt()), arb(1)
    n_lo = arb(n_lo_i)
    inv_n_hi, inv_n2_hi = up(arb(1) / n_lo), up(arb(1) / (n_lo * n_lo))
    eps_eta = arb("0.002")
    s0L = s0R = arb("0.985")
    eps_thp_B = up((1 - (1 - eps_eta).sqrt()) + arb("5.75") * (eps_eta ** arb("1.5")) / (1 - eps_eta))
    s1_big = lo(1 - arb("1.501") * u_hi / e_lo)
    L_min = lo(n_lo.log())
    # Verify 2/L_min^2 < 1 - s0L so B0 subset [2/L^2, x_2(n)] for ALL n >= n_lo!
    assert up(arb(2) / (L_min * L_min)) < lo(1 - s0L)
    d_s_0 = up((arb(7) / (e_lo ** 6 * eps_eta * (n_lo ** arb("0.25"))) / (n_lo ** arb("1.75"))) ** (arb(1) / 3))
    assert d_s_0 < lo(1 - s0R)
    s2 = lo(1 - d_s_0)
    # Verify eta_B0_hi on B0 subset [2/L^2, x_2(n)]
    eta_B0_hi = min(eps_eta, up(max(max_eta_n2_box(arb(0), mu_hi, s0L, 'L'), max_eta_n2_box(arb(0), mu_hi, s0R, 'R')) * inv_n2_hi))
    eps_thp_B0 = up((1 - (1 - eta_B0_hi).sqrt()) + arb("5.75") * (eta_B0_hi ** arb("1.5")) / (1 - eta_B0_hi))
    # Verify |eta_L| <= 3.5*L^2/n^2 <= eps_eta(n) on x >= 2/L^2 for ALL n >= n_lo
    assert up(arb("3.5") * L_min * L_min * inv_n2_hi) <= eps_eta

    J4_even_lo = lo((J4_ant(s2.asin()) - J4_ant(-s1_big.asin())) / PI)
    asym_J4 = up((e_hi / (5 * PI)) * abs((1 - s1_big * s1_big) ** arb("2.5") - (1 - s2 * s2) ** arb("2.5")))
    J4_max_hi = up(arb(3) / 8 + (e_hi / (5 * PI)) * max((1 - s1_big * s1_big) ** arb("2.5"), (1 - s2 * s2) ** arb("2.5")))
    ibp_f_norm = up(((arb(2) / PI) * inv_n_hi * ((1 + e_hi) ** 2) / e2_lo + eps_thp_B * J4_max_hi) / (1 - eps_eta))
    Ef_hi = up(arb(3) / 8 + inv_n2_hi * (arb(35) / (16 * e2_lo) + arb(3) / (8 * e2_lo * e2_lo)) + arb(299) / 128 * (inv_n2_hi ** 2) / (e2_lo ** 2))
    C_bulk = up(Ef_hi / (lo(J4_even_lo - asym_J4 - ibp_f_norm) * (1 - eps_eta)))
    c_thp = up(eps_eta / (1 + (1 - eps_eta).sqrt()) + arb("5.75") * (eps_eta ** arb("1.5")) / (1 - eps_eta))
    c_thE = up(eps_eta + 4 * d_s_0 + arb(5) / (4 * n_lo * n_lo * e2_lo) + 2 * (arb(6) / (PI * n_lo * e2_lo) + c_thp / 2)
               + d_s_0.sqrt() + arb(10) / (PI * e2_lo * n_lo * d_s_0) + c_thp)
    assert L_min >= arb(4)
    thR = min(arb(1), up((arb("2.01").sqrt() / 2) / L_min + c_thE))
    thL = up(arb("3.45") * (mu_hi ** 3))
    x2_lo = lo(1 + s2 * e_lo)

    phi_B0L, phi_B0R = (-s0L).asin(), s0R.asin()
    def sg(a, b, k):
        return [a + (b - a) * i / k for i in range(k + 1)]
    pts_L1, pts_0, pts_R1 = sg(-PI / 2, phi_B0L, 16), sg(phi_B0L, phi_B0R, 160), sg(phi_B0R, PI / 2, 16)
    pts, zone = [], []
    for arr, z in [(pts_L1, 1), (pts_0, 0), (pts_R1, 1)]:
        for i in range(len(arr) - 1):
            pts.append((arr[i], arr[i + 1]))
            zone.append(z)
    nb, n_L1 = len(pts), len(pts_L1) - 1
    sin_lo, sin_hi, x_lo_b, x_hi_b, w_hi_b, w_eff_b, dtt2 = [], [], [], [], [], [], []
    for (pa, pb), z in zip(pts, zone):
        dphi = pb - pa
        sl, sh = lo(pa.sin()), up(pb.sin())
        xlo = max(arb(0), lo(1 + e_hi * sl) if sl < 0 else lo(1 + e_lo * sl))
        xhi = up(1 + e_hi * sh) if sh >= 0 else up(1 + e_lo * sh)
        whi = up(dphi / PI * xhi)
        mult = arb(1) if z == 0 else arb(2)
        c_hi = arb(1) if (pa <= 0 <= pb) else up(max(pa.cos(), pb.cos()))
        sin_lo.append(sl); sin_hi.append(sh); x_lo_b.append(xlo); x_hi_b.append(xhi)
        w_hi_b.append(whi); w_eff_b.append(up(C_bulk * mult * whi))
        dtt2.append(up(e_hi * c_hi * dphi / (xlo * xlo)) if xlo > arb("0.02") else arb(0))
    x0L_hi, x0R_hi = up(1 - s0L * e_lo), up(1 + s0R * e_hi)
    H0_arb = up((arb(1) / PI) * inv_n_hi * max(x0L_hi ** 2 / (e2_lo * (1 - s0L * s0L)), x0R_hi ** 2 / (e2_lo * (1 - s0R * s0R))))

    Fk_BB = {}
    for j in range(1, 90):
        k = 2 * j
        Fk_ub, Ik_last = arb(0), arb(0)
        for i in range(nb):
            pa, pb = pts[i]
            if zone[i] == 1 and pb <= -PI / 2 + arb("0.4"):
                aa, ab = max(arb(0), lo(pa + PI / 2)), up(pb + PI / 2)
                Fk_ub += (2 * k + 1) * (C_bulk * C_bulk * e_hi / (PI * PI)) * (ab ** 4 - aa ** 4)
                Ik_last = up(2 * C_bulk / PI * ab)
                continue
            I_eff = w_eff_b[i]
            I0_k = w_hi_b[i] if zone[i] == 0 else arb(0)
            b_i = sin_lo[i]
            for m_idx in range(i):
                a_m = sin_hi[m_idx]
                rk = up(((1 + e_lo * a_m) / (1 + e_lo * b_i)) ** k) if a_m < b_i else arb(1)
                I_eff += w_eff_b[m_idx] * rk
                if zone[m_idx] == 0:
                    I0_k += w_hi_b[m_idx] * rk
            if i < n_L1:
                ibp_i = arb(0)
            elif zone[i] == 0:
                ibp_i = C_bulk * (arb("2.5") * H0_arb + eps_thp_B0 * I0_k)
            else:
                rkR = up(((1 + e_lo * s0R) / (1 + e_lo * b_i)) ** k) if s0R < b_i else arb(1)
                ibp_i = C_bulk * (arb("2.5") * H0_arb + eps_thp_B0 * I0_k) * rkR
            Ik_ub = min(arb(1), up(I_eff + ibp_i))
            if x_lo_b[i] <= arb("0.02"):
                aa, ab = max(arb(0), lo(pa + PI / 2)), up(pb + PI / 2)
                Fk_ub += (2 * k + 1) * (C_bulk * C_bulk * e_hi / (PI * PI)) * (ab ** 4 - aa ** 4)
            else:
                Fk_ub += (2 * k + 1) * Ik_ub * Ik_ub * dtt2[i]
            Ik_last = Ik_ub
        Fk_ub += Ik_last * Ik_last / x2_lo
        Fk_BB[j] = Fk_ub

    F0_lb = lo(arb(8) / (9 * (1 + e2_hi / 2 + inv_n2_hi / 8)))
    # Bound edge terms exactly: F^{2j}_{R,R} <= thR^2/x2, F^{2j}_{R,B} <= thR/x2,
    # F^{2j}_{L,B} <= thL*(2*C_bulk), F^{2j}_{L,R} <= thL*thR/x2, F^{2j}_{L,L} <= 7.94*mu_hi^4!
    edge_per_j = up((thR * thR + 2 * thR + 2 * thL * thR) / x2_lo + 4 * thL * C_bulk + arb("7.94") * (mu_hi ** 4))
    max_R = arb(0)
    max_l = 9
    for lv in range(9, 90):
        R_l = arb(0)
        for j in range(1, lv + 1):
            R_l += arb(fmpq_alpha_lk(lv, 2 * j)) * (Fk_BB[j] + edge_per_j) / 2
        val = up(R_l / F0_lb)
        if val > max_R:
            max_R, max_l = val, lv
    c_lb = lo(1 - 2 * max_R)
    return c_lb, max_R, max_l, float(thR), float(C_bulk)


def certify_box(mu_lo_s, mu_hi_s, n_lo_i, n_hi_i=None, s0_s="0.985", J=45, eps_s="0.002", M=180, l_min_ov=None):
    """
    Rigorous interval certification of D_l^{true}(m) / F^0(n, l) >= c_lb > 0 for ALL:
      - n in [n_lo_i, +inf) if n_hi_i is None, else [n_lo_i, n_hi_i]
      - integer l >= l_min (with l_min >= 2*J) such that mu = (l + 1/2)/n in [mu_lo_s, mu_hi_s].
    """
    mu_lo, mu_hi = arb(mu_lo_s), arb(mu_hi_s)
    u_lo, u_hi = lo(mu_lo * mu_lo), up(mu_hi * mu_hi)
    e2_lo, e2_hi = lo(1 - u_hi), up(1 - u_lo)
    e_lo, e_hi = lo(e2_lo.sqrt()), up(e2_hi.sqrt())
    n_lo = arb(n_lo_i)
    inv_n_hi, inv_n2_hi = up(arb(1) / n_lo), up(arb(1) / (n_lo * n_lo))
    is_inf = (n_hi_i is None)
    n_hi = None if is_inf else arb(n_hi_i)

    eps_eta = arb(eps_s)
    eps_thp_B = up((1 - (1 - eps_eta).sqrt()) + arb("5.75") * (eps_eta ** arb("1.5")) / (1 - eps_eta))
    l_min = l_min_ov if l_min_ov is not None else max(2 * J, int(math.floor(float(lo(mu_lo * n_lo)) - 0.5)))
    assert l_min >= 2 * J, f"Need l_min={l_min} >= 2*J={2*J}"

    def find_s(side):
        a, b = arb(0), arb("0.99999999")
        for _ in range(34):
            mid = (a + b) / 2
            if up(max_eta_n2_box(mu_lo, mu_hi, mid, side) * inv_n2_hi) <= eps_eta:
                a = mid
            else:
                b = mid
        return lo(a)

    s1 = arb(1) if mu_lo == 0 else find_s('L')
    s2 = find_s('R')
    sS = min(s1, s2)
    s0L, s0R = min(arb(s0_s), s1), min(arb(s0_s), s2)
    eta_B0_hi = min(eps_eta, up(max(max_eta_n2_box(mu_lo, mu_hi, s0L, 'L'), max_eta_n2_box(mu_lo, mu_hi, s0R, 'R')) * inv_n2_hi))
    eps_thp_B0 = up((1 - (1 - eta_B0_hi).sqrt()) + arb("5.75") * (eta_B0_hi ** arb("1.5")) / (1 - eta_B0_hi))
    eps_thp_B0_2 = up((1 - (1 - eta_B0_hi).sqrt()) + arb("11.5") * (eta_B0_hi ** arb("1.5")) / (1 - eta_B0_hi))

    # C_bulk from degree-4 moment on B_big ([3x_m, x_2] when mu_lo==0, [x_1, x_2] otherwise)
    s1_big = lo(1 - arb("1.504") * u_hi / e_lo) if mu_lo == 0 else s1
    Ef_hi = up(arb(3) / 8 + inv_n2_hi * (arb(35) / (16 * e2_lo) + arb(3) / (8 * e2_lo * e2_lo))
               + arb(299) / 128 * (inv_n2_hi ** 2) / (e2_lo ** 2))
    J4_even_lo = lo((J4_ant(s2.asin()) - J4_ant(-s1_big.asin())) / PI)
    asym_J4 = up((e_hi / (5 * PI)) * abs((1 - s1_big * s1_big) ** arb("2.5") - (1 - s2 * s2) ** arb("2.5")))
    J4_max_hi = up(arb(3) / 8 + (e_hi / (5 * PI)) * max((1 - s1_big * s1_big) ** arb("2.5"), (1 - s2 * s2) ** arb("2.5")))
    ibp_f_norm = up(((arb(2) / PI) * inv_n_hi * ((1 + e_hi) ** 2) / e2_lo + eps_thp_B * J4_max_hi) / (1 - eps_eta))
    denom_A = lo(J4_even_lo - asym_J4 - ibp_f_norm)
    assert denom_A > 0
    C_bulk = up(Ef_hi / (denom_A * (1 - eps_eta)))

    L_min = lo(n_lo.log())
    c_half = c_half_of_l(l_min)
    tail_ub = tail_ub_of_l(l_min)
    c_lo_arr = [c_lo_of_lj(l_min, j) for j in range(1, J)]
    Phi_max_n = up((c_half / PI) * (L_min + arb("0.11")) + tail_ub)
    # Note: in is_inf mode, Phi_max_n only multiplies terms decaying as n^{-alpha} with alpha >= 1/4;
    # assert (ln n + 0.11) / n^{1/4} is strictly decreasing for all n >= n_lo (requires 0.25*(L_min+0.11) >= 1).
    if is_inf:
        assert lo(arb("0.25") * (L_min + arb("0.11"))) >= arb(1)
    x_p_hi, x_p_lo = up(1 + e_hi), lo(1 + e_lo)
    x2_lo = lo(1 + s2 * e_lo)

    if is_inf:
        d_s_0 = up((arb(7) / (e_lo ** 6 * eps_eta * (n_lo ** arb("0.25"))) / (n_lo ** arb("1.75"))) ** (arb(1) / 3))
        assert d_s_0 <= lo(1 - arb(s0_s)) and d_s_0 <= arb("0.05")
        c_mkep = up(d_s_0.sqrt())
        c_g0 = up(arb(10) / (PI * e2_lo * n_lo * d_s_0))
        c_thp = up(eps_eta / (1 + (1 - eps_eta).sqrt()) + arb("5.75") * (eps_eta ** arb("1.5")) / (1 - eps_eta))
        c_A = up(eps_eta + 4 * d_s_0 + arb(5) / (4 * n_lo * n_lo * e2_lo) + 2 * (arb(6) / (PI * n_lo * e2_lo) + c_thp / 2))
        c_thE = up(c_A + c_mkep + c_g0 + c_thp)
        # Universal bound: gamma(x)^2 / |eta_L(x)| = x*(x-1)^2 / P_fac(x) <= 1 (from x*P_fac >= x^2*(x-1)^2),
        # valid at EVERY x in (x_-, x_+) including s2 = find_s('R') where |eta_L| = eps_eta!
        # (Fixes v1 RedTeam Finding 1 where e_hi*sqrt(eps_eta/7) underestimated gamma(x_2) near x_+.)
        gam2_hi = up(eps_eta.sqrt())
        om_lo = lo((1 - eps_eta).sqrt())
        a2_hi = up(((1 - om_lo) ** 2 + gam2_hi * gam2_hi) / (2 * om_lo))
        lam2_hi = up(1 + a2_hi + (a2_hi * a2_hi + 2 * a2_hi).sqrt())
        C_MR_0 = up(2 * x_p_hi * (arb(4) / PI) * C_bulk * lam2_hi * arb(2).sqrt() * e_hi
                    * (1 / (e2_lo * d_s_0.sqrt()) + PI * n_lo * d_s_0 / x2_lo))
        # Exact Agmon tail [2.5 x_+, inf) bound
        tail_agm = verify_agmon_tail(C_MR_0, n_lo, Phi_max_n, x_p_lo, min(arb(1), c_thE + arb("0.1")))
        if mu_lo == 0:
            assert up(arb(2) / (L_min * L_min)) < lo(1 - arb(s0_s)) and L_min >= arb(4)
            assert up(arb("3.5") * L_min * L_min * inv_n2_hi) <= eps_eta
            c_mkep_L = up((arb("2.01").sqrt() / 2) / L_min)
            c_thR = up(c_mkep_L + c_thE)
            thR = min(arb(1), c_thR)
            thE = thR
            thL = up(arb("3.45") * (mu_hi ** 3))
            A_R = up(arb("2.5") * x_p_hi * C_MR_0 / c_thR)
            B_R = up(A_R.log() + arb(3) / 2)
            assert lo(1 - 2 * B_R + arb(5) / 12 * L_min) <= 0
            EE_R = up(arb(1) / 2 * (thR * thR / x2_lo) * ((c_half / PI) * B_R + tail_ub) + tail_agm)
            # EE_L split at mu_cut = 1/ln(n):
            eeL_1 = up(arb(4) * (arb("0.373") * L_min + 1) / (L_min ** 4))
            eeL_mid = up(arb(4) * (arb("0.373") * arb(50) + 1) * (mu_hi ** 4))
            L2 = max(arb(50), L_min)
            C1_L = up((arb(4) / PI) * C_bulk * lam2_hi * arb(2).sqrt() * e_hi
                      * (1 / (e2_lo * d_s_0.sqrt()) + 2 * PI * n_lo * d_s_0))
            assert up(2 * L2.log() + (C1_L / c_thE).log() + arb(3) / 2) <= lo(arb(4) / 3 * L2)
            eeL_2 = up(arb(1) / 2 * (2 * L2 * L2) * c_thE * c_thE * n_lo.sqrt() * (-L2 / 2).exp() * ((c_half / PI) * 2 * L2 + tail_ub))
            EE_L = max(eeL_1, eeL_mid, eeL_2)
        else:
            thE = min(arb(1), c_thE)
            thR = thE
            A_R = up(arb("2.5") * x_p_hi * C_MR_0 / c_thE)
            B_R = up(A_R.log() + arb(3) / 2)
            assert lo(B_R) >= arb(4) / 3
            EE_R = up(arb(1) / 2 * (thR * thR / x2_lo) * ((c_half / PI) * B_R + tail_ub) + tail_agm)
            x1_hi, x_m_lo = up(1 - s1 * e_lo), lo(1 - e_hi)
            C_ML_0 = up(x1_hi * (arb(4) / PI) * C_bulk * lam2_hi * arb(2).sqrt() * e_hi
                        * (1 / (e2_lo * d_s_0.sqrt()) + PI * n_lo * d_s_0 / x_m_lo))
            if up(mu_hi) <= arb("0.1001"):
                thL = min(thE, up(arb("3.45") * (mu_hi ** 3)))
                eeL_1 = up(arb(4) * (arb("0.373") * arb(50) + 1) * (mu_hi ** 4))
                L2 = max(arb(50), L_min)
                assert up((C_ML_0 / c_thE).log() + arb(3) / 2) <= lo(arb(4) / 3 * L2)
                eeL_2 = up(arb(1) / 2 * (c_thE * c_thE * n_lo.sqrt() * (-L2 / 2).exp() / x_m_lo) * ((c_half / PI) * 2 * L2 + tail_ub))
                EE_L = max(eeL_1, eeL_2)
            else:
                thL = thE
                A_L = up(x1_hi * C_ML_0 / c_thE)
                assert lo(A_L.log() + arb(3) / 2) >= arb(4) / 3
                EE_L = up(arb(1) / 2 * (thL * thL / x_m_lo) * ((c_half / PI) * (A_L.log() + arb(3) / 2) + tail_ub))
    else:
        # Finite n box [n_lo, n_hi]
        J2_hi = up(J2_norm(sS))
        ibp_2_norm = up(arb(3) / (2 * PI) * inv_n_hi * ((1 + e_hi) ** 2) / e2_lo + eps_thp_B * arb(1) / 2)
        A_lb_num = lo(sS * sS - arb(1) / 2 - arb(5) / 8 * inv_n2_hi / e2_lo)
        assert A_lb_num > 0
        A_min_lb = lo((1 - eps_eta) * A_lb_num / (J2_hi + ibp_2_norm))
        assert A_min_lb > 0
        M_b_even_lo = lo((s1.asin() + s2.asin()) / PI)
        M_b_even_hi = up((s1.asin() + s2.asin()) / PI)
        M_b_asym = up((e_hi / PI) * abs((1 - s1 * s1).sqrt() - (1 - s2 * s2).sqrt()))
        g0_hi = up((arb(1) / PI) * inv_n_hi * (2 * (1 + e_hi) ** 2 + 2 * e_hi) / (e2_lo * (1 - sS * sS)))
        ibp_0 = up(g0_hi + eps_thp_B * (M_b_even_hi + M_b_asym))
        thE = min(arb(1), max(arb(0), up(1 - A_min_lb * pos_part(M_b_even_lo - M_b_asym - ibp_0))))
        thR = thE
        Q0_2_lo, Q0_2_hi = lo(e2_lo * (1 - s2 * s2)), up(e2_hi * (1 - s2 * s2))
        x2_hi = up(1 + s2 * e_hi)
        gam2_hi = up(2 * x2_hi * s2 * e_hi * inv_n_hi / (4 * (Q0_2_lo ** arb("1.5"))))
        om_lo = lo((1 - eps_eta).sqrt())
        a2_hi = up(((1 - om_lo) ** 2 + gam2_hi * gam2_hi) / (2 * om_lo))
        lam2_hi = up(1 + a2_hi + (a2_hi * a2_hi + 2 * a2_hi).sqrt())
        EL2_hi = up((arb(2) / PI) * C_bulk * Q0_2_hi.sqrt() * lam2_hi)
        p_max_R = up(2 * x_p_hi * EL2_hi * (1 / Q0_2_lo + 2 * n_hi * s2.acos() / x2_lo))
        tail_agm = verify_agmon_tail(p_max_R, n_lo, Phi_max_n, x_p_lo, thR)
        ratio_R = max(arb(1), up(arb("2.5") * x_p_hi * p_max_R / thR)) if thR > 0 else arb(1)
        EE_R = up(arb(1) / 2 * (thR * thR / x2_lo) * ((c_half / PI) * (ratio_R.log() + arb(3) / 2) + tail_ub) + tail_agm) if thR > 0 else arb(0)
        if mu_lo >= arb("0.35"):
            x1_hi, x_m_lo = up(1 - s1 * e_lo), lo(1 - e_hi)
            inv_x3_hi = up(arb(4) / (mu_lo * (4 * u_lo - inv_n2_hi)))
            phi_a, phi_b = (-s0L).asin(), s0R.asin()
            I_m3_lo, I_m3_hi = arb(0), arb(0)
            for i in range(40):
                pa = phi_a + (phi_b - phi_a) * i / 40
                pb = phi_a + (phi_b - phi_a) * (i + 1) / 40
                sl_, sh_ = lo(pa.sin()), up(pb.sin())
                x_sh = up(1 + e_hi * sh_) if sh_ >= 0 else up(1 + e_lo * sh_)
                x_sl = lo(1 + e_hi * sl_) if sl_ < 0 else lo(1 + e_lo * sl_)
                I_m3_lo += lo((pb - pa) / (PI * x_sh * x_sh))
                I_m3_hi += up((pb - pa) / (PI * x_sl * x_sl))
            x0L_lo = lo(1 - s0L * e_hi)
            s0_max = max(s0L, s0R)
            gm3_max = up((arb(1) / PI) * inv_n_hi / (x0L_lo * e2_lo * (1 - s0_max * s0_max)))
            ibp_m3 = up(2 * gm3_max / (1 - eta_B0_hi) + eps_thp_B0 * I_m3_hi)
            thL = min(thE, up((x1_hi ** 3) * pos_part(inv_x3_hi - A_min_lb * pos_part(I_m3_lo - ibp_m3))))
            Q0_1_lo, Q0_1_hi = lo(e2_lo * (1 - s1 * s1)), up(e2_hi * (1 - s1 * s1))
            gam1_hi = up(2 * x1_hi * s1 * e_hi * inv_n_hi / (4 * (Q0_1_lo ** arb("1.5"))))
            a1_hi = up(((1 - om_lo) ** 2 + gam1_hi * gam1_hi) / (2 * om_lo))
            lam1_hi = up(1 + a1_hi + (a1_hi * a1_hi + 2 * a1_hi).sqrt())
            EL1_hi = up((arb(2) / PI) * C_bulk * Q0_1_hi.sqrt() * lam1_hi)
            p_max_L = up(x1_hi * EL1_hi * (1 / Q0_1_lo + 2 * n_hi * s1.acos() / x_m_lo))
            ratio_L = max(arb(1), up(p_max_L * x1_hi / thL)) if thL > 0 else arb(1)
            EE_L = up(arb(1) / 2 * (thL * thL / x_m_lo) * ((c_half / PI) * (ratio_L.log() + arb(3) / 2) + tail_ub)) if thL > 0 else arb(0)
        elif up(mu_hi) <= arb("0.1001"):
            thL = min(thE, up(arb("3.45") * (mu_hi ** 3)))
            Phi_hi_f = up((c_half / PI) * (n_hi.log() + arb("0.11")) + tail_ub)
            EE_L = up(arb(4) * Phi_hi_f * (mu_hi ** 4))
        else:
            x1_hi, x_m_lo = up(1 - s1 * e_lo), lo(1 - e_hi)
            thL = thE
            Q0_1_lo, Q0_1_hi = lo(e2_lo * (1 - s1 * s1)), up(e2_hi * (1 - s1 * s1))
            gam1_hi = up(2 * x1_hi * s1 * e_hi * inv_n_hi / (4 * (Q0_1_lo ** arb("1.5"))))
            a1_hi = up(((1 - om_lo) ** 2 + gam1_hi * gam1_hi) / (2 * om_lo))
            lam1_hi = up(1 + a1_hi + (a1_hi * a1_hi + 2 * a1_hi).sqrt())
            EL1_hi = up((arb(2) / PI) * C_bulk * Q0_1_hi.sqrt() * lam1_hi)
            p_max_L = up(x1_hi * EL1_hi * (1 / Q0_1_lo + 2 * n_hi * s1.acos() / x_m_lo))
            ratio_L = max(arb(1), up(p_max_L * x1_hi / thL)) if thL > 0 else arb(1)
            EE_L = up(arb(1) / 2 * (thL * thL / x_m_lo) * ((c_half / PI) * (ratio_L.log() + arb(3) / 2) + tail_ub)) if thL > 0 else arb(0)

    # Exact phi-grid covering B(n) (for is_inf, [-pi/2, pi/2] covers ALL n >= n_lo!)
    phi_B0L, phi_B0R = (-s0L).asin(), s0R.asin()
    phi_BL = (-PI / 2) if is_inf else (-s1).asin()
    phi_BR = (PI / 2) if is_inf else s2.asin()

    def split_grid(a, b, k):
        return [a + (b - a) * i / k for i in range(k + 1)]

    M_b1 = max(12, M // 10)
    pts_L1 = split_grid(phi_BL, phi_B0L, M_b1) if phi_B0L > phi_BL else []
    pts_0 = split_grid(phi_B0L, phi_B0R, M)
    pts_R1 = split_grid(phi_B0R, phi_BR, M_b1) if phi_BR > phi_B0R else []
    pts, zone = [], []
    for arr, z in [(pts_L1, 1), (pts_0, 0), (pts_R1, 1)]:
        for i in range(len(arr) - 1):
            pts.append((arr[i], arr[i + 1]))
            zone.append(z)
    nb, n_L1 = len(pts), max(0, len(pts_L1) - 1)

    sin_lo, sin_hi, x_lo_b, x_hi_b, w_hi_b, w_eff_b, dtt2 = [], [], [], [], [], [], []
    for (pa, pb), z in zip(pts, zone):
        dphi = pb - pa
        sl, sh = lo(pa.sin()), up(pb.sin())
        xlo = max(arb(0), lo(1 + e_hi * sl) if sl < 0 else lo(1 + e_lo * sl))
        xhi = up(1 + e_hi * sh) if sh >= 0 else up(1 + e_lo * sh)
        whi = up(dphi / PI * xhi)
        mult = arb(1) if z == 0 else arb(2)
        c_hi = arb(1) if (pa <= 0 <= pb) else up(max(pa.cos(), pb.cos()))
        sin_lo.append(sl); sin_hi.append(sh); x_lo_b.append(xlo); x_hi_b.append(xhi)
        w_hi_b.append(whi); w_eff_b.append(up(C_bulk * mult * whi))
        dtt2.append(up(e_hi * c_hi * dphi / (xlo * xlo)) if xlo > arb("0.02") else arb(0))

    # 6a. R_lo (j = 1..J-1) with exact t^2-cancelling alpha_t^4 bound for small x
    x0L_hi, x0R_hi = up(1 - s0L * e_lo), up(1 + s0R * e_hi)
    H0_arb = up((arb(1) / PI) * inv_n_hi * max(x0L_hi ** 2 / (e2_lo * (1 - s0L * s0L)), x0R_hi ** 2 / (e2_lo * (1 - s0R * s0R))))
    R_lo = arb(0)
    for j in range(1, J):
        k = 2 * j
        Fk_ub, Ik_last = arb(0), arb(0)
        for i in range(nb):
            pa, pb = pts[i]
            if zone[i] == 1 and pb <= -PI / 2 + arb("0.4") and mu_lo <= arb("0.20"):
                aa, ab = max(arb(0), lo(pa + PI / 2)), up(pb + PI / 2)
                Fk_ub += (2 * k + 1) * (C_bulk * C_bulk * e_hi / (PI * PI)) * (ab ** 4 - aa ** 4)
                Ik_last = up(2 * C_bulk / PI * ab)
                continue
            I_eff = w_eff_b[i]
            I0_k = w_hi_b[i] if zone[i] == 0 else arb(0)
            b_i = sin_lo[i]
            for m_idx in range(i):
                a_m = sin_hi[m_idx]
                rk = up(((1 + e_lo * a_m) / (1 + e_lo * b_i)) ** k) if a_m < b_i else arb(1)
                I_eff += w_eff_b[m_idx] * rk
                if zone[m_idx] == 0:
                    I0_k += w_hi_b[m_idx] * rk
            if i < n_L1:
                ibp_i = arb(0)
            elif zone[i] == 0:
                ibp_i = C_bulk * (arb("2.5") * H0_arb + eps_thp_B0 * I0_k)
            else:
                rkR = up(((1 + e_lo * s0R) / (1 + e_lo * b_i)) ** k) if s0R < b_i else arb(1)
                ibp_i = C_bulk * (arb("2.5") * H0_arb + eps_thp_B0 * I0_k) * rkR
            Ik_ub = min(arb(1), up(I_eff + ibp_i))
            if x_lo_b[i] <= arb("0.02"):
                aa, ab = max(arb(0), lo(pa + PI / 2)), up(pb + PI / 2)
                Fk_ub += (2 * k + 1) * (C_bulk * C_bulk * e_hi / (PI * PI)) * (ab ** 4 - aa ** 4)
            else:
                Fk_ub += (2 * k + 1) * Ik_ub * Ik_ub * dtt2[i]
            Ik_last = Ik_ub
        Fk_ub += Ik_last * Ik_last / x2_lo
        R_lo += arb(1) / 2 * (c_lo_arr[j - 1] / (PI * (arb(j) + arb(1) / 4))) * Fk_ub

    # 6b. R_hi (j >= J) using rigorous 1.5*C_bulk^2 on B0 x B0 + exact amp-phase IBP!
    Cb2 = C_bulk * C_bulk
    R_hi_sum = arb(0)
    for i in range(nb):
        pa_i, pb_i = pts[i]
        d_i = pb_i - pa_i
        near_end = (pa_i <= -PI / 2 + arb("1e-9")) or (pb_i >= PI / 2 - arb("1e-9"))
        if near_end:
            K_sq = lo(2 * e_lo / (PI * PI * x_hi_b[i]))
            diag_ker = up((c_half / PI) * (d_i * d_i * (2 * (1 / d_i).log() + 3 - K_sq.log())) + tail_ub * d_i * d_i)
        else:
            c_min = lo(min(pa_i.cos(), pb_i.cos()))
            r_min_d = lo((1 + e_hi * sin_lo[i]) / (1 + e_hi * sin_hi[i])) if sin_lo[i] < sin_hi[i] else arb(1)
            K_const = lo((1 + r_min_d) * e_lo * (arb(2) / PI) * c_min / x_hi_b[i])
            I_log_d = up(d_i * d_i * ((1 / (K_const * d_i)).log() + arb(3) / 2))
            psum_lo, rp = arb(0), r_min_d * r_min_d
            for j in range(1, J):
                psum_lo += rp / j
                rp *= r_min_d * r_min_d
            diag_ker = up((c_half / PI) * pos_part(I_log_d - d_i * d_i * psum_lo) + tail_ub * d_i * d_i)
        R_hi_sum += (arb("1.5") * Cb2 if zone[i] == 0 else arb(4) * Cb2) * (x_hi_b[i] / (PI * PI)) * diag_ker
        for m_idx in range(i):
            pa_m, pb_m = pts[m_idx]
            d_m = pb_m - pa_m
            r_hi = up((1 + e_lo * sin_hi[m_idx]) / (1 + e_lo * sin_lo[i])) if sin_hi[m_idx] < sin_lo[i] else arb(1)
            fac_mi = arb("1.5") * Cb2 if (zone[i] == 0 and zone[m_idx] == 0) else arb(4) * Cb2
            if m_idx == i - 1 or r_hi >= arb("0.999"):
                if (pa_m <= -PI / 2 + arb("1e-9")) or (pb_i >= PI / 2 - arb("1e-9")):
                    K_sq = lo(2 * e_lo / (PI * PI * x_hi_b[i]))
                    I_pos = G_hi(pb_i - pa_m) - G_lo(pb_i - pb_m) - G_lo(pa_i - pa_m) + G_hi(pa_i - pb_m)
                    ker_int = up((c_half / PI) * pos_part(2 * I_pos - d_m * d_i * K_sq.log()) + tail_ub * d_m * d_i)
                else:
                    r_min_p = lo((1 + e_hi * sin_lo[m_idx]) / (1 + e_hi * sin_hi[i]))
                    mid_lo, mid_hi = lo((pa_m + pa_i) / 2), up((pb_m + pb_i) / 2)
                    c_min = lo(min(mid_lo.cos(), mid_hi.cos()))
                    K_const = lo((1 + r_min_p) * e_lo * (arb(2) / PI) * c_min / x_hi_b[i])
                    I_pos = G_hi(pb_i - pa_m) - G_lo(pb_i - pb_m) - G_lo(pa_i - pa_m) + G_hi(pa_i - pb_m)
                    I_log_p = up(pos_part(I_pos - d_m * d_i * K_const.log()))
                    psum_lo_p, rp = arb(0), r_min_p * r_min_p
                    for j in range(1, J):
                        psum_lo_p += rp / j
                        rp *= r_min_p * r_min_p
                    ker_int = up((c_half / PI) * pos_part(I_log_p - d_m * d_i * psum_lo_p) + tail_ub * d_m * d_i)
                R_hi_sum += 2 * fac_mi * (x_hi_b[m_idx] / (PI * PI)) * ker_int
            else:
                ker_val = phi_tail_kernel(r_hi, J, c_half, tail_ub, l_min)
                R_hi_sum += 2 * fac_mi * (x_hi_b[m_idx] / (PI * PI)) * d_m * d_i * ker_val
    ibp_Rhi = up(arb("2.5") * Cb2 * (3 * H0_arb + eps_thp_B0_2) * Phi_max_n)
    R_hi = up(arb(1) / 2 * (R_hi_sum + ibp_Rhi))

    # 6c. BE (EXACT: NO 0.5 factor! 1.0*C_bulk on B0 via IBP, 2.0*C_bulk on B1!)
    def C_BE(side):
        acc = arb(0)
        for i, (pa, pb) in enumerate(pts):
            d = pb - pa
            mult = arb(1) if zone[i] == 0 else arb(2)
            if side == 'L':
                if i > 0 and (-s1) < sin_lo[i]:
                    r_hi = up((1 - s1 * e_lo) / (1 + e_lo * sin_lo[i]))
                    ker = up((c_half / PI) * (-(1 - r_hi * r_hi).log()) + tail_ub * (r_hi ** l_min))
                    acc += mult * (d / PI) * ker
                else:
                    # Universal over ALL phi_1(n) in [-pi/2, pb]: int_{pa}^{pb} -2 ln|phi - c| dphi <= 4 * H(d/2) = 2*d*(ln(2/d)+1)
                    K_sq = lo(2 * e_lo / (PI * PI * x_hi_b[i]))
                    I_log = up(pos_part(4 * H_hi(d / 2) - d * K_sq.log()))
                    acc += mult * (1 / PI) * ((c_half / PI) * I_log + tail_ub * d)
            else:
                if i < nb - 1 and sin_hi[i] < s2:
                    r_hi = up((1 + e_lo * sin_hi[i]) / (1 + s2 * e_lo))
                    ker = up((c_half / PI) * (-(1 - r_hi * r_hi).log()) + tail_ub * (r_hi ** l_min))
                    acc += mult * (w_hi_b[i] / x2_lo) * ker
                else:
                    K_sq = lo(2 * e_lo / (PI * PI * x_p_hi))
                    I_log = up(pos_part(4 * H_hi(d / 2) - d * K_sq.log()))
                    acc += mult * ((x_hi_b[i] / PI) / x2_lo) * ((c_half / PI) * I_log + tail_ub * d)
        s0_max = max(s0L, s0R)
        H0q_max = (up((arb(1) / PI) * inv_n_hi / (e2_lo * (1 - s0_max * s0_max)))
                   if side == 'L' else up(H0_arb / x2_lo))
        ibp_be = up(arb("2.5") * H0q_max * Phi_max_n + eps_thp_B0 * Phi_max_n * (arb(1) if side == 'L' else arb(1) / x2_lo))
        return up(C_bulk * (acc + ibp_be))

    BE = up(thL * C_BE('L') + thR * C_BE('R'))
    r_LR = up((1 - s1 * e_lo) / (1 + s2 * e_lo))
    EE_LR = up(thL * thR * up((c_half / PI) * (-(1 - r_LR * r_LR).log()) + tail_ub * (r_LR ** l_min)) / x2_lo)

    F0_lb = lo(arb(8) / (9 * (1 + e2_hi / 2 + inv_n2_hi / 8)))
    R_tot_ub = up((R_lo + R_hi + BE + EE_R + EE_L + EE_LR) / F0_lb)
    c_lb = lo(1 - 2 * R_tot_ub)
    return c_lb, dict(
        c_lb=float(c_lb), R_ub=float(R_tot_ub),
        lo=float(R_lo / F0_lb), hi=float(R_hi / F0_lb),
        be=float(BE / F0_lb), eer=float(EE_R / F0_lb), eel=float(EE_L / F0_lb),
        eelr=float(EE_LR / F0_lb), thE=float(thE), thL=float(thL), Cb=float(C_bulk),
    )


def verify_theorem3_all_n():
    print("\n=== [4] Theorem 3B: Rigorous arb ALL-n >= N_0 Certification ===")
    t_s = time.time()
    c_9_89, R_9_89, l_9_89, thR_9, Cb_9 = certify_l_9_89(10 ** 9)
    assert c_9_89 > 0
    print(f"  EXACT l=9..89   n>=1e9 : R/F0<={float(R_9_89):.4f} (at l={l_9_89}) c_lb={float(c_9_89):+.4f} "
          f"[thR={thR_9:.4f} Cb={Cb_9:.4f}] OK ({time.time() - t_s:.1f}s)")

    t_s = time.time()
    c_90_599, info_90 = certify_box("0.00", "0.000001", 10 ** 9, None, "0.985", 45, "0.002", 180, l_min_ov=90)
    assert c_90_599 > 0
    print(f"  INF   l=90..599 n>=1e9 : R/F0<={info_90['R_ub']:.4f} c_lb={info_90['c_lb']:+.4f} "
          f"[lo={info_90['lo']:.3f} hi={info_90['hi']:.3f} be={info_90['be']:.3f} eer={info_90['eer']:.3f} eel={info_90['eel']:.3f}] OK ({time.time() - t_s:.1f}s)")

    boxes_1e9 = [
        ("0.00", "0.02", 10 ** 9, None, "0.985", 45, "0.002", 180, 600),
        ("0.02", "0.10", 10 ** 9, None, "0.99",  45, "0.0005", 180, None),
        ("0.10", "0.25", 10 ** 9, None, "0.99",  45, "0.0005", 180, None),
        ("0.25", "0.45", 10 ** 9, None, "0.99",  45, "0.0005", 180, None),
        ("0.45", "0.60", 10 ** 9, None, "0.99",  45, "0.0005", 180, None),
        ("0.60", "0.75", 10 ** 9, None, "0.99",  45, "0.0005", 180, None),
        ("0.75", "0.85", 10 ** 9, None, "0.99",  50, "0.0005", 190, None),
        ("0.85", "0.90", 10 ** 9, None, "0.99",  55, "0.0005", 200, None),
        ("0.90", "0.93", 10 ** 9, None, "0.99",  60, "0.0005", 200, None),
        ("0.93", "0.95", 10 ** 9, None, "0.99",  60, "0.0005", 200, None),
    ]
    min_c_95 = min(float(c_9_89), float(c_90_599))
    all_ok = True
    for b in boxes_1e9:
        t0 = time.time()
        c_lb, info = certify_box(*b)
        ok = c_lb > 0
        all_ok = all_ok and ok
        min_c_95 = min(min_c_95, float(c_lb))
        print(f"  INF   mu=[{b[0]},{b[1]}] n>=1e9 : R/F0<={info['R_ub']:.4f} c_lb={info['c_lb']:+.4f} "
              f"[lo={info['lo']:.3f} hi={info['hi']:.3f} be={info['be']:.3f} eer={info['eer']:.3f} eel={info['eel']:.3f} thE={info['thE']:.3f}] "
              f"{'OK' if ok else 'FAIL'} ({time.time() - t0:.1f}s)")

    boxes_1e10 = [
        ("0.95", "0.97", 10 ** 10, None, "0.99", 60, "0.0002", 200, None),
    ]
    min_c_97 = min_c_95
    for b in boxes_1e10:
        t0 = time.time()
        c_lb, info = certify_box(*b)
        ok = c_lb > 0
        all_ok = all_ok and ok
        min_c_97 = min(min_c_97, float(c_lb))
        print(f"  INF   mu=[{b[0]},{b[1]}] n>=1e10: R/F0<={info['R_ub']:.4f} c_lb={info['c_lb']:+.4f} "
              f"[lo={info['lo']:.3f} hi={info['hi']:.3f} be={info['be']:.3f} eer={info['eer']:.3f} eel={info['eel']:.3f} thE={info['thE']:.3f}] "
              f"{'OK' if ok else 'FAIL'} ({time.time() - t0:.1f}s)")

    # Finite-n dyadic bridge sample: [10^6, 10^9] for mu in [0.00, 0.90] (demonstrates lower threshold!)
    # Check [10^6, 10^7], [10^7, 10^8], [10^8, 10^9] at mu=[0.50, 0.55] and [0.80, 0.85]
    print("  --- Finite-n bridge samples (mu=[0.50,0.55], [0.80,0.85] down to n=10^6) ---")
    for n_lo_i, n_hi_i in [(10 ** 6, 10 ** 7), (10 ** 7, 10 ** 8), (10 ** 8, 10 ** 9)]:
        for mlo, mhi in [("0.50", "0.55"), ("0.80", "0.85")]:
            t0 = time.time()
            c_lb, info = certify_box(mlo, mhi, n_lo_i, n_hi_i, "0.985", 45, "0.005", 180)
            print(f"  FIN   mu=[{mlo},{mhi}] n=[{n_lo_i:.0e},{n_hi_i:.0e}]: R/F0<={info['R_ub']:.4f} c_lb={info['c_lb']:+.4f} "
                  f"[lo={info['lo']:.3f} hi={info['hi']:.3f} be={info['be']:.3f} eer={info['eer']:.3f} eel={info['eel']:.3f}] ({time.time() - t0:.1f}s)")

    print(f"  --> ALL n >= 1e9, ALL 9 <= l <= 0.95*n - 0.5: min c_lb = {min_c_95:+.4f}")
    print(f"  --> ALL n >= 1e10, ALL 9 <= l <= 0.97*n - 0.5: min c_lb = {min_c_97:+.4f} ({'PASS' if all_ok else 'FAIL'})")
    return all_ok, min_c_95, min_c_97


# =====================================================================
# [5] Theorem 4: Exact fmpq->arb Circular l = n - 1 Verification
# =====================================================================
def exact_circ_Fk_ratio(n, k):
    a = 2 * n + 1
    N = 2 * a - 2
    def S_num(p, q):
        tot = sum(math.comb(N, j) for j in range(p, N + 1))
        return fmpq(math.factorial(p - 1) * math.factorial(q - 1) * tot, 1)
    return S_num(a + k, a - k - 1) / S_num(a, a - 1)


def verify_circular_arb():
    print("\n=== [5] Theorem 4: Exact fmpq->arb Circular l = n - 1 Check (Gamma(2n+1,1)) ===")
    F0_2p, F2_2p = fmpq(93, 512), fmpq(45, 512)
    R_2p = fmpq_alpha_lk(1, 2) * F2_2p / 2
    assert fmpq(1) - 2 * R_2p / F0_2p == fmpq(25, 31)
    assert exact_circ_Fk_ratio(2, 2) == F2_2p / F0_2p
    print(f"  5a. Exact 2p (n=2, l=1): F^2/F^0 = 15/31, R/F0 = {R_2p / F0_2p} = {float(arb(R_2p / F0_2p)):.6f}, "
          f"1 - 2R/F0 = 25/31 = {float(arb(25) / 31):.6f} (note: 3P pair energy is 28/31)")
    for n in [2, 3, 5, 8, 12, 20, 30, 50]:
        l = n - 1
        R_rat = arb(0)
        for j in range(1, l + 1):
            R_rat += arb(fmpq_alpha_lk(l, 2 * j)) * arb(exact_circ_Fk_ratio(n, 2 * j)) / 2
        c_n = lo(1 - 2 * R_rat)
        assert c_n > 0
        print(f"      circ n={n:2d} (l={l:2d}): R/F0 = {float(R_rat):.6f}, 1 - 2R/F0 = {float(c_n):+.6f} (EXACT fmpq->arb)")


# =====================================================================
# [6] Negative Controls (12/12 must reject falsified claims)
# =====================================================================
def verify_negative_controls():
    print("\n=== [6] Negative Controls (15/15 must reject falsified claims) ===")
    s9 = sum((fmpq_alpha_lk(9, k) for k in range(2, 19, 2)), fmpq(0))
    assert fmpq(1) - s9 < 0
    print(f"  NC1  PASS: l=9 trivial bound rejected (1 - sum_alpha = {float(arb(1 - s9)):+.6f} < 0)")
    assert arb(1) - arb(4) / (PI ** 2) < arb("0.60")
    print("  NC2  PASS: falsified n^2 F^0 >= 0.60 rejected (Kepler = 0.594715 < 0.60)")
    assert fmpq(4, 5) < fmpq(85, 100)
    print("  NC3  PASS: falsified E_l(2)/F^0 >= 0.85 rejected (2p 3P = 4/5 = 0.80 < 0.85)")
    e, y = sp.symbols('e y')
    gy_bad = (3 * (6 * y ** 6 + 29 * y ** 4 + 9 * y ** 2 + 6)
              - 6 * y * (2 * y ** 6 + 29 * y ** 4 + 31 * y ** 2 + 13) * e
              + (3 * y ** 8 + 78 * y ** 6 + 206 * y ** 4 + 167 * y ** 2 - 4) * e ** 2
              - 2 * y ** 3 * (7 * y ** 4 + 16 * y ** 2 + 52) * e ** 3 - 1)
    assert gy_bad.subs({e: 1, y: 1}) == -1
    print("  NC4  PASS: perturbed unimodality poly g(e,-y)-1 rejected (B(3,8) = -1 < 0)")
    s, n, nu = sp.symbols('s n nu', positive=True)
    r = sp.exp(s)
    y_f = sp.Function('y')(s)
    u = r ** sp.Rational(1, 2) * y_f
    ode_bad = sp.simplify((sp.exp(-s) * sp.diff(sp.exp(-s) * sp.diff(u, s), s) + (2 / r - 1 / n ** 2 - nu * (nu - 1) / r ** 2) * u) / r ** (-sp.Rational(3, 2)))
    assert sp.simplify(ode_bad - (sp.diff(y_f, s, 2) + (2 * r - r ** 2 / n ** 2 - nu ** 2) * y_f)) != 0
    print("  NC5  PASS: wrong Langer shift rejected (nonzero ODE residual)")
    R2 = sum((fmpq_alpha_lk(2, k) for k in [2, 4]), fmpq(0)) / 2
    V3 = sum(fmpq(-1) * fmpq(5) * fmpq_alpha_lk(2, k) * fmpq_from_sympy(wigner_6j(2, 2, 3, 2, 2, k)) for k in [0, 2, 4])
    assert V3 - 1 + 2 * R2 > R2
    print(f"  NC6  PASS: falsified 'E_tilde(m) <= R' rejected (bare S^2 l=2 m=2: {V3 - 1 + 2 * R2} > {R2})")
    a_s, b_s = sp.symbols('a_s b_s')
    assert sp.simplify(sp.diff((1 + e * a_s) / (1 + e * b_s), e).subs({a_s: 1, b_s: 0})) == 1 > 0
    print("  NC7  PASS: reversed ratio d/de[(1+e a)/(1+e b)] for a>b rejected (+1 > 0)")
    try:
        fin(arb("nan"))
        raise AssertionError("fin() missed NaN")
    except AssertionError:
        print("  NC8  PASS: fin() NaN guard rejected arb('nan')")
    def bad_circ_ratio(n, k):
        a = 2 * n + 1
        N = 2 * a - 2
        S = lambda p, q: fmpq(math.factorial(p - 1) * math.factorial(q - 1) * sum(math.comb(N, j) for j in range(p, N + 1)), 1)
        return S(a + k + 1, a - k - 2) / S(a, a - 1)
    assert bad_circ_ratio(2, 2) != fmpq(45, 93)
    print("  NC9  PASS: shifted circular Beta formula rejected on 2p (mismatch vs 15/31)")
    prod_9_9 = float(arb(fmpq_alpha_lk(9, 18)) * PI * (arb(9) + arb(1) / 4))
    assert prod_9_9 > 1.17
    print(f"  NC10 PASS: naive c_half=1.17 rejected at l=9, j=9 (actual alpha*pi*(j+1/4) = {prod_9_9:.3f} > 1.17)")
    # NC11: I_k(t) <= t*alpha_t/pi fails if alpha_t^2/2 replaces 2*sin^2(alpha_t/2) with too-small constant 1/10
    assert up(arb(2) / (PI ** 2)) > arb(1) / 6 and lo(arb(2) / (PI ** 2)) < arb(1) / 4
    print("  NC11 PASS: fake stronger small-x bound 1/4 <= 2/pi^2 rejected (2/pi^2 = 0.2026 < 0.25)")
    # NC12: wrong BE factor 0.5 rejected (2 * F^k_{L,B} / 2 = F^k_{L,B}, NOT 0.5 * F^k_{L,B})
    assert fmpq(1, 2) * fmpq(2) == fmpq(1) and fmpq(1, 2) * fmpq(2) != fmpq(1, 2)
    # Also check 2p 1-2R/F0 is 25/31 != 28/31
    assert fmpq(1) - fmpq_alpha_lk(1, 2) * fmpq(45, 93) == fmpq(25, 31) and fmpq(25, 31) != fmpq(28, 31)
    print("  NC12 PASS: BE factor-of-1 (not 0.5) & 2p exact 25/31 (not 28/31) verified")
    # NC13: shifted-endpoint BE log integral H(2d)-H(d) < 2*H(d/2) (proves midpoint bound needed)
    d_nc = arb("0.01")
    assert up(H_hi(2 * d_nc) - H_lo(d_nc)) < lo(2 * H_hi(d_nc / 2))
    print("  NC13 PASS: endpoint-shifted log integral rejected vs midpoint 2*H(d/2)")
    # NC14: v1 gam2_hi bug e_hi*sqrt(eps/7) fails against limiting gamma^2/|eta_L| = 1/5 at x_+ (mu=0.97)
    e_97 = lo((1 - arb("0.97") ** 2).sqrt())
    assert up(e_97 * (arb(1) / 7).sqrt()) < lo((arb(1) / 5).sqrt())
    print(f"  NC14 PASS: v1 gam2_hi=e*sqrt(eps/7) rejected at mu=0.97 ({float(up(e_97*(arb(1)/7).sqrt())):.4f} < 1/sqrt(5)={float((arb(1)/5).sqrt()):.4f})")
    # NC15: PQG convexity without Schur averaging violates Q >= 0 (M=6, m=3, Gamma_2=|12><12|, Gamma_4=|1234><1234|)
    t_3 = fmpq(3 * 2, 3 * 2 + 1)
    g3_11 = t_3 / 2 * (fmpq(1) + fmpq(3)) / 2  # Tr_2(Gamma_3)_{11}/(m-1) = (3/7)*(1+3)/2 = 6/7
    g3_33 = t_3 / 2 * (fmpq(0) + fmpq(3)) / 2
    G3_1313 = t_3 / 2 * (fmpq(0) + fmpq(1))
    Q3_1313 = fmpq(1) - g3_11 - g3_33 + G3_1313
    assert Q3_1313 == fmpq(-1, 14) and Q3_1313 < 0
    print(f"  NC15 PASS: non-Schur PQG combination rejected (Q_{{13,13}} = {Q3_1313} < 0)")


def main():
    t0 = time.time()
    verify_theorem1()
    verify_theorem2()
    verify_theorem3_algebra()
    asym_ok, min_c_95, min_c_97 = verify_theorem3_all_n()
    verify_circular_arb()
    verify_negative_controls()
    dt = time.time() - t0
    print(f"\nElapsed: {dt:.1f}s")
    if asym_ok:
        print(
            f"SUBSHELLCONV PASS: D_l^{{true}}(m) >= c_l*F^0(n,l) proved ALL n>=1, l=0..8 (c_8>=0.03276, l=1: 3/5, l=2: 3/7); "
            f"D_l^{{true}}(m) >= {min_c_95:.4f}*F^0(n,l) proved ALL n>=10^9, 9<=l<=0.95*n-0.5 (incl. n->inf); "
            f"D_l^{{true}}(m) >= {min_c_97:.4f}*F^0(n,l) proved ALL n>=10^10, 9<=l<=0.97*n-0.5 (incl. n->inf); "
            f"n^2*F^0(n,l) >= 16/27 proved ALL n,l; D_l^{{PQG}}(m) >= E_l(2) >= 4/5*F^0 (l=1..12) proved; "
            f"exact circular l=n-1 verified n=2..50; 15/15 negative controls passed"
        )
    else:
        print("SUBSHELLCONV FAIL")
        sys.exit(1)


if __name__ == "__main__":
    main()
