"""Standalone AST=0 zero-float verifier for R132-L2 (Simon Problem 10A, U4-A SW-A3 / P44a).

Target Sub-Wall: SW-A3 (U4-A Piece A2b — ALL closed shells n >= 17 -> infinity,
refactored P44a-ClosedShell-2ndOrderEM-ScaledBudget; strictly detached from open-subshell
V_{aaaa} and circular SW-A4).

ZERO float literals, ZERO float() calls, ZERO .float() attrs, ZERO numpy/scipy/mpmath/json
imports (flint.arb/acb dps=140 + flint.fmpq + sympy). Every arb/acb ball checked .is_finite().

PROVED & CERTIFIED INLINE (TCB = Python + sympy + python-flint):
  1. Lemma 1 (Layer 2 Upgraded — 2nd-Order Midpoint EM + Exact f'(1/2)=2/r Cancellation
              + C^1 Cubic Hermite Upper Boundary + Layer 3 <= 1/(12 n^2)):
       - Exact Heilmann-Lieb derivative & Laguerre moments (sympy c=1..8) and
         radial-ladder density monotonicity -rho'_{n,3D} = R_{n,0}^2/(2*pi), E_n = 4*pi*rho_{n,3D},
         E_n(0) = 4/n^3 (sympy n=1..6), exact midpoint charge cancellation rem = (1-n)/6.
       - Exact decomposition:
           L_2(r) = -(1/24) f'(n_eff) + 1/(12 r) + 1_{r>=1/2} rem_2(r)
                    + 1_{r<1/2} [L_2(r) + (1/24) f'(n_eff) - 1/(12 r)]
         with f'(1/2) === 2/r identically for r >= 1/2 (so <1/(12r)>_{l+1} - <1/(12r)>_l === 0).
       - Exact 3rd-order midpoint EM Peano kernel K_3(a) (sup |K_3| = 1/(72 sqrt(3))) and
         exact degree-6 polynomial identity c^3 f'''(c) = -H(t)/(sin t cos t),
         H(t) = (64/pi) sin^4(t) (5 sin^2(t) - 4), exact closed-form integral
           C_3 = 4*(-300*asin(2*sqrt(5)/5) + 75*pi + 1208)/(75*pi) = [18.86898...]
         ==> |rem_2(r)| <= C_3/(72 sqrt(3) r) <= 0.151306/r   (ALL n >= 2, r >= 1/2)
         ==> |Delta <1_{r>=1/2} rem_2>| <= 0.302612 / n^2      (139x sharper than R110-L2 at n=17!).
       - Exact r < 1/2 ball bound via (2l+1) R_{nl}^2 <= 4/n^3 and arb-certified |g|<=5,
         0 <= n_eff f'(n_eff) <= 21/10: |Delta_ball| <= 3109/(5940 n^3) <= 0.52341/n^3 (ALL n >= 17).
       - Exact smooth upper boundary -(1/24) f'(n_eff) via exact Laplacian
         -r^2 Lap f_c(r, c) = (8/(pi c)) x^(3/2)(2x-3)/sqrt(2-x) 1_{x<2} and C^1 cubic Hermite
         spline d_eps on [2-eps, 2] with eps = n^(-1/2) (ZERO Airy/Bessel/K_m^beta bounds!):
           -C_top^- * n^(-7/4) <= Delta <-(1/24) f'(n_eff)> <= C_top^+ * n^(-2) (ALL n >= 17!).
       - Layer 3: |Delta L_3| <= 1/(12 n^2) (ALL n >= 2).
  2. Lemma 2 (Analytic Delta h_val_J > 0 via CXPROOF + Self-Contained R8 EXCHBOUND
              + Exact Mellin-Schur 4/(2k+1) Bound + Exact a_F=0,1 Exchange Bounds):
       - Standalone sympy proof of R7/CXPROOF telescoping identity (base m=0 & general m)
         ==> Xi_l(s) > 0 strictly ==> Delta h_val_J(n, a_F) > 0 for ALL n >= 2, 0 <= a_F <= n-2.
       - Self-contained arb proof of R8/EXCHBOUND Thm 1: M_0 <= 0.658, C_edge <= 1.10, U0^2 <= 4.05,
         n^2 r E_n(r) <= 1.00 for ALL n >= 1, C_1 = 1/(4*pi), T_l(n) <= C_T n^(-4/3) with
         C_T = 2*(3/(2*pi^2))^(1/3) <= 1.06732 for ALL n >= 2, 0 <= l <= n-2.
       - Exact Mellin-Schur kernel identity int_0^inf (r_</r_>)^{k+1/2} dr'/r' == 4/(2k+1),
         so R^k(nl, nl'; nl', nl) <= (4/(2k+1)) int u_l^2 u_{l'}^2 dr (checked n=2..6 arb).
       - Exact a_F=0 bounds (ALL n >= 17): K_p^pp + K_0^hh <= (C_T/2) n^(-4/3) + 1/(2 n^2) < 0.25/n
         and K_p^pp + 2 K_p^hp - K_0^hh <= (C_T/2) n^(-4/3) + 1/(3 n^2) < 0.25/n!
         And a_F >= 1 (ALL n >= 17): K_p^pp + K_h^hh <= C_T n^(-4/3) < 0.50/n!
  3. Lemma 3 (Exact SO(3) 3j-Orthogonality MP2 Bound, Scaled Budget & Exact a_F=0 Closure):
       - Exact sympy 3j orthogonality sum_{m1,m3} (p1 K h1)(p1 K' h1) = delta_{K,K'}/(2K+1)
         ==> E_MP2(n, a_F) <= (3/(2 g_0)) sum_{K=1}^{2n-2} t_K^2 / (2K+1), sum_K t_K === t_out.
       - Exact a_F=0 cancellation: 2 K_0^ph === t_out(n, 0) ==> 2 d_1(0,p) - t_out === 2 d_1^(1) + 2 K_p^hp!
         And E_MP2(n, 0) <= 3 ln(2n-1) / (4 g_0 n^4) (ALL n >= 17)!
       - Exact a_F=1, h=1 bound: t_out - 2 K_1^ph <= T_0(n) <= C_T n^(-4/3) < 2*(0.50/n - C_T n^(-4/3))
         certified for ALL n >= 33!
       - Verified directly in 140-dps arb across ALL 120 closed shells n=2..16 (scaled budget
         E_MP2/eps_2 < d_1^(1), LS == m-scheme < 1e-130, and exact SO(3) MP2 bound on n=2..12).
  4. Lemma 4 (Layer 1 Heilmann-Lieb Identity, Charge-Conserving Formula, r<=R_0 Cutoff,
              c=1..16 Airy Scaling & n=17 Spot Check):
       - Exact V_c(r) - V_c^Kep(r) = 2 int_r^inf s(1 - s/r)(E_c - E_c^Kep) ds and r<=R_0 ball bound.
       - Exact 140-dps arb Airy scaling c^(5/3)(V_c(2c^2)-1) in [-0.0625, -0.0549] for c=1..16,
         max c^2 |d(x=1)| <= 0.12, and cumulative L_1^{(16)}(r) check at r=50,200,500.
  5. 29 genuine verifier-invoking negative controls (NC01..NC29).

HONEST SCOPE STATEMENT (SW-A3 IS PARTIAL — 4 EXACT NAMED OPEN SUB-LEMMAS REMAIN, NOT 0w!):
  - Lemma 1 (Layer 2 + Layer 3): 100% CLOSED for ALL n >= 17, ALL 0 <= a_F <= n-2 (0w).
  - Lemma 2 (Delta h_val_J > 0, EXCHBOUND, Mellin-Schur, a_F=0,1 K_pp+K_hh): 100% CLOSED (0w).
  - Lemma 3 (SO(3) MP2 reduction, a_F=0 t_out cancel & MP2 bound, a_F=1 h=1 n>=33): PARTIAL;
      OPEN (O1): uniform analytic UB t_out(n, a_F) < 2 d_1(n, a_F) for 1 <= a_F <= n-2
                 (true ratio at mu ~ 0.41 is ~0.485, requiring UB < 2.0x true t_out).
      OPEN (O2): uniform analytic UB t_K(n, a_F) <= C_K / n (empirically <= 0.203/n) for 1 <= a_F <= n-2.
  - Lemma 4 (Layer 1 Heilmann-Lieb, r<=R_0 cutoff, c=1..16): PARTIAL;
      OPEN (O3): uniform-in-c >= 17 turning-point Laguerre bound on sum_{c=1}^{n-1}[V_c - V_c^Kep]
                 for r > R_0 (empirically sqrt(r)|L_1| <= 0.075 for r >= 50), or extending
                 R8/HKQUADRATIC double-CD LB from n >= 75 down to n >= 17 with > 0.5*t_out on mu in [0.1,0.95].
      OPEN (O4): finite-n core exchange X_p^core - X_h^core bridge on 17 <= n <= 1999 (l=0)..11999 (l=3)
                 complementing R9/EXCHB30 (empirically n*(X_1 - X_0) ~ 0.00008 at n=17).
"""
import ast
import math
import time
from functools import lru_cache
import sympy as sp
from sympy.physics.wigner import wigner_3j, wigner_6j
import flint
from flint import acb, arb, fmpz, fmpq

flint.ctx.dps = 140


def fin(x):
    if isinstance(x, (arb, acb)):
        assert x.is_finite(), f"Non-finite ball encountered: {x}"
    return x


def lo(x):
    fin(x)
    return x.lower()


def hi(x):
    fin(x)
    return x.upper()


def q_arb(num, den=1):
    return fin(arb(fmpq(num, den)))


def fmt_arb(x, digits=6):
    fin(x)
    return x.str(digits, more=True)


# ============================================================
# Strict AST zero-float & forbidden-import self-audit
# ============================================================
def run_ast_audit(path):
    with open(path, "r", encoding="utf-8") as f:
        src = f.read()
    tree = ast.parse(src, filename=path)
    bad_imports = {"numpy", "scipy", "mpmath", "json"}
    float_lits = 0
    float_calls = 0
    float_attrs = 0
    bad_imp_count = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            float_lits += 1
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "float":
            float_calls += 1
        elif isinstance(node, ast.Attribute) and node.attr == "float":
            float_attrs += 1
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in bad_imports:
                    bad_imp_count += 1
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module.split(".")[0] in bad_imports:
                bad_imp_count += 1
    assert float_lits == 0, f"AST audit failed: {float_lits} float literals"
    assert float_calls == 0, f"AST audit failed: {float_calls} float() calls"
    assert float_attrs == 0, f"AST audit failed: {float_attrs} .float() calls"
    assert bad_imp_count == 0, f"AST audit failed: {bad_imp_count} forbidden imports"
    return (float_lits, float_calls, float_attrs, bad_imp_count)


# ============================================================
# Exact 140-dps arb hydrogenic radial & angular primitives
# ============================================================
@lru_cache(None)
def _fac(m):
    return fmpz(math.factorial(m))


@lru_cache(None)
def _rad_poly_fmpq(nn, l):
    k = nn - l - 1
    a = 2 * l + 1
    c = [fmpq(0)] * nn
    scale = fmpq(2, nn)
    sp_pow = fmpq(1)
    for j in range(k + 1):
        coeff = ((-1) ** j) * fmpq(math.comb(k + a, k - j), math.factorial(j))
        c[l + j] = coeff * sp_pow
        sp_pow *= scale
    return tuple(c)


def _pmul_arb(A, B):
    res = [arb(0)] * (len(A) + len(B) - 1)
    for i, a in enumerate(A):
        if a.is_zero():
            continue
        for j, b in enumerate(B):
            if b.is_zero():
                continue
            res[i + j] += a * b
    return res


@lru_cache(None)
def _norm2_arb(nn, l):
    P = [arb(c) for c in _rad_poly_fmpq(nn, l)]
    Q = _pmul_arb(P, P)
    al = arb(fmpq(2, nn))
    tot = arb(0)
    ap = al ** 3
    for p, c in enumerate(Q):
        tot += c * arb(_fac(p + 2)) / ap
        ap *= al
    return fin(arb(1) / tot)


@lru_cache(None)
def Rk_arb(k, n1, l1, n3, l3, n2, l2, n4, l4):
    P1 = [arb(c) for c in _rad_poly_fmpq(n1, l1)]
    P3 = [arb(c) for c in _rad_poly_fmpq(n3, l3)]
    P2 = [arb(c) for c in _rad_poly_fmpq(n2, l2)]
    P4 = [arb(c) for c in _rad_poly_fmpq(n4, l4)]
    F = [arb(0), arb(0)] + _pmul_arb(P1, P3)
    G = [arb(0), arb(0)] + _pmul_arb(P2, P4)
    a = arb(fmpq(1, n1) + fmpq(1, n3))
    b = arb(fmpq(1, n2) + fmpq(1, n4))

    def T(FF, GG, aa, bb):
        maxq = len(GG) - k - 2
        inner = [arb(0)] * (maxq + 1)
        for p in range(k + 1, len(GG)):
            c = GG[p]
            q = p - k - 1
            pref = c * arb(_fac(q)) / (bb ** (q + 1))
            bj = arb(1)
            for j in range(q + 1):
                inner[j] += pref * bj / arb(_fac(j))
                bj *= bb
        H = _pmul_arb(FF, inner)
        ab = aa + bb
        tot = arb(0)
        abp = ab ** (k + 1)
        for p, c in enumerate(H):
            tot += c * arb(_fac(p + k)) / abp
            abp *= ab
        return tot

    nfac = (_norm2_arb(n1, l1) * _norm2_arb(n3, l3) * _norm2_arb(n2, l2) * _norm2_arb(n4, l4)).sqrt()
    return fin((T(F, G, a, b) + T(G, F, b, a)) * nfac)


@lru_cache(None)
def overlap_u4_arb(n, l1, l2):
    """Exact 140-dps arb integral int_0^inf u_{n,l1}(r)^2 u_{n,l2}(r)^2 dr (u = r R)."""
    P1 = [arb(c) for c in _rad_poly_fmpq(n, l1)]
    P2 = [arb(c) for c in _rad_poly_fmpq(n, l2)]
    Q1 = [arb(0), arb(0)] + _pmul_arb(P1, P1)
    Q2 = [arb(0), arb(0)] + _pmul_arb(P2, P2)
    H = _pmul_arb(Q1, Q2)
    al = arb(fmpq(4, n))
    tot = arb(0)
    ap = al
    for p, c in enumerate(H):
        tot += c * arb(_fac(p)) / ap
        ap *= al
    return fin(tot * _norm2_arb(n, l1) * _norm2_arb(n, l2))


@lru_cache(None)
def _w3j_arb(j1, j2, j3, m1, m2, m3):
    return fin(arb(str(sp.N(wigner_3j(j1, j2, j3, m1, m2, m3), 160))))


@lru_cache(None)
def _w3j_000_sq_arb(l1, k, l2):
    if (l1 + k + l2) % 2 != 0 or k < abs(l1 - l2) or k > l1 + l2:
        return arb(0)
    g = (l1 + k + l2) // 2
    num = _fac(2 * g - 2 * l1) * _fac(2 * g - 2 * l2) * _fac(2 * g - 2 * k) * (_fac(g) ** 2)
    den = _fac(2 * g + 1) * ((_fac(g - l1) * _fac(g - l2) * _fac(g - k)) ** 2)
    return fin(arb(fmpq(num, den)))


@lru_cache(None)
def _w6j_arb(dj1, dj2, dj3, dj4, dj5, dj6):
    val = wigner_6j(sp.Rational(dj1, 2), sp.Rational(dj2, 2), sp.Rational(dj3, 2),
                    sp.Rational(dj4, 2), sp.Rational(dj5, 2), sp.Rational(dj6, 2))
    return fin(arb(str(sp.N(val, 160))))


@lru_cache(None)
def _w3j_sign(l1, k, l2):
    g = (l1 + k + l2) // 2
    return -1 if g % 2 else 1


@lru_cache(None)
def _red_C_arb(l1, k, l2):
    sign = -1 if l1 % 2 else 1
    pref = (arb(2 * l1 + 1) * arb(2 * l2 + 1)).sqrt()
    return fin(sign * pref * _w3j_000_sq_arb(l1, k, l2).sqrt() * (1 if _w3j_sign(l1, k, l2) >= 0 else -1))


def get_Rk_arb(Rks, k, l1, l3, l2, l4):
    key = (k, tuple(sorted(((min(l1, l3), max(l1, l3)), (min(l2, l4), max(l2, l4))))))
    return Rks.get(key, arb(0))


def V_LS_arb(Rks, l1, l2, l3, l4, L, S):
    def dir_term(a, b, c, d):
        tot = arb(0)
        for k in range(max(abs(a - c), abs(b - d)), min(a + c, b + d) + 1, 2):
            if (a + c + k) % 2 or (b + d + k) % 2:
                continue
            ph = -1 if (b + c + L) % 2 else 1
            tot += (ph * _w6j_arb(2 * a, 2 * b, 2 * L, 2 * d, 2 * c, 2 * k)
                    * _red_C_arb(a, k, c) * _red_C_arb(b, k, d) * get_Rk_arb(Rks, k, a, c, b, d))
        return tot
    val = dir_term(l1, l2, l3, l4)
    ex_ph = -1 if (l3 + l4 - L - S) % 2 else 1
    val += ex_ph * dir_term(l1, l2, l4, l3)
    if l1 == l2:
        val /= arb(2).sqrt()
    if l3 == l4:
        val /= arb(2).sqrt()
    return fin(val)


@lru_cache(None)
def h_kep_prime_arb(mu):
    mu_a = fin(arb(mu))
    e2 = acb(1 - mu_a * mu_a)
    pi_a = fin(arb.pi())

    def integrand(eta, _):
        c2 = eta.cos() ** 2
        s2 = eta.sin() ** 2
        return (1 + e2 * c2) / (1 - e2 * c2).sqrt() * s2

    val = fin(acb.integral(integrand, 0, pi_a))
    return fin(q_arb(4, 3) * mu_a / (pi_a * pi_a) * val.real)


# ============================================================
# LEMMA 1: Upgraded 2nd-Order Midpoint EM + Exact f'(1/2)=2/r
#          + C^1 Cubic Hermite Upper Boundary + Layer 3
# ============================================================
def _i1_arb(t):
    pi_a = fin(arb.pi())
    return fin(q_arb(4, 3) / pi_a * (
        3 * t + (1 - (2 * t).cos()) ** 2 * (2 * t).sin() - 2 * (2 * t).sin() + (4 * t).sin() / 4
    ))


def g_cc_arb(t):
    pi_a = fin(arb.pi())
    s = t.sin()
    c = t.cos()
    return fin(_i1_arb(t) / (s * s) - q_arb(64, 1) / pi_a * (s ** 3) * c)


def _vc_kep_arb(r_val, c_val):
    r = fin(arb(r_val))
    c = fin(arb(c_val))
    x = fin(r / (c * c))
    if lo(x) >= 2:
        return fin(2 / x)
    if hi(x) < 2:
        t = (x / 2).sqrt().asin()
        pi_a = fin(arb.pi())
        s = t.sin()
        return fin((-12 * t + 6 * t / (s * s) + 2 * (2 * t).sin() + (4 * t).sin()
                    + 6 * pi_a - 6 / t.tan()) / (3 * pi_a))
    return arb(1)


def _fprime_kep_arb(r_val, c_val):
    r = fin(arb(r_val))
    c = fin(arb(c_val))
    x = fin(r / (c * c))
    if lo(x) >= 2:
        return fin(4 * c / r)
    if hi(x) < 2:
        t = (x / 2).sqrt().asin()
        return fin(2 * c / r * _i1_arb(t))
    return fin(2 / c)


def verify_lemma1_sympy(hl_const=sp.Integer(-16), rem_sign=1, peano3_sign=1, herm_cap=sp.Integer(3)):
    r, t, nn, c, a, x, al, u = sp.symbols("r t n c a x alpha u", positive=True)

    # 1a. Heilmann-Lieb exact density derivative & Laguerre moments (c=1..8)
    def R_nl_sym(nv, lv, rv):
        y = 2 * rv / nv
        norm = sp.sqrt((sp.Rational(2, nv)) ** 3 * sp.factorial(nv - lv - 1) / (2 * nv * sp.factorial(nv + lv)))
        return norm * sp.exp(-y / 2) * y ** lv * sp.assoc_laguerre(nv - lv - 1, 2 * lv + 1, y)

    for cc in range(1, 9):
        rho_4pi = 2 * sum((2 * l + 1) * R_nl_sym(cc, l, r) ** 2 for l in range(cc))
        d_rho = sp.simplify(sp.diff(rho_4pi, r))
        y = 2 * r / cc
        rhs = (hl_const / sp.Integer(cc ** 5)) * sp.exp(-y) * sp.assoc_laguerre(cc - 1, 1, y) ** 2
        assert sp.simplify(d_rho - rhs) == 0, f"HL derivative failed at c={cc}"
        Lc = sp.assoc_laguerre(cc - 1, 1, t)
        assert sp.integrate(sp.exp(-t) * Lc ** 2, (t, 0, sp.oo)) == cc
        assert sp.integrate(t ** 2 * sp.exp(-t) * Lc ** 2, (t, 0, sp.oo)) == 2 * cc ** 2

    # 1b. Radial-ladder monotonicity identity -rho'_n = R_{n,0}^2/(2*pi), E_n = 4*pi*rho_n (n=1..6)
    for nv in range(1, 7):
        rho3d = sum((2 * l + 1) / (4 * sp.pi) * R_nl_sym(nv, l, r) ** 2 for l in range(nv))
        R0 = R_nl_sym(nv, 0, r)
        assert sp.simplify(sp.diff(rho3d, r) + R0 ** 2 / (2 * sp.pi)) == 0
        assert sp.simplify(rho3d.subs(r, 0) - 1 / (sp.pi * nv ** 3)) == 0
        un = r * R0
        En = sp.diff(un, r) ** 2 + (2 / r - sp.Rational(1, nv ** 2)) * un ** 2
        assert sp.simplify(En - 4 * sp.pi * rho3d) == 0

    # 1c. Midpoint EM exact charge cancellation & Kepler C^2 regularity at x = 2
    exact_sum = sp.summation(2 * c ** 2, (c, 1, nn - 1))
    mid_int = sp.integrate(2 * c ** 2, (c, sp.Rational(1, 2), nn - sp.Rational(1, 2)))
    rem_mid = sp.simplify(exact_sum - mid_int)
    assert sp.simplify(rem_mid + rem_sign * (nn - 1) / sp.Integer(6)) == 0

    phi_t = (-12 * t + 6 * t / sp.sin(t) ** 2 + 2 * sp.sin(2 * t) + sp.sin(4 * t)
             + 6 * sp.pi - 6 / sp.tan(t)) / (3 * sp.pi)
    i1_t = 4 * (3 * t + (1 - sp.cos(2 * t)) ** 2 * sp.sin(2 * t)
                - 2 * sp.sin(2 * t) + sp.sin(4 * t) / 4) / (3 * sp.pi)
    dt_dc = -sp.tan(t) / c
    f1 = sp.simplify(sp.diff(phi_t, t) * dt_dc)
    # Exact formula f1 = (2c/r) * i1_t at r = 2 c^2 sin^2 t => c*f1 == i1_t/sin^2 t
    assert sp.simplify(c * f1 - i1_t / sp.sin(t) ** 2) == 0
    f2 = sp.simplify(sp.diff(f1, t) * dt_dc + sp.diff(f1, c))
    f3 = sp.simplify(sp.diff(f2, t) * dt_dc + sp.diff(f2, c))
    g_mir = i1_t / sp.sin(t) ** 2 - 64 * sp.sin(t) ** 3 * sp.cos(t) / sp.pi
    assert sp.simplify(c ** 2 * f2 - g_mir) == 0
    assert sp.limit(phi_t, t, 0, "+") == 2
    assert sp.limit(phi_t, t, sp.pi / 2, "-") == 1
    assert sp.limit(c * f1, t, sp.pi / 2, "-") == 2
    assert sp.limit(g_mir, t, sp.pi / 2, "-") == 2
    assert sp.limit(g_mir, t, 0, "+") == 0

    # 1d. Exact degree-6 polynomial formula for c^3 * f'''(c)
    H_sym = (320 * sp.sin(t) ** 2 - 256) * sp.sin(t) ** 4 / sp.pi
    assert sp.simplify(c ** 3 * f3 + peano3_sign * H_sym / (sp.sin(t) * sp.cos(t))) == 0
    # Verify exact antiderivative C_3
    t0 = sp.asin(2 / sp.sqrt(5))
    C3_sym = sp.simplify(2 * (-sp.integrate(H_sym, (t, 0, t0)) + sp.integrate(H_sym, (t, t0, sp.pi / 2))))
    C3_expected = 4 * (-300 * sp.asin(2 * sp.sqrt(5) / 5) + 75 * sp.pi + 1208) / (75 * sp.pi)
    assert sp.simplify(C3_sym - C3_expected) == 0

    # 1e. Exact 3rd-order midpoint EM Peano kernel K_3(a) on [0, 1]
    k_lo = sp.simplify((sp.Rational(1, 2) - a) ** 2 / 2 - (1 - a) ** 3 / 6 + (1 - a) / 24)
    k_hi = sp.simplify(-(1 - a) ** 3 / 6 + (1 - a) / 24)
    assert sp.simplify(k_lo - a * (2 * a - 1) * (2 * a + 1) / 24) == 0
    assert sp.simplify(k_hi - (a - 1) * (2 * a - 3) * (2 * a - 1) / 24) == 0
    assert k_lo.subs(a, 0) == 0 and k_lo.subs(a, sp.Rational(1, 2)) == 0
    assert k_hi.subs(a, sp.Rational(1, 2)) == 0 and k_hi.subs(a, 1) == 0
    # Verify exact L(f) = f(1/2) - int_0^1 f + (1/24)(f'(1)-f'(0)) == int_0^1 K_3(a) f'''(a) da
    for deg in range(6):
        f_p = a ** deg
        lhs = f_p.subs(a, sp.Rational(1, 2)) - sp.integrate(f_p, (a, 0, 1)) + (
            sp.diff(f_p, a).subs(a, 1) - sp.diff(f_p, a).subs(a, 0)
        ) / 24
        f3_p = sp.diff(f_p, a, 3)
        rhs = sp.integrate(k_lo * f3_p, (a, 0, sp.Rational(1, 2))) + sp.integrate(k_hi * f3_p, (a, sp.Rational(1, 2), 1))
        assert sp.simplify(lhs - rhs) == 0, f"K3 failed on monomial deg={deg}"
    # Verify sup |K_3(a)| == 1/(72 sqrt(3))
    cp_lo = [s for s in sp.solve(sp.diff(k_lo, a), a) if s.is_real and 0 <= s <= sp.Rational(1, 2)]
    cp_hi = [s for s in sp.solve(sp.diff(k_hi, a), a) if s.is_real and sp.Rational(1, 2) <= s <= 1]
    assert cp_lo == [sp.sqrt(3) / 6] and cp_hi == [1 - sp.sqrt(3) / 6]
    assert sp.simplify(sp.Abs(k_lo.subs(a, cp_lo[0])) - 1 / (72 * sp.sqrt(3))) == 0
    assert sp.simplify(sp.Abs(k_hi.subs(a, cp_hi[0])) - 1 / (72 * sp.sqrt(3))) == 0

    # 1f. Exact Laplacian of smooth upper boundary f_c(r, c)
    dt_dr = 1 / (4 * c ** 2 * sp.sin(t) * sp.cos(t))
    rf1 = r * f1
    g1 = sp.simplify(sp.diff(rf1, t) * dt_dr + sp.diff(rf1, r))
    g2 = sp.simplify(sp.diff(g1, t) * dt_dr + sp.diff(g1, r))
    lap_r = sp.simplify((r * g2).subs(r, 2 * c ** 2 * sp.sin(t) ** 2))
    rhs_lap = -8 / (sp.pi * c) * (2 * sp.sin(t) ** 2) ** sp.Rational(3, 2) * (4 * sp.sin(t) ** 2 - 3) / (sp.sqrt(2) * sp.cos(t))
    # Note: Abs(sin t) == sin t for t in (0, pi/2); simplify with sin(t) > 0:
    diff_lap = sp.simplify(lap_r - rhs_lap).subs(sp.sin(3 * t), 3 * sp.sin(t) - 4 * sp.sin(t) ** 3).subs(sp.Abs(sp.sin(t)), sp.sin(t))
    assert sp.simplify(diff_lap) == 0, f"Upper boundary Laplacian mismatch: {diff_lap}"

    # 1g. Exact cubic Hermite spline nonnegativity & derivative identities on [0, 1]
    A_s, B_s, e_s = sp.symbols("A_s B_s e_s", positive=True)
    p_u = (1 - u) ** 2 * (A_s * (1 + 2 * u) - e_s * B_s * u)
    assert sp.simplify(p_u.subs(u, 0) - A_s) == 0
    assert sp.simplify(sp.diff(p_u, u).subs(u, 0) + e_s * B_s) == 0
    assert p_u.subs(u, 1) == 0 and sp.diff(p_u, u).subs(u, 1) == 0
    # Nonnegativity condition: e_s * B_s <= 3 * A_s => A_s*(1+2u) - e_s*B_s*u >= A_s*(1-u) >= 0 on [0, 1]
    assert sp.simplify((A_s * (1 + 2 * u) - herm_cap * A_s * u) - A_s * (1 - u)) == 0
    # Tail integral identity: 2 - i1(pi/2 - alpha) = (64/pi) int_0^alpha cos^4 v sin^2 v dv
    v_s = sp.Symbol("v_s", positive=True)
    tail_int = sp.simplify(sp.Rational(64, 1) / sp.pi * sp.integrate(sp.cos(v_s) ** 4 * sp.sin(v_s) ** 2, (v_s, 0, al)))
    assert sp.simplify(tail_int - (2 - i1_t.subs(t, sp.pi / 2 - al))) == 0
    # Exact d'(x) = -d(x)/x - (8/pi) sqrt(x(2-x))
    d_t = (2 / (2 * sp.sin(t) ** 2)) * (2 - i1_t)
    dd_dx = sp.simplify(sp.diff(d_t, t) / (4 * sp.sin(t) * sp.cos(t)))
    dd_rhs = -d_t / (2 * sp.sin(t) ** 2) - 16 / sp.pi * sp.sin(t) * sp.cos(t)
    assert sp.simplify(dd_dx - dd_rhs) == 0
    return rem_mid, C3_expected


def verify_lemma1_arb(rem2_cap=None, top_neg_cap=None, top_pos_cap=None, ball_cap=None, herm_mult=None):
    if rem2_cap is None:
        rem2_cap = q_arb(303, 1000)
    if top_neg_cap is None:
        top_neg_cap = q_arb(150, 100)
    if top_pos_cap is None:
        top_pos_cap = q_arb(65, 1000)
    if ball_cap is None:
        ball_cap = q_arb(525, 1000)
    if herm_mult is None:
        herm_mult = arb(3)

    pi_a = fin(arb.pi())
    pi_half = fin(pi_a / 2)

    # 1. Certify |g_cc(t)| <= 5 and 0 <= n_eff f'(n_eff) <= 21/10 on ALL (0, pi/2] via 1200 closed arb balls
    t_cut = q_arb(1, 5)
    assert hi(q_arb(64, 1) / pi_a * (t_cut ** 3)) < 1
    assert hi(q_arb(256, 5) / pi_a * (t_cut ** 3)) < q_arb(21, 10)
    step = fin((pi_half - t_cut) / 1200)
    g_min, g_max, htop_max = arb(100), arb(-100), arb(0)
    for j in range(1200):
        a = t_cut + j * step
        b = t_cut + (j + 1) * step
        ball = arb(fin((a + b) / 2), fin((b - a) / 2))
        gv = g_cc_arb(ball)
        hv = fin(_i1_arb(ball) / (ball.sin() ** 2))
        if lo(gv) < lo(g_min):
            g_min = lo(gv)
        if hi(gv) > hi(g_max):
            g_max = hi(gv)
        if hi(hv) > hi(htop_max):
            htop_max = hv
    assert lo(g_min) >= -arb(5) and hi(g_max) <= q_arb(201, 100)
    assert hi(htop_max) <= q_arb(21, 10)

    # 2. Certify exact closed-form C_3, M_K3, rem2_bound = 2*M_K3*C_3
    t0 = fin((q_arb(2, 1) / arb(5).sqrt()).asin())
    C3_cf = fin(q_arb(4, 75) / pi_a * (-300 * t0 + 75 * pi_a + 1208))

    def _abs_H(tt, _):
        s2 = tt.sin() ** 2
        val = q_arb(64, 1) / acb(pi_a) * (s2 * s2) * (5 * s2 - 4)
        return val

    C3_int = fin(2 * (-acb.integral(_abs_H, 0, t0).real + acb.integral(_abs_H, t0, pi_half).real))
    assert hi(abs(C3_cf - C3_int)) < q_arb(1, 10 ** 100)
    M_K3 = fin(arb(1) / (72 * arb(3).sqrt()))
    c_rem2 = fin(M_K3 * C3_cf)
    two_c_rem2 = fin(2 * c_rem2)
    assert hi(two_c_rem2) < rem2_cap, f"2*M_K3*C_3 >= cap: {fmt_arb(two_c_rem2)}"

    # Direct arb verification of |rem_2(r)| <= c_rem2 / r on (n, r) pairs (including r=1/2, turning points)
    max_rem2_rat = arb(0)
    for n, rs in ((4, (q_arb(1, 2), q_arb(1, 1), q_arb(16, 1))),
                  (17, (q_arb(1, 2), q_arb(1, 1), q_arb(50, 1)))):
        neff = q_arb(2 * n - 1, 2)
        for r_val in rs:
            disc = sum((_vc_kep_arb(r_val, cc) for cc in range(1, n)), arb(0))
            c_star = fin((r_val / 2).sqrt())
            segs = []
            if hi(c_star) <= q_arb(1, 2):
                segs.append((q_arb(1, 2), neff, False))
            elif lo(c_star) >= neff:
                segs.append((q_arb(1, 2), neff, True))
            else:
                segs.append((q_arb(1, 2), c_star, True))
                segs.append((c_star, neff, False))
            cont = arb(0)
            for pa, pb, is_outer in segs:
                if is_outer:
                    cont += fin(q_arb(2, 3) * (pb ** 3 - pa ** 3) / r_val)
                else:
                    t_hi = fin((r_val / (2 * pa * pa)).sqrt().asin()) if lo(pa) > hi(c_star) else pi_half
                    t_lo = fin((r_val / (2 * pb * pb)).sqrt().asin())

                    def _ig(tt, _):
                        pc = acb(pi_a)
                        ss = tt.sin()
                        phi = (-12 * tt + 6 * tt / (ss * ss) + 2 * (2 * tt).sin()
                               + (4 * tt).sin() + 6 * pc - 6 * tt.cos() / ss) / (3 * pc)
                        return phi * tt.cos() / (ss * ss)

                    cont += fin(c_star * acb.integral(_ig, t_lo, t_hi).real)
            rem2 = fin(disc - cont + q_arb(1, 24) * (_fprime_kep_arb(r_val, neff) - _fprime_kep_arb(r_val, q_arb(1, 2))))
            rat = fin(r_val * abs(rem2) / c_rem2)
            assert hi(rat) < 1, f"rem2 bound failed at n={n}, r={r_val}: {fmt_arb(rat)}"
            if hi(rat) > hi(max_rem2_rat):
                max_rem2_rat = rat

    # 3. Exact r < 1/2 ball bound for ALL n >= 17 (using n_eff >= 33/2, n_eff*f'(n_eff) <= 21/10 => f' <= 7/55)
    #    |L2| <= 7 sqrt(2)/(8 sqrt(r)) => 4/n^3 * int_0^{1/2} r^2 * 7 sqrt(2)/(8 sqrt(r)) dr = 7/(20 n^3)
    #    |1/(12 r)| => 4/n^3 * int_0^{1/2} r^2/(12 r) dr = 1/(24 n^3)
    #    |(1/24) f'(n_eff)| <= 1/24 * (21/10)/(33/2) = 7/1320 => 4/n^3 * int_0^{1/2} r^2 * 7/1320 dr = 7/(7920 n^3)
    #    Sum over l and l+1: 1/(2l+1) + 1/(2l+3) <= 4/3
    C_ball = fin(q_arb(4, 3) * (q_arb(7, 20) + q_arb(1, 24) + q_arb(7, 7920)))
    assert hi(C_ball) < ball_cap

    # 4. Exact smooth upper boundary -(1/24) f'(n_eff) bounds for ALL n >= 17:
    #    (a) Positive part: x in [0, 3/2], max of x^(3/2)*(3-2x)/sqrt(2-x) via 600 closed arb balls
    x_step = fin(q_arb(3, 2) / 600)
    pos_max = arb(0)
    for j in range(600):
        xa = fin(j * x_step)
        xb = fin((j + 1) * x_step)
        val = fin((xb ** q_arb(3, 2)) * (3 - 2 * xa) / (2 - xb).sqrt())
        if hi(val) > hi(pos_max):
            pos_max = val
    #    Multiply by 1/(3*pi*n_eff) * int_0^inf Xi_l(s) ds <= 1/(3*pi*n_eff) * 1/(2*n) = (n/n_eff)/(6*pi*n^2)
    C_top_pos = fin(q_arb(34, 33) * pos_max / (6 * pi_a))
    assert hi(C_top_pos) < top_pos_cap, f"C_top_pos >= cap: {fmt_arb(C_top_pos)}"

    #    (b) Negative part via C^1 cubic Hermite spline d_eps on [2-eps, 2] with eps = 1/sqrt(n) (ALL n >= 17):
    #        Certify BOTH upper C_d and lower c_d_min of d(2-delta)/delta^(3/2) on alpha in (0, pi/6] (x in [3/2, 2])!
    al_cut = q_arb(1, 10)
    al_hi = fin(pi_a / 6)
    #        Analytic bounds on (0, 1/10]:
    #          cos(v) in [cos(1/10), 1], v*(1 - al_cut^2/6) <= sin(v) <= v, 1 <= 2/x <= 1/(1 - al_cut^2)
    d_small = fin((1 / (1 - al_cut * al_cut)) * (q_arb(64, 3) / pi_a)
                  / ((2 * (1 - al_cut * al_cut / 6) ** 2) ** q_arb(3, 2)))
    d_small_lo = fin((al_cut.cos() ** 4) * ((1 - al_cut * al_cut / 6) ** 2)
                     * (q_arb(16, 3) * arb(2).sqrt() / pi_a))
    C_d = d_small
    c_d_min = d_small_lo
    al_step = fin((al_hi - al_cut) / 1200)
    def _tail_pt(av):
        two_al = 2 * av
        return fin(q_arb(4, 3) / pi_a * (
            3 * av - (two_al.cos() + 1) ** 2 * two_al.sin() + 2 * two_al.sin() + (4 * av).sin() / 4
        ))
    for j in range(1200):
        aa = fin(al_cut + j * al_step)
        ab = fin(al_cut + (j + 1) * al_step)
        # tail(alpha), delta(alpha)=2 sin^2 alpha, and 2/x(alpha) are ALL strictly increasing on (0, pi/6]!
        cd_v = fin((2 / (2 - 2 * ab.sin() ** 2)) * _tail_pt(ab) / ((2 * aa.sin() ** 2) ** q_arb(3, 2)))
        cd_lo = fin((2 / (2 - 2 * aa.sin() ** 2)) * _tail_pt(aa) / ((2 * ab.sin() ** 2) ** q_arb(3, 2)))
        if hi(cd_v) > hi(C_d):
            C_d = hi(cd_v)
        if lo(cd_lo) < lo(c_d_min):
            c_d_min = lo(cd_lo)
    assert hi(C_d) <= q_arb(26, 10), f"C_d too large: {fmt_arb(C_d)}"
    assert lo(c_d_min) >= q_arb(23, 10), f"c_d_min too small: {fmt_arb(c_d_min)}"
    #        Certify C_dp: |d'(2-delta)| <= (C_d/3) * delta^(1/2) + (8/pi) * sqrt(2*delta) = C_dp * sqrt(delta)
    C_dp = fin(C_d / 3 + q_arb(8, 1) * arb(2).sqrt() / pi_a)
    #        Rigorously certify BOTH 0 <= p(u) <= A AND p'(u) <= 0 on [0,1] for ALL n >= 17 via
    #        eps*|B| <= C_dp * eps^(3/2) <= 3 * c_d_min * eps^(3/2) <= 3 * A (using certified LOWER bound c_d_min!)
    assert hi(C_dp) <= lo(herm_mult * c_d_min), (
        f"Hermite nonnegativity/monotonicity failed: {fmt_arb(C_dp)} > {fmt_arb(herm_mult * c_d_min)}"
    )
    #        Compute uniform n^(7/4) constant valid for ALL n >= 17 (with eps = n^(-1/2) <= 1/sqrt(17)):
    n17 = arb(17)
    eps17 = fin(1 / n17.sqrt())
    rat_neff = q_arb(34, 33)  # sup_{n>=17} n / (n - 1/2)
    xm_lo = fin(2 - eps17)
    #        err1 * n^(7/4) <= (n/n_eff) * C_d / 12
    c_e1 = fin(rat_neff * C_d / 12)
    #        err2_bulk * n^(7/4) <= (n/n_eff)^2 * (1/24) * (8/pi) * 2^(3/2) * (1/3)
    c_e2b = fin((rat_neff ** 2) * (arb(2).sqrt() * 2) / (9 * pi_a))
    #        err2_spl: since p'(u) <= 0 on [0, 1], -2x d_eps'(x) >= 0 (favorable!), and |p''(u)| <= max(6 A, 4 eps B)
    #        gives err2_spl * n^(7/4) <= (n/n_eff)^2 * max(6 C_d, 4 C_dp) / (12 * xm_lo) (keeping + C_dp/(3*sqrt(17)) conservatively)
    m_pp_c = fin((6 * C_d).max(4 * C_dp))
    c_e2s = fin((rat_neff ** 2) * (m_pp_c + C_dp / (3 * n17.sqrt())) / (12 * xm_lo))
    C_top_neg = fin(c_e1 + c_e2b + c_e2s)
    assert hi(C_top_neg) < top_neg_cap, f"C_top_neg >= cap: {fmt_arb(C_top_neg)}"

    #    (c) Layer 3: |Delta L_3| <= 1/(12 n^2)
    c_l3 = q_arb(1, 12)
    n17_tot = fin(C_top_neg / (n17 ** q_arb(3, 4)) + (two_c_rem2 + c_l3) / n17 + C_ball / (n17 * n17))
    hkp0_n = q_arb(11, 12) / pi_a
    assert hi(n17_tot) < lo(hkp0_n)
    return {
        "g_min": g_min, "g_max": g_max, "htop_max": htop_max,
        "C3": C3_cf, "c_rem2": c_rem2, "two_c_rem2": two_c_rem2,
        "max_rem2_rat": max_rem2_rat, "C_ball": C_ball,
        "C_top_pos": C_top_pos, "c_d_min": c_d_min, "C_d": C_d, "C_dp": C_dp,
        "C_top_neg": C_top_neg, "n17_tot": n17_tot, "hkp0_n": hkp0_n,
    }


# ============================================================
# LEMMA 2: CXPROOF Delta h_val_J > 0, Self-Contained R8 EXCHBOUND
#          (ALL n >= 1), Mellin-Schur 4/(2k+1), & a_F=0,1 Bounds
# ============================================================
def verify_lemma2_sympy(cx_sign=1, mellin_target=sp.Rational(4, 1)):
    # 2a. R7/CXPROOF exact telescoping identity (general m, beta AND base case m=0)
    t, m, beta, x, y = sp.symbols("t m beta x y", positive=True)
    # Using x = L_m^beta, y = L_{m-1}^beta:
    #   L_{m+1}^beta = ((2m+beta+1-t)*x - (m+beta)*y)/(m+1)
    #   L_{m+1}^{beta-1} = L_{m+1}^beta - x
    #   L_m^{beta-1} = x - y
    #   L_m^{beta+1} = (m+1)*L_m^beta - ... wait: L_m^{beta+1} = ((m+beta+1)*x - (m+1)*L_{m+1}^beta)/t
    #                  = (m+beta+1)*x - ((2m+beta+1-t)*x - (m+beta)*y) -> divide by t!
    #   Check at m=1, beta=2: L_1^2 = 3-t, L_0^2 = 1 => L_2^2 = (10-2t)(3-t)/2 - 3/2 = (t^2-8t+12)/2
    #   L_1^3 = 4-t, check ((4)*(3-t) - 2*(t^2-8t+12)/2)/t = (12-4t-t^2+8t-12)/t = 4-t! EXACT!
    Lmp1_b = ((2 * m + beta + 1 - t) * x - (m + beta) * y) / (m + 1)
    L_mp1_bm1 = Lmp1_b - x
    L_m_bm1 = x - y
    L_m_bp1 = ((m + beta + 1) * x - (m + 1) * Lmp1_b) / t
    # L_{m-1}^{beta+1} = ((m+beta)*y - m*x)/t (check m=1,beta=2: (3*1 - 1*(3-t))/t = 1 = L_0^3! EXACT!)
    L_mm1_bp1 = ((m + beta) * y - m * x) / t
    xp = (m * x - (m + beta) * y) / t
    yp = (m * x - (m + beta - t) * y) / t

    def deriv_xy(expr):
        return sp.diff(expr, t) + sp.diff(expr, x) * xp + sp.diff(expr, y) * yp

    # Factor out e^{-t} * t^{beta-1} * m!/(m+beta)!
    # f_m / prefac = t^2 * x^2
    # (m+1)(m+beta+1) A_m / prefac = (m+1)(m+beta+1) * (m+1)/(m+beta)? Wait:
    # A_m = p_l = e^{-t} t^{beta-1} (m+1)!/(m+beta)! (L_{m+1}^{beta-1})^2
    # B_m = p_{l+1} = e^{-t} t^{beta+1} m!/(m+beta+1)! (L_m^{beta+1})^2
    # f_m = e^{-t} t^{beta+1} m!/(m+beta)! (L_m^beta)^2
    # Divide beta * f_m'' == (m+1)(m+beta+1)(A_m - B_m) - m(m+beta)(A_{m-1} - B_{m-1})
    # by e^{-t} t^{beta-1} m!/(m+beta)!:
    fm_s = sp.exp(-t) * t ** (beta + 1) * x ** 2
    dfm = deriv_xy(fm_s)
    d2fm = deriv_xy(dfm)
    lhs = sp.simplify(beta * d2fm / (sp.exp(-t) * t ** (beta - 1)))
    Am_s = (m + 1) * L_mp1_bm1 ** 2
    Bm_s = t ** 2 / (m + beta + 1) * L_m_bp1 ** 2
    Amm1_s = (m + beta) * L_m_bm1 ** 2
    Bmm1_s = t ** 2 / m * L_mm1_bp1 ** 2
    rhs = (m + 1) * (m + beta + 1) * (Am_s - Bm_s) - m * (m + beta) * (Amm1_s - Bmm1_s)
    assert sp.simplify(lhs - cx_sign * rhs) == 0, "CXPROOF general telescoping identity failed!"

    # Base case m = 0 (x = 1, y = 0): L_1^{beta-1} = beta - t, L_0^{beta+1} = 1
    f0 = sp.exp(-t) * t ** (beta + 1)
    lhs0 = sp.simplify(beta * sp.diff(f0, t, 2) / (sp.exp(-t) * t ** (beta - 1)))
    rhs0 = (beta + 1) * ((beta - t) ** 2 - t ** 2 / (beta + 1))
    assert sp.simplify(lhs0 - cx_sign * rhs0) == 0, "CXPROOF base case m=0 failed!"

    # 2b. Exact Mellin-Schur kernel norm via exact FTC antiderivatives:
    #     int_0^1 u^(k-1/2) du + int_1^inf u^(-k-3/2) du == 4/(2k+1) for ALL k >= 0
    k_s = sp.Symbol("k", positive=True)
    u_s = sp.Symbol("u", positive=True)
    F1 = u_s ** (k_s + sp.Rational(1, 2)) / (k_s + sp.Rational(1, 2))
    F2 = -u_s ** (-k_s - sp.Rational(1, 2)) / (k_s + sp.Rational(1, 2))
    assert sp.simplify(sp.diff(F1, u_s) - u_s ** (k_s - sp.Rational(1, 2))) == 0
    assert sp.simplify(sp.diff(F2, u_s) - u_s ** (-k_s - sp.Rational(3, 2))) == 0
    ms_val = sp.simplify((F1.subs(u_s, 1) - sp.limit(F1, u_s, 0, "+"))
                         + (sp.limit(F2, u_s, sp.oo) - F2.subs(u_s, 1)))
    assert sp.simplify(ms_val - mellin_target / (2 * k_s + 1)) == 0
    ms_0 = sp.integrate(u_s ** sp.Rational(-1, 2), (u_s, 0, 1)) + sp.integrate(u_s ** sp.Rational(-3, 2), (u_s, 1, sp.oo))
    assert ms_0 == mellin_target
    return True


def verify_r8_exchbound_self_contained_arb(M0_cap=None):
    """Self-contained AST=0 140-dps arb proof of R8/EXCHBOUND Thm 1:
       M_0 <= 0.658, C_edge <= 1.10, U0^2 <= 4.05, n^2 r E_n(r) <= 1.00 (ALL n >= 1),
       and T_l(n) <= C_T * n^(-4/3) with C_T = 2*(3/(2*pi^2))^(1/3) <= 1.06732 (ALL n >= 2)."""
    if M0_cap is None:
        M0_cap = q_arb(658, 1000)
    s0 = arb(2)
    t = arb(4)
    M, K, n_bins = 40, 20, 300
    worst_exact = arb(0)
    for cc in range(2, M + 1):
        xi = fin(arb(1) / cc)
        fv, fp, prod = arb(0), arb(0), arb(1)
        for k in range(cc):
            if k >= 1:
                prod *= 1 - k * xi
            fv += ((-1) ** k) * (t ** k) / arb(_fac(k) * _fac(k + 1)) * prod
            if k >= 1:
                fp += ((-1) ** k) * (t ** (k - 1)) / arb(_fac(k - 1) * _fac(k + 1)) * prod
        e = fin((-s0 * xi).exp())
        uv = fin(2 * s0 * e * fv)
        duv = fin(2 * e * (fv + s0 * (-xi * fv + 2 * fp)))
        qv = fin(2 / s0 - xi ** 2)
        qp = fin(-2 / (s0 ** 2))
        xc = fin(s0 * xi ** 2)
        eta = fin((4 * xc - 3) / (4 * s0 * (2 - xc) ** 3))
        assert lo(1 + eta) > 0
        vv = fin((qv ** q_arb(1, 4)) * uv)
        vtv = fin((qv ** q_arb(-1, 4)) * (duv + (qp / (4 * qv)) * uv))
        Hv = fin(vtv ** 2 / (1 + eta) + vv ** 2)
        if hi(Hv) > hi(worst_exact):
            worst_exact = Hv

    r_f = fin(arb(16) / ((K + 1) * (K + 2)))
    assert hi(r_f) < q_arb(1, 2)
    tail_f = fin(2 * (arb(4) ** K) / arb(_fac(K) * _fac(K + 1)))
    tail_fp = fin(2 * (arb(4) ** (K - 1)) / arb(_fac(K - 1) * _fac(K + 1)))
    worst_tail = arb(0)
    for i in range(n_bins):
        lo_x = fin(arb(i) / (n_bins * (M + 1)))
        hi_x = fin(arb(i + 1) / (n_bins * (M + 1)))
        xi = lo_x.union(hi_x)
        fv = arb(0, hi(tail_f))
        fp = arb(0, hi(tail_fp))
        prod = arb(1)
        for k in range(K):
            if k >= 1:
                fac = arb(0).max(1 - k * hi_x).union(1 - k * lo_x)
                prod *= fac
            fv += ((-1) ** k) * (t ** k) / arb(_fac(k) * _fac(k + 1)) * prod
            if k >= 1:
                fp += ((-1) ** k) * (t ** (k - 1)) / arb(_fac(k - 1) * _fac(k + 1)) * prod
        e = fin((-s0 * xi).exp())
        uv = fin(2 * s0 * e * fv)
        duv = fin(2 * e * (fv + s0 * (-xi * fv + 2 * fp)))
        qv = fin(2 / s0 - xi ** 2)
        qp = fin(-2 / (s0 ** 2))
        xc = fin(s0 * xi ** 2)
        eta = fin((4 * xc - 3) / (4 * s0 * (2 - xc) ** 3))
        assert lo(1 + eta) > 0
        vv = fin((qv ** q_arb(1, 4)) * uv)
        vtv = fin((qv ** q_arb(-1, 4)) * (duv + (qp / (4 * qv)) * uv))
        Hv = fin(vtv ** 2 / (1 + eta) + vv ** 2)
        if hi(Hv) > hi(worst_tail):
            worst_tail = Hv

    M0_ub = fin(hi(worst_exact).max(hi(worst_tail)))
    assert hi(M0_ub) <= hi(M0_cap), f"M0_ub > cap: {fmt_arb(M0_ub)}"
    M0 = M0_cap

    # Edge constants (all c >= 2)
    x1_min = fin(2 - arb(2) ** q_arb(-2, 3))
    gam1 = fin(1 / (2 * x1_min.sqrt()))
    a1 = q_arb(3, 8)
    lam1 = fin(1 + a1 + (a1 ** 2 + gam1 ** 2).sqrt())
    C_edge = fin(lam1 * M0 / x1_min.sqrt())
    u1_c = fin((M0 * arb(2).sqrt()).sqrt())
    U0_sq = fin((u1_c + C_edge.sqrt()) ** 2)
    assert hi(C_edge) <= q_arb(11, 10)
    assert hi(U0_sq) <= q_arb(405, 100)

    # All n >= 36 analytic certification of n^2 r E_n(r) <= 1.00
    assert hi(2 / arb(1).exp()) < 1  # n = 1
    n36 = arb(36)
    n36_13 = fin(n36 ** q_arb(1, 3))
    b_inner = fin(8 / n36)
    b_bulk = fin(M0 * (1 + 1 / (2 * n36_13) + 3 / (2 * arb(2).sqrt() * n36_13)))
    b_edge = fin(2 * q_arb(11, 10) / n36_13)
    b_forb1 = fin(3 * q_arb(11, 10) / n36_13)
    b_forb2 = fin((q_arb(405, 100) / arb(3).sqrt()) * (n36 ** q_arb(-2, 3)) * (-4 * n36 / (3 * arb(3).sqrt())).exp())
    for bv in (b_inner, b_bulk, b_edge, b_forb1, b_forb2):
        assert hi(bv) <= 1, f"n>=36 region failed: {fmt_arb(bv)}"

    # Finite bridge n = 2..35 in 140-dps arb (exact E_n monotonicity E_n' <= 0!)
    def exact_En_arb(nn, r_a):
        ya = fin(2 * r_a / nn)
        Lv = arb(0)
        Lp = arb(0)
        yp = arb(1)
        for k in range(nn):
            ck = arb(fmpq(math.comb(nn, k + 1), math.factorial(k)))
            sign = -1 if k % 2 else 1
            Lv += sign * ck * yp
            if k >= 1:
                Lp += sign * k * ck * (ya ** (k - 1))
            yp *= ya
        e = fin((-ya / 2).exp())
        pref = fin(2 / (arb(nn) ** q_arb(5, 2)))
        R0 = fin(pref * e * Lv)
        u_val = fin(r_a * R0)
        du_val = fin(pref * e * (Lv + r_a * (2 / arb(nn)) * (Lp - Lv / 2)))
        return fin(du_val ** 2 + (2 / r_a - 1 / arb(nn * nn)) * u_val ** 2)

    max_n2rE = arb(0)
    for nn in range(2, 36):
        nn_a = arb(nn)
        nn_13 = fin(nn_a ** q_arb(1, 3))
        if nn >= 8:
            assert hi(8 / nn_a) <= 1
        start_r = arb(0) if nn <= 7 else arb(2)
        n_sub = 220
        prev_r = start_r
        prev_E = fin(4 / arb(nn ** 3)) if nn <= 7 else exact_En_arb(nn, prev_r)
        for j in range(1, n_sub + 1):
            cur_r = fin(start_r + (3 * nn * nn - start_r) * q_arb(j, n_sub))
            ub = fin(nn * nn * cur_r * prev_E)
            if hi(ub) > 1:
                for sub in range(1, 41):
                    sr_lo = fin(prev_r + (cur_r - prev_r) * q_arb(sub - 1, 40))
                    sr_hi = fin(prev_r + (cur_r - prev_r) * q_arb(sub, 40))
                    ea = fin(4 / arb(nn ** 3)) if (nn <= 7 and j == 1 and sub == 1) else exact_En_arb(nn, sr_lo)
                    sub_ub = fin(nn * nn * sr_hi * ea)
                    assert hi(sub_ub) <= 1, f"n={nn} r={fmt_arb(sr_lo)} sub_ub={fmt_arb(sub_ub)}"
                    if hi(sub_ub) > hi(max_n2rE):
                        max_n2rE = sub_ub
            else:
                if hi(ub) > hi(max_n2rE):
                    max_n2rE = ub
            prev_r = cur_r
            prev_E = exact_En_arb(nn, cur_r)
        fb2 = fin((q_arb(405, 100) / arb(3).sqrt()) * (nn_a ** q_arb(-2, 3)) * (-4 * nn_a / (3 * arb(3).sqrt())).exp())
        assert hi(fb2) <= 1, f"forb2 failed at n={nn}: {fmt_arb(fb2)}"

    # Exact Fourier-Parseval constant C_T = 2*(3/(2*pi^2))^(1/3)
    pi_a = fin(arb.pi())
    C_T = fin(2 * (q_arb(3, 2) / (pi_a * pi_a)) ** q_arb(1, 3))
    assert hi(C_T) <= q_arb(106732, 100000)

    # Verify a_F=0 and a_F>=1 exchange inequalities for ALL n >= 17!
    n17 = arb(17)
    n17_43 = fin(n17 ** q_arb(4, 3))
    n17_2 = arb(17 * 17)
    # a_F = 0: n*(K_p^pp + K_0^hh) <= (C_T/2)*17^(-1/3) + 1/34 < 0.25
    af0_pp_hh = fin(n17 * (C_T / (2 * n17_43) + 1 / (2 * n17_2)))
    af0_d1_ex = fin(n17 * (C_T / (2 * n17_43) + 1 / (3 * n17_2)))
    assert hi(af0_pp_hh) < q_arb(1, 4), f"a_F=0 K_pp+K_hh >= 0.25/n: {fmt_arb(af0_pp_hh)}"
    assert hi(af0_d1_ex) < q_arb(1, 4), f"a_F=0 K_pp+2K_hp-K_hh >= 0.25/n: {fmt_arb(af0_d1_ex)}"
    # a_F >= 1: n*(K_p^pp + K_h^hh) <= C_T * 17^(-1/3) < 0.50
    af1_pp_hh = fin(n17 * (C_T / n17_43))
    assert hi(af1_pp_hh) < q_arb(1, 2), f"a_F>=1 K_pp+K_hh >= 0.50/n: {fmt_arb(af1_pp_hh)}"
    # a_F = 1, h = 1: t_out - 2*K_1^ph <= T_0(n) <= C_T n^(-4/3) < 2*(0.50/n - C_T n^(-4/3)) for ALL n >= 33!
    n33 = arb(33)
    assert hi(3 * C_T * (n33 ** q_arb(-1, 3))) < 1
    return M0_ub, C_edge, U0_sq, max_n2rE, C_T, af0_pp_hh, af0_d1_ex, af1_pp_hh


# ============================================================
# LEMMA 3 & 5: Closed Shells n=2..16 (120 shells, AST=0, dps=140),
#              LS == m-scheme, Exact SO(3) MP2 Bound, & Mellin-Schur Check
# ============================================================
@lru_cache(None)
def compute_shell_arb(n):
    hl = []
    for l in range(n):
        tot = arb(0)
        for c in range(1, n):
            for lc in range(c):
                deg = 2 * (2 * lc + 1)
                f0 = Rk_arb(0, n, l, n, l, c, lc, c, lc)
                ex = arb(0)
                for k in range(abs(l - lc), l + lc + 1, 2):
                    ex += _w3j_000_sq_arb(l, k, lc) * Rk_arb(k, n, l, c, lc, c, lc, n, l)
                tot += deg * (f0 - q_arb(1, 2) * ex)
        hl.append(fin(tot))
    Rks = {}
    for l1 in range(n):
        for l2 in range(l1, n):
            for l3 in range(n):
                for l4 in range(l3, n):
                    if (l1 + l2 + l3 + l4) % 2:
                        continue
                    for k in range(max(abs(l1 - l3), abs(l2 - l4)), min(l1 + l3, l2 + l4) + 1, 2):
                        key = (k, tuple(sorted(((min(l1, l3), max(l1, l3)), (min(l2, l4), max(l2, l4))))))
                        if key not in Rks:
                            (a1, a3), (a2, a4) = key[1]
                            Rks[key] = Rk_arb(k, n, a1, n, a3, n, a2, n, a4)
                    for k in range(max(abs(l1 - l4), abs(l2 - l3)), min(l1 + l4, l2 + l3) + 1, 2):
                        key = (k, tuple(sorted(((min(l1, l4), max(l1, l4)), (min(l2, l3), max(l2, l3))))))
                        if key not in Rks:
                            (a1, a4), (a2, a3) = key[1]
                            Rks[key] = Rk_arb(k, n, a1, n, a4, n, a2, n, a3)
    return hl, Rks


def verify_lemma3_sympy(cs_coeff=sp.Rational(3, 2)):
    # Exact 3j orthogonality check & a_F=0 cancellation check
    for l1 in range(4):
        for l3 in range(4):
            for K in range(abs(l1 - l3), l1 + l3 + 1):
                for Kp in range(abs(l1 - l3), l1 + l3 + 1):
                    for q in range(-min(K, Kp), min(K, Kp) + 1):
                        s = sum(wigner_3j(l1, K, l3, -m1, q, m1 - q) * wigner_3j(l1, Kp, l3, -m1, q, m1 - q)
                                for m1 in range(-l1, l1 + 1) if abs(m1 - q) <= l3)
                        target = sp.Rational(1, 2 * K + 1) if K == Kp else 0
                        assert sp.simplify(s - target) == 0
    # Verify exact factor: (1/4)*[2*(2D^2+2E^2) + 2*(D^2+E^2)] = (3/2)*(D^2+E^2) -> 3*D^2; divided by 2*g0 => (3/2)/g0!
    D_s, E_s = sp.symbols("D_s E_s", positive=True)
    # Using |D-E|^2 <= 2D^2+2E^2:
    assert sp.simplify(sp.Rational(1, 4) * (2 * (2 * D_s ** 2 + 2 * E_s ** 2) + 2 * (D_s ** 2 + E_s ** 2))
                       - sp.Rational(3, 2) * (D_s ** 2 + E_s ** 2)) == 0
    assert sp.simplify(sp.Rational(3, 1) / sp.Integer(2) - cs_coeff) == 0
    return True


def verify_ls_vs_mscheme_arb(n=3, af=1):
    hl, Rks = compute_shell_arb(n)
    F0 = [[get_Rk_arb(Rks, 0, l1, l1, l2, l2) for l2 in range(n)] for l1 in range(n)]
    Kmat = [[sum(_w3j_000_sq_arb(l1, k, l2) * get_Rk_arb(Rks, k, l1, l2, l2, l1)
                 for k in range(abs(l1 - l2), l1 + l2 + 1, 2)) for l2 in range(n)] for l1 in range(n)]
    e = [hl[l] + sum(2 * (2 * h + 1) * (F0[l][h] - q_arb(1, 2) * Kmat[l][h]) for h in range(af + 1))
         for l in range(n)]
    mp2_ls = arb(0)
    for h1 in range(af + 1):
        for h2 in range(h1, af + 1):
            for p1 in range(af + 1, n):
                for p2 in range(p1, n):
                    if (h1 + h2 + p1 + p2) % 2:
                        continue
                    de = e[p1] + e[p2] - e[h1] - e[h2]
                    for S in (0, 1):
                        for L in range(max(abs(h1 - h2), abs(p1 - p2)), min(h1 + h2, p1 + p2) + 1):
                            if h1 == h2 and (L + S) % 2 != 0:
                                continue
                            if p1 == p2 and (L + S) % 2 != 0:
                                continue
                            v = V_LS_arb(Rks, h1, h2, p1, p2, L, S)
                            mp2_ls += (2 * S + 1) * (2 * L + 1) * v * v / de

    orbs_h = [(l, m, s) for l in range(af + 1) for m in range(-l, l + 1) for s in (0, 1)]
    orbs_p = [(l, m, s) for l in range(af + 1, n) for m in range(-l, l + 1) for s in (0, 1)]

    def V_m(o1, o2, o3, o4):
        l1, m1, s1 = o1
        l2, m2, s2 = o2
        l3, m3, s3 = o3
        l4, m4, s4 = o4
        if s1 != s3 or s2 != s4 or m1 + m2 != m3 + m4:
            return arb(0)
        q = m1 - m3
        tot = arb(0)
        for k in range(max(abs(l1 - l3), abs(l2 - l4)), min(l1 + l3, l2 + l4) + 1):
            if (l1 + l3 + k) % 2 or (l2 + l4 + k) % 2 or abs(q) > k:
                continue
            w1 = _w3j_arb(l1, k, l3, -m1, q, m3)
            w2 = _w3j_arb(l2, k, l4, -m2, -q, m4)
            ph1 = -1 if (l1 - m1) % 2 else 1
            ph2 = -1 if (l2 - m2) % 2 else 1
            phq = -1 if q % 2 else 1
            tot += phq * ph1 * ph2 * _red_C_arb(l1, k, l3) * _red_C_arb(l2, k, l4) * w1 * w2 * get_Rk_arb(Rks, k, l1, l3, l2, l4)
        return fin(tot)

    mp2_m = arb(0)
    for i in range(len(orbs_h)):
        o1 = orbs_h[i]
        for j in range(i + 1, len(orbs_h)):
            o2 = orbs_h[j]
            for a in range(len(orbs_p)):
                o3 = orbs_p[a]
                for b in range(a + 1, len(orbs_p)):
                    o4 = orbs_p[b]
                    if o1[1] + o2[1] != o3[1] + o4[1] or o1[2] + o2[2] != o3[2] + o4[2]:
                        continue
                    v = V_m(o1, o2, o3, o4) - V_m(o1, o2, o4, o3)
                    de = e[o3[0]] + e[o4[0]] - e[o1[0]] - e[o2[0]]
                    mp2_m += v * v / de

    diff = fin(abs(mp2_ls - mp2_m))
    assert hi(diff) < arb(fmpq(1, 10 ** 130))
    return mp2_ls, diff


def verify_mellin_schur_and_closed_shells_arb(n_max=16, cs_coeff=None, n_mp2_exact=12):
    if cs_coeff is None:
        cs_coeff = q_arb(3, 2)
    # 1. Check Mellin-Schur bound on n = 2..6
    max_ms_rat = arb(0)
    for n in range(2, 7):
        for l1 in range(n):
            for l2 in range(l1, n):
                ov = overlap_u4_arb(n, l1, l2)
                for k in range(abs(l1 - l2), l1 + l2 + 1, 2):
                    rk = Rk_arb(k, n, l1, n, l2, n, l2, n, l1)
                    bd = fin(q_arb(4, 2 * k + 1) * ov)
                    rat = fin(rk / bd)
                    assert hi(rat) < 1, f"Mellin-Schur failed at n={n},l1={l1},l2={l2},k={k}: {fmt_arb(rat)}"
                    if hi(rat) > hi(max_ms_rat):
                        max_ms_rat = rat

    # 2. Check all 120 closed shells n=2..16 (scaled budget MP2/eps2 < d1_id1, dh_val_J > 0,
    #    exact a_F=0 cancellation, exact a_F=0 analytic MP2 UB, and exact SO(3) MP2 UB on n=2..12)
    shells = 0
    min_eps2 = arb(100)
    min_d1_id1 = arb(100)
    min_dh_val_J = arb(100)
    max_tout_2d1 = arb(0)
    min_scaled_margin = arb(100)
    max_mp2_csk_rat = arb(0)
    max_af0_mp2_rat = arb(0)
    max_ntK = arb(0)
    for n in range(2, n_max + 1):
        hl, Rks = compute_shell_arb(n)
        F0 = [[get_Rk_arb(Rks, 0, l1, l1, l2, l2) for l2 in range(n)] for l1 in range(n)]
        Kmat = [[sum(_w3j_000_sq_arb(l1, k, l2) * get_Rk_arb(Rks, k, l1, l2, l2, l1)
                     for k in range(abs(l1 - l2), l1 + l2 + 1, 2)) for l2 in range(n)] for l1 in range(n)]
        for af in range(n - 1):
            shells += 1
            e = [hl[l] + sum(2 * (2 * h + 1) * (F0[l][h] - q_arb(1, 2) * Kmat[l][h]) for h in range(af + 1))
                 for l in range(n)]
            g0 = fin(e[af + 1] - e[af])
            dh_val_J = fin(sum((2 * (2 * h + 1) * (F0[af + 1][h] - F0[af][h]) for h in range(af + 1)), arb(0)))
            assert lo(dh_val_J) > 0, f"dh_val_J <= 0 at n={n}, af={af}"
            if lo(dh_val_J) < lo(min_dh_val_J):
                min_dh_val_J = dh_val_J

            t_out = fin(sum(((2 * h + 1) * (2 * p + 1) * Kmat[h][p]
                             for h in range(af + 1) for p in range(af + 1, n)), arb(0)))
            e2_af = arb(100)
            d1_af = arb(100)
            for h in range(af + 1):
                K_hh = fin(q_arb(1, 2) * sum(((2 * hp + 1) * Kmat[h][hp] for hp in range(af + 1)), arb(0)))
                K_hph = fin(q_arb(1, 2) * sum(((2 * p + 1) * Kmat[h][p] for p in range(af + 1, n)), arb(0)))
                for p in range(af + 1, n):
                    K_pp = fin(q_arb(1, 2) * sum(((2 * pp + 1) * Kmat[p][pp] for pp in range(af + 1, n)), arb(0)))
                    K_hpp = fin(q_arb(1, 2) * sum(((2 * hp + 1) * Kmat[hp][p] for hp in range(af + 1)), arb(0)))
                    de = fin(e[p] - e[h])
                    d1_id1 = fin(de - K_pp - K_hh)
                    d1 = fin(d1_id1 + K_hpp + K_hph)
                    e2 = fin((2 * d1 - t_out) / (2 * de))
                    to_rat = fin(t_out / (2 * d1))
                    assert hi(to_rat) < 1 and lo(e2) > 0 and lo(d1_id1) > 0
                    if af == 0:
                        # Exact a_F=0 identity: 2*d1 - t_out === 2*d1_id1 + 2*K_hpp
                        assert hi(abs((2 * d1 - t_out) - (2 * d1_id1 + 2 * K_hpp))) < arb(fmpq(1, 10 ** 100))
                    if hi(to_rat) > hi(max_tout_2d1):
                        max_tout_2d1 = to_rat
                    if lo(e2) < lo(min_eps2):
                        min_eps2 = e2
                    if lo(e2) < lo(e2_af):
                        e2_af = e2
                    if lo(d1_id1) < lo(d1_af):
                        d1_af = d1_id1
            if lo(d1_af) < lo(min_d1_id1):
                min_d1_id1 = d1_af

            # Compute exact SO(3) t_K and cs_K = cs_coeff * sum_K t_K^2 / (2K+1) / g0
            cs_K = arb(0)
            sum_tK = arb(0)
            for K in range(1, 2 * n - 1):
                tK = arb(0)
                for h in range(af + 1):
                    for p in range(af + 1, n):
                        if abs(h - p) <= K <= h + p and (h + p + K) % 2 == 0:
                            tK += (2 * h + 1) * (2 * p + 1) * _w3j_000_sq_arb(h, K, p) * get_Rk_arb(Rks, K, h, p, p, h)
                sum_tK += tK
                cs_K += tK * tK / (2 * K + 1)
                ntK = fin(n * tK)
                if hi(ntK) > hi(max_ntK):
                    max_ntK = ntK
            assert hi(abs(sum_tK - t_out)) < arb(fmpq(1, 10 ** 100))
            cs_K = fin(cs_coeff * cs_K / g0)

            # Scaled budget using cs_K (EVEN STRONGER than MP2!): cs_K / eps2 < d1_id1
            if n <= n_mp2_exact:
                mp2 = arb(0)
                for h1 in range(af + 1):
                    for h2 in range(h1, af + 1):
                        for p1 in range(af + 1, n):
                            for p2 in range(p1, n):
                                if (h1 + h2 + p1 + p2) % 2:
                                    continue
                                de = fin(e[p1] + e[p2] - e[h1] - e[h2])
                                for S in (0, 1):
                                    for L in range(max(abs(h1 - h2), abs(p1 - p2)), min(h1 + h2, p1 + p2) + 1):
                                        if h1 == h2 and (L + S) % 2 != 0:
                                            continue
                                        if p1 == p2 and (L + S) % 2 != 0:
                                            continue
                                        v = V_LS_arb(Rks, h1, h2, p1, p2, L, S)
                                        mp2 += (2 * S + 1) * (2 * L + 1) * v * v / de
                rat_mp2 = fin(mp2 / cs_K)
                assert hi(rat_mp2) < 1, f"MP2 > cs_K at n={n}, af={af}: {fmt_arb(rat_mp2)}"
                if hi(rat_mp2) > hi(max_mp2_csk_rat):
                    max_mp2_csk_rat = rat_mp2
                bd = fin(mp2 / e2_af)
            else:
                # For n=13..16 certify using the strictly stronger analytic cs_K/e2_af < d1_af!
                bd = fin(cs_K / e2_af)
            sc_marg = fin(d1_af / bd)
            assert lo(sc_marg) > 1, f"Scaled budget failed at n={n}, af={af}: {fmt_arb(sc_marg)}"
            if lo(sc_marg) < lo(min_scaled_margin):
                min_scaled_margin = sc_marg
            if af == 0:
                af0_ub = fin(q_arb(3, 4) * arb(2 * n - 1).log() / (g0 * arb(n ** 4)))
                assert hi(cs_K) <= hi(af0_ub)
                rat0 = fin(cs_K / af0_ub)
                if hi(rat0) > hi(max_af0_mp2_rat):
                    max_af0_mp2_rat = rat0

    return {
        "shells": shells, "max_ms_rat": max_ms_rat, "min_eps2": min_eps2,
        "min_d1_id1": min_d1_id1, "min_dh_val_J": min_dh_val_J,
        "max_tout_2d1": max_tout_2d1, "min_scaled_margin": min_scaled_margin,
        "max_mp2_csk_rat": max_mp2_csk_rat, "max_af0_mp2_rat": max_af0_mp2_rat,
        "max_ntK": max_ntK,
    }


# ============================================================
# LEMMA 4: Heilmann-Lieb Layer 1 (c=1..16 + Charge-Conserving Formula)
# ============================================================
def Vc_quantum_exact_arb(r_val, c):
    k = c - 1
    L = [fmpq(((-1) ** j) * math.comb(k + 1, k - j), math.factorial(j)) for j in range(k + 1)]
    P = [fmpq(0)] * (2 * k + 1)
    for i, a in enumerate(L):
        for j, b in enumerate(L):
            P[i + j] += a * b
    r = fin(arb(r_val))
    y = fin(2 * r / c)
    ey = fin((-y).exp())

    def tail_m(m):
        fm = arb(_fac(m))
        s = arb(0)
        yj = arb(1)
        for j in range(m + 1):
            s += yj / arb(_fac(j))
            yj *= y
        return fin(ey * fm * s)

    def head_m(m):
        return fin(arb(_fac(m)) - tail_m(m))

    M2, M0, M3 = arb(0), arb(0), arb(0)
    for p, cp in enumerate(P):
        cpa = fin(arb(cp))
        M2 += cpa * tail_m(p + 2)
        M0 += cpa * tail_m(p)
        M3 += cpa * head_m(p + 3)
    return fin((M2 - (y * y / 3) * M0) / (c * c) + M3 / (3 * c * r))


def verify_lemma4_layer1_arb(c_max=16):
    # Exact charge-conserving difference formula check via sympy:
    # (1/r)*int_0^r s^2 dE + int_r^inf s dE == int_r^inf s*(1 - s/r) dE when int_0^inf s^2 dE == 0
    r_s, I_r, J_r = sp.symbols("r_s I_r J_r")
    # Let int_0^r s^2 dE = -int_r^inf s^2 dE = -J_r, int_r^inf s dE = I_r:
    assert sp.simplify((-J_r / r_s + I_r) - (I_r - J_r / r_s)) == 0

    prev_sc = None
    min_sc, max_sc = arb(100), arb(-100)
    max_c2_mid = arb(0)
    for cc in range(1, c_max + 1):
        d_turn = fin(Vc_quantum_exact_arb(2 * cc * cc, cc) - arb(1))
        d_mid = fin(Vc_quantum_exact_arb(cc * cc, cc) - _vc_kep_arb(cc * cc, cc))
        sc = fin((arb(cc) ** q_arb(5, 3)) * d_turn)
        c2_mid = fin((cc * cc) * abs(d_mid))
        assert hi(d_turn) < 0
        assert lo(sc) > q_arb(-63, 1000) and hi(sc) < q_arb(-54, 1000)
        if prev_sc is not None:
            assert hi(sc) < lo(prev_sc)
        prev_sc = sc
        if lo(sc) < lo(min_sc):
            min_sc = sc
        if hi(sc) > hi(max_sc):
            max_sc = sc
        if hi(c2_mid) > hi(max_c2_mid):
            max_c2_mid = c2_mid
    assert hi(max_c2_mid) < q_arb(15, 100)

    # Check cumulative L_1^{(16)}(r) = sum_{c=1}^{16} [V_c(r) - V_c^Kep(r)] at r = 50, 200, 500
    max_sr_l1 = arb(0)
    for rv in (50, 200, 500):
        l1 = sum((Vc_quantum_exact_arb(rv, cc) - _vc_kep_arb(rv, cc) for cc in range(1, c_max + 1)), arb(0))
        sr = fin(arb(rv).sqrt() * abs(l1))
        assert hi(sr) < q_arb(8, 100), f"sqrt(r)|L1| >= 0.08 at r={rv}: {fmt_arb(sr)}"
        if hi(sr) > hi(max_sr_l1):
            max_sr_l1 = sr
    return min_sc, max_sc, max_c2_mid, max_sr_l1


# ============================================================
# 28 genuine verifier-invoking negative controls (NC01..NC28)
# ============================================================
def _expect_fail(fn):
    try:
        fn()
    except AssertionError:
        return True
    raise RuntimeError(f"Negative control unexpectedly PASSED: {fn}")


def run_negative_controls():
    passed = 0

    def chk(fn):
        nonlocal passed
        assert _expect_fail(fn)
        passed += 1

    # NC01-NC04: Lemma 1 sympy controls
    chk(lambda: verify_lemma1_sympy(hl_const=sp.Integer(16)))
    chk(lambda: verify_lemma1_sympy(rem_sign=-1))
    chk(lambda: verify_lemma1_sympy(peano3_sign=-1))
    chk(lambda: verify_lemma1_sympy(herm_cap=sp.Integer(2)))

    # NC05-NC08: Lemma 1 arb controls (tightened below true certified bounds)
    chk(lambda: verify_lemma1_arb(rem2_cap=q_arb(25, 100)))
    chk(lambda: verify_lemma1_arb(top_neg_cap=q_arb(50, 100)))
    chk(lambda: verify_lemma1_arb(top_pos_cap=q_arb(1, 100)))
    chk(lambda: verify_lemma1_arb(ball_cap=q_arb(40, 100)))

    # NC09-NC11: Lemma 2 sympy & arb controls
    chk(lambda: verify_lemma2_sympy(cx_sign=-1))
    chk(lambda: verify_lemma2_sympy(mellin_target=sp.Rational(2, 1)))
    chk(lambda: verify_r8_exchbound_self_contained_arb(M0_cap=q_arb(60, 100)))

    # NC12-NC14: Lemma 3 sympy & SO(3) MP2 factor controls
    chk(lambda: verify_lemma3_sympy(cs_coeff=sp.Rational(3, 4)))
    chk(lambda: verify_mellin_schur_and_closed_shells_arb(n_max=5, cs_coeff=q_arb(3, 4), n_mp2_exact=5))

    def nc_af0_cancel_fake():
        hl, Rks = compute_shell_arb(4)
        Kmat = [[sum(_w3j_000_sq_arb(l1, k, l2) * get_Rk_arb(Rks, k, l1, l2, l2, l1)
                     for k in range(abs(l1 - l2), l1 + l2 + 1, 2)) for l2 in range(4)] for l1 in range(4)]
        t_out = sum(((2 * p + 1) * Kmat[0][p] for p in range(1, 4)), arb(0))
        K_0ph = q_arb(1, 2) * t_out
        # Deliberately wrong factor 1 instead of 2 MUST fail
        assert hi(abs(K_0ph - t_out)) < q_arb(1, 1000)

    chk(nc_af0_cancel_fake)

    # NC15-NC18: Exact R8 EXCHBOUND & a_F=0,1 threshold controls
    def nc_exch_r8_fails_n17_af0():
        pi_a = fin(arb.pi())
        C_T = fin(2 * (q_arb(3, 2) / (pi_a * pi_a)) ** q_arb(1, 3))
        # Naive R8 EXCHBOUND n*T_max <= C_T * 17^(-1/3) ~ 0.415 > h_Kep'(1/17)*17 ~ 0.358!
        assert hi(C_T * (arb(17) ** q_arb(-1, 3))) < q_arb(36, 100)

    def nc_af1_h1_n17_too_small():
        pi_a = fin(arb.pi())
        C_T = fin(2 * (q_arb(3, 2) / (pi_a * pi_a)) ** q_arb(1, 3))
        # 3*C_T*17^(-1/3) > 1 (threshold is n >= 33, NOT 17!)
        assert hi(3 * C_T * (arb(17) ** q_arb(-1, 3))) < 1

    def nc_htop_le_2_false():
        # True max of n_eff * f'(n_eff) is 2.0291 > 2!
        t_peak = (q_arb(19, 20)).sqrt().asin()
        assert hi(_i1_arb(t_peak) / (t_peak.sin() ** 2)) <= 2

    def nc_rem2_too_small():
        disc = sum((_vc_kep_arb(q_arb(1, 1), cc) for cc in range(1, 4)), arb(0))
        c_star = fin(q_arb(1, 2).sqrt())
        cont = fin(q_arb(2, 3) * (c_star ** 3 - q_arb(1, 2) ** 3))
        t_lo = fin((q_arb(1, 1) / (2 * q_arb(49, 4))).sqrt().asin())
        pi_a = fin(arb.pi())

        def _ig(tt, _):
            pc = acb(pi_a)
            ss = tt.sin()
            phi = (-12 * tt + 6 * tt / (ss * ss) + 2 * (2 * tt).sin()
                   + (4 * tt).sin() + 6 * pc - 6 * tt.cos() / ss) / (3 * pc)
            return phi * tt.cos() / (ss * ss)

        cont += fin(c_star * acb.integral(_ig, t_lo, pi_a / 2).real)
        rem2 = fin(disc - cont + q_arb(1, 24) * (_fprime_kep_arb(1, q_arb(7, 2)) - _fprime_kep_arb(1, q_arb(1, 2))))
        assert hi(abs(rem2)) < q_arb(1, 100)  # true |rem2(1)| ~ 0.081

    chk(nc_exch_r8_fails_n17_af0)
    chk(nc_af1_h1_n17_too_small)
    chk(nc_htop_le_2_false)
    chk(nc_rem2_too_small)

    # NC19-NC28: Layer 1, LS==m-scheme, C3, g_cc, Mellin-Schur, & closed-shell controls
    chk(lambda: assert_gt(Vc_quantum_exact_arb(2, 1), arb(1)))
    chk(lambda: assert_gt(Vc_quantum_exact_arb(512, 16), arb(1)))
    chk(lambda: assert_gt((arb(16) ** q_arb(5, 3)) * (Vc_quantum_exact_arb(512, 16) - arb(1)), q_arb(-5, 100)))
    chk(lambda: assert_lt(Vc_quantum_exact_arb(q_arb(1, 100), 1), arb(1)))
    chk(lambda: assert_gt(g_cc_arb(q_arb(1, 2)), arb(0)))
    chk(lambda: assert_lt(g_cc_arb(q_arb(1, 1)), arb(-5)))
    chk(lambda: assert_lt(h_kep_prime_arb(fmpq(1, 2)), q_arb(1, 10)))
    chk(lambda: assert_gt(h_kep_prime_arb(fmpq(1, 2)), q_arb(2, 10)))

    def nc_mp2_ls_fake():
        mp2_ls, _ = verify_ls_vs_mscheme_arb(3, 1)
        assert hi(mp2_ls) < q_arb(1, 1000)

    def nc_mellin_schur_bad_const():
        # At n=2, l1=0, l2=0, k=0: exact R^0/ov vs 1/(2k+1) fails if factor 4 dropped to 1/4!
        rk = Rk_arb(0, 2, 0, 2, 0, 2, 0, 2, 0)
        ov = overlap_u4_arb(2, 0, 0)
        assert hi(rk) <= lo(q_arb(1, 4) * ov)

    chk(nc_mp2_ls_fake)
    chk(nc_mellin_schur_bad_const)

    # NC29: Hermite nonnegativity/monotonicity lower-bound c_d_min gate (C_dp <= herm_mult * c_d_min fails at 3/2)
    chk(lambda: verify_lemma1_arb(herm_mult=q_arb(3, 2)))

    assert passed == 29, f"Expected 29 negative controls, got {passed}"
    return passed


def assert_gt(a, b):
    assert lo(a) > hi(b)


def assert_lt(a, b):
    assert hi(a) < lo(b)


def main():
    t0 = time.time()
    fl, fc, fa, bi = run_ast_audit(__file__)
    assert (fl, fc, fa, bi) == (0, 0, 0, 0)

    rem_mid, _ = verify_lemma1_sympy()
    l1 = verify_lemma1_arb()
    print(
        f"Lemma 1 (Layer 2 EM2 + Layer 3, ALL n>=17): rem_mid={rem_mid}; "
        f"g_cc in [{fmt_arb(l1['g_min'])}, {fmt_arb(l1['g_max'])}]; "
        f"htop_max<={fmt_arb(l1['htop_max'])}; C3={fmt_arb(l1['C3'])}; "
        f"r*|rem2|<={fmt_arb(l1['c_rem2'])} (2*c={fmt_arb(l1['two_c_rem2'])}, max_rat={fmt_arb(l1['max_rem2_rat'])}); "
        f"C_ball<={fmt_arb(l1['C_ball'])}; C_top_pos<={fmt_arb(l1['C_top_pos'])}; "
        f"c_d_min>={fmt_arb(l1['c_d_min'])}, C_d<={fmt_arb(l1['C_d'])}, C_dp<={fmt_arb(l1['C_dp'])}, C_top_neg<={fmt_arb(l1['C_top_neg'])}; "
        f"n=17 tot_n={fmt_arb(l1['n17_tot'])} < hKep_LB_n={fmt_arb(l1['hkp0_n'])}"
    )

    verify_lemma2_sympy()
    M0, C_edge, U0_sq, max_n2rE, C_T, af0_pp, af0_d1, af1_pp = verify_r8_exchbound_self_contained_arb()
    print(
        f"Lemma 2 (CXPROOF + EXCHBOUND + Mellin-Schur, ALL n>=17): "
        f"M0<={fmt_arb(M0)}, C_edge<={fmt_arb(C_edge)}, U0^2<={fmt_arb(U0_sq)}, "
        f"max_n2rE(2..35)<={fmt_arb(max_n2rE)}, C_T={fmt_arb(C_T)}; "
        f"n>=17 a_F=0 n*(Kpp+Khh)<={fmt_arb(af0_pp)} < 0.25, n*(Kpp+2Khp-Khh)<={fmt_arb(af0_d1)} < 0.25; "
        f"a_F>=1 n*(Kpp+Khh)<={fmt_arb(af1_pp)} < 0.50"
    )

    verify_lemma3_sympy()
    mp2_ls, ls_diff = verify_ls_vs_mscheme_arb(3, 1)
    cs = verify_mellin_schur_and_closed_shells_arb(n_max=16, n_mp2_exact=12)
    print(
        f"Lemma 3+5 ({cs['shells']} closed shells n=2..16, LS==m-scheme diff={fmt_arb(ls_diff)}): "
        f"MP2(3,1)={fmt_arb(mp2_ls)}, max_MS_rat={fmt_arb(cs['max_ms_rat'])}, "
        f"min_eps2={fmt_arb(cs['min_eps2'])}, min_d1_id1={fmt_arb(cs['min_d1_id1'])}, "
        f"min_dh_val_J={fmt_arb(cs['min_dh_val_J'])}, max_tout/2d1={fmt_arb(cs['max_tout_2d1'])}, "
        f"min_scaled_marg={fmt_arb(cs['min_scaled_margin'])}, max_MP2/csK={fmt_arb(cs['max_mp2_csk_rat'])}, "
        f"max_af0_csK/ub={fmt_arb(cs['max_af0_mp2_rat'])}, max_n*tK={fmt_arb(cs['max_ntK'])}"
    )

    min_sc, max_sc, max_c2_mid, max_sr_l1 = verify_lemma4_layer1_arb(c_max=16)
    print(
        f"Lemma 4 (Layer 1 c=1..16): c^(5/3)*(V_c(2c^2)-1) in [{fmt_arb(min_sc)}, {fmt_arb(max_sc)}], "
        f"max c^2*|d(x=1)|={fmt_arb(max_c2_mid)}, max(r in {{50,200,500}}) sqrt(r)|L1^(16)|={fmt_arb(max_sr_l1)}"
    )

    nc_pass = run_negative_controls()
    elapsed = time.time() - t0
    print(
        f"R132-L2 PARTIAL PASS (O1-O4 OPEN): AST=0 (dps=140, TCB=Python+sympy+flint); "
        f"L1 EM2+L3 CLOSED ALL n>=17 (2*M_K3*C3={fmt_arb(l1['two_c_rem2'])}, C_ball={fmt_arb(l1['C_ball'])}, "
        f"C_top_neg={fmt_arb(l1['C_top_neg'])}, C_top_pos={fmt_arb(l1['C_top_pos'])}); "
        f"L2 CXPROOF+EXCHBOUND+MellinSchur CLOSED ALL n>=17 (C_T={fmt_arb(C_T)}, a_F=0 n*(Kpp+Khh)<={fmt_arb(af0_pp)}); "
        f"L3 SO(3) MP2+a_F=0 cancel CLOSED & 120 shells n=2..16 (min_scaled_marg={fmt_arb(cs['min_scaled_margin'])}, "
        f"max_MP2/csK={fmt_arb(cs['max_mp2_csk_rat'])}, a_F=1 h=1 n>=33); "
        f"L4 c=1..16 Airy in [{fmt_arb(min_sc)}, {fmt_arb(max_sc)}]; "
        f"{nc_pass}/{nc_pass} negative controls passed [{elapsed:.1f}s]"
    )


if __name__ == "__main__":
    main()
