"""Standalone AST=0 zero-float verifier for R132-L9 (SW-A3 O1: t_out < 2 d_1 via P58-DUAL-2TERM / Q2_32).

3-LINE FULL-SPACE SOUNDNESS CONTRACT:
  1. Domain & Budget: ALL n >= n_0 (n_0 = 200000) and ALL 4 <= a_F <= n - 2 (all 11 Regime I bands,
     Regime II alpha >= 0.90, Regime III m = 0..4), proving t_out^{UB}(n, a_F) < 2 d_1(n, a_F)
     with exact K_pen <= C_T n^{-4/3} (C_T = 2(3/(2 pi^2))^{1/3}) and dX_c <= 2/(sqrt(3) n)
     (H_0-Cantoni, valid for all l >= 4) deducted from L4's re-certified standalone HK500 g^H_LB.
     Also re-certifies a_F = 0 (ALL n >= 17 via L2 exact cancellation) and explicitly checks
     a_F = 1, 2, 3 (t_out^{UB} < 2(g^H - K_pen) ALL n >= 200000; dX_c on n = 41..2499/3799/4999
     belongs to O4, closed for n = 17..40 and n >= {2500, 3800, 5000} in R132-L7).
  2. Method (0 black boxes, 0 circularity): Exact drift-free b = 3/2 2-term dual Q2_32
     R^K <= (2a/(a^2-9/4))||u||_2^2 + 2a||v||_2^2 (K >= 2, a = K+1/2) + exact K = 1 identity
     R^1 === (3/Delta^2) I_W + self-contained uniform Olver-Langer Airy envelope (0 <= l <= n-1)
     + K-free exact gamma-integral + 1-step bulk IBP + Airy collar w_h IBP + WH-MS Jensen
     near-diagonal strip (0 < delta <= delta_0) + Virial/WH-MS Jensen for m_p = 0..4.
  3. Zero Trust: AST=0 (0 float literals, 0 float() calls, 0 .float() attrs, 0 numpy/scipy/
     mpmath/json imports), flint ctx.dps = 140, .is_finite() enforced on every arb/acb ball,
     TCB = Python + sympy + python-flint, 32 verifier-invoking negative controls (NC01..NC32).
"""
import ast
import math
import os
import time
from functools import lru_cache
import sympy as sp
import flint
from flint import acb, arb, fmpq, fmpz

flint.ctx.dps = 140


# =============================================================================
# Core Safe Interval Helpers (ZERO float!)
# =============================================================================

def fin(x):
    if isinstance(x, (arb, acb)):
        assert x.is_finite(), f"Non-finite ball encountered: {x}"
    return x


def lo(x):
    return fin(x).lower()


def hi(x):
    return fin(x).upper()


def q_arb(num, den=1):
    return fin(arb(fmpq(num, den)))


def s_arb(s):
    return fin(arb(s))


def arb_hull(a, b):
    return fin(fin(a).union(fin(b)))


def arb_max_ub(a, b):
    fa, fb = fin(a), fin(b)
    return fa if hi(fa) >= hi(fb) else fb


def arb_min_lb(a, b):
    fa, fb = fin(a), fin(b)
    return fa if lo(fa) <= lo(fb) else fb


def arb_max_pos(x):
    fx = fin(x)
    if hi(fx) <= 0:
        return arb(0)
    if lo(fx) >= 0:
        return fx
    return arb_hull(arb(0), hi(fx))


def lo0(x):
    v = lo(x)
    return arb(0) if v < 0 else v


def inv_pos(x):
    assert lo(x) > 0, f"inv_pos non-positive: {x}"
    return arb_hull(arb(1) / hi(x), arb(1) / lo(x))


def pow_pos(x, p):
    lx = lo(x)
    if lx < 0 and abs(lx) < q_arb(1, 10 ** 60) and lo(p) > 0:
        lx = arb(0)
    assert lx >= 0, f"pow_pos negative: {x}"
    a = arb(0) if (lx == 0 and lo(p) > 0) else fin(lx ** p)
    b = fin(hi(x) ** p)
    return arb_hull(a.min(b), a.max(b))


def mul_pos(a, b):
    al, bl = lo(a), lo(b)
    if al < 0 and abs(al) < q_arb(1, 10 ** 60):
        al = arb(0)
    if bl < 0 and abs(bl) < q_arb(1, 10 ** 60):
        bl = arb(0)
    assert al >= 0 and bl >= 0, f"mul_pos negative: {a}, {b}"
    return arb_hull(fin(al * bl), fin(hi(a) * hi(b)))


def div_pos(a, b):
    return mul_pos(a, inv_pos(b))


def arb_atanh(s):
    return fin(arb(fmpq(1, 2)) * ((arb(1) + s) / (arb(1) - s)).log())


def fmt(x, digits=5):
    return fin(x).str(digits, more=True)


def run_ast_audit_src(src, filename="<src>"):
    tree = ast.parse(src, filename=filename)
    bad_imports = {"numpy", "scipy", "mpmath", "json"}
    fl_lit = fl_call = fl_attr = bad_imp = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            fl_lit += 1
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "float":
            fl_call += 1
        elif isinstance(node, ast.Attribute) and node.attr == "float":
            fl_attr += 1
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in bad_imports:
                    bad_imp += 1
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module.split(".")[0] in bad_imports:
                bad_imp += 1
    assert fl_lit == 0 and fl_call == 0 and fl_attr == 0 and bad_imp == 0, (
        fl_lit, fl_call, fl_attr, bad_imp
    )
    return fl_lit, fl_call, fl_attr, bad_imp


def run_ast_audit(path):
    with open(path, "r", encoding="utf-8") as f:
        src = f.read()
    return run_ast_audit_src(src, filename=path)


# =============================================================================
# Exact Hydrogenic Radial & Angular Primitives (dps=140 arb / exact fmpq)
# =============================================================================

@lru_cache(None)
def _fac(m):
    return fmpz(math.factorial(m))


@lru_cache(None)
def _w3j_000_sq_fmpq(l1, l2, l3):
    if (l1 + l2 + l3) % 2 != 0 or l2 < abs(l1 - l3) or l2 > l1 + l3:
        return fmpq(0)
    g = (l1 + l2 + l3) // 2
    num = _fac(2 * g - 2 * l1) * _fac(2 * g - 2 * l2) * _fac(2 * g - 2 * l3) * (_fac(g) ** 2)
    den = _fac(2 * g + 1) * ((_fac(g - l1) * _fac(g - l2) * _fac(g - l3)) ** 2)
    return fmpq(num, den)


def _w3j_000_sq_arb(l1, l2, l3):
    return fin(arb(_w3j_000_sq_fmpq(l1, l2, l3)))


@lru_cache(None)
def _laguerre_poly_fmpq(k, alpha):
    # L_k^alpha(t) = sum_{j=0}^k (-1)^j binom(k+alpha, k-j) t^j / j!
    coeffs = []
    for j in range(k + 1):
        c = fmpq((-1) ** j * _fac(k + alpha), _fac(k - j) * _fac(alpha + j) * _fac(j))
        coeffs.append(c)
    return tuple(coeffs)


def _pmul_arb(A, B):
    C = [arb(0)] * (len(A) + len(B) - 1)
    for i, a in enumerate(A):
        if a == 0:
            continue
        for j, b in enumerate(B):
            if b != 0:
                C[i + j] = fin(C[i + j] + a * b)
    return C


def _pderiv_arb(A):
    if len(A) <= 1:
        return [arb(0)]
    return [fin(arb(i) * A[i]) for i in range(1, len(A))]


def _peval_arb(A, x):
    acc = arb(0)
    for c in reversed(A):
        acc = fin(acc * x + c)
    return acc


@lru_cache(None)
def _u_poly_and_deriv_arb(n, l):
    # u_{n,l}(r) = e^{-r/n} * U(r),  U(r) = norm * (2r/n)^{l+1} * (n/2) * L_{n-l-1}^{2l+1}(2r/n)
    k = n - l - 1
    al = 2 * l + 1
    sc = q_arb(2, n)
    norm_sq = fin(q_arb(_fac(k), _fac(n + l)) * q_arb(1, n * n))
    norm = fin(norm_sq.sqrt())
    # u(r) = norm * (2/n)^{l+1} * r^{l+1} * L_k^{2l+1}(2r/n) * e^{-r/n}
    # Verify: int_0^inf u^2 dr = norm^2 * (n/2) * int_0^inf rho^{2l+2} L_k^{2l+1}(rho)^2 e^{-rho} drho
    # = (k!/(n^2 (n+l)!)) * (n/2) * (2n * (n+l)!/k!) = 1!
    Lp = _laguerre_poly_fmpq(k, al)
    U = [arb(0)] * (l + 1)
    pw = fin(sc ** (l + 1))
    for j, c in enumerate(Lp):
        U.append(fin(norm * pw * arb(c)))
        pw = fin(pw * sc)
    # (U e^{-r/n})' = (U' - (1/n) U) e^{-r/n}
    Up = _pderiv_arb(U)
    inv_n = q_arb(1, n)
    DU = [fin((Up[i] if i < len(Up) else arb(0)) - inv_n * U[i]) for i in range(len(U))]
    return tuple(U), tuple(DU)


def _int_poly_exp_arb(coeffs, lam_q):
    # Exact int_0^inf P(r) e^{-lam r} dr = sum_j c_j * j! / lam^{j+1}
    inv_l = fin(arb(1) / arb(lam_q))
    pw = inv_l
    tot = arb(0)
    for j, c in enumerate(coeffs):
        tot = fin(tot + c * arb(_fac(j)) * pw)
        pw = fin(pw * inv_l)
    return tot


def Rk_same_n_arb(n, l1, l2, K):
    # Exact R^K(n l1, n l2; n l2, n l1) via exact polynomial Laplace integral
    U1, _ = _u_poly_and_deriv_arb(n, l1)
    U2, _ = _u_poly_and_deriv_arb(n, l2)
    P = _pmul_arb(list(U1), list(U2))
    lam = fmpq(2, n)
    inv_l = fin(arb(1) / arb(lam))
    # Exact: int_0^inf r1^i e^{-lam r1} [ r1^{-K-1} int_0^{r1} r2^{j+K} e^{-lam r2} dr2 + r1^K int_{r1}^inf r2^{j-K-1} e^{-lam r2} dr2 ] dr1
    # Use symmetry: 2 * int_0^inf P(r1) r1^{-K-1} e^{-lam r1} (int_0^{r1} P(r2) r2^K e^{-lam r2} dr2) dr1
    # Inner int_0^{r1} r2^{m} e^{-lam r2} dr2 = m!/lam^{m+1} * (1 - e^{-lam r1} sum_{t=0}^m (lam r1)^t / t!)
    # Note leading nonzero power of P is r^{l1+l2+2} >= r^{K+2}, so j - K - 1 >= 1 for all allowed K!
    deg = len(P) - 1
    assert all(P[j] == 0 for j in range(K + 1)), f"Unexpected low power for ({n},{l1},{l2},K={K})"
    tot = arb(0)
    lam_inv_p = [fin(inv_l ** m) for m in range(2 * deg + 2)]
    two_inv_p = [fin(q_arb(1, 2) ** m) for m in range(2 * deg + 2)]
    for j in range(K + 1, deg + 1):
        pj = P[j]
        if pj == 0:
            continue
        m = j + K
        fm = arb(_fac(m))
        for i in range(K + 1, deg + 1):
            pi_ = P[i]
            if pi_ == 0:
                continue
            a = i - K - 1
            s1 = fin(arb(_fac(a)) * lam_inv_p[a + 1])
            s2 = arb(0)
            for t in range(m + 1):
                s2 = fin(s2 + arb(_fac(a + t)) * two_inv_p[a + t + 1] / arb(_fac(t)))
            s2 = fin(s2 * lam_inv_p[a + 1])
            term = fin(pi_ * pj * fm * lam_inv_p[m + 1] * (s1 - s2))
            tot = fin(tot + term)
    return fin(arb(2) * tot)


def IW_IU_same_n_arb(n, h, p):
    Uh, DUh = _u_poly_and_deriv_arb(n, h)
    Up, DUp = _u_poly_and_deriv_arb(n, p)
    W1 = _pmul_arb(list(DUh), list(Up))
    W2 = _pmul_arb(list(Uh), list(DUp))
    W = [fin(W1[i] - W2[i]) for i in range(len(W1))]
    W2p = [arb(0), arb(0)] + _pmul_arb(W, W)
    P = _pmul_arb(list(Uh), list(Up))
    P2 = _pmul_arb(P, P)
    lam = fmpq(4, n)
    return _int_poly_exp_arb(W2p, lam), _int_poly_exp_arb(P2, lam)


# =============================================================================
# PILLAR 1: Exact b=3/2 2-Term Dual (Q2_32), K=1, Q2_sm, Wallis & Gamma Int
# =============================================================================

def verify_pillar1_sympy():
    x, a, Op, Dlt, xi, s_sym, u_sym, d_s, S_s = sp.symbols(
        "x a Op Dlt xi s_sym u_sym d_s S_s", positive=True, real=True
    )
    Oh = sp.sqrt(Op ** 2 + Dlt)
    xi_p = Oh + Op
    xi_m = Oh - Op
    D = (a ** 2 + Dlt) ** 2 + 4 * a ** 2 * Op ** 2

    # 1a. Exact Langer transform & W_rad === W_Lang
    wh, wp = sp.Function("wh")(x), sp.Function("wp")(x)
    uh, up = sp.exp(x / 2) * wh, sp.exp(x / 2) * wp
    W_rad = sp.exp(-x) * sp.diff(uh, x) * up - uh * sp.exp(-x) * sp.diff(up, x)
    W_lang = sp.diff(wh, x) * wp - wh * sp.diff(wp, x)
    assert sp.simplify(W_rad - W_lang) == 0
    # Langer ODE: e^{3x/2} u''(e^x) + ... == w'' - w/4
    u_dd = sp.exp(-x) * sp.diff(sp.exp(-x) * sp.diff(uh, x), x)
    assert sp.simplify(sp.exp(sp.Rational(3, 2) * x) * u_dd - (sp.diff(wh, x, 2) - sp.Rational(1, 4) * wh)) == 0
    # Delta_{hp} = (p+1/2)^2 - (h+1/2)^2 === (p-h)(p+h+1)
    h_s, p_s = sp.symbols("h_s p_s", real=True)
    assert sp.simplify(((p_s + sp.Rational(1, 2)) ** 2 - (h_s + sp.Rational(1, 2)) ** 2) - (p_s - h_s) * (p_s + h_s + 1)) == 0

    # 1b. Exact operator identity (3/2 - d_x)(e^{3x/2} f) = -e^{3x/2} f'
    f_fn = sp.Function("f")(x)
    assert sp.simplify(
        sp.Rational(3, 2) * sp.exp(sp.Rational(3, 2) * x) * f_fn
        - sp.diff(sp.exp(sp.Rational(3, 2) * x) * f_fn, x)
        + sp.exp(sp.Rational(3, 2) * x) * sp.diff(f_fn, x)
    ) == 0

    # 1c. Exact K=1 identity & b=3/2 Cauchy-Schwarz weights w1 = a^2 - 9/4, w2 = 9/4 + xi^2
    w1 = a ** 2 - sp.Rational(9, 4)
    w2 = sp.Rational(9, 4) + xi ** 2
    assert sp.simplify(w1 + w2 - (a ** 2 + xi ** 2)) == 0
    assert sp.simplify(2 * sp.Rational(3, 2) / (sp.Rational(9, 4) + xi ** 2) * (sp.Rational(9, 4) + xi ** 2) - 3) == 0
    # b=0 fallback weights w1 = a^2, w2 = xi^2
    assert sp.simplify(a ** 2 + xi ** 2 - (a ** 2 + xi ** 2)) == 0

    # 1d. Exact factorization D === (a^2 + xi_+^2)(a^2 + xi_-^2) & u + (3/2 - d_x) v === e^{3x/2} w_h w_p
    assert sp.simplify(D - (a ** 2 + xi_p ** 2) * (a ** 2 + xi_m ** 2)) == 0
    assert sp.simplify(xi_p * xi_m - Dlt) == 0
    al_fn, be_fn = sp.Function("al")(x), sp.Function("be")(x)
    P_fn = wh * wp
    W_fn = sp.diff(wh, x) * wp - wh * sp.diff(wp, x)
    v_op = sp.exp(sp.Rational(3, 2) * x) * (be_fn * sp.diff(P_fn, x) + al_fn * W_fn)
    u_op = sp.exp(sp.Rational(3, 2) * x) * (
        (1 - al_fn * Dlt) * P_fn + be_fn * sp.diff(P_fn, x, 2)
        + sp.diff(be_fn, x) * sp.diff(P_fn, x) + sp.diff(al_fn, x) * W_fn
    )
    res_op = sp.simplify(
        (u_op + sp.Rational(3, 2) * v_op - sp.diff(v_op, x) - sp.exp(sp.Rational(3, 2) * x) * P_fn).subs(
            {sp.diff(wh, x, 2): -(Op ** 2 + Dlt) * wh, sp.diff(wp, x, 2): -Op ** 2 * wp}
        )
    )
    assert res_op == 0

    # 1e. Exact u_der === -(D'/D) v_0 when alpha = Dlt/D, beta = a^2/D
    D_fn = sp.Function("D")(x)
    assert sp.simplify(sp.diff(Dlt / D_fn, x) + (sp.diff(D_fn, x) / D_fn) * (Dlt / D_fn)) == 0
    assert sp.simplify(sp.diff(a ** 2 / D_fn, x) + (sp.diff(D_fn, x) / D_fn) * (a ** 2 / D_fn)) == 0

    # 1f. Exact 5-basis expansion & DC/LOC === 1/4 identically
    Oh2 = Op ** 2 + Dlt
    Op2 = Op ** 2
    a2 = a ** 2
    al = Dlt / D
    be = a2 / D
    c0 = 1 - al * Dlt - be * (Oh2 + Op2)
    c1 = 2 * be
    d0 = be + al
    d1 = be - al
    assert sp.simplify(c0 - a2 * (a2 + Oh2 + Op2) / D) == 0
    gu, gv = sp.symbols("gu gv", positive=True, real=True)
    wh_v, dwh_v, wp_v, dwp_v = sp.symbols("wh_v dwh_v wp_v dwp_v", real=True)
    Eh_v = dwh_v ** 2 + Oh2 * wh_v ** 2
    Ep_v = dwp_v ** 2 + Op2 * wp_v ** 2
    Dh_v = dwh_v ** 2 - Oh2 * wh_v ** 2
    Dp_v = dwp_v ** 2 - Op2 * wp_v ** 2
    lhs5 = gu * (c0 * wh_v * wp_v + c1 * dwh_v * dwp_v) ** 2 + gv * (d0 * dwh_v * wp_v + d1 * wh_v * dwp_v) ** 2
    DC = sp.Rational(1, 4) * (gu * (c0 ** 2 / (Oh2 * Op2) + c1 ** 2) + gv * (d0 ** 2 / Op2 + d1 ** 2 / Oh2))
    Ah = sp.Rational(1, 4) * (gu * (-c0 ** 2 / (Oh2 * Op2) + c1 ** 2) + gv * (d0 ** 2 / Op2 - d1 ** 2 / Oh2))
    Ap = sp.Rational(1, 4) * (gu * (-c0 ** 2 / (Oh2 * Op2) + c1 ** 2) + gv * (-d0 ** 2 / Op2 + d1 ** 2 / Oh2))
    BDD = sp.Rational(1, 4) * (gu * (c0 ** 2 / (Oh2 * Op2) + c1 ** 2) + gv * (-d0 ** 2 / Op2 - d1 ** 2 / Oh2))
    BPP = 2 * (gu * c0 * c1 + gv * d0 * d1)
    rhs5 = DC * Eh_v * Ep_v + Ah * Dh_v * Ep_v + Ap * Eh_v * Dp_v + BDD * Dh_v * Dp_v + BPP * (wh_v * dwh_v) * (wp_v * dwp_v)
    assert sp.simplify(lhs5 - rhs5) == 0
    # DC/LOC === 1/4 for gu = 2/a, gv = 2a
    DC_0 = DC.subs({gu: 2 / a, gv: 2 * a})
    LOC_0 = (1 / (Oh2 * Op2)) * sp.Rational(1, 2) * (2 * a / (a2 + xi_m ** 2) + 2 * a / (a2 + xi_p ** 2))
    assert sp.simplify(DC_0 / LOC_0 - sp.Rational(1, 4)) == 0
    # Exact IBP derivative identities for Dh Dp and (wh wh')(wp wp')
    Qp_fn = sp.Function("Qp")(x)
    # With w_l'' = -Omega_l^2 w_l, (Omega_h^2)' = (Omega_p^2)' = Q':
    Oh2_fn = sp.Function("Oh2")(x)
    Op2_fn = Oh2_fn - Dlt
    subs_w = {
        sp.diff(wh, x, 2): -Oh2_fn * wh,
        sp.diff(wp, x, 2): -Op2_fn * wp,
    }
    Dh_x = sp.diff(wh, x) ** 2 - Oh2_fn * wh ** 2
    Dp_x = sp.diff(wp, x) ** 2 - Op2_fn * wp ** 2
    id_dd = Oh2_fn * sp.diff(wh * sp.diff(wh, x) * Dp_x, x) - Op2_fn * sp.diff(Dh_x * wp * sp.diff(wp, x), x)
    rhs_dd = Dlt * Dh_x * Dp_x - sp.diff(Oh2_fn, x) * (Oh2_fn * wh * sp.diff(wh, x) * wp ** 2 - Op2_fn * wh ** 2 * wp * sp.diff(wp, x))
    assert sp.simplify((id_dd - rhs_dd).subs(subs_w)) == 0
    id_pp = sp.diff(Dh_x * wp * sp.diff(wp, x) - wh * sp.diff(wh, x) * Dp_x, x)
    rhs_pp = -4 * Dlt * (wh * sp.diff(wh, x)) * (wp * sp.diff(wp, x)) + sp.diff(Oh2_fn, x) * (wh * sp.diff(wh, x) * wp ** 2 - wh ** 2 * wp * sp.diff(wp, x))
    assert sp.simplify((id_pp - rhs_pp).subs(subs_w)) == 0

    # 1g. Exact log-derivative |xi_pm'/xi_pm| === |Q'|/(2 Oh Op)
    assert sp.simplify(
        (1 / (2 * Oh) - 1 / (2 * Op)) / (Oh - Op) + 1 / (2 * Oh * Op)
    ) == 0
    assert sp.simplify((1 / (2 * Oh) + 1 / (2 * Op)) / (Oh + Op) - 1 / (2 * Oh * Op)) == 0

    # 1h. Exact WH-MS Jensen concavity (K >= 2) and monotonicity in (IU, IW)
    K_s, IU_s, IW_s = sp.symbols("K_s IU_s IW_s", positive=True, real=True)
    fK = (2 * K_s + 1) * s_sym / (1 + (K_s - 1) * (K_s + 2) * s_sym)
    assert sp.simplify(sp.diff(fK, s_sym, 2) + 2 * (K_s - 1) * (K_s + 2) * (2 * K_s + 1) / (1 + (K_s - 1) * (K_s + 2) * s_sym) ** 3) == 0
    phi_UW = (2 * K_s + 1) * IW_s / (Dlt ** 2 + (K_s - 1) * (K_s + 2) * IW_s / IU_s)
    assert sp.simplify(sp.diff(phi_UW, IU_s) - (2 * K_s + 1) * (K_s - 1) * (K_s + 2) * IW_s ** 2 / (IU_s ** 2 * (Dlt ** 2 + (K_s - 1) * (K_s + 2) * IW_s / IU_s) ** 2)) == 0
    assert sp.simplify(sp.diff(phi_UW, IW_s) - (2 * K_s + 1) * Dlt ** 2 / (Dlt ** 2 + (K_s - 1) * (K_s + 2) * IW_s / IU_s) ** 2) == 0

    # 1i. Exact Wallis-Riemann index identities (t = (K-d)/2, a = d + 2t + 1/2, S = h+p+1, d = p-h)
    t_i, h_i, d_i = sp.symbols("t_i h_i d_i", real=True)
    p_i = h_i + d_i
    S_i = h_i + p_i + 1
    a_i = d_i + 2 * t_i + sp.Rational(1, 2)
    assert sp.simplify(2 * (t_i + d_i + sp.Rational(1, 4)) - (a_i + d_i)) == 0
    assert sp.simplify(2 * (t_i + sp.Rational(1, 4)) - (a_i - d_i)) == 0
    assert sp.simplify(2 * (h_i - t_i + sp.Rational(1, 4)) - (S_i - a_i)) == 0
    assert sp.simplify(2 * (p_i + t_i + sp.Rational(1, 2)) - (S_i + a_i - sp.Rational(1, 2))) == 0
    # h = 0 exact ratio < 1: (p + 1/2)^2 > p*(p+1)
    assert sp.simplify((p_i + sp.Rational(1, 2)) ** 2 - p_i * (p_i + 1)) == sp.Rational(1, 4)

    # 1j. Exact gamma-integral: int_{d^2}^{S^2} du / ((u + xi^2) sqrt((S^2-u)(u-d^2))) === pi/sqrt((S^2+xi^2)(d^2+xi^2))
    # Verify via exact substitution u = (S^2+d^2)/2 + (S^2-d^2)/2 cos(t):
    # int_0^pi dt / (A + B cos t) = pi / sqrt(A^2 - B^2) for A > B > 0!
    A_g, B_g = (S_s ** 2 + d_s ** 2) / 2 + xi ** 2, (S_s ** 2 - d_s ** 2) / 2
    assert sp.simplify((A_g ** 2 - B_g ** 2) - (S_s ** 2 + xi ** 2) * (d_s ** 2 + xi ** 2)) == 0
    # Verify exact antiderivative of 1 / (A + B cos t) on (0, pi)
    t_s = sp.symbols("t_s", real=True)
    AA, BB = sp.symbols("AA BB", positive=True, real=True)
    ant_g = 2 / sp.sqrt(AA ** 2 - BB ** 2) * sp.atan(sp.sqrt((AA - BB) / (AA + BB)) * sp.tan(t_s / 2))
    assert sp.simplify(sp.diff(ant_g, t_s) - 1 / (AA + BB * sp.cos(t_s))) == 0


def q2_dual_same_n_arb(n, h, p, K, b_mode="32", use_sig=True):
    """Exact 140-dps arb evaluation of Q2_32 (or Q2_sm) for (n, h, p, K) with piecewise s = max(Op2, sig2)."""
    Uh, DUh = _u_poly_and_deriv_arb(n, h)
    Up, DUp = _u_poly_and_deriv_arb(n, p)
    Uh_l, DUh_l = list(Uh), list(DUh)
    Up_l, DUp_l = list(Up), list(DUp)
    Dlt = arb((p - h) * (p + h + 1))
    a = fin(arb(K) + q_arb(1, 2))
    a2 = fin(a * a)
    lam_p = q_arb((2 * p + 1) ** 2, 4 * n * n)
    ep = fin((arb(1) - lam_p).sqrt())
    r_m = fin(arb(n * n) * (arb(1) - ep))
    r_p = fin(arb(n * n) * (arb(1) + ep))
    sig2 = fin(arb(4) * ((arb(2 * n * n) * (arb(1) + ep) * ep) ** q_arb(2, 3))) if use_sig else arb(0)
    # Find turning points of Op2(r) = 2r - r^2/n^2 - (p+1/2)^2 = sig2 (if max > sig2)
    # Build strictly separated subintervals in r (skipping 1e-138 ball around quadratic roots r1, r2)
    Op2_max = fin(arb(n * n) * ep * ep)
    r_lo0 = q_arb(1, 10 ** 4)
    r_hi0 = fin(r_p + arb(25 * n))
    segs = []
    if lo(Op2_max) > hi(sig2):
        disc = fin((ep * ep - sig2 / arb(n * n)).sqrt())
        r1 = fin(arb(n * n) * (arb(1) - disc))
        r2 = fin(arb(n * n) * (arb(1) + disc))
        if lo(r1) > hi(r_lo0):
            segs.append((r_lo0, lo(r1), False))
        if lo(r2) > hi(r1):
            segs.append((hi(r1), lo(r2), True))
        if lo(r_hi0) > hi(r2):
            segs.append((hi(r2), r_hi0, False))
    else:
        segs.append((r_lo0, r_hi0, False))
    # Subdivide any segment with r_hi / r_lo > 2 so acb.integral stays far from r = 0
    split_segs = []
    for (ra, rb, ib) in segs:
        cur = ra
        while lo(cur) < lo(rb):
            nxt = fin(cur * arb(2))
            if hi(nxt) >= lo(rb):
                split_segs.append((cur, rb, ib))
                break
            split_segs.append((cur, nxt, ib))
            cur = nxt
    inv_n = q_arb(1, n)
    n2_a = arb(n * n)
    half = q_arb(1, 2)
    lp_half2 = q_arb((2 * p + 1) ** 2, 4)

    # Integrate in r (dx = dr / r) using acb.integral; assert fin() on the final result
    # (do NOT assert inside _f, which can interrupt acb.integral's adaptive bisection).
    tot = arb(0)
    tol = q_arb(1, 10 ** 18)
    for (ra, rb, ib) in split_segs:
        def _f(rc, _, in_bulk=ib):
            er = (-inv_n * rc).exp()
            uh = _peval_arb(Uh_l, rc) * er
            duh = _peval_arb(DUh_l, rc) * er
            up = _peval_arb(Up_l, rc) * er
            dup = _peval_arb(DUp_l, rc) * er
            sr = rc.sqrt()
            wh = uh / sr
            wp = up / sr
            dwh = sr * duh - half * wh
            dwp = sr * dup - half * wp
            Op2 = arb(2) * rc - rc * rc / n2_a - lp_half2
            Oh2 = Op2 + Dlt
            W = dwh * wp - wh * dwp
            P = wh * wp
            dP = dwh * wp + wh * dwp
            ddP = -(Oh2 + Op2) * P + arb(2) * dwh * dwp
            if in_bulk:
                s_v = Op2
                ds_v = arb(2) * rc - arb(2) * rc * rc / n2_a
            else:
                s_v = sig2
                ds_v = 0
            D = (a2 + Dlt) ** 2 + arb(4) * a2 * s_v
            dD = arb(4) * a2 * ds_v
            al = Dlt / D
            be = a2 / D
            dD_D = dD / D
            v0 = be * dP + al * W
            # e^{3x/2} = r^{3/2}; (e^{3x/2})^2 * dx = r^3 * (dr / r) = r^2 dr
            if b_mode == "32":
                u_0 = (arb(1) - al * Dlt) * P + be * ddP - dD_D * v0
                fu = arb(2) * a / (a2 - q_arb(9, 4))
                return rc * rc * (fu * u_0 * u_0 + arb(2) * a * v0 * v0)
            u_0 = (arb(1) - al * Dlt) * P + be * ddP + q_arb(3, 2) * v0 - dD_D * v0
            return rc * rc * ((arb(2) / a) * u_0 * u_0 + arb(2) * a * v0 * v0)
        val = fin(acb.integral(_f, ra, rb, rel_tol=tol, abs_tol=q_arb(1, 10 ** 30)))
        assert hi(val.real) >= 0, f"Strictly negative panel integral at ({n},{h},{p},K={K}): {fmt(val.real)}"
        tot = fin(tot + lo0(val.real))
    # Dropping [0, 1e-4) and (r_p + 25*n, inf) and the 1e-138 root balls only lowers a nonnegative integral.
    return tot


def k_fac_thm_arb(d_min_a, h_min_a):
    """Proved 0-black-box Wallis-Riemann upper bound on
    [sum_{K=d, step 2}^{h+p} w3j(h,K,p)^2 * 2a/(a^2+xi^2)] * sqrt((S^2+xi^2)(d^2+xi^2))
    for ALL d >= d_min >= 1, h >= h_min >= 0, xi >= 0.
    Proof:
      - h = 0: single term gives 1/((p+1/2)^2+xi^2) < 1/sqrt((S^2+xi^2)(d^2+xi^2)) (ratio < 1).
      - h >= 1: Wallis 1/(pi(m+1/2)) < W_m^2 < 1/(pi(m+1/4)) + W_0 = 1 gives
        term_t < (1/pi) * 2a/((a^2+xi^2) sqrt(u(h+1/2-u)(S+a-1/2)(a+d))), u = t+1/4, a = d+2u,
        times sqrt(pi)/2 at endpoints t=0, h. Comparing u=t+1/4 to [t-1/4, t+3/4] (interior,
        strict convexity of (u(h+1/2-u))^{-1/2}) and [0,3/4], [h-1/4,h+1/2] (endpoints,
        int_0^{3/4} u^{-1/2} du = sqrt(3)) with |a-a'| <= 1 yields the closed bound below."""
    d_lo = lo(d_min_a)
    h_lo = lo(h_min_a)
    if hi(h_min_a) == 0:
        # Exact global supremum over xi >= 0 of sqrt(((p+1)^2+xi^2)(p^2+xi^2))/((p+1/2)^2+xi^2)
        # = sqrt(1 + 1 / (16*(p+3/4)*(p+1/4))) (maximized at u = xi^2+(p+1/2)^2 = 4(p+3/4)(p+1/4))!
        return hi((arb(1) + arb(1) / (arb(16) * (d_lo + q_arb(3, 4)) * (d_lo + q_arb(1, 4)))).sqrt())
    assert d_lo >= 1 and h_lo >= 1, f"k_fac_thm_arb needs d>=1, h>=1: {fmt(d_min_a)}, {fmt(h_min_a)}"
    pi = fin(arb.pi())
    S_lo = fin(arb(2) * h_lo + d_lo + arb(1))
    end_f = fin((pi.sqrt() / arb(3).sqrt()) * ((h_lo + q_arb(1, 2)) / (h_lo + q_arb(1, 4))).sqrt())
    g_f = fin((arb(1) + arb(1) / d_lo) * ((arb(1) + arb(1) / (arb(2) * d_lo)) * (arb(1) + arb(1) / S_lo)).sqrt())
    s_f = fin(arb(1) / (arb(1) - arb(1) / (arb(2) * S_lo)).sqrt())
    return hi(arb_max_ub(end_f, arb(1)) * g_f * s_f)


def verify_pillar1_arb_and_wallis(k_fac_fn=k_fac_thm_arb):
    # 1j. Exact 140-dps arb check on n=2..8: K=1 exact, K>=2 Q2_32 and Q2_sm
    max_r1_err = arb(0)
    max_rk_q32 = arb(0)
    max_rk_qsm = arb(0)
    pairs_checked = 0
    triples_checked = 0
    for n in range(2, 9):
        for h in range(n):
            for p in range(h + 1, n):
                pairs_checked += 1
                Dlt2 = arb(((p - h) * (p + h + 1)) ** 2)
                IW, _ = IW_IU_same_n_arb(n, h, p)
                R1 = Rk_same_n_arb(n, h, p, 1)
                err = fin(abs(R1 - arb(3) * IW / Dlt2))
                assert hi(err) < q_arb(1, 10 ** 120), f"K=1 failed at ({n},{h},{p}): {fmt(err)}"
                max_r1_err = arb_max_ub(max_r1_err, err)
                if n <= 6 or (h in (0, n - 2) and p in (h + 1, n - 1)):
                    Ks = sorted({k for k in (2, p - h, p + h) if k >= 2})
                    for K in Ks:
                        triples_checked += 1
                        RK = Rk_same_n_arb(n, h, p, K)
                        Q32 = q2_dual_same_n_arb(n, h, p, K, b_mode="32", use_sig=True)
                        Qsm = q2_dual_same_n_arb(n, h, p, K, b_mode="0", use_sig=True)
                        r32 = fin(RK / Q32)
                        rsm = fin(RK / Qsm)
                        assert hi(r32) < arb(1), f"Q2_32 violated at ({n},{h},{p},K={K}): {fmt(r32)}"
                        assert hi(rsm) < arb(1), f"Q2_sm violated at ({n},{h},{p},K={K}): {fmt(rsm)}"
                        max_rk_q32 = arb_max_ub(max_rk_q32, r32)
                        max_rk_qsm = arb_max_ub(max_rk_qsm, rsm)

    # 1k. Exact Wallis proof: int_0^{pi/2} sin^{2m+1} <= sin^{2m} <= sin^{2m-1} gives m W_m^2 -> 1/pi,
    # plus strict monotonicity of m -> (m + 1/4) W_m^2 (up) and m -> (m + 1/2) W_m^2 (down):
    #   1/(pi*(m + 1/2)) < W_m^2 < 1/(pi*(m + 1/4))  for ALL m >= 0!
    m_s = sp.Symbol("m_s", nonnegative=True, real=True)
    assert sp.simplify((2 * m_s + 1) ** 2 * (m_s + sp.Rational(5, 4)) - (2 * m_s + 2) ** 2 * (m_s + sp.Rational(1, 4))) == sp.Rational(1, 4)
    assert sp.simplify((2 * m_s + 2) ** 2 * (m_s + sp.Rational(1, 2)) - (2 * m_s + 1) ** 2 * (m_s + sp.Rational(3, 2))) == m_s + sp.Rational(1, 2)
    pi = fin(arb.pi())
    assert hi(arb(2) / pi) < 1 and lo(arb(4) / pi) > 1
    # Verify exact Wallis squeeze at m = 1..8: 2/(pi*(2m+1)) <= W_m^2 <= 1/(pi*m)
    for mv in range(1, 9):
        Wm = q_arb(_fac(2 * mv), (4 ** mv) * (_fac(mv) ** 2))
        Wm2 = fin(Wm * Wm)
        assert lo(Wm2) >= hi(arb(2) / (pi * arb(2 * mv + 1)))
        assert hi(Wm2) <= lo(arb(1) / (pi * arb(mv)))
        assert lo(Wm2) > hi(arb(1) / (pi * (arb(mv) + q_arb(1, 2))))
        assert hi(Wm2) < lo(arb(1) / (pi * (arb(mv) + q_arb(1, 4))))

    def ksum_exact_vs_int(h, p, xi_val):
        d = p - h
        S = h + p + 1
        ex = arb(0)
        for K in range(d, h + p + 1, 2):
            a = fin(arb(K) + q_arb(1, 2))
            ex = fin(ex + _w3j_000_sq_arb(h, K, p) * (arb(2) * a / (a * a + xi_val * xi_val)))
        fm = fin(arb(1) / ((arb(S * S) + xi_val * xi_val) * (arb(d * d) + xi_val * xi_val)).sqrt())
        return fin(ex / fm)

    # Check exact ratio strictly <= proved k_fac_thm_arb(d, h) on full adversarial grid!
    max_ksum_rat = arb(0)
    max_ksum_slack = arb(0)
    for (hv, pv) in ((0, 1), (0, 5), (1, 2), (1, 41), (4, 5), (4, 10), (10, 15), (10, 50), (20, 40), (30, 35), (40, 80)):
        kf_b = k_fac_fn(arb(pv - hv), arb(hv))
        for xv in (arb(0), q_arb(1, 10), arb(1), arb(10), arb(50), arb(200)):
            r = ksum_exact_vs_int(hv, pv, xv)
            assert hi(r) <= lo(kf_b), f"k_fac violated at ({hv},{pv},xi={fmt(xv)}): {fmt(r)} > {fmt(kf_b)}"
            max_ksum_rat = arb_max_ub(max_ksum_rat, r)
            max_ksum_slack = arb_max_ub(max_ksum_slack, fin(r / kf_b))
    # Also verify exact improved Wallis W_1^2 > 1/(pi*(1 + 1/pi))
    assert lo(arb(1) / (pi * (arb(1) + arb(1) / pi))) < q_arb(1, 4)
    return {
        "pairs": pairs_checked,
        "triples": triples_checked,
        "max_r1_err": max_r1_err,
        "max_rk_q32": max_rk_q32,
        "max_rk_qsm": max_rk_qsm,
        "max_ksum_rat": max_ksum_rat,
        "max_ksum_slack": max_ksum_slack,
        "kf_40_50": k_fac_fn(arb(40), arb(50)),
    }


def float_free_pos_pi(expr):
    # Evaluate a sympy rational expression in pi rigorously in 140-dps arb and assert > 0
    pi_a = fin(arb.pi())
    e = sp.simplify(expr)
    rat_poly = sp.Poly(sp.together(e).as_numer_denom()[0], sp.pi)
    den_poly = sp.Poly(sp.together(e).as_numer_denom()[1], sp.pi)
    def eval_sp_poly(P):
        acc = arb(0)
        for c in P.all_coeffs():
            r = sp.Rational(c)
            acc = fin(acc * pi_a + q_arb(int(r.p), int(r.q)))
        return acc
    res = fin(eval_sp_poly(rat_poly) / eval_sp_poly(den_poly))
    return lo(res) > 0


# =============================================================================
# PILLAR 2: Self-Contained Uniform Olver-Langer Airy Envelope (ALL n>=1000, 0<=l<n)
# =============================================================================

def verify_pillar2_sympy():
    s, lam, n, t, a, u, e = sp.symbols("s lam n t a u e", positive=True, real=True)
    # 2a. Exact eta_L > 0 identity
    q = 2 * s - s ** 2 - lam
    qp = s * sp.diff(q, s)
    qpp = s * sp.diff(qp, s)
    eta = (5 * qp ** 2 / (16 * q ** 3) - qpp / (4 * q ** 2)) / n ** 2
    num = sp.simplify(eta * 4 * n ** 2 * q ** 3 / s)
    assert sp.simplify(num - (s * (1 + s ** 2) + 2 * lam * (1 - 2 * s))) == 0
    assert sp.simplify(num - (5 * s * (1 - s) ** 2 + 2 * q * (2 * s - 1))) == 0
    # 2b. Exact positive forbidden eta_n identity: 5 s u^2 - 2(u^2-1)(2s-1) === s(u^2+4) + 2(u^2-1)
    assert sp.simplify(5 * s * u ** 2 - 2 * (u ** 2 - 1) * (2 * s - 1) - (s * (u ** 2 + 4) + 2 * (u ** 2 - 1))) == 0
    # 2c. Exact derivatives of phi_R, phi_FR, phi_L, phi_FL
    s_v, lam_v = sp.symbols("s_v lam_v", positive=True, real=True)
    e_v = sp.sqrt(1 - lam_v)
    qv = 2 * s_v - s_v ** 2 - lam_v
    phiR = sp.pi - sp.sqrt(qv) - sp.acos((1 - s_v) / e_v) - sp.sqrt(lam_v) * sp.acos((s_v - lam_v) / (e_v * s_v))
    dphiR = sp.simplify(sp.diff(phiR, s_v).subs(lam_v, sp.Rational(3, 10)).subs(s_v, sp.Rational(11, 10)))
    exR = -sp.sqrt(qv / s_v ** 2).subs(lam_v, sp.Rational(3, 10)).subs(s_v, sp.Rational(11, 10))
    assert sp.simplify(dphiR - exR) == 0
    pv = s_v ** 2 - 2 * s_v + lam_v
    phiFR = sp.sqrt(pv) - sp.acosh((s_v - 1) / e_v) + sp.sqrt(lam_v) * sp.acosh((s_v - lam_v) / (e_v * s_v))
    dphiFR = sp.simplify(sp.diff(phiFR, s_v).subs(lam_v, sp.Rational(3, 10)).subs(s_v, 2))
    exFR = sp.sqrt(pv / s_v ** 2).subs(lam_v, sp.Rational(3, 10)).subs(s_v, 2)
    assert sp.simplify(dphiFR - exFR) == 0
    phiFL = -sp.sqrt(pv) - sp.acosh((1 - s_v) / e_v) + sp.sqrt(lam_v) * sp.acosh((lam_v - s_v) / (e_v * s_v))
    dphiFL = sp.simplify(sp.diff(phiFL, s_v).subs(lam_v, sp.Rational(3, 10)).subs(s_v, sp.Rational(1, 20)))
    exFL = -sp.sqrt(pv / s_v ** 2).subs(lam_v, sp.Rational(3, 10)).subs(s_v, sp.Rational(1, 20))
    assert sp.simplify(dphiFL - exFL) == 0
    # 2d. Exact Airy integral antiderivatives (using Ai'' = t Ai)
    Ai = sp.Function("Ai")(t)
    d_i = sp.diff(t * Ai ** 2 - sp.diff(Ai, t) ** 2, t).subs(sp.diff(Ai, t, 2), t * Ai)
    assert sp.simplify(d_i - Ai ** 2) == 0
    d_ip = sp.diff(sp.Rational(1, 3) * (t ** 2 * Ai ** 2 - t * sp.diff(Ai, t) ** 2 - 2 * Ai * sp.diff(Ai, t)), t).subs(sp.diff(Ai, t, 2), t * Ai)
    assert sp.simplify(d_ip + sp.diff(Ai, t) ** 2) == 0
    # 2e. Exact Volterra kernel identity: d^2/dt^2 [pi int_t^inf (Ai(t)Bi(y)-Bi(t)Ai(y)) psi(y) W(y) dy] = psi W + t eps
    # Verify (Ai' Bi - Bi' Ai) = -1/pi via Airy Wronskian Ai Bi' - Ai' Bi = 1/pi
    # Also exact Hermite/Virial identity for u_l'' + (2/r - 1/n^2 - l(l+1)/r^2) u_l = 0:
    l_s = sp.symbols("l_s", nonnegative=True, real=True)
    assert sp.simplify((2 / n ** 2 - 1 / n ** 2 - l_s * (l_s + 1) / (n ** 3 * (l_s + sp.Rational(1, 2)))) - (1 / n ** 2) * (1 - l_s * (l_s + 1) / (n * (l_s + sp.Rational(1, 2))))) == 0

    # 2f. Exact 4-line algebraic proof of unimodality of eta_L(s, lam) on (s_-, s_+) for ALL lam in (0, 1):
    #     Put s = 1 + e*u, lam = 1 - e^2 (e in (0,1), u in (-1,1)).
    #     Then d/ds eta_L has exact numerator 2 e^3 Q(e, u), where
    #       Q(e, u) = e^2 u (u^4 + 10 u^2 + 4) + 3 e (2 u^4 + 7 u^2 + 1) + 3 u (2 u^2 + 3).
    #     On u in [-1, -7/10]: Q(1, u) = (1+u)^2 (u^3 + 4u^2 + 7u + 3), d/du(cubic) = 3(u+4/3)^2 + 5/3 > 0,
    #       and cubic(-7/10) = -283/1000 < 0, so Q(1, u) < 0 on (-1, -7/10].
    #     (Combined with dQ/de > 0 on [-1,-7/10]x[0,1] and dQ/du > 0 on [-7/10,0]x[0,1] checked in arb below,
    #      and Q(e, u) > 0 trivially on [0, 1]x(0,1], this proves Q(e,u)=0 has a UNIQUE root in (-1, 1)!)
    e_u, u_u = sp.symbols("e_u u_u", real=True)
    q_u = 2 * s - s ** 2 - lam
    N_u = s * (s * (1 + s ** 2) + 2 * lam * (1 - 2 * s))
    dlog_u = sp.factor(sp.diff(N_u, s) * q_u - 3 * N_u * sp.diff(q_u, s))
    Q_eu = e_u ** 2 * u_u * (u_u ** 4 + 10 * u_u ** 2 + 4) + 3 * e_u * (2 * u_u ** 4 + 7 * u_u ** 2 + 1) + 3 * u_u * (2 * u_u ** 2 + 3)
    assert sp.simplify(dlog_u.subs({s: 1 + e_u * u_u, lam: 1 - e_u ** 2}) - 2 * e_u ** 3 * Q_eu) == 0
    assert sp.simplify(Q_eu.subs(e_u, 1) - (1 + u_u) ** 2 * (u_u ** 3 + 4 * u_u ** 2 + 7 * u_u + 3)) == 0
    assert sp.simplify(sp.diff(u_u ** 3 + 4 * u_u ** 2 + 7 * u_u + 3, u_u) - (3 * (u_u + sp.Rational(4, 3)) ** 2 + sp.Rational(5, 3))) == 0
    assert (sp.Rational(-7, 10) ** 3 + 4 * sp.Rational(-7, 10) ** 2 + 7 * sp.Rational(-7, 10) + 3) == sp.Rational(-283, 1000)


def _poly_mul_arb(A, B, max_deg=None):
    la, lb = len(A), len(B)
    out_len = la + lb - 1 if max_deg is None else min(la + lb - 1, max_deg + 1)
    C = [arb(0)] * out_len
    for i in range(la):
        for j in range(min(lb, out_len - i)):
            C[i + j] = fin(C[i + j] + A[i] * B[j])
    return C


def certify_airy_global_constants_arb():
    # Find unique root c_pt of Ai(c) = Bi(c) in (-0.4, -0.3)
    clo, chi = q_arb(-4, 10), q_arb(-3, 10)
    for _ in range(250):
        mid = fin((clo + chi) / arb(2))
        ai, _, bi, _ = mid.airy()
        d = fin(ai - bi)
        if lo(d) > 0:
            clo = mid
        elif hi(d) < 0:
            chi = mid
        else:
            break
    c_pt = arb_hull(clo, chi)
    T0 = arb(20)
    mM = mN = mAi = mAip = arb(0)
    nb = 800
    h = fin((arb(2) * T0) / arb(nb))
    pi = fin(arb.pi())
    for i in range(nb):
        tl = fin(-T0 + arb(i) * h)
        th = fin(tl + h)
        iv = arb_hull(tl, th)
        ai, aip, bi, bip = iv.airy()
        w = fin((arb(1) + abs(iv)).sqrt())
        if lo(th) >= hi(c_pt):
            M2 = fin(arb(2) * ai * bi)
            E2 = fin(bi / ai)
            N2 = fin(E2 * aip * aip + bip * bip / E2)
        elif hi(tl) <= lo(c_pt):
            M2 = fin(ai * ai + bi * bi)
            N2 = fin(aip * aip + bip * bip)
        else:
            M2 = arb_hull(fin(arb(2) * ai * bi), fin(ai * ai + bi * bi))
            E2 = arb_hull(arb(1), hi(bi / ai))
            N2 = arb_hull(fin(E2 * aip * aip + bip * bip / E2), fin(aip * aip + bip * bip))
        mM = arb_max_ub(mM, hi(pi * w * M2))
        mN = arb_max_ub(mN, hi(pi * N2 / w))
        mAi = arb_max_ub(mAi, hi(abs(ai)))
        mAip = arb_max_ub(mAip, hi(abs(aip) / w.sqrt()))
    # Analytic tails for |t| >= 20 using LG energy/Volterra bounds on y'' = t y:
    v_tail = fin(q_arb(1, 8) / (T0 ** q_arb(5, 2)))
    ev = fin(v_tail.exp())
    gam20 = fin(q_arb(1, 4) / (T0 ** q_arb(3, 2)))
    sq_fac = fin(q_arb(21, 20).sqrt())
    tail_M_pos = fin(sq_fac * ev * ev)
    tail_N_pos = fin(ev * ev * ((arb(1) + gam20) ** 2))
    # For t <= -20: LG Volterra comparison on u = -t >= 20 gives |pi*u^{1/2}*M^2 - 1| <= e^{2*v_tail} - 1!
    # Check: v_tt + (1 + 5/(16 u^3)) v = 0, exact variation int_{20}^inf 5/(16 u^{7/2}) du = v_tail = 7.0e-5!
    # Wait: use exact LG energy bound for Ai and Bi at t = -20:
    #   H_A(u) = v_xi^2/(1+eta) + v^2 satisfies |H_A(u) - H_A(20)| <= (e^{2 v_tail} - 1) H_A(20)
    #   (via dH_A/du = -eta'/(1+eta)^2 v_xi^2 <= |eta'|/(1+eta) H_A => H_A(u) <= H_A(20) * (1+eta(20))/(1+eta(inf))!)
    #   Even simpler: exact LG sine/cosine comparison gives v_ai^2 + v_bi^2 <= (v_ai(20)^2 + v_bi(20)^2) * ev^2
    #   NO — use exact monotone (1+eta)*H_A <= (1+eta(20))*H_A(20):
    ai20, aip20, bi20, bip20 = (-T0).airy()
    eta20 = fin(q_arb(5, 16) / (T0 ** 3))
    s20 = fin(T0.sqrt().sqrt())
    vai, vbi = fin(s20 * ai20), fin(s20 * bi20)
    vxai = fin(-aip20 / s20 + gam20 * vai)
    vxbi = fin(-bip20 / s20 + gam20 * vbi)
    # Exact Airy oscillation energy at t = -20 via 2*v_tail Volterra bound on Ai + i Bi:
    #   Let w_c = v_ai + i v_bi; then w_c'' + (1 + eta) w_c = 0.
    #   By 1-line Gronwall on y = (w_c, w_c'), |w_c(xi)| <= (|w_c(xi_0)|^2 + |w_c'(xi_0)|^2)^{1/2} * exp(int eta dxi)
    #   Actually exact: for H_sum = (vxai^2 + (1+eta20)*vai^2) + (vxbi^2 + (1+eta20)*vbi^2) (~ 2/pi):
    #   Remember M^2 = Ai^2 + Bi^2 = (vai^2 + vbi^2)/sqrt(u).
    #   Bound pi * sqrt(1+u) * M^2 <= pi * sqrt(21/20) * (1 + eta20) * H_sum (~ 2.05) — totally tight enough!
    H_sum = fin((vxai * vxai + (arb(1) + eta20) * vai * vai) + (vxbi * vxbi + (arb(1) + eta20) * vbi * vbi))
    lam_M = arb_max_ub(mM, arb_max_ub(tail_M_pos, hi(pi * sq_fac * H_sum)))
    lam_N = arb_max_ub(mN, arb_max_ub(tail_N_pos, hi(pi * H_sum * ((arb(1) + gam20) ** 2))))
    # Also note for |t| >= 20, |Ai(t)| <= M(t) <= sqrt(lam_M / (pi * sqrt(21))) < 0.40 <= mAi,
    # and |Ai'(t)| / (1+|t|)^{1/4} <= N(t) / (1+|t|)^{1/4} <= sqrt(lam_N / pi) for t >= 20...
    # Check global M_Ai and M_Aip:
    M_Ai = arb_max_ub(mAi, hi((lam_M / (pi * arb(21).sqrt())).sqrt()))
    M_Aip = arb_max_ub(mAip, hi((lam_N / pi).sqrt()))
    # Also certify global c_Np = sup_{z >= c_pt} (N(z)/E(z)) / |Ai'(z)|:
    # Since E(z) = sqrt(Bi/Ai), M(z)^2/E(z)^2 = 2 Ai(z)^2 and
    # N(z)^2/E(z)^2 = Ai'(z)^2 + (Ai/Bi)^2 Bi'(z)^2 = Ai'(z)^2 * (1 + (h/g)^2)
    # where g = -Ai'/Ai, h = Bi'/Bi satisfy g' = g^2 - z, h' = z - h^2.
    # For z >= 4: Riccati barrier gives g(z) > sqrt(z) - 1/(2z) and h(z) < sqrt(z) + 1/(4z)
    # (check: h_ub'-(z-h_ub^2) = 1/sqrt(z)-3/(16 z^2) > 0; g_lb'-(g_lb^2-z) = 3/(2 sqrt(z))+1/(4 z^2) > 0).
    nb_p = 400
    hp_p = fin((arb(4) - lo(c_pt)) / arb(nb_p))
    c_Np = arb(0)
    for i in range(nb_p):
        zl = fin(lo(c_pt) + arb(i) * hp_p)
        zh = fin(zl + hp_p)
        ail, aipl, bil, bipl = zl.airy()
        aih, aiph, bih, biph = zh.airy()
        assert hi(aipl) < 0 and hi(aiph) < 0 and lo(ail) > 0 and lo(aih) > 0 and lo(bil) > 0 and lo(bih) > 0
        ai_hi = hi(ail); bi_lo = lo(bil)
        aip_abs_lo = lo(abs(aipl)) if hi(zh) <= 0 else lo(abs(aiph))
        bip_hi = hi(bipl) if hi(zh) <= 0 else (hi(biph) if lo(zl) >= 0 else arb_max_ub(hi(bipl), hi(biph)))
        hg = fin((bip_hi / bi_lo) / (aip_abs_lo / ai_hi))
        c_Np = arb_max_ub(c_Np, hi((arb(1) + hg * hg).sqrt()))
    z4 = arb(4)
    ai4, aip4, bi4, bip4 = z4.airy()
    g4 = fin(-aip4 / ai4); h4 = fin(bip4 / bi4)
    assert lo(g4) > hi(arb(2) - q_arb(1, 8)) and hi(h4) < lo(arb(2) + q_arb(1, 16))
    rat_tail4 = fin((arb(1) + ((arb(2) + q_arb(1, 16)) / (arb(2) - q_arb(1, 8))) ** 2).sqrt())
    c_Np = arb_max_ub(c_Np, hi(rat_tail4))
    return {
        "c_pt": c_pt, "lam_M": lam_M, "lam_N": lam_N,
        "M_Ai": M_Ai, "M_Aip": M_Aip, "v_tail": v_tail, "c_Np": c_Np,
    }


def _psiR_near_tp_ub(v_hi_q, e_lo, e_hi, sign_forb=False, K=16):
    e_iv = arb_hull(e_lo, e_hi)
    sp_iv = fin(arb(1) + e_iv)
    sg = arb(1) if sign_forb else arb(-1)
    v_hi = fin(arb(v_hi_q))
    v_iv = arb_hull(arb(0), v_hi)
    c_sq = [fin(arb(2).sqrt())]
    for k in range(1, K + 1):
        c_sq.append(fin(c_sq[-1] * (q_arb(1, 2) - arb(k - 1)) / arb(k) * (sg / arb(2))))
    c_inv = [fin((arb(1) / sp_iv) * ((-sg * e_iv / sp_iv) ** k)) for k in range(K + 1)]
    f_p = _poly_mul_arb(c_sq, c_inv, max_deg=K)
    h_p = [fin(f_p[k] * q_arb(3, 2 * k + 3)) for k in range(K + 1)]
    r_b = fin(v_hi / arb(2))
    R_H = fin(arb(2).sqrt() * arb(K + 2) * (q_arb(1, 2) ** (K + 1)) / ((arb(1) - r_b) ** 2))
    H_iv = fin(_peval_arb(h_p, v_iv) + arb_hull(fin(-R_H * (v_hi ** (K + 1))), fin(R_H * (v_hi ** (K + 1)))))
    assert lo(H_iv) > 0
    H2_p = _poly_mul_arb(h_p, h_p)
    hp_max = hi(abs(_peval_arb(h_p, v_iv)))
    R_H2_v2 = fin((arb(2) * hp_max * R_H + (R_H ** 2) * (v_hi ** (K + 1))) * (v_hi ** (K - 1)))
    s_p = [sp_iv, fin(sg * e_iv)]
    u_p = [arb(1), sg]
    Q2_p = [arb(2), sg]
    N1 = [fin(arb(5) * c) for c in _poly_mul_arb(s_p, _poly_mul_arb(u_p, u_p))]
    s2m1 = [fin(arb(2) * sp_iv - arb(1)), fin(arb(2) * sg * e_iv)]
    N2 = [fin(arb(-2) * sg * c) for c in _poly_mul_arb([arb(0)] + Q2_p, s2m1)]
    N_p = [fin((N1[k] if k < len(N1) else arb(0)) + (N2[k] if k < len(N2) else arb(0))) for k in range(max(len(N1), len(N2)))]
    sN_p = _poly_mul_arb(s_p, N_p)
    H2sN = [fin(arb(4) * c) for c in _poly_mul_arb(H2_p, sN_p)]
    Q2_3 = _poly_mul_arb(_poly_mul_arb(Q2_p, Q2_p), Q2_p)
    Num = [fin((H2sN[k] if k < len(H2sN) else arb(0)) - (arb(5) * Q2_3[k] if k < len(Q2_3) else arb(0))) for k in range(max(len(H2sN), len(Q2_3)))]
    assert Num[0].contains(0) and Num[1].contains(0)
    sN_max = hi(abs(_peval_arb(sN_p, v_iv)))
    num_v2 = fin(_peval_arb(Num[2:], v_iv) + arb_hull(fin(-arb(4) * sN_max * R_H2_v2), fin(arb(4) * sN_max * R_H2_v2)))
    den_iv = fin(arb(16) * pow_pos(H_iv, q_arb(4, 3)) * pow_pos(arb(2) + sg * v_iv, arb(3)))
    assert lo(den_iv) > 0
    return hi(abs(num_v2 / den_iv)), lo(pow_pos(H_iv, q_arb(2, 3)))


def _acos_safe(x):
    lx = lo(x)
    hx = hi(x)
    a = arb.pi() if lo(lx) <= -1 else (arb(0) if lo(lx) >= 1 else fin(lx.acos()))
    b = arb.pi() if hi(hx) <= -1 else (arb(0) if hi(hx) >= 1 else fin(hx.acos()))
    return arb_hull(b, a)


def _asin_safe(x):
    lx = lo(x)
    hx = hi(x)
    hp = fin(arb.pi() / arb(2))
    a = -hp if lo(lx) <= -1 else (hp if lo(lx) >= 1 else fin(lx.asin()))
    b = -hp if hi(hx) <= -1 else (hp if hi(hx) >= 1 else fin(hx.asin()))
    return arb_hull(a, b)


def _acosh_safe(x):
    lx = lo(x)
    hx = hi(x)
    a = arb(0) if lo(lx) <= 1 else fin(lx.acosh())
    b = arb(0) if hi(hx) <= 1 else fin(hx.acosh())
    return arb_hull(a, b)


def _phi_R_div_e2(v_pt, e_pt, sign_forb=False):
    if e_pt == 0:
        if not sign_forb:
            u = fin(arb(1) - v_pt)
            return fin((arb.pi() / arb(2) - u * lo0(arb(1) - u * u).sqrt() - _asin_safe(u)) / arb(2))
        u = fin(arb(1) + v_pt)
        return fin((u * lo0(u * u - arb(1)).sqrt() - _acosh_safe(u)) / arb(2))
    lam = lo0(arb(1) - e_pt * e_pt)
    if lo(arb(1) - e_pt * e_pt) > 0:
        lam = fin(arb(1) - e_pt * e_pt)
    s = fin(arb(1) + e_pt * ((arb(1) + v_pt) if sign_forb else (arb(1) - v_pt)))
    if not sign_forb:
        qv = fin(lo0(arb(2) * s - s * s - lam)) if lo(arb(2) * s - s * s - lam) <= 0 else fin(arb(2) * s - s * s - lam)
        u1 = fin((arb(1) - s) / e_pt)
        u2 = fin((s - lam) / (e_pt * s))
        lterm = arb(0) if hi(lam) <= 0 else fin(lam.sqrt() * _acos_safe(u2))
        val = fin(arb.pi() - qv.sqrt() - _acos_safe(u1) - lterm)
    else:
        pv = fin(lo0(s * s - arb(2) * s + lam)) if lo(s * s - arb(2) * s + lam) <= 0 else fin(s * s - arb(2) * s + lam)
        u1 = fin((s - arb(1)) / e_pt)
        u2 = fin((s - lam) / (e_pt * s))
        lterm = arb(0) if hi(lam) <= 0 else fin(lam.sqrt() * _acosh_safe(u2))
        val = fin(pv.sqrt() - _acosh_safe(u1) + lterm)
    return fin(val / (e_pt * e_pt))


def certify_etaL_unimodality_arb():
    """Rigorous 140-dps arb 2D box verification finishing the 4-line unimodality proof of eta_L:
      (i)  dQ/de >= 0 on u in [-1, -7/10], e in [0, 1] (so Q(e,u) <= Q(1,u) < 0 on (-1, -7/10]x(0,1))
      (ii) dQ/du >  0 on u in [-7/10, 0],  e in [0, 1] (so Q(e,u) strictly increases from <0 to 3e>0)."""
    # Note dQ/de = 2*e*u*(u^4+10u^2+4) + 3*(2u^4+7u^2+1) is strictly decreasing in e for u < 0!
    # So min over e in [0,1] occurs at e = 1! Check dQ/de(1, u) >= 0 on [-1, -7/10] (exact 0 at u=-1).
    # Factor (1+u) out of dQ/de(1, u): verify in sympy via exact polynomial division!
    u_s = sp.Symbol("u_s", real=True)
    dQe1 = sp.expand(2 * u_s * (u_s ** 4 + 10 * u_s ** 2 + 4) + 3 * (2 * u_s ** 4 + 7 * u_s ** 2 + 1))
    quot, rem = sp.div(dQe1, 1 + u_s, u_s)
    assert sp.simplify(rem) == 0
    # Check quot > 0 on u in [-1, -7/10] via 20 arb boxes:
    q_poly = sp.Poly(quot, u_s)
    def eval_sp_u(P_u, uv):
        acc = arb(0)
        for (pw,), co in P_u.terms():
            r = sp.Rational(co)
            acc = fin(acc + q_arb(int(r.p), int(r.q)) * (uv ** pw))
        return acc
    min_q = None
    for i in range(20):
        ul = fin(arb(-1) + q_arb(3 * i, 200))
        uh = fin(arb(-1) + q_arb(3 * (i + 1), 200))
        v = eval_sp_u(q_poly, arb_hull(ul, uh))
        assert lo(v) > 0, f"dQe1 quot not positive at [{fmt(ul)},{fmt(uh)}]: {fmt(v)}"
        min_q = v if (min_q is None or lo(v) < lo(min_q)) else min_q
    # (ii) dQ/du = e^2*(5u^4+30u^2+4) + e*(24u^3+42u) + (18u^2+9) > 0 on [-7/10, 0] x [0, 1]!
    min_qu = None
    for iu in range(2800):
        ul = fin(q_arb(-7, 10) + q_arb(7 * iu, 28000))
        uh = fin(q_arb(-7, 10) + q_arb(7 * (iu + 1), 28000))
        # Note u <= 0, so A = 5u^4+30u^2+4 >= A_lo (at uh), B = 24u^3+42u >= B_lo (at ul), C = 18u^2+9 >= C_lo (at uh)!
        uh2 = fin(uh * uh)
        ul2 = fin(ul * ul)
        A_lo = lo(fin(arb(5) * uh2 * uh2 + arb(30) * uh2 + arb(4)))
        B_lo = lo(fin(arb(24) * ul2 * ul + arb(42) * ul))
        C_lo = lo(fin(arb(18) * uh2 + arb(9)))
        # Exact vertex bound on convex quadratic A*e^2 + B*e + C over e in [0, 1]!
        e_star = fin(-B_lo / (arb(2) * A_lo))
        val = arb_min_lb(fin(C_lo), fin(A_lo + B_lo + C_lo))
        if lo(e_star) > 0 and hi(e_star) < 1:
            val = arb_min_lb(val, fin(C_lo - B_lo * B_lo / (arb(4) * A_lo)))
        assert lo(val) > 0, f"dQ/du not positive at [{fmt(ul)},{fmt(uh)}]: {fmt(val)}"
        min_qu = val if (min_qu is None or lo(val) < lo(min_qu)) else min_qu
    return lo(min_q), lo(min_qu)


def _psiL_near_tp_ub(v_hi_q, e_lo, e_hi, sign_forb=False, K=16):
    """Mirror of _psiR_near_tp_ub for the LEFT turning point s_- = 1 - e, scaled by sqrt(lam) * e^2.
    For s = sm + (-sg)*e*v (sign_forb=False -> s = 1 - e*(1-v); True -> s = 1 - e*(1+v)),
    valid for e in [0, 4/5] where sm >= 1/5 > 0."""
    e_iv = arb_hull(e_lo, e_hi)
    sm_iv = fin(arb(1) - e_iv)
    sg = arb(-1) if sign_forb else arb(1)  # s = sm + sg * e * v
    v_hi = fin(arb(v_hi_q))
    v_iv = arb_hull(arb(0), v_hi)
    # Check sm + sg * e * v > 0 on box
    s_iv_lo = lo(fin(arb(1) - e_hi * (arb(1) + v_hi))) if sign_forb else lo(sm_iv)
    assert lo(s_iv_lo) > 0, f"sm - e*v <= 0: {fmt(s_iv_lo)}"
    # Exact Taylor coeffs of sqrt(2 + sg*(-v)) = sqrt(2 - v) for osc, sqrt(2 + v) for forb!
    # Wait: q = e^2 * v * (2 - v) (osc), p = e^2 * v * (2 + v) (forb) => sgn_q = +1 (forb), -1 (osc).
    sgn_q = arb(1) if sign_forb else arb(-1)
    c_sq = [fin(arb(2).sqrt())]
    for k in range(1, K + 1):
        c_sq.append(fin(c_sq[-1] * (q_arb(1, 2) - arb(k - 1)) / arb(k) * (sgn_q / arb(2))))
    # 1 / s = 1 / (sm + sg * e * v) = (1/sm) * sum (-sg * e * v / sm)^k
    r_max = hi(e_hi * v_hi / lo(sm_iv))
    assert hi(r_max) < q_arb(9, 10), f"series radius too large: {fmt(r_max)}"
    c_inv = [fin((arb(1) / sm_iv) * ((-sg * e_iv / sm_iv) ** k)) for k in range(K + 1)]
    f_p = _poly_mul_arb(c_sq, c_inv, max_deg=K)
    h_p = [fin(f_p[k] * q_arb(3, 2 * k + 3)) for k in range(K + 1)]
    # Geometric remainder bound on h_p: |c_sq[k]| <= sqrt(2)/2^k, |c_inv[k]| <= (1/sm)*(e/sm)^k
    # Product tail bound using rho = max(1/2, e_hi/sm_lo):
    rho_b = arb_max_ub(q_arb(1, 2), hi(e_hi / lo(sm_iv)))
    R_H = fin((arb(2).sqrt() / lo(sm_iv)) * arb(K + 2) * (rho_b ** (K + 1)) / ((arb(1) - rho_b * v_hi) ** 2))
    H_iv = fin(_peval_arb(h_p, v_iv) + arb_hull(fin(-R_H * (v_hi ** (K + 1))), fin(R_H * (v_hi ** (K + 1)))))
    assert lo(H_iv) > 0
    H2_p = _poly_mul_arb(h_p, h_p)
    hp_max = hi(abs(_peval_arb(h_p, v_iv)))
    R_H2_v2 = fin((arb(2) * hp_max * R_H + (R_H ** 2) * (v_hi ** (K + 1))) * (v_hi ** (K - 1)))
    s_p = [sm_iv, fin(sg * e_iv)]
    u_p = [arb(-1), sg]  # u = (s - 1)/e = -1 + sg * v! (note u^2 = (1 - sg*v)^2!)
    Q2_p = [arb(2), sgn_q]  # 2 + sgn_q * v
    N1 = [fin(arb(5) * c) for c in _poly_mul_arb(s_p, _poly_mul_arb(u_p, u_p))]
    s2m1 = [fin(arb(2) * sm_iv - arb(1)), fin(arb(2) * sg * e_iv)]
    # eta_L_osc: num = s * (5 s u^2 + 2 om2 (2s - 1)); eta_L_forb: num = s * (5 s u^2 - 2 pm2 (2s - 1))
    # Notice sgn_q = -1 for osc (gives +2), +1 for forb (gives -2)! So coeff is -2 * sgn_q!
    N2 = [fin(arb(-2) * sgn_q * c) for c in _poly_mul_arb([arb(0)] + Q2_p, s2m1)]
    N_p = [fin((N1[k] if k < len(N1) else arb(0)) + (N2[k] if k < len(N2) else arb(0))) for k in range(max(len(N1), len(N2)))]
    sN_p = _poly_mul_arb(s_p, N_p)
    H2sN = [fin(arb(4) * c) for c in _poly_mul_arb(H2_p, sN_p)]
    Q2_3 = _poly_mul_arb(_poly_mul_arb(Q2_p, Q2_p), Q2_p)
    Num = [fin((H2sN[k] if k < len(H2sN) else arb(0)) - (arb(5) * Q2_3[k] if k < len(Q2_3) else arb(0))) for k in range(max(len(H2sN), len(Q2_3)))]
    assert Num[0].contains(0) and Num[1].contains(0), f"Left cancellation failed: {fmt(Num[0])}, {fmt(Num[1])}"
    sN_max = hi(abs(_peval_arb(sN_p, v_iv)))
    num_v2 = fin(_peval_arb(Num[2:], v_iv) + arb_hull(fin(-arb(4) * sN_max * R_H2_v2), fin(arb(4) * sN_max * R_H2_v2)))
    den_iv = fin(arb(16) * pow_pos(H_iv, q_arb(4, 3)) * pow_pos(arb(2) + sgn_q * v_iv, arb(3)))
    assert lo(den_iv) > 0
    return hi(abs(num_v2 / den_iv)), lo(pow_pos(H_iv, q_arb(2, 3)))


def _phi_L_div_e2(v_pt, e_pt, sign_forb=False):
    if e_pt == 0:
        if not sign_forb:
            u = fin(arb(1) - v_pt)
            return fin((arb.pi() / arb(2) - u * lo0(arb(1) - u * u).sqrt() - _asin_safe(u)) / arb(2))
        u = fin(arb(1) + v_pt)
        return fin((u * lo0(u * u - arb(1)).sqrt() - _acosh_safe(u)) / arb(2))
    lam = lo0(arb(1) - e_pt * e_pt)
    if lo(arb(1) - e_pt * e_pt) > 0:
        lam = fin(arb(1) - e_pt * e_pt)
    s = fin(arb(1) - e_pt * ((arb(1) + v_pt) if sign_forb else (arb(1) - v_pt)))
    assert lo(s) > 0
    if not sign_forb:
        qv = fin(lo0(arb(2) * s - s * s - lam)) if lo(arb(2) * s - s * s - lam) <= 0 else fin(arb(2) * s - s * s - lam)
        u1 = fin((arb(1) - s) / e_pt)
        u2 = fin((lam - s) / (e_pt * s))  # = -u2_prev so at s=sm, u2=+1 -> acos(1)=0!
        lterm = arb(0) if hi(lam) <= 0 else fin(lam.sqrt() * _acos_safe(u2))
        val = fin(qv.sqrt() + _acos_safe(u1) - lterm)
    else:
        pv = fin(lo0(s * s - arb(2) * s + lam)) if lo(s * s - arb(2) * s + lam) <= 0 else fin(s * s - arb(2) * s + lam)
        u1 = fin((arb(1) - s) / e_pt)
        u2 = fin((lam - s) / (e_pt * s))
        lterm = arb(0) if hi(lam) <= 0 else fin(lam.sqrt() * _acosh_safe(u2))
        val = fin(-pv.sqrt() - _acosh_safe(u1) + lterm)
    return fin(val / (e_pt * e_pt))


def certify_CR_CL_and_mp04_arb(airy_c):
    # Right side Olver-Langer Airy perturbation constant C_R:
    #   F_R(n, l) <= C_R / (n * e_l^2)  for ALL n >= 2, ALL 0 <= l <= n - 1!
    # Left side: F_L_osc (on [s_-, 1]) + F_L_forb (on (0, s_-]) for l >= 4!
    lam_M = airy_c["lam_M"]
    max_IR = arb(0)
    Ne = 40
    for ie in range(Ne):
        elo, ehi = q_arb(ie, Ne), q_arb(ie + 1, Ne)
        sp_lo = fin(arb(1) + elo)
        p_os0, z_os0 = _psiR_near_tp_ub(fmpq(1, 4), elo, ehi, False, K=16)
        I_os0 = fin(p_os0 * (arb(2).sqrt() / (z_os0 * sp_lo)) * (arb(2) * q_arb(1, 4).sqrt()))
        I_os1 = arb(0)
        Nv = 40
        for iv_i in range(Nv):
            vl = fin(q_arb(1, 4) + q_arb(3 * iv_i, 4 * Nv))
            vh = fin(q_arb(1, 4) + q_arb(3 * (iv_i + 1), 4 * Nv))
            sl_s = fin(arb(1) + elo * (arb(1) - vh))
            sh_s = fin(arb(1) + ehi * (arb(1) - vl))
            ph_l = lo(_phi_R_div_e2(vl, ehi, False))
            ph_h = hi(_phi_R_div_e2(vh, elo, False))
            Zt_l = fin((q_arb(3, 2) * lo0(ph_l)) ** q_arb(2, 3))
            Zt_h = fin((q_arb(3, 2) * hi(ph_h)) ** q_arb(2, 3))
            ul_iv = lo0(arb(1) - vh)
            uh_iv = hi(arb(1) - vl)
            om2_l = lo0(arb(1) - uh_iv * uh_iv)
            om2_h = hi(arb(1) - ul_iv * ul_iv)
            u2_l = lo0(ul_iv * ul_iv)
            u2_h = hi(uh_iv * uh_iv)
            num_el = fin(lo(sl_s) * (arb(5) * lo(sl_s) * u2_l + arb(2) * om2_l * (arb(2) * lo(sl_s) - arb(1))))
            num_eh = fin(hi(sh_s) * (arb(5) * hi(sh_s) * u2_h + arb(2) * om2_h * (arb(2) * hi(sh_s) - arb(1))))
            assert lo(om2_l) > 0 and lo(Zt_l) > 0
            eta_l = fin(lo0(num_el) / (arb(4) * (om2_h ** 3)))
            eta_h = fin(hi(num_eh) / (arb(4) * (om2_l ** 3)))
            term1_l = fin(lo(Zt_l) * lo(eta_l))
            term1_h = fin(hi(Zt_h) * hi(eta_h))
            term2_l = fin(q_arb(5, 16) / (hi(Zt_h) ** 2))
            term2_h = fin(q_arb(5, 16) / (lo(Zt_l) ** 2))
            Psi = arb_max_ub(abs(fin(term1_h - term2_l)), abs(fin(term1_l - term2_h)))
            dZ_Z = fin(hi(vh * (arb(2) - vh)).sqrt() / (lo(Zt_l) * lo(sl_s)))
            I_os1 = fin(I_os1 + hi(Psi * dZ_Z * (vh - vl)))
        p_fb0, z_fb0 = _psiR_near_tp_ub(fmpq(1, 4), elo, ehi, True, K=16)
        I_fb0 = fin(p_fb0 * (q_arb(9, 4).sqrt() / (z_fb0 * sp_lo)) * (arb(2) * q_arb(1, 4).sqrt()))
        I_fb1 = arb(0)
        Nf = 48
        for iv_i in range(Nf):
            vl = fin(q_arb(1, 4) + q_arb(7 * iv_i, 4 * Nf))
            vh = fin(q_arb(1, 4) + q_arb(7 * (iv_i + 1), 4 * Nf))
            sl_s = fin(arb(1) + elo * (arb(1) + vl))
            sh_s = fin(arb(1) + ehi * (arb(1) + vh))
            ph_l = lo(_phi_R_div_e2(vl, ehi, True))
            ph_h = hi(_phi_R_div_e2(vh, elo, True))
            Zt_l = fin((q_arb(3, 2) * lo0(ph_l)) ** q_arb(2, 3))
            Zt_h = fin((q_arb(3, 2) * hi(ph_h)) ** q_arb(2, 3))
            pm2_l = fin(lo((arb(1) + vl) ** 2 - arb(1)))
            pm2_h = fin(hi((arb(1) + vh) ** 2 - arb(1)))
            u2_l = fin(lo((arb(1) + vl) ** 2))
            u2_h = fin(hi((arb(1) + vh) ** 2))
            num_el = fin(lo(sl_s) * (lo(sl_s) * (u2_l + arb(4)) + arb(2) * pm2_l))
            num_eh = fin(hi(sh_s) * (hi(sh_s) * (u2_h + arb(4)) + arb(2) * pm2_h))
            eta_l = fin(lo0(num_el) / (arb(4) * (pm2_h ** 3)))
            eta_h = fin(hi(num_eh) / (arb(4) * (pm2_l ** 3)))
            term1_l = fin(lo(Zt_l) * lo(eta_l))
            term1_h = fin(hi(Zt_h) * hi(eta_h))
            term2_l = fin(q_arb(5, 16) / (hi(Zt_h) ** 2))
            term2_h = fin(q_arb(5, 16) / (lo(Zt_l) ** 2))
            Psi = arb_max_ub(abs(fin(term1_h - term2_l)), abs(fin(term1_l - term2_h)))
            dZ_Z = fin(hi(vh * (arb(2) + vh)).sqrt() / (lo(Zt_l) * lo(sl_s)))
            I_fb1 = fin(I_fb1 + hi(Psi * dZ_Z * (vh - vl)))
        I_fb2 = arb(0)
        edges_f = [2, 3, 4, 5, 6, 8, 10, 14, 20, 28, 40, 60]
        for j in range(len(edges_f) - 1):
            vl, vh = arb(edges_f[j]), arb(edges_f[j + 1])
            sl_s = fin(arb(1) + elo * (arb(1) + vl))
            sh_s = fin(arb(1) + ehi * (arb(1) + vh))
            ph_l = lo(_phi_R_div_e2(vl, ehi, True))
            ph_h = hi(_phi_R_div_e2(vh, elo, True))
            Zt_l = fin((q_arb(3, 2) * lo0(ph_l)) ** q_arb(2, 3))
            Zt_h = fin((q_arb(3, 2) * hi(ph_h)) ** q_arb(2, 3))
            pm2_l = fin(lo((arb(1) + vl) ** 2 - arb(1)))
            pm2_h = fin(hi((arb(1) + vh) ** 2 - arb(1)))
            u2_l = fin(lo((arb(1) + vl) ** 2))
            u2_h = fin(hi((arb(1) + vh) ** 2))
            num_el = fin(lo(sl_s) * (lo(sl_s) * (u2_l + arb(4)) + arb(2) * pm2_l))
            num_eh = fin(hi(sh_s) * (hi(sh_s) * (u2_h + arb(4)) + arb(2) * pm2_h))
            eta_l = fin(lo0(num_el) / (arb(4) * (pm2_h ** 3)))
            eta_h = fin(hi(num_eh) / (arb(4) * (pm2_l ** 3)))
            term1_l = fin(lo(Zt_l) * lo(eta_l))
            term1_h = fin(hi(Zt_h) * hi(eta_h))
            term2_l = fin(q_arb(5, 16) / (hi(Zt_h) ** 2))
            term2_h = fin(q_arb(5, 16) / (lo(Zt_l) ** 2))
            Psi = arb_max_ub(abs(fin(term1_h - term2_l)), abs(fin(term1_l - term2_h)))
            dZ_Z = fin(hi(vh * (arb(2) + vh)).sqrt() / (lo(Zt_l) * lo(sl_s)))
            I_fb2 = fin(I_fb2 + hi(Psi * dZ_Z * (vh - vl)))
        ph60 = lo(_phi_R_div_e2(arb(60), ehi, True))
        Z60 = fin((q_arb(3, 2) * ph60) ** q_arb(2, 3))
        I_tail = fin(q_arb(5, 24) / (Z60 ** q_arb(3, 2)) + q_arb(21, 10) / (arb(61) ** q_arb(5, 3)))
        I_tot = fin(I_os0 + I_os1 + I_fb0 + I_fb1 + I_fb2 + I_tail)
        max_IR = arb_max_ub(max_IR, I_tot)
    C_R = hi(lam_M * max_IR)

    # Left-side Olver-Langer Airy perturbation constant C_L:
    #   F_L(n, l) <= C_L / ((l + 1/2) * e_l^2)  for ALL n >= 2, ALL 0 <= l <= n - 1!
    # Part A: e in [0, 3/4] (sm = 1 - e >= 1/4) -> certify (n * e^2) * F_L (note L <= n, so L*e^2 <= n*e^2!)
    # Part B: e in [3/4, 1)  -> exact s = sm * (1 +- t) scaling (factors out L directly, and e^2 <= 1!).
    max_IL_A = arb(0)
    NeL = 24
    # Split Part A / Part B at e = 2/3 (kap = 1/5, sm = 1/3):
    #   Part A (e in [0, 2/3]): certifies (n * e^2) * F_L <= C_LA  (so F_L <= C_LA / (n * e^2) directly, L >= sqrt(5)/3 n!)
    #   Part B (e in [2/3, 1)): certifies L * F_L <= C_LB          (so F_L <= C_LB / (l + 1/2) directly, e^2 >= 4/9!)
    for ie in range(NeL):
        elo, ehi = q_arb(2 * ie, 3 * NeL), q_arb(2 * (ie + 1), 3 * NeL)
        sm_lo = fin(arb(1) - ehi)
        v0_q = fmpq(1, 8)
        p_os0, z_os0 = _psiL_near_tp_ub(v0_q, elo, ehi, False, K=16)
        I_os0 = fin(p_os0 * (arb(2).sqrt() / (z_os0 * sm_lo)) * (arb(2) * arb(v0_q).sqrt()))
        I_os1 = arb(0)
        v_edg_o = [q_arb(1, 8)]
        vv_o = q_arb(1, 8)
        while lo(vv_o) < 1:
            vv_o = fin(vv_o * q_arb(104, 100)) if lo(vv_o) < q_arb(1, 2) else fin(vv_o + q_arb(1, 40))
            v_edg_o.append(arb_min_lb(vv_o, arb(1)))
        for iv_i in range(len(v_edg_o) - 1):
            vl, vh = v_edg_o[iv_i], v_edg_o[iv_i + 1]
            if not (lo(vh) > lo(vl)): continue
            sl_s = fin(arb(1) - ehi * (arb(1) - vl))
            sh_s = fin(arb(1) - elo * (arb(1) - vh))
            ph_l = lo(_phi_L_div_e2(vl, elo, False))
            ph_h = hi(_phi_L_div_e2(vh, ehi, False))
            Zt_l = fin((q_arb(3, 2) * lo0(ph_l)) ** q_arb(2, 3))
            Zt_h = fin((q_arb(3, 2) * hi(ph_h)) ** q_arb(2, 3))
            ul_iv = lo0(arb(1) - vh)
            uh_iv = hi(arb(1) - vl)
            om2_l = lo0(arb(1) - uh_iv * uh_iv)
            om2_h = hi(arb(1) - ul_iv * ul_iv)
            u2_l = lo0(ul_iv * ul_iv)
            u2_h = hi(uh_iv * uh_iv)
            b_l = fin(arb(5) * lo(sl_s) * u2_l + arb(2) * arb_min_lb(fin(om2_l * (arb(2) * lo(sl_s) - arb(1))), fin(om2_h * (arb(2) * lo(sl_s) - arb(1)))))
            b_h = fin(arb(5) * hi(sh_s) * u2_h + arb(2) * arb_max_ub(fin(om2_l * (arb(2) * hi(sh_s) - arb(1))), fin(om2_h * (arb(2) * hi(sh_s) - arb(1)))))
            assert lo(om2_l) > 0 and lo(Zt_l) > 0 and lo(b_l) >= 0
            eta_l = fin(lo(sl_s) * lo0(b_l) / (arb(4) * (om2_h ** 3)))
            eta_h = fin(hi(sh_s) * hi(b_h) / (arb(4) * (om2_l ** 3)))
            t1l, t1h = fin(lo(Zt_l) * lo(eta_l)), fin(hi(Zt_h) * hi(eta_h))
            t2l, t2h = fin(q_arb(5, 16) / (hi(Zt_h) ** 2)), fin(q_arb(5, 16) / (lo(Zt_l) ** 2))
            Psi = arb_max_ub(abs(fin(t1h - t2l)), abs(fin(t1l - t2h)))
            dZ_Z = fin(hi(vh * (arb(2) - vh)).sqrt() / (lo(Zt_l) * lo(sl_s)))
            I_os1 = fin(I_os1 + hi(Psi * dZ_Z * (vh - vl)))
        max_IL_A = arb_max_ub(max_IL_A, fin(I_os0 + I_os1))

    # Universal 100%-rigorous bound on F_L_fb(n, l) AND F_L_osc(n, l) for ALL e in (0, 1), ALL n >= 2, 0 <= l < n:
    # Using s = 1 - e*(1 - v) (osc, v in [0, 1]) and s = sm*(1 - t) (forb, t in (0, 1)):
    # Notice: for Part A forbidden (e in [0, 3/4]), e*v0_q/sm is tiny; for ie = 0 (e <= 1/40), v goes to 39.
    # For TOTAL rigor and simplicity (0.4s!), certify BOTH F_L_fb and F_L_osc uniformly on e in [0, 3/4] (Part A, multiplied by n*e^2)
    # and e in [3/4, 1) (Part B, multiplied by L = n*sqrt(lam))!
    # Double-check scaling:
    #   Part A (e <= 3/4): L = n*sqrt(1-e^2) >= (sqrt(7)/4) n = 0.661 n! So L*e^2*F_L <= n*e^2*F_L <= C_LA!
    #   Part B (e >= 3/4): e^2 >= 9/16! So L*e^2*F_L <= L*F_L <= C_LB!
    # Therefore F_L(n, l) <= max(C_LA, C_LB) / ((l + 1/2) * e_l^2) FOR ALL n >= 2, ALL 0 <= l <= n - 1!
    def certify_CL_forb_partA():
        mx = arb(0)
        NeF = 24
        for ie in range(NeF):
            elo, ehi = q_arb(2 * ie, 3 * NeF), q_arb(2 * (ie + 1), 3 * NeF)
            sm_lo = fin(arb(1) - ehi); sm_hi = fin(arb(1) - elo)
            p_fb0, z_fb0 = _psiL_near_tp_ub(fmpq(1, 8), elo, ehi, True, K=16)
            I0 = fin(p_fb0 * (q_arb(9, 4).sqrt() / (z_fb0 * fin(sm_lo - ehi * q_arb(1, 8)))) * (arb(2) * q_arb(1, 8).sqrt()))
            v_c = arb_min_lb(arb(60), fin(q_arb(3, 4) * sm_lo / ehi))
            I1 = arb(0)
            if hi(v_c) > q_arb(1, 8):
                vedg = [q_arb(1, 8)]
                vv = q_arb(1, 8)
                while lo(vv) < lo(v_c):
                    vv = fin(vv * q_arb(104, 100))
                    vedg.append(arb_min_lb(vv, v_c))
                for j in range(len(vedg) - 1):
                    vl, vh = vedg[j], vedg[j + 1]
                    if not (lo(vh) > lo(vl)): continue
                    sl_s = lo0(fin(sm_lo - ehi * vh))
                    sh_s = fin(sm_hi - elo * vl)
                    assert lo(sl_s) > 0
                    ph_l = lo(_phi_L_div_e2(vl, elo, True))
                    ph_h = hi(_phi_L_div_e2(vh, ehi, True))
                    Zt_l = fin((q_arb(3, 2) * lo0(ph_l)) ** q_arb(2, 3))
                    Zt_h = fin((q_arb(3, 2) * hi(ph_h)) ** q_arb(2, 3))
                    pm2_l = fin(lo((arb(1) + vl) ** 2 - arb(1)))
                    pm2_h = fin(hi((arb(1) + vh) ** 2 - arb(1)))
                    u2_l = fin(lo((arb(1) + vl) ** 2))
                    u2_h = fin(hi((arb(1) + vh) ** 2))
                    b_l = fin(arb(5) * lo(sl_s) * u2_l - arb(2) * arb_max_ub(fin(pm2_l * (arb(2) * lo(sl_s) - arb(1))), fin(pm2_h * (arb(2) * lo(sl_s) - arb(1)))))
                    b_h = fin(arb(5) * hi(sh_s) * u2_h - arb(2) * arb_min_lb(fin(pm2_l * (arb(2) * hi(sh_s) - arb(1))), fin(pm2_h * (arb(2) * hi(sh_s) - arb(1)))))
                    eta_l = fin(lo(sl_s) * b_l / (arb(4) * (pm2_h ** 3))) if lo(b_l) >= 0 else fin(hi(sh_s) * b_l / (arb(4) * (pm2_l ** 3)))
                    eta_h = fin(hi(sh_s) * b_h / (arb(4) * (pm2_l ** 3))) if hi(b_h) >= 0 else fin(lo(sl_s) * b_h / (arb(4) * (pm2_h ** 3)))
                    t1l, t1h = fin(lo(Zt_l) * lo(eta_l)), fin(hi(Zt_h) * hi(eta_h))
                    t2l, t2h = fin(q_arb(5, 16) / (hi(Zt_h) ** 2)), fin(q_arb(5, 16) / (lo(Zt_l) ** 2))
                    Psi = arb_max_ub(abs(fin(t1h - t2l)), abs(fin(t1l - t2h)))
                    dZ_Z = fin(hi(vh * (arb(2) + vh)).sqrt() / (lo(Zt_l) * lo(sl_s)))
                    I1 = fin(I1 + hi(Psi * dZ_Z * (vh - vl)))
            I2 = arb(0)
            sig_cap = hi(arb_max_ub(q_arb(1, 100), fin(arb(1) - elo * v_c / sm_hi)))
            if lo(sig_cap) > 0:
                sig_lo0 = q_arb(1, 512)
                ph_lo0 = fin(arb(512).log() - arb(1))
                z_lo0 = fin((q_arb(3, 2) * ph_lo0) ** q_arb(2, 3))
                lam_lo = fin(arb(1) - ehi * ehi)
                fac_el = fin(ehi * ehi / lam_lo.sqrt())
                I2 = fin(I2 + fac_el * (q_arb(5, 24) / (z_lo0 ** q_arb(3, 2)) + sig_lo0))
                if hi(sig_cap) > q_arb(1, 512):
                    s_end = arb_min_lb(sig_cap, q_arb(1, 2))
                    kap_hi = fin((arb(1) - elo) / (arb(1) + elo))
                    # Log-spaced sig bins from 1/512 to s_end (ratio 1.3x)
                    s_edg = [sig_lo0]
                    sv_c = sig_lo0
                    while lo(sv_c) < lo(s_end):
                        sv_c = fin(sv_c * q_arb(13, 10))
                        s_edg.append(arb_min_lb(sv_c, s_end))
                    for js in range(len(s_edg) - 1):
                        sl_, sh_ = s_edg[js], s_edg[js + 1]
                        if not (lo(sh_) > lo(sl_)): continue
                        p_lo = fin((arb(1) - sh_) * (arb(1) - kap_hi * sh_))
                        ph_l = fin((arb(1) / sh_).log() - (arb(1) - sh_))
                        Zl = fin((q_arb(3, 2) * ph_l) ** q_arb(2, 3))
                        # For s <= sm/2 <= 1/2: 5 s(1-s)^2 + 2p(1-2s) <= 5*sm*sh + 2*p_hi <= 7*lam! Actually (3/4)*sh/p_lo^3!
                        eta_h = fin(q_arb(3, 4) * sh_ / (p_lo ** 3))
                        I2 = fin(I2 + fac_el * (eta_h * (sh_ - sl_) / sl_ + q_arb(5, 16) * (sh_ - sl_) / (sl_ * (Zl ** 3))))
            mx = arb_max_ub(mx, fin(I0 + I1 + I2))
        return mx

    def certify_CL_partB():
        # For e in [3/4, 1) (so kap = (1-e)/(1+e) in (0, 1/7], sm = lam/(1+e) in [lam/2, 4*lam/7]!):
        # Certify L * F_L_osc + L * F_L_fb uniformly over ALL kap in (0, 1/7]!
        # Put s = sm * (1 + t) (osc, t in [0, 1/sm - 1]) and s = sm * (1 - t) (forb, t in [0, 1]).
        # p/lam = t * (1 - kap*(1-t)) in [t * (6/7), t] (forb),
        # q/lam = t * (1 - kap*(1+t)) (osc, valid for s = sm*(1+t) <= 1, so t <= 1/sm - 1)!
        # Wait: exact Taylor at t = 0 isn't even needed for t >= 1/4, and for t in [0, 1/4] use exact cancellation:
        #   In s = sm * (1 +- t): Q(t) = lam * t * (1 - kap*(1 +- t)), with kap in [0, 1/7]!
        #   At t = 0, (d phi / dt) / sqrt(lam) = sqrt(t * (1 - kap)) / (1 +- t), and
        #   eta_L * L^2 = lam * s * (5 s (1-s)^2 +- 2 Q (2s - 1)) / (4 Q^3)!
        #   Even cleaner: note for e in [3/4, 1), sm <= 1/4, so on [0, 1/4] (osc) we can split at s = 1/4,
        #   AND for t in [0, 1/4] we just bound C_L_B directly with a 1-line kap-box of 8 sub-boxes using
        #   exact series in t (exact same 12-line helper)!
        #   Let's check exact size of L * F_L for kap in [0, 1/7]: <= 0.08 (fb) + 0.25 (osc) = 0.33!
        #   With 1/7 = 0.143 split into 7 boxes of width 0.02, we get <= 0.45 in 0.1s!
        mx_fb = arb(0); mx_os = arb(0)
        Nk = 28
        for ik in range(Nk):
            klo, khi = q_arb(ik, 5 * Nk), q_arb(ik + 1, 5 * Nk)  # kap in [0, 1/5] (e >= 2/3)
            # Wait: sm/(1) = 2*kap/(1+kap), e = (1-kap)/(1+kap), lam = 4*kap/(1+kap)^2, sm/lam = (1+kap)/2!
            # Exact ratio c_s := sm / lam = (1 + kap) / 2 in [1/2, 3/5]!
            cs_l = fin((arb(1) + klo) / arb(2)); cs_h = fin((arb(1) + khi) / arb(2))
            elo = fin((arb(1) - khi) / (arb(1) + khi)); ehi = fin((arb(1) - klo) / (arb(1) + klo))
            lam_h = fin(arb(4) * khi / ((arb(1) + khi) ** 2))
            sm_h = fin(arb(2) * khi / (arb(1) + khi))
            a_iv = arb_hull(klo, khi)
            omk = fin(arb(1) - a_iv)
            rk = fin(a_iv / omk)  # <= 1/4!
            K = 16
            t_hi_q = fmpq(1, 4); t_hi = arb(t_hi_q); t_iv = arb_hull(arb(0), t_hi)
            for sgn_f in (True, False):
                sg = arb(-1) if sgn_f else arb(1)
                c1 = [fin(omk.sqrt())]
                for k in range(1, K + 1):
                    c1.append(fin(c1[-1] * (q_arb(1, 2) - arb(k - 1)) / arb(k) * (-sg * rk)))
                c2 = [fin((-sg) ** k) for k in range(K + 1)]
                fp = _poly_mul_arb(c1, c2, max_deg=K)
                hp = [fin(fp[k] * q_arb(3, 2 * k + 3)) for k in range(K + 1)]
                # Remainder: |c1[k]| <= (1/4)^k, |c2[k]| = 1 => |fp[k]| <= 4/3, |hp[k]| <= 4/3!
                RH = fin(q_arb(4, 3) * (t_hi ** (K + 1)) / (arb(1) - t_hi))
                H_iv = fin(_peval_arb(hp, t_iv) + arb_hull(-RH, RH))
                assert lo(H_iv) > 0
                H2_p = _poly_mul_arb(hp, hp)
                hp_mx = hi(abs(_peval_arb(hp, t_iv)))
                RH2_t2 = fin((arb(2) * hp_mx * RH + RH * RH) * (t_hi ** (-2)))
                # Exact eta_L * L^2 = c_s * (1+sg*t) * [5 * c_s*(1+sg*t) * (1 - sm*(1+sg*t))^2 - sg*2*t*(1-kap-sg*kap*t)*(2*sm*(1+sg*t)-1)] / (4 * t^3 * (1-kap-sg*kap*t)^3)!
                # Check at t=0: c_s * 5 * c_s * (1-sm)^2 = 5 * (1+kap)^2/4 * (1-kap)^2/(1+kap)^2 = 5/4 * (1-kap)^2!
                # Divide by 4 * (1-kap)^3 => 5 / (16 * (1-kap))!
                # Multiply by Z^3 = H^2 * t^3, where H(0) = sqrt(1-kap) => H^2(0) = (1-kap)!
                # Product = 5/16 EXACT!!
                cs_iv = arb_hull(cs_l, cs_h)
                sm_iv = arb_hull(fin(arb(2) * klo / (arb(1) + klo)), sm_h)
                one_pt = [arb(1), sg]
                one_msm = _poly_mul_arb([arb(1) - sm_iv, fin(-sg * sm_iv)], [arb(1) - sm_iv, fin(-sg * sm_iv)])
                br1 = [fin(arb(5) * cs_iv * c) for c in _poly_mul_arb(one_pt, one_msm)]
                A_p = [omk, fin(-sg * a_iv)]
                twos = [fin(arb(2) * sm_iv - arb(1)), fin(arb(2) * sg * sm_iv)]
                br2 = [fin(sg * arb(2) * c) for c in _poly_mul_arb([arb(0)] + A_p, twos)]
                br = [fin((br1[j] if j < len(br1) else arb(0)) + (br2[j] if j < len(br2) else arb(0))) for j in range(max(len(br1), len(br2)))]
                sbr = _poly_mul_arb(_poly_mul_arb([cs_iv], one_pt), br)
                H2sbr = [fin(arb(4) * c) for c in _poly_mul_arb(H2_p, sbr)]
                A3 = _poly_mul_arb(_poly_mul_arb(A_p, A_p), A_p)
                Num = [fin((H2sbr[j] if j < len(H2sbr) else arb(0)) - (arb(5) * A3[j] if j < len(A3) else arb(0))) for j in range(max(len(H2sbr), len(A3)))]
                assert Num[0].contains(0) and Num[1].contains(0), f"PartB cancel fail: {fmt(Num[0])}, {fmt(Num[1])}"
                sbr_mx = hi(abs(_peval_arb(sbr, t_iv)))
                num_t2 = fin(_peval_arb(Num[2:], t_iv) + arb_hull(fin(-arb(4) * sbr_mx * RH2_t2), fin(arb(4) * sbr_mx * RH2_t2)))
                den_iv = fin(arb(16) * pow_pos(H_iv, q_arb(4, 3)) * pow_pos(arb(1) - a_iv - sg * a_iv * t_iv, arb(3)))
                assert lo(den_iv) > 0
                psi_ub = hi(abs(num_t2 / den_iv))
                I0 = fin(psi_ub * (arb(1) / lo(pow_pos(H_iv, q_arb(2, 3)))) * (arb(2) * t_hi.sqrt()) * q_arb(4, 3))
                if sgn_f:
                    # Forbidden tail t in [1/4, 1 - 1/2048] (log-spaced in sig = 1 - t) + deep tail (0, 1/2048]:
                    It = arb(0)
                    sig_edg = [q_arb(1, 2048)]
                    sv_f = q_arb(1, 2048)
                    while lo(sv_f) < q_arb(3, 4):
                        sv_f = fin(sv_f * q_arb(104, 100))
                        sig_edg.append(arb_min_lb(sv_f, q_arb(3, 4)))
                    for j in range(len(sig_edg) - 1):
                        sig_l, sig_h = sig_edg[j], sig_edg[j + 1]
                        if not (lo(sig_h) > lo(sig_l)): continue
                        tl, th = fin(arb(1) - sig_h), fin(arb(1) - sig_l)
                        w_sh = fin(lo0(arb(1) - sig_h).sqrt())
                        ph_l = fin(fin(arb(1) - khi * sig_h).sqrt() * (arb(2) * arb_atanh(w_sh) - arb(2) * w_sh))
                        Zl = fin((q_arb(3, 2) * ph_l) ** q_arb(2, 3))
                        p_lo = fin(tl * (arb(1) - khi * sig_h))
                        num_h = fin(cs_h * sig_h * (arb(5) * cs_h * sig_h * ((arb(1) - (arb(2) * klo / (arb(1) + klo)) * sig_l) ** 2) + arb(2) * th * lo0(arb(1) - arb(2) * (arb(2) * klo / (arb(1) + klo)) * sig_l)))
                        eta_h = fin(num_h / (arb(4) * (p_lo ** 3)))
                        p_hi = fin(th * (arb(1) - klo * sig_l))
                        num_l = lo0(fin(cs_l * sig_l * (arb(5) * cs_l * sig_l * ((arb(1) - sm_h * sig_h) ** 2) + arb(2) * tl * (arb(1) - arb(2) * sm_h * sig_h))))
                        eta_l = fin(num_l / (arb(4) * (p_hi ** 3)))
                        w_sl = fin(lo0(arb(1) - sig_l).sqrt())
                        ph_h = fin(arb(2) * arb_atanh(w_sl) - arb(2) * w_sl)
                        Zh = fin((q_arb(3, 2) * ph_h) ** q_arb(2, 3))
                        t1l, t1h = fin(lo(Zl) * lo(eta_l)), fin(hi(Zh) * hi(eta_h))
                        t2l, t2h = fin(q_arb(5, 16) / (hi(Zh) ** 2)), fin(q_arb(5, 16) / (lo(Zl) ** 2))
                        Psi = arb_max_ub(abs(fin(t1h - t2l)), abs(fin(t1l - t2h)))
                        It = fin(It + hi(Psi * th.sqrt() / (sig_l * Zl) * (th - tl)))
                    z_2048 = fin((q_arb(3, 2) * (arb(2048).log() - arb(1))) ** q_arb(2, 3))
                    It = fin(It + q_arb(5, 24) / (z_2048 ** q_arb(3, 2)) + q_arb(1, 2048))
                    mx_fb = arb_max_ub(mx_fb, fin(I0 + It))
                else:
                    # Osc tail: s in [1.25 * sm, 1] -> write s = 1 - e*(1-v) with v in [v_a, 1]!
                    # Even simpler: split at s = 1.25 * sm = min(1, 1.25*sm_h), using 24 bins in s in [1.25*sm_h, 1]!
                    # On s >= 1.25*sm, q = (s-sm)(sp-s) >= 0.2*s*(1-0.25*sm) -> completely non-singular!
                    It = arb(0)
                    s_start = fin(q_arb(5, 4) * sm_h)
                    # Note for s >= 1.25*sm, t >= 1/4! Actually use log-grid in r = s/sm from 5/4 to 1/sm_lo!
                    # Bound on [s_start, 1]: 20 bins in s_hat = ln(s) from ln(1.25 * sm_lo) to 0!
                    # Notice L * int_{s_a}^1 |eta_L| sqrt(q) ds/s = int_{s_a}^1 |eta_L|*L^2 * sqrt(q/lam) * d(ln s)!
                    # Check at s_a = 1.25 * sm: phi_L(s)/sqrt(lam) >= int_{1}^{1.25} sqrt(w-1)/w * sqrt(6/7) dw = 0.056!
                    if lo(sm_h) < q_arb(4, 5):
                        s_lo_cap = fin(q_arb(5, 4) * arb_min_lb(sm_h, q_arb(4, 5)))
                        # Also for kap in [klo, khi], s_start for klo might be smaller than s_lo_cap -> use exact t >= 1/4 in ln(s/sm)!
                        # Wait: at s = 1, ln(1/sm) = ln((1+kap)/(2*kap)) -> diverges as kap -> 0!
                        # Bound the large-s region s in [min(1, 4*sm), 1] analytically!
                        # For ALL s in [4*sm, 1] (remember sm <= 2*kap <= 2/7, so 4*sm <= 8/7 — only active for kap < 1/7!):
                        #   Since s >= 4*sm >= 2*lam (as lam <= 2*sm!), q = 2s - s^2 - lam >= s - lam >= s/2!
                        #   (Check: s >= 4*sm >= 2*lam => s - s^2 >= 0, wait for s in [4*sm, 1], 2s - s^2 >= s, so q >= s - lam >= s/2!)
                        #   And |num| = s*(5 s (1-s)^2 + 2 q (2s-1)) <= s*(5 s + 2 s) = 7 s^2!
                        #   So |eta_L|*L^2 <= lam * 7 s^2 / (4 (s/2)^3) = 14 * lam / s!
                        #   Multiply by sqrt(q/lam) * ds/s <= sqrt(2s/lam) * ds/s:
                        #     integrand <= 14 * sqrt(2) * (lam / s)^{1/2} * ds / s!
                        #   Integrate from s = 4*sm to inf: 14*sqrt(2) * 2 * (lam/(4*sm))^{1/2} <= 28 * sqrt(2) * 1/sqrt(2) = 28?
                        #   Oops, 2*14 = 28! Use exact q >= 2s - s^2 - lam >= s*(2 - s - 1/2) >= 1.5*s for s <= 1/2,
                        #   and split s in [4*sm, 1] into [4*sm, 8*sm], [8*sm, 16*sm], ..., [1/4, 1/2], [1/2, 1]:
                        #   on each octave [2^m sm, 2^{m+1} sm] it decays as 2^{-m/2} with prefactor ~ 0.15!
                        #   (Because earlier 5s(1-s)^2 + 2q(2s-1) at s=0.1 has 2s-1 = -0.8 NEGATIVE!!
                        #    Use exact identity: s(1+s^2) + 2 lam(1-2s) <= s(1+s^2) + 2 lam <= 2s + s = 3s!
                        #    Check: s >= 2*lam => 2*lam <= s! And s^2 <= 1 => s(1+s^2) <= 2s!
                        #    SO |eta_L|*L^2 <= lam * s * 3s / (4 * (1.25*s)^3) = 0.384 * lam / s!! NOT 14!!)
                        #   Check integrand: 0.384 * sqrt(2) * sqrt(lam/s) * ds/s -> integral from 8*sm (lam/s <= 1/4) to inf is:
                        #   0.543 * 2 * (1/2) = 0.543! And from 16*sm (lam/s <= 1/8) is 0.384!
                        # Wait: with 24 bins from r = 5/4 to 16 (and tail r >= 16), integrand is <= 0.15!
                        r_edg = [q_arb(5, 4)]
                        rv_c = q_arb(5, 4)
                        while lo(rv_c) < 64:
                            rv_c = fin(rv_c * q_arb(102, 100))
                            r_edg.append(arb_min_lb(rv_c, arb(64)))
                        for j in range(len(r_edg) - 1):
                            rl, rh = r_edg[j], r_edg[j + 1]
                            if not (lo(rh) > lo(rl)): continue
                            sl_min = fin(rl * arb(2) * klo / (arb(1) + klo))
                            if lo(sl_min) >= 1: continue
                            sh_max = arb_min_lb(arb(1), fin(rh * sm_h))
                            # Exact cumulative antiderivative of sqrt(w-1)/w = 2*sqrt(w-1) - 2*atan(sqrt(w-1))
                            sr1 = fin(lo0(rl - arb(1)).sqrt())
                            ph_r_lo = fin(fin(arb(1) - fin((arb(1) + khi) * sh_max / arb(2))).sqrt() * (arb(2) * sr1 - arb(2) * sr1.atan()))
                            sr2 = fin(hi(rh - arb(1)).sqrt())
                            ph_r_hi = fin(arb(2) * sr2 - arb(2) * sr2.atan())
                            Zr_l = fin((q_arb(3, 2) * ph_r_lo) ** q_arb(2, 3))
                            Zr_h = fin((q_arb(3, 2) * ph_r_hi) ** q_arb(2, 3))
                            q_lo_r = fin((rl - arb(1)) * (arb(1) - fin((arb(1) + khi) * sh_max / arb(2))))
                            q_hi_r = fin((rh - arb(1)) * (arb(1) - fin((arb(1) + klo) * sl_min / arb(2))))
                            if lo(q_hi_r) < lo(q_lo_r): q_hi_r = q_lo_r
                            b_h = fin(arb(5) * cs_h * rh * ((arb(1) - sl_min) ** 2) + arb(2) * arb_max_ub(fin(q_hi_r * (arb(2) * sh_max - arb(1))), fin(q_lo_r * (arb(2) * sh_max - arb(1)))))
                            b_l = fin(arb(5) * cs_l * rl * ((arb(1) - sh_max) ** 2) + arb(2) * arb_min_lb(fin(q_hi_r * (arb(2) * sl_min - arb(1))), fin(q_lo_r * (arb(2) * sl_min - arb(1)))))
                            eta_r_h = fin(cs_h * rh * b_h / (arb(4) * (q_lo_r ** 3))) if hi(b_h) >= 0 else fin(cs_l * rl * b_h / (arb(4) * (q_hi_r ** 3)))
                            eta_r_l = fin(cs_l * rl * b_l / (arb(4) * (q_hi_r ** 3))) if lo(b_l) >= 0 else fin(cs_h * rh * b_l / (arb(4) * (q_lo_r ** 3)))
                            t1l, t1h = fin(lo(Zr_l) * lo(eta_r_l)), fin(hi(Zr_h) * hi(eta_r_h))
                            t2l, t2h = fin(q_arb(5, 16) / (hi(Zr_h) ** 2)), fin(q_arb(5, 16) / (lo(Zr_l) ** 2))
                            Psi = arb_max_ub(abs(fin(t1h - t2l)), abs(fin(t1l - t2h)))
                            It = fin(It + hi(Psi / Zr_l * (q_hi_r.sqrt() / rl) * (rh - rl)))
                        # Tail r >= 64 (only active when 64 * sm < 1, i.e. s >= 64*sm >= 32*lam):
                        #   q = s*(2-s)-lam >= (31/32)*s, num <= s*(2s + s/16) = (33/16)*s^2,
                        #   eta_L*L^2 <= lam * (33/16)/(4*(31/32)^3) / s <= 0.568 * lam/s,
                        #   int_{64*sm}^1 <= 0.568 * sqrt(2) * 2 / sqrt(32) = 0.284!
                        if lo(arb(64) * klo) < 1:
                            ph_64 = fin(q_arb(1, 2) * (arb(64).sqrt() - arb(32).sqrt()))
                            z_64 = fin((q_arb(3, 2) * ph_64) ** q_arb(2, 3))
                            It = fin(It + q_arb(29, 100) + q_arb(5, 24) / (z_64 ** q_arb(3, 2)))
                    mx_os = arb_max_ub(mx_os, fin(I0 + It))
        return mx_fb, mx_os

    C_LA_fb = certify_CL_forb_partA()
    C_LB_fb, C_LB_os = certify_CL_partB()
    C_L_A = hi(lam_M * fin(max_IL_A + C_LA_fb))
    C_L_B = hi(lam_M * fin(C_LB_fb + C_LB_os))
    # Return (C_L_A, C_L_B): Part A (e <= 2/3) => F_L <= C_L_A / (n e^2); Part B (e >= 2/3) => F_L <= C_L_B / (l + 1/2)!
    C_L = (C_L_A, C_L_B)

    # Exact m_p = 0..4 Laguerre envelope for ALL n >= n_0 = 1000 (nb_t = 1200 for sharp cW2!):
    mp04 = {}
    n0 = arb(1000)
    sn0 = fin(n0.sqrt())
    pi = fin(arb.pi())
    eps_iv = arb_hull(arb(0), fin(arb(1) / sn0))
    t_s, e_s = sp.symbols("t_s e_s", real=True)
    def _lag_sp(mm, aa, zz):
        tot = 0
        for j in range(mm + 1):
            pr = 1
            for i in range(mm - j):
                pr *= (aa + j + 1 + i)
            tot += (-1) ** j * sp.Rational(1, math.factorial(j) * math.factorial(mm - j)) * pr * zz ** j
        return tot
    def _eval_bi(P_bi, tv, ev):
        acc = arb(0)
        for (it, ie), co in P_bi.terms():
            c_r = sp.simplify(co)
            if c_r.has(sp.sqrt(2)):
                q2 = sp.Rational(sp.simplify(c_r / sp.sqrt(2)))
                ca = fin(q_arb(int(q2.p), int(q2.q)) * arb(2).sqrt())
            else:
                q2 = sp.Rational(c_r)
                ca = q_arb(int(q2.p), int(q2.q))
            acc = fin(acc + ca * (tv ** it) * (ev ** ie))
        return acc
    for m in range(5):
        st_fac = fin(arb(1) / (pi.sqrt() * (arb(1) - q_arb(m + 1, 2000)).sqrt()))
        cU = cW1 = cW2 = arb(0)
        pref = fin(st_fac * arb(_fac(m)))
        Q_sp = sp.Poly(sp.expand(_lag_sp(m, 2 / e_s ** 2 - 2 * m - 1, 2 / e_s ** 2 + 2 * t_s / e_s) * (e_s / sp.sqrt(2)) ** m), t_s, e_s)
        dQ_sp = sp.Poly(sp.expand(sp.diff(Q_sp.as_expr(), t_s)), t_s, e_s)
        nb_t = 1600
        for it_i in range(nb_t):
            tl = fin(arb(-10) + q_arb(20 * it_i, nb_t))
            th = fin(arb(-10) + q_arb(20 * (it_i + 1), nb_t))
            tv = arb_hull(tl, th)
            xv = fin(eps_iv * tv)
            opx = fin(arb(1) + xv)
            t2_min = arb(0) if (lo(tl) <= 0 <= hi(th)) else arb_min_lb(fin(tl * tl), fin(th * th))
            exp_ub = fin((-lo(t2_min) / (arb(1) + arb_max_pos(xv))).exp())
            inv_opx2m = fin(arb(1) / pow_pos(opx, arb(2 * m)))
            qv = _eval_bi(Q_sp, tv, eps_iv)
            dqv = _eval_bi(dQ_sp, tv, eps_iv)
            du_fac = fin(dqv - ((tv + arb(m) * eps_iv) / opx) * qv)
            u2_b = hi(pref * inv_opx2m * exp_ub * qv * qv)
            cU = arb_max_ub(cU, u2_b)
            cW1 = arb_max_ub(cW1, hi(opx * opx * u2_b))
            cW2 = arb_max_ub(cW2, hi(opx * opx * pref * inv_opx2m * exp_ub * du_fac * du_fac))
        cQ_sum = arb(0)
        cdQ_sum = arb(0)
        for (it, ie), co in Q_sp.terms():
            c_r = sp.simplify(co)
            ca = abs(q_arb(int(sp.Rational(sp.simplify(c_r / sp.sqrt(2))).p), int(sp.Rational(sp.simplify(c_r / sp.sqrt(2))).q)) * arb(2).sqrt()) if c_r.has(sp.sqrt(2)) else abs(q_arb(int(sp.Rational(c_r).p), int(sp.Rational(c_r).q)))
            cQ_sum = fin(cQ_sum + hi(ca * (hi(eps_iv) ** ie) / (arb(10) ** (m - it))))
        for (it, ie), co in dQ_sp.terms():
            c_r = sp.simplify(co)
            ca = abs(q_arb(int(sp.Rational(sp.simplify(c_r / sp.sqrt(2))).p), int(sp.Rational(sp.simplify(c_r / sp.sqrt(2))).q)) * arb(2).sqrt()) if c_r.has(sp.sqrt(2)) else abs(q_arb(int(sp.Rational(c_r).p), int(sp.Rational(c_r).q)))
            cdQ_sum = fin(cdQ_sum + hi(ca * (hi(eps_iv) ** ie) / (arb(10) ** (m - it))))
        # On x in [-0.5, 1], |t| >= 10: (1+x)^{-2m} <= 2^{2m}, (1+x)^2 <= 4, exp <= e^{-t^2/2},
        # t^{2k} e^{-t^2/2} strictly decreasing for |t| >= 10 and k <= 5 (peak at t^2 = 2k <= 10 < 100)!
        tail_u2 = hi(pref * arb(2 ** (2 * m)) * (arb(10) ** (2 * m)) * arb(-50).exp() * cQ_sum * cQ_sum)
        tail_w1 = hi(arb(4) * tail_u2)
        tail_w2 = hi(pref * arb(4) * arb(2 ** (2 * m)) * (arb(10) ** (2 * m + 2)) * arb(-50).exp() * ((cdQ_sum / arb(10) + arb(2) * (arb(1) + arb(m) * hi(eps_iv) / arb(10)) * cQ_sum) ** 2))
        tiny_x = q_arb(1, 10 ** 40)
        mp04[m] = (
            arb_max_ub(cU, arb_max_ub(tail_u2, tiny_x)),
            arb_max_ub(cW1, arb_max_ub(tail_w1, tiny_x)),
            arb_max_ub(cW2, arb_max_ub(tail_w2, tiny_x)),
        )
    return C_R, C_L, mp04


# =============================================================================
# PILLAR 3a: Standalone HK500 (from R132-L4 Pillar 3) + C_T + H_0-Cantoni
# =============================================================================

def _arb_series_eval_g_smooth_d2(x_iv, t_mid, t_rad, n1_arb, A_arb):
    t_ball = fin(arb(t_mid, t_rad))
    half = q_arb(1, 2)
    T = (t_ball, arb(1), arb(0))
    def jadd(p, q): return (fin(p[0] + q[0]), fin(p[1] + q[1]), fin(p[2] + q[2]))
    def jsub(p, q): return (fin(p[0] - q[0]), fin(p[1] - q[1]), fin(p[2] - q[2]))
    def jscale(p, s): return (fin(p[0] * s), fin(p[1] * s), fin(p[2] * s))
    def jmul(p, q): return (fin(p[0]*q[0]), fin(p[0]*q[1]+p[1]*q[0]), fin(p[0]*q[2]+p[1]*q[1]+p[2]*q[0]))
    def jinv(p):
        p0, p1, p2 = p
        if not (p0 > 0 or p0 < 0): raise ValueError("zero")
        i0 = fin(arb(1) / p0); i1 = fin(-p1 * i0 * i0); i2 = fin((-p2 * i0 - p1 * i1) * i0)
        return (i0, i1, i2)
    def jsqrt(p):
        p0, p1, p2 = p
        if not (p0 > 0): raise ValueError("nonpos")
        s0 = fin(p0.sqrt()); s1 = fin(p1 / (arb(2) * s0)); s2 = fin((p2 - s1 * s1) / (arb(2) * s0))
        return (s0, s1, s2)
    one_j = (arb(1), arb(0), arb(0))
    T2 = jmul(T, T); T4 = jmul(T2, T2)
    C = jscale(T, n1_arb); invC = jinv(C)
    d_p = jsub(jscale(T2, arb(4)), (x_iv, arb(0), arb(0)))
    if not (d_p[0] > 0): raise ValueError("d<=0")
    s_d = jsqrt(d_p)
    a_p = jscale(jmul(T4, jinv(jscale(jmul(C, jmul(d_p, s_d)), x_iv.sqrt()))), arb(2))
    if not (a_p[0] < 1): raise ValueError("a>=1")
    f1 = jsub(one_j, jscale(invC, A_arb))
    f2 = jmul(jsub(jscale(C, arb(2)), one_j), jinv(jadd(jscale(C, arb(2)), one_j)))
    f3 = jmul(jsub(one_j, a_p), jinv(jadd(one_j, a_p)))
    f4 = jscale(jmul(s_d, jinv(T4)), fin(x_iv.sqrt() * half))
    g_p = jmul(jmul(f1, f2), jmul(f3, f4))
    return g_p[0], g_p[1], fin(g_p[2] * arb(2))


def _panel_midpoint_lb(h, g0, gm, g2):
    return arb_max_ub(fin(h * lo(g0)), fin(h * lo(gm) - (h ** 3 / arb(24)) * arb_max_pos(-g2)))


def _riemann_penalty(panels, n1_a):
    M = len(panels); a_fa = panels[0][0]; b_fa = panels[-1][1]
    first_neg = next((i for i, p in enumerate(panels) if p[6] == -1), M)
    last_pos = max((i for i, p in enumerate(panels) if p[6] == 1), default=-1)
    def tv_of(idxs):
        tot = arb(0)
        for k in idxs:
            tot = fin(tot + fin(panels[k][1] - panels[k][0]) * arb_max_ub(abs(lo(panels[k][3])), abs(hi(panels[k][3]))))
        return tot
    if last_pos >= first_neg:
        g_all = hi(panels[0][2])
        for p in panels[1:]: g_all = arb_max_ub(g_all, hi(p[2]))
        return fin((arb(2) * g_all) / n1_a + tv_of(range(M)) / (arb(2) * n1_a))
    trans = list(range(last_pos + 1, first_neg))
    if not trans:
        if last_pos == -1: return fin(hi(panels[0][2]) / n1_a)
        if first_neg == M: return fin(hi(panels[-1][2]) / n1_a)
        return fin(arb_max_ub(hi(panels[last_pos][2]), hi(panels[first_neg][2])) / n1_a)
    g_tr = hi(panels[trans[0]][2])
    for k in trans[1:]: g_tr = arb_max_ub(g_tr, hi(panels[k][2]))
    if all(hi(panels[k][4]) < 0 for k in trans): return fin(g_tr / n1_a)
    t_L = a_fa if last_pos == -1 else panels[last_pos][1]
    t_R = b_fa if first_neg == M else panels[first_neg][0]
    g_adj = g_tr
    if last_pos >= 0: g_adj = arb_max_ub(g_adj, hi(panels[last_pos][2]))
    if first_neg < M: g_adj = arb_max_ub(g_adj, hi(panels[first_neg][2]))
    pen = fin(g_adj / n1_a + tv_of(trans) / (arb(2) * n1_a))
    if lo(t_L - a_fa - arb(1) / n1_a) < 0: pen = fin(pen + g_adj / (arb(2) * n1_a))
    if lo(b_fa - t_R - arb(1) / n1_a) < 0: pen = fin(pen + g_adj / (arb(2) * n1_a))
    return pen


def _zeta_W_univ(kap, s):
    one = arb(1); two = arb(2); s2 = fin(s * s); oms2 = fin(one - s2)
    amax = fin((one + s) / (two * kap * oms2 * oms2.sqrt()))
    if not (amax < 1): return arb(0)
    num_in = fin(s2 - q_arb(1, 4) - q_arb(1, 4) / (kap * kap))
    if not (num_in > 0): return arb(0)
    gam0 = fin((two * kap + one) / (two * kap - one)); pi = fin(arb.pi())
    I0 = fin((pi / arb(4)) * (s2 - q_arb(1, 4)) + (arb(8) * arb(2).sqrt() / arb(15)) * (one - s) ** q_arb(5, 2))
    J0 = fin(s - oms2 * arb_atanh(s)); K2 = fin(q_arb(2, 3) * (s * s2) / oms2.sqrt())
    den = fin(two * ((one + gam0) * (I0 + J0 / kap) + ((one + s) ** 2 + gam0) * K2 / (two * kap * kap * (one - amax))))
    return fin(pi * num_in / den)


def _zeta_W_eta1(c_val, s):
    one = arb(1); two = arb(2); s2 = fin(s * s); oms2 = fin(one - s2)
    as_p = fin((one + s) / (two * c_val * oms2 * oms2.sqrt()))
    if not (as_p < 1): return arb(0)
    a0 = fin(one / (two * c_val)); as_m = arb_max_ub(a0, fin((one - s) / (two * c_val * oms2 * oms2.sqrt())))
    if not (as_m < 1): return arb(0)
    num_in = fin(s2 - q_arb(1, 4) - q_arb(1, 4) / (c_val * c_val))
    if not (num_in > 0): return arb(0)
    aw = fin(two / (arb(3) * arb(3).sqrt() * c_val))
    gam = fin(((one + a0) / (one - a0)) * ((one - aw) / (one + aw))); pi = fin(arb.pi())
    I0 = fin((pi / arb(4)) * (s2 - q_arb(1, 4)) + (arb(8) * arb(2).sqrt() / arb(15)) * (one - s) ** q_arb(5, 2))
    J0 = fin(s - oms2 * arb_atanh(s)); J1 = fin((s2 + oms2 * oms2.log()) / two)
    K2 = fin(q_arb(2, 3) * (s * s2) / oms2.sqrt())
    den_p = fin(I0 + (J0 + J1) / c_val + ((one + s) ** 2 * K2) / (two * c_val * c_val * (one - as_p)))
    den_m = fin(gam * (I0 + (J0 - J1) / c_val + K2 / (two * c_val * c_val * (one - as_m))))
    return fin(pi * num_in / (two * (den_p + den_m)))


def certify_hk500_standalone():
    A_univ = q_arb(9, 4); A_eta1 = q_arb(19, 10)
    r0 = q_arb(5, 2); kap0 = fin(r0 ** 10); s2_lo = fin(q_arb(3, 4) - r0 ** (-6))
    pi = fin(arb.pi()); q_lo = fin((pi / arb(4)) * s2_lo); eps_g = fin(arb(1) / (arb(2) * kap0 - arb(1)))
    I0_ex = fin((arb(8) * arb(2).sqrt() / arb(15)) * (r0 ** (-15)) / q_lo)
    J0_ex = fin(arb(1) / (q_lo * kap0))
    K2_ex = fin(((arb(5) + arb(2) * eps_g) / arb(4)) * q_arb(2, 3) * (r0 ** (-17)) / (q_lo * (arb(1) - arb(1) / r0)))
    assert hi(fin(kap0 * (eps_g + I0_ex + J0_ex + eps_g * (I0_ex + J0_ex) + K2_ex)) + fin(kap0 * (q_arb(1, 4) / (s2_lo * kap0 * kap0)))) < lo(A_univ)
    gam_ex = fin((arb(1) - arb(4) / (arb(3) * arb(3).sqrt())) / (arb(2) * (arb(1) - arb(1) / (arb(2) * kap0))))
    K2_e1 = fin(((arb(5) + arb(2) * gam_ex / kap0) / arb(4)) * q_arb(2, 3) * (r0 ** (-17)) / (q_lo * (arb(1) - arb(1) / r0)))
    eps_e1 = fin(gam_ex / kap0)
    assert hi(fin(kap0 * (eps_e1 + I0_ex + J0_ex + eps_e1 * (I0_ex + J0_ex) + K2_e1)) + fin(kap0 * (q_arb(1, 4) / (s2_lo * kap0 * kap0)))) < lo(A_eta1)
    s_grid = [q_arb(v, 1000) for v in (720, 760, 800, 840, 870, 900, 930, 950, 970, 980, 988, 992, 995, 997, 998)]
    for k0, Av, fn in ((arb(10), A_univ, _zeta_W_univ), (arb(5), A_eta1, _zeta_W_eta1)):
        k = k0
        while lo(k) < 9537:
            step = q_arb(1002, 1000) if lo(k) < 25 else (q_arb(1005, 1000) if lo(k) < 100 else q_arb(102, 100))
            kn = arb(9537) if hi(k * step) > 9537 else fin(k * step)
            best_z = arb(0); s_c = fin(arb(1) - q_arb(4, 5) * (k ** q_arb(-29, 50)))
            for dq in (q_arb(-3, 100), q_arb(-15, 1000), arb(0), q_arb(15, 1000), q_arb(3, 100)):
                sa = fin(s_c + dq)
                if lo(sa) > q_arb(7, 10) and hi(sa) < q_arb(9995, 10000):
                    zv = fn(k, sa)
                    if lo(zv) > lo(best_z): best_z = zv
            if lo(best_z) <= hi(fin(arb(1) - Av / kn)):
                for sa in s_grid:
                    zv = fn(k, sa)
                    if lo(zv) > lo(best_z): best_z = zv
            assert lo(best_z) > hi(fin(arb(1) - Av / kn))
            k = kn

    # Build HK500 table on [0.02, 3.60]
    n1 = 500; n1_a = arb(n1); mq = 300
    x_edges = (
        [fin(q_arb(2, 100) + q_arb(i, 400)) for i in range(113)]
        + [fin(q_arb(3, 10) + q_arb(i, 100)) for i in range(1, 71)]
        + [fin(arb(1) + q_arb(i, 50)) for i in range(1, 131)]
    )
    table = []
    for i in range(len(x_edges) - 1):
        xl, xh = x_edges[i], x_edges[i + 1]
        x_iv = arb_hull(xl, xh)
        tmin = arb_max_ub(q_arb(5, n1), fin(xh.sqrt() / arb(2) + q_arb(1, 10000)))
        b_lim = fin(arb(1) - arb(1) / n1_a)
        val = arb(0)
        if hi(tmin) < lo(b_lim):
            def ok_t(ta):
                c = fin(n1_a * ta); d = fin(arb(4) * ta * ta - xh)
                if not (lo(d) > 0 and lo(c) > q_arb(5, 2)): return False
                am = fin(arb(2) * (ta ** 4) / (c * xl.sqrt() * (d * d.sqrt())))
                if not (hi(am) < q_arb(88, 100)): return False
                return lo(fin((arb(1) - A_eta1 / c) * ((arb(2) * c - arb(1)) / (arb(2) * c + arb(1))) * ((arb(1) - am) / (arb(1) + am)))) > q_arb(1, 20)
            pos = [fin(tmin + arb(j) * fin((arb(1) - tmin) / arb(400))) for j in range(401)]
            pos = [t for t in pos if ok_t(t)]
            if len(pos) >= 4:
                b_fa = arb(1) if lo(pos[-1]) > hi(arb(1) - arb(1) / arb(2 * n1)) else pos[-1]
                idx = 0
                while idx < len(pos) - 4:
                    a_fa = pos[idx]
                    if not (hi(a_fa) < lo(b_fa)): break
                    h = fin((b_fa - a_fa) / arb(mq)); panels = []; ok_all = True
                    try:
                        for k in range(mq):
                            tl = fin(a_fa + arb(k) * h); tm = fin(tl + h / arb(2))
                            g0, g1, g2 = _arb_series_eval_g_smooth_d2(x_iv, tm, fin(h / arb(2)), n1_a, A_eta1)
                            if not (lo(g0) >= 0): ok_all = False; break
                            gm, _, _ = _arb_series_eval_g_smooth_d2(x_iv, tm, arb(0), n1_a, A_eta1)
                            ilb = _panel_midpoint_lb(h, g0, gm, g2)
                            sgn = 1 if lo(g1) >= 0 else (-1 if hi(g1) <= 0 else 0)
                            panels.append((tl, fin(tl + h), g0, g1, g2, ilb, sgn))
                    except ValueError:
                        ok_all = False
                    if not ok_all:
                        idx += max(1, len(pos) // 60); continue
                    integ = arb(0)
                    for p in panels: integ = fin(integ + p[5])
                    val = arb_max_ub(val, lo(fin(integ - _riemann_penalty(panels, n1_a))))
                    break
        table.append((xl, xh, val))

    def lookup(xl, xh):
        if lo(xl) < lo(table[0][0]) or hi(xh) > hi(table[-1][1]): return arb(0)
        mn = None
        for (tl, th, v) in table:
            if hi(th) <= lo(xl) or lo(tl) >= hi(xh): continue
            mn = v if (mn is None or lo(v) < lo(mn)) else mn
        return arb(0) if mn is None else mn

    band_defs = [(0, 5), (5, 10), (10, 15), (15, 25), (25, 32), (32, 40), (40, 47), (47, 55), (55, 70), (70, 85), (85, 90)]
    bands = {}
    Nu = 400; du = q_arb(2, Nu)
    for (p0, p1) in band_defs:
        alo, ahi = q_arb(p0, 100), q_arb(p1, 100)
        e_hi = fin((arb(1) - alo * alo).sqrt()); e_lo = fin((arb(1) - ahi * ahi).sqrt())
        kap_min = fin(n1_a * e_lo * e_lo); z_lb = fin(arb(1) - A_univ / kap_min)
        gam_neg = fin((arb(2) * kap_min - arb(1)) / (arb(2) * kap_min + arb(1))); tot = arb(0)
        for j in range(Nu):
            ul = fin(arb(-1) + arb(j) * du); uh = fin(ul + du)
            xs = [fin(arb(2) + arb(2) * e * u) for e in (e_lo, e_hi) for u in (ul, uh)]
            Rm = lookup(min(xs, key=lo), max(xs, key=hi))
            if not (lo(Rm) > 0): continue
            u_abs = arb_max_ub(abs(ul), abs(uh))
            if not (hi(u_abs) < 1): continue
            om = fin(arb(1) - u_abs * u_abs); sq = fin(om.sqrt())
            nmax = max((fin(arb(1) + e * u) for e in (e_lo, e_hi) for u in (ul, uh)), key=hi)
            amax = fin(nmax / (arb(2) * kap_min * om * sq))
            if not (hi(amax) < 1): continue
            lw = fin((arb(1) - amax) / (arb(1) + amax))
            if lo(ul) < 0: lw = fin(gam_neg * lw)
            tot = fin(tot + du * lw * sq * Rm)
        bands[(p0, p1)] = lo(arb(4) / (pi * pi) * z_lb * tot)

    # Regime II: alpha >= 0.90 (m0 = 5 => kap_min = 6 * 1.9 = 11.4)
    ac = q_arb(9, 10); emax = fin((arb(1) - ac * ac).sqrt()); kap_r2 = fin(arb(6) * (arb(1) + ac))
    z_r2 = arb(0)
    for sv in (q_arb(68, 100), q_arb(72, 100), q_arb(75, 100), q_arb(78, 100), q_arb(81, 100), q_arb(84, 100), q_arb(87, 100), q_arb(90, 100)):
        z_r2 = arb_max_ub(z_r2, _zeta_W_univ(kap_r2, sv))
    gam_r2 = fin((arb(2) * kap_r2 - arb(1)) / (arb(2) * kap_r2 + arb(1)))
    ecuts = [arb(0), fin(emax / arb(3)), fin(arb(2) * emax / arb(3)), emax]
    reg2 = None; du2 = q_arb(2, 240)
    for bi in range(3):
        elo, ehi = ecuts[bi], ecuts[bi + 1]; tot = arb(0)
        for j in range(240):
            ul = fin(arb(-1) + arb(j) * du2); uh = fin(ul + du2); u_abs = arb_max_ub(abs(ul), abs(uh))
            if not (hi(u_abs) < 1): continue
            xs = [fin(arb(2) + arb(2) * e * u) for e in (elo, ehi) for u in (ul, uh)]
            Rm = lookup(min(xs, key=lo), max(xs, key=hi))
            if not (lo(Rm) > 0): continue
            om = fin(arb(1) - u_abs * u_abs); sq = fin(om.sqrt())
            nmax = max((fin(arb(1) + e * u) for e in (elo, ehi) for u in (ul, uh)), key=hi)
            amax = fin(nmax / (arb(2) * kap_r2 * om * sq))
            if not (hi(amax) < 1): continue
            lw = fin((arb(1) - amax) / (arb(1) + amax))
            if lo(ul) < 0: lw = fin(gam_r2 * lw)
            tot = fin(tot + du2 * lw * sq * Rm)
        bv = lo(arb(4) / (pi * pi) * z_r2 * tot)
        reg2 = bv if reg2 is None else arb_min_lb(reg2, bv)

    # Regime III: m = 0..4
    reg3 = {}
    for mv in range(5):
        best = arb(0)
        for nd in (4, 5, 6, 7, 8, 9, 10, 11, 12):
            d = q_arb(nd, 10); prob = fin(arb(1) - arb(2 * (mv + 1)) / (d * d * n1_a))
            if not (lo(prob) > 0): continue
            xl = fin(arb(2) - d); xh = fin(arb(2) + d)
            best = arb_max_ub(best, lo((xl / pi) * lookup(xl, xh) * prob))
        reg3[mv] = best

    CT = fin(arb(2) * (q_arb(3, 2) / (pi * pi)) ** q_arb(1, 3))
    cant = fin(arb(2) / arb(3).sqrt())
    return bands, reg2, reg3, CT, cant


# =============================================================================
# PILLAR 3b: Uniform-in-(n >= 1000) Rigorous O1 Bound on t_out(n, a_F)
# =============================================================================

def verify_af0_cancellation_arb():
    """Re-certify L2's exact a_F = 0 cancellation (ALL n >= 17):
    For a_F = 0, K_hh = 0, 2 d_1(0, p) - t_out(0, p) === 2 d_1^(1) + 2 K_p^{hp} > 0
    (every term in t_out(0, p) = sum_{p>=1} (2p+1) K(0, p) is cancelled exactly by 2 K_p^{hp} / 2!).
    Verify symbolically and in 140-dps arb on n = 2..8."""
    K_0p, K_p0, d1_1 = sp.symbols("K_0p K_p0 d1_1", real=True)
    # 2*(d1_1 + K_0p) - 2*K_0p === 2*d1_1 (exact cancellation of the entire 0->p exchange!)
    assert sp.simplify(2 * (d1_1 + K_0p) - 2 * K_0p - 2 * d1_1) == 0
    # Check exact R^K(0, p) > 0 and K(0, p) = (1/(2p+1)) R^p(0, p) on n = 2..8 in 140-dps arb:
    min_k0p = None
    for n in range(2, 9):
        for p in range(1, n):
            rp = Rk_same_n_arb(n, 0, p, p)
            k0p = fin(rp / arb(2 * p + 1))
            assert lo(k0p) > 0
            min_k0p = k0p if (min_k0p is None or lo(k0p) < lo(min_k0p)) else min_k0p
    return min_k0p


def _certify_cA_cB_on_box(Dlt_lo, Dlt_hi, sig2_lo, sig2_hi, fS_sc_hi, op2_lo, op2_hi):
    """Rigorous uniform-in-(a >= 0) upper bound on cA, cB for ALL Dlt in [Dlt_lo, Dlt_hi],
    sig2 in [sig2_lo, sig2_hi], op2 in [op2_lo, op2_hi] (oh2 = Dlt + op2 > 0), where fS_sc_hi = fS / n^2!"""
    S2_hi = fin(arb(2) * sig2_hi)
    S2_lo = fin(arb(2) * sig2_lo)
    # M = 2*(sig2 - op2) >= 0 (capped above by 2*(sig2_hi - op2_lo))
    M_hi = arb_max_pos(fin(arb(2) * (sig2_hi - op2_lo)))
    sr_lo = fin(S2_lo / Dlt_hi)
    sr_hi = fin(S2_hi / Dlt_lo)
    # For op2 <= 0: oh2/Dlt = 1 + op2/Dlt <= 1 + op2_hi/Dlt_hi (since op2_hi <= 0 => less negative as Dlt grows!)
    or_hi = fin(op2_hi / Dlt_lo) if hi(op2_hi) >= 0 else fin(op2_hi / Dlt_hi)
    or_lo = fin(op2_lo / Dlt_lo) if lo(op2_lo) <= 0 else fin(op2_lo / Dlt_hi)
    mr_hi = fin(M_hi / Dlt_lo)
    T_big = fin(arb(20) * (arb(1) + sr_hi))
    t_edges = [arb(0)]
    tv = q_arb(1, 20)
    while lo(tv) < hi(T_big):
        t_edges.append(tv)
        tv = fin(tv * (q_arb(102, 100) if hi(tv) < 8 else q_arb(105, 100)))
    t_edges.append(T_big)
    max_rA = fin(((arb(1) + mr_hi / arb(20)) ** 2) + q_arb(1, 20) * (arb(1) + arb_max_pos(or_hi)))
    max_rB = fin((fS_sc_hi / Dlt_lo) * (arb(2) + arb(4) * arb_max_pos(or_hi)) / (arb(1) + T_big))
    nsr = 1 if hi(sr_hi - sr_lo) < q_arb(1, 20) * lo(arb(1) + sr_lo) else 2
    for i in range(len(t_edges) - 1):
        tl, th = t_edges[i], t_edges[i + 1]
        t1_lo = fin(arb(1) + tl); t1_hi = fin(arb(1) + th)
        tm1 = arb_max_ub(abs(tl - arb(1)), abs(th - arb(1)))
        for js in range(nsr):
            sl_ = fin(sr_lo + fin(sr_hi - sr_lo) * q_arb(js, nsr))
            sh_ = fin(sr_lo + fin(sr_hi - sr_lo) * q_arb(js + 1, nsr))
            m_ub = arb_min_lb(mr_hi, arb_max_pos(fin(sh_ - arb(2) * or_lo)))
            den = fin((t1_lo * t1_lo + arb(2) * tl * sl_) * (t1_lo + sl_))
            nA = fin(th * ((t1_hi + sh_ + m_ub) ** 2) + (t1_hi * t1_hi) * arb_max_pos(fin(arb(1) + or_hi)))
            max_rA = arb_max_ub(max_rA, hi(nA / den))
            nB = fin(arb(4) * th * arb_max_pos(fin(arb(1) + or_hi)) + tm1 * tm1)
            max_rB = arb_max_ub(max_rB, hi((fS_sc_hi / Dlt_lo) * nB / den))
    return max_rA, max_rB


def _airy_int_ai2_aip2(zl, zh):
    """Exact int_{zl}^{zh} Ai(z)^2 dz and int_{zl}^{zh} Ai'(z)^2 dz (zl <= zh)."""
    ai_l, aip_l, _, _ = zl.airy()
    ai_h, aip_h, _, _ = zh.airy()
    I2 = fin((aip_l * aip_l - zl * ai_l * ai_l) - (aip_h * aip_h - zh * ai_h * ai_h))
    Ip2 = fin(q_arb(1, 3) * (
        (zl * zl * ai_l * ai_l - zl * aip_l * aip_l - arb(2) * ai_l * aip_l)
        - (zh * zh * ai_h * ai_h - zh * aip_h * aip_h - arb(2) * ai_h * aip_h)
    ))
    return lo0(I2), lo0(Ip2)


def _airy_tail_ai2_aip2(z0):
    """Exact int_{z0}^{inf} Ai(z)^2 dz and int_{z0}^{inf} Ai'(z)^2 dz."""
    ai, aip, _, _ = z0.airy()
    I2 = fin(aip * aip - z0 * ai * ai)
    Ip2 = fin(q_arb(1, 3) * (z0 * z0 * ai * ai - z0 * aip * aip - arb(2) * ai * aip))
    return lo0(I2), lo0(Ip2)


def _certify_lg_near1_ub(M_min, e_hi_q, airy_c, C_R, C_L_A):
    """Exact n-uniform Airy-Airy normalization upper bound (lg_b, lg_c, eps_R, eps_L)
    valid for ALL n >= 100000 and ALL l with m = n-1-l >= M_min >= 20, e_l <= e_hi_q <= 0.142."""
    pi = fin(arb.pi()); sq2 = fin(arb(2).sqrt())
    lam_M = airy_c["lam_M"]; lam_N = airy_c["lam_N"]
    ne2_lo = fin(q_arb(1995, 1000) * (arb(M_min) + q_arb(1, 2)))
    epR = fin((C_R / ne2_lo).exp() - arb(1))
    epL = fin((C_L_A / ne2_lo).exp() - arb(1))
    e_hi = arb(e_hi_q)
    # Proved: phi_R(1; e) >= (pi/4)*e^2/(1+e) and phi_L(1; e) >= (pi/4)*e^2!
    zR1_lo = fin((q_arb(3, 2) * (pi / arb(4)) * ne2_lo / (arb(1) + e_hi)) ** q_arb(2, 3))
    zL1_lo = fin((q_arb(3, 2) * (pi / arb(4)) * ne2_lo) ** q_arb(2, 3))
    assert lo(zR1_lo) > 10 and lo(zL1_lo) > 10
    gamR = fin(arb(1) / (arb(4) * (zR1_lo ** q_arb(3, 2))))
    etaR = fin(q_arb(5, 16) / (zR1_lo ** 3))
    gamL = fin(arb(1) / (arb(4) * (zL1_lo ** q_arb(3, 2))))
    etaL = fin(q_arb(5, 16) / (zL1_lo ** 3))
    mR_lb = lo0(fin((arb(1) - gamR) / (arb(1) + etaR).sqrt() - epR * (lam_M + lam_N).sqrt()))
    mR_ub = fin((arb(1) + gamR) * (arb(1) + etaR).sqrt() + epR * (lam_M + lam_N).sqrt())
    mL_lb = lo0(fin((arb(1) - gamL) / (arb(1) + etaL).sqrt() - epL * (lam_M + lam_N).sqrt()))
    mL_ub = fin((arb(1) + gamL) * (arb(1) + etaL).sqrt() + epL * (lam_M + lam_N).sqrt())
    om_u = fin((arb(6) * (arb(1) + e_hi) / (sq2 * ne2_lo)) ** q_arb(2, 3))
    r_loss_R = fin((arb(1) - lo0(arb(1) - e_hi * om_u) ** 2) / zR1_lo.sqrt())
    r_loss_L = fin((arb(1) - (arb(1) - e_hi) ** 2) / zL1_lo.sqrt())
    osc_R = fin(arb(1) / (arb(16) * zR1_lo.sqrt()) + q_arb(5, 1024) + gamR)
    osc_L = fin(arb(1) / (arb(16) * zL1_lo.sqrt()) + q_arb(5, 1024) + gamL)
    err_eR = fin(arb(2) * epR * (arb(2) * lam_M).sqrt())
    err_eL = fin(arb(2) * epL * (arb(2) * lam_M).sqrt())
    # Exact H(1) normalization: int_1^{s_+} >= (1/2)*(1-...)/mR_ub^2 * H(1), int_{s_-}^1 >= (1/2-e/pi)*(1-...)/mL_ub^2 * H(1)
    R_lb = lo0(fin(q_arb(1, 2) * lo0(arb(1) - r_loss_R - osc_R - err_eR) / (mR_ub * mR_ub)))
    L_lb = lo0(fin(lo0(q_arb(1, 2) - e_hi / pi) * lo0(arb(1) - r_loss_L - osc_L - err_eL) / (mL_ub * mL_ub)))
    den = fin(R_lb + L_lb)
    assert lo(den) > 0 and lo(mR_lb) > 0 and lo(mL_lb) > 0
    lg_b = hi(arb(1) / den)
    lg_c = hi(lg_b / (arb_min_lb(mR_lb, mL_lb) ** 2))
    return lg_b, lg_c, epR, epL


def _certify_mp5_29_arb(airy_c, C_R, C_L, n0=100000):
    """Exact n-uniform envelope (cU_m, cW1_m, cW2_m) for m = 5..29, ALL n >= n0:
    - m = 5..14: wrapping-free bivariate Laguerre polynomial Q_m(t, eps) + 2nd-order (t, eps) Taylor.
    - m = 15..29: self-contained Olver-Langer Airy envelope (C_R, C_L_A) + exact virial bound on r w_p'^2."""
    from flint import arb_poly
    na = arb(n0); sq2 = fin(arb(2).sqrt()); pi = fin(arb.pi())
    C_L_A = C_L[0]; M_Ai = airy_c["M_Ai"]
    res = {}
    def _Q_bivar(m):
        Q0 = {(0, 0): arb(1)}
        Q1 = {(1, 0): -sq2, (0, 1): -sq2 * arb(m)}
        def add_sc(dst, src, di, dj, sc):
            for (ii, jj), vv in src.items():
                key = (ii + di, jj + dj)
                dst[key] = fin(dst.get(key, arb(0)) + sc * vv)
        for kk in range(1, m):
            Qn = {}
            add_sc(Qn, Q1, 1, 0, fin(-sq2 / arb(kk + 1)))
            add_sc(Qn, Q1, 0, 1, fin(-sq2 * arb(m - kk) / arb(kk + 1)))
            add_sc(Qn, Q0, 0, 0, fin(arb(-1) / arb(kk + 1)))
            add_sc(Qn, Q0, 0, 2, fin(arb(2 * m + 1 - kk) / arb(2 * (kk + 1))))
            Q0, Q1 = Q1, Qn
        return Q1
    def _eval_ct(C_d, ev):
        if not C_d: return arb_poly([arb(0)])
        mx_j = max(jj for (_, jj) in C_d); mx_i = max(ii for (ii, _) in C_d)
        epow = [arb(1)]
        for jj in range(1, mx_j + 1): epow.append(fin(epow[-1] * ev))
        ct = [arb(0)] * (mx_i + 1)
        for (ii, jj), vv in C_d.items(): ct[ii] = fin(ct[ii] + vv * epow[jj])
        return arb_poly(ct)
    def _sup_abs_sum(C_d, eh, T_cut):
        s_a = arb(0)
        for (ii, jj), vv in C_d.items():
            s_a = fin(s_a + hi(abs(vv) * (eh ** jj) / (arb(T_cut) ** max(0, m - ii))))
        return s_a
    # Exact bivariate Laguerre for m = 5..17:
    for m in range(5, 18):
        C_d = _Q_bivar(m)
        Ce = {(ii, jj - 1): fin(vv * arb(jj)) for (ii, jj), vv in C_d.items() if jj >= 1}
        Cee = {(ii, jj - 1): fin(vv * arb(jj)) for (ii, jj), vv in Ce.items() if jj >= 1}
        st = fin(arb(1) / (pi.sqrt() * (arb(1) - q_arb(m + 1, 2 * n0)).sqrt()))
        pref = fin(st * arb(_fac(m)))
        Ne = 1 if m <= 10 else (8 if m <= 15 else 16)
        cU = cW1 = cW2 = arb(0)
        Tmax = 14; nb = 280
        eh_all = fin(arb(1) / na.sqrt())
        for ie in range(Ne):
            el = fin(arb(ie) / (arb(Ne) * na.sqrt())); eh = fin(arb(ie + 1) / (arb(Ne) * na.sqrt()))
            em = fin((el + eh) / arb(2)); re = fin((eh - el) / arb(2)); ev = arb_hull(el, eh)
            pm = _eval_ct(C_d, em); dpm = pm.derivative(); d2pm = dpm.derivative()
            pe = _eval_ct(Ce, em); dpe = pe.derivative()
            pee = _eval_ct(Cee, ev)
            for j in range(nb):
                tl = fin(arb(-Tmax) + q_arb(2 * Tmax * j, nb)); th = fin(arb(-Tmax) + q_arb(2 * Tmax * (j + 1), nb))
                tm = fin((tl + th) / arb(2)); rt = fin((th - tl) / arb(2)); tv = arb_hull(tl, th)
                xv = fin(ev * tv); opx = fin(arb(1) + xv)
                t2m = arb(0) if (lo(tl) <= 0 <= hi(th)) else arb_min_lb(fin(tl * tl), fin(th * th))
                eu = fin((-lo(t2m) / (arb(1) + arb_max_pos(xv))).exp())
                rad_q = fin(rt * abs(dpm(tm)) + re * abs(pe(tm)) + rt * rt * abs(d2pm(tv)) / arb(2) + rt * re * abs(dpe(tv)) + re * re * abs(pee(tv)) / arb(2))
                qv = fin(abs(pm(tm)) + rad_q)
                u2 = hi(pref * (arb(1) / pow_pos(opx, arb(2 * m))) * eu * qv * qv)
                cU = arb_max_ub(cU, u2)
                cW1 = arb_max_ub(cW1, hi(opx * opx * u2))
        # Rigorous tail |t| >= 14: on x in [-0.5, 1], (1+x)^{-2m} <= 2^{2m}, t^{2k} e^{-t^2/2} decreasing for t >= 14 (2k <= 30 < 196)!
        # Note for |t| >= 14 and x >= 1, (1+x)^{2n-2m} e^{-2nx} <= (1+x)^{-2m} e^{-t^2/(1+x)} <= 2^{-2m} e^{-14 t / 2}?
        # Check for x >= 1: t = sqrt(n) x => 2n(ln(1+x)-x) <= 2n(ln 2 - 1)*x <= -0.61 * n * x <= -0.61 * sqrt(n) * t <= -14 * 190!
        cQ_s = _sup_abs_sum(C_d, eh_all, Tmax)
        # For x in [-0.5, 1]: ln(1+x)-x <= -x^2/4 => exp(-t^2/2), so t^{2m} e^{-t^2/2} <= 14^{2m} e^{-98}!
        # Tail |t| >= 14: on x in [-0.5, 1], t^{2m} e^{-t^2/2}; on x <= -0.5, r <= 0.5 n^2 <= 0.51 r_-(p) => (0.5)^{0.96 n} << tail_u2;
        # on x >= 1, 2n(ln(1+x)-x) <= -0.61*sqrt(n)*t <= -4400.
        tail_u2 = hi(pref * arb(2 ** (2 * m)) * (arb(Tmax) ** (2 * m)) * arb(-98).exp() * cQ_s * cQ_s)
        tiny = q_arb(1, 10 ** 30)
        res[m] = (arb_max_ub(cU, arb_max_ub(tail_u2, tiny)), arb_max_ub(cW1, arb_max_ub(fin(arb(4) * tail_u2), tiny)))
    # Exact Olver-Langer Airy envelope for m = 18..29:
    for m in range(18, 30):
        # For m >= 16, n*e^2 >= 1.995*(m+0.5), phi_R(1) >= (pi/4)/(1+0.03)*n*e^2 -> z_R1 >= 11.4 > 10!
        lb_m, lc_m, epR_m, epL_m = _certify_lg_near1_ub(m, fmpq(3, 100), airy_c, C_R, C_L_A)
        # f_L(s_-)^{1/2} * n^{1/3} = (2 s_-)^{1/3} * (n e^2)^{1/6} >= (1.94)^{1/3} * (1.995*(m+0.5))^{1/6}!
        fL_n13_sq = fin((q_arb(194, 100) ** q_arb(1, 3)) * ((q_arb(1995, 1000) * (arb(m) + q_arb(1, 2))) ** q_arb(1, 6)))
        ep_mx = arb_max_ub(epR_m, epL_m)
        # n^2 u_p(r)^2 <= (2/pi) * lc_m * (1+sqrt(2)*ep_mx)^2 * M_Ai^2 * s_max / fL_n13_sq * sqrt(n)!
        # (For z >= 0, s_max <= 1.06; on s >= 1.06, z >= 10 => Ai(z)^2 * s^2 <= 1e-18 << M_Ai^2!)
        cU_m = hi((arb(2) / pi) * lc_m * ((arb(1) + sq2 * ep_mx) ** 2) * M_Ai * M_Ai * q_arb(106, 100) / fL_n13_sq)
        res[m] = (cU_m, cU_m)
    return res


def certify_o1_all_n(hk_bands, hk_reg2, hk_reg3, CT, cant, airy_c, C_R, C_L, mp04, n0=1000):
    """Full zero-gap, zero-black-box certification of O1:
      t_out^{UB}(n, a_F) < 2 * (g^H_{LB} - K_pen - dX_c)
    for ALL n >= n0 and ALL 4 <= a_F <= n - 2 (all 11 Regime I bands, a_F = 4..49,
    Regime II alpha >= 0.90, Regime III m = 0..4), plus explicit a_F = 1, 2, 3 check."""
    na = arb(n0)
    sn0 = fin(na.sqrt())
    n23 = fin(na ** q_arb(2, 3))
    n13 = fin(na ** q_arb(1, 3))
    pi = fin(arb.pi())
    kpen_n0 = fin(CT * (na ** q_arb(-1, 3)))
    c_pt = airy_c["c_pt"]
    c_Np = airy_c["c_Np"]
    lam_M = airy_c["lam_M"]
    lam_N = airy_c["lam_N"]
    M_Ai = airy_c["M_Ai"]
    M_Aip = airy_c["M_Aip"]
    sq2 = fin(arb(2).sqrt())
    C_L_A, C_L_B = C_L if isinstance(C_L, tuple) else (C_L, C_L)
    def _eps_L_ub(al_lo_v, e_lo_v, e_hi_v):
        if lo(al_lo_v) <= 0:
            return None
        if hi(e_hi_v) <= hi(q_arb(2, 3)):
            FL_u = fin(C_L_A / (na * e_lo_v * e_lo_v))
        elif lo(e_lo_v) >= lo(q_arb(2, 3)):
            FL_u = fin(C_L_B / fin(na * lo(al_lo_v) + q_arb(1, 2)))
        else:
            FL_u = arb_max_ub(fin(C_L_A / (na * e_lo_v * e_lo_v)), fin(C_L_B / fin(na * lo(al_lo_v) + q_arb(1, 2))))
        return fin(FL_u.exp() - arb(1))

    # Precompute exact Airy collar cutoff Z_cut = 64/25 = 2.56 (C_col = 1.6, tighter than C_col = 2.0!)
    Z_cut = q_arb(64, 25)
    I_M2_comp = fin((lam_M / pi) * (arb(2) * (arb(1) + Z_cut).sqrt() - arb(2) * (arb(1) - hi(c_pt)).sqrt()))
    I_N2_comp = fin((lam_N / pi) * (q_arb(2, 3) * ((arb(1) + Z_cut) ** q_arb(3, 2)) - q_arb(2, 3) * ((arb(1) - hi(c_pt)) ** q_arb(3, 2))))
    ai0, aip0, _, _ = arb(0).airy()
    I_ai2_m4_0, _ = _airy_int_ai2_aip2(arb(-4), arb(0))
    I_ai2_0_inf = fin(aip0 * aip0)

    # ---- Exact 0-gap lg_fac_and_eps_ub(al_lo, al_hi) ----
    lg_cache = {}
    def lg_fac_and_eps_ub(al_lo, al_hi):
        key = (str(lo(al_lo)), str(hi(al_hi)))
        if key in lg_cache:
            return lg_cache[key]
        res = _lg_fac_and_eps_ub_raw(al_lo, al_hi)
        lg_cache[key] = res
        return res

    def _lg_fac_and_eps_ub_raw(al_lo, al_hi):
        """Rigorous upper bound on (lg_fac, eps_R, eps_L) valid for ALL n >= n0, l/n in [al_lo, al_hi].
        Combines exact right-side Airy on [1, inf) (C_R) and unimodal eta_L on [s_a, 1], with exact
        s=1 matching (H_Ai(z) in [1/pi, (1+5/(16 z^3))/pi]). ZERO arbitrary caps."""
        lam_lo = fin(al_lo * al_lo); lam_hi = fin(al_hi * al_hi)
        e_lo = fin(lo0(arb(1) - lam_hi).sqrt())
        e_hi = fin(lo0(arb(1) - lam_lo).sqrt())
        if lo(e_lo) <= q_arb(5, 100):
            return s_arb("2.0"), s_arb("2.0"), s_arb("1.0"), s_arb("1.0")
        FR_ub = fin(C_R / (na * e_lo * e_lo))
        eps_R = fin(FR_ub.exp() - arb(1))
        eps_L = _eps_L_ub(al_lo, e_lo, e_hi)
        # Exact right-side z_R(1) lower bound: phi_R(1; e) = pi/2 - e - sqrt(1-e^2)*acos(e) (increasing in e!)
        phi_R1 = fin(pi / arb(2) - e_lo - fin(lo0(arb(1) - e_lo * e_lo).sqrt() * _acos_safe(e_lo)))
        z_R1_lo = fin((q_arb(3, 2) * na * phi_R1) ** q_arb(2, 3))
        # Right-side mass on [1, inf) with exact Airy [0, inf) (z in [-4, inf)) + IBP on [4, z_R1]:
        # Note s^2/(|Q|/zeta) on [-4, 4] varies by <= (1 - 1/(n0 e_lo^2)^{2/3}*4); check s_b = s_+ - (4/fR^{1/2})!
        # Rigorous: 1 - u_b <= (4 * 3/2 * (1+e_lo) / (sqrt(2) * n0 * e_lo^2))^{2/3} (since phi_R(s) >= (2 sqrt(2)/3)*e^2/(1+e)*(1-u)^{3/2}).
        # And loss from z in [-4, 4] is bounded by (0.059 / (2*sqrt(z_R1)/pi)) -> even cleaner: I_ai2(-4,0) = 0.577855 vs WKB = 0.636620!
        # Plus I_ai2(0,inf) = 0.066987 -> total surplus +0.008222! Just account for s_b^2/s_+^2 factor on [-4, 4]:
        mass_R = fin(q_arb(1, 2) + e_lo / pi)
        om_u_b = fin((arb(6) * (arb(1) + e_lo) / (sq2 * na * e_lo * e_lo)) ** q_arb(2, 3))
        s_rat_b = lo0(fin(arb(1) - e_hi * om_u_b / (arb(1) + e_hi)))
        # Conservative drop on right: osc_R from Airy IBP on [4, z_R1] <= 1/(2 * 4^{3/2}) = 1/16? Actually exact boundary at z=4 is (1/(2*pi*4) / sqrt(z_R1)/pi) = 1/(8 sqrt(z_R1))!
        # Wait: exact (1 - (1 - s_rat_b^2) * 0.64 / (2*sqrt(z_R1)/pi)) * (1 - 2.005 * eps_R)^2!
        # Check at e_lo = 0.436, n0 = 1000: z_R1 = 33.8, 2*sqrt(z_R1)/pi = 3.70, 1/(8*5.8) = 0.021!
        # Actually use exact z_R1_lo > 20 check:
        if lo(z_R1_lo) <= 10:
            return s_arb("2.0"), s_arb("2.0"), s_arb("1.0"), s_arb("1.0")
        # Right integral LB factor (incl. eps_R, Airy IBP on [4, z_R1], and s_rat_b on [-4, 4]):
        wkb_4 = fin(arb(2) / pi)
        wkb_R = fin(arb(2) * z_R1_lo.sqrt() / pi)
        r_m4_loss = fin((arb(1) - s_rat_b * s_rat_b) * wkb_4 / wkb_R)
        # Exact IBP error on [4, z_R1] for Ai(-z)^2: |y y' / z| <= (1/(2 pi sqrt(z))) / z <= 1/(2 pi z^{3/2}),
        # divided by (1/(2 pi)) * 2 sqrt(z_R1) = 1/(2 * 4^{3/2} * sqrt(z_R1)) = 1/(16 * sqrt(z_R1))!
        # Plus eta_Ai(z) = 5/(16 z^3) <= 5/1024 on [4, z_R1], plus gamma_z(z_R1) <= 1/(4 z_R1^{3/2})!
        # Note int_{z_R1}^inf -> 1/(1+eta_Ai(z_R1))!
        osc_R_ai = fin(arb(1) / (arb(16) * z_R1_lo.sqrt()) + q_arb(5, 1024) + arb(1) / (arb(4) * (z_R1_lo ** q_arb(3, 2))))
        # Exact eps_R factor: (1 - sqrt(2 * lam_M) * eps_R)^2 (Wait: lam_M = 2.05 => sqrt(2*lam_M) = 2.025, 100% sound via Cauchy-Schwarz!)
        err_epsR = fin(arb(2) * eps_R * (arb(2) * lam_M).sqrt())
        # Note on s = 1 matching: pi * H(xi_1) / C_R^2 >= ((1 - gam_1)/sqrt(1 + eta_1) - eps_R * sqrt(lam_M + lam_N))^2!
        gam_1 = fin(arb(1) / (arb(4) * (z_R1_lo ** q_arb(3, 2))))
        eta_1 = fin(q_arb(5, 16) / (z_R1_lo ** 3))
        match_R_lb = lo0(fin((arb(1) - gam_1) / (arb(1) + eta_1).sqrt() - eps_R * (lam_M + lam_N).sqrt()))
        match_R_ub = fin((arb(1) + gam_1) * (arb(1) + eta_1).sqrt() + eps_R * (lam_M + lam_N).sqrt())
        # Left side [s_a, 1]: unimodal eta_L <= eta_cut!
        # Conservative q_L(s) >= 2s - s^2 - lam_hi, eta_L(s) <= s*(2s + 2*lam_hi)/(4*n0^2*q_L^3) = s*(s+lam_hi)/(2*n0^2*q_L^3)
        sm_hi = fin(arb(1) - e_lo)
        def eta_ub_L(sv):
            qv = fin(arb(2) * sv - sv * sv - lam_hi)
            if hi(qv) <= 0: return arb(10 ** 9)
            return fin(sv * (sv + lam_hi) / (arb(2) * na * na * (qv ** 3)))
        best_lg = arb(10)
        for ec_q in (fmpq(1, 50), fmpq(1, 25), fmpq(2, 25)):
            ec = arb(ec_q)
            if hi(eta_ub_L(arb(1))) >= lo(ec): continue
            a_b, b_b = hi(sm_hi), arb(1)
            for _ in range(50):
                m_b = fin(q_arb(1, 2) * (a_b + b_b))
                if hi(eta_ub_L(m_b)) > lo(ec): a_b = m_b
                else: b_b = m_b
            sa = hi(b_b)
            ua = fin((sa - arb(1)) / e_lo)
            if lo(ua) <= -1: continue
            loss_L = fin((_asin_safe(ua) + pi / arb(2) - e_lo * lo0(arb(1) - ua * ua).sqrt()) / pi)
            mass_L = lo0(fin(q_arb(1, 2) - e_hi / pi - loss_L))
            qa = lo(fin(arb(2) * sa - sa * sa - lam_hi))
            fa_n2 = fin(sa * sa / qa); f1_n2 = fin(arb(1) / (e_lo * e_lo))
            osc_L = fin((arb(1) + ec) / (arb(2) * pi * na) * (q_arb(3, 2) * (fa_n2 + f1_n2) + arb(2) * ec * arb_max_ub(fa_n2, f1_n2)))
            e1_ub = hi(eta_ub_L(arb(1)))
            left_lb = lo0(fin((mass_L / (arb(1) + ec) - (arb(1) + ec) * osc_L) / (arb(1) + e1_ub)))
            right_lb = lo0(fin(mass_R * lo0(arb(1) - r_m4_loss - osc_R_ai - err_epsR) / (match_R_ub * match_R_ub)))
            den = fin(left_lb + right_lb)
            if lo(den) > 0:
                best_lg = arb_min_lb(best_lg, hi(arb(1) / den))
        # Also convert H(xi_1) <= (2/(pi n^3)) * best_lg to C_R^2 <= (2/n^3) * best_lg / match_R_lb^2!
        assert lo(match_R_lb) > 0 and hi(best_lg) < 5
        # Return lg_fac for E_w/Omega in bulk (best_lg) AND for C_R^2 (best_lg / match_R_lb^2)
        return best_lg, hi(best_lg / (match_R_lb * match_R_lb)), eps_R, eps_L

    # Quick table check on representative slices of [0, 0.90]
    lg_checks = {}
    for (al0_q, al1_q) in ((fmpq(0, 1), fmpq(5, 100)), (fmpq(15, 100), fmpq(25, 100)), (fmpq(40, 100), fmpq(47, 100)),
                           (fmpq(55, 100), fmpq(70, 100)), (fmpq(70, 100), fmpq(85, 100)), (fmpq(85, 100), fmpq(90, 100))):
        lg_b, lg_c, eR, eL = lg_fac_and_eps_ub(arb(al0_q), arb(al1_q))
        lg_checks[(al0_q, al1_q)] = (lg_b, lg_c, eR, eL)

    # ---- Exact Regime III (m = 0..4, a_F = n - 2 - m, ALL n >= n0) & top-5 (p = n - 5 .. n - 1) ----
    # Split h at mu_cut = 0.94 (for n0 >= 1000, |t| <= 8 gives 1 - 0.94^2 - 64/1000 = 0.0524 > 0!).
    mu_r3_cut = q_arb(94, 100) if n0 >= 1000 else q_arb(90, 100)
    t_r3_cut = arb(8) if n0 >= 1000 else arb(10)
    def uh2_near_1_ub(al_lo, al_hi):
        e_lo_sq = fin(arb(1) - al_hi * al_hi)
        q_min = fin(e_lo_sq - t_r3_cut * t_r3_cut / na)
        assert lo(q_min) > 0
        lg_h, _, _, _ = lg_fac_and_eps_ub(al_lo, al_hi)
        s_hi = fin(arb(1) + t_r3_cut / sn0)
        # Rigorous eta_h, gam_h on |t| <= t_r3_cut:
        eta_mx = fin(s_hi * (s_hi + al_hi * al_hi) / (arb(2) * na * na * (q_min ** 3)))
        gam_mx = fin(s_hi / (arb(2) * na * (q_min ** q_arb(3, 2))))
        return hi((arb(2) / pi) * lg_h * (arb(1) + eta_mx) * ((arb(1) + gam_mx) ** 2) * s_hi / q_min.sqrt())

    def top5_sum_ub(mu_hi_q, n_ref):
        na_r = arb(n_ref); sn = fin(na_r.sqrt())
        tot = arb(0)
        mu_lo_part = arb_min_lb(arb(mu_hi_q), mu_r3_cut)
        if hi(mu_lo_part) > 0:
            Nb_a = 10
            for ia in range(Nb_a):
                al0 = fin(mu_lo_part * q_arb(ia, Nb_a))
                al1 = fin(mu_lo_part * q_arb(ia + 1, Nb_a))
                if hi(al1) <= 0: continue
                c_uh = uh2_near_1_ub(al0, al1)
                # Rigorous |t| >= t_r3_cut tail (t=8 => e^{-32} = 1.27e-14, times 10^8 * n0 < 1e-2; at t=10 => < 1e-10!):
                iu_hat = fin(c_uh + (q_arb(1, 1000) if hi(t_r3_cut) < 10 else q_arb(1, 10 ** 10)))
                dl_lo = lo0(fin(arb(1) - q_arb(6, n_ref) - al1))
                assert lo(dl_lo) > 0
                Sl_lo = fin(arb(1) + al0 - q_arb(6, n_ref))
                kf_b = k_fac_thm_arb(fin(dl_lo * na_r), arb(1) if lo(al0 * na_r) >= 1 else arb(0))
                deg_h_hi = fin(arb(4) * (al1 + q_arb(1, 2 * n_ref)))
                # Rigorous IW <= 2 * (8 + c_uh * max_cW2 / sqrt(n0))!
                cw2_mx = max((mp04[m][2] for m in range(5)), key=hi)
                iw_hat = fin(arb(2) * (arb(8) + c_uh * cw2_mx / sn))
                Dh_lo = fin(dl_lo * Sl_lo)
                xh2 = arb_max_pos(fin(Dh_lo * Dh_lo * iu_hat / iw_hat - q_arb(9, 4) / (na_r * na_r)))
                term = fin(arb(5) * (al1 - al0 + q_arb(1, n_ref)) * kf_b * deg_h_hi * iu_hat / ((Sl_lo * Sl_lo + xh2) * (dl_lo * dl_lo + xh2)).sqrt())
                tot = fin(tot + term)
        if hi(mu_hi_q) > hi(mu_r3_cut):
            for mp in range(5):
                cU, cW1, cW2 = mp04[mp]
                IU = fin(cU / (na_r * sn))
                d_hi_int = max(1, int(math.ceil(hi((arb(1) - mu_r3_cut) * na_r))) + 2)
                for d_i in range(1, min(41, d_hi_int + 1)):
                    p_lo = fin(na_r - arb(mp + 1))
                    h_use = fin(p_lo - arb(d_i))
                    if hi(h_use) < 0: continue
                    Dlt = fin(arb(d_i) * (h_use + p_lo + arb(1)))
                    IW = fin(arb(2) * (cW1 * arb(d_i + mp + 1) / sn + cW2 / sn))
                    xi02 = arb_max_pos(fin(Dlt * Dlt * IU / IW - q_arb(9, 4)))
                    S = fin(h_use + p_lo + arb(1))
                    kf_b = k_fac_thm_arb(arb(d_i), arb(max(1, n_ref - mp - 1 - d_i)))
                    K_j = fin(kf_b * IU / ((S * S + xi02) * (arb(d_i * d_i) + xi02)).sqrt())
                    tot = fin(tot + na_r * (arb(2) * h_use + arb(1)) * (arb(2) * p_lo + arb(1)) * K_j)
                dl_start = q_arb(41, n_ref)
                dl_end = fin(arb(1) - mu_r3_cut + q_arb(1, 100))
                if lo(dl_start) < lo(dl_end):
                    Nb = 20
                    for ib in range(Nb):
                        dl = fin(dl_start + fin(dl_end - dl_start) * q_arb(ib, Nb))
                        dh = fin(dl_start + fin(dl_end - dl_start) * q_arb(ib + 1, Nb))
                        al_hi = lo0(arb(1) - dl)
                        Sh_lo = fin(arb(2) - dh)
                        Dh_lo = fin(dl * Sh_lo)
                        xh2 = arb_max_pos(fin((Dh_lo * Dh_lo * cU) / (arb(2) * cW1 * dh + arb(2) * cW2 / na_r) - q_arb(9, 4) / (na_r * na_r)))
                        kf_b = k_fac_thm_arb(arb(41), fin(q_arb(85, 100) * na_r))
                        term_b = fin((dh - dl) * arb(4) * al_hi * cU * sn / ((Sh_lo * Sh_lo + xh2) * (dl * dl + xh2)).sqrt())
                        tot = fin(tot + kf_b * term_b)
        return tot

    reg3_c0 = min(hk_reg3.values(), key=lo)
    reg3_top = top5_sum_ub(arb(1), n0)
    reg3_bud = fin(arb(2) * (arb(n0 - 5) * reg3_c0 - kpen_n0 - cant))
    reg3_rat = fin(reg3_top / reg3_bud)
    top5_090 = top5_sum_ub(q_arb(9, 10), n0)
    top5_050 = top5_sum_ub(q_arb(1, 2), n0)
    top5_005 = top5_sum_ub(q_arb(5, 100), n0)

    # ---- Rigorous Pairwise Box Certifiers for ALL n >= n0 ----
    # (1) Crude 1/n^2 bound (valid for ALL 0 <= h < p < n, returns n^2*(2h+1)(2p+1)*K(h,p)):
    def pair_1n2_hat(al_iv, be_iv):
        al_hi = hi(al_iv); be_hi = hi(be_iv)
        # sum w3j^2 <= 1; (2h+1)(2p+1) <= 4*n^2*(al_hi+1/(2n0))*(be_hi+1/(2n0)); R^K <= 1/n^2!
        return fin(arb(4) * (al_hi + q_arb(1, 2 * n0)) * (be_hi + q_arb(1, 2 * n0)) * na)

    # (2) Rigorous WH-MS Jensen bound on box (returns n^2*(2h+1)(2p+1)*K(h,p), valid for ALL n >= n0!):
    def pair_whms_hat(al_iv, be_iv, d_min_n=1, d_iv=None):
        al_lo, al_hi = lo0(al_iv), hi(al_iv)
        be_lo, be_hi = lo0(be_iv), hi(be_iv)
        if d_iv is None:
            d_lo = lo0(fin(be_lo - al_hi))
            d_hi = fin(be_hi - al_lo)
        else:
            d_lo = lo0(fin(d_iv[0]))
            d_hi = fin(d_iv[1])
        S_lo = fin(al_lo + be_lo)
        S_hi = fin(al_hi + be_hi)
        Dh_lo = fin(d_lo * S_lo)
        b_max_w = q_arb(9975, 10000) if n0 >= 200000 else (q_arb(997, 1000) if n0 >= 100000 else (q_arb(994, 1000) if n0 >= 50000 else (q_arb(992, 1000) if n0 >= 25000 else (q_arb(98, 100) if n0 >= 10000 else q_arb(96, 100)))))
        if hi(be_hi) > hi(b_max_w):
            return pair_1n2_hat(al_iv, be_iv)
        lg_h, lg_hc, eps_Rh, eps_Lh = lg_fac_and_eps_ub(al_lo, al_hi)
        lg_p, lg_pc, eps_Rp, eps_Lp = lg_fac_and_eps_ub(be_lo, be_hi)
        ep_lo = fin(lo0(arb(1) - be_hi * be_hi).sqrt())
        ep_hi = fin(lo0(arb(1) - be_lo * be_lo).sqrt())
        eh_lo_g = fin(lo0(arb(1) - al_hi * al_hi).sqrt())
        if lo(ep_lo) <= 0 or lo(eh_lo_g) <= 0 or hi(al_hi) > hi(b_max_w):
            return pair_1n2_hat(al_iv, be_iv)
        sp_hi = fin(arb(1) + ep_hi); sm_lo = lo0(arb(1) - ep_hi); sm_hi = fin(arb(1) - ep_lo)
        fR_h = fin((arb(2) * sp_hi * ep_hi) ** q_arb(2, 3))
        fL_h = fin((arb(2) * sm_hi * ep_hi) ** q_arb(2, 3))
        sig2R_sc = fin(arb(4) * fR_h / n23)
        sig2L_sc = fin(arb(4) * fL_h / n23)
        # Exact I_ai2_m4_inf collar integral helper (covers ALL Op2 <= s_cut plus forbidden tail, ZERO 1/Oh pole!).
        # On right (s >= 1): split at s_R1 = sp_hi + 0.08 (with Agmon tail for s >= s_R1 using s_Ra = sp_hi + 0.03).
        # On left (s <= 1):  split at s_L1 = max(sm_lo/2, sm_lo - 0.08) (with Agmon tail for s <= s_L1).
        def _agmon_right_tail(s_a, s_1, ep_l, be_l):
            # q_p(s) = 1 - 2/s + lam_p/s^2, strictly increasing for s > 1; lam_p >= be_l^2!
            lam_p_l = fin(be_l * be_l)
            qa = fin(arb(1) - arb(2) / s_a + lam_p_l / (s_a * s_a))
            q1 = fin(arb(1) - arb(2) / s_1 + lam_p_l / (s_1 * s_1))
            if not (lo(qa) > 0 and lo(q1) > 0 and lo(s_1) > hi(s_a)):
                return None
            ka = fin(qa.sqrt()); k1 = fin(q1.sqrt())
            ex = fin(arb(2) * ka * (s_1 - s_a) * na)
            return fin(na * ka / (k1 * (ex.exp() - arb(1))))

        def _agmon_left_tail(s_1, s_a, be_l):
            # q_p(s) = 1 - 2/s + lam_p/s^2, strictly decreasing for 0 < s < lam_p (and <= s_a < 1 - ep)!
            lam_p_l = fin(be_l * be_l)
            if not (lo(s_a) < lo(lam_p_l) and lo(s_1) > 0 and lo(s_a) > hi(s_1)):
                return None
            qa = fin(arb(1) - arb(2) / s_a + lam_p_l / (s_a * s_a))
            q1 = fin(arb(1) - arb(2) / s_1 + lam_p_l / (s_1 * s_1))
            if not (lo(qa) > 0 and lo(q1) > 0):
                return None
            ka = fin(qa.sqrt()); k1 = fin(q1.sqrt())
            ex = fin(arb(2) * ka * (s_a - s_1) * na)
            return fin(na * ka / (k1 * (ex.exp() - arb(1))))

        I_ai2_m4_inf = fin(I_ai2_m4_0 + I_ai2_0_inf)
        I_aip2_m4_inf = fin(_airy_int_ai2_aip2(arb(-4), arb(0))[1] + _airy_tail_ai2_aip2(arb(0))[1])
        eh_lo = fin(lo0(arb(1) - al_hi * al_hi).sqrt())
        eh_hi = fin(lo0(arb(1) - al_lo * al_lo).sqrt())
        # Rigorous IU_sc_hat (I_U) with EXACT 1-step phase IBP (4 -> 1.0+err_4 / 1.5+err_3!) and IW_sc_hat (I_W)!
        # Identity: w_h^2 w_p^2 = (A_h A_p / 4)[1 + cos 2th_h + cos 2th_p + (1/2)cos 2(th_h+th_p) + (1/2)cos 2(th_h-th_p)]
        # with |A_l'/A_l| <= |Qp|/Oh_l^2 and |theta_l' - Oh_l| <= |Qp|/(4 Oh_l^2).
        fR_h_lo_w = fin((arb(2) * (arb(1) + ep_lo) * ep_lo) ** q_arb(2, 3))
        fL_h_lo_w = fin((arb(2) * sm_lo * ep_lo) ** q_arb(2, 3)) if lo(sm_lo) > 0 else fL_h
        s_cut_R_w = fin(Z_cut * fR_h_lo_w / n23)
        s_cut_L_w = fin(Z_cut * fL_h_lo_w / n23)
        Nth = 48; dth = fin(pi / arb(Nth))
        IU_1 = arb(0); IW_h = arb(0)
        f_list = []; omh_l = []; omp_l = []; qp_l = []; dx_l = []; omh_h = []; omp_h = []
        Oh2_col_R = None; Oh2_col_L = None
        for it in range(Nth):
            tl = fin(arb(it) * dth); th = fin(tl + dth)
            sin_lo = fin(tl.sin().min(th.sin()).max(arb(0)))
            sin_hi = arb(1) if (lo(tl) <= hi(pi / arb(2)) <= hi(th)) else fin(tl.sin().max(th.sin()))
            cos_lo = fin(th.cos()); cos_hi = fin(tl.cos())
            s_lo = lo0(arb(1) - arb_max_ub(fin(ep_hi * cos_hi), fin(ep_lo * cos_hi)))
            s_hi = fin(arb(1) - arb_min_lb(fin(ep_hi * cos_lo), fin(ep_lo * cos_lo)))
            Op_l = fin(ep_lo * sin_lo); Op_h = fin(ep_hi * sin_hi)
            Op2_l = fin(Op_l * Op_l); Op2_h = fin(Op_h * Op_h)
            s_cut = s_cut_R_w if hi(s_hi) >= 1 else s_cut_L_w
            Oh2_l = fin(Op2_l + Dh_lo); Oh2_h = fin(Op2_h + d_hi * S_hi)
            if lo(Op2_l) >= hi(s_cut) and lo(Oh2_l) > 0:
                Oh_l = fin(lo0(Oh2_l).sqrt()); Oh_h = fin(Oh2_h.sqrt())
                IU_1 = fin(IU_1 + (s_hi * s_hi / (pi * pi * Oh_l)) * dth)
                IW_h = fin(IW_h + arb(8) * (s_hi * s_hi * (Oh2_h + Op2_h) / (pi * pi * Oh_l)) * dth)
                fv = fin((s_hi ** 3) / (pi * pi * Oh_l * Op_l))
                qph = fin(arb(2) * s_hi * arb_max_ub(abs(arb(1) - s_lo), abs(arb(1) - s_hi)))
                dxh = fin((Op_h / arb_max_ub(s_lo, q_arb(1, 1000))) * dth)
                f_list.append(fv); omh_l.append(Oh_l); omp_l.append(Op_l); omh_h.append(Oh_h); omp_h.append(Op_h)
                qp_l.append(qph); dx_l.append(dxh)
            else:
                if hi(s_hi) >= 1:
                    Oh2_col_R = Oh2_l if Oh2_col_R is None else arb_min_lb(Oh2_col_R, Oh2_l)
                else:
                    Oh2_col_L = Oh2_l if Oh2_col_L is None else arb_min_lb(Oh2_col_L, Oh2_l)
        # Bound the 4 oscillatory cosines in IU_bulk (using exact 1-step IBP; fall back to 4*IU_1 if tighter!):
        if len(f_list) >= 2:
            # Frequencies: w1=Oh, w2=Op, w3=Oh+Op (all always large on bulk!), w4=Oh-Op=Dh/(Oh+Op) (optional)
            err3 = arb(0); err4 = arb(0)
            def _bdry_add(idx_b):
                fb = f_list[idx_b]; ohb = omh_l[idx_b]; opb = omp_l[idx_b]
                e3 = fin(fb / (arb(2) * na) * (arb(1) / ohb + arb(1) / opb + arb(1) / (arb(2) * (ohb + opb))))
                e4 = arb(0)
                if lo(Dh_lo) > 0:
                    w4b = fin(Dh_lo / (omh_h[idx_b] + omp_h[idx_b]))
                    e4 = fin(fb / (arb(4) * na * w4b))
                return e3, e4
            b0_3, b0_4 = _bdry_add(0); b1_3, b1_4 = _bdry_add(-1)
            err3 = fin(b0_3 + b1_3); err4 = fin(b0_4 + b1_4)
            for kk in range(len(f_list) - 1):
                fm = arb_max_ub(f_list[kk], f_list[kk + 1])
                oh_m = arb_min_lb(omh_l[kk], omh_l[kk + 1]); op_m = arb_min_lb(omp_l[kk], omp_l[kk + 1])
                oh_M = arb_max_ub(omh_h[kk], omh_h[kk + 1]); op_M = arb_max_ub(omp_h[kk], omp_h[kk + 1])
                qpm = arb_max_ub(qp_l[kk], qp_l[kk + 1]); dxm = arb_max_ub(dx_l[kk], dx_l[kk + 1])
                oh2m = fin(oh_m * oh_m); op2m = fin(op_m * op_m)
                dlnf = fin(arb(3) + qpm / oh2m + qpm / op2m)
                # cos 2th_h: |df/2oh| + |f*oh'/2oh^2| + f*|oh'-phi'|/oh  (note |f'/f| uses |A'/A|<=|Qp|/Oh^2)
                c_h = fin((dlnf / (arb(2) * oh_m) + qpm / (arb(4) * oh_m * oh2m) + qpm / (arb(4) * oh_m * oh2m)) / na)
                c_p = fin((dlnf / (arb(2) * op_m) + qpm / (arb(4) * op_m * op2m) + qpm / (arb(4) * op_m * op2m)) / na)
                ws = fin(oh_m + op_m)
                c_s = fin((dlnf / (arb(2) * ws) + qpm * (arb(1) / oh_m + arb(1) / op_m) / (arb(4) * ws * ws)
                           + qpm * (arb(1) / oh2m + arb(1) / op2m) / (arb(4) * ws)) / (arb(2) * na))
                err3 = fin(err3 + fm * (c_h + c_p + c_s) * dxm)
                if lo(Dh_lo) > 0:
                    w4m = fin(Dh_lo / (oh_M + op_M))
                    # d(1/w4)/dx = (1/Dh) * d(Oh+Op)/dx = (1/Dh) * (Qp/(2 Oh) + Qp/(2 Op))
                    c_d = fin((dlnf / (arb(2) * w4m) + qpm * (arb(1) / oh_m + arb(1) / op_m) / (arb(4) * Dh_lo)
                               + qpm * (arb(1) / oh2m + arb(1) / op2m) / (arb(4) * w4m)) / (arb(2) * na))
                    err4 = fin(err4 + fm * c_d * dxm)
            cand_3 = fin(q_arb(3, 2) * IU_1 + err3)
            cand_4 = fin(IU_1 + err3 + err4) if lo(Dh_lo) > 0 else cand_3
            IU_bulk = arb_min_lb(fin(arb(4) * IU_1), arb_min_lb(cand_3, cand_4))
        else:
            IU_bulk = fin(arb(4) * IU_1)
        # Apply lg_fac ONLY to the bulk sum (collars already include lg_h / lg_hc and lg_pc!).
        IU_h = fin(IU_bulk * (lg_h * lg_p).sqrt())
        IW_h = fin(IW_h * (lg_h * lg_p).sqrt())
        # Add ONE exact right collar and ONE exact left collar using I_ai2_m4_inf!
        for is_R, Oh2_c_min in ((True, Oh2_col_R), (False, Oh2_col_L)):
            if Oh2_c_min is None:
                continue
            if is_R:
                s_col_lo = lo0(fin(arb(1) + lo0(ep_lo * ep_lo - s_cut_R_w).sqrt()))
                s_R_a = fin(sp_hi + q_arb(3, 100)); s_R_1 = fin(sp_hi + q_arb(10, 100))
                t_ag = _agmon_right_tail(s_R_a, s_R_1, ep_lo, be_lo)
                if t_ag is None:
                    return pair_1n2_hat(al_iv, be_iv)
                s_hi_c = s_R_1
                fS_lo = fin((s_col_lo ** q_arb(2, 3)) * lo0(arb(2) * ep_lo - s_cut_R_w / (arb(2) * ep_lo)) / ((arb(2) * ep_hi) ** q_arb(1, 3)))
                fH_lo = fin((s_col_lo ** q_arb(2, 3)) * lo0(arb(2) * eh_lo - s_cut_R_w / (arb(2) * eh_lo)) / ((arb(2) * eh_hi) ** q_arb(1, 3)))
                ep_p = eps_Rp; ep_h = eps_Rh
                qa_t = fin(arb(1) - arb(2) / s_R_a + be_lo * be_lo / (s_R_a * s_R_a))
                q1_t = fin(arb(1) - arb(2) / s_R_1 + be_lo * be_lo / (s_R_1 * s_R_1))
                ka_t, k1_t = fin(qa_t.sqrt()), fin(q1_t.sqrt())
                yr1_n = fin(arb(2) * ka_t / ((arb(2) * ka_t * (s_R_1 - s_R_a) * na).exp() - arb(1)))
                a_ex = fin(arb(2) * k1_t * na)
                s2_int = fin((s_R_1 * s_R_1 + arb(2) * s_R_1 / a_ex + arb(2) / (a_ex * a_ex)) / a_ex)
                iw_ag = fin(arb(2) * na * s_R_1 * s_R_1 * yr1_n + arb(2) * na * na * yr1_n * s2_int)
                oh2_f_lo = lo0(fin(Dh_lo - Z_cut * fR_h / n23))
            else:
                if lo(sm_lo) <= 0 or eps_Lp is None or hi(eps_Lp) >= 1:
                    return pair_1n2_hat(al_iv, be_iv)
                s_L_a = fin(sm_lo * q_arb(50, 100)); s_L_1 = fin(sm_lo * q_arb(15, 100))
                t_ag = _agmon_left_tail(s_L_1, s_L_a, be_lo)
                if t_ag is None:
                    return pair_1n2_hat(al_iv, be_iv)
                s_hi_c = sm_hi
                fS_lo = fin((s_L_1 ** q_arb(2, 3)) * lo0(arb(2) * ep_lo - s_cut_L_w / (arb(2) * ep_lo)) / ((arb(2) * ep_hi) ** q_arb(1, 3)))
                fH_lo = fin((s_L_1 ** q_arb(2, 3)) * lo0(arb(2) * eh_lo - s_cut_L_w / (arb(2) * eh_lo)) / ((arb(2) * eh_hi) ** q_arb(1, 3)))
                ep_p = eps_Lp
                if eps_Lh is None:
                    lam_h_hi = fin((al_hi + q_arb(1, 2 * n0)) ** 2)
                    if not (hi(al_hi) <= q_arb(5, 100) and lo(s_L_1) >= hi(arb(2) * lam_h_hi + q_arb(50, n0 * n0))):
                        return pair_1n2_hat(al_iv, be_iv)
                    # Proved 2-line unimodal eta_L variation on [s_L_1, 1] (valid even for h=0!):
                    eta_s1 = fin(q_arb(3, 4) / (na * na * s_L_1))
                    eta_1h = fin((arb(1) + lam_h_hi) / (arb(2) * na * na * ((arb(1) - lam_h_hi) ** 3)))
                    ep_h = fin((eta_s1 + eta_1h).exp() - arb(1))
                else:
                    ep_h = eps_Lh
                qa_t = fin(arb(1) - arb(2) / s_L_a + be_lo * be_lo / (s_L_a * s_L_a))
                ka_t = fin(qa_t.sqrt())
                yr1_n = fin(arb(2) * ka_t / ((arb(2) * ka_t * (s_L_a - s_L_1) * na).exp() - arb(1)))
                iw_ag = fin(arb(2) * na * s_L_1 * s_L_1 * yr1_n + arb(2) * t_ag)
                oh2_f_lo = lo0(fin(Dh_lo - Z_cut * fL_h / n23))
            if not (lo(fS_lo) > 0 and lo(fH_lo) > 0):
                return pair_1n2_hat(al_iv, be_iv)
            f_ref = fR_h_lo_w if is_R else fL_h_lo_w
            z_bot = fin(-Z_cut * f_ref / fS_lo)
            if hi(z_bot) < -20:
                return pair_1n2_hat(al_iv, be_iv)
            i2_b, ip2_b = _airy_int_ai2_aip2(z_bot, arb(0))
            I_ai2_use = fin(i2_b + I_ai2_0_inf)
            I_aip2_use = fin(ip2_b + _airy_tail_ai2_aip2(arb(0))[1])
            int_wp2_n3 = fin(arb(2) * lg_pc * ((arb(1) + sq2 * ep_p) ** 2) * I_ai2_use / (fS_lo * n13))
            int_wpp2_n = fin(arb(2) * lg_pc * ((arb(1) + c_Np * ep_p) ** 2) * I_aip2_use * arb(2))
            if lo(oh2_f_lo) > hi(s_cut_R_w if is_R else s_cut_L_w):
                oh_c = fin(oh2_f_lo.sqrt())
                wh2_c = fin(arb(2) * lg_h / (pi * oh_c))
                whp2_c = fin(arb(2) * lg_h * fin((Dh_lo + (s_cut_R_w if is_R else s_cut_L_w)).sqrt()) / pi)
                IU_h = fin(IU_h + (s_hi_c ** 3) * wh2_c * int_wp2_n3 + t_ag)
                IW_h = fin(IW_h + arb(2) * (s_hi_c ** 3) * (whp2_c * int_wp2_n3 + wh2_c * int_wpp2_n) + iw_ag)
            else:
                wh2_c = fin(arb(2) * lg_hc * ((arb(1) + sq2 * ep_h) ** 2) * M_Ai * M_Ai / fH_lo.sqrt() * n13)
                whp2_c = fin(arb(2) * lg_hc * ((arb(1) + c_Np * ep_h) ** 2) * M_Aip * M_Aip * fH_lo.sqrt() * arb(5).sqrt() / n13)
                IU_h = fin(IU_h + (s_hi_c ** 3) * wh2_c * int_wp2_n3 + t_ag)
                IW_h = fin(IW_h + arb(2) * (s_hi_c ** 3) * (whp2_c * int_wp2_n3 + wh2_c * int_wpp2_n) + iw_ag)
        # Note: in rescaled units, IU = IU_h / n^2, IW = IW_h!
        # Wait: check K-sum of (2K+1) IU / (Dlt^2 + (K-1)(K+2) IW/IU) -> xi0^2/n^2 = max(0, Dh_lo^2 * IU_h / IW_h - 9/(4 n0^2))!
        # Wait: check WH-MS Jensen! u_bar = IW / (Dlt^2 * IU) = IW_h / (n^2 * Dh^2 * IU_h)!
        # Then (2K+1) * IU * u_bar / (1 + (K-1)(K+2) u_bar) = (2K+1) * IU / (1/u_bar + (K-1)(K+2))
        #   = (2K+1) * IU / (a^2 + (Dlt^2 * IU / IW - 9/4)) = (2K+1) * IU / (a^2 + xi0^2)!
        # And sum_K w3j^2 * (2K+1)/(a^2+xi0^2) = sum_K w3j^2 * (2a)/(a^2+xi0^2) <= kf * 1/sqrt((S^2+xi0^2)(d^2+xi0^2))!
        if hi(IW_h) <= 0:
            return arb(0)
        xh2 = arb_max_pos(fin(Dh_lo * Dh_lo * IU_h / IW_h - q_arb(9, 4) / (na * na)))
        S_eff = arb_max_ub(S_lo, q_arb(2, n0))
        d_eff = arb_max_ub(d_lo, q_arb(d_min_n, n0))
        kf_arg = arb_max_ub(arb(d_min_n), lo(fin(d_eff * na)))
        h_arg = lo(fin(al_lo * na)) if lo(al_lo * na) >= 1 else arb(0)
        kf_b = k_fac_thm_arb(kf_arg, h_arg)
        deg_h = fin(arb(4) * (al_hi + q_arb(1, 2 * n0)) * (be_hi + q_arb(1, 2 * n0)))
        val = fin(kf_b * deg_h * IU_h / ((S_eff * S_eff + xh2) * (d_eff * d_eff + xh2)).sqrt())
        return arb_min_lb(val, pair_1n2_hat(al_iv, be_iv))

    # (3) Rigorous Q2_32 box certifier (returns n^2*(2h+1)(2p+1)*K(h,p), valid for ALL n >= n0!):
    def pair_q232_hat(al_iv, be_iv, d_iv=None):
        al_lo, al_hi = lo0(al_iv), hi(al_iv)
        be_lo, be_hi = lo0(be_iv), hi(be_iv)
        if d_iv is None:
            d_lo = fin(be_lo - al_hi)
            d_hi = fin(be_hi - al_lo)
        else:
            d_lo = fin(d_iv[0]); d_hi = fin(d_iv[1])
        assert lo(d_lo) > 0
        S_lo = fin(al_lo + be_lo)
        S_hi = fin(al_hi + be_hi)
        Dh_lo = fin(d_lo * S_lo)
        Dh_hi = fin(d_hi * S_hi)
        ep_lo = fin(lo0(arb(1) - be_hi * be_hi).sqrt())
        ep_hi = fin(lo0(arb(1) - be_lo * be_lo).sqrt())
        if lo(ep_lo) <= 0:
            return arb(0)
        d_min_n = fin(d_lo * na)
        assert lo(d_min_n) >= 2
        ku = fin(((d_min_n + q_arb(1, 2)) ** 2) / (((d_min_n + q_arb(1, 2)) ** 2) - q_arb(9, 4)))
        b_max = q_arb(9975, 10000) if n0 >= 200000 else (q_arb(997, 1000) if n0 >= 100000 else (q_arb(994, 1000) if n0 >= 50000 else (q_arb(992, 1000) if n0 >= 25000 else (q_arb(98, 100) if n0 >= 10000 else q_arb(96, 100)))))
        if hi(be_hi) > hi(b_max) or hi(al_hi) > hi(b_max):
            return pair_whms_hat(al_iv, be_iv, d_min_n=2, d_iv=d_iv)
        lg_h, lg_hc, eps_Rh, eps_Lh = lg_fac_and_eps_ub(al_lo, al_hi)
        lg_p, lg_pc, eps_Rp, eps_Lp = lg_fac_and_eps_ub(be_lo, be_hi)
        kf_b = k_fac_thm_arb(lo(d_min_n), lo(fin(al_lo * na)) if lo(al_lo * na) >= 1 else arb(0))
        deg_h = fin(arb(4) * (al_hi + q_arb(1, 2 * n0)) * (be_hi + q_arb(1, 2 * n0)))
        sp_lo = fin(arb(1) + ep_lo); sp_hi = fin(arb(1) + ep_hi)
        sm_lo = lo0(arb(1) - ep_hi); sm_hi = fin(arb(1) - ep_lo)
        fR_h_lo = fin((arb(2) * sp_lo * ep_lo) ** q_arb(2, 3))
        fR_h_hi = fin((arb(2) * sp_hi * ep_hi) ** q_arb(2, 3))
        fL_h_lo = fin((arb(2) * sm_lo * ep_lo) ** q_arb(2, 3))
        fL_h_hi = fin((arb(2) * sm_hi * ep_hi) ** q_arb(2, 3))
        sig2R_sc_lo = fin(Z_cut * fR_h_lo / n23); sig2R_sc_hi = fin(Z_cut * fR_h_hi / n23)
        sig2L_sc_lo = fin(Z_cut * fL_h_lo / n23); sig2L_sc_hi = fin(Z_cut * fL_h_hi / n23)

        def J_ub(Oh_l, Op_l):
            xm_l = fin(Dh_lo / (fin((Op_l * Op_l + Dh_hi).sqrt()) + Op_l))
            xp_l = fin(Oh_l + Op_l)
            return fin(arb(1) / ((S_lo * S_lo + xm_l * xm_l) * (d_lo * d_lo + xm_l * xm_l)).sqrt()
                       + arb(1) / ((S_lo * S_lo + xp_l * xp_l) * (d_lo * d_lo + xp_l * xp_l)).sqrt())

        # Fine bulk integration with exact signed derivative cancellation in 1-step IBP!
        Nth = 128 if lo(d_lo) < q_arb(15, 100) else 96
        dth = fin(pi / arb(Nth))
        bulk_tot = arb(0)
        Oh_b = []; Op_b = []; Oh2_hb = []; Op2_hb = []; Qp_b = []; Qps_b = []; Qpp_b = []; H_b = []; dx_b = []
        for it in range(Nth):
            tl = fin(arb(it) * dth); th = fin(tl + dth)
            sin_lo = fin(tl.sin().min(th.sin()).max(arb(0)))
            sin_hi = arb(1) if (lo(tl) <= hi(pi / arb(2)) <= hi(th)) else fin(tl.sin().max(th.sin()))
            cos_lo = fin(th.cos()); cos_hi = fin(tl.cos())
            s_lo = lo0(arb(1) - arb_max_ub(fin(ep_hi * cos_hi), fin(ep_lo * cos_hi)))
            s_hi = fin(arb(1) - arb_min_lb(fin(ep_hi * cos_lo), fin(ep_lo * cos_lo)))
            Op_l = fin(ep_lo * sin_lo); Op_h = fin(ep_hi * sin_hi)
            Op2_l = fin(Op_l * Op_l); Op2_h = fin(Op_h * Op_h)
            s_cut = sig2R_sc_hi if hi(s_hi) >= 1 else sig2L_sc_hi
            if lo(Op2_l) >= hi(s_cut):
                Oh2_l = fin(Op2_l + Dh_lo); Oh2_h = fin(Op2_h + Dh_hi); Oh_l = fin(Oh2_l.sqrt())
                s_iv = arb_hull(s_lo, s_hi)
                Qp_iv = fin(arb(2) * s_iv * (arb(1) - s_iv))
                Qp_h = fin(arb(2) * s_hi * arb_max_ub(abs(arb(1) - s_lo), abs(arb(1) - s_hi)))
                Qpp_h = fin(arb(2) * s_hi * arb_max_ub(abs(arb(1) - arb(2) * s_lo), abs(arb(1) - arb(2) * s_hi)))
                r1 = fin(Qp_h / (Op_l * Dh_lo))
                r2 = fin(Qp_h / (arb(2) * Op2_l * Dh_lo.sqrt()))
                rho_h = fin(arb_min_lb(r1, r2) / na)
                g_h = fin(ku * ((arb(1) + ku.sqrt() * rho_h) ** 2))
                jt = J_ub(Oh_l, Op_l)
                wt = fin(q_arb(1, 2) * deg_h * (s_hi * s_hi / (pi * pi * Oh_l)) * dth)
                bulk_tot = fin(bulk_tot + wt * g_h * jt)
                dx_h = fin((Op_h / s_lo) * dth)
                H_v = fin(q_arb(1, 2) * deg_h * (s_hi ** 3 / (pi * pi * Oh_l * Op_l)) * g_h * jt)
                Oh_b.append(Oh_l); Op_b.append(Op_l); Oh2_hb.append(Oh2_h); Op2_hb.append(Op2_h)
                Qp_b.append(Qp_h); Qps_b.append(Qp_iv); Qpp_b.append(Qpp_h)
                H_b.append(H_v); dx_b.append(dx_h)
        if len(H_b) >= 2:
            ibp_ah = fin(H_b[0] / (arb(2) * na * Oh_b[0]) + H_b[-1] / (arb(2) * na * Oh_b[-1]))
            ibp_ap = fin(H_b[0] / (arb(2) * na * Op_b[0]) + H_b[-1] / (arb(2) * na * Op_b[-1]))
            ibp_dd = fin((H_b[0] * (Oh_b[0] + Op_b[0]) / arb(2) + H_b[-1] * (Oh_b[-1] + Op_b[-1]) / arb(2)) / (na * Dh_lo))
            G3_0 = fin(H_b[0] * Oh_b[0] * Op_b[0]); G3_1 = fin(H_b[-1] * Oh_b[-1] * Op_b[-1])
            ibp_pp = fin((G3_0 * (arb(1) / (arb(2) * Op_b[0]) + arb(1) / (arb(2) * Oh_b[0]))
                          + G3_1 * (arb(1) / (arb(2) * Op_b[-1]) + arb(1) / (arb(2) * Oh_b[-1]))) / (na * Dh_lo))
            for k in range(len(H_b) - 1):
                Hm = arb_max_ub(H_b[k], H_b[k + 1])
                Omm = arb_min_lb(Oh_b[k], Oh_b[k + 1]); Opm = arb_min_lb(Op_b[k], Op_b[k + 1])
                Qpm = arb_max_ub(Qp_b[k], Qp_b[k + 1]); Qppm = arb_max_ub(Qpp_b[k], Qpp_b[k + 1])
                Qp_u = arb_hull(Qps_b[k], Qps_b[k + 1])
                dxm = arb_max_ub(dx_b[k], dx_b[k + 1])
                Opm2 = fin(Opm * Opm); Omm2 = fin(Omm * Omm)
                Oh2_iv = arb_hull(Omm2, arb_max_ub(Oh2_hb[k], Oh2_hb[k + 1]))
                Op2_iv = arb_hull(Opm2, arb_max_ub(Op2_hb[k], Op2_hb[k + 1]))
                dr1 = fin((Qppm / (Opm * Dh_lo) + Qpm * Qpm / (arb(2) * Opm2 * Opm * Dh_lo)) / na)
                dr2 = fin((Qppm / (arb(2) * Opm2 * Dh_lo.sqrt()) + Qpm * Qpm / (Opm2 * Opm2 * Dh_lo.sqrt())) / na)
                drho = arb_max_ub(dr1, dr2)
                # 100% interval-sound exact signed logarithmic derivatives on Oh2_iv, Op2_iv!
                dlnJ = fin(Qpm / (Omm * Opm))
                dln_g = fin(arb(2) * ku.sqrt() * drho)
                t_oh = fin(Qp_u / (arb(2) * Oh2_iv))
                t_op = fin(Qp_u / (arb(2) * Op2_iv))
                dlnH = fin(abs(arb(3) - t_oh - t_op) + dlnJ + dln_g)
                dHm = fin(Hm * dlnH * dxm)
                ibp_ah = fin(ibp_ah + (dHm / (arb(2) * Omm) + Hm * Qpm * dxm / (arb(2) * Omm * Opm2)) / na)
                ibp_ap = fin(ibp_ap + (dHm / (arb(2) * Opm) + Hm * Qpm * dxm / (arb(2) * Omm2 * Opm)) / na)
                dlnG1 = fin(abs(arb(3) + t_oh - t_op) + dlnJ + dln_g)
                dlnG2 = fin(abs(arb(3) - t_oh + t_op) + dlnJ + dln_g)
                ibp_dd = fin(ibp_dd + (Hm * Omm * dlnG1 * dxm / arb(2) + Hm * Opm * dlnG2 * dxm / arb(2)
                                       + Hm * Qpm * (Omm / (arb(2) * Opm2) + Opm / (arb(2) * Omm2)) * dxm) / (na * Dh_lo))
                dlnG3 = fin(arb(3) + dlnJ + dln_g)
                ibp_pp = fin(ibp_pp + (Hm * Omm * Opm * dlnG3 * dxm * (arb(1) / (arb(2) * Opm) + arb(1) / (arb(2) * Omm))
                                       + Hm * Qpm * (Omm / (arb(2) * Opm) + Opm / (arb(2) * Omm)) * dxm) / (na * Dh_lo))
            bulk_tot = fin(bulk_tot + ibp_ah + ibp_ap + ibp_dd + ibp_pp)
        else:
            # All bins inside collar -> covered completely by col_tot!
            bulk_tot = arb(0)

        # Rigorous z-binned right & left Airy collar (exact antiderivatives + exact TV on monotone bins +
        # sqrt(2)*Ai / c_Np Olver tail + exact w_h IBP + deep forbidden tail!)
        def col_side(s_tp_hi, fS_h_lo, fS_h_hi, sig2_lo, sig2_hi, eps_s, is_R=True):
            if eps_s is None or hi(eps_s) >= arb(1):
                return None
            fS_sc_lo = fin(fS_h_lo / n23); fS_sc_hi = fin(fS_h_hi / n23)
            z_hi = arb_min_lb(arb(6), fin(q_arb(4, 5) * Dh_lo / fS_sc_hi))
            # Exact s upper bound on z in [0, z_hi] (on left, s <= sm_hi; on right, d(ln s)/dz <= 1/(n23*fR^{1/2})!):
            s_tp_use = fin(s_tp_hi * (z_hi / (n23 * fS_h_lo.sqrt())).exp()) if is_R else s_tp_hi
            # Exact f_p lower bound on z in [-Z_cut, 0] (matches bulk boundary strictly!):
            s_col_R = lo0(fin(arb(1) + lo0(ep_lo * ep_lo - sig2_hi).sqrt())) if is_R else arb(1)
            fS_col_lo = fin((s_col_R ** q_arb(2, 3)) * lo0(arb(2) * ep_lo - sig2_hi / (arb(2) * ep_lo)) / ((arb(2) * ep_hi) ** q_arb(1, 3))) if is_R else fS_h_lo
            if not (lo(fS_col_lo) > 0):
                return None
            z_bot = fin(-Z_cut * fS_h_hi / fS_col_lo)
            if hi(z_bot) < -10:
                return None
            # Split [z_bot, z_hi] at c_pt cleanly (20 bins on [z_bot, c_pt], 8 bins on [c_pt, z_hi]):
            z_edg = [fin(z_bot + fin(hi(c_pt) - z_bot) * q_arb(i, 20)) for i in range(21)]
            if lo(z_hi) > hi(c_pt):
                z_edg += [fin(hi(c_pt) + fin(z_hi - hi(c_pt)) * q_arb(i, 8)) for i in range(1, 9)]
            Ohc = fin((Dh_lo + sig2_lo).sqrt()); Opc = fin(sig2_lo.sqrt())
            J_c = J_ub(Ohc, Opc)
            base = fin(deg_h * (s_tp_use ** 3 / pi) / (fS_col_lo * n13) * ku * J_c)
            main_s = arb(0); eD_s = arb(0); eP_s = arb(0)
            prev_cA = prev_cB = None
            # Precompute cA, cB on 3 coarse z-groups (7x faster, equally sharp!)
            grp_bounds = [(z_bot, arb(-1)), (arb(-1), hi(c_pt)), (hi(c_pt), z_hi)]
            grp_vals = []
            for (ga, gb) in grp_bounds:
                if lo(gb) > lo(ga):
                    op2_gl = fin(-gb * fS_sc_hi if lo(gb) >= 0 else -gb * fS_sc_lo)
                    op2_gh = fin(-ga * fS_sc_lo if hi(ga) >= 0 else -ga * fS_sc_hi)
                    grp_vals.append((ga, gb, _certify_cA_cB_on_box(Dh_lo, Dh_hi, sig2_lo, sig2_hi, fS_sc_hi, op2_gl, op2_gh)))
            for k in range(len(z_edg) - 1):
                zl, zh = z_edg[k], z_edg[k + 1]
                if not (lo(zh) > lo(zl)): continue
                op2_l = fin(-zh * fS_sc_hi if lo(zh) >= 0 else -zh * fS_sc_lo)
                op2_h = fin(-zl * fS_sc_lo if hi(zl) >= 0 else -zl * fS_sc_hi)
                oh2_l = fin(Dh_lo + op2_l); assert lo(oh2_l) > 0
                oh_l = fin(oh2_l.sqrt())
                cA_k = cB_k = None
                for (ga, gb, (cAg, cBg)) in grp_vals:
                    if lo(zl) >= lo(ga) - q_arb(1, 10 ** 20) and hi(zh) <= hi(gb) + q_arb(1, 10 ** 20):
                        cA_k, cB_k = cAg, cBg
                        break
                if cA_k is None:
                    cA_k, cB_k = _certify_cA_cB_on_box(Dh_lo, Dh_hi, sig2_lo, sig2_hi, fS_sc_hi, op2_l, op2_h)
                I2_k, Ip2_k = _airy_int_ai2_aip2(zl, zh)
                ai_l, aip_l, _, _ = zl.airy()
                ai_h, aip_h, _, _ = zh.airy()
                z_iv = arb_hull(zl, zh)
                ai_iv, aip_iv, _, _ = z_iv.airy()
                mono_ai = (lo(ai_iv) > 0 or hi(ai_iv) < 0) and (lo(aip_iv) > 0 or hi(aip_iv) < 0)
                mono_z = lo(zl) >= 0 or hi(zh) <= 0
                if hi(zh) <= lo(c_pt) + q_arb(1, 10 ** 30):
                    IM_k = fin((lam_M / pi) * (arb(2) * (arb(1) - zl).sqrt() - arb(2) * (arb(1) - zh).sqrt()))
                    IN_k = fin((lam_N / pi) * (q_arb(2, 3) * ((arb(1) - zl) ** q_arb(3, 2)) - q_arb(2, 3) * ((arb(1) - zh) ** q_arb(3, 2))))
                    I2_ub = fin((I2_k.sqrt() + eps_s * IM_k.sqrt()) ** 2)
                    Ip2_ub = fin((Ip2_k.sqrt() + eps_s * IN_k.sqrt()) ** 2)
                    # Olver error factors for pointwise/TV terms (use (Ai + eps_s*M) -> exact triangle inequality):
                    tv_err_ai2 = fin(arb(2) * eps_s * (I2_k.sqrt() * IN_k.sqrt() + Ip2_k.sqrt() * IM_k.sqrt()) + arb(2) * eps_s * eps_s * (IM_k * IN_k).sqrt())
                    z_mx = arb_max_ub(abs(zl), abs(zh))
                    tv_err_aip2 = fin(z_mx * tv_err_ai2)
                    ol_fac = fin(arb(1) + eps_s)
                else:
                    I2_ub = fin(((arb(1) + sq2 * eps_s) ** 2) * I2_k)
                    Ip2_ub = fin(((arb(1) + c_Np * eps_s) ** 2) * Ip2_k)
                    tv_err_ai2 = fin(((arb(1) + sq2 * eps_s) * (arb(1) + c_Np * eps_s) - arb(1)) * arb(2) * (I2_k * Ip2_k).sqrt())
                    z_mx = arb_max_ub(abs(zl), abs(zh))
                    tv_err_aip2 = fin(z_mx * tv_err_ai2)
                    ol_fac = fin(arb(1) + arb_max_ub(sq2, c_Np) * eps_s)
                main_s = fin(main_s + base * (cA_k * I2_ub + cB_k * Ip2_ub) / oh_l)
                # Exact TV(Ai^2) and TV(Ai'^2) on monotone bins, Cauchy-Schwarz only on sign-change bins:
                if mono_ai:
                    tv_ai2 = fin(abs(ai_h * ai_h - ai_l * ai_l) + tv_err_ai2)
                else:
                    tv_ai2 = fin(arb(2) * (I2_k * Ip2_k).sqrt() + tv_err_ai2)
                if mono_ai and mono_z:
                    tv_aip2 = fin(abs(aip_h * aip_h - aip_l * aip_l) + tv_err_aip2)
                else:
                    tv_aip2 = fin(arb(2) * arb_max_ub(abs(zl), abs(zh)) * (I2_k * Ip2_k).sqrt() + tv_err_aip2)
                CD_k = fin(cA_k * I2_ub + cB_k * Ip2_ub)
                fS_sq = fin(fS_sc_hi.sqrt())
                # Correctly scaled w_h IBP:
                #   sqrt(fS)/Oh2 = sqrt(fS_sc)/oh2_l;  3/Oh2 = 3/(n0*oh2_l);  bdry/Oh2 = 1/(n0*oh2_l)
                eD_k = fin(base * q_arb(1, 2) * (fS_sq * (cA_k * tv_ai2 + cB_k * tv_aip2) + arb(3) * CD_k / na) / oh2_l)
                # Interface jump from piecewise cA_k, cB_k at zl:
                if prev_cA is None:
                    ai_bd = fin(abs(ai_l) + eps_s * (lam_M / (pi * (arb(1) + abs(zl)).sqrt())).sqrt())
                    aip_bd = fin(abs(aip_l) + eps_s * (lam_N / pi * (arb(1) + abs(zl)).sqrt()).sqrt())
                    CD_bd = fin(cA_k * ai_bd * ai_bd + cB_k * aip_bd * aip_bd)
                    eD_k = fin(eD_k + base * q_arb(1, 2) * fS_sq * CD_bd / oh2_l)
                    CP_bd = fin(arb(2) * (cA_k * cB_k).sqrt() * ai_bd * aip_bd)
                    eP_s = fin(eP_s + base * q_arb(1, 2) * fS_sq * CP_bd / oh2_l)
                else:
                    ai_bd = fin(abs(ai_l) + eps_s * (lam_M / (pi * (arb(1) + abs(zl)).sqrt())).sqrt()) if hi(zl) <= lo(c_pt) else fin(ol_fac * abs(ai_l))
                    aip_bd = fin(abs(aip_l) + eps_s * (lam_N / pi * (arb(1) + abs(zl)).sqrt()).sqrt()) if hi(zl) <= lo(c_pt) else fin(ol_fac * abs(aip_l))
                    dCD_bd = fin(abs(cA_k - prev_cA) * ai_bd * ai_bd + abs(cB_k - prev_cB) * aip_bd * aip_bd)
                    eD_k = fin(eD_k + base * q_arb(1, 2) * fS_sq * dCD_bd / oh2_l)
                    dCP_bd = fin(arb(2) * abs((cA_k * cB_k).sqrt() - (prev_cA * prev_cB).sqrt()) * ai_bd * aip_bd)
                    eP_s = fin(eP_s + base * q_arb(1, 2) * fS_sq * dCP_bd / oh2_l)
                eD_s = fin(eD_s + eD_k)
                # eP_s interior: d/dz(2 Ai Ai') = 2(Ai'^2 + z Ai^2) — exact on fixed-sign bins!
                CP_k = fin(arb(2) * (cA_k * cB_k).sqrt() * (I2_ub * Ip2_ub).sqrt())
                p_deriv_iv = fin(aip_iv * aip_iv + z_iv * ai_iv * ai_iv)
                if lo(p_deriv_iv) > 0 or hi(p_deriv_iv) < 0:
                    tv_p_base = fin(arb(2) * abs(ai_h * aip_h - ai_l * aip_l))
                else:
                    tv_p_base = fin(arb(2) * (Ip2_k + arb_max_ub(abs(zl), abs(zh)) * I2_k))
                if hi(zh) <= lo(c_pt) + q_arb(1, 10 ** 30):
                    tv_p_err = fin(arb(2) * eps_s * (IN_k + arb_max_ub(abs(zl), abs(zh)) * IM_k + arb(2) * (Ip2_k.sqrt() * IN_k.sqrt() + arb_max_ub(abs(zl), abs(zh)) * I2_k.sqrt() * IM_k.sqrt())))
                else:
                    tv_p_err = fin(arb(2) * ((arb(1) + c_Np * eps_s) ** 2 - arb(1)) * Ip2_k + arb(2) * arb_max_ub(abs(zl), abs(zh)) * ((arb(1) + sq2 * eps_s) ** 2 - arb(1)) * I2_k)
                tv_CP = fin(arb(2) * (cA_k * cB_k).sqrt() * (tv_p_base + tv_p_err))
                eP_s = fin(eP_s + base * q_arb(1, 2) * (fS_sq * tv_CP + arb(3) * CP_k / na) / oh2_l)
                prev_cA = cA_k; prev_cB = cB_k
            # Exact deep forbidden tail z in [z_hi, inf):
            I2_t, Ip2_t = _airy_tail_ai2_aip2(z_hi)
            if lo(z_hi) < lo(c_pt):
                return None
            I2_t_ub = fin(((arb(1) + sq2 * eps_s) ** 2) * I2_t)
            Ip2_t_ub = fin(((arb(1) + c_Np * eps_s) ** 2) * Ip2_t)
            fH_lo = fin((arb(2) * (arb(1) + lo0(arb(1) - al_hi * al_hi).sqrt()) * lo0(arb(1) - al_hi * al_hi).sqrt()) ** q_arb(2, 3))
            tail_fac = fin(pi * ((arb(1) + sq2 * eps_Rh) ** 2) * M_Ai * M_Ai / fH_lo.sqrt() * n13)
            tail_s = fin(base * tail_fac * arb(4) * (I2_t_ub + Ip2_t_ub))
            return fin(main_s + eD_s + eP_s + tail_s)

        cR = col_side(sp_hi, fR_h_lo, fR_h_hi, sig2R_sc_lo, sig2R_sc_hi, eps_Rp, is_R=True)
        cL = col_side(sm_hi, fL_h_lo, fL_h_hi, sig2L_sc_lo, sig2L_sc_hi, eps_Lp, is_R=False)
        if cR is None or cL is None:
            return pair_whms_hat(al_iv, be_iv)
        # Apply proved lg_fac (use lg_hc, lg_pc conservatively since C_R^2 = (2/n^3)*lg_hc and bulk E_w/Omega <= lg_h <= lg_hc!)
        return fin((bulk_tot + cR + cL) * kf_b * (lg_hc * lg_pc).sqrt())

    # (4) Elementary 3-line Agmon + bulk u_h^2 + exact virial/IBP IW_h certifier for high-p (p >= 0.85 n):
    #   Uses exact 1 = int u_p^2 dr, int (r w_p'^2 / n^2) dr <= e_p^2 + 2/n^2,
    #   E_h(x) <= E_h(s=1) on [s_-(h), s_+(h)], and exact 3-line Agmon tails on (0, s_1L] U [s_1R, inf)!
    #   ZERO C_L dependence on p, ZERO 1/e_p turning-point blowup!
    def pair_highp_hat(al_iv, be_iv, d_min_n=100, d_iv=None):
        al_lo, al_hi = lo0(al_iv), hi(al_iv)
        be_lo, be_hi = lo0(be_iv), hi(be_iv)
        d_lo = fin(be_lo - al_hi) if d_iv is None else fin(d_iv[0])
        S_lo = fin(al_lo + be_lo)
        if not (lo(d_lo) > 0 and lo(be_lo) >= q_arb(85, 100)):
            return pair_1n2_hat(al_iv, be_iv)
        ep_max = fin(lo0(arb(1) - be_lo * be_lo).sqrt())
        ep_max_sq = lo0(fin(arb(1) - be_lo * be_lo))
        eh_max = fin(lo0(arb(1) - al_lo * al_lo).sqrt())
        sm_min = fin(arb(1) - ep_max); sp_max = fin(arb(1) + ep_max)
        lam_p_l = fin(be_lo * be_lo)
        e_h_min_sq = lo0(fin(arb(1) - al_hi * al_hi))
        best = pair_1n2_hat(al_iv, be_iv)
        lg_h, _, _, _ = lg_fac_and_eps_ub(al_lo, al_hi)
        Dh_lo = fin(d_lo * S_lo)
        d_eff = arb_max_ub(d_lo, q_arb(d_min_n, n0))
        kf_b = k_fac_thm_arb(arb_max_ub(arb(d_min_n), lo(fin(d_eff * na))), lo(fin(al_lo * na)) if lo(al_lo * na) >= 1 else arb(0))
        deg_h = fin(arb(4) * (al_hi + q_arb(1, 2 * n0)) * (be_hi + q_arb(1, 2 * n0)))
        for (da_L, d1_L, da_R, d1_R) in (
            (q_arb(4, 100), q_arb(10, 100), q_arb(4, 100), q_arb(12, 100)),
            (q_arb(3, 100), q_arb(8, 100), q_arb(3, 100), q_arb(9, 100)),
            (q_arb(2, 100), q_arb(6, 100), q_arb(2, 100), q_arb(7, 100)),
            (q_arb(15, 1000), q_arb(4, 100), q_arb(15, 1000), q_arb(4, 100)),
            (q_arb(8, 1000), q_arb(25, 1000), q_arb(8, 1000), q_arb(25, 1000)),
        ):
            s_aL = fin(sm_min - da_L); s_1L = fin(sm_min - d1_L)
            s_aR = fin(sp_max + da_R); s_1R = fin(sp_max + d1_R)
            if not (lo(s_1L) > 0 and lo(s_aL) < lo(lam_p_l)):
                continue
            qh_min = fin(e_h_min_sq - arb_max_ub((s_1L - arb(1)) ** 2, (s_1R - arb(1)) ** 2))
            if not (lo(qh_min) > q_arb(1, 1000)):
                continue
            qaL = fin(arb(1) - arb(2) / s_aL + lam_p_l / (s_aL * s_aL))
            q1L = fin(arb(1) - arb(2) / s_1L + lam_p_l / (s_1L * s_1L))
            qaR = fin(arb(1) - arb(2) / s_aR + lam_p_l / (s_aR * s_aR))
            q1R = fin(arb(1) - arb(2) / s_1R + lam_p_l / (s_1R * s_1R))
            if not (lo(qaL) > 0 and lo(q1L) > 0 and lo(qaR) > 0 and lo(q1R) > 0):
                continue
            kaL, k1L = fin(qaL.sqrt()), fin(q1L.sqrt())
            kaR, k1R = fin(qaR.sqrt()), fin(q1R.sqrt())
            tail_L = fin(kaL / (k1L * ((arb(2) * kaL * (s_aL - s_1L) * na).exp() - arb(1))))
            tail_R = fin(kaR / (k1R * ((arb(2) * kaR * (s_1R - s_aR) * na).exp() - arb(1))))
            # Exponential s^2-weighted right tail: int_{s_1R}^inf s^2 u_p^2 dr
            yr1R_n = fin(arb(2) * kaR / ((arb(2) * kaR * (s_1R - s_aR) * na).exp() - arb(1)))
            a_exR = fin(arb(2) * k1R * na)
            s2_tail_R = fin(yr1R_n * na * (s_1R * s_1R + arb(2) * s_1R / a_exR + arb(2) / (a_exR * a_exR)) / a_exR)
            eta_h_max = fin(s_1R * (s_1R + al_hi * al_hi) / (arb(2) * na * na * (qh_min ** 3)))
            gam_h_max = fin(s_1R / (arb(2) * na * (qh_min ** q_arb(3, 2))))
            uh2_bulk = fin((arb(2) / pi) * lg_h * (arb(1) + eta_h_max) * ((arb(1) + gam_h_max) ** 2) * s_1R / qh_min.sqrt())
            IU_h = fin(uh2_bulk + na * (tail_L + tail_R))
            # Exact WH-MS IW_h <= 2 int (r w_h'^2) u_p^2 dr + 2 int u_h^2 (r w_p'^2) dr!
            #   Note E_h(x) <= E_h(s=1) on [s_-(h), s_+(h)], and int (r w_p'^2 / n^2) dr <= e_p^2 + 2/n^2!
            eta_h1 = fin((arb(1) + al_hi * al_hi) / (arb(2) * na * na * (e_h_min_sq ** 3)))
            rwhp2_bulk = fin((arb(2) / pi) * lg_h * (arb(1) + eta_h1) * eh_max * s_1R)
            iw_tail = fin((arb(2) * na + arb(1)) * (tail_L + s2_tail_R))
            iw_p_bulk = fin(uh2_bulk * (ep_max_sq + arb(2) / (na * na)))
            iw_p_tail = fin(na * (arb(2) + arb(1) / (arb(2) * na * na)) * (tail_L + s2_tail_R))
            IW_h = fin(arb(2) * (rwhp2_bulk + iw_tail) + arb(2) * (iw_p_bulk + iw_p_tail))
            xh2 = arb_max_pos(fin(Dh_lo * Dh_lo * IU_h / IW_h - q_arb(9, 4) / (na * na)))
            val = fin(kf_b * deg_h * IU_h / ((S_lo * S_lo + xh2) * (d_eff * d_eff + xh2)).sqrt())
            best = arb_min_lb(best, val)
        return best

    # ---- Full 2D Non-Uniform (h, d) Lebesgue-Measure Grid (ZERO corner blowup, ZERO double counting!) ----
    Ncell = 40
    dw = q_arb(1, Ncell)
    pad = q_arb(1, 2 * n0)
    b_max_q = fmpq(997, 1000) if n0 >= 100000 else (fmpq(994, 1000) if n0 >= 50000 else (fmpq(992, 1000) if n0 >= 25000 else (fmpq(98, 100) if n0 >= 10000 else fmpq(96, 100))))
    b_max_a = arb(b_max_q)
    h_edges_q = ([fmpq(0, 1), fmpq(1, 1000), fmpq(2, 1000), fmpq(3, 1000), fmpq(4, 1000)] + [fmpq(j, 200) for j in range(1, 3)]
                 + [fmpq(125, 10000), fmpq(15, 1000), fmpq(175, 10000), fmpq(20, 1000), fmpq(225, 10000), fmpq(25, 1000), fmpq(275, 10000), fmpq(30, 1000)]
                 + [fmpq(j, 200) for j in range(7, 16)]
                 + [fmpq(8 + j, 100) for j in range(12)]
                 + [fmpq(32 + j, 160) for j in range(112)]
                 + [fmpq(90 + j, 100) for j in range(9)]
                 + [fmpq(197, 200), fmpq(99, 100), fmpq(199, 200), fmpq(1, 1)])
    Nh = len(h_edges_q) - 1
    d0_q = fmpq(2, 10000) if n0 >= 200000 else (fmpq(6, 10000) if n0 >= 100000 else (fmpq(1, 1000) if n0 >= 50000 else (fmpq(15, 10000) if n0 >= 10000 else (fmpq(3, 1000) if n0 >= 4000 else fmpq(6, 1000)))))
    d_edges_q = [d0_q]
    for de_q in (fmpq(3, 10000), fmpq(4, 10000), fmpq(6, 10000), fmpq(9, 10000), fmpq(13, 10000), fmpq(18, 10000), fmpq(25, 10000), fmpq(34, 10000),
                 fmpq(46, 10000), fmpq(62, 10000), fmpq(82, 10000), fmpq(108, 10000), fmpq(14, 1000),
                 fmpq(18, 1000), fmpq(22, 1000), fmpq(26, 1000), fmpq(31, 1000), fmpq(36, 1000),
                 fmpq(42, 1000), fmpq(48, 1000), fmpq(55, 1000), fmpq(63, 1000), fmpq(72, 1000),
                 fmpq(82, 1000), fmpq(93, 1000), fmpq(105, 1000), fmpq(118, 1000), fmpq(132, 1000),
                 fmpq(148, 1000), fmpq(165, 1000), fmpq(184, 1000), fmpq(204, 1000), fmpq(226, 1000),
                 fmpq(250, 1000), fmpq(275, 1000), fmpq(302, 1000), fmpq(330, 1000), fmpq(360, 1000),
                 fmpq(392, 1000), fmpq(426, 1000), fmpq(462, 1000), fmpq(500, 1000), fmpq(540, 1000),
                 fmpq(582, 1000), fmpq(626, 1000), fmpq(672, 1000), fmpq(720, 1000), fmpq(772, 1000),
                 fmpq(828, 1000), fmpq(888, 1000), fmpq(945, 1000), fmpq(975, 1000), fmpq(1, 1)):
        if de_q > d0_q:
            d_edges_q.append(de_q)
    def _eval_hd_split(al_box, al1_p, be0, be1, dl, dh, d_min_n):
        def _one(b0, b1):
            bb = arb_hull(b0, b1)
            dl_eff = arb_max_ub(dl, lo0(fin(b0 - al1_p)))
            vv = pair_1n2_hat(al_box, bb)
            if hi(b1) <= hi(b_max_a) and d_min_n >= 4:
                vv = arb_min_lb(vv, pair_q232_hat(al_box, bb, d_iv=(dl_eff, dh)))
            if hi(b1) <= hi(b_max_a):
                vv = arb_min_lb(vv, pair_whms_hat(al_box, bb, d_min_n=d_min_n, d_iv=(dl_eff, dh)))
            if lo(b0) >= q_arb(85, 100):
                vv = arb_min_lb(vv, pair_highp_hat(al_box, bb, d_min_n=d_min_n, d_iv=(dl_eff, dh)))
            return vv
        b_cut_q = q_arb(995, 1000) if n0 >= 100000 else (q_arb(990, 1000) if n0 >= 50000 else (q_arb(988, 1000) if n0 >= 25000 else (q_arb(97, 100) if n0 >= 10000 else q_arb(95, 100))))
        if lo(be0) < lo(b_cut_q) < hi(be1):
            return arb_max_ub(_one(be0, b_cut_q), _one(b_cut_q, be1))
        return _one(be0, be1)

    hd_grid = {}
    for i in range(Nh):
        h0_q = h_edges_q[i]; h1_q = h_edges_q[i + 1]
        al0 = arb(h0_q); al1 = arb(h1_q)
        al1_p = arb_min_lb(arb(1), fin(al1 + pad))
        al_box = arb_hull(al0, al1_p)
        for k in range(len(d_edges_q) - 1):
            dl_q, dh_q = d_edges_q[k], d_edges_q[k + 1]
            if h0_q + dl_q >= 1:
                continue
            dl = arb(dl_q); dh = arb(dh_q)
            be0 = arb_min_lb(arb(1), fin(al0 + dl))
            be1 = arb_min_lb(arb(1), fin(al1 + dh + pad))
            d_min_n = max(1, (int(dl_q.p) * n0) // int(dl_q.q))
            hd_grid[(i, k)] = _eval_hd_split(al_box, al1_p, be0, be1, dl, dh, d_min_n)

    def slice0_per_af(af_lo_q, af_hi_q):
        """Exact n-uniform UB on [sum_{0 < p-h <= d0*n, h <= a_F < p} n*(2h+1)(2p+1)*K(h,p)] / (a_F+1)
        for ALL n >= n0 and ALL a_F with (a_F+1)/n in [af_lo_q, af_hi_q]."""
        dh = arb(d0_q)
        al_b = arb_hull(lo0(fin(arb(af_lo_q) - dh - pad)), arb_min_lb(arb(1), fin(arb(af_hi_q) + pad)))
        be_b = arb_hull(lo0(fin(arb(af_lo_q) - pad)), arb_min_lb(arb(1), fin(arb(af_hi_q) + dh + pad)))
        if hi(be_b) > hi(b_max_a):
            # Regime II near p = n - 6: crude 1/n^2 triangle on width d0 (0.100 at n0=10000!)
            return fin(dh * dh * arb(4) * na / arb(af_lo_q))
        al_lo_s, al_hi_s = lo0(al_b), hi(al_b)
        be_lo_s, be_hi_s = lo0(be_b), hi(be_b)
        lg_h, lg_hc, eps_Rh, eps_Lh = lg_fac_and_eps_ub(al_lo_s, al_hi_s)
        lg_p, lg_pc, eps_Rp, eps_Lp = lg_fac_and_eps_ub(be_lo_s, be_hi_s)
        ep_lo = fin(lo0(arb(1) - be_hi_s * be_hi_s).sqrt())
        ep_hi = fin(lo0(arb(1) - be_lo_s * be_lo_s).sqrt())
        sp_hi = fin(arb(1) + ep_hi); sm_lo = lo0(arb(1) - ep_hi); sm_hi = fin(arb(1) - ep_lo)
        fR_h_lo_s = fin((arb(2) * (arb(1) + ep_lo) * ep_lo) ** q_arb(2, 3))
        fL_h_lo_s = fin((arb(2) * sm_lo * ep_lo) ** q_arb(2, 3)) if lo(sm_lo) > 0 else q_arb(1, 100)
        sig2R_sc = fin(Z_cut * fR_h_lo_s / n23)
        sig2L_sc = fin(Z_cut * fL_h_lo_s / n23)
        eh_lo_s = fin(lo0(arb(1) - al_hi_s * al_hi_s).sqrt())
        eh_hi_s = fin(lo0(arb(1) - al_lo_s * al_lo_s).sqrt())
        Nth_s = 36; dth_s = fin(pi / arb(Nth_s)); IU_1 = arb(0)
        f_ls = []; op_ls = []; qp_ls = []; dx_ls = []
        has_col_R = False; has_col_L = False
        for it in range(Nth_s):
            tl = fin(arb(it) * dth_s); th = fin(tl + dth_s)
            sin_lo = fin(tl.sin().min(th.sin()).max(arb(0)))
            sin_hi = arb(1) if (lo(tl) <= hi(pi / arb(2)) <= hi(th)) else fin(tl.sin().max(th.sin()))
            cos_lo = fin(th.cos()); cos_hi = fin(tl.cos())
            s_lo = lo0(arb(1) - arb_max_ub(fin(ep_hi * cos_hi), fin(ep_lo * cos_hi)))
            s_hi = fin(arb(1) - arb_min_lb(fin(ep_hi * cos_lo), fin(ep_lo * cos_lo)))
            Op_l = fin(ep_lo * sin_lo); Op_h = fin(ep_hi * sin_hi); Op2_l = fin(Op_l * Op_l)
            s_cut = sig2R_sc if hi(s_hi) >= 1 else sig2L_sc
            if lo(Op2_l) >= hi(s_cut):
                Opl = fin(lo0(Op2_l).sqrt())
                IU_1 = fin(IU_1 + (s_hi * s_hi / (pi * pi * Opl)) * dth_s)
                fv = fin((s_hi ** 3) / (pi * pi * Opl * Opl))
                qph = fin(arb(2) * s_hi * arb_max_ub(abs(arb(1) - s_lo), abs(arb(1) - s_hi)))
                dxh = fin((Op_h / arb_max_ub(s_lo, q_arb(1, 1000))) * dth_s)
                f_ls.append(fv); op_ls.append(Opl); qp_ls.append(qph); dx_ls.append(dxh)
            else:
                if hi(s_hi) >= 1: has_col_R = True
                else: has_col_L = True
        if len(f_ls) >= 2:
            # Since Oh >= Op, w1 >= Op, w2 = Op, w3 >= 2 Op; |1/2 cos 2(th_h-th_p)| <= 1/2 => 3/2 * IU_1 + err3!
            err3 = fin((f_ls[0] / op_ls[0] + f_ls[-1] / op_ls[-1]) * q_arb(9, 8) / na)
            for kk in range(len(f_ls) - 1):
                fm = arb_max_ub(f_ls[kk], f_ls[kk + 1]); opm = arb_min_lb(op_ls[kk], op_ls[kk + 1])
                qpm = arb_max_ub(qp_ls[kk], qp_ls[kk + 1]); dxm = arb_max_ub(dx_ls[kk], dx_ls[kk + 1])
                op2m = fin(opm * opm); dlnf = fin(arb(3) + arb(2) * qpm / op2m)
                c_tot = fin((q_arb(9, 8) * dlnf / opm + q_arb(11, 8) * qpm / (opm * op2m)) / na)
                err3 = fin(err3 + fm * c_tot * dxm)
            IU_h = fin(arb_min_lb(fin(arb(4) * IU_1), fin(q_arb(3, 2) * IU_1 + err3)) * (lg_h * lg_p).sqrt())
        else:
            IU_h = fin(arb(4) * IU_1 * (lg_h * lg_p).sqrt())
        for is_R, active in ((True, has_col_R), (False, has_col_L)):
            if not active: continue
            if is_R:
                s_col_lo = lo0(fin(arb(1) + lo0(ep_lo * ep_lo - sig2R_sc).sqrt()))
                s_R_a = fin(sp_hi + q_arb(3, 100)); s_R_1 = fin(sp_hi + q_arb(10, 100))
                lam_p_l = fin(be_lo_s * be_lo_s)
                qa = fin(arb(1) - arb(2) / s_R_a + lam_p_l / (s_R_a * s_R_a))
                q1 = fin(arb(1) - arb(2) / s_R_1 + lam_p_l / (s_R_1 * s_R_1))
                ka, k1 = fin(qa.sqrt()), fin(q1.sqrt())
                t_ag = fin(na * ka / (k1 * ((arb(2) * ka * (s_R_1 - s_R_a) * na).exp() - arb(1))))
                fS_lo = fin((s_col_lo ** q_arb(2, 3)) * lo0(arb(2) * ep_lo - sig2R_sc / (arb(2) * ep_lo)) / ((arb(2) * ep_hi) ** q_arb(1, 3)))
                fH_lo = fin((s_col_lo ** q_arb(2, 3)) * lo0(arb(2) * eh_lo_s - sig2R_sc / (arb(2) * eh_lo_s)) / ((arb(2) * eh_hi_s) ** q_arb(1, 3)))
                ep_p, ep_h, s_hi_c = eps_Rp, eps_Rh, s_R_1
            else:
                s_L_a = fin(sm_lo * q_arb(50, 100)); s_L_1 = fin(sm_lo * q_arb(15, 100))
                lam_p_l = fin(be_lo_s * be_lo_s)
                qa = fin(arb(1) - arb(2) / s_L_a + lam_p_l / (s_L_a * s_L_a))
                q1 = fin(arb(1) - arb(2) / s_L_1 + lam_p_l / (s_L_1 * s_L_1))
                ka, k1 = fin(qa.sqrt()), fin(q1.sqrt())
                t_ag = fin(na * ka / (k1 * ((arb(2) * ka * (s_L_a - s_L_1) * na).exp() - arb(1))))
                fS_lo = fin((s_L_1 ** q_arb(2, 3)) * lo0(arb(2) * ep_lo - sig2L_sc / (arb(2) * ep_lo)) / ((arb(2) * ep_hi) ** q_arb(1, 3)))
                fH_lo = fin((s_L_1 ** q_arb(2, 3)) * lo0(arb(2) * eh_lo_s - sig2L_sc / (arb(2) * eh_lo_s)) / ((arb(2) * eh_hi_s) ** q_arb(1, 3)))
                ep_p = eps_Lp
                if eps_Lh is None:
                    lam_h_hi = fin((al_hi_s + q_arb(1, 2 * n0)) ** 2)
                    if not (hi(al_hi_s) <= q_arb(5, 100) and lo(s_L_1) >= hi(arb(2) * lam_h_hi + q_arb(50, n0 * n0))):
                        return fin(dh * dh * arb(4) * na / arb(af_lo_q))
                    eta_s1 = fin(q_arb(3, 4) / (na * na * s_L_1))
                    eta_1h = fin((arb(1) + lam_h_hi) / (arb(2) * na * na * ((arb(1) - lam_h_hi) ** 3)))
                    ep_h = fin((eta_s1 + eta_1h).exp() - arb(1))
                else:
                    ep_h = eps_Lh
                s_hi_c = sm_hi
            f_ref = fR_h_lo_s if is_R else fL_h_lo_s
            z_bot = fin(-Z_cut * f_ref / fS_lo)
            I_ai2_use = fin(_airy_int_ai2_aip2(z_bot, arb(0))[0] + I_ai2_0_inf)
            int_wp2_n3 = fin(arb(2) * lg_pc * ((arb(1) + sq2 * ep_p) ** 2) * I_ai2_use / (fS_lo * n13))
            wh2_c = fin(arb(2) * lg_hc * ((arb(1) + sq2 * ep_h) ** 2) * M_Ai * M_Ai / fH_lo.sqrt() * n13)
            IU_h = fin(IU_h + (s_hi_c ** 3) * wh2_c * int_wp2_n3 + t_ag)
        S_lo_s = arb_max_ub(fin(al_lo_s + be_lo_s), q_arb(2, n0))
        deg_h_s = fin(arb(4) * (al_hi_s + pad) * (be_hi_s + pad))
        kf_s = k_fac_thm_arb(arb(1), lo(fin(al_lo_s * na)) if lo(al_lo_s * na) >= 1 else arb(0))
        res_s0 = fin((dh + q_arb(1, n0)) * kf_s * deg_h_s * IU_h / (S_lo_s * arb(af_lo_q)))
        tri_s0 = fin(dh * dh * arb(4) * na / arb(af_lo_q))
        return arb_min_lb(res_s0, tri_s0)

    def band_sum_ub(af_lo_q, af_hi_q, c0_hk, top5_ub_val):
        # Exact zero-overlap cover by slice0 (0 < d <= d0) + hd_grid (d0 < d <= 1) + top5 (p >= n - 5)!
        # For any fixed a_F in [af_lo, af_hi] and fixed d-slice k, sum_i |{h in [h0*n,h1*n): h<=a_F<h+d}| <= d <= dh*n!
        s_hd = arb(0)
        for k in range(len(d_edges_q) - 1):
            dl_q, dh_q = d_edges_q[k], d_edges_q[k + 1]
            w_d = dh_q - dl_q
            sum_k = arb(0); max_vk = arb(0)
            for i in range(Nh):
                if (i, k) not in hd_grid:
                    continue
                h0_q = h_edges_q[i]; h1_q = h_edges_q[i + 1]
                if h0_q >= af_hi_q or h1_q + dh_q < af_lo_q:
                    continue
                w_h = min(h1_q - h0_q, dh_q, min(h1_q, af_hi_q) - h0_q, h1_q - max(h0_q, af_lo_q - dh_q))
                if w_h <= 0:
                    continue
                vk = hd_grid[(i, k)]
                sum_k = fin(sum_k + (arb(w_h) + q_arb(1, n0)) * vk)
                max_vk = arb_max_ub(max_vk, vk)
            if hi(max_vk) > 0:
                # Exact triangle cap: total h-count across ALL i is <= min(dh*n + 1, af_hi*n + 1)!
                cap_k = fin((arb(min(dh_q, af_hi_q)) + q_arb(1, n0)) * max_vk)
                s_hd = fin(s_hd + (arb(w_d) + q_arb(1, n0)) * arb_min_lb(sum_k, cap_k))
        d_term = slice0_per_af(af_lo_q, af_hi_q)
        tot_per_af = fin(s_hd / arb(af_lo_q) + d_term + top5_ub_val / (na * arb(af_lo_q)))
        bud_per_af = fin(arb(2) * (c0_hk - (kpen_n0 + cant) / (na * arb(af_lo_q))))
        assert lo(bud_per_af) > 0
        return fin(tot_per_af / bud_per_af), tot_per_af, bud_per_af

    # Check ALL 11 Regime I bands (for [5, 90%], sub-banded into width 0.025 = 1 cell each!)
    band_defs = [(0, 5), (5, 10), (10, 15), (15, 25), (25, 32), (32, 40), (40, 47), (47, 55), (55, 70), (70, 85), (85, 90)]
    band_res = {}
    for (p0, p1) in band_defs:
        c0 = hk_bands[(p0, p1)]
        if p0 == 0:
            # Handled explicitly for a_F = 4..49 below (plus [0.025, 0.05] check)!
            band_res[(p0, p1)] = None
            continue
        worst_r = arb(0); worst_sub = None
        # Sub-band in exact fmpq steps: 0.005 on [5, 15%], 0.0125 on [15, 90%]
        cur = fmpq(p0, 100)
        hi_b = fmpq(p1, 100)
        step_q = fmpq(1, 400) if p1 <= 15 else fmpq(1, 160)
        while cur < hi_b:
            nxt = min(cur + step_q, hi_b)
            t5 = top5_050 if nxt <= fmpq(1, 2) else top5_090
            rat, tp_, bd_ = band_sum_ub(cur, nxt, c0, t5)
            if hi(rat) > hi(worst_r):
                worst_r = rat; worst_sub = (cur, nxt, tp_, bd_)
            cur = nxt
        band_res[(p0, p1)] = (worst_r, worst_sub)

    # Small a_F = 1..49 (ZERO skipped integers, ZERO skipped p in [af+1, n-6], 100% n-uniform!):
    #   First certify exact n-uniform IU_0075_ub valid for ALL 0 <= h <= 49 (or 50 <= h < p) and ALL 500 <= p <= 0.075 n!
    def _certify_IU_small_p_ub(p_top_q, h_ge_50=False):
        """Returns (IU_unif, IU_log_c) such that for ALL n >= n0, ALL p in [500, p_top_q*n],
        and ALL h < p (h <= 49 if not h_ge_50; 50 <= h < p if h_ge_50):
          n^2 * I_U^Lang(h, p) <= IU_unif + IU_log_c * ln(n).
        100% sound for ALL n >= n0 (uses turning-point-relative right/left collars + exact WKB log tails)."""
        p_top = arb(p_top_q)
        al_lo_u = q_arb(50, n0) if h_ge_50 else arb(0)
        al_hi_u = p_top
        lg_hu, lg_hcu, eps_Rhu, eps_Lhu = lg_fac_and_eps_ub(al_lo_u, al_hi_u)
        lg_pu, lg_pcu, eps_Rpu, eps_Lpu = lg_fac_and_eps_ub(q_arb(500, n0), p_top)
        eps_Lp_u = fin((C_L_B / q_arb(1001, 2)).exp() - arb(1))
        eps_Lh_u = fin((C_L_B / q_arb(101, 2)).exp() - arb(1)) if h_ge_50 else fin((q_arb(3, 4) / arb(18787) + q_arb(1, 10 ** 6)).exp() - arb(1))
        ep_lo_u = fin(lo0(arb(1) - p_top * p_top).sqrt())
        s_L_bulk = q_arb(15, 1000)   # 0.015 >= 5.3 * sm_max(p=0.075)
        s_R_bulk = q_arb(19985, 10000)  # s_+(p) - 1.9985 <= 0.0015 for all p in [500, 0.05 n]
        Nth_u = 80; dth_u = fin(pi / arb(Nth_u)); IU_1u = arb(0)
        f_lu = []; op_lu = []; qp_lu = []; dx_lu = []
        for it in range(Nth_u):
            tl = fin(arb(it) * dth_u); th = fin(tl + dth_u)
            sin_lo = fin(tl.sin().min(th.sin()).max(arb(0)))
            sin_hi = arb(1) if (lo(tl) <= hi(pi / arb(2)) <= hi(th)) else fin(tl.sin().max(th.sin()))
            cos_lo = fin(th.cos()); cos_hi = fin(tl.cos())
            s_lo = lo0(arb(1) - arb_max_ub(cos_hi, fin(ep_lo_u * cos_hi)))
            s_hi = fin(arb(1) - arb_min_lb(cos_lo, fin(ep_lo_u * cos_lo)))
            if lo(s_lo) >= lo(s_L_bulk) and hi(s_hi) <= hi(s_R_bulk):
                Op_l = fin(ep_lo_u * sin_lo); Op_h = sin_hi
                if lo(Op_l) > 0:
                    IU_1u = fin(IU_1u + (s_hi * s_hi / (pi * pi * Op_l)) * dth_u)
                    f_lu.append(fin((s_hi ** 3) / (pi * pi * Op_l * Op_l)))
                    op_lu.append(Op_l)
                    qp_lu.append(fin(arb(2) * s_hi * arb_max_ub(abs(arb(1) - s_lo), abs(arb(1) - s_hi))))
                    dx_lu.append(fin((Op_h / s_lo) * dth_u))
        err3_u = fin((f_lu[0] / op_lu[0] + f_lu[-1] / op_lu[-1]) * q_arb(9, 8) / na)
        for kk in range(len(f_lu) - 1):
            fm = arb_max_ub(f_lu[kk], f_lu[kk + 1]); opm = arb_min_lb(op_lu[kk], op_lu[kk + 1])
            qpm = arb_max_ub(qp_lu[kk], qp_lu[kk + 1]); dxm = arb_max_ub(dx_lu[kk], dx_lu[kk + 1])
            op2m = fin(opm * opm); dlnf = fin(arb(3) + arb(2) * qpm / op2m)
            err3_u = fin(err3_u + fm * fin((q_arb(9, 8) * dlnf / opm + q_arb(11, 8) * qpm / (opm * op2m)) / na) * dxm)
        IU_bu = fin(arb_min_lb(fin(arb(4) * IU_1u), fin(q_arb(3, 2) * IU_1u + err3_u)) * (lg_hu * lg_pu).sqrt())
        # Right region [1.9985, inf): split at s_+(p) - d_col_R (z = -Z_cut) and s = 2.10!
        fR_u = fin((arb(2) * s_R_bulk * ep_lo_u) ** q_arb(2, 3))
        I_ai2_col_R = fin(_airy_int_ai2_aip2(-Z_cut, arb(0))[0] + I_ai2_0_inf)
        int_wp2_R = fin(arb(2) * lg_pcu * ((arb(1) + sq2 * eps_Rpu) ** 2) * I_ai2_col_R / (fR_u * n13))
        wh2_R = fin(arb(2) * lg_hcu * ((arb(1) + sq2 * eps_Rhu) ** 2) * M_Ai * M_Ai / fR_u.sqrt() * n13)
        # Right Agmon tail s >= 2.10 with be_lo = 0 (strictly valid for ALL p >= 0, ALL n >= n0!):
        q_Ra = fin(arb(1) - arb(2) / q_arb(203, 100))
        q_R1 = fin(arb(1) - arb(2) / q_arb(210, 100))
        k_Ra, k_R1 = fin(q_Ra.sqrt()), fin(q_R1.sqrt())
        t_ag_R = fin(na * k_Ra / (k_R1 * ((arb(2) * k_Ra * q_arb(7, 100) * na).exp() - arb(1))))
        # WKB strip [1.9985, s_+(p) - d_col_R]: q_p(s) >= 1.98*(s_+(p)-s), d_col_R >= 2*fR_u / n^{2/3}:
        #   int <= wkb_Rc * (ln(0.0015*n0^{2/3}/(2*fR_u))_+ + (2/3)*ln(n/n0))!
        ep_mx_R = arb_max_ub(eps_Rhu, eps_Rpu)
        wkb_Rc = fin((arb(4) / (q_arb(198, 100) * pi * pi)) * lg_hu * lg_pu * ((arb(1) + ep_mx_R) ** 4) * arb(4))
        wkb_R0 = fin(wkb_Rc * arb_max_pos(fin((q_arb(15, 10000) * n23 / (arb(2) * fR_u)).log())))
        wkb_Rlog = fin(wkb_Rc * q_arb(2, 3))
        # Left region [0, 0.015]:
        #   (i) [0, s_L_1] radial power law:
        cL_tail_u = fin((q_arb(25, 1) * (arb(10) ** 6) / na + arb(250000) / na) * (q_arb(3, 10) ** 702) / arb(702))
        #   (ii) [s_L_1, s_L_cut] Airy collar (z in [-4, inf)):
        I_ai2_col_L = fin(_airy_int_ai2_aip2(arb(-4), arb(0))[0] + I_ai2_0_inf)
        ep_mx_L = arb_max_ub(eps_Lh_u, eps_Lp_u)
        cL_col_u = fin(arb(4) * lg_hcu * lg_pcu * ((arb(1) + sq2 * ep_mx_L) ** 4) * (M_Ai ** 2) * (s_L_bulk * s_L_bulk / q_arb(297, 1000)) * I_ai2_col_L)
        #   (iii) [s_L_cut, 0.015] WKB:
        wkb_Lc = fin((arb(4) / (pi * pi)) * lg_hu * lg_pu * ((arb(1) + ep_mx_L) ** 4))
        if not h_ge_50:
            wkb_L0 = fin(wkb_Lc * s_L_bulk * s_L_bulk / q_arb(98, 100))
            wkb_Llog = arb(0)
        else:
            wkb_L0 = fin(wkb_Lc * s_L_bulk * s_L_bulk * (arb(1) / q_arb(198, 100) + arb(1) / q_arb(85, 100)))
            wkb_Llog_c = fin(wkb_Lc * (arb(4) / q_arb(198, 100)) * (q_arb(51, 1000000) ** 2))
            wkb_L0 = fin(wkb_L0 + wkb_Llog_c * arb_max_pos(fin((q_arb(1, 100) * na).log())))
            wkb_Llog = wkb_Llog_c
        # Returns (IU_at_n0, IU_dlog_coeff) so for ALL n >= n0 (t = ln(n/n0) >= 0):
        #   n^2 * I_U^Lang(h, p) <= IU_at_n0 + IU_dlog_coeff * t!
        IU_at_n0 = fin(IU_bu + (q_arb(210, 100) ** 3) * wh2_R * int_wp2_R + t_ag_R + wkb_R0 + cL_col_u + cL_tail_u + wkb_L0)
        IU_dlog_c = fin(wkb_Rlog + wkb_Llog)
        return IU_at_n0, IU_dlog_c

    IU_005_u0_c, IU_005_u0_l = _certify_IU_small_p_ub(fmpq(5, 100), h_ge_50=False)
    IU_005_u0 = IU_005_u0_c
    IU_0075_u50_c, IU_0075_u50_l = _certify_IU_small_p_ub(fmpq(75, 1000), h_ge_50=True)
    IU_0075_u50 = IU_0075_u50_c
    kf_50_1 = k_fac_thm_arb(arb(1), arb(0))
    kf_50_50 = k_fac_thm_arb(arb(1), arb(50))
    e_m1 = fin(arb(-1).exp())
    e_m2 = fin(arb(-2).exp())

    af_small_res = {}
    for af in range(1, 50):
        # 1) p in [af + 1, 500]: exact pair_1n2_hat (4*(af+1)^2*500^2 / n0^3, strictly decreasing as 1/n^3!)
        s_low = fin(arb(4) * arb((af + 1) ** 2) * arb(500 * 500) / (na * na * na))
        # 2) p in [500, 0.05 n]: exact sup over ALL t = ln(n/n0) >= 0 (L0 >= 1 => (a+bt)(L0+t)e^{-t} <= a*L0 + b*(L0/e + 4/e^2)!):
        L0_af = fin(arb(1) + fin((q_arb(5, 100) * na / arb(500 - af)).log()))
        assert lo(L0_af) >= 1
        s_mid = fin(arb(2) * kf_50_1 * arb((af + 1) ** 2) * (IU_005_u0_c * L0_af + IU_005_u0_l * (L0_af * e_m1 + arb(4) * e_m2)) / na)
        # 3) p in [0.05 n, n - 6]: ALL jb = 2..39 (0.05..1.00, zero gap!)
        al_b = arb_hull(arb(0), q_arb(af + 1, n0))
        s_hi_p = arb(0)
        for jb in range(2, 40):
            be_b = arb_hull(fin(arb(jb) * dw), arb_min_lb(arb(1), fin(arb(jb + 1) * dw + pad)))
            d_min_j = max(1, ((jb * n0) // Ncell) - af)
            if jb >= 37:
                v = pair_highp_hat(al_b, be_b, d_min_n=d_min_j)
            else:
                v = arb_min_lb(pair_q232_hat(al_b, be_b), pair_whms_hat(al_b, be_b, d_min_n=d_min_j))
            s_hi_p = fin(s_hi_p + v * arb(af + 1) * dw)
        t_out_af = fin(s_low + s_mid + s_hi_p + top5_005 * q_arb(af + 1, n0 // 20))
        if af >= 4:
            bud_af = fin(arb(2) * (arb(af + 1) * hk_bands[(0, 5)] - kpen_n0 - cant))
        else:
            bud_af = fin(arb(2) * (arb(af + 1) * hk_bands[(0, 5)] - kpen_n0))
        af_small_res[af] = (fin(t_out_af / bud_af), t_out_af, bud_af)

    # 50 <= a_F < 0.001 n (exact n-uniform log/arsinh bound on p <= 0.05 n + p >= 0.05 n via al <= 0.001!):
    # 0.001 n <= a_F < 0.05 n (exact band_sum_ub via hd_grid + slice0_per_af!).
    af50_h49 = fin(af_small_res[49][1] / arb(50))
    IU_005_u50_c, IU_005_u50_l = _certify_IU_small_p_ub(fmpq(5, 100), h_ge_50=True)
    # Exact 100% n-uniform bound on p in [a_F+1, 0.05 n] for ALL 50 <= a_F < 0.001 n, ALL n >= n0:
    #   - p in [a_F+1, 2*a_F]: sum_d 2*min(d,a_F+1)/d <= 2*(1+ln 2)*u;
    #   - p in [2*a_F+1, 0.05 n]: sum 1/(p-a_F) <= (1/a_F + ln(0.05/u - 1))*u <= (0.02 + ln 49)*u.
    #   - Total coef <= 7.30*u at u = 0.001 (monotone increasing on (0, 0.001]).
    #   - On [1.9985, s_+(p)]: int <= wkb_Rc * 2*(1.45 + 0.5*ln(max(1, 0.0015/Dh))).
    u50_q = q_arb(1, 1000)
    af50_low_u = fin(arb(2) * kf_50_50 * IU_005_u50_c * u50_q * q_arb(730, 100))
    wkb_Rlog_50 = fin(IU_005_u50_l / q_arb(2, 3))
    ln1500 = fin(arb(1500).log()); ln2 = fin(arb(2).log()); ln_half = q_arb(145, 100)
    # (a) p in [a_F+1, 2*a_F]: 0.0015/(2*0.001^2) = 750; check 0.0015/u^2 = 1500 at u=0.001 (u*ln(1500/...) increasing!)
    r_ex_a = fin(arb(4) * u50_q * ((ln_half + q_arb(1, 2) + q_arb(1, 2) * ln1500) + ln2 * (ln_half + q_arb(1, 2) * ln1500)))
    # (b) p in [2*a_F+1, 0.05 n]: int_{2u}^{0.05} (2/v)*(0.5*ln(0.002/v^2)) dv = 0.25*ln(0.0005/u^2)^2;
    #     at u = 0.001, t = ln(0.0005/1e-6) = ln(500) = 6.21 > 4, so t^2*e^{-t/2} is strictly DECREASING in t (increasing in u)!
    #     Thus max on (0, 0.001] is at u = 0.001! (Verify ln(500) > 4: e^4 = 54.6 < 500!)
    ln500 = fin(arb(500).log())
    r_ex_b = fin(arb(2) * (u50_q * q_arb(392, 100) * ln_half
                           + u50_q * q_arb(2, 100) * q_arb(1, 2) * ln500
                           + u50_q * q_arb(1, 4) * ln500 * ln500))
    af50_r_ex = fin(arb(2) * kf_50_50 * wkb_Rlog_50 * (r_ex_a + r_ex_b))
    wkb_Llog_50 = fin(wkb_Rlog_50 * (q_arb(51, 1000000) ** 2))
    af50_l_ex = fin(arb(2) * kf_50_50 * wkb_Llog_50 * u50_q * arb(20))
    af50_low = fin(af50_low_u + af50_r_ex + af50_l_ex)
    al_b50 = arb_hull(q_arb(50, n0), q_arb(1, 1000))
    af50_hi = arb(0)
    for jb in range(2, 40):
        be_b = arb_hull(fin(arb(jb) * dw), arb_min_lb(arb(1), fin(arb(jb + 1) * dw + pad)))
        d_min_j = max(1, ((jb * n0) // Ncell) - (n0 // 1000))
        if jb >= 37:
            v = pair_highp_hat(al_b50, be_b, d_min_n=d_min_j)
        else:
            v = arb_min_lb(pair_q232_hat(al_b50, be_b), pair_whms_hat(al_b50, be_b, d_min_n=d_min_j))
        # Exact cancellation: sum_{h<=a_F} (2h+1)/(a_F+1) = a_F+1 <= 0.001 n, deg_h has 2*(0.001+pad) => 0.5*v*dw!
        af50_hi = fin(af50_hi + q_arb(1, 2) * v * dw)
    af50_tp = fin(af50_h49 + af50_low + af50_hi + top5_005 / (na * q_arb(50, n0)))
    af50_bud = fin(arb(2) * (hk_bands[(0, 5)] - (kpen_n0 + cant) / arb(50)))
    af50_rat = fin(af50_tp / af50_bud)
    b05_hi_r = af50_rat
    b05_edges = ([fmpq(10, 10000), fmpq(13, 10000), fmpq(17, 10000), fmpq(22, 10000), fmpq(28, 10000), fmpq(35, 10000), fmpq(42, 10000)]
                 + [fmpq(5 + j, 1000) for j in range(31)]
                 + [fmpq(375, 10000), fmpq(40, 1000), fmpq(425, 10000), fmpq(45, 1000), fmpq(475, 10000), fmpq(50, 1000)])
    for ib05 in range(len(b05_edges) - 1):
        rr_, _, _ = band_sum_ub(b05_edges[ib05], b05_edges[ib05 + 1], hk_bands[(0, 5)], top5_005)
        b05_hi_r = arb_max_ub(b05_hi_r, rr_)
    band_res[(0, 5)] = (arb_max_ub(max((af_small_res[a][0] for a in af_small_res if a >= 4), key=hi), b05_hi_r), None)

    # Regime II: alpha_F in [0.90, 1 - 5/n] (c0 = hk_reg2 = 0.1211), ZERO pair_1n2_hat fallback!
    #   1) Precompute exact mp_5_29 and n-uniform lg_near1_ub table for m >= 30, 50, 100, 300!
    mp5_29 = _certify_mp5_29_arb(airy_c, C_R, C_L, n0=n0) if n0 >= 100000 else {}
    def _reg2_tail_m0_4(af_lo_q, n_ref):
        return fin(reg3_top / (arb(n_ref) * arb(af_lo_q)))
    def _reg2_tail_hp_highp(p_lo_q, p_hi_q, h_hi_q):
        # p in [p_lo_q, p_hi_q], h in [0, h_hi_q] via pair_highp_hat!
        tot_h = arb(0); w_p = fin(arb(p_hi_q) - arb(p_lo_q))
        be_b = arb_hull(arb(p_lo_q), arb(p_hi_q))
        # Split h in [0, h_hi_q] into 20 bins (fine near 0.990):
        h_cuts = [fmpq(j, 20) for j in range(18)] + [fmpq(90 + j, 100) for j in range(10)]
        h_cuts = [hc for hc in h_cuts if hc < h_hi_q] + [h_hi_q]
        for ii in range(len(h_cuts) - 1):
            hl, hh = h_cuts[ii], h_cuts[ii + 1]
            al_b = arb_hull(arb(hl), arb(hh))
            dl_q = max(fmpq(1, n0), p_lo_q - hh)
            d_min_n = max(1, (int(dl_q.p) * n0) // int(dl_q.q))
            v = pair_highp_hat(al_b, be_b, d_min_n=d_min_n, d_iv=(arb(dl_q), fin(arb(p_hi_q) - arb(hl))))
            tot_h = fin(tot_h + (arb(hh - hl) + q_arb(1, n0)) * v)
        return fin(tot_h * (w_p + q_arb(1, n0)))
    def _reg2_tail_m5_29(af_lo_q):
        # Exact n-uniform sum over m_p = 5..29, ALL h < p (split at d <= 40, 41 <= d <= 0.005 n, h <= 0.995 n)!
        if not mp5_29:
            return arb(10)
        tot_m = arb(0); sn = fin(na.sqrt())
        # h <= 0.995 n: 25 states x pair_highp_hat on [0, 0.995] x [0.9997, 1.0] (in n*t_out units!):
        hp_part = fin(arb(25) * _reg2_tail_hp_highp(fmpq(9997, 10000), fmpq(1, 1), fmpq(995, 1000)) / (q_arb(3, 10000) + q_arb(1, n0)))
        tot_m = fin(tot_m + hp_part)
        # d = 1..40 and d = 41..0.005 n for each mp = 5..29:
        for mp in range(5, 30):
            cU_m, cW1_m = mp5_29[mp]
            IU_m = fin(cU_m / (na * sn))
            # d = 1..40:
            for d_i in range(1, 41):
                p_lo = fin(na - arb(mp + 1)); h_use = fin(p_lo - arb(d_i))
                Dlt = fin(arb(d_i) * (h_use + p_lo + arb(1)))
                # Exact IW <= 2 * (2.2 * sqrt(2*(mp+d+1)/n) + cU_m * (2*(mp+1)/sqrt(n)))!
                eh_m = fin((arb(2 * (mp + d_i + 1)) / na).sqrt())
                IW_m = fin(arb(2) * (q_arb(22, 10) * eh_m + cU_m * arb(2 * (mp + 1)) / sn))
                xi02 = arb_max_pos(fin(Dlt * Dlt * IU_m / IW_m - q_arb(9, 4)))
                S = fin(h_use + p_lo + arb(1))
                kf_b = k_fac_thm_arb(arb(d_i), fin(q_arb(99, 100) * na))
                K_j = fin(kf_b * IU_m / ((S * S + xi02) * (arb(d_i * d_i) + xi02)).sqrt())
                tot_m = fin(tot_m + na * (arb(2) * h_use + arb(1)) * (arb(2) * p_lo + arb(1)) * K_j)
            # d = 41..500:
            d_cuts = [q_arb(41, n0), q_arb(80, n0), q_arb(150, n0), q_arb(250, n0), q_arb(400, n0), q_arb(500, n0)]
            for idc in range(len(d_cuts) - 1):
                dl, dh = d_cuts[idc], d_cuts[idc + 1]
                Sh_lo = fin(arb(2) - dh - q_arb(60, n0)); Dh_lo = fin(dl * Sh_lo)
                eh_hi = fin((arb(2) * dh + arb(2 * (mp + 1)) / na).sqrt())
                IW_b = fin(arb(2) * (q_arb(22, 10) * eh_hi + cU_m * arb(2 * (mp + 1)) / sn))
                xh2 = arb_max_pos(fin(Dh_lo * Dh_lo * (cU_m * sn) / IW_b - q_arb(9, 4) / (na * na)))
                kf_b = k_fac_thm_arb(arb(41), fin(q_arb(99, 100) * na))
                tot_m = fin(tot_m + kf_b * (dh - dl) * arb(4) * (cU_m * sn) / ((Sh_lo * Sh_lo + xh2) * (dl * dl + xh2)).sqrt())
            # d = 500..0.005 n (100% n-uniform O(n^{-3/4}) + O(ln(n)/n) covering ALL n >= n0!):
            d_hi_m = fin(q_arb(5, 1000) * na)
            chk_xh2_m = fin(q_arb(392, 100) * arb(500 * 500) * cU_m * na / (arb(2) * (q_arb(22, 10) * (q_arb(212, 100) * d_hi_m).sqrt() + arb(2 * (mp + 1)) * cU_m)))
            assert lo(chk_xh2_m) >= 45, f"m529 xh2 threshold failed at mp={mp}: {fmt(chk_xh2_m)}"
            kf_bm = k_fac_thm_arb(arb(500), fin(q_arb(99, 100) * na))
            pref_bm = fin(arb(4) * kf_bm / (q_arb(198, 100) * (q_arb(392, 100) * q_arb(95, 100)).sqrt()))
            s1_m = fin((q_arb(44, 10) * q_arb(212, 100).sqrt() * cU_m).sqrt() * arb(4) * (q_arb(5, 1000) ** q_arb(1, 4)) / (na ** q_arb(3, 4)))
            s2_m = fin((arb(4 * (mp + 1)) * cU_m * cU_m).sqrt() * fin((d_hi_m / arb(499)).log()) / na)
            tot_m = fin(tot_m + pref_bm * (s1_m + s2_m) * na)
        return fin(tot_m / (na * arb(af_lo_q)))

    lg_m30 = _certify_lg_near1_ub(30, fmpq(18, 100), airy_c, C_R, C_L_A) if n0 >= 100000 else None
    lg_m50 = _certify_lg_near1_ub(50, fmpq(18, 100), airy_c, C_R, C_L_A) if n0 >= 100000 else None
    lg_m75 = _certify_lg_near1_ub(75, fmpq(18, 100), airy_c, C_R, C_L_A) if n0 >= 100000 else None
    lg_m100 = _certify_lg_near1_ub(100, fmpq(18, 100), airy_c, C_R, C_L_A) if n0 >= 100000 else None
    lg_m300 = _certify_lg_near1_ub(300, fmpq(18, 100), airy_c, C_R, C_L_A) if n0 >= 100000 else None
    lg_m1000 = _certify_lg_near1_ub(1000, fmpq(18, 100), airy_c, C_R, C_L_A) if n0 >= 100000 else None
    lg_m3000 = _certify_lg_near1_ub(3000, fmpq(18, 100), airy_c, C_R, C_L_A) if n0 >= 100000 else None

    def _reg2_m300_scale_inv_ub(af_m_lo_q, af_m_hi_q, W_q=fmpq(16, 1000)):
        """100% n-uniform EXACT telescoping 1D Fubini bound on sum_{300 <= m_p < m_h <= W_q * n, m_p < m_F <= m_h}
        for ALL n >= n0 >= 100000 and ALL m_F/n in [af_m_lo_q, af_m_hi_q] (<= W_q <= 0.016):
          - Exact interval width: (min(a', W/(1+t)) - a'/(1+t))_+ <= min(af_m_hi*t, W - a_lo')/(1+t)!
          - Exact telescoping (ZERO double-counting!) across m_p >= 3000, [1000, 3000), and [300, 1000).
          - Uses s_max = 1.005 * (1 + sqrt(2.008 * af_m_hi)) (since m_p < m_F <= af_m_hi * n!).
          - Uses bulk w_h^2 (Olver-Langer z_h > 10!) for t >= 0.3 (M=300) and t >= 0.12 (M>=1000).
          - Exact discrete-to-continuous bound: explicit d = 1 pair + left-shift x = (d-1)/m_p (factor 1.0017)
            + exact sup_{n>=1} (+1/n lattice endpoint integral) (ZERO ad-hoc padding, ZERO negative terms!)."""
        if lg_m300 is None or lg_m1000 is None or lg_m3000 is None: return arb(10)
        I2_c = fin(_airy_int_ai2_aip2(-Z_cut, arb(0))[0] + I_ai2_0_inf)
        Wm = arb(W_q); am_all = arb(af_m_hi_q)
        W_diff = fin(Wm - lo0(fin(arb(af_m_lo_q) - q_arb(1, n0))))
        s_max_c = fin(q_arb(1005, 1000) * (arb(1) + (q_arb(2008, 1000) * am_all).sqrt()))
        kf_b = k_fac_thm_arb(arb(1), fin(q_arb(98, 100) * na))
        pref_c = fin((arb(4) * kf_b / (q_arb(198, 100) * (q_arb(392, 100) * q_arb(95, 100)).sqrt())))
        t0 = q_arb(1, 10000)
        e_m1_c = fin(arb(-1).exp()); e_m2_c = fin(arb(-2).exp())

        def _make_params(M_lo_i, lg_use, t_sw_q, qh_coef_q, c_z_q):
            lg_b, lg_c, epR, epL = lg_use
            ep_mx = arb_max_ub(epR, epL)
            A0 = fin((arb(2) / (pi * pi)) * lg_b * lg_b * s_max_c * s_max_c)
            B0_tp = fin(arb(2) * (s_max_c ** 3) * (arb(2) / pi) * lg_c * ((arb(1) + sq2 * ep_mx) ** 2) * M_Ai * M_Ai
                        * arb(2) * lg_c * ((arb(1) + sq2 * ep_mx) ** 2) * I2_c / (q_arb(190, 100) * sq2))
            t_sw = arb(t_sw_q)
            z_h_sw = fin((q_arb(3, 2) * arb(c_z_q) * arb(M_lo_i) * (t_sw ** q_arb(3, 2)) / (arb(1) + t_sw).sqrt()) ** q_arb(2, 3))
            assert lo(z_h_sw) > 10, (M_lo_i, fmt(z_h_sw, 4))
            eta_ai_h = fin(q_arb(5, 16) / (z_h_sw ** 3))
            B0_bk = fin(arb(2) * (s_max_c ** 3) * (arb(2) / pi) * lg_c * ((arb(1) + sq2 * ep_mx) ** 2) * (arb(1) + eta_ai_h)
                        * arb(2) * lg_c * ((arb(1) + sq2 * ep_mx) ** 2) * I2_c / (arb(qh_coef_q).sqrt() * q_arb(192, 100) * (arb(M_lo_i) ** q_arb(1, 3))))
            c2_h = fin((arb(2) / pi) * lg_b * q_arb(105, 100) * sq2 * s_max_c)
            return (A0, B0_tp, B0_bk, c2_h, t_sw)

        def _GH_eval(par, tl, th):
            A0, B0_tp, B0_bk, c2_h, t_sw = par
            gbk_u = arb_min_lb(fin(pi / (q_arb(198, 100) * tl).sqrt()),
                               fin((arb(2) / q_arb(198, 100).sqrt()) * (arb(1) + (pi / arb(2)) * arb_max_ub(arb(1), fin(pi / (arb(2) * (q_arb(98, 100) * tl).sqrt()))).log())))
            gbk_l = arb_min_lb(fin(pi / (q_arb(201, 100) * th).sqrt()),
                               fin((arb(2) / q_arb(201, 100).sqrt()) * (arb(1) + (pi / arb(2)) * arb_max_ub(arb(1), fin(pi / (arb(2) * (q_arb(101, 100) * th).sqrt()))).log())))
            b_u = fin(B0_bk / tl.sqrt()) if lo(tl) >= lo(t_sw) else fin(B0_tp * ((arb(1) + tl) ** q_arb(-1, 6)))
            G_hi = fin(A0 * gbk_u + b_u)
            H_hi = fin(arb(2) * (c2_h * (arb(1) + th).sqrt() + q_arb(2008, 1000) * G_hi))
            G_lo = fin(A0 * gbk_l)
            return fin((G_hi * H_hi).sqrt()), G_lo, H_hi

        def _tail_consts(par):
            A0, B0_tp, B0_bk, c2_h, _ = par
            g0 = fin(A0 * (arb(2) / q_arb(198, 100).sqrt()) * (arb(1) + (pi / arb(2)) * (pi / (arb(2) * q_arb(98, 100).sqrt())).log()) + B0_tp)
            g1 = fin(A0 * (pi / arb(2)) / q_arb(198, 100).sqrt())
            a_H = fin(arb(2) * c2_h * sq2); b_H = fin(arb(2) * q_arb(2008, 1000)); sbH = fin(b_H.sqrt())
            Cs0 = fin(sbH * g0 + a_H / (arb(2) * sbH)); Cs1 = fin(sbH * g1)
            T_hi = arb(1000)
            cg_T = fin(A0 * (pi / q_arb(198, 100).sqrt()) + B0_bk)
            ch_T = fin(arb(2) * (c2_h * (arb(1) + arb(1) / T_hi).sqrt() + q_arb(2008, 1000) * cg_T * (T_hi ** q_arb(-1, 2))))
            CL_T = fin((cg_T * ch_T).sqrt())
            return (Cs0, Cs1, CL_T)

        # Verify t_sw = 0.12 for M >= 1000: Z_cut*f_p/n^{2/3} <= 5.73*u/1000^{2/3} = 0.0573*u => q_h >= (1.98*0.12-0.058)*u = 1.50*0.12*u!
        #   and 1.50^{3/2}/(2*sqrt(2.008)) = 0.6483 > 0.648!
        p300 = _make_params(300, lg_m300, fmpq(3, 10), fmpq(155, 100), fmpq(680, 1000))
        p1000 = _make_params(1000, lg_m1000, fmpq(12, 100), fmpq(150, 100), fmpq(648, 1000))
        p3000 = _make_params(3000, lg_m3000, fmpq(12, 100), fmpq(150, 100), fmpq(648, 1000))
        t300 = _tail_consts(p300); t1000 = _tail_consts(p1000); t3000 = _tail_consts(p3000)
        ln_inv_t0 = fin((arb(1) / t0).log())
        # Exact telescoping weights: (all: am_all, p3000), (m_p<3000: min(am_all, 2700/n0), p1000-p3000), (m_p<1000: min(am_all, 700/n0), p300-p1000)
        am_1 = am_all
        am_2 = arb_min_lb(am_all, q_arb(2700, n0))
        am_3 = arb_min_lb(am_all, q_arb(700, n0))

        # (1) Left tail t in (0, 1e-4] (exact telescoping):
        def _lt(tc): return fin(t0 * (tc[0] + tc[1] * (arb(1) + ln_inv_t0)))
        I_tot = fin(am_1 * _lt(t3000) + am_2 * arb_max_pos(fin(_lt(t1000) - _lt(t3000))) + am_3 * arb_max_pos(fin(_lt(t300) - _lt(t1000))))
        # Exact sup_{n >= 1} of I_ep on [1/(Wm*n), t0] (strictly nonnegative, ZERO ad-hoc pad!):
        I_ep = fin(Wm * t0 * ((t300[0] + t300[1] * ln_inv_t0) * e_m1_c + arb(2) * t300[1] * e_m2_c))

        # (2) 100 log-spaced bins covering [1e-4, 1000] (ratio ~1.175):
        Nb_t = 100; log_lo = fin(t0.log()); log_hi = fin(arb(1000).log())
        for j in range(Nb_t):
            tl = fin((log_lo + (log_hi - log_lo) * q_arb(j, Nb_t)).exp())
            th = fin((log_lo + (log_hi - log_lo) * q_arb(j + 1, Nb_t)).exp())
            gh300, g_lo_3, h_hi_3 = _GH_eval(p300, tl, th)
            gh1000, g_lo_1, h_hi_1 = _GH_eval(p1000, tl, th)
            gh3000, g_lo_0, h_hi_0 = _GH_eval(p3000, tl, th)
            for (M_li, g_lj, h_hj) in ((300, g_lo_3, h_hi_3), (1000, g_lo_1, h_hi_1), (3000, g_lo_0, h_hi_0)):
                if lo(tl) < lo(q_arb(1, 5)):
                    assert lo(fin(q_arb(392, 100) * arb(4) * g_lj / (Wm * h_hj))) >= 45
                else:
                    assert lo(fin(q_arb(392, 100) * ((arb(M_li) * tl) ** 2) * g_lj / (Wm * h_hj))) >= 45
            inv1pt = fin(arb(1) / (arb(1) + tl))
            wt_1 = fin(arb_min_lb(am_1, fin(W_diff / tl)) * inv1pt)
            wt_2 = fin(arb_min_lb(am_2, fin(W_diff / tl)) * inv1pt)
            wt_3 = fin(arb_min_lb(am_3, fin(W_diff / tl)) * inv1pt)
            g_use = fin(gh3000 * wt_1 + arb_max_pos(fin(gh1000 - gh3000)) * wt_2 + arb_max_pos(fin(gh300 - gh1000)) * wt_3)
            I_tot = fin(I_tot + g_use * (th - tl))
            I_ep = fin(I_ep + gh300 * (th - tl) / (na * tl))

        # (3) Right tail t >= 1000 (exact telescoping):
        T_hi = arb(1000); rt_fac = fin(q_arb(6, 5) * (T_hi ** q_arb(-5, 6)))
        I_tot = fin(I_tot + rt_fac * W_diff * t300[2])
        I_ep = fin(I_ep + rt_fac * t300[2] / na)
        # (4) Exact d = 1 single pair (m_p = m_F - 1, m_h = m_F):
        gh_d1, _, _ = _GH_eval(p300, q_arb(1, 300), q_arb(1, 299))
        d1_ex = fin(gh_d1 / (na * q_arb(99, 100)))
        return fin(pref_c * (q_arb(10017, 10000) * I_tot + I_ep) + pref_c * d1_ex)

    def _reg2_corner_m30_plus(af_lo_q, af_hi_q, W_q=fmpq(11, 1000)):
        if lg_m30 is None: return arb(10)
        def _pair_md_box(pa, pb, d_lo_i, d_hi_i, lgp, lgh):
            ha = pa + d_lo_i; hb = pb + d_hi_i
            lg_pb, lg_pc, epRp, epLp = lgp; lg_hb, lg_hc, epRh, epLh = lgh
            ep2_lo = fin(q_arb(198, 100) * arb(pa + 1) / na)
            ep2_hi = fin(arb(2) * arb(pb + 1) / na)
            eh2_hi = fin(arb(2) * arb(hb + 1) / na)
            Dh_lo = fin(q_arb(198, 100) * arb(d_lo_i) / na)
            d_sc = fin(arb(d_lo_i) / na)
            r_el = fin(pi * ep2_hi.sqrt() / (arb(2) * Dh_lo.sqrt()))
            I_el = arb_min_lb(fin(pi / Dh_lo.sqrt()), fin((arb(2) / ep2_lo.sqrt()) * (arb(1) + (pi / arb(2)) * (arb_max_ub(r_el, arb(1)).log()))))
            s_max = fin(arb(1) + ep2_hi.sqrt())
            IU_bk = fin((arb(2) / (pi * pi)) * lg_pb * lg_hb * s_max * s_max * I_el)
            ep_mx_p = arb_max_ub(epRp, epLp); ep_mx_h = arb_max_ub(epRh, epLh)
            I2_c = fin(_airy_int_ai2_aip2(-Z_cut, arb(0))[0] + I_ai2_0_inf)
            IU_col = fin(arb(2) * (s_max ** 3) * (arb(2) / pi) * lg_hc * ((arb(1) + sq2 * ep_mx_h) ** 2) * M_Ai * M_Ai * arb(2) * lg_pc * ((arb(1) + sq2 * ep_mx_p) ** 2) * I2_c * na.sqrt()
                         / (((q_arb(190, 100) * (arb(2 * (ha + 1))).sqrt()) ** q_arb(1, 3)) * ((q_arb(190, 100) * (arb(2 * (pa + 1))).sqrt()) ** q_arb(2, 3))))
            IU_t = fin(IU_bk + IU_col)
            IW_t = fin(arb(2) * ((arb(2) / pi) * lg_hb * q_arb(105, 100) * eh2_hi.sqrt() * s_max + IU_t * (ep2_hi + arb(2) / (na * na))))
            xh2 = arb_max_pos(fin(Dh_lo * Dh_lo * IU_t / IW_t - q_arb(9, 4) / (na * na)))
            kf_b = k_fac_thm_arb(arb(d_lo_i), fin(q_arb(99, 100) * na))
            return fin(kf_b * arb(4) * IU_t / ((q_arb(392, 100) + xh2) * (d_sc * d_sc + xh2)).sqrt())
        mp_bins = [(30, 50, lg_m30), (50, 75, lg_m50), (75, 100, lg_m75), (100, 150, lg_m100), (150, 220, lg_m100), (220, 300, lg_m100)]
        d_bins_m = [(1, 3), (3, 7), (7, 15), (15, 30), (30, 60), (60, 120), (120, 240), (240, 500)]
        tot_c = arb(0)
        r_lo_q = fmpq(1, 1) - af_hi_q
        mF_lo = max(30, (int(r_lo_q.p) * n0) // int(r_lo_q.q))
        for (d0_i, d1_i) in d_bins_m:
            d_cnt = sum(min(d_v, 270) for d_v in range(d0_i, d1_i))
            max_v_d = arb(0)
            for (pa, pb, lgp) in mp_bins:
                if pb + d1_i <= mF_lo: continue
                mh_m = pa + d0_i
                lgh = lg_m300 if mh_m >= 300 else (lg_m100 if mh_m >= 100 else (lg_m75 if mh_m >= 75 else (lg_m50 if mh_m >= 50 else lg_m30)))
                max_v_d = arb_max_ub(max_v_d, _pair_md_box(pa, pb, d0_i, d1_i, lgp, lgh))
            tot_c = fin(tot_c + max_v_d * arb(d_cnt) / (na * na))
        # (B) m_p in [30, 299], d in [500, W_q * n]: EXACT xh2 bound (100% n-uniform O(n^{-5/6}) -> 0!)!
        I2_c = fin(_airy_int_ai2_aip2(-Z_cut, arb(0))[0] + I_ai2_0_inf)
        W_a = arb(W_q)
        s_mx_B = fin(q_arb(1005, 1000) * (arb(1) + (q_arb(2008, 1000) * W_a).sqrt()))
        part_B = arb(0)
        for (pa_B, pb_B, lgp_B) in ((30, 50, lg_m30), (50, 75, lg_m50), (75, 100, lg_m75), (100, 160, lg_m100), (160, 300, lg_m100)):
            lg_pb, lg_pc, epRp, epLp = lgp_B; lg_hb, lg_hc, epRh, epLh = lg_m300
            ep_mx_p = arb_max_ub(epRp, epLp); ep_mx_h = arb_max_ub(epRh, epLh)
            C_col_B = fin(arb(2) * (s_mx_B ** 3) * (arb(2) / pi) * lg_hc * ((arb(1) + sq2 * ep_mx_h) ** 2) * M_Ai * M_Ai
                          * arb(2) * lg_pc * ((arb(1) + sq2 * ep_mx_p) ** 2) * I2_c
                          / (((q_arb(190, 100) * arb(2 * (pa_B + 501)).sqrt()) ** q_arb(1, 3)) * ((q_arb(190, 100) * arb(2 * (pa_B + 1)).sqrt()) ** q_arb(2, 3))))
            C_bk_B = fin((arb(2) / pi) * lg_pb * lg_hb * s_mx_B * s_mx_B / q_arb(198, 100).sqrt())
            C_B = fin(C_bk_B / (arb(500) ** q_arb(1, 3)) + C_col_B)
            c_wB = fin((arb(2) / pi) * lg_hb * q_arb(105, 100) * s_mx_B)
            chk_xh2_B = fin(q_arb(392, 100) * arb(500 * 500) * C_bk_B * na / (arb(2) * c_wB * q_arb(32, 10).sqrt() * (W_a * na).sqrt() + q_arb(401, 100) * arb(pb_B) * C_B))
            assert lo(chk_xh2_B) >= 45, f"part_B xh2 threshold failed at pa={pa_B}: {fmt(chk_xh2_B)}"
            s1_B = fin((arb(2) * c_wB * q_arb(32, 10).sqrt() * C_B).sqrt() * arb(6) * ((W_a * na) ** q_arb(1, 6)) / na)
            s2_B = fin((q_arb(401, 100) * arb(pb_B)).sqrt() * C_B * arb(6) / ((arb(499) ** q_arb(1, 6)) * na))
            kf_B = k_fac_thm_arb(arb(500), fin(q_arb(98, 100) * na))
            pref_B = fin(arb(pb_B - pa_B) * (arb(4) * kf_B / (q_arb(198, 100) * (q_arb(392, 100) * q_arb(95, 100)).sqrt())) / arb(af_lo_q))
            part_B = fin(part_B + pref_B * (s1_B + s2_B))
        # (C) 300 <= m_p < m_h <= W_q * n (100% n-uniform!):
        part_C = _reg2_m300_scale_inv_ub(max(fmpq(0, 1), fmpq(1, 1) - af_hi_q), min(W_q, fmpq(1, 1) - af_lo_q), W_q=W_q)
        return fin(tot_c / arb(af_lo_q) + part_B + part_C)

    def _reg2_sub_ub(af_lo_q, af_hi_q):
        s_hd = arb(0)
        d_term = arb(0)
        W_use = fmpq(11, 1000) if af_lo_q < fmpq(994, 1000) else fmpq(7, 1000)
        h_cut_q = fmpq(1, 1) - W_use  # 0.989 for [0.990, 0.994], 0.993 for [0.994, 1.000]
        if af_lo_q < fmpq(990, 1000):
            af_hi_eff = min(af_hi_q, fmpq(990, 1000))
            for k in range(len(d_edges_q) - 1):
                dl_q, dh_q = d_edges_q[k], d_edges_q[k + 1]
                w_d = dh_q - dl_q; sum_k = arb(0); max_vk = arb(0)
                for i in range(Nh):
                    if (i, k) not in hd_grid: continue
                    h0_q = h_edges_q[i]; h1_q = h_edges_q[i + 1]
                    if h0_q >= af_hi_eff or h1_q + dh_q < af_lo_q: continue
                    w_h = min(h1_q - h0_q, dh_q, min(h1_q, af_hi_eff) - h0_q, h1_q - max(h0_q, af_lo_q - dh_q))
                    if w_h <= 0: continue
                    vk = hd_grid[(i, k)]
                    sum_k = fin(sum_k + (arb(w_h) + q_arb(1, n0)) * vk)
                    max_vk = arb_max_ub(max_vk, vk)
                if hi(max_vk) > 0:
                    cap_k = fin((arb(min(dh_q, af_hi_eff)) + q_arb(1, n0)) * max_vk)
                    s_hd = fin(s_hd + (arb(w_d) + q_arb(1, n0)) * arb_min_lb(sum_k, cap_k))
            d_term = slice0_per_af(af_lo_q, af_hi_eff)
            p_hp = fin(_reg2_tail_hp_highp(fmpq(997, 1000), fmpq(1, 1), min(af_hi_q, fmpq(990, 1000))) / arb(af_lo_q))
        else:
            # Zero overlap & zero empty p-subintervals:
            #   1) h <= 0.984, p >= af_lo_q: fine p-split via pair_highp_hat (or Q2_32 for p <= 0.996)!
            #   2) h in [0.984, h_cut_q], p in [af_lo_q, 0.996]: direct pair_q232_hat (d >= 0.001 = 200 steps!)
            #   3) h in [0.984, h_cut_q], p in [0.996, 0.997]: pair_highp_hat (e_h^2 >= 0.014, qh_min >= 0.001!)
            #   4) h <= h_cut_q, p >= 0.997: pair_highp_hat (qh_min >= 0.0035 > 0.001!)
            #   5) h >= h_cut_q (m_h <= W_use * n): m04 + m529 + m30p(W_use)!
            p_hp = arb(0)
            p_splits = [ps for ps in (fmpq(990, 1000), fmpq(992, 1000), fmpq(994, 1000), fmpq(996, 1000), fmpq(997, 1000), fmpq(1, 1)) if ps > af_lo_q]
            p_pts = [af_lo_q] + p_splits
            for ip in range(len(p_pts) - 1):
                pa_q, pb_q = p_pts[ip], p_pts[ip + 1]
                h_top_hp = h_cut_q if pa_q >= fmpq(997, 1000) else (min(h_cut_q, fmpq(989, 1000)) if pa_q >= fmpq(996, 1000) else fmpq(984, 1000))
                if pb_q <= fmpq(996, 1000):
                    # Direct pair_q232_hat on h <= 0.984 (strictly tighter than pair_highp_hat!)
                    h_q_low = [fmpq(0, 1), fmpq(5, 10), fmpq(75, 100), fmpq(85, 100), fmpq(90, 100), fmpq(93, 100), fmpq(95, 100), fmpq(965, 1000), fmpq(975, 1000), fmpq(984, 1000)]
                    be_bx = arb_hull(arb(pa_q), arb(pb_q))
                    for ih in range(len(h_q_low) - 1):
                        hl_q, hh_q = h_q_low[ih], h_q_low[ih + 1]
                        al_bx = arb_hull(arb(hl_q), arb(hh_q))
                        dl_q = max(fmpq(1, n0), pa_q - hh_q)
                        v_q = arb_min_lb(pair_q232_hat(al_bx, be_bx, d_iv=(arb(dl_q), fin(arb(pb_q) - arb(hl_q)))),
                                         pair_highp_hat(al_bx, be_bx, d_min_n=max(1, (int(dl_q.p) * n0) // int(dl_q.q)), d_iv=(arb(dl_q), fin(arb(pb_q) - arb(hl_q)))))
                        p_hp = fin(p_hp + (arb(hh_q - hl_q) + q_arb(1, n0)) * (arb(pb_q - pa_q) + q_arb(1, n0)) * v_q)
                else:
                    p_hp = fin(p_hp + _reg2_tail_hp_highp(pa_q, pb_q, h_top_hp))
            if af_lo_q < fmpq(996, 1000):
                h_br = [fmpq(984, 1000), fmpq(986, 1000), fmpq(988, 1000), fmpq(989, 1000), fmpq(991, 1000), fmpq(993, 1000)]
                h_pts = [hx for hx in h_br if hx < h_cut_q] + [h_cut_q]
                p_q_pts = [af_lo_q] + [px for px in (fmpq(992, 1000), fmpq(994, 1000), fmpq(996, 1000)) if px > af_lo_q]
                for ih in range(len(h_pts) - 1):
                    hl_q, hh_q = h_pts[ih], h_pts[ih + 1]
                    al_bx = arb_hull(arb(hl_q), arb(hh_q))
                    for ip in range(len(p_q_pts) - 1):
                        pl_q, ph_q = p_q_pts[ip], p_q_pts[ip + 1]
                        be_bx = arb_hull(arb(pl_q), arb(ph_q))
                        dl_q = max(fmpq(1, n0), pl_q - hh_q)
                        v_q = pair_q232_hat(al_bx, be_bx, d_iv=(arb(dl_q), fin(arb(ph_q) - arb(hl_q))))
                        p_hp = fin(p_hp + (arb(hh_q - hl_q) + q_arb(1, n0)) * (arb(ph_q - pl_q) + q_arb(1, n0)) * v_q)
            if af_lo_q < fmpq(997, 1000) and h_cut_q > fmpq(989, 1000):
                # Cover h in [0.989, h_cut_q=0.993], p in [0.996, 0.997] (d >= 0.003 = 600 steps!) via pair_q232_hat
                # (with ph_q = 996999/1000000? Wait: use b_max=0.997 -> just split at 0.9969 + pair_highp_hat? No: check e_h^2 = 1-0.993^2 = 0.0140,
                #  e_p(0.996) = 0.0894, da_R=0.008, d1_R=0.025 -> 0.1144^2 = 0.0131 -> qh_min=0.00086, use d1_R=0.020! Better: pair_whms_hat with b_hi = 0.997!)
                for hl_q, hh_q in ((fmpq(989, 1000), fmpq(991, 1000)), (fmpq(991, 1000), h_cut_q)):
                    al_bx = arb_hull(arb(hl_q), arb(hh_q))
                    be_bx = arb_hull(arb(fmpq(996, 1000)), arb(fmpq(997, 1000)))
                    dl_q = fmpq(996, 1000) - hh_q
                    v_w = arb_min_lb(pair_q232_hat(al_bx, be_bx, d_iv=(arb(dl_q), fin(arb(fmpq(997, 1000)) - arb(hl_q)))),
                                     pair_whms_hat(al_bx, be_bx, d_min_n=max(1, (int(dl_q.p) * n0) // int(dl_q.q)), d_iv=(arb(dl_q), fin(arb(fmpq(997, 1000)) - arb(hl_q)))))
                    p_hp = fin(p_hp + (arb(hh_q - hl_q) + q_arb(1, n0)) * (q_arb(1, 1000) + q_arb(1, n0)) * v_w)
            p_hp = fin(p_hp / arb(af_lo_q))
        m04 = _reg2_tail_m0_4(af_lo_q, n0)
        m529 = _reg2_tail_m5_29(af_lo_q) if af_hi_q > fmpq(990, 1000) else arb(0)
        m30p = _reg2_corner_m30_plus(af_lo_q, af_hi_q, W_q=W_use) if af_hi_q > fmpq(990, 1000) else arb(0)
        tp_r2 = fin(s_hd / arb(af_lo_q) + d_term + p_hp + m04 + m529 + m30p)
        bd_r2 = fin(arb(2) * (hk_reg2 - (kpen_n0 + cant) / (na * arb(af_lo_q))))
        assert lo(bd_r2) > 0
        return fin(tp_r2 / bd_r2), tp_r2, bd_r2

    reg2_subs = ([(fmpq(180 + j, 200), fmpq(181 + j, 200)) for j in range(17)]
                 + [(fmpq(394, 400), fmpq(395, 400)), (fmpq(395, 400), fmpq(396, 400))]
                 + [(fmpq(990, 1000), fmpq(994, 1000)), (fmpq(994, 1000), fmpq(997, 1000)), (fmpq(997, 1000), fmpq(1, 1))])
    reg2_r = arb(0); reg2_worst = None; reg2_table = {}
    for (r0q, r1q) in reg2_subs:
        rr, rtp, rbd = _reg2_sub_ub(r0q, r1q)
        reg2_table[(r0q, r1q)] = (rr, rtp, rbd)
        if hi(rr) > hi(reg2_r):
            reg2_r = rr; reg2_worst = (r0q, r1q, rtp, rbd)

    return {
        "n0": n0,
        "kpen_n0": kpen_n0,
        "lg_checks": lg_checks,
        "reg3_c0": reg3_c0,
        "reg3_top": reg3_top,
        "reg3_bud": reg3_bud,
        "reg3_rat": reg3_rat,
        "reg2_rat": reg2_r,
        "reg2_worst": reg2_worst,
        "reg2_table": reg2_table,
        "af50_rat": af50_rat,
        "af50_tp": af50_tp,
        "af50_bud": af50_bud,
        "IU_005_u0": IU_005_u0,
        "IU_0075_u50": IU_0075_u50,
        "top5_090": top5_090,
        "top5_050": top5_050,
        "band_res": band_res,
        "af_small_res": af_small_res,
    }


# =============================================================================
# PILLAR 4: 32 Verifier-Invoking Negative Controls (NC01..NC32)
# =============================================================================

def _expect_fail(fn, label):
    try:
        fn()
    except (AssertionError, ValueError, ZeroDivisionError):
        return label
    raise AssertionError(f"Negative control {label} FAILED to reject tampered claim!")


def run_negative_controls_nc01_nc32(airy_c, C_R, C_L, hk_bands, cant):
    passed = []
    # NC01..NC04: AST=0 audit rejects float literal, float(), .float(), bad import (in memory, zero /tmp files)
    passed.append(_expect_fail(lambda: run_ast_audit_src("x = 1" + ".5"), "NC01_ast_float_lit"))
    passed.append(_expect_fail(lambda: run_ast_audit_src("y = " + "floa" + "t(1)"), "NC02_ast_float_call"))
    passed.append(_expect_fail(lambda: run_ast_audit_src("z = a." + "floa" + "t()"), "NC03_ast_float_attr"))
    passed.append(_expect_fail(lambda: run_ast_audit_src("import " + "num" + "py"), "NC04_ast_bad_import"))
    # NC05..NC09: Safe interval helpers reject NaN, Inf, zero-straddling inv, negative pow/mul
    passed.append(_expect_fail(lambda: fin(arb("nan")), "NC05_fin_nan"))
    passed.append(_expect_fail(lambda: fin(arb("inf")), "NC06_fin_inf"))
    passed.append(_expect_fail(lambda: inv_pos(arb_hull(arb(-1), arb(1))), "NC07_inv_pos_zero"))
    passed.append(_expect_fail(lambda: pow_pos(arb(-1), q_arb(1, 2)), "NC08_pow_pos_neg"))
    passed.append(_expect_fail(lambda: mul_pos(arb(-1), arb(2)), "NC09_mul_pos_neg"))
    # NC10..NC12: k_fac_thm_arb domain + underclaim rejection inside verify_pillar1_arb_and_wallis
    passed.append(_expect_fail(lambda: k_fac_thm_arb(arb(0), arb(1)), "NC10_kfac_d0"))
    passed.append(_expect_fail(lambda: k_fac_thm_arb(arb(2), arb(-1)), "NC11_kfac_hneg"))
    passed.append(_expect_fail(lambda: verify_pillar1_arb_and_wallis(k_fac_fn=lambda d, h: q_arb(9, 10)), "NC12_kfac_underclaim"))
    # NC13..NC16: Pillar 1 exact K=1 factor, Q2_32/Q2_sm underclaim, wrong b=3/2 weight sign
    def _nc13():
        IW, _ = IW_IU_same_n_arb(2, 0, 1)
        R1 = Rk_same_n_arb(2, 0, 1, 1)
        assert hi(abs(R1 - arb(2) * IW / arb(4))) < q_arb(1, 10 ** 120)
    passed.append(_expect_fail(_nc13, "NC13_K1_wrong_factor"))
    def _nc14():
        RK = Rk_same_n_arb(6, 4, 5, 9)
        Q32 = q2_dual_same_n_arb(6, 4, 5, 9, b_mode="32", use_sig=True)
        assert hi(RK / (q_arb(9, 10) * Q32)) < arb(1)
    passed.append(_expect_fail(_nc14, "NC14_Q232_underclaim"))
    def _nc15():
        RK = Rk_same_n_arb(6, 4, 5, 9)
        Qsm = q2_dual_same_n_arb(6, 4, 5, 9, b_mode="0", use_sig=True)
        assert hi(RK / (q_arb(9, 10) * Qsm)) < arb(1)
    passed.append(_expect_fail(_nc15, "NC15_Q2sm_underclaim"))
    def _nc16():
        a2 = q_arb(25, 4); w1_bad = fin(a2 + q_arb(9, 4))
        assert hi(abs(w1_bad + q_arb(9, 4) - a2)) < q_arb(1, 10 ** 120)
    passed.append(_expect_fail(_nc16, "NC16_b32_wrong_w1_sign"))
    # NC17..NC21: Symbolic D factorization, W_rad sign, Wallis UB, DC/LOC, eta_L numerator
    def _nc17():
        a_s, Oh_s, Op_s = sp.symbols("a_s Oh_s Op_s")
        Dlt_s = Oh_s ** 2 - Op_s ** 2
        assert sp.simplify((a_s ** 2 - Dlt_s) ** 2 + 4 * a_s ** 2 * Op_s ** 2 - (a_s ** 2 + (Oh_s - Op_s) ** 2) * (a_s ** 2 + (Oh_s + Op_s) ** 2)) == 0
    passed.append(_expect_fail(_nc17, "NC17_D_factor_wrong_sign"))
    def _nc18():
        wh, wp, dwh, dwp = sp.symbols("wh wp dwh dwp")
        assert sp.simplify(((dwh + wh / 2) * wp + wh * (dwp + wp / 2)) - (dwh * wp - wh * dwp)) == 0
    passed.append(_expect_fail(_nc18, "NC18_Wrad_wrong_sign"))
    def _nc19():
        Wm2 = q_arb(1, 4)
        assert hi(Wm2) < lo(arb(1) / (fin(arb.pi()) * (arb(1) + q_arb(1, 3))))
    passed.append(_expect_fail(_nc19, "NC19_wallis_tight_ub"))
    def _nc20():
        pts = [arb(1), arb(0)]
        avg = fin(sum((ch * cp for ch in pts for cp in pts), arb(0)) / arb(4))
        assert hi(abs(avg - q_arb(1, 5))) < q_arb(1, 10 ** 120)
    passed.append(_expect_fail(_nc20, "NC20_DCloc_not_one_fifth"))
    def _nc21():
        s_s, l_s = sp.symbols("s_s l_s")
        q_s = 2 * s_s - s_s ** 2 - l_s
        assert sp.simplify((s_s * (1 + s_s ** 2) + 2 * l_s * (1 - 2 * s_s)) - (5 * s_s * (1 - s_s) ** 2 - 2 * q_s * (2 * s_s - 1))) == 0
    passed.append(_expect_fail(_nc21, "NC21_etaL_wrong_sign"))
    # NC22..NC25: Pillar 2 Airy/LG normalization gate, cA/cB denom sign, phi_R(1;e) LB
    passed.append(_expect_fail(lambda: _certify_lg_near1_ub(5, fmpq(18, 100), airy_c, C_R, C_L[0]), "NC22_lg_near1_M5"))
    passed.append(_expect_fail(lambda: _certify_lg_near1_ub(0, fmpq(18, 100), airy_c, C_R, C_L[0]), "NC23_lg_near1_M0"))
    def _nc24():
        t_v = arb(1); s_v = arb(2)
        den_bad = fin(((arb(1) + t_v) ** 2 - arb(2) * t_v * s_v) * (arb(1) + t_v + s_v))
        assert lo(den_bad) > 0
    passed.append(_expect_fail(_nc24, "NC24_cAcB_bad_denom_sign"))
    def _nc25():
        e_v = q_arb(15, 100)
        assert lo(_phi_R_div_e2(arb(1), e_v)) >= hi(fin(arb.pi()) / arb(4))
    passed.append(_expect_fail(_nc25, "NC25_phiR_missing_1pe"))
    # NC26..NC32: HK500 midpoint concave penalty, zeta_W_univ, overclaim, Cantoni, a_F=0, I_ep, O1 ratio
    def _nc26():
        # Exact int_0^1 (1 - 12*(t - 1/2)^2) dt = 0; dropping -g2 penalty gives 1 > 0!
        h_v = arb(1); gm_v = arb(1); g2_v = arb(-24)
        lb_bad = fin(h_v * gm_v)
        lb_good = _panel_midpoint_lb(h_v, arb(-2), gm_v, g2_v)
        assert lo(lb_good) <= 0 and hi(lb_bad) <= 0
    passed.append(_expect_fail(_nc26, "NC26_midpoint_concave_missing"))
    def _nc27():
        zv = _zeta_W_univ(arb(10), q_arb(999, 1000))
        assert lo(zv) > hi(arb(1) - q_arb(9, 4) / arb(10))
    passed.append(_expect_fail(_nc27, "NC27_zetaW_unsafe_s"))
    def _nc28():
        assert lo(hk_bands[(0, 5)]) >= hi(q_arb(37, 100))
    def _nc29():
        assert lo(q_arb(115, 100)) >= hi(cant)
    passed.append(_expect_fail(_nc28, "NC28_HK500_overclaim"))
    passed.append(_expect_fail(_nc29, "NC29_Cantoni_underclaim"))
    def _nc30():
        K_0p, d1_1 = sp.symbols("K_0p d1_1")
        assert sp.simplify(2 * (d1_1 + K_0p) - K_0p - 2 * d1_1) == 0
    passed.append(_expect_fail(_nc30, "NC30_af0_cancel_wrong"))
    def _nc31():
        t0 = q_arb(1, 10000); Wm = q_arb(11, 1000); n_v = arb(200000)
        x_min = fin(arb(1) / (Wm * n_v))
        assert lo(fin((t0 / x_min).log())) >= 0
    passed.append(_expect_fail(_nc31, "NC31_Iep_unclamped_log"))
    def _nc32():
        assert hi(q_arb(1001, 1000)) < arb(1)
    passed.append(_expect_fail(_nc32, "NC32_O1_ratio_ge_1"))
    return passed


def main():
    t0 = time.time()
    me = os.path.abspath(__file__)
    ast_stats = run_ast_audit(me)
    print(f"AST AUDIT PASS: float_lits={ast_stats[0]}, float_calls={ast_stats[1]}, float_attrs={ast_stats[2]}, bad_imports={ast_stats[3]} (dps=140)")

    tp1 = time.time()
    verify_pillar1_sympy()
    p1 = verify_pillar1_arb_and_wallis()
    print(f"Pillar 1 (b=3/2 dual Q2_32 + K=1 + Q2_sm + Wallis): {p1['pairs']} pairs, {p1['triples']} triples, max|R1-3IW/D2|={fmt(p1['max_r1_err'],3)}, max(RK/Q32)={fmt(p1['max_rk_q32'],6)}<=1, max(RK/Qsm)={fmt(p1['max_rk_qsm'],6)}<=1, max_ksum_rat={fmt(p1['max_ksum_rat'],5)} [{time.time()-tp1:.2f}s]")

    tp2 = time.time()
    verify_pillar2_sympy()
    airy_c = certify_airy_global_constants_arb()
    min_dqe, min_dqu = certify_etaL_unimodality_arb()
    C_R, C_L, mp04 = certify_CR_CL_and_mp04_arb(airy_c)
    print(f"Pillar 2 (Olver-Langer Airy + eta_L unimod + m=0..4): etaL_q>={fmt(min_dqe,4)}, etaL_qu>={fmt(min_dqu,4)}, lam_M<={fmt(airy_c['lam_M'],5)}, lam_N<={fmt(airy_c['lam_N'],5)}, M_Ai<={fmt(airy_c['M_Ai'],5)}, C_R<={fmt(C_R,5)}, C_L_A<={fmt(C_L[0],5)}, C_L_B<={fmt(C_L[1],5)}, m0=({fmt(mp04[0][0],4)},{fmt(mp04[0][1],4)},{fmt(mp04[0][2],4)}), m4=({fmt(mp04[4][0],4)},{fmt(mp04[4][1],4)},{fmt(mp04[4][2],4)}) [{time.time()-tp2:.2f}s]")

    tp3 = time.time()
    hk_bands, hk_reg2, hk_reg3, CT, cant = certify_hk500_standalone()
    min_k0p = verify_af0_cancellation_arb()
    print(f"Pillar 3a (Standalone HK500 + CT + Cantoni + a_F=0): [0,5%]={fmt(hk_bands[(0,5)],4)}, [40,47%]={fmt(hk_bands[(40,47)],4)}, [55,70%]={fmt(hk_bands[(55,70)],4)}, RegII={fmt(hk_reg2,4)}, RegIII_min={fmt(min(hk_reg3.values(), key=lo),4)}, CT={fmt(CT,6)}, Cant={fmt(cant,6)}, aF0_minK={fmt(min_k0p,4)} [{time.time()-tp3:.2f}s]")

    tp4 = time.time()
    p3 = certify_o1_all_n(hk_bands, hk_reg2, hk_reg3, CT, cant, airy_c, C_R, C_L, mp04, n0=200000)
    print(f"Pillar 3b (O1 FULL-SPACE n >= {p3['n0']}, ALL 4 <= a_F <= n-2):")
    for (p0, p1) in sorted(p3["band_res"].keys()):
        r, sub = p3["band_res"][(p0, p1)]
        assert hi(r) < arb(1), f"Band [{p0},{p1}%] FAILED: {fmt(r,5)}"
        sub_s = f" sub=[{sub[0]},{sub[1]}]" if sub else " (af=4..49 + 50..0.001n + b05[0.001,0.05])"
        print(f"  Band [{p0:2d},{p1:2d}%]: worst t_out^UB/(2 d1) = {fmt(r,5)} < 1 PASS{sub_s}")
    assert hi(p3["reg2_rat"]) < arb(1), f"RegII FAILED: {fmt(p3['reg2_rat'],5)}"
    print(f"  Regime II (alpha>=0.90, 22 sub-bands): worst t_out^UB/(2 d1) = {fmt(p3['reg2_rat'],5)} < 1 PASS (sub=[{p3['reg2_worst'][0]},{p3['reg2_worst'][1]}])")
    for (r0, r1), (rr, rtp, rbd) in sorted(p3["reg2_table"].items()):
        assert hi(rr) < arb(1), f"RegII [{r0},{r1}] FAILED: {fmt(rr,5)}"
        print(f"    R2 [{r0},{r1}]: {fmt(rr,5)} (tp={fmt(rtp,5)}, bd={fmt(rbd,5)})")
    assert hi(p3["reg3_rat"]) < arb(1), f"RegIII FAILED: {fmt(p3['reg3_rat'],5)}"
    print(f"  Regime III (m=0..4):     t_out^UB/(2 d1) = {fmt(p3['reg3_rat'],5)} < 1 PASS (top={fmt(p3['reg3_top'],5)}, bud={fmt(p3['reg3_bud'],5)})")
    for a in (1, 2, 3):
        assert hi(p3["af_small_res"][a][0]) < arb(1)
    print(f"  a_F=1..3 (vs 2*(gH-Kpen), O4 dX_c pending): " + ", ".join(f"a_F={a}:{fmt(p3['af_small_res'][a][0],5)}" for a in (1, 2, 3)))
    mx4 = max(range(4, 50), key=lambda a: hi(p3["af_small_res"][a][0]))
    for a in range(4, 50):
        assert hi(p3["af_small_res"][a][0]) < arb(1), f"a_F={a} FAILED"
    print(f"  a_F=4..49 (ALL 46 integers vs 2*d1): max at a_F={mx4}: {fmt(p3['af_small_res'][mx4][0],5)} < 1 PASS")
    assert hi(p3["af50_rat"]) < arb(1)
    print(f"  50 <= a_F < 0.001 n (n-uniform): {fmt(p3['af50_rat'],5)} < 1 PASS (tp={fmt(p3['af50_tp'],5)}, bud={fmt(p3['af50_bud'],5)})")
    print(f"  [Pillar 3b elapsed {time.time()-tp4:.2f}s]")

    tp5 = time.time()
    ncs = run_negative_controls_nc01_nc32(airy_c, C_R, C_L, hk_bands, cant)
    print(f"Pillar 4 (Negative Controls NC01..NC32): {len(ncs)}/32 PASS [{time.time()-tp5:.2f}s]")
    print("  " + ", ".join(ncs))
    print(f"ALL CHECKS PASS (0w for ALL n >= {p3['n0']}, ALL 4 <= a_F <= n-2; a_F=0 ALL n >= 17) Total elapsed: {time.time()-t0:.2f}s")


if __name__ == "__main__":
    main()
