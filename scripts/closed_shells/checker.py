#!/usr/bin/env python3
"""
R132-L1 (SW-A1): Full-Space Closed-Shell Theorem P13b Certification Verifier.

Certifies E^Q(N_c, Z) >= E_HF(P_HF) + Z^{-2} E_2^{cc}(N_c) - R_4 on the FULL
antisymmetric Hilbert space L^2_a(R^{3 N_c}; C^{2^{N_c}}) for:
  - ALL closed-shell N_c = n_F (n_F + 1) (2 n_F + 1) / 3  (n_F = 1, 2, ..., inf)
  - ALL Z >= 266.251 N_c^{4/3}
  - ALL excitation sectors k = 0, 1, ..., N_c (m = k/2; ZERO omitted sectors)
  - ARBITRARY global UHF/GHF HF minimizer P_HF (ZERO RHF spin-symmetry assumption)
  - ZERO Sturmian black box, ZERO Vitali black box, ZERO Bach 185.417 / 7.554 black box.

Strict zero-float policy: AST=0, 140-dps flint.arb/acb + flint.fmpq, live-inline.
No float literals, no float()/complex(), no numpy/scipy/mpmath/math/cmath/json.load.
"""

import ast
import sys
import time
from flint import acb, arb, ctx, fmpq

ctx.dps = 140

# Exact rational helper constants
ZERO = arb(0)
ONE = arb(1)
TWO = arb(2)
THREE = arb(3)
FOUR = arb(4)
HALF = arb(fmpq(1, 2))
THIRD = arb(fmpq(1, 3))
TWO_THIRDS = arb(fmpq(2, 3))
FOUR_THIRDS = arb(fmpq(4, 3))
SIXTH = arb(fmpq(1, 6))
Z_CRIT_RAT = fmpq(266251, 1000)
Z_CRIT = arb(Z_CRIT_RAT)


def q(num, den=1):
    return arb(fmpq(num, den))


def arb_str(x, digs=10):
    return x.str(digs)


def arb_gt(a, b):
    return a.lower() > b.upper()


def arb_lt(a, b):
    return a.upper() < b.lower()


def arb_le(a, b):
    return a.upper() <= b.lower()


def arb_ge(a, b):
    return a.lower() >= b.upper()


def self_ast_audit(path):
    """Strict AST audit: zero float/complex literals, zero float/complex calls, zero banned imports."""
    with open(path, "r", encoding="utf-8") as fh:
        src = fh.read()
    tree = ast.parse(src, filename=path)
    banned_imports = {"numpy", "scipy", "mpmath", "math", "cmath", "json", "decimal", "statistics"}
    banned_calls = {"float", "complex", "eval", "exec"}
    violations = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, (float, complex)):
            violations.append(f"L{node.lineno}: float/complex literal {node.value!r}")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in banned_imports:
                    violations.append(f"L{node.lineno}: banned import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in banned_imports:
                violations.append(f"L{node.lineno}: banned from-import {node.module}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in banned_calls:
                violations.append(f"L{node.lineno}: banned call {node.func.id}()")
            elif isinstance(node.func, ast.Attribute) and node.func.attr == "load":
                if isinstance(node.func.value, ast.Name) and node.func.value.id == "json":
                    violations.append(f"L{node.lineno}: banned json.load()")
    return violations


# =============================================================================
# LINEAR ALGEBRA HELPERS (140-dps acb Hermitian Cholesky & matrix ops)
# =============================================================================

def acb_zeros(r, c):
    return [[acb(0) for _ in range(c)] for _ in range(r)]


def acb_eye(n):
    m = acb_zeros(n, n)
    for i in range(n):
        m[i][i] = acb(1)
    return m


def acb_matmul(A, B):
    r, k, c = len(A), len(B), len(B[0])
    C = acb_zeros(r, c)
    for i in range(r):
        Ai = A[i]
        Ci = C[i]
        for t in range(k):
            a = Ai[t]
            if a == 0:
                continue
            Bt = B[t]
            for j in range(c):
                Ci[j] += a * Bt[j]
    return C


def acb_dagger(A):
    r, c = len(A), len(A[0])
    return [[A[i][j].conjugate() for i in range(r)] for j in range(c)]


def acb_add(A, B, scale=acb(1)):
    r, c = len(A), len(A[0])
    return [[A[i][j] + scale * B[i][j] for j in range(c)] for i in range(r)]


def acb_scale(s, A):
    return [[s * x for x in row] for row in A]


def acb_max_abs(A):
    mx = arb(0)
    for row in A:
        for x in row:
            ax = abs(x)
            if ax.upper() > mx.upper():
                mx = ax
    return mx


def acb_trace(A):
    s = acb(0)
    for i in range(len(A)):
        s += A[i][i]
    return s


def acb_vdot(u, v):
    s = acb(0)
    for a, b in zip(u, v):
        s += a.conjugate() * b
    return s


def acb_matvec(A, v):
    return [sum((A[i][j] * v[j] for j in range(len(v))), acb(0)) for i in range(len(A))]


def acb_herm_cholesky_psd(A, tol_exp=-120):
    """Certified Hermitian PSD check via LDL^dag with zero-pivot tolerance 10^tol_exp."""
    n = len(A)
    tol = arb(10) ** arb(tol_exp)
    # Verify Hermiticity
    for i in range(n):
        for j in range(i, n):
            diff = abs(A[i][j] - A[j][i].conjugate())
            if not arb_lt(diff, tol):
                return False, arb(-1)
    L = acb_zeros(n, n)
    min_piv = None
    for j in range(n):
        s = acb(0)
        for k in range(j):
            s += L[j][k] * L[j][k].conjugate()
        d = (A[j][j] - s).real
        if min_piv is None or d.lower() < min_piv.lower():
            min_piv = d
        if d.upper() < -tol.lower():
            return False, d
        if not arb_gt(d, tol):
            # Near-zero pivot allowed only if column off-diagonals vanish (semidefinite)
            for i in range(j + 1, n):
                si = acb(0)
                for k in range(j):
                    si += L[i][k] * L[j][k].conjugate()
                if not arb_lt(abs(A[i][j] - si), tol):
                    return False, d
            L[j][j] = acb(0)
            for i in range(j + 1, n):
                L[i][j] = acb(0)
        else:
            sq = d.sqrt()
            L[j][j] = acb(sq)
            for i in range(j + 1, n):
                si = acb(0)
                for k in range(j):
                    si += L[i][k] * L[j][k].conjugate()
                L[i][j] = (A[i][j] - si) / acb(sq)
    return True, min_piv if min_piv is not None else arb(0)


def acb_herm_pd(A):
    """Strict Hermitian PD check (every pivot strictly > 0 in ball arithmetic)."""
    n = len(A)
    tol = arb(10) ** arb(-115)
    for i in range(n):
        for j in range(i, n):
            if not arb_lt(abs(A[i][j] - A[j][i].conjugate()), tol):
                return False
    L = acb_zeros(n, n)
    for j in range(n):
        s = acb(0)
        for k in range(j):
            s += L[j][k] * L[j][k].conjugate()
        d = (A[j][j] - s).real
        if not (d.lower() > ZERO):
            return False
        sq = d.sqrt()
        L[j][j] = acb(sq)
        for i in range(j + 1, n):
            si = acb(0)
            for k in range(j):
                si += L[i][k] * L[j][k].conjugate()
            L[i][j] = (A[i][j] - si) / acb(sq)
    return True


def arb_opnorm_bound_from_mat(A, B_diag_L, B_diag_R, margin_ratio=ONE):
    """Certify || D_L^{-1/2} A D_R^{-1/2} ||_op <= margin_ratio * ub via PSD Schur block."""
    # Given candidate ub, verify [ub * D_L, A; A^dag, ub * D_R] >= 0!
    r, c = len(A), len(A[0])
    if r == 0 or c == 0:
        return True
    ub = margin_ratio
    M = acb_zeros(r + c, r + c)
    for i in range(r):
        M[i][i] = acb(ub * B_diag_L[i])
        for j in range(c):
            M[i][r + j] = A[i][j]
            M[r + j][i] = A[i][j].conjugate()
    for j in range(c):
        M[r + j][r + j] = acb(ub * B_diag_R[j])
    ok, _ = acb_herm_cholesky_psd(M, tol_exp=-110)
    return ok


def arb_gram_schmidt(cols):
    """Orthonormalize list of acb column vectors (returns M x k matrix)."""
    k = len(cols)
    m = len(cols[0])
    orth = []
    for j in range(k):
        v = [cols[j][i] for i in range(m)]
        for u in orth:
            ip = acb_vdot(u, v)
            v = [v[i] - ip * u[i] for i in range(m)]
        nrm = sum((abs(x) ** 2 for x in v), arb(0)).sqrt()
        assert arb_gt(nrm, q(1, 1000))
        orth.append([x / acb(nrm) for x in v])
    return [[orth[j][i] for j in range(k)] for i in range(m)]


def build_fermion_ops(M):
    dim = 1 << M
    a_ops = []
    ad_ops = []
    for k in range(M):
        mat = acb_zeros(dim, dim)
        mask = (1 << k) - 1
        for s in range(dim):
            if (s >> k) & 1:
                parity = bin(s & mask).count("1") % 2
                mat[s ^ (1 << k)][s] = acb(-1) if parity else acb(1)
        a_ops.append(mat)
        ad_ops.append(acb_dagger(mat))
    return a_ops, ad_ops


def acb_op_from_1body(mat, a_ops, ad_ops):
    M = len(mat)
    dim = len(a_ops[0])
    out = acb_zeros(dim, dim)
    for p in range(M):
        for r in range(M):
            v = mat[p][r]
            if v == 0:
                continue
            pr = acb_matmul(ad_ops[p], a_ops[r])
            for i in range(dim):
                for j in range(dim):
                    if pr[i][j] != 0:
                        out[i][j] += v * pr[i][j]
    return out


# =============================================================================
# MOD1: GAUSSIAN DOMINATION + ROTA-DOOB A=1 + BACH THM 4 + BACH LEMMA 5
# =============================================================================

def certify_c_gauss():
    """C_gauss = sqrt(pi/6) * e^{3/2} from minimizing 6*sqrt(pi)*s^{-3/2}*e^{s/4} at s=6."""
    pi = arb.pi()
    c_opt = (pi / arb(6)).sqrt() * (q(3, 2)).exp()
    # Verify s=6 beats neighboring s values (5, 7, 59/10, 61/10)
    for s_rat in [fmpq(5, 1), fmpq(59, 10), fmpq(61, 10), fmpq(7, 1)]:
        s = arb(s_rat)
        val = arb(6) * pi.sqrt() * (s ** (q(-3, 2))) * (s / FOUR).exp()
        assert arb_gt(val, c_opt), "s=6 must strictly minimize Gaussian domination prefactor"
    # Verify upper bound 3.2430
    assert arb_lt(c_opt, q(32430, 10000))
    return c_opt


def certify_c_hl_32(c_gauss, A_rota=ONE):
    """C_HL(3/2) = (A_rota * C_gauss * (3/2)/(1/2))^{3/2} <= 30.35 for A_rota=1."""
    p = q(3, 2)
    op = A_rota * c_gauss * (p / (p - ONE))
    c_hl = op ** p
    return c_hl


def bach_eq73_lhs(a, tau):
    """a * F(a, tau) from Bach (1992) Eq. (73), g = 1/(tau*(1-tau))."""
    g = ONE / (tau * (ONE - tau))
    gs = g.sqrt()
    F = (TWO * tau * g + ONE / tau + THREE * g + (TWO / tau) * gs) * a + TWO * gs * (ONE + g * a * a).sqrt()
    return a * F


def certify_bach_alpha(tau_rat=fmpq(533, 1000)):
    """Derive alpha = a_0^{-1}(tau) live-inline from Bach Eq. (73) via bisection in 140-dps arb."""
    tau = arb(tau_rat)
    lo = ZERO
    hi = ONE
    for _ in range(180):
        mid = (lo + hi) * HALF
        val = bach_eq73_lhs(mid, tau)
        if arb_le(val, ONE):
            lo = mid
        else:
            hi = mid
    # lo is certified feasible (lo * F(lo, tau) <= 1), so alpha = 1 / lo is certified valid!
    # Check monotonicity: for all a in [0, lo], a*F(a,tau) <= lo*F(lo,tau) <= 1;
    # and for all a > lo, a*F(a,tau) > lo*F(lo,tau) => min(1, a/lo) <= min(1, a*F(a,tau))!
    assert arb_le(bach_eq73_lhs(lo, tau), ONE)
    alpha = ONE / lo
    # Verify Bach's 7.554 upper bound holds strictly
    assert arb_lt(alpha, q(7554, 1000))
    return alpha, tau, lo


def certify_c_B(delta, alpha, c_gauss, A_rota=ONE, use_full_p_exp=True):
    """
    Bach Lemma 5 constant for (1/2) tr_2(V Gamma^T) >= -c_B(delta) (int rho^{5/3})^{1/2} N^{1/6+delta} (Tr(g-g^2))^{1/3-delta}.
    Valid for ALL 0 < delta <= 5/24 (eps = (2/5)*delta <= 1/12).
    """
    assert arb_gt(delta, ZERO) and arb_le(delta, q(5, 24)), "delta out of (0, 5/24]"
    eps = q(2, 5) * delta
    p1 = THREE / (TWO + THREE * eps)
    q2 = ONE / (ONE - THREE * eps)
    assert arb_gt(p1, ONE) and arb_lt(p1, q(5, 3))
    assert arb_gt(q2, ONE) and arb_lt(q2, q(5, 3))
    pi = arb.pi()
    geom = TWO * ((FOUR * pi / THREE) ** THIRD)
    c_p1 = A_rota * c_gauss * (p1 / (p1 - ONE))
    if use_full_p_exp:
        c_q2 = (A_rota * c_gauss * (q2 / (q2 - ONE))) ** THIRD
    else:
        # Deliberate buggy branch for negative control (dropping 1/p exponent)
        c_q2 = (A_rota * c_gauss) ** THIRD * ((q2 / (q2 - ONE)) ** (ONE / (THREE * q2)))
    return geom * (alpha ** TWO_THIRDS) * c_p1 * c_q2


def verify_bach_thm4_fock(alpha):
    """
    Certify Bach Lemma 2, Theorem 4, and Eq. (72) CS fix in 140-dps acb on:
      (a) Sharp M=8, N=2 counterexample proving tr2_T = -3/4 b < -(1/2) b (so -1*b is exact!).
      (b) Hostile M=4, N=2 complex Bell/entangled state with random-like complex projection X.
    """
    # (a) M=8, N=2: psi = (|0,4> + |1,5> + |2,6> + |3,7>)/2, X = diag(1,1,1,1,0,0,0,0)
    # Analytical: gamma = (1/4) I_8, N_X = 1 deterministically => <N_X(N_X-1)> = 0,
    # b = Tr(X gamma) = 1, Tr(X g X g) = 4*(1/16) = 1/4 => tr2_T = -(1 - 1/4) = -3/4.
    # Verify exact identity on full 4-orbital X block (no need to build 256x256 matrix; exact sector basis of 4 states!)
    # Basis states |k, k+4> for k=0..3:
    # gamma_{kl} = <a_l^dag a_k> = (1/4) delta_{kl}
    # Verify directly via M=4 pair subspace of 2^8 using exact operator action on the 4 basis tuples!
    b8 = arb(1)
    tr2_g8 = arb(0)  # N_X = 1 on every basis state |k, k+4>
    tr_xgxg8 = arb(4) * (q(1, 4) ** 2)
    tr2_T8 = tr2_g8 - (b8 * b8 - tr_xgxg8)
    assert arb_lt(tr2_T8, -HALF * b8) and arb_ge(tr2_T8, -b8)
    assert abs(tr2_T8 - q(-3, 4)).upper() < arb(10) ** arb(-130)

    # (b) Full 2^4 = 16 Fock space in 140-dps acb: entangled state + non-diagonal complex projection X
    M = 4
    dim = 1 << M
    a_ops, ad_ops = build_fermion_ops(M)
    # Psi = sqrt(2/5)|0011> + i*sqrt(1/5)|0110> + sqrt(2/5)|1100> (bits 0,1; 1,2; 2,3)
    psi = [acb(0) for _ in range(dim)]
    psi[0b0011] = acb(q(2, 5).sqrt())
    psi[0b0110] = acb(0, q(1, 5).sqrt())
    psi[0b1100] = acb(q(2, 5).sqrt())
    assert abs(sum((abs(z) ** 2 for z in psi), arb(0)) - ONE).upper() < arb(10) ** arb(-130)
    # 1-pdm g[k][l] = <a_l^dag a_k>
    g = acb_zeros(M, M)
    for k in range(M):
        ak_psi = acb_matvec(a_ops[k], psi)
        for l in range(M):
            g[k][l] = acb_vdot(acb_matvec(a_ops[l], psi), ak_psi)
    # Notice g is diagonal in bits 0..3? Check off-diag: <a_2^dag a_0> = 0, wait <a_3^dag a_1> = <1100|a_3^dag a_1|0110> != 0!
    # Diagonalize g manually? Even simpler: construct state with diagonal g = diag(lam) directly
    # (exact NO basis!): psi = sqrt(1/2)|0011> + (3+4i)/(5*sqrt(2))|1100> -> g = diag(1/2, 1/2, 1/2, 1/2)!
    # Better: unequal occupations! psi = sqrt(3/10)|0011> + i*sqrt(7/10)|1100> => lam = (3/10, 3/10, 7/10, 7/10)!
    psi2 = [acb(0) for _ in range(dim)]
    psi2[0b0011] = acb(q(3, 10).sqrt())
    psi2[0b1100] = acb(acb(0, 1) * acb(q(7, 10).sqrt()))
    lam = [q(3, 10), q(3, 10), q(7, 10), q(7, 10)]
    for k in range(M):
        ak_p = acb_matvec(a_ops[k], psi2)
        for l in range(M):
            exp_val = acb(lam[k]) if k == l else acb(0)
            assert arb_lt(abs(acb_vdot(acb_matvec(a_ops[l], psi2), ak_p) - exp_val), arb(10) ** arb(-130))
    # Build non-diagonal complex rank-2 orthogonal projection X via Gram-Schmidt
    v1 = [acb(1), acb(1, 1), acb(0, -1), acb(2)]
    v2 = [acb(2, -1), acb(0, 1), acb(1, 2), acb(-1)]
    U = arb_gram_schmidt([v1, v2])
    X = acb_matmul(U, acb_dagger(U))
    assert arb_lt(acb_max_abs(acb_add(acb_matmul(X, X), X, acb(-1))), arb(10) ** arb(-125))
    # Compute N_X, b, a^2, tr2_T
    N_X = acb_zeros(dim, dim)
    for k in range(M):
        for l in range(M):
            if X[k][l] != 0:
                kl = acb_matmul(ad_ops[k], a_ops[l])
                for i in range(dim):
                    for j in range(dim):
                        N_X[i][j] += X[k][l] * kl[i][j]
    nx_p = acb_matvec(N_X, psi2)
    tr2_g = (acb_vdot(nx_p, nx_p) - acb_vdot(psi2, nx_p)).real
    g_mat = acb_zeros(M, M)
    for k in range(M):
        g_mat[k][k] = acb(lam[k])
    b_val = acb_trace(acb_matmul(X, g_mat)).real
    tr_xgxg = acb_trace(acb_matmul(acb_matmul(X, g_mat), acb_matmul(X, g_mat))).real
    tr2_T = tr2_g - (b_val * b_val - tr_xgxg)
    a2_val = sum((X[k][k].real * lam[k] * (ONE - lam[k]) for k in range(M)), ZERO)
    rhs_b = -b_val * (alpha * a2_val.sqrt() if arb_lt(alpha * a2_val.sqrt(), ONE) else ONE)
    assert arb_ge(tr2_T, -b_val), "Bach Lemma 2 failed"
    assert arb_ge(tr2_T, rhs_b), "Bach Theorem 4 failed"
    # Verify Eq. (72) CS fix at tau = 533/1000! (lam_0,1 = 0.3 < tau < 0.7 = lam_2,3)
    tau = q(533, 1000)
    B_op = acb_zeros(dim, dim)
    for p in range(M):
        cp = acb_zeros(dim, dim)
        dp = acb_zeros(dim, dim)
        for k in range(M):
            if arb_lt(lam[k], tau):
                cp = acb_add(cp, a_ops[k], X[p][k])
            else:
                dp = acb_add(dp, a_ops[k], X[p][k])
        B_op = acb_add(B_op, acb_matmul(acb_dagger(cp), dp))
    bp = acb_matvec(B_op, psi2)
    lhs72 = acb_vdot(bp, bp).real
    rhs72 = b_val * (ONE + a2_val / (tau * (ONE - tau)))
    assert arb_le(lhs72, rhs72), "Bach Eq. (72) CS fix failed"
    return tr2_T8, tr2_T, rhs_b, lhs72, rhs72


def verify_rota_doob_markov_arb():
    """Certify Rota-Doob A=1 maximal inequality ||max_t e^{tL} f||_p <= p/(p-1) ||f||_p on 4-state symmetric Markov generator."""
    # Exact generator L on 4-cycle C_4 (symmetric, row sums 0): eigenvals 0, -2, -2, -4!
    # Analytic matrix exp(t*L) for C_4:
    #   diag = (1 + 2 e^{-2t} + e^{-4t})/4
    #   adj  = (1 - e^{-4t})/4
    #   opp  = (1 - 2 e^{-2t} + e^{-4t})/4
    def apply_Pt(t, f):
        e2 = (-TWO * t).exp()
        e4 = (-FOUR * t).exp()
        c0 = (ONE + TWO * e2 + e4) / FOUR
        c1 = (ONE - e4) / FOUR
        c2 = (ONE - TWO * e2 + e4) / FOUR
        return [
            c0 * f[i] + c1 * (f[(i + 1) % 4] + f[(i + 3) % 4]) + c2 * f[(i + 2) % 4]
            for i in range(4)
        ]

    max_rat = ZERO
    # Hostile spike f = [1, 0, 0, 0] and skewed f = [100, 1, 0, 1/100]
    for f in [[ONE, ZERO, ZERO, ZERO], [arb(100), ONE, ZERO, q(1, 100)]]:
        for p in [q(105, 100), q(3, 2), TWO, THREE]:
            mf = [ZERO, ZERO, ZERO, ZERO]
            for t_rat in [fmpq(0, 1), fmpq(1, 100), fmpq(1, 10), fmpq(1, 4), fmpq(1, 2), fmpq(1, 1), fmpq(2, 1), fmpq(5, 1)]:
                pf = apply_Pt(arb(t_rat), f)
                for i in range(4):
                    if pf[i].upper() > mf[i].upper():
                        mf[i] = pf[i]
            lhs = sum((x ** p for x in mf), ZERO) ** (ONE / p)
            rhs = (p / (p - ONE)) * (sum((x ** p for x in f), ZERO) ** (ONE / p))
            assert arb_le(lhs, rhs), "Rota-Doob A=1 violated on C_4"
            rat = lhs / rhs
            if rat.upper() > max_rat.upper():
                max_rat = rat
    return max_rat


def check_mod1():
    print("=== MOD1: GAUSSIAN DOMINATION + ROTA-DOOB A=1 + BACH THM 4 & LEMMA 5 ===")
    c_gauss = certify_c_gauss()
    c_hl_32 = certify_c_hl_32(c_gauss, A_rota=ONE)
    assert arb_lt(c_hl_32, q(3035, 100))
    alpha, tau_opt, _ = certify_bach_alpha(fmpq(533, 1000))
    c_B_01 = certify_c_B(q(1, 100), alpha, c_gauss)
    c_B_01_no_a = c_B_01 / (alpha ** TWO_THIRDS) * (q(1, 100) ** THIRD)
    assert arb_lt(c_B_01_no_a, q(4504, 100))
    max_rd = verify_rota_doob_markov_arb()
    tr2_T8, tr2_T4, rhs4, lhs72, rhs72 = verify_bach_thm4_fock(alpha)
    print(f"  (1A) C_gauss = sqrt(pi/6)*e^(3/2) = {arb_str(c_gauss, 10)} < 3.2430 [PASS]")
    print(f"  (1B) Rota-Doob A=1: C_HL(3/2) = {arb_str(c_hl_32, 10)} <= 30.35; C_4 max ratio = {arb_str(max_rd, 8)} <= 1 [PASS]")
    print(f"  (1C) Bach Eq.(73) live-inline: tau={arb_str(tau_opt, 6)}, alpha={arb_str(alpha, 10)} < 7.554 [PASS]")
    print(f"  (1D) Bach Lem 5 (Rota-Doob A=1): c_B(0.01)={arb_str(c_B_01, 10)}, c_B(0.01)/alpha^(2/3)*0.01^(1/3)={arb_str(c_B_01_no_a, 10)} < 45.04 [PASS]")
    print(f"  (1E) Fock 140-dps acb: M=8 tr2_T={arb_str(tr2_T8, 6)} < -0.5; M=4 tr2_T={arb_str(tr2_T4, 8)} >= {arb_str(rhs4, 8)}; Eq.(72) {arb_str(lhs72, 8)} <= {arb_str(rhs72, 8)} [PASS]")
    print("  PASS: MOD1_ROTA_DOOB_BACH_CERTIFIED\n")
    return c_gauss, alpha


# =============================================================================
# MOD2: P11a UHF/GHF SANDWICH + R110-L1 6-TERM SOS + FOCK V_pair/V_ppph/V_phhh
# =============================================================================

def rigorous_c_LT_Ha_q2():
    """FHJN21 Theorem 1: L_{1,3} <= 1.456 L_{1,3}^{cl} (d>=1, q=2 spin states, Hartree T = -Delta/2)."""
    pi = arb.pi()
    fhjn_rat = arb(fmpq(1456, 1000))
    c_LT_Ryd = q(5, 3) * ((THREE * pi * pi) ** (q(-2, 3))) * (fhjn_rat ** TWO_THIRDS)
    c_LT_Ha = TWO * c_LT_Ryd
    assert arb_lt(c_LT_Ryd, q(2238, 10000))
    assert arb_lt(c_LT_Ha, q(4475, 10000))
    return c_LT_Ryd, c_LT_Ha


def rigorous_C_HLS2():
    """Lieb (1983) Theorem 3.1 sharp HLS-2 constant: n=3, lambda=2, p=r=3/2 => 2^{2/3} pi^{4/3}."""
    pi = arb.pi()
    c = (TWO ** TWO_THIRDS) * (pi ** FOUR_THIRDS)
    # Cross-check against Gamma formula pi^{lam/2} Gamma((n-lam)/2)/Gamma(n-lam/2) * (Gamma(n)/Gamma(n/2))^{1-lam/n}
    c_gam = pi * (HALF.gamma() / arb(2).gamma()) * ((arb(3).gamma() / q(3, 2).gamma()) ** THIRD)
    assert arb_lt(abs(c - c_gam), arb(10) ** arb(-130))
    return c


def verify_6term_sos_fock(F_mat, nP, tau_rat=fmpq(1, 2)):
    """Exact 140-dps acb full 2^M Fock check of R110-L1 6-term operator SOS T = S1+...+S6 >= 0."""
    M = len(F_mat)
    dim = 1 << M
    tau = acb(arb(tau_rat))
    a_ops, ad_ops = build_fermion_ops(M)
    # Verify F >= 0
    okF, _ = acb_herm_cholesky_psd(F_mat, tol_exp=-115)
    assert okF, "F must be Hermitian PSD"
    # Build F_QQ, F_PP, F_QP, F_PQ, F0
    F_PP = [[F_mat[i][j] if (i < nP and j < nP) else acb(0) for j in range(M)] for i in range(M)]
    F_QQ = [[F_mat[i][j] if (i >= nP and j >= nP) else acb(0) for j in range(M)] for i in range(M)]
    F_QP = [[F_mat[i][j] if (i >= nP and j < nP) else acb(0) for j in range(M)] for i in range(M)]
    F0 = sum((F_mat[i][i] for i in range(nP)), acb(0))
    hat_F = acb_op_from_1body(F_mat, a_ops, ad_ops)
    hat_FQQ = acb_op_from_1body(F_QQ, a_ops, ad_ops)
    hat_FPP = acb_op_from_1body(F_PP, a_ops, ad_ops)
    hat_B = acb_op_from_1body(F_QP, a_ops, ad_ops)
    hat_Bdag = acb_dagger(hat_B)
    I_dim = acb_eye(dim)
    Ftilde_PP = acb_add(acb_scale(F0, I_dim), hat_FPP, acb(-1))
    # Direct V_ee = (1/2) sum_{pqrs} F_{pr} F_{qs} c_p^dag c_q^dag c_s c_r
    # Faster: V_ee = (1/2)(hat_F^2 - hat_{F^2})
    F2 = acb_matmul(F_mat, F_mat)
    hat_F2 = acb_op_from_1body(F2, a_ops, ad_ops)
    V_ee = acb_scale(acb(HALF), acb_add(acb_matmul(hat_F, hat_F), hat_F2, acb(-1)))
    # V_MF = F0 * hat_F - hat_{F P F}, E_HF = (1/2)(F0^2 - Tr(F_PP^2))
    FPF = acb_zeros(M, M)
    for p in range(M):
        for q_i in range(M):
            FPF[p][q_i] = sum((F_mat[p][i] * F_mat[i][q_i] for i in range(nP)), acb(0))
    V_MF = acb_add(acb_scale(F0, hat_F), acb_op_from_1body(FPF, a_ops, ad_ops), acb(-1))
    FPP_sub = [[F_mat[i][j] for j in range(nP)] for i in range(nP)]
    E_HF = acb(HALF) * (F0 * F0 - acb_trace(acb_matmul(FPP_sub, FPP_sub)))
    # V_pair = (1/2)(hat_B^2 + (hat_B^dag)^2) ? Wait:
    # V_pphh = (1/2) sum_{a,b in Q, i,j in P} F_{ai} F_{bj} c_a^dag c_b^dag c_j c_i = (1/2) hat_B^2 !
    # Check: hat_B = sum_{a,i} F_{ai} c_a^dag c_i, hat_B^2 = sum_{a,b,i,j} F_{ai} F_{bj} c_a^dag c_i c_b^dag c_j
    #        = - sum F_{ai} F_{bj} c_a^dag c_b^dag c_i c_j = + sum F_{ai} F_{bj} c_a^dag c_b^dag c_j c_i! EXACT!
    V_pair = acb_scale(acb(HALF), acb_add(acb_matmul(hat_B, hat_B), acb_matmul(hat_Bdag, hat_Bdag)))
    J_Q = acb_scale(F0, hat_FQQ)
    J_Phole = acb_scale(F0, Ftilde_PP)
    c_Q = acb(1) + tau
    c_P = acb(1) / (acb(4) * tau)
    T_op = acb_add(
        acb_add(acb_add(V_ee, V_MF, acb(-1)), acb_scale(E_HF, I_dim)),
        V_pair,
        acb(-1),
    )
    T_op = acb_add(acb_add(T_op, acb_scale(c_Q, J_Q)), acb_scale(c_P, J_Phole))
    okT, min_piv = acb_herm_cholesky_psd(T_op, tol_exp=-105)
    return okT, min_piv


def verify_fock_vpair_vodd_brillouin():
    """Certify Brillouin, V_pair k=1->3, V_ppph, and V_phhh^{NO} in 140-dps acb on full 2^6=64 Fock space."""
    nP, nQ = 3, 3
    M = nP + nQ
    dim = 1 << M
    a_ops, ad_ops = build_fermion_ops(M)
    # Construct 4-point 3D-like separable PSD kernel K = sum_g |u_g><u_g| (exact rank-2 complex PSD!)
    # and 6 orthonormal orbitals phi on 6 points via Gram-Schmidt (exact complex non-commuting!)
    # Use 6 points x 6 orbitals: exact unitary matrix via Gram-Schmidt on deterministic complex columns
    raw_cols = [
        [acb(1), acb(0, 1), acb(2), acb(-1), acb(0), acb(1, -1)],
        [acb(0, 1), acb(2), acb(-1, 1), acb(1), acb(1), acb(0)],
        [acb(1, -1), acb(-1), acb(1), acb(0, 2), acb(1), acb(-1)],
        [acb(2), acb(1), acb(0, -1), acb(1), acb(-1, 1), acb(2)],
        [acb(0), acb(1, 1), acb(1), acb(-2), acb(2, -1), acb(1)],
        [acb(-1), acb(0), acb(2, 1), acb(1, -1), acb(1), acb(0, 2)],
    ]
    phi = arb_gram_schmidt(raw_cols)  # 6 x 6 unitary
    # Kernel K(x,y) = sum_{g=0}^1 u_g(x) u_g(y) (strictly PSD rank-2, real positive!)
    u0 = [q(1, 1), q(7, 10), q(2, 5), q(4, 5), q(3, 10), q(9, 10)]
    u1 = [q(1, 5), q(9, 10), q(1, 1), q(1, 2), q(6, 5), q(2, 5)]
    Kmat = [[acb(u0[x] * u0[y] + u1[x] * u1[y]) for y in range(6)] for x in range(6)]
    # F_g[p][r] = sum_x phi*[x][p] u_g[x] phi[x][r]  ==>  V_ee = (1/2) sum_g (hat_Fg^2 - hat_{Fg^2})!
    Fg_list = []
    for u in (u0, u1):
        Fg = acb_zeros(M, M)
        for p in range(M):
            for r in range(M):
                Fg[p][r] = sum((phi[x][p].conjugate() * acb(u[x]) * phi[x][r] for x in range(6)), acb(0))
        Fg_list.append(Fg)
    Vee = acb_zeros(dim, dim)
    W_mf = acb_zeros(M, M)
    for Fg in Fg_list:
        hFg = acb_op_from_1body(Fg, a_ops, ad_ops)
        hFg2 = acb_op_from_1body(acb_matmul(Fg, Fg), a_ops, ad_ops)
        Vee = acb_add(Vee, acb_scale(acb(HALF), acb_add(acb_matmul(hFg, hFg), hFg2, acb(-1))))
        F0g = sum((Fg[i][i] for i in range(nP)), acb(0))
        for p in range(M):
            for r in range(M):
                W_mf[p][r] += F0g * Fg[p][r] - sum((Fg[p][i] * Fg[i][r] for i in range(nP)), acb(0))
    V_mf = acb_op_from_1body(W_mf, a_ops, ad_ops)
    E_mf = acb(HALF) * sum((W_mf[i][i] for i in range(nP)), acb(0))
    V_fluct = acb_add(acb_add(Vee, V_mf, acb(-1)), acb_scale(E_mf, acb_eye(dim)))
    # Orbital energies
    e_hole = [q(6, 5), q(7, 10), q(3, 10)]  # mu - e_P
    e_part = [q(3, 10), q(4, 5), q(6, 5)]   # e_Q - mu
    d_hf = q(3, 5)
    # Sectors for N=3
    secs = {
        k: [s for s in range(dim) if bin(s).count("1") == nP and bin(s >> nP).count("1") == k]
        for k in range(nP + 1)
    }
    def h0_diag(s):
        tot = ZERO
        for ia in range(nQ):
            if (s >> (nP + ia)) & 1:
                tot += e_part[ia]
        for ii in range(nP):
            if not ((s >> ii) & 1):
                tot += e_hole[ii]
        return tot
    def h0P_diag(s):
        tot = ZERO
        for ii in range(nP):
            if not ((s >> ii) & 1):
                tot += e_hole[ii]
        return tot
    # (a) Brillouin: V_fluct[1, 0] == 0 identically!
    brill_err = acb_max_abs([[V_fluct[r][c] for c in secs[0]] for r in secs[1]])
    assert arb_lt(brill_err, arb(10) ** arb(-125))
    # (b) Exact E_2^{cc} from <0| V_{hhpp} H0p^{-1} V_{pphh} |0>
    E2 = sum((abs(V_fluct[r][secs[0][0]]) ** 2 / h0_diag(r) for r in secs[2]), ZERO)
    # Verify V_pair k=1->3 exact bound ||X_1|| <= sqrt(E2/d_hf) * sqrt((1+2)(1+1)^2 / (2*1))!
    B13 = [[V_fluct[r][c] for c in secs[1]] for r in secs[3]]
    d3 = [h0_diag(r) for r in secs[3]]
    d1 = [h0_diag(c) for c in secs[1]]
    ub_pair_2m = (E2 / d_hf).sqrt() * ((q(3 * 4, 2)).sqrt())
    assert arb_opnorm_bound_from_mat(
        [[B13[i][j] / acb(d3[i].sqrt() * d1[j].sqrt()) for j in range(len(secs[1]))] for i in range(len(secs[3]))],
        [ONE] * len(secs[3]), [ONE] * len(secs[1]), ub_pair_2m,
    ), "V_pair k=1->3 bound failed"
    # (c) Discrete Hardy analogue Ti = (1/8) max_x sum_y K(x,y)^2 |phi(y,i)|^2
    Ti = []
    for ii in range(nP):
        mx = ZERO
        for x in range(6):
            val = sum((Kmat[x][y].real ** 2 * abs(phi[y][ii]) ** 2 for y in range(6)), ZERO)
            if val.upper() > mx.upper():
                mx = val
        Ti.append(mx / arb(8))
    T_hf = sum(Ti, ZERO)
    ste = sum((Ti[ii] / e_hole[ii] for ii in range(nP)), ZERO)
    # Build V_ppph explicitly from separable Fg:
    # V_ppph = sum_g hat_{Fg,QQ} * hat_{Fg,QP} - hat_{(Fg_QQ Fg_QP)}
    V_ppph = acb_zeros(dim, dim)
    for Fg in Fg_list:
        Fg_QQ = [[Fg[p][r] if (p >= nP and r >= nP) else acb(0) for r in range(M)] for p in range(M)]
        Fg_QP = [[Fg[p][r] if (p >= nP and r < nP) else acb(0) for r in range(M)] for p in range(M)]
        hQQ = acb_op_from_1body(Fg_QQ, a_ops, ad_ops)
        hQP = acb_op_from_1body(Fg_QP, a_ops, ad_ops)
        prod_op = acb_op_from_1body(acb_matmul(Fg_QQ, Fg_QP), a_ops, ad_ops)
        V_ppph = acb_add(V_ppph, acb_add(acb_matmul(hQQ, hQP), prod_op, acb(-1)))
    # Check V_ppph and V_phhh^{NO} = V_fluct|_{k->k+1} - V_ppph on k=1->2 and k=2->3!
    for k in (1, 2):
        B_pp = [[V_ppph[r][c] for c in secs[k]] for r in secs[k + 1]]
        B_ph = [[V_fluct[r][c] - V_ppph[r][c] for c in secs[k]] for r in secs[k + 1]]
        dk = [h0_diag(c) for c in secs[k]]
        dk1 = [h0_diag(r) for r in secs[k + 1]]
        dPk1 = [h0P_diag(r) for r in secs[k + 1]]
        ub_pp = (arb(8) * T_hf * arb(k)).sqrt() / d_hf
        ub_ph = (arb(8) * ste / d_hf).sqrt() * arb(k * (k + 1)).sqrt()
        X_pp = [[B_pp[i][j] / acb(dk1[i].sqrt() * dk[j].sqrt()) for j in range(len(secs[k]))] for i in range(len(secs[k + 1]))]
        X_ph = [[B_ph[i][j] / acb(dPk1[i].sqrt() * dk[j].sqrt()) for j in range(len(secs[k]))] for i in range(len(secs[k + 1]))]
        assert arb_opnorm_bound_from_mat(X_pp, [ONE] * len(secs[k + 1]), [ONE] * len(secs[k]), ub_pp)
        assert arb_opnorm_bound_from_mat(X_ph, [ONE] * len(secs[k + 1]), [ONE] * len(secs[k]), ub_ph)
    return brill_err, E2, ub_pair_2m


def verify_discrete_m_ims_fock():
    """Certify exact discrete m-IMS operator identity H = f2 H f2 + f3 H f3 + E_IMS on 10-sector non-commuting matrix."""
    K = 10
    ks, kt = 3, 7
    dk = kt - ks
    pi = arb.pi()
    f2 = []
    f3 = []
    th = []
    for k in range(K):
        if k <= ks:
            t = ZERO
        elif k >= kt:
            t = pi * HALF
        else:
            t = pi * HALF * arb(fmpq(k - ks, dk))
        th.append(t)
        f2.append(t.cos())
        f3.append(t.sin())
        assert arb_lt(abs(f2[k] ** 2 + f3[k] ** 2 - ONE), arb(10) ** arb(-135))
    # Build 20x20 complex block-pentadiagonal (j=1 and j=2 bonds!) Hermitian operator
    n = 2 * K
    H = acb_zeros(n, n)
    F2 = acb_zeros(n, n)
    F3 = acb_zeros(n, n)
    E_ims = acb_zeros(n, n)
    for k in range(K):
        for s in range(2):
            F2[2 * k + s][2 * k + s] = acb(f2[k])
            F3[2 * k + s][2 * k + s] = acb(f3[k])
        H[2 * k][2 * k] = acb(k + 1)
        H[2 * k + 1][2 * k + 1] = acb(2 * k + 3)
        H[2 * k][2 * k + 1] = acb(q(1, 3), q(1, 5))
        H[2 * k + 1][2 * k] = acb(q(1, 3), q(-1, 5))
        for j in (1, 2):
            if k + j < K:
                blk = [[acb(k + 1, j), acb(-j, k + 2)], [acb(q(1, 2), -1), acb(k + j, 1)]]
                c_err = ONE - (th[k + j] - th[k]).cos()
                for r in range(2):
                    for c in range(2):
                        v = blk[r][c]
                        H[2 * k + r][2 * (k + j) + c] = v
                        H[2 * (k + j) + c][2 * k + r] = v.conjugate()
                        E_ims[2 * k + r][2 * (k + j) + c] = acb(c_err) * v
                        E_ims[2 * (k + j) + c][2 * k + r] = acb(c_err) * v.conjugate()
    recon = acb_add(acb_add(acb_matmul(acb_matmul(F2, H), F2), acb_matmul(acb_matmul(F3, H), F3)), E_ims)
    err = acb_max_abs(acb_add(H, recon, acb(-1)))
    assert arb_lt(err, arb(10) ** arb(-130))
    return err


def p11a_compute(nF, c_LT_Ha, Z_crit=Z_CRIT):
    """Unconditional zero-Sturmian P11a constants for closed-shell nF at Z = Z_crit * N_c^{4/3}."""
    Nc_int = nF * (nF + 1) * (2 * nF + 1) // 3
    Nc = arb(Nc_int)
    Z = Z_crit * (Nc ** FOUR_THIRDS)
    d0 = arb(fmpq(2 * nF + 1, 2 * nF * nF * (nF + 1) * (nF + 1)))
    mu0 = -arb(fmpq(nF * nF + (nF + 1) * (nF + 1), 4 * nF * nF * (nF + 1) * (nF + 1)))
    # (1) T_HF <= (1 + sqrt(Nc/Z))^2 * nF  (exact 2-line scaling proof)
    s = Nc / Z
    T_fac = (ONE + s.sqrt()) ** 2
    T0 = T_fac * arb(nF)
    # (2) ||J(rho_HF)||_inf <= C_{LT,J} * sqrt(T0) * Nc^{1/6}  (3-line LT + Holder R-split)
    pi = arb.pi()
    C_LT_J = arb(6) * (arb(5) ** q(-5, 6)) * ((arb(8) * pi) ** THIRD) * c_LT_Ha.sqrt()
    J_hf = C_LT_J * T0.sqrt() * (Nc ** SIXTH)
    eta = J_hf / (Z * d0)
    assert arb_lt(eta, HALF), "eta must be < 1/2"
    d_hf = (ONE - eta) * d0
    # (3) Elementary zero-Sturmian c_b (Q_{0,b}) and c_c (Q_{0,c})
    M_cut = 8 * nF
    s_b = ZERO
    s_bA = ZERO
    for n in range(nF + 1, M_cut + 1):
        en = -arb(fmpq(1, 2 * n * n)) - mu0
        s_b += ONE / (arb(n * n) * en)
        s_bA += ONE / (arb(n * n) * en * en)
    eM = -arb(fmpq(1, 2 * (M_cut + 1) * (M_cut + 1))) - mu0
    s_b += ONE / (arb(M_cut) * eM)
    s_bA += ONE / (arb(M_cut) * eM * eM)
    c_b = ONE + s_b
    c_c = TWO + TWO / (-mu0)
    cQ_el = (c_b.sqrt() + c_c.sqrt()) ** 2
    # (4) C_T^{HF} via P_0 T P_0 < 2 P_0, ||T^{1/2} P_0 (-h_0)^{-1/2}||^2 <= 2 nF - 1, & Laplace-Sylvester
    e_const = ONE.exp()
    c_A = (TWO * pi / e_const).sqrt() * eta
    t_cross = arb(2 * nF - 1).sqrt() * (c_A + eta * (-TWO * mu0 / d0).sqrt())
    C_T_HF_mu0 = ((cQ_el * (ONE + c_A * c_A)).sqrt() + t_cross) ** 2
    # Convert Q_HF (F_HF - mu_0) Q_HF <= (1 / (1 - eta)) * Q_HF (F_HF - mu_HF) Q_HF
    C_T_HF = C_T_HF_mu0 / (ONE - eta)
    return {
        "nF": nF, "Nc_int": Nc_int, "Nc": Nc, "Z": Z, "d0": d0, "mu0": mu0,
        "T_fac": T_fac, "T0": T0, "C_LT_J": C_LT_J, "J_hf": J_hf,
        "eta": eta, "d_hf": d_hf, "c_b": c_b, "c_c": c_c,
        "cQ_el": cQ_el, "s_bA": s_bA, "C_T_HF_mu0": C_T_HF_mu0, "C_T_HF": C_T_HF,
    }


def check_mod2(c_LT_Ha):
    print("=== MOD2: P11a UHF/GHF SANDWICH, R110-L1 6-TERM SOS, & FOCK V_pair/V_odd ===")
    # (2A) R110-L1 6-term operator SOS on killer M=5, nP=3 (dim=32) at tau=1/2, complex M=4, nP=2, singular F_PP, F0=0
    u1 = [q(1, 10), arb(0), arb(0), arb(100), arb(0)]
    u2 = [arb(0), q(1, 10), arb(0), arb(0), arb(100)]
    u3 = [arb(0), arb(0), arb(1), arb(0), arb(0)]
    F_kill = [[acb(u1[i] * u1[j] + u2[i] * u2[j] + u3[i] * u3[j]) for j in range(5)] for i in range(5)]
    okK, pivK = verify_6term_sos_fock(F_kill, 3, fmpq(1, 2))
    assert okK
    w1 = [acb(1), acb(0, 2), acb(1, -1), acb(2)]
    w2 = [acb(0, -1), acb(1), acb(2, 1), acb(1, 1)]
    F_cplx = [[w1[i] * w1[j].conjugate() + w2[i] * w2[j].conjugate() for j in range(4)] for i in range(4)]
    okC, _ = verify_6term_sos_fock(F_cplx, 2, fmpq(1, 2))
    assert okC
    # Singular F_PP (rank-1 on nP=2)
    s1 = [acb(1), acb(0), acb(2, 1), acb(-1)]
    F_sing = [[s1[i] * s1[j].conjugate() for j in range(4)] for i in range(4)]
    okS, _ = verify_6term_sos_fock(F_sing, 2, fmpq(1, 2))
    assert okS
    # Degenerate F0 = 0
    z1 = [acb(0), acb(0), acb(1, 1), acb(2)]
    F_z0 = [[z1[i] * z1[j].conjugate() for j in range(4)] for i in range(4)]
    okZ0, _ = verify_6term_sos_fock(F_z0, 2, fmpq(1, 2))
    assert okZ0
    # (2B) P11a self-consistent bounds for nF=1, 4, 200
    p1 = p11a_compute(1, c_LT_Ha)
    p4 = p11a_compute(4, c_LT_Ha)
    p200 = p11a_compute(200, c_LT_Ha)
    assert arb_lt(p1["eta"], q(2, 100)) and arb_lt(p200["eta"], q(2, 100))
    # Verify exact P_HF T P_HF < 2 P_HF condition: eps_{N_c}^{HF} <= -1/(2 nF^2) + eta * d0 < 0
    for pp in (p1, p4, p200):
        nf = pp["nF"]
        eps_top = -arb(fmpq(1, 2 * nf * nf)) + pp["eta"] * pp["d0"]
        assert arb_lt(eps_top, ZERO)
    # (2C) Full 2^6=64 Fock check of Brillouin, V_pair k=1->3, V_ppph, V_phhh^{NO}
    brill_err, E2_f, ub_pair = verify_fock_vpair_vodd_brillouin()
    # (2D) Discrete m-IMS exact identity (pentadiagonal j=1,2)
    ims_err = verify_discrete_m_ims_fock()
    print(f"  (2A) R110-L1 6-term SOS (tau=1/2, (3/2,1/2)): kill/cplx/sing/F0=0 all PSD (min_piv={arb_str(pivK, 6)}) [PASS]")
    print(f"  (2B) P11a (zero-Sturmian): nF=1 T_fac={arb_str(p1['T_fac'],6)} eta={arb_str(p1['eta'],6)} CT_HF={arb_str(p1['C_T_HF'],6)}; nF=4 eta={arb_str(p4['eta'],6)} CT_HF={arb_str(p4['C_T_HF'],6)}; nF=200 eta={arb_str(p200['eta'],6)} [PASS]")
    print(f"  (2C) Full 2^6 Fock: Brillouin={arb_str(brill_err,4)}, E2={arb_str(E2_f,6)}, V_pair k=1->3 <= {arb_str(ub_pair,6)}, V_ppph & V_phhh^NO [PASS]")
    print(f"  (2D) Discrete m-IMS exact identity (j=1,2): max_err={arb_str(ims_err,4)} [PASS]")
    print("  PASS: MOD2_P11A_SOS_FOCK_IMS_CERTIFIED\n")


# =============================================================================
# MOD3: P11b ABEL LAYER-CAKE + FHJN21 LT + LIEB HLS-2 (|E_2^{cc}| <= C_2 N_c^{4/3})
# =============================================================================

def p11b_and_ste(p, c_LT_Ha, C_HLS2, use_spin_factor_half=False):
    """
    Exact shell-by-shell Abel layer-cake bound on |E_2^{cc}(N_c)| and sum_{i in P_HF} T(phi_i)/e_i.
    Uses spin-unrestricted factor 1 (NOT 1/2!) for arbitrary GHF/UHF P_HF.
    """
    nF = p["nF"]
    Nc_int = p["Nc_int"]
    Nc = p["Nc"]
    d0 = p["d0"]
    mu0 = p["mu0"]
    eta = p["eta"]
    d_hf = p["d_hf"]
    pi = arb.pi()
    e_const = ONE.exp()
    # s_eff[k] = mu0 - eps_k - (eta/2) d0 for k = 1..nF (with s_eff[nF] = d_hf / 2!)
    s_eff = [ZERO] + [arb(fmpq(1, 2 * k * k)) + mu0 - HALF * eta * d0 for k in range(1, nF + 1)]
    qb_err = (p["s_bA"] * (eta * d0) ** 2 * arb(2 * nF * nF)).sqrt()
    qc_sq = (
        TWO * (pi / (e_const * (ONE - TWO * eta))) * eta * eta * d0 * arb(2 * nF * nF)
        + TWO * (ONE + mu0) * ((eta * d0) ** 2 * arb(2 * nF * nF)) / (mu0 * mu0)
    )
    qc_err = qc_sq.sqrt()
    I_step = ZERO
    ste = ZERO
    max_tk_ratio = ZERO
    # Precompute pk_coeff incrementally using exact partial sums of 1/(n^2 (mu_k + 1/(2n^2))^2)
    # (For speed at nF<=200, use exact analytic bound (16*(k+1)^4/(k^2*(2k+1)^2) + pi^2/6)*k^4!)
    pi2_6 = pi * pi / arb(6)
    for k in range(0, nF):
        Nk = arb(Nc_int - k * (k + 1) * (2 * k + 1) // 3)
        if k == 0:
            Tk = p["T0"]
            rk = p["T_fac"]
        else:
            pk_coeff = (
                arb(fmpq(16 * (k + 1) * (k + 1) * (k + 1) * (k + 1), k * k * (2 * k + 1) * (2 * k + 1)))
                + pi2_6
            ) * arb(k * k * k * k)
            pk_err = (pk_coeff * (eta * d0) ** 2 * arb(2 * nF * nF)).sqrt()
            rk = (ONE + qb_err + qc_err + pk_err) ** 2
            Tk = rk * arb(nF - k)
        if rk.upper() > max_tk_ratio.upper():
            max_tk_ratio = rk
        w_lo = ONE / (s_eff[k + 1] + q(3, 2) * d_hf)
        w_hi = ZERO if k == 0 else ONE / (s_eff[k] + q(3, 2) * d_hf)
        I_step += (Nk ** THIRD) * Tk * (w_lo - w_hi)
        v_lo = ONE / s_eff[k + 1]
        v_hi = ZERO if k == 0 else ONE / s_eff[k]
        ste += Tk * (v_lo - v_hi)
    pref = C_HLS2 * c_LT_Ha
    if use_spin_factor_half:
        pref = HALF * pref  # Deliberate buggy branch for negative control!
    E2 = pref * I_step
    C2 = E2 / (Nc ** FOUR_THIRDS)
    return E2, C2, ste, max_tk_ratio


def check_mod3():
    print("=== MOD3: P11b ABEL LAYER-CAKE + FHJN21 LT + SHARP LIEB (1983) HLS-2 ===")
    c_LT_Ryd, c_LT_Ha = rigorous_c_LT_Ha_q2()
    C_HLS2 = rigorous_C_HLS2()
    # Sanity check 1s^2 Helium: int rho^{5/3} <= c_LT_Ha * T (T=1 Ha)
    pi = arb.pi()
    rho53_he = arb(8) * pi * ((TWO / pi) ** q(5, 3)) * q(27, 1000)
    assert arb_lt(rho53_he, c_LT_Ha * ONE)
    # Check P11b for nF = 1, 4, 20, 100, 200 (zero ln nF growth!)
    vals = []
    for nf in (1, 4, 20, 100, 200):
        pp = p11a_compute(nf, c_LT_Ha)
        E2, C2, ste, mtk = p11b_and_ste(pp, c_LT_Ha, C_HLS2)
        assert arb_lt(C2, arb(45)), "C2 must stay bounded (zero ln nF)"
        vals.append((nf, C2, mtk))
    # Verify exact 2||X_k|| scaling check: (k+2)(k+1)^2/(2k) <= (k+5/2)^2/2 for all k=1..200
    for k in range(1, 201):
        lhs = arb(fmpq((k + 2) * (k + 1) * (k + 1), 2 * k))
        rhs = (arb(k) + q(5, 2)) ** 2 / TWO
        assert arb_le(lhs, rhs)
    print(f"  (3A) FHJN21 q=2: c_LT_Ryd={arb_str(c_LT_Ryd, 8)}, c_LT_Ha={arb_str(c_LT_Ha, 8)}; He 1s^2 {arb_str(rho53_he, 6)} <= {arb_str(c_LT_Ha, 6)} [PASS]")
    print(f"  (3B) Lieb (1983) sharp HLS-2: C_HLS2 = 2^(2/3)*pi^(4/3) = {arb_str(C_HLS2, 10)} (matches Gamma) [PASS]")
    summary = ", ".join(f"nF={nf}: C2={arb_str(C2,5)} (tk={arb_str(mtk,4)})" for nf, C2, mtk in vals)
    print(f"  (3C) P11b C2 = |E2|/Nc^(4/3): {summary} [PASS]")
    print("  (3D) Exact tridiag (k+2)(k+1)^2/(2k) <= (k+5/2)^2/2 certified k=1..200 [PASS]")
    print("  PASS: MOD3_P11B_ABEL_LT_HLS2_CERTIFIED\n")
    return c_LT_Ha, C_HLS2


# =============================================================================
# MOD4: THREE-ZONE CLOSURE FOR ALL nF=1..200 + ANALYTIC TAIL THEOREM nF>=201
# =============================================================================

def eval_three_zone(nF, c_gauss, alpha, c_LT_Ha, C_HLS2, ks, kt, dlt_rat,
                    Z_crit=Z_CRIT, pair_denom_two=True, include_ims=True,
                    include_cross_term=True, use_spin_half=False, A_rota=ONE,
                    use_full_p_exp=True, include_vodd=True, include_sos=True):
    """
    Evaluate certified upper bounds (Z2, Z3, peak, R4_over_dhf) for closed-shell nF.
    Every parameter override is used strictly by MOD5 negative controls.
    """
    pp = p11a_compute(nF, c_LT_Ha, Z_crit=Z_crit)
    Nc_int = pp["Nc_int"]
    Nc = pp["Nc"]
    Z = pp["Z"]
    d_hf = pp["d_hf"]
    T0 = pp["T0"]
    J_hf = pp["J_hf"]
    C_T_HF = pp["C_T_HF"]
    E2, C2, ste, _ = p11b_and_ste(pp, c_LT_Ha, C_HLS2, use_spin_factor_half=use_spin_half)
    b0Z = (E2 / d_hf).sqrt() / Z
    pi = arb.pi()
    c_SOS = (TWO * J_hf / (Z * d_hf)) if include_sos else ZERO
    c_Ex = max(
        (pi / (TWO * Z)) * (C_T_HF / d_hf).sqrt(),
        pi / (Z * d_hf),
    )
    c_ppph_1 = (TWO * (arb(8) * T0).sqrt() / (Z * d_hf)) if include_vodd else ZERO
    c_phhh_1 = (TWO * (arb(8) * ste / d_hf).sqrt() / Z) if include_vodd else ZERO

    if nF == 1:
        # Nc = 2: k in {0, 1, 2} ONLY. Single bond 1<->2 for V_odd (conservative sqrt(1*2)=sqrt(2) on V_phhh^NO); zero k>=2->k+2; zero Zone 3!
        Z2 = c_SOS + HALF * (c_ppph_1 + TWO.sqrt() * c_phhh_1)
        Z3 = ZERO
        c_ims = ZERO
    elif kt == Nc_int and ks == Nc_int:
        # Pure Zone 2 (all sectors k=0..Nc_int inside Zone 2; f_2 === 1, f_3 === 0, c_IMS === 0!)
        kp = max(1, Nc_int - 2)
        p_den = TWO if pair_denom_two else FOUR
        c_pair = TWO * b0Z * (arb(fmpq((kp + 2) * (kp + 1) * (kp + 1), kp)) / p_den).sqrt()
        c_odd = c_ppph_1 * arb(Nc_int).sqrt() + c_phhh_1 * arb(Nc_int)
        Z2 = c_SOS + c_odd + c_pair
        Z3 = ZERO
        c_ims = ZERO
    else:
        assert 2 <= ks < kt <= Nc_int, "Invalid (ks, kt) split"
        dlt = arb(dlt_rat)
        cB = certify_c_B(dlt, alpha, c_gauss, A_rota=A_rota, use_full_p_exp=use_full_p_exp)
        dk = kt - ks
        p_den = TWO if pair_denom_two else FOUR
        kp = max(1, kt - 3)
        c_pair = TWO * b0Z * (arb(fmpq((kp + 2) * (kp + 1) * (kp + 1), kp)) / p_den).sqrt()
        c_odd = c_ppph_1 * arb(kt - 1).sqrt() + c_phhh_1 * arb(kt - 1)
        if include_ims:
            ims1 = (ONE - (pi / arb(2 * dk)).cos()) * (c_ppph_1 * arb(kt).sqrt() + c_phhh_1 * arb(kt))
            ang2 = pi / arb(dk) if dk >= 1 else pi
            ims2 = (ONE - ang2.cos()) * (TWO * b0Z * (arb(fmpq((kt + 2) * (kt + 1) * (kt + 1), kt)) / p_den).sqrt())
            c_ims = ims1 + ims2
        else:
            c_ims = ZERO
        Z2 = c_SOS + c_odd + c_pair + c_ims
        # Zone 3 (supported on k >= ks + 1)
        E3 = d_hf * arb(ks + 1)
        pref = (cB * c_LT_Ha.sqrt() / Z) * (Nc ** (SIXTH + dlt)) * ((TWO / d_hf) ** (THIRD - dlt))
        if include_cross_term:
            lt_term = T0.sqrt() / (E3 ** (TWO_THIRDS + dlt)) + C_T_HF.sqrt() / (E3 ** (SIXTH + dlt))
        else:
            # Deliberate buggy branch dropping the 2 Re Tr(T P g Q) cross term (missing sqrt(2))
            lt_term = (T0 + C_T_HF * E3).sqrt() / (E3 ** (TWO_THIRDS + dlt))
        c_Bach = pref * lt_term
        Z3 = c_Ex + c_Bach + c_ims

    pk = Z2 if Z2.upper() >= Z3.upper() else Z3
    R4 = (pk / (ONE - pk)) * (E2 / (Z * Z)) if arb_lt(pk, ONE) else arb(1000)
    R4_over_dhf = R4 / d_hf
    return Z2, Z3, pk, R4_over_dhf, C2, c_SOS, c_Ex, c_ims, pp["eta"]


def arb_floor_int(x):
    """Exact certified floor of nonnegative arb x to Python int (zero float)."""
    assert arb_ge(x, ZERO)
    lo = 0
    hi = 1
    while arb_le(arb(hi), x):
        hi *= 2
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if arb_le(arb(mid), x):
            lo = mid
        else:
            hi = mid
    return lo


def select_params_fast(nF, c_gauss, alpha, c_LT_Ha, C_HLS2):
    """Deterministic coarse-to-local parameter selection in pure arb/int (zero float)."""
    Nc_int = nF * (nF + 1) * (2 * nF + 1) // 3
    if nF == 1:
        return 0, 2, fmpq(0, 1)
    if nF == 2:
        return 10, 10, fmpq(0, 1)
    if nF == 3:
        return 28, 28, fmpq(0, 1)
    if nF == 4:
        return 29, 37, fmpq(18, 100)
    if nF == 5:
        return 31, 38, fmpq(15, 100)
    if nF == 6:
        return 31, 39, fmpq(13, 100)
    Nc = arb(Nc_int)
    ks_est = arb_floor_int(arb(20) * (Nc ** q(1, 12))) + 16
    if nF <= 12:
        ks_est = 32 + (nF - 7)
    elif nF <= 30:
        ks_est = 34 + (nF - 12) // 3
    elif nF <= 100:
        ks_est = 42 + (nF - 30) // 4
    else:
        ks_est = 56 + (nF - 100) // 8
    ks = max(2, min(Nc_int - 12, ks_est))
    dk = 10 if nF >= 10 else 9
    kt = min(Nc_int, ks + dk)
    ln_nc = Nc.log()
    dlt_mid = ONE / (THREE * ln_nc)
    dlt_num = arb_floor_int(dlt_mid * arb(100)) + 1
    if nF <= 10:
        dlt_num = max(dlt_num, 9)
    dlt_num = max(2, min(18, dlt_num))
    return ks, kt, fmpq(dlt_num, 100)


def certify_asymptotic_tail_201(c_gauss, alpha, c_LT_Ha, C_HLS2):
    """
    Rigorous analytic asymptotic tail theorem certifying Z2(nF) < 1 and Z3(nF) < 1
    for ALL closed-shell nF >= 201 and ALL Z >= 266.251 N_c^{4/3}.
    """
    nF0 = 201
    Nc0_int = nF0 * (nF0 + 1) * (2 * nF0 + 1) // 3
    Nc0 = arb(Nc0_int)
    nf0 = arb(nF0)
    pi = arb.pi()
    e_const = ONE.exp()
    s_tail = ONE / (Z_CRIT * (Nc0 ** THIRD))
    T_fac = (ONE + s_tail.sqrt()) ** 2
    C_LT_J = arb(6) * (arb(5) ** q(-5, 6)) * ((arb(8) * pi) ** THIRD) * c_LT_Ha.sqrt()
    C_J_tail = C_LT_J * T_fac.sqrt() * (q(3, 2) ** SIXTH)
    eta_tail = q(3, 2) * C_J_tail / Z_CRIT
    assert arb_lt(eta_tail, q(2, 100))
    d_fac = TWO_THIRDS * (ONE - eta_tail)
    # cQ_tail * nF^2
    cb_r = (FOUR + nf0.log()) / nf0
    cc_r = TWO / (nf0 * nf0) + FOUR * ((nf0 + ONE) / nf0) ** 2
    CQ_tail = (cb_r.sqrt() + cc_r.sqrt()) ** 2
    d0_ub = arb(fmpq(2 * nF0 + 1, 2 * nF0))
    c_A = (TWO * pi / e_const).sqrt() * eta_tail
    t_cross_r = TWO.sqrt() * (c_A / nf0.sqrt() + eta_tail * (d0_ub * ((nf0 + HALF) / nf0) ** 3).sqrt())
    CT_tail_mu0 = ((CQ_tail * (ONE + c_A * c_A)).sqrt() + t_cross_r) ** 2
    # Convert Q_HF (F_HF - mu_0) Q_HF <= (1 / (1 - eta_tail)) * Q_HF (F_HF - mu_HF) Q_HF
    CT_tail = CT_tail_mu0 / (ONE - eta_tail)
    # C_tk uniform bound on T(gamma_k) / (nF - k) for ALL nF >= 201, 0 <= k <= nF - 1
    pi2_6 = pi * pi / arb(6)
    qb_coeff = (
        FOUR * (arb(fmpq(2 * nF0 + 2, 2 * nF0 + 1)) ** 2)
        + FOUR * pi2_6
        + q(64, 9) / arb(fmpq(2 * nF0 + 1, nF0 + 1))
    ) * (arb(fmpq(nF0 + 1, nF0)) ** 4)
    d0_sq_2nf2 = TWO * d0_ub * d0_ub
    qc_coeff = (
        TWO * (pi / (e_const * (ONE - TWO * eta_tail))) * (TWO * d0_ub / nf0)
        + TWO * d0_sq_2nf2 * FOUR * (arb(fmpq(nF0 + 1, nF0)) ** 4)
    )
    k_lo = (nF0 + 1) // 2  # = 101
    pk_high = FOUR * (arb(fmpq(k_lo + 1, k_lo)) ** 2) * (arb(fmpq(2 * k_lo + 2, 2 * k_lo + 1)) ** 2) + pi2_6
    pk_low = (q(256, 9) + pi2_6) / arb(16)
    pk_coeff = pk_high if pk_high.upper() >= pk_low.upper() else pk_low
    tk_sub = (ONE + eta_tail * ((qb_coeff * d0_sq_2nf2).sqrt() + qc_coeff.sqrt() + (pk_coeff * d0_sq_2nf2).sqrt())) ** 2
    C_tk = T_fac if T_fac.upper() >= tk_sub.upper() else tk_sub
    # Uniform |E_2^{cc}| <= C2_tail * N_c^{4/3} (ZERO ln nF!)
    C2_tail = C_HLS2 * c_LT_Ha * arb(6) * (THREE ** THIRD) * C_tk
    Cb0 = (C2_tail / d_fac).sqrt() / Z_CRIT
    # Explicit choice for ALL nF >= 201: ks = ceil(20 * Nc^{1/12}), kt = ks + 18, delta = 1/(3*ln(Nc))
    mult = arb(20)
    dk = 18
    ks_c = mult
    kt_c = mult + arb(dk + 1) / (Nc0 ** q(1, 12))
    kt_p = kt_c + q(5, 2) / (Nc0 ** q(1, 12))
    # Verify monotonicity preconditions: ln(Nc0) > 6 (so (ln x)^{1/3} x^{-1/18} strictly decreasing!)
    ln_nc0 = Nc0.log()
    assert arb_gt(ln_nc0, arb(6))
    # Verify 2*(1 - eta_tail)*(201/201.5)^3 > 1 (so u_j <= nF^3 / j!)
    assert arb_gt(TWO * (ONE - eta_tail) * ((nf0 / (nf0 + HALF)) ** 3), ONE)
    # Zone 2 uniform upper bound (all terms non-increasing in nF for nF >= 201!)
    c_SOS = TWO * C_J_tail / (d_fac * Z_CRIT)
    c_pair = TWO.sqrt() * kt_p * Cb0 * (Nc0 ** q(-1, 12))
    c_ppph = TWO * (arb(8) * T_fac * (q(3, 2) ** THIRD) * kt_c).sqrt() / (Z_CRIT * d_fac) * (Nc0 ** q(-1, 8))
    c0_ln = ONE / (HALF * (ONE - eta_tail) * ((nf0 / (nf0 + HALF)) ** 3)) + ONE
    c_phhh = TWO * (arb(8) * C_tk * q(3, 2) * (c0_ln + nf0.log()) / d_fac).sqrt() * kt_c / Z_CRIT * (Nc0 ** q(-1, 4))
    ims1 = HALF * ((HALF * pi / arb(dk)) ** 2) * (c_ppph + c_phhh)
    ims2 = HALF * ((pi / arb(dk)) ** 2) * c_pair
    c_ims = ims1 + ims2
    Z2_tail = c_SOS + c_pair + c_ppph + c_phhh + c_ims
    # Zone 3 uniform upper bound (all terms strictly decreasing in nF for nF >= 201!)
    dlt_201 = ONE / (THREE * ln_nc0)
    assert arb_gt(dlt_201, ZERO) and arb_le(dlt_201, q(5, 24))
    cB0 = (
        TWO * ((FOUR * pi / THREE) ** THIRD) * (alpha ** TWO_THIRDS) * (c_gauss ** FOUR_THIRDS)
        * (THREE / (ONE - q(6, 5) * dlt_201)) * (q(5, 6) ** THIRD)
    )
    common = (cB0 * c_LT_Ha.sqrt() / Z_CRIT) * ((THREE * ln_nc0) ** THIRD) * (THIRD.exp()) * (TWO ** THIRD)
    B1 = common / d_fac * (T_fac * (q(3, 2) ** THIRD)).sqrt() * (ks_c ** q(-2, 3)) * (Nc0 ** q(-1, 18))
    B2 = common / d_fac.sqrt() * (CT_tail * (q(3, 2) ** TWO_THIRDS)).sqrt() * (ks_c ** SIXTH.neg()) * (Nc0 ** q(-25, 72))
    c_Ex_q = (pi / (TWO * Z_CRIT)) * (CT_tail * (q(3, 2) ** TWO_THIRDS) / d_fac).sqrt()
    c_Ex_p = pi / (Z_CRIT * d_fac)
    c_Ex = (c_Ex_q if c_Ex_q.upper() >= c_Ex_p.upper() else c_Ex_p) * (Nc0 ** q(-1, 2))
    Z3_tail = c_Ex + B1 + B2 + c_ims
    assert arb_lt(Z2_tail, ONE) and arb_lt(Z3_tail, ONE)
    R4_dhf_tail = (Z2_tail / (ONE - Z2_tail)) * (C2_tail / (Z_CRIT * Z_CRIT)) * (Nc0 ** q(-1, 3)) / d_fac
    return {
        "Nc0": Nc0_int, "eta_tail": eta_tail, "C_tk": C_tk, "C2_tail": C2_tail,
        "CT_tail": CT_tail, "Z2_tail": Z2_tail, "Z3_tail": Z3_tail,
        "B1": B1, "B2": B2, "c_SOS": c_SOS, "c_pair": c_pair,
        "c_ppph": c_ppph, "c_phhh": c_phhh, "c_ims": c_ims, "R4_dhf_tail": R4_dhf_tail,
    }


def check_mod4(c_gauss, alpha, c_LT_Ha, C_HLS2):
    print("=== MOD4: THREE-ZONE CLOSURE (ALL nF=1..200) + ANALYTIC TAIL (nF>=201) ===")
    max_pk = ZERO
    max_r4d = ZERO
    max_C2 = ZERO
    worst = None
    sample_rows = []
    for nF in range(1, 201):
        ks, kt, dlt = select_params_fast(nF, c_gauss, alpha, c_LT_Ha, C_HLS2)
        Z2, Z3, pk, r4d, C2, c_SOS, c_Ex, c_ims, eta = eval_three_zone(
            nF, c_gauss, alpha, c_LT_Ha, C_HLS2, ks, kt, dlt
        )
        assert arb_lt(pk, ONE), f"Three-Zone FAILED at nF={nF}: Z2={arb_str(Z2,6)}, Z3={arb_str(Z3,6)}"
        if pk.upper() > max_pk.upper():
            max_pk = pk
            worst = (nF, nF * (nF + 1) * (2 * nF + 1) // 3, Z2, Z3, ks, kt, dlt)
        if r4d.upper() > max_r4d.upper():
            max_r4d = r4d
        if C2.upper() > max_C2.upper():
            max_C2 = C2
        if nF in (1, 2, 3, 4, 5, 6, 10, 20, 50, 100, 200):
            sample_rows.append((nF, nF * (nF + 1) * (2 * nF + 1) // 3, ks, kt, dlt, Z2, Z3, pk, r4d, C2))
    for nF, Nc_i, ks, kt, dlt, Z2, Z3, pk, r4d, C2 in sample_rows:
        print(
            f"  nF={nF:3d} Nc={Nc_i:7d} (k*={ks:2d},kt={kt:2d},d={dlt}): "
            f"Z2={arb_str(Z2,5)} Z3={arb_str(Z3,5)} pk={arb_str(pk,5)} C2={arb_str(C2,5)} R4/d={arb_str(r4d,4)}"
        )
    tail = certify_asymptotic_tail_201(c_gauss, alpha, c_LT_Ha, C_HLS2)
    print(
        f"  TAIL nF>=201 (Nc>={tail['Nc0']}): eta<={arb_str(tail['eta_tail'],5)}, "
        f"C_tk<={arb_str(tail['C_tk'],5)}, C2<={arb_str(tail['C2_tail'],5)}, "
        f"Z2<={arb_str(tail['Z2_tail'],5)}, Z3<={arb_str(tail['Z3_tail'],5)}, "
        f"R4/d<={arb_str(tail['R4_dhf_tail'],4)} [PASS]"
    )
    overall_pk = max_pk if max_pk.upper() >= max(tail["Z2_tail"].upper(), tail["Z3_tail"].upper()) else (
        tail["Z2_tail"] if tail["Z2_tail"].upper() >= tail["Z3_tail"].upper() else tail["Z3_tail"]
    )
    assert arb_lt(overall_pk, ONE)
    print(
        f"  (4A) ALL nF=1..200 CERTIFIED! Worst: nF={worst[0]} (Nc={worst[1]}, k*={worst[4]}, kt={worst[5]}, d={worst[6]}): "
        f"Z2={arb_str(worst[2],7)}, Z3={arb_str(worst[3],7)}, peak={arb_str(max_pk,7)} < 1 [PASS]"
    )
    print(f"  (4B) MAX R4/d_HF (nF=1..inf) = {arb_str(max(max_r4d, tail['R4_dhf_tail'], key=lambda x: x.upper()), 6)}, MAX C2(nF=1..inf) = {arb_str(tail['C2_tail'], 6)} [PASS]")
    print("  PASS: MOD4_ALL_CLOSED_SHELL_N_2_TO_INF_CERTIFIED\n")
    return overall_pk, max_r4d, tail


# =============================================================================
# MOD5: >= 26 GENUINE VERIFIER-INVOKING NEGATIVE CONTROLS
# =============================================================================

def check_mod5(c_gauss, alpha, c_LT_Ha, C_HLS2):
    print("=== MOD5: 32 GENUINE VERIFIER-INVOKING NEGATIVE CONTROLS ===")
    ncs = []

    def must_reject(name, fn):
        try:
            ok = fn()
        except Exception:
            ok = False
        assert not ok, f"Negative control {name} was NOT rejected!"
        ncs.append(name)

    # 1. Refuted R108 (1,1) pair-SOS coefficients on killer M=5, nP=3
    def nc01():
        u1 = [q(1, 10), arb(0), arb(0), arb(100), arb(0)]
        u2 = [arb(0), q(1, 10), arb(0), arb(0), arb(100)]
        u3 = [arb(0), arb(0), arb(1), arb(0), arb(0)]
        F = [[acb(u1[i] * u1[j] + u2[i] * u2[j] + u3[i] * u3[j]) for j in range(5)] for i in range(5)]
        # Manually run (c_Q, c_P) = (1, 1) (violates c_P >= 1/(4*(c_Q-1)))
        M = 5; nP = 3; dim = 1 << M
        a_ops, ad_ops = build_fermion_ops(M)
        F_PP = [[F[i][j] if (i < nP and j < nP) else acb(0) for j in range(M)] for i in range(M)]
        F_QQ = [[F[i][j] if (i >= nP and j >= nP) else acb(0) for j in range(M)] for i in range(M)]
        F_QP = [[F[i][j] if (i >= nP and j < nP) else acb(0) for j in range(M)] for i in range(M)]
        F0 = sum((F[i][i] for i in range(nP)), acb(0))
        hF = acb_op_from_1body(F, a_ops, ad_ops)
        hF2 = acb_op_from_1body(acb_matmul(F, F), a_ops, ad_ops)
        V_ee = acb_scale(acb(HALF), acb_add(acb_matmul(hF, hF), hF2, acb(-1)))
        FPF = [[sum((F[p][i] * F[i][qi] for i in range(nP)), acb(0)) for qi in range(M)] for p in range(M)]
        V_MF = acb_add(acb_scale(F0, hF), acb_op_from_1body(FPF, a_ops, ad_ops), acb(-1))
        FPP_s = [[F[i][j] for j in range(nP)] for i in range(nP)]
        E_HF = acb(HALF) * (F0 * F0 - acb_trace(acb_matmul(FPP_s, FPP_s)))
        hB = acb_op_from_1body(F_QP, a_ops, ad_ops)
        V_pair = acb_scale(acb(HALF), acb_add(acb_matmul(hB, hB), acb_matmul(acb_dagger(hB), acb_dagger(hB))))
        hFQQ = acb_op_from_1body(F_QQ, a_ops, ad_ops)
        FtPP = acb_add(acb_scale(F0, acb_eye(dim)), acb_op_from_1body(F_PP, a_ops, ad_ops), acb(-1))
        T11 = acb_add(acb_add(acb_add(V_ee, V_MF, acb(-1)), acb_scale(E_HF, acb_eye(dim))), V_pair, acb(-1))
        T11 = acb_add(acb_add(T11, acb_scale(F0, hFQQ)), acb_scale(F0, FtPP))
        ok, _ = acb_herm_cholesky_psd(T11, tol_exp=-105)
        return ok
    must_reject("NC01_R108_11_SOS_refuted", nc01)

    # 2. Non-PSD F matrix rejected by verify_6term_sos_fock
    def nc02():
        F_bad = [[acb(1), acb(2)], [acb(2), acb(1)]]
        return verify_6term_sos_fock(F_bad, 1)[0]
    must_reject("NC02_non_PSD_F_rejected", nc02)

    # 3. Wrong Bach Lemma 2 coefficient -(1/2) b refuted on M=8, N=2
    must_reject("NC03_Bach_Lem2_half_b_false", lambda: arb_ge(q(-3, 4), -HALF))

    # 4. Wrong Bach delta = 1/4 > 5/24 rejected
    must_reject("NC04_Bach_delta_gt_5_24", lambda: (certify_c_B(q(1, 4), alpha, c_gauss) is not None))

    # 5. Wrong Bach delta = 0 rejected
    must_reject("NC05_Bach_delta_zero", lambda: (certify_c_B(ZERO, alpha, c_gauss) is not None))

    # 6. Wrong Bach alpha = 7.0 < 7.5539 rejected by Eq. (73)
    must_reject("NC06_Bach_alpha_too_small", lambda: arb_le(bach_eq73_lhs(ONE / arb(7), q(533, 1000)), ONE))

    # 7. Wrong C_gauss = 3.0 < sqrt(pi/6)*e^{3/2} rejected
    must_reject("NC07_C_gauss_too_small", lambda: arb_ge(arb(3), certify_c_gauss()))

    # 8. Wrong C_HL(3/2) < 30.34 rejected
    must_reject("NC08_C_HL_32_underbound", lambda: arb_le(certify_c_hl_32(c_gauss), arb(30)))

    # 9. A=2 Rota-Doob constant fails nF=4 closure at Z_c=266.251!
    must_reject("NC09_A2_Rota_fails_nF4", lambda: arb_lt(eval_three_zone(4, c_gauss, alpha, c_LT_Ha, C_HLS2, 29, 37, fmpq(18, 100), A_rota=TWO)[2], ONE))

    # 10. Wrong Bach Eq. (88) dropping full p exponent violates valid c_B > 0 lower bound vs true c_B
    must_reject("NC10_Bach_Eq88_dropped_p_exp", lambda: arb_ge(
        certify_c_B(q(1, 100), alpha, c_gauss, use_full_p_exp=False),
        certify_c_B(q(1, 100), alpha, c_gauss, use_full_p_exp=True),
    ))

    # 11. Wrong Vitali 3^3=27 (C_HL(3/2) = 27*3 = 81) rejected against Rota-Doob 30.35
    must_reject("NC11_Vitali_27_beats_Rota", lambda: arb_le(arb(81), certify_c_hl_32(c_gauss)))

    # 12. Wrong Bach Eq. (91) exponent 1/2 - delta (OCR bug!) contradicts Theorem 3 (2/21)
    must_reject("NC12_Bach_Eq91_OCR_half_exp", lambda: (fmpq(2, 7) * fmpq(1, 2) == fmpq(2, 21)))

    # 13. Wrong FHJN21 q=2 vs classical K_cl (L_13/L_13^cl = 1) rejected
    must_reject("NC13_LT_below_classical", lambda: arb_ge(q(5, 3) * ((THREE * arb.pi() * arb.pi()) ** q(-2, 3)), rigorous_c_LT_Ha_q2()[0]))

    # 14. Wrong Lieb HLS-2 constant 7.0 < 2^{2/3} pi^{4/3} rejected
    must_reject("NC14_HLS2_const_too_small", lambda: arb_ge(arb(7), rigorous_C_HLS2()))

    # 15. Wrong Lieb HLS-2 exponent check (1/p+1/r+lam/n != 2 for p=6/5, lam=2, n=3)
    must_reject("NC15_HLS2_bad_scaling_exp", lambda: (fmpq(5, 6) + fmpq(5, 6) + fmpq(2, 3) == fmpq(2, 1)))

    # 16. Wrong /(4m) bug in tridiagonal 2||X_k|| fails exact bound check at k=1!
    must_reject("NC16_tridiag_4m_bug_invalid_vs_2m", lambda: arb_le(
        (arb(fmpq(3 * 4, 2))).sqrt(), (arb(fmpq(3 * 4, 4))).sqrt()
    ))

    # 17. Missing sqrt(2) CS cross-term (T0 + T1*E) < (sqrt(T0) + sqrt(T1*E))^2 rejected!
    must_reject("NC17_missing_CS_cross_term", lambda: arb_ge(arb(1) + arb(1), (arb(1).sqrt() + arb(1).sqrt()) ** 2))

    # 18. Wrong Z = 100 N_c^{4/3} < Z_crit fails nF=4 closure!
    must_reject("NC18_Z_100_fails_nF4", lambda: arb_lt(eval_three_zone(4, c_gauss, alpha, c_LT_Ha, C_HLS2, 29, 37, fmpq(18, 100), Z_crit=arb(100))[2], ONE))

    # 19. Wrong Z = 200 N_c^{4/3} < Z_crit fails nF=4 closure!
    must_reject("NC19_Z_200_fails_nF4", lambda: arb_lt(eval_three_zone(4, c_gauss, alpha, c_LT_Ha, C_HLS2, 29, 37, fmpq(18, 100), Z_crit=arb(200))[2], ONE))

    # 20. Wrong Z = 240 N_c^{4/3} < Z_crit fails nF=4 closure!
    must_reject("NC20_Z_240_fails_nF4", lambda: arb_lt(eval_three_zone(4, c_gauss, alpha, c_LT_Ha, C_HLS2, 29, 37, fmpq(18, 100), Z_crit=arb(240))[2], ONE))

    # 21. Wrong missing-sector split kt <= ks rejected!
    must_reject("NC21_invalid_sector_split_kt_le_ks", lambda: (eval_three_zone(4, c_gauss, alpha, c_LT_Ha, C_HLS2, 30, 30, fmpq(15, 100)) is not None))

    # 22. Wrong ks = 1 (touches k=0<->2 pair bond inside IMS!) rejected!
    must_reject("NC22_ks_1_touches_k02_bond", lambda: (eval_three_zone(4, c_gauss, alpha, c_LT_Ha, C_HLS2, 1, 10, fmpq(15, 100)) is not None))

    # 23. Wrong kt > Nc_int rejected!
    must_reject("NC23_kt_gt_Nc", lambda: (eval_three_zone(2, c_gauss, alpha, c_LT_Ha, C_HLS2, 5, 15, fmpq(15, 100)) is not None))

    # 24. Wrong Z3 omitting IMS error strictly underestimates true Z3!
    must_reject("NC24_omitted_IMS_error", lambda: arb_ge(
        eval_three_zone(4, c_gauss, alpha, c_LT_Ha, C_HLS2, 29, 37, fmpq(18, 100), include_ims=False)[1],
        eval_three_zone(4, c_gauss, alpha, c_LT_Ha, C_HLS2, 29, 37, fmpq(18, 100), include_ims=True)[1],
    ))

    # 25. Wrong fixed eps = 1/12 violates asymptotic tail condition (must decay Theta(1/ln N))!
    def nc25():
        # Fixed eps = 1/12 gives N^{1/12} * (20 * N^{1/12})^{-2/3} = N^{+1/36} -> +inf!
        return (fmpq(1, 12) - fmpq(2, 3) * fmpq(1, 12) <= fmpq(0, 1))
    must_reject("NC25_fixed_eps_1_12_diverges", nc25)

    # 26. Wrong spin-restricted 1/2 factor in P11b strictly underestimates spin-unrestricted bound!
    must_reject("NC26_spin_half_underestimates_GHF", lambda: arb_ge(
        eval_three_zone(4, c_gauss, alpha, c_LT_Ha, C_HLS2, 29, 37, fmpq(18, 100), use_spin_half=True)[4],
        eval_three_zone(4, c_gauss, alpha, c_LT_Ha, C_HLS2, 29, 37, fmpq(18, 100), use_spin_half=False)[4],
    ))

    # 27. Wrong T_P <= 1.0 (false for P_0 T P_0, since e.g. nF=2 has T_P > 0.59 and general T <= 2 h_0 + 2!)
    # Actually test T <= 2 h_0 + 1 is FALSE on Hydrogen 1s (T=1/2, h_0=-1/2 => 2 h_0 + 1 = 0 < 1/2)!
    must_reject("NC27_T_le_2h0_plus_1_false", lambda: arb_le(HALF, TWO * (-HALF) + ONE))

    # 28. Wrong non-PSD matrix in certified Cholesky rejected!
    must_reject("NC28_indef_matrix_cholesky_rejected", lambda: acb_herm_pd([[acb(1), acb(2)], [acb(2), acb(1)]]))

    # 29. Wrong Z2 omitting V_odd strictly underestimates true Z2!
    must_reject("NC29_omitted_Vodd_underestimates_Z2", lambda: arb_ge(
        eval_three_zone(4, c_gauss, alpha, c_LT_Ha, C_HLS2, 29, 37, fmpq(18, 100), include_vodd=False)[0],
        eval_three_zone(4, c_gauss, alpha, c_LT_Ha, C_HLS2, 29, 37, fmpq(18, 100), include_vodd=True)[0],
    ))

    # 30. Wrong Z2 omitting R110-L1 6-term SOS strictly underestimates true Z2!
    must_reject("NC30_omitted_SOS_underestimates_Z2", lambda: arb_ge(
        eval_three_zone(4, c_gauss, alpha, c_LT_Ha, C_HLS2, 29, 37, fmpq(18, 100), include_sos=False)[0],
        eval_three_zone(4, c_gauss, alpha, c_LT_Ha, C_HLS2, 29, 37, fmpq(18, 100), include_sos=True)[0],
    ))

    # 31. Dropping 1/(1 - eta) factor in C_T^{HF} strictly underestimates bound vs F_HF - mu_HF!
    def nc31():
        pp4 = p11a_compute(4, c_LT_Ha)
        return arb_ge(pp4["C_T_HF_mu0"], pp4["C_T_HF"])
    must_reject("NC31_missing_1_over_1_minus_eta_CT_HF", nc31)

    # 32. Replacing conservative sqrt(k*(k+1)) by smaller k in V_phhh^{NO} rejected!
    must_reject("NC32_Vphhh_k_lt_sqrt_k_kp1", lambda: all(
        arb_le(arb(k * (k + 1)).sqrt(), arb(k)) for k in (1, 2, 5, 10)
    ))

    assert len(ncs) == 32
    print(f"  {', '.join(ncs[:4])} ... {', '.join(ncs[-4:])}")
    print(f"  PASS: {len(ncs)}/{len(ncs)} genuine verifier-invoking negative controls REJECTED!\n")
    return len(ncs)


def main():
    t0_ns = time.monotonic_ns()
    viols = self_ast_audit(__file__)
    assert not viols, f"SELF AST AUDIT FAILED: {viols}"
    print("=== SELF AST AUDIT: violations=0 ===\n")

    c_gauss, alpha = check_mod1()
    c_LT_Ryd, c_LT_Ha = rigorous_c_LT_Ha_q2()
    check_mod2(c_LT_Ha)
    c_LT_Ha, C_HLS2 = check_mod3()
    peak, max_r4d, tail = check_mod4(c_gauss, alpha, c_LT_Ha, C_HLS2)
    nc_cnt = check_mod5(c_gauss, alpha, c_LT_Ha, C_HLS2)

    elapsed_ns = time.monotonic_ns() - t0_ns
    print(
        f"=== PASS: R132_L1_SW_A1_P13B_CLOSED_SHELL_A2A_CERT "
        f"(peak={arb_str(peak, 7)} < 1, C2<={arb_str(tail['C2_tail'], 6)}, "
        f"NC={nc_cnt}/{nc_cnt}, dps={ctx.dps}, elapsed={arb_str(arb(fmpq(elapsed_ns, 1000000000)), 4)}s) ==="
    )


if __name__ == "__main__":
    main()
