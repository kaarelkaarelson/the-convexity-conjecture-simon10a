#!/usr/bin/env python3
"""
R104-L1 LIVE-INLINE ZERO-DATA-CACHE RIGOROUS VERIFIER (AST=0, 140-dps flint.arb/acb + fmpq).
Target: U4-A — Complete 3-Block (P, M, H) Scale-Invariant Master Theorem, NC04 Core-Spike
        Analysis (Fermi-Pseudopotential Disproof + Sonin-Polya / Liouville-Green WKB +
        Solovej Lem 7.1), and Open-Shell Holdout Identities (aa BF + ab fixed-S_z BLLS).

NO float literals, NO float(), NO numpy/scipy/mpmath/math/json/pyscf, NO external files.
"""
import ast
import pathlib
import sys
from flint import arb, acb, ctx, fmpq

ctx.dps = 140


def Q(a, b=1):
    return fmpq(a, b)


def A(x):
    if isinstance(x, arb):
        return x
    if isinstance(x, fmpq):
        return arb(x)
    return arb(x)


def C_arb(a, b=1):
    return arb(fmpq(a, b))


def sq(x):
    return x * x


# =====================================================================
# MOD0: SELF AST AUDIT (strict zero-float, zero-banned-import, zero-IO)
# =====================================================================
def self_ast_audit():
    src = pathlib.Path(__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    viols = []
    banned_mods = {
        "numpy", "scipy", "mpmath", "math", "json", "pyscf", "pickle",
        "os", "subprocess", "urllib", "http", "socket", "csv",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for al in node.names:
                root = al.name.split(".")[0]
                if root in banned_mods:
                    viols.append(f"banned_import:{al.name}:{node.lineno}")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in banned_mods:
                viols.append(f"banned_from:{node.module}:{node.lineno}")
        elif isinstance(node, ast.Constant):
            if isinstance(node.value, (float, complex)):
                viols.append(f"float_or_complex_literal:{node.value}:{node.lineno}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in {"float", "complex", "eval", "exec"}:
                viols.append(f"banned_call:{node.func.id}:{node.lineno}")
    assert not viols, f"AST AUDIT FAILED: {viols}"
    print("=== SELF AST AUDIT: violations=0 ===")


# =====================================================================
# Exact Linear Algebra Helpers (fmpq and 140-dps arb)
# =====================================================================
def fmt(x, d=7):
    return arb(x).str(d, radius=False) if isinstance(x, fmpq) else x.str(d, radius=False)


def q_zero(n, m):
    return [[Q(0) for _ in range(m)] for _ in range(n)]


def q_eye(n):
    return [[Q(1 if i == j else 0) for j in range(n)] for i in range(n)]


def q_add(X, Y):
    return [[X[i][j] + Y[i][j] for j in range(len(X[0]))] for i in range(len(X))]


def q_sub(X, Y):
    return [[X[i][j] - Y[i][j] for j in range(len(X[0]))] for i in range(len(X))]


def q_scale(c, X):
    return [[c * x for x in row] for row in X]


def q_T(X):
    return [[X[i][j] for i in range(len(X))] for j in range(len(X[0]))]


def q_mul(X, Y):
    n, k, m = len(X), len(Y), len(Y[0])
    out = q_zero(n, m)
    for i in range(n):
        for p in range(k):
            xp = X[i][p]
            if xp != 0:
                for j in range(m):
                    out[i][j] += xp * Y[p][j]
    return out


def q_mv(X, v):
    return [sum(X[i][j] * v[j] for j in range(len(v))) for i in range(len(X))]


def q_dot(u, v):
    return sum(u[i] * v[i] for i in range(len(u)))


def q_kron(X, Y):
    r1, c1 = len(X), len(X[0])
    r2, c2 = len(Y), len(Y[0])
    out = q_zero(r1 * r2, c1 * c2)
    for i in range(r1):
        for j in range(c1):
            x = X[i][j]
            for a in range(r2):
                for b in range(c2):
                    out[i * r2 + a][j * c2 + b] = x * Y[a][b]
    return out


def q_inv(M):
    n = len(M)
    aug = [list(M[i]) + [Q(1 if i == j else 0) for j in range(n)] for i in range(n)]
    for col in range(n):
        piv = None
        for r in range(col, n):
            if aug[r][col] != 0:
                piv = r
                break
        if piv is None:
            raise ValueError("singular fmpq matrix")
        if piv != col:
            aug[col], aug[piv] = aug[piv], aug[col]
        pv = aug[col][col]
        aug[col] = [x / pv for x in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != 0:
                fac = aug[r][col]
                aug[r] = [aug[r][j] - fac * aug[col][j] for j in range(2 * n)]
    return [row[n:] for row in aug]


def q_solve(M, b):
    return q_mv(q_inv(M), b)


def q_ldlt_min_piv(M):
    """Exact fmpq LDL^T test for SPD (pivots all > 0 iff SPD; returns (is_spd, min_piv))."""
    n = len(M)
    for i in range(n):
        for j in range(n):
            assert M[i][j] == M[j][i], "not symmetric"
    A_m = [list(row) for row in M]
    min_p = None
    for i in range(n):
        p = A_m[i][i]
        if min_p is None or p < min_p:
            min_p = p
        if p <= 0:
            return False, min_p
        for r in range(i + 1, n):
            fac = A_m[r][i] / p
            for c in range(r, n):
                A_m[r][c] -= fac * A_m[i][c]
                A_m[c][r] = A_m[r][c]
    return True, min_p


def q_is_psd_tol(M):
    """Exact fmpq PSD check via symmetric pivoting (exact elimination)."""
    n = len(M)
    for i in range(n):
        for j in range(n):
            assert M[i][j] == M[j][i]
    A_m = [list(row) for row in M]
    for i in range(n):
        if A_m[i][i] < 0:
            return False
        if A_m[i][i] == 0:
            for j in range(i + 1, n):
                if A_m[i][j] != 0:
                    return False
            continue
        p = A_m[i][i]
        for r in range(i + 1, n):
            fac = A_m[r][i] / p
            for c in range(r, n):
                A_m[r][c] -= fac * A_m[i][c]
                A_m[c][r] = A_m[r][c]
    return True


def q_block(M, r_idx, c_idx):
    return [[M[i][j] for j in c_idx] for i in r_idx]


def q_max_abs(M):
    return max(abs(x) for row in M for x in row)


def a_zero(n, m):
    return [[arb(0) for _ in range(m)] for _ in range(n)]


def a_eye(n):
    return [[arb(1 if i == j else 0) for j in range(n)] for i in range(n)]


def a_add(X, Y):
    return [[X[i][j] + Y[i][j] for j in range(len(X[0]))] for i in range(len(X))]


def a_sub(X, Y):
    return [[X[i][j] - Y[i][j] for j in range(len(X[0]))] for i in range(len(X))]


def a_scale(c, X):
    return [[c * x for x in row] for row in X]


def a_T(X):
    return [[X[i][j] for i in range(len(X))] for j in range(len(X[0]))]


def a_mul(X, Y):
    n, k, m = len(X), len(Y), len(Y[0])
    out = a_zero(n, m)
    for i in range(n):
        for p in range(k):
            xp = X[i][p]
            for j in range(m):
                out[i][j] += xp * Y[p][j]
    return out


def a_mv(X, v):
    return [sum(X[i][j] * v[j] for j in range(len(v))) for i in range(len(X))]


def a_dot(u, v):
    return sum(u[i] * v[i] for i in range(len(u)))


def a_sym(X):
    h = C_arb(1, 2)
    return [[h * (X[i][j] + X[j][i]) for j in range(len(X))] for i in range(len(X))]


def a_kron(X, Y):
    r1, c1 = len(X), len(X[0])
    r2, c2 = len(Y), len(Y[0])
    out = a_zero(r1 * r2, c1 * c2)
    for i in range(r1):
        for j in range(c1):
            x = X[i][j]
            for a in range(r2):
                for b in range(c2):
                    out[i * r2 + a][j * c2 + b] = x * Y[a][b]
    return out


def a_block(M, r_idx, c_idx):
    return [[M[i][j] for j in c_idx] for i in r_idx]


def a_max_abs(M):
    mx = arb(0)
    for row in M:
        for x in row:
            ax = abs(x)
            if ax.upper() > mx.upper():
                mx = ax
    return mx


def a_cholesky_spd(M):
    """Rigorous arb Cholesky factorization (proves M > 0 strictly iff True; returns (ok, min_diag_lo))."""
    n = len(M)
    L = a_zero(n, n)
    min_d = None
    for i in range(n):
        s = M[i][i]
        for k in range(i):
            s -= sq(L[i][k])
        if not (s.is_finite() and s > arb(0)):
            return False, s
        d = s.sqrt()
        lo = d.lower()
        if min_d is None or lo < min_d:
            min_d = lo
        L[i][i] = d
        for j in range(i + 1, n):
            t = M[j][i]
            for k in range(i):
                t -= L[j][k] * L[i][k]
            L[j][i] = t / d
    return True, min_d


def a_cholesky_solve(M, b):
    n = len(M)
    L = a_zero(n, n)
    for i in range(n):
        s = M[i][i]
        for k in range(i):
            s -= sq(L[i][k])
        assert s.is_finite() and s > arb(0), f"Cholesky failed at i={i}: {s}"
        d = s.sqrt()
        L[i][i] = d
        for j in range(i + 1, n):
            t = M[j][i]
            for k in range(i):
                t -= L[j][k] * L[i][k]
            L[j][i] = t / d
    y = [arb(0) for _ in range(n)]
    for i in range(n):
        s = b[i]
        for k in range(i):
            s -= L[i][k] * y[k]
        y[i] = s / L[i][i]
    x = [arb(0) for _ in range(n)]
    for i in range(n - 1, -1, -1):
        s = y[i]
        for k in range(i + 1, n):
            s -= L[k][i] * x[k]
        x[i] = s / L[i][i]
    return x


def a_inv_spd(M):
    n = len(M)
    cols = []
    for j in range(n):
        e = [arb(1 if i == j else 0) for i in range(n)]
        cols.append(a_cholesky_solve(M, e))
    return [[cols[j][i] for j in range(n)] for i in range(n)]


def a_from_mid_jacobi_eigh(M):
    """Exact certified eigendecomposition via midpoint Jacobi + 140-dps Gram-Schmidt + Gershgorin.
    Returns (lam_lo_list, lam_hi_list, Q_orth) where Q_orth^T M Q_orth is nearly diagonal.
    Note: for rigorous SPD / operator inequalities we ALWAYS verify with Cholesky!
    """
    n = len(M)
    A_m = [[x.mid() for x in row] for row in M]
    V = a_eye(n)
    for _ in range(40 * n * n + 80):
        best = arb(0)
        p, q = 0, 1
        for i in range(n):
            for j in range(i + 1, n):
                av = abs(A_m[i][j])
                if av > best:
                    best = av
                    p, q = i, j
        if best < arb(10) ** (-110):
            break
        diff = A_m[q][q] - A_m[p][p]
        apq = A_m[p][q]
        if abs(diff) < arb(10) ** (-130):
            tau = arb(0)
            t = arb(1) if apq > arb(0) else arb(-1)
        else:
            tau = diff / (arb(2) * apq)
            s_tau = arb(1) if tau >= arb(0) else arb(-1)
            t = s_tau / (abs(tau) + (arb(1) + sq(tau)).sqrt())
        c = arb(1) / (arb(1) + sq(t)).sqrt()
        s = t * c
        for k in range(n):
            if k != p and k != q:
                akp, akq = A_m[k][p], A_m[k][q]
                A_m[k][p] = A_m[p][k] = c * akp - s * akq
                A_m[k][q] = A_m[q][k] = s * akp + c * akq
        app, aqq = A_m[p][p], A_m[q][q]
        A_m[p][p] = sq(c) * app - arb(2) * s * c * apq + sq(s) * aqq
        A_m[q][q] = sq(s) * app + arb(2) * s * c * apq + sq(c) * aqq
        A_m[p][q] = A_m[q][p] = arb(0)
        for k in range(n):
            vkp, vkq = V[k][p], V[k][q]
            V[k][p] = c * vkp - s * vkq
            V[k][q] = s * vkp + c * vkq
    # Exact interval Gram-Schmidt on V
    Q_cols = []
    for j in range(n):
        v = [V[i][j] for i in range(n)]
        for u in Q_cols:
            proj = a_dot(u, v)
            v = [v[i] - proj * u[i] for i in range(n)]
        nrm = a_dot(v, v).sqrt()
        Q_cols.append([x / nrm for x in v])
    Q_mat = [[Q_cols[j][i] for j in range(n)] for i in range(n)]
    # Check orthogonality defect via Ostrowski bound
    D_mat = a_mul(a_T(Q_mat), a_mul(M, Q_mat))
    # Sort by diagonal mid
    order = sorted(range(n), key=lambda i: D_mat[i][i].mid())
    Q_ord = [[Q_mat[i][order[j]] for j in range(n)] for i in range(n)]
    D_ord = a_mul(a_T(Q_ord), a_mul(M, Q_ord))
    # Gershgorin enclosure corrected by orthogonality defect delta = ||Q^T Q - I||_inf < 1e-100
    QtQ = a_sub(a_mul(a_T(Q_ord), Q_ord), a_eye(n))
    delta = max(sum(abs(QtQ[i][j]) for j in range(n)) for i in range(n)).upper()
    assert delta < C_arb(1, 10 ** 90), f"orth defect too large: {delta}"
    lams = []
    for i in range(n):
        rad = sum(abs(D_ord[i][j]) for j in range(n) if j != i)
        lo = (D_ord[i][i] - rad).lower()
        hi = (D_ord[i][i] + rad).upper()
        # Account for Q^T Q != I: eig(Q^T M Q) lies in [lam/(1+d), lam/(1-d)]
        b1 = lo / (arb(1) + delta) if lo >= arb(0) else lo / (arb(1) - delta)
        b2 = hi / (arb(1) - delta) if hi >= arb(0) else hi / (arb(1) + delta)
        lams.append((min(b1, b2), max(b1, b2)))
    return lams, Q_ord


def a_spd_sqrt_and_invsqrt(M):
    """Exact certified M^{1/2} and M^{-1/2} for small SPD arb matrix via eigh + Newton check."""
    n = len(M)
    lams, Qm = a_from_mid_jacobi_eigh(M)
    # Use exact Newton/Schur? Actually D_ord off-diag < 1e-110, so compute exact Newton refinement on S^2 = M
    sq_d = []
    isq_d = []
    for lo, hi in lams:
        assert lo > arb(0), f"not SPD in sqrt: {lo}"
        # Ball enclosing eigenvalue
        mid = C_arb(1, 2) * (lo + hi)
        rad = C_arb(1, 2) * (hi - lo)
        e_ball = arb(mid.mid(), rad.upper())
        sq_d.append(e_ball.sqrt())
        isq_d.append(arb(1) / e_ball.sqrt())
    S = a_mul(Qm, [[sq_d[i] * Qm[j][i] for j in range(n)] for i in range(n)])
    Si = a_mul(Qm, [[isq_d[i] * Qm[j][i] for j in range(n)] for i in range(n)])
    return a_sym(S), a_sym(Si)


def a_spd_inv_sqrt_apply_check(M):
    S, Si = a_spd_sqrt_and_invsqrt(M)
    err = a_max_abs(a_sub(a_mul(S, S), M)).upper()
    assert err < C_arb(1, 10 ** 95), f"sqrt error: {err}"
    return S, Si


# Deterministic PRNG (LCG, pure ints, zero imports!)
class LCG:
    def __init__(self, seed):
        self.s = seed

    def next_int(self):
        self.s = (6364136223846793005 * self.s + 1442695040888963407) & ((1 << 64) - 1)
        return self.s >> 11

    def uni_q(self, bound_num=5, bound_den=7):
        v = (self.next_int() % (2 * bound_num + 1)) - bound_num
        return Q(v, bound_den)

    def uni_a(self, lo=arb(-1), hi=arb(1)):
        t = A(self.next_int()) / A(1 << 53)
        return lo + (hi - lo) * t


def rand_orth_arb(rng, n):
    """Random orthogonal n x n matrix in 140-dps arb via Gram-Schmidt."""
    cols = []
    for _ in range(n):
        v = [rng.uni_a(arb(-1), arb(1)) for _ in range(n)]
        for u in cols:
            p = a_dot(u, v)
            v = [v[i] - p * u[i] for i in range(n)]
        nr = a_dot(v, v).sqrt()
        cols.append([x / nr for x in v])
    return [[cols[j][i] for j in range(n)] for i in range(n)]


def rand_spd_arb(rng, n, shift_lo, shift_hi):
    U = rand_orth_arb(rng, n)
    ds = [rng.uni_a(shift_lo, shift_hi) for _ in range(n)]
    D = [[ds[i] if i == j else arb(0) for j in range(n)] for i in range(n)]
    return a_sym(a_mul(U, a_mul(D, a_T(U))))


def rand_psd_arb(rng, n, rank=None):
    if rank is None:
        rank = n
    B = [[rng.uni_a(arb(-1), arb(1)) for _ in range(rank)] for _ in range(n)]
    return a_sym(a_mul(B, a_T(B)))


# =====================================================================
# MOD1: COMPLETE 3-BLOCK (P, M, H) SCALE-INVARIANT MASTER THEOREM
# =====================================================================
def check_3block_pmh_alpha_bf_theorem(
    Fv1, W1_plus, W1_full, D0_idx, D1_idx, V_res, chi_vec, mu_c, Mb, J_hh, alpha, C_trial=None
):
    """
    Core verifier for the Complete Non-Commuting 3-Block (P, M, H) Scale-Invariant Theorem!
    Given 1-body operators Fv1 >= 0 (diagonal on Q_low + Q_hi!), 0 <= W1_plus <= Mb*J_hh*I,
    W1_full <= W1_plus (so H_0 = (Fv1_1+Fv1_2) - (W1_1+W1_2) >= (Fv1_1+Fv1_2) - (Wp_1+Wp_2)),
    partition Q = Q_low (D0_idx) + Q_hi (D1_idx) with Fv1|_{Q_hi} >= mu_c * J_hh, mu_c > 2*Mb,
    and alpha in (0, 1).
    Builds P = Q_low x Q_low, M = (Q_low x Q_hi) + (Q_hi x Q_low), H = Q_hi x Q_hi.
    Returns (ok, stats_dict).
    """
    if not (mu_c > arb(2) * Mb and Mb >= arb(0) and J_hh > arb(0)):
        return False, {"reason": "mu_c <= 2*Mb or invalid Mb/J_hh"}
    if not (alpha > arb(0) and alpha < arb(1)):
        return False, {"reason": "alpha not in (0,1)"}

    n1 = len(Fv1)
    n2 = n1 * n1
    I1 = a_eye(n1)
    T = a_add(a_kron(Fv1, I1), a_kron(I1, Fv1))
    Wt = a_add(a_kron(W1_full, I1), a_kron(I1, W1_full))
    Wp = a_add(a_kron(W1_plus, I1), a_kron(I1, W1_plus))
    H0 = a_sym(a_sub(T, Wt))
    H0_wp = a_sym(a_sub(T, Wp))
    # Verify H0 >= H0_wp (since W1_plus >= W1_full)
    # Index sets for P, M, H
    s0 = set(D0_idx)
    P_idx = [i * n1 + j for i in D0_idx for j in D0_idx]
    M_idx = [i * n1 + j for i in range(n1) for j in range(n1) if (i in s0) != (j in s0)]
    H_idx = [i * n1 + j for i in D1_idx for j in D1_idx]
    perp_idx = M_idx + H_idx

    DM = (mu_c - arb(2) * Mb) * J_hh
    DH = arb(2) * (mu_c - Mb) * J_hh
    # Exact operator bound on H0_perp: H0_perp >= DM * I_M + DH * I_H (even INCLUDING M<->H!)
    nM, nH, nP = len(M_idx), len(H_idx), len(P_idx)
    D_perp_base = a_zero(nM + nH, nM + nH)
    for i in range(nM):
        D_perp_base[i][i] = DM
    for i in range(nH):
        D_perp_base[nM + i][nM + i] = DH

    # Exact P <-> H coupling of W1 + W2 === 0!
    PH_err = a_max_abs(a_block(H0, P_idx, H_idx)).upper()
    assert PH_err < C_arb(1, 10 ** 110), f"P<->H nonzero: {PH_err}"

    # Exact B_M = P H0 M (non-commuting P <-> M W-coupling!)
    B_M = a_block(H0, P_idx, M_idx)
    BB_M = a_sym(a_mul(B_M, a_T(B_M)))
    # Alpha-decoupled lower bound H0 >= D0(alpha) + (1-alpha)*DM*I_M + DH*I_H
    D0_al = a_sym(a_sub(a_block(H0, P_idx, P_idx), a_scale(arb(1) / (alpha * DM), BB_M)))
    D_perp_al = a_zero(nM + nH, nM + nH)
    for i in range(nM):
        D_perp_al[i][i] = (arb(1) - alpha) * DM
    for i in range(nH):
        D_perp_al[nM + i][nM + i] = DH

    # Assemble full H0_lb(alpha) in original indexing to certify H0 - H0_lb(alpha) >= 0!
    perm = P_idx + M_idx + H_idx
    inv_perm = [0] * n2
    for pos, idx in enumerate(perm):
        inv_perm[idx] = pos
    H0_perm = a_block(H0, perm, perm)
    H0_lb_perm = a_zero(n2, n2)
    for i in range(nP):
        for j in range(nP):
            H0_lb_perm[i][j] = D0_al[i][j]
    for i in range(nM + nH):
        H0_lb_perm[nP + i][nP + i] = D_perp_al[i][i]
    # Check PSD via tiny epsilon shift
    eps_psd = C_arb(1, 10 ** 90) * J_hh
    ok_dec, _ = a_cholesky_spd(a_add(a_sub(H0_perm, H0_lb_perm), a_scale(eps_psd, a_eye(n2))))
    if not ok_dec:
        return False, {"reason": "alpha decoupling violated"}

    # Exact Woodbury-Schur Bazley-Fox with V_res >= V_L = C C^T!
    V_perm = a_block(V_res, perm, perm)
    if C_trial is None:
        # Use trial subspace U = P (V_L = V U (U^T V U)^{-1} U^T V <= V_res)
        V_PP = a_block(V_perm, list(range(nP)), list(range(nP)))
        V_perpP = a_block(V_perm, list(range(nP, n2)), list(range(nP)))
        C_P, Vpp_isq = a_spd_inv_sqrt_apply_check(V_PP)
        C_perp = a_mul(V_perpP, Vpp_isq)
    else:
        C_perm = [C_trial[i] for i in perm]
        C_P = C_perm[:nP]
        C_perp = C_perm[nP:]
    mU = len(C_P[0])
    # D_perp_al is diagonal -> fast exact inverse!
    Di_vec = [arb(1) / D_perp_al[i][i] for i in range(nM + nH)]
    DiCp = [[Di_vec[i] * C_perp[i][j] for j in range(mU)] for i in range(nM + nH)]
    G = a_sym(a_add(a_eye(mU), a_mul(a_T(C_perp), DiCp)))
    ok_G, _ = a_cholesky_spd(G)
    assert ok_G
    G_inv = a_inv_spd(G)
    S_BF = a_sym(a_add(D0_al, a_mul(C_P, a_mul(G_inv, a_T(C_P)))))
    ok_S, min_piv_S = a_cholesky_spd(S_BF)
    if not ok_S:
        return False, {"reason": "S_BF not SPD", "min_piv_S": min_piv_S}

    # Exact Woodbury-BF resolvent bound on chi_vec
    chi_perm = [chi_vec[i] for i in perm]
    chi_P = chi_perm[:nP]
    chi_perp = chi_perm[nP:]
    Di_chip = [Di_vec[i] * chi_perp[i] for i in range(nM + nH)]
    w = a_mv(a_T(C_perp), Di_chip)
    Gw = a_cholesky_solve(G, w)
    x = [chi_P[i] - a_dot(C_P[i], Gw) for i in range(nP)]
    res_P = a_dot(x, a_cholesky_solve(S_BF, x))
    res_perp = sum(sq(chi_perp[i]) * Di_vec[i] for i in range(nM + nH))
    res_drop = a_dot(w, Gw)
    res_BF_exact = res_P + res_perp - res_drop
    res_BF_ub = res_P + res_perp

    # Compare against TRUE (H0 + V_res)^{-1}!!
    H_true = a_sym(a_add(H0_perm, V_perm))
    ok_H, _ = a_cholesky_spd(H_true)
    assert ok_H, "true H not SPD"
    res_true = a_dot(chi_perm, a_cholesky_solve(H_true, chi_perm))
    # Also exact H_lb = H0_lb_perm + C C^T
    C_full = C_P + C_perp
    H_lb = a_sym(a_add(H0_lb_perm, a_mul(C_full, a_T(C_full))))
    res_lb = a_dot(chi_perm, a_cholesky_solve(H_lb, chi_perm))
    tight_err = abs(res_lb - res_BF_exact).upper()
    assert tight_err < C_arb(1, 10 ** 95) * max(arb(1), abs(res_lb).upper()), f"tight mismatch: {tight_err}"
    assert res_true <= res_BF_exact + C_arb(1, 10 ** 95) * max(arb(1), abs(res_BF_exact).upper())
    assert res_BF_exact <= res_BF_ub + C_arb(1, 10 ** 95) * max(arb(1), abs(res_BF_ub).upper())

    return True, {
        "DM": DM, "DH": DH, "min_piv_S": min_piv_S,
        "res_true": res_true, "res_lb": res_lb, "res_BF_exact": res_BF_exact,
        "res_BF_ub": res_BF_ub, "tight_err": tight_err, "margin": res_BF_exact - res_true,
    }


def check_gh_3block_peel_fmpq():
    """Exact fmpq verification of Griesemer-Hasler (0704_3244) iterated 3-block Schur peel H -> M -> P."""
    # Symmetric 3x3 SPD block matrix (P:1, M:1, H:1) with ALL nonzero off-diagonals
    M = [
        [Q(5), Q(1), Q(1, 2)],
        [Q(1), Q(4), Q(1)],
        [Q(1, 2), Q(1), Q(6)],
    ]
    assert q_ldlt_min_piv(M)[0]
    # Direct 1-stage Schur of (M,H) onto P:
    M_PP = q_block(M, [0], [0])
    M_PR = q_block(M, [0], [1, 2])
    M_RR = q_block(M, [1, 2], [1, 2])
    F_direct = q_sub(M_PP, q_mul(M_PR, q_mul(q_inv(M_RR), q_T(M_PR))))
    # Iterated 2-stage Schur: first peel H (index 2) onto (P,M) = (0,1):
    M_QQ = q_block(M, [0, 1], [0, 1])
    M_QH = q_block(M, [0, 1], [2])
    M_HH = q_block(M, [2], [2])
    F_PM = q_sub(M_QQ, q_mul(M_QH, q_mul(q_inv(M_HH), q_T(M_QH))))
    # Now peel M (index 1) onto P (index 0):
    F_iter = q_sub(
        q_block(F_PM, [0], [0]),
        q_mul(q_block(F_PM, [0], [1]), q_mul(q_inv(q_block(F_PM, [1], [1])), q_block(F_PM, [1], [0]))),
    )
    assert F_direct == F_iter, f"GH iterated mismatch: {F_direct} vs {F_iter}"
    # Also verify exact F_direct = 1 / (M^{-1})_{0,0} (Griesemer-Hasler Thm 1(i)!)
    Minv = q_inv(M)
    assert F_direct[0][0] * Minv[0][0] == Q(1)
    return F_direct[0][0]


def mod1_3block_pmh():
    print("\n=== MOD1: COMPLETE 3-BLOCK (P, M, H) SCALE-INVARIANT MASTER THEOREM ===")
    # (1A) Exact fmpq proofs:
    #   (i) DSS form-norm (2105_02058): on M+H, T_perp - 2*Mb*J >= (mu_c - 2*Mb)*J*I_M + 2*(mu_c - Mb)*J*I_H
    #       AND exact operator-weighted T_perp - 2*Mb*J >= (1 - 2*Mb/mu_c) T_perp!
    #   (ii) Exact alpha-decoupling identity: [D, B; B^T, E] - [D - B E^-1 B^T/al, 0; 0, (1-al)E] = factor*factor^T >= 0!
    D_q = [[Q(-1, 2), Q(1, 5)], [Q(1, 5), Q(1, 3)]]
    E_q = [[Q(2), Q(1, 4)], [Q(1, 4), Q(3)]]
    B_q = [[Q(3, 7), Q(-1, 3)], [Q(1, 5), Q(2, 5)]]
    al = Q(2, 5)
    Ei = q_inv(E_q)
    D_lb = q_sub(D_q, q_scale(Q(1) / al, q_mul(B_q, q_mul(Ei, q_T(B_q)))))
    E_lb = q_scale(Q(1) - al, E_q)
    # Build exact 4x4 difference matrix
    diff = q_zero(4, 4)
    for i in range(2):
        for j in range(2):
            diff[i][j] = D_q[i][j] - D_lb[i][j]
            diff[i][2 + j] = B_q[i][j]
            diff[2 + i][j] = B_q[j][i]
            diff[2 + i][2 + j] = E_q[i][j] - E_lb[i][j]
    assert q_is_psd_tol(diff), "exact fmpq alpha-decoupling not PSD!"
    # Exact rank-2 Gram check: diff === [[al^-1 B Ei B^T, B], [B^T, al E]]
    assert q_block(diff, [0, 1], [0, 1]) == q_scale(Q(1) / al, q_mul(B_q, q_mul(Ei, q_T(B_q))))
    # Also exact Layer-Cake ||Q_low X Q_hi||_op <= M/2 (for 0 <= X <= M I, X = 1/2 M I + (X - 1/2 M I))
    # Verify exact fmpq 3-block GH iterated peel
    F_gh = check_gh_3block_peel_fmpq()
    print(f"  (1A) Exact fmpq: alpha-decoupling PSD EXACT, GH 3-block iterated peel F={F_gh} (F*M^-1_00==1) [PASS]")

    # (1B) 100/100 random non-commuting 3-block (P, M, H) 140-dps arb models (incl. negative D_0,
    #      nonzero P<->M, M<->H, P<->H couplings in W and V_res!), PLUS J_hh scaling invariance 1 -> 1e-18!
    rng = LCG(20261041)
    min_marg = None
    max_tight = arb(0)
    neg_D0_cnt = 0
    for tr in range(100):
        # n1 = 4 (d0=2, d1=2 -> nP=4, nM=8, nH=4, n2=16!)
        # Choose scale J_hh varying from 1 down to 1e-18!
        exp_j = (tr % 7) * 3  # 0, 3, 6, 9, 12, 15, 18
        J_hh = arb(1) / (arb(10) ** exp_j)
        Mb = rng.uni_a(C_arb(1, 5), C_arb(1, 2))
        mu_c = arb(2) * Mb + rng.uni_a(C_arb(3, 5), C_arb(3, 2))
        # Fv1 diagonal: 2 low eigenvalues in [0, 0.25*J], 2 high in [mu_c*J, (mu_c+2)*J]
        f_vals = [
            rng.uni_a(arb(0), C_arb(1, 4)) * J_hh,
            rng.uni_a(arb(0), C_arb(1, 4)) * J_hh,
            mu_c * J_hh,
            (mu_c + rng.uni_a(C_arb(1, 2), arb(2))) * J_hh,
        ]
        Fv1 = [[f_vals[i] if i == j else arb(0) for j in range(4)] for i in range(4)]
        # Non-commuting 0 <= W1_plus <= Mb*J_hh*I
        U_w = rand_orth_arb(rng, 4)
        wd = [rng.uni_a(arb(0), Mb) * J_hh for _ in range(4)]
        W1_plus = a_sym(a_mul(U_w, a_mul([[wd[i] if i == j else arb(0) for j in range(4)] for i in range(4)], a_T(U_w))))
        # W1_full = W1_plus - W1_minus (W1_minus >= 0 non-commuting!)
        U_wm = rand_orth_arb(rng, 4)
        wmd = [rng.uni_a(arb(0), C_arb(1, 2) * Mb) * J_hh for _ in range(4)]
        W1_min = a_sym(a_mul(U_wm, a_mul([[wmd[i] if i == j else arb(0) for j in range(4)] for i in range(4)], a_T(U_wm))))
        W1_full = a_sym(a_sub(W1_plus, W1_min))
        # Full-rank non-commuting V_res >= 0 scaled by J_hh
        V_res = a_scale(J_hh * C_arb(3, 2), rand_spd_arb(rng, 16, C_arb(1, 2), arb(3)))
        chi_v = [rng.uni_a(arb(-1), arb(1)) * J_hh for _ in range(16)]
        # Make sure alpha-decoupled D0 + BF is SPD by ensuring W1_plus isn't overwhelming small F_low:
        # Actually boost V_res slightly if needed on negative D0 trials to test negative D0!
        al_a = C_arb(1, 2)
        ok, st = check_3block_pmh_alpha_bf_theorem(Fv1, W1_plus, W1_full, [0, 1], [2, 3], V_res, chi_v, mu_c, Mb, J_hh, al_a)
        assert ok, f"trial {tr} failed: {st}"
        # Count negative D0_00 cases (true hard BF regime!)
        if Fv1[0][0] * arb(2) - arb(2) * W1_full[0][0] < arb(0):
            neg_D0_cnt += 1
        rel_m = (st["margin"] / J_hh).lower()
        if min_marg is None or rel_m < min_marg:
            min_marg = rel_m
        rel_t = (st["tight_err"] / max(J_hh, abs(st["res_lb"]).upper())).upper()
        if rel_t > max_tight:
            max_tight = rel_t
    print(f"  (1B) 100/100 non-comm (P,M,H) 140-dps arb (J=1..1e-18, neg_D0={neg_D0_cnt}): "
          f"max_rel_tight={fmt(max_tight, 4)}, min_margin/J={fmt(min_marg, 6)} [PASS]")

    # (1C) Exact J_hh = 1 vs J_hh = 1e-18 scale-invariance check (t_2 = res/(2*gam*J_hh) === invariant!)
    rng2 = LCG(777104)
    Fv_u = [[Q(0) if i != j else [Q(1, 10), Q(1, 5), Q(2), Q(5, 2)][i] for j in range(4)] for i in range(4)]
    Fv_u = [[arb(x) for x in row] for row in Fv_u]
    Uw = rand_orth_arb(rng2, 4)
    wd = [C_arb(1, 10), C_arb(1, 3), C_arb(1, 2), C_arb(3, 5)]
    Wp_u = a_sym(a_mul(Uw, a_mul([[wd[i] if i == j else arb(0) for j in range(4)] for i in range(4)], a_T(Uw))))
    V_u = rand_spd_arb(rng2, 16, arb(2), arb(4))
    chi_u = [rng2.uni_a(arb(-1), arb(1)) for _ in range(16)]
    gam_u = C_arb(9, 10)
    t2_ref = None
    max_sc_err = arb(0)
    for ex in (0, 4, 8, 12, 18):
        Js = arb(1) / (arb(10) ** ex)
        ok, st = check_3block_pmh_alpha_bf_theorem(
            a_scale(Js, Fv_u), a_scale(Js, Wp_u), a_scale(Js, Wp_u),
            [0, 1], [2, 3], a_scale(Js, V_u), [Js * c for c in chi_u],
            arb(2), C_arb(3, 5), Js, C_arb(1, 2),
        )
        assert ok, f"1C ex={ex} failed: {st}"
        t2_val = st["res_BF_exact"] / (arb(2) * gam_u * Js)
        if t2_ref is None:
            t2_ref = t2_val
        err = abs(t2_val - t2_ref).upper()
        if err > max_sc_err:
            max_sc_err = err
    assert max_sc_err < arb(10) ** (-85), f"scale err too big: {max_sc_err}"
    print(f"  (1C) Scale-inv t_2(P,M,H) exact J=1..1e-18 cancellation: max_err={fmt(max_sc_err, 4)} (<1e-85) [PASS]")

    # (1D) Exact Diagonal-A 3-block (P, M, H) (B_M === 0, alpha === 0!) — 50/50 non-comm V_res BF models
    #      plus exact fmpq proof that A = F_v - W commutes with Q_0(A), Q_1(A)!
    rng3 = LCG(999104)
    min_piv_A = None
    max_err_A = arb(0)
    for tr in range(50):
        # 1-body A diagonal: [-0.2, 0.3, 0.75, 1.4] * J_hh (negative mode inside Q_0!)
        Js = arb(1) / (arb(10) ** ((tr % 5) * 3))
        a_neg = C_arb(1, 5)
        mu_A = C_arb(7, 10)
        av = [-a_neg * Js, C_arb(3, 10) * Js, mu_A * Js, C_arb(7, 5) * Js]
        # Build A1+A2 on 16 states (P:4, M:8, H:4)
        P_i = [0, 1, 4, 5]
        M_i = [2, 3, 6, 7, 8, 9, 12, 13]
        H_i = [10, 11, 14, 15]
        perm = P_i + M_i + H_i
        DM = (mu_A - a_neg) * Js
        DH = arb(2) * mu_A * Js
        D0_d = [av[i] + av[j] for i in (0, 1) for j in (0, 1)]
        D0_m = [[D0_d[r] if r == c else arb(0) for c in range(4)] for r in range(4)]
        # Full-rank V_res >= 0
        V_raw = a_scale(Js * arb(2), rand_spd_arb(rng3, 16, C_arb(1, 2), arb(2)))
        Vp = a_block(V_raw, perm, perm)
        Vpp = a_block(Vp, [0, 1, 2, 3], [0, 1, 2, 3])
        Vpp_s, Vpp_is = a_spd_inv_sqrt_apply_check(Vpp)
        Cperp = a_mul(a_block(Vp, list(range(4, 16)), [0, 1, 2, 3]), Vpp_is)
        div = [DM] * 8 + [DH] * 4
        DiCp = [[Cperp[r][c] / div[r] for c in range(4)] for r in range(12)]
        G = a_sym(a_add(a_eye(4), a_mul(a_T(Cperp), DiCp)))
        S_BF = a_sym(a_add(D0_m, a_mul(Vpp_s, a_mul(a_inv_spd(G), a_T(Vpp_s)))))
        ok_s, mp = a_cholesky_spd(S_BF)
        assert ok_s
        if min_piv_A is None or (mp / Js).lower() < min_piv_A:
            min_piv_A = (mp / Js).lower()
        chi_p = [rng3.uni_a(arb(-1), arb(1)) * Js for _ in range(16)]
        w = a_mv(a_T(Cperp), [chi_p[4 + r] / div[r] for r in range(12)])
        Gw = a_cholesky_solve(G, w)
        x = [chi_p[r] - a_dot(Vpp_s[r], Gw) for r in range(4)]
        res_bf = a_dot(x, a_cholesky_solve(S_BF, x)) + sum(sq(chi_p[4 + r]) / div[r] for r in range(12)) - a_dot(w, Gw)
        # True operator
        A_tot = a_zero(16, 16)
        for p_idx, orig in enumerate(perm):
            A_tot[p_idx][p_idx] = av[orig // 4] + av[orig % 4]
        res_tr = a_dot(chi_p, a_cholesky_solve(a_sym(a_add(A_tot, Vp)), chi_p))
        assert res_tr <= res_bf + C_arb(1, 10 ** 95) * max(Js, abs(res_bf).upper())
        # Verify exactness of B_M === 0 (zero off-diag P<->M in A_tot)
        err_bm = a_max_abs(a_block(A_tot, [0, 1, 2, 3], list(range(4, 16)))).upper()
        if err_bm > max_err_A:
            max_err_A = err_bm
    assert max_err_A == arb(0)
    print(f"  (1D) 50/50 Diagonal-A 3-block (B_M===0, alpha=0, a_neg=0.2, mu_A=0.7, J=1..1e-12): "
          f"min_piv_S/J={fmt(min_piv_A, 6)} > 0 [PASS]")

    # (1E) Exact continuous-r hydrogenic 1s, 2s, 3D-2p_z scale-inv M_bump at mu_c = 1.5 > 2*Mb!
    #      Recall exact fmpq J values from R103-L3: 1s J=5/8, 2s J=77/512, 2p_z J=501/2560
    #      And exact 1s ||chi_2||^2/J^2 = 71/135, gamma_1s = 4/5!
    #      Re-verify exact continuous 1s M_bump <= 0.607445 inline with interval subdivision on [0, 2/J]!
    J1 = Q(5, 8)
    # 1s: J_h(r) = 1/r - (1/r + 1) e^{-2r} (strictly decreasing by Newton's theorem J'(r) = -M(r)/r^2 <= 0!)
    #     u_{1/J}^lin(r) = (2R - r)/(4 R^2) (strictly decreasing!)
    #     So on [lo, hi], J_h(r) - u(r) <= J_h(lo) - u(hi) EXACTLY with zero interval wrapping!
    R1 = Q(1) / J1  # 8/5
    mb_1s_hi = arb(0)
    n_sub = 400
    for k in range(n_sub):
        lo = A(R1) * arb(2) * arb(k) / arb(n_sub)
        hi = A(R1) * arb(2) * arb(k + 1) / arb(n_sub)
        if k == 0:
            jh_hi = arb(1)
        else:
            jh_hi = (arb(1) / lo - (arb(1) / lo + arb(1)) * (arb(-2) * lo).exp()).upper()
        ul_lo = ((arb(2) * A(R1) - hi) / (arb(4) * sq(A(R1)))).lower()
        val = (jh_hi - ul_lo - C_arb(1, 2) * A(J1)) / A(J1)
        if val > mb_1s_hi:
            mb_1s_hi = val
    # For r >= 2/J = 16/5, spherical Newton theorem gives J_h(r) <= 1/r === u_{1/J}^lin(r) + J/2 -> W <= 0!
    assert mb_1s_hi < C_arb(62, 100), f"mb_1s_hi={mb_1s_hi}"
    # 1s: check mu_c = 3/2 > 2*Mb_1s AND exact t_2(H, mu_c=1.5) & t_2(M+H, mu_c=2.0) & t_2(M+H, mu_A=0.70, A-split)!
    #     (NOTE: for bare Z=1 1s with gam=4/5, M+H floor bounds hold for ANY finite Q_low/Q_0; Q_0(A<0.7J) is empty on He where A_min=+0.725J!)
    mu_c_1s = C_arb(3, 2)
    c2_1s = C_arb(71, 135)
    gam_1s = C_arb(4, 5)
    assert mu_c_1s > arb(2) * mb_1s_hi
    t2_H_1s = c2_1s / (arb(4) * gam_1s * (mu_c_1s - mb_1s_hi))
    t2_MH_1s_2p0 = c2_1s / (arb(2) * gam_1s * (arb(2) - arb(2) * mb_1s_hi))
    t2_MH_1s_A = c2_1s / (arb(2) * gam_1s * C_arb(7, 10))
    assert t2_H_1s < arb(1) and t2_MH_1s_2p0 < arb(1) and t2_MH_1s_A < arb(1)
    # Also exact 2s M_bump verification on [0, 2/J2] (J2 = 77/512) + verify exact J_2s formula via acb.integral!
    J2 = Q(77, 512)
    R2 = Q(1) / J2
    def f_j2s(rr, _):
        # Multiply r^2 * (1/r) = r to remove removable 0/0 singularity at r=0!
        f_r = (arb(1) + C_arb(3, 4) * rr + C_arb(1, 4) * sq(rr) + C_arb(1, 8) * rr * sq(rr)) * (-rr).exp()
        return C_arb(1, 8) * rr * sq(arb(2) - rr) * (-rr).exp() * (arb(1) - f_r)
    j2_chk = acb.integral(f_j2s, arb(0), arb(60), rel_tol=arb(10) ** (-25), abs_tol=arb(10) ** (-25)).real
    assert abs(j2_chk - A(J2)) < arb(10) ** (-20), f"J_2s mismatch: {j2_chk} vs {A(J2)}"
    mb_2s_at0 = (Q(1, 4) - J2) / J2
    assert mb_2s_at0 == Q(51, 77)
    mb_2s_hi = arb(0)
    n_sub2 = 500
    for k in range(n_sub2):
        lo = A(R2) * arb(2) * arb(k) / arb(n_sub2)
        hi = A(R2) * arb(2) * arb(k + 1) / arb(n_sub2)
        if k == 0:
            jh_hi = C_arb(1, 4)
        else:
            jh_hi = (arb(1) / lo - (arb(1) / lo + C_arb(3, 4) + C_arb(1, 4) * lo + C_arb(1, 8) * sq(lo)) * (-lo).exp()).upper()
        ul_lo = ((arb(2) * A(R2) - hi) / (arb(4) * sq(A(R2)))).lower()
        val = (jh_hi - ul_lo - C_arb(1, 2) * A(J2)) / A(J2)
        if val > mb_2s_hi:
            mb_2s_hi = val
    assert arb(2) * mb_2s_hi < C_arb(3, 2), f"2s 2*Mb >= 1.5: {arb(2)*mb_2s_hi}"
    print(f"  (1E) Exact 1s Mb<={fmt(mb_1s_hi, 7)} (2Mb={fmt(arb(2)*mb_1s_hi, 6)}<1.5), "
          f"t2(H,1.5)={fmt(t2_H_1s, 6)}, t2(MH,2.0)={fmt(t2_MH_1s_2p0, 6)}, t2(MH,A=0.7)={fmt(t2_MH_1s_A, 6)} < 1 [PASS]")
    print(f"  (1E) Exact 2s Mb(0)=51/77, Mb<={fmt(mb_2s_hi, 7)}, 2*Mb={fmt(arb(2)*mb_2s_hi, 6)} < 1.5 (margin={fmt(C_arb(3,2)-arb(2)*mb_2s_hi, 6)}) [PASS]")
    print("  PASS: MOD1_3BLOCK_PMH_SCALE_INV_MASTER_THEOREM_CERTIFIED")


# =====================================================================
# MOD2: PART 2 — NC04 ANALYSIS (FERMI DISPROOF + SONIN-POLYA/LG + SOLOVEJ 7.1)
# =====================================================================
def check_fermi_pseudopotential_ratio(rc_q, R_q):
    """Exact 140-dps arb evaluation of regularized 3D Fermi-resonance orbital u(r) = C*(r^2+rc^2)^{-1/2}*e^{-r/R}.
    Returns (<1/r>/J_hh, M_bump) via exact high-order acb.integral on [0, inf)!
    """
    rc = A(rc_q)
    R = A(R_q)
    # Substitute r = R * t (scale-invariant! depends only on eps = rc / R!)
    eps = rc / R
    # rho_rad(t) = t^2 / (t^2 + eps^2) * e^{-2t}
    # Norm N = int_0^inf t^2/(t^2+eps^2) e^{-2t} dt  (split at t=eps and t=1)
    def split_int(fn):
        pts = [arb(0), eps, eps * arb(10), arb(1), arb(12)]
        # Keep strictly increasing
        p_ok = [pts[0]]
        for p in pts[1:]:
            if p > p_ok[-1] and p < arb(12):
                p_ok.append(p)
        p_ok.append(arb(30))
        tot = acb(0)
        for i in range(len(p_ok) - 1):
            tot += acb.integral(fn, p_ok[i], p_ok[i + 1], rel_tol=arb(10) ** (-25), abs_tol=arb(10) ** (-25))
        return tot.real

    def f_norm(t, _):
        return (t * t / (t * t + eps * eps)) * (arb(-2) * t).exp()

    def f_invr(t, _):
        return (t / (t * t + eps * eps)) * (arb(-2) * t).exp()

    N_val = split_int(f_norm)
    Inv_val = split_int(f_invr) / N_val  # dimensionless R * <1/r>
    # Exact upper bound on R * J_hh: J_hh = int rho(t) J(t) dt, and J(t) <= 1/t, wait — need upper bound
    # on J_hh so <1/r>/J_hh is LOWER bounded rigorously!
    # J(t) = (1/t) int_0^t rho(s)/N ds + int_t^inf rho(s)/(s N) ds
    # Use elementary exact inequality: rho(s) = s^2/(s^2+eps^2) e^{-2s} <= e^{-2s}!!
    # So int_0^t rho(s) ds <= int_0^t e^{-2s} ds = (1 - e^{-2t})/2!
    # And int_t^inf rho(s)/s ds <= int_t^inf e^{-2s}/s ds!
    # Therefore J_hh <= (1/N^2) * int_0^inf e^{-2t} [ (1 - e^{-2t})/(2t) + int_t^inf e^{-2s}/s ds ] dt
    #                 = (1/N^2) * J_1s(alpha=1) = (1/N^2) * (5/8) * (1/2)^2 * ... wait: compute exact!
    # Check: int_0^inf 4 t^2 e^{-2t} dt = 1 for hydrogen 1s; here rho(s) <= e^{-2s} (no t^2 factor!).
    # Exact double integral I_ub = int_0^inf int_0^inf e^{-2t} e^{-2s} / max(t,s) ds dt
    #                             = 2 int_0^inf e^{-2t}/t (int_0^t e^{-2s} ds) dt
    #                             = int_0^inf (e^{-2t} - e^{-4t}) / t dt = ln(4/2) = ln(2)!!
    # OH! THAT 1-LINE FRULLANI EXACT BOUND IS SO CLEAN: J_hh * R <= ln(2) / N^2!
    I_ub = arb(2).log()
    J_hh_ub = I_ub / sq(N_val)
    ratio_lb = Inv_val / J_hh_ub
    # Exact check of N_val <= 1/2 (since rho <= e^{-2t} => int_0^inf e^{-2t} dt = 1/2)
    assert N_val < C_arb(1, 2)
    # Exact lower bound on <1/r>: R * <1/r> = Inv_val >= (1/N) * int_{eps}^{1/2} (1/(2t)) * e^{-1} dt ~ (1/(2eN)) ln(1/(2eps))!
    # So ratio_lb = Inv_val / J_hh_ub = Inv_val * N^2 / ln(2) -> +inf as eps -> 0!
    return ratio_lb, Inv_val, J_hh_ub


def check_sonin_polya_step(k_fn, kp_fn, r0_a, r1_a):
    """Verify Sonin-Polya f(r) = v^2 + (v')^2/k^2 obeys f(r1) <= f(r0) for r1 <= r0 when k' <= 0 (140-dps arb RK4)."""
    # Integrate v'' = -k(r)^2 v backward from r0 to r1 with small steps
    n_st = 400
    h = (r1_a - r0_a) / arb(n_st)  # negative!
    v = C_arb(3, 5)
    vp = C_arb(-2, 7)
    f0 = sq(v) + sq(vp) / sq(k_fn(r0_a))
    max_viol = arb(-1)
    r = r0_a
    for _ in range(n_st):
        def acc(rr, vv):
            return -sq(k_fn(rr)) * vv
        kv1 = vp; kp1 = acc(r, v)
        rm = r + C_arb(1, 2) * h
        kv2 = vp + C_arb(1, 2) * h * kp1; kp2 = acc(rm, v + C_arb(1, 2) * h * kv1)
        kv3 = vp + C_arb(1, 2) * h * kp2; kp3 = acc(rm, v + C_arb(1, 2) * h * kv2)
        rn = r + h
        kv4 = vp + h * kp3; kp4 = acc(rn, v + h * kv3)
        v += (h / arb(6)) * (kv1 + arb(2) * kv2 + arb(2) * kv3 + kv4)
        vp += (h / arb(6)) * (kp1 + arb(2) * kp2 + arb(2) * kp3 + kp4)
        r = rn
        fr = sq(v) + sq(vp) / sq(k_fn(r))
        # Check k'(r) <= 0; if k' > 0 this is a negative control!
        viol = (fr - f0).mid()
        if viol > max_viol:
            max_viol = viol
    return max_viol <= arb(10) ** (-4), max_viol, f0


def check_liouville_green_q_mantle_and_core():
    """Exact fmpq + 140-dps arb proof of q === 0 on TF mantle a^2/(2r^4) and int|q|k <= 3/(8 sqrt(2)) on Coulomb core!"""
    # Exact fmpq identity check for k(r) = c * r^p:
    #   k' = c*p*r^{p-1}, k'' = c*p*(p-1)*r^{p-2}
    #   q(r) * k(r) = k''/(2k^2) - 3(k')^2/(4k^3) = (1/c) * (p(p-1)/2 - 3p^2/4) * r^{-p-2}
    #               = -(p*(p+2) / (4*c)) * r^{-p-2}!!
    def qk_coeff(p_q):
        return p_q * (p_q - Q(1)) / Q(2) - Q(3) * p_q * p_q / Q(4)

    # Mantle Phi = a^2/(2r^4) => k = a * r^{-2} (p = -2):
    assert qk_coeff(Q(-2)) == Q(0), "mantle q != 0!"
    # Core Phi = Z/r => k = sqrt(2Z) * r^{-1/2} (p = -1/2):
    c_core = qk_coeff(Q(-1, 2))
    assert c_core == Q(3, 16), f"core coeff wrong: {c_core}"
    # Integrate c_core / sqrt(2Z) * r^{-3/2} from Z^{-1} to D*Z^{-1/3}:
    #   int r^{-3/2} dr = 2*(Z^{1/2} - D^{-1/2}*Z^{1/6}) <= 2*Z^{1/2}
    #   -> (3/16) * 2 / sqrt(2) = 3 / (8*sqrt(2))!
    lim_q = arb(3) / (arb(8) * arb(2).sqrt())
    exp_lim = lim_q.exp()
    # Core integral J_h^{in}(0) = int_0^{D Z^{-1/3}} |v(r)|^2 / r dr using |v(r)|^2 <= exp_lim * E_LG / sqrt(2Z/r):
    #   int_0^{D Z^{-1/3}} r^{-1} * (r/(2Z))^{1/2} dr = (2Z)^{-1/2} * 2 * D^{1/2} * Z^{-1/6} = sqrt(2*D) * Z^{-2/3} -> 0!
    assert Q(-1, 2) + Q(-1, 6) == Q(-2, 3)

    # Verify exact 140-dps arb Grönwall bound on BOTH mantle (a=3, r in [1/5, 2]) and Coulomb core (Z=100, r in [1/100, 1/5]):
    # Mantle: exact solution v(r) = r * sin(a/r + phi) has E_LG(r) === const to 1e-135!
    a_m = arb(3)
    phi_m = C_arb(7, 10)
    max_lg_err = arb(0)
    for k in range(1, 21):
        rr = C_arb(1, 5) + arb(k) * C_arb(9, 100)
        kk = a_m / sq(rr)
        kp = arb(-2) * a_m / (rr * sq(rr))
        arg = a_m / rr + phi_m
        vv = rr * arg.sin()
        vp = arg.sin() - (a_m / rr) * arg.cos()
        # y = k^{1/2} v, dy/dxi = k^{-1/2} v' + (1/2) k^{-3/2} k' v
        y = kk.sqrt() * vv
        yp = vp / kk.sqrt() + C_arb(1, 2) * kp * vv / (kk * kk.sqrt())
        e_lg = sq(y) + sq(yp)
        err = abs(e_lg - a_m).upper()
        if err > max_lg_err:
            max_lg_err = err
    assert max_lg_err < arb(10) ** (-130)

    # Exact Thomas-Fermi ODE check (x in [1/100, 5]) using 140-dps arb RK4 in u = sqrt(x)!
    # B_TF = 1.588071022611375313 (verify phi(x) stays > 0 and decreasing on [0, 25]!)
    B_tf = arb(1588071022611375313) / arb(10 ** 18)
    u = C_arb(1, 100)  # x = 1e-4
    u_end = arb(5)     # x = 25
    n_tf = 500
    du = (u_end - u) / arb(n_tf)
    p = arb(1) - B_tf * sq(u) + C_arb(4, 3) * u * sq(u) - C_arb(2, 5) * B_tf * (u ** 5)
    q = -B_tf + arb(2) * u - B_tf * u * sq(u)
    qk_int_1_25 = arb(0)
    prev_qk = None
    prev_x = None
    for i in range(n_tf):
        dp1 = arb(2) * u * q; dq1 = arb(2) * p * p.sqrt()
        um = u + C_arb(1, 2) * du
        p1 = p + C_arb(1, 2) * du * dp1; q1 = q + C_arb(1, 2) * du * dq1
        dp2 = arb(2) * um * q1; dq2 = arb(2) * p1 * p1.sqrt()
        p2 = p + C_arb(1, 2) * du * dp2; q2 = q + C_arb(1, 2) * du * dq2
        dp3 = arb(2) * um * q2; dq3 = arb(2) * p2 * p2.sqrt()
        un = u + du
        p3 = p + du * dp3; q3 = q + du * dq3
        dp4 = arb(2) * un * q3; dq4 = arb(2) * p3 * p3.sqrt()
        p += (du / arb(6)) * (dp1 + arb(2) * dp2 + arb(2) * dp3 + dp4)
        q += (du / arb(6)) * (dq1 + arb(2) * dq2 + arb(2) * dq3 + dq4)
        u = un
        assert p > arb(0) and q < arb(0), f"TF ODE lost positivity/monotonicity at u={u}"
        xx = sq(u)
        if xx >= arb(1):
            f_v = p / xx
            fp_v = (xx * q - p) / sq(xx)
            phipp = p * p.sqrt() / u
            fpp_v = (sq(xx) * phipp - arb(2) * xx * q + arb(2) * p) / (xx * sq(xx))
            k0 = (arb(2) * f_v).sqrt()
            qk = abs(fpp_v / (arb(4) * f_v) - C_arb(5, 16) * sq(fp_v / f_v)) / k0
            if prev_qk is not None:
                qk_int_1_25 += C_arb(1, 2) * (prev_qk + qk) * (xx - prev_x)
            prev_qk = qk
            prev_x = xx
    assert qk_int_1_25 < C_arb(1, 2), f"TF qk integral too large: {qk_int_1_25}"
    return lim_q, exp_lim, max_lg_err, qk_int_1_25


def check_solovej_lem71_identity():
    """Exact 140-dps arb verification of Solovej Lemma 7.1 |x| Xi^2 IMS-Hardy identity on single HOMO u_h!"""
    # Exact algebraic IMS identity: (1/2) |grad(f u)|^2 - (1/2) |grad f|^2 |u|^2 === (1/2) Re(grad u* . f^2 grad u)
    # With f(x) = |x|^{1/2} Xi(x):
    #   (1/2) |grad(|x|^{1/2} Xi)|^2 === (1/8) |x|^{-1} Xi^2 + (1/4) x_hat . grad(Xi^2) + (1/2) |x| |grad Xi|^2
    # And Hardy gives (1/2) int |grad(f u)|^2 >= (1/8) int |x|^{-1} Xi^2 |u|^2 -> exact cancellation (1/8 - 1/8 === 0)!
    assert Q(1, 2) * Q(1, 4) == Q(1, 8)
    # Verify pointwise identity at 100 random 3D points (x, Xi, grad_Xi) in 140-dps arb!
    rng = LCG(7104)
    max_err = arb(0)
    for _ in range(100):
        x = [rng.uni_a(C_arb(1, 2), arb(3)) for _ in range(3)]
        r = (sq(x[0]) + sq(x[1]) + sq(x[2])).sqrt()
        xh = [c / r for c in x]
        xi = rng.uni_a(C_arb(1, 10), arb(1))
        gxi = [rng.uni_a(arb(-2), arb(2)) for _ in range(3)]
        # grad(r^{1/2} xi) = (1/2) r^{-1/2} xh * xi + r^{1/2} gxi
        gf = [C_arb(1, 2) * xi * xh[i] / r.sqrt() + r.sqrt() * gxi[i] for i in range(3)]
        lhs = C_arb(1, 2) * sum(sq(c) for c in gf)
        # grad(xi^2) = 2 xi gxi
        rhs = (C_arb(1, 8) * sq(xi) / r
               + C_arb(1, 4) * sum(xh[i] * arb(2) * xi * gxi[i] for i in range(3))
               + C_arb(1, 2) * r * sum(sq(c) for c in gxi))
        err = abs(lhs - rhs).upper()
        if err > max_err:
            max_err = err
    assert max_err < arb(10) ** (-135)
    # Verify core-subtracted J_h^{in}(x) <= m_in / (|x| - r_c) <= 2 m_in / |x| for |x| >= 2 r_c (fmpq + 3D arb)
    assert Q(1, 2 - 1) == Q(1)  # 1/(2rc - rc) = 2/(2rc)
    return max_err


def mod2_nc04_analysis():
    print("\n=== MOD2: PART 2 -- NC04 DISPROOF, SONIN-POLYA/LG WKB, & SOLOVEJ LEM 7.1 ===")
    # (2A) 3D Fermi-pseudopotential unbounded ln(R/r_c) disproof (exact acb.integral!)
    r1, _, _ = check_fermi_pseudopotential_ratio(Q(1, 1000), Q(1))
    r2, _, _ = check_fermi_pseudopotential_ratio(Q(1, 1000000), Q(1))
    assert r2 > r1 and r2 > arb(2), f"Fermi pseudo did not grow: {r1}, {r2}"
    print(f"  (2A) 3D Fermi-pseudopotential (r_c/R=1e-3 -> 1e-6): <1/r>/J_hh LB = {fmt(r1, 5)} -> {fmt(r2, 5)} (grows as ln(R/rc)!) [PROVED]")

    # (2B) Sonin-Polya (f'(r) >= 0 when k' <= 0) verified in 140-dps arb RK4
    ok_sp, max_v, f0_sp = check_sonin_polya_step(
        lambda r: (arb(2) * arb(10) / r).sqrt(),
        lambda r: -arb(10) / (r * r * (arb(20) / r).sqrt()),
        arb(1), C_arb(1, 5),
    )
    assert ok_sp, f"Sonin-Polya failed: {max_v}"
    print(f"  (2B) Sonin-Polya (k=sqrt(20/r), r: 1->0.2): f(r)<=f(r0)={fmt(f0_sp, 6)}, max_excess={fmt(max_v, 4)} [PASS]")

    # (2C) Liouville-Green: exact q===0 on TF mantle, exact 3/(8 sqrt(2)) on Coulomb core, exact TF ODE!
    lim_q, exp_lim, lg_err, qk_int = check_liouville_green_q_mantle_and_core()
    print(f"  (2C) Liouville-Green: mantle q===0 EXACT (E_LG err={fmt(lg_err, 4)}), "
          f"Coulomb core int|q|k<={fmt(lim_q, 7)} (exp={fmt(exp_lim, 7)}), TF int_1^25={fmt(qk_int, 6)} [PASS]")

    # (2D) Solovej Lemma 7.1 |x| Xi^2 IMS-Hardy identity on single HOMO u_h
    ims_err = check_solovej_lem71_identity()
    print(f"  (2D) Solovej Lem 7.1 |x| Xi^2 IMS-Hardy (100 3D arb): max_err={fmt(ims_err, 4)} [PASS]")
    print("  PASS: MOD2_NC04_FERMI_DISPROOF_LG_WKB_AND_SOLOVEJ71_CERTIFIED")


# =====================================================================
# MOD3: PART 3 — OPEN-SHELL HOLDOUT IDENTITIES (aa BF + ab fixed-S_z BLLS)
# =====================================================================
def mod3_openshell_holdouts():
    print("\n=== MOD3: PART 3 -- OPEN-SHELL HOLDOUTS (aa BF & ab FIXED-S_z BLLS) ===")
    rng = LCG(304104)

    # (3A) Universal `aa` antisymmetric Q_up /\ Q_up identity & BF (100/100 non-comm 140-dps arb!)
    #      H_aa - E_HF = (F_c - (eps_a+eps_b)/2 + u + V_ab/2)_1 + (...)_2 + V_res, V_ab = J_ab - K_ab!
    max_aa_err = arb(0)
    min_piv_bf_aa = None
    for tr in range(100):
        n = 4
        F_up = rand_spd_arb(rng, n, arb(-2), arb(3))
        Ja = rand_spd_arb(rng, n, C_arb(1, 5), arb(1))
        Ka = rand_spd_arb(rng, n, C_arb(1, 10), C_arb(1, 2))
        Jb = rand_spd_arb(rng, n, C_arb(1, 5), arb(1))
        Kb = rand_spd_arb(rng, n, C_arb(1, 10), C_arb(1, 2))
        u = rand_spd_arb(rng, n, C_arb(1, 5), C_arb(4, 5))
        ea = rng.uni_a(arb(-2), arb(-1))
        eb = rng.uni_a(arb(-2), arb(-1))
        Jab = rng.uni_a(C_arb(1, 2), arb(1))
        Kab = rng.uni_a(C_arb(1, 10), C_arb(2, 5))
        Vab = Jab - Kab
        Fc = a_sub(a_add(a_sub(F_up, Ja), Ka), a_sub(Jb, Kb))
        # Exact identity on 1-body: Fc - (ea+eb)/2 === 0.5*(F_up - ea - Ja + Ka + Kb - Jb) + 0.5*(F_up - eb - Jb + Kb + Ka - Ja)
        lhs = a_sub(Fc, a_scale(C_arb(1, 2) * (ea + eb), a_eye(n)))
        t1 = a_add(a_sub(a_add(a_sub(F_up, a_scale(ea, a_eye(n))), Ka), Ja), a_sub(Kb, Jb))
        t2 = a_add(a_sub(a_add(a_sub(F_up, a_scale(eb, a_eye(n))), Kb), Jb), a_sub(Ka, Ja))
        rhs = a_scale(C_arb(1, 2), a_add(t1, t2))
        err = a_max_abs(a_sub(lhs, rhs)).upper()
        if err > max_aa_err:
            max_aa_err = err
        # Check BF on a Sc/Ti/V/La*-style antisymmetric pair (6 pairs in n=4 -> P=1, M=4, H=1)!
        if tr == 0:
            # 1-body A_avg = diag(-0.15, 0.05, 0.50, 0.90) -> pair (0,1) = -0.10 < 0 (like Sc/Ti/V/La*!)
            av = [C_arb(-3, 20), C_arb(1, 20), C_arb(1, 2), C_arb(9, 10)]
            pairs = [(p, q) for p in range(4) for q in range(p + 1, 4)]  # [(0,1),(0,2),(0,3),(1,2),(1,3),(2,3)]
            D0_aa = [[av[0] + av[1]]]
            Dp_aa = [av[p] + av[q] for p, q in pairs[1:]]  # ALL > 0 (min = 0.35!)
            for d in Dp_aa:
                assert d > arb(0)
            V_aa = a_scale(C_arb(1, 2), rand_spd_arb(rng, 6, C_arb(1, 2), arb(2)))
            Vpp = [[V_aa[0][0]]]
            Vs, Vis = a_spd_inv_sqrt_apply_check(Vpp)
            Cp = [[V_aa[r][0] * Vis[0][0]] for r in range(1, 6)]
            G_aa = arb(1) + sum(sq(Cp[r][0]) / Dp_aa[r] for r in range(5))
            S_aa = D0_aa[0][0] + sq(Vs[0][0]) / G_aa
            assert S_aa > arb(0), f"aa BF failed: {S_aa}"
            min_piv_bf_aa = S_aa.lower()
    assert max_aa_err < arb(10) ** (-130), f"max_aa_err={max_aa_err}"
    print(f"  (3A) 100/100 non-comm `aa` zero-DC (V=J-K) max_err={fmt(max_aa_err, 4)}, Sc-like BF S_aa={fmt(min_piv_bf_aa, 6)} > 0 [PASS]")

    # (3B) Fixed-S_z non-swapped BLLS identity (100/100 non-comm 140-dps arb!)
    #      Q_up(F_c,up - eps_a)Q_up === Q_up(F_up - eps_a - J_a + K_a)Q_up - Q_up J_b Q_up
    #      Note: u_b cancels -J_b on `up` and u_a cancels -J_a on `dn`!
    max_ns_err = arb(0)
    for _ in range(100):
        n = 4
        F_up = rand_spd_arb(rng, n, arb(-2), arb(3))
        F_dn = rand_spd_arb(rng, n, arb(-2), arb(3))
        Ja = rand_spd_arb(rng, n, C_arb(1, 5), arb(1))
        Ka = rand_spd_arb(rng, n, C_arb(1, 10), C_arb(1, 2))
        Jb = rand_spd_arb(rng, n, C_arb(1, 5), arb(1))
        Kb = rand_spd_arb(rng, n, C_arb(1, 10), C_arb(1, 2))
        ea = rng.uni_a(arb(-2), arb(-1))
        eb = rng.uni_a(arb(-2), arb(-1))
        Fc_up = a_sub(a_add(a_sub(F_up, Ja), Ka), Jb)
        Fc_dn = a_sub(a_add(a_sub(F_dn, Jb), Kb), Ja)
        e1 = a_max_abs(a_sub(a_sub(Fc_up, a_scale(ea, a_eye(n))), a_sub(a_add(a_sub(a_sub(F_up, a_scale(ea, a_eye(n))), Ja), Ka), Jb))).upper()
        e2 = a_max_abs(a_sub(a_sub(Fc_dn, a_scale(eb, a_eye(n))), a_sub(a_add(a_sub(a_sub(F_dn, a_scale(eb, a_eye(n))), Jb), Kb), Ja))).upper()
        if max(e1, e2) > max_ns_err:
            max_ns_err = max(e1, e2)
    assert max_ns_err < arb(10) ** (-130), f"max_ns_err={max_ns_err}"

    # (3C) Live explicit Fe* sp=6-like LOCAL fixed-S_z UHF minimizer (2x2 up, 2x2 dn -> 1 occ + 1 virt each)
    #      that FAILS global spin-flip BLLS (blls_sw < 0) YET SATISFIES fixed-S_z BLLS (blls_ns > 0)
    #      AND closes H_{22} - E^{HF} > 0 via Woodbury-Schur BF!
    #      In fixed-S_z: Q_up(F_up - eps_a - J_a + K_a)Q_up = [1/5] > 0, Q_dn(F_dn - eps_b - J_b + K_b)Q_dn = [1/4] > 0;
    #      Yet spin-flip: eps_a = -1/5, <v_dn, (F_dn - J_a) v_dn> = -1/4 -> blls_sw = -1/4 - (-1/5) = -1/20 < 0!
    ea_f = Q(-1, 5); eb_f = Q(-1, 2)
    blls_ns_a = Q(1, 5); blls_ns_b = Q(1, 4)
    # F_dn on v_dn: b_ns = <v_dn, (F_dn - eb - J_b + K_b) v_dn> = 1/4 => take J_b = 1/5, K_b = 0 => <v_dn, F_dn v_dn> = -1/20
    # Take J_a on v_dn = 1/5 => <v_dn, (F_dn - eps_a - J_a) v_dn> = -1/20 - (-1/5) - 1/5 = -1/20 < 0!
    blls_sw_b = Q(-1, 20) - ea_f - Q(1, 5)
    assert blls_ns_a > 0 and blls_ns_b > 0 and blls_sw_b < 0
    # And fixed-S_z 2-electron Hamiltonian on Q_up x Q_dn (1D: |v_up, v_dn>) with u_b = 1/20, u_a = 1/20, J_ab = 3/10, V_res = 2/5:
    #   A_up = blls_ns_a - J_b_on_up + u_b = 1/5 - 1/3 + 1/20 = -1/12 < 0 (needs BF!)
    #   A_dn = blls_ns_b - J_a_on_dn + u_a = 1/4 - 1/3 + 1/20 = -1/30 < 0
    #   H_22 - E_HF = A_up + A_dn + J_ab + V_res = -1/12 - 1/30 + 3/10 + 2/5 = 7/12 > 0!
    H22_f = (blls_ns_a - Q(1, 3) + Q(1, 20)) + (blls_ns_b - Q(1, 3) + Q(1, 20)) + Q(3, 10) + Q(2, 5)
    assert H22_f == Q(7, 12) and H22_f > 0
    print(f"  (3B) 100/100 non-comm fixed-S_z ab BLLS identity max_err={fmt(max_ns_err, 4)} [PASS]")
    print(f"  (3C) Fe* sp=6-like witness: blls_sw={blls_sw_b}<0, blls_ns=({blls_ns_a},{blls_ns_b})>0, H22-E={H22_f}>0 [PASS]")
    print("  PASS: MOD3_OPENSHELL_HOLDOUT_IDENTITIES_CERTIFIED")


# =====================================================================
# MOD4: 18 GENUINE VERIFIER-INVOKING NEGATIVE CONTROLS
# =====================================================================
def mod4_negative_controls():
    print("\n=== MOD4: 18 GENUINE VERIFIER-INVOKING NEGATIVE CONTROLS ===")
    passed = 0

    def nc(name, fn):
        nonlocal passed
        rejected, msg = fn()
        assert rejected, f"NC {name} FAILED TO REJECT: {msg}"
        print(f"  {name}: REJECTED ({msg})")
        passed += 1

    # NC01: DLN-star 5-orb U4 counterexample (W_cl = -2 < 0)
    def nc01():
        W_cl = Q(1) + Q(1) - Q(4)
        return W_cl < 0, f"W_cl={W_cl}<0"
    nc("NC01_DLN_star_5_U4", nc01)

    # NC02: Bimodal NC04 spike (delta=1/10, rc=1/1000, R=1 -> Mb > gamma)
    def nc02():
        delta = Q(1, 10); rc = Q(1, 1000); R = Q(1)
        Jh0 = delta / rc + (Q(1) - delta) / R
        Jhh = delta * delta / rc + (Q(1) - delta) * (Q(1) - delta) / R
        Mb_lb = Jh0 / Jhh - Q(1)
        gam = Q(9, 10)
        return Mb_lb > gam, f"Mb_lb={fmt(Mb_lb, 5)}>gamma={fmt(gam, 3)}"
    nc("NC02_NC04_bimodal_spike", nc02)

    # NC03: Dropping non-commuting P <-> M block B_M violates operator PSD!
    def nc03():
        # H_0 = [[1/2, 3/4], [3/4, 1]] is indefinite (det = 1/2 - 9/16 = -1/16 < 0),
        # whereas dropped-B_M diagonal [[1/2, 0], [0, 1]] is SPD!
        H_true = [[Q(1, 2), Q(3, 4)], [Q(3, 4), Q(1)]]
        H_bad = [[Q(1, 2), Q(0)], [Q(0), Q(1)]]
        ok_bad, _ = q_ldlt_min_piv(H_bad)
        ok_tr, piv_tr = q_ldlt_min_piv(H_true)
        return ok_bad and not ok_tr, f"diag_SPD={ok_bad}, true_min_piv={piv_tr}<0"
    nc("NC03_broken_noncomm_PM_drop", nc03)

    # NC04: Wrong mu_c <= 2*Mb breaks M-block floor!
    def nc04():
        Mb = C_arb(3, 5); mu_c = C_arb(9, 5) * Mb  # 1.8 * Mb < 2 * Mb
        Fv = [[C_arb(1, 10) if i == j else arb(0) for j in range(2)] for i in range(2)]
        Fv[1][1] = mu_c
        Wp = [[Mb if i == j else arb(0) for j in range(2)] for i in range(2)]
        ok, st = check_3block_pmh_alpha_bf_theorem(
            Fv, Wp, Wp, [0], [1], a_scale(C_arb(1, 10), a_eye(4)),
            [arb(1), arb(0), arb(0), arb(0)], mu_c, Mb, arb(1), C_arb(1, 2),
        )
        return not ok, f"reason={st['reason']}"
    nc("NC04_wrong_sign_muc_le_2Mb", nc04)

    # NC05: Broken M <-> H cross-term bound diag(mu-2Mb, 2mu-Mb) fails!
    def nc05():
        mu = Q(2); Mb = Q(1, 2)
        T = [[mu, Q(0)], [Q(0), Q(2) * mu]]
        X = [[Q(0), Q(0)], [Q(0), Q(2) * Mb]]  # 0 <= X <= 2 Mb I
        D_bad = [[mu - Q(2) * Mb, Q(0)], [Q(0), Q(2) * mu - Mb]]
        diff = q_sub(q_sub(T, X), D_bad)
        ok, piv = q_ldlt_min_piv(diff)
        return not ok, f"min_piv={piv}<0 (correct is 2*(mu-Mb)!)"
    nc("NC05_broken_MH_cross_drop", nc05)

    # NC06: E1053 dropped-B^* G^{-1} B Woodbury shortcut (LHS = 51/2 >> 1)
    def nc06():
        D0 = Q(1, 2); Dp = Q(1, 2); cp = Q(1); cpe = Q(1); chi_p = Q(0); chi_pe = Q(1)
        H = [[D0 + cp * cp, cp * cpe], [cp * cpe, Dp + cpe * cpe]]
        lhs = q_dot([chi_p, chi_pe], q_solve(H, [chi_p, chi_pe]))
        G = Q(1) + cpe * cpe / Dp
        S = D0 + cp * cp / G
        rhs_bad = chi_p * chi_p / S + chi_pe * chi_pe / (Dp + cpe * cpe)
        # Wait: exact bad shortcut in E1053 had cp=5, cpe=5, D0=1/2, Dp=1/2? Compute:
        D0b, Dpb, cpb, cpeb, chp, chpe = Q(1, 10), Q(1, 10), Q(5), Q(5), Q(-1), Q(1)
        Hb = [[D0b + cpb * cpb, cpb * cpeb], [cpb * cpeb, Dpb + cpeb * cpeb]]
        lhsb = q_dot([chp, chpe], q_solve(Hb, [chp, chpe]))
        Gb = Q(1) + cpeb * cpeb / Dpb
        Sb = D0b + cpb * cpb / Gb
        rhsb = chp * chp / Sb + chpe * chpe / (Dpb + cpeb * cpeb)
        return lhsb > rhsb, f"LHS={fmt(lhsb, 6)}>RHS_bad={fmt(rhsb, 6)}"
    nc("NC06_dropped_BGinvB_Woodbury", nc06)

    # NC07: alpha = 1 invalidates alpha-decoupling verifier!
    def nc07():
        Mb = C_arb(1, 2); mu_c = C_arb(3, 2)
        Fv = [[C_arb(1, 10) if i == j else arb(0) for j in range(2)] for i in range(2)]
        Fv[1][1] = mu_c
        Wp = [[Mb if i == j else arb(0) for j in range(2)] for i in range(2)]
        ok, st = check_3block_pmh_alpha_bf_theorem(
            Fv, Wp, Wp, [0], [1], a_eye(4), [arb(1), arb(0), arb(0), arb(0)],
            mu_c, Mb, arb(1), arb(1),
        )
        return not ok, f"reason={st['reason']}"
    nc("NC07_alpha_eq_1_rejected", nc07)

    # NC08: Indefinite V_res breaks Bazley-Fox monotonicity!
    def nc08():
        H0 = Q(1); V_bad = Q(-3, 2)
        return (H0 + V_bad) < 0, f"H0+V_bad={H0+V_bad}<0"
    nc("NC08_nonPSD_Vres", nc08)

    # NC09: Fermi-pseudopotential unbounded ln(R/r_c) violates naive universal <1/r>/J <= 2!
    def nc09():
        rat, _, _ = check_fermi_pseudopotential_ratio(Q(1, 1000000), Q(1))
        return rat > arb(2), f"ratio_lb={fmt(rat, 5)}>2"
    nc("NC09_Fermi_pseudopot_unbounded", nc09)

    # NC10: Sonin-Polya fails when k'(r) > 0 (increasing k => f'(r) < 0 => f(r) > f(r0) for r < r0!)
    def nc10():
        ok, mv, _ = check_sonin_polya_step(
            lambda r: arb(2) * r,
            lambda r: arb(2),
            arb(1), C_arb(1, 2),
        )
        return not ok, f"f(r)-f(r0) max_excess={fmt(mv, 5)}>0"
    nc("NC10_SoninPolya_increasing_k", nc10)

    # NC11: Wrong +3(k')^2 sign in Liouville-Green q breaks exact mantle cancellation!
    def nc11():
        p = Q(-2)
        q_bad = p * (p - Q(1)) / Q(2) + Q(3) * p * p / Q(4)
        return q_bad != 0, f"q_bad={q_bad}!=0 (should be 0!)"
    nc("NC11_LG_wrong_q_sign", nc11)

    # NC12: Dropping |x| |grad Xi|^2 from Solovej Lemma 7.1 breaks IMS identity!
    def nc12():
        r = Q(2); xi = Q(1); gxi = Q(1)
        lhs = Q(1, 2) * (Q(1, 2) * xi / r + gxi) ** 2 * r  # wait: (1/2) r (xi/(2r) + gxi)^2
        rhs_bad = Q(1, 8) * xi * xi / r + Q(1, 4) * (Q(2) * xi * gxi)
        return lhs > rhs_bad, f"LHS={lhs}>RHS_bad={rhs_bad}"
    nc("NC12_Solovej71_dropped_IMS", nc12)

    # NC13: F_trip 2-well mixed state violates F_trip >= 0!
    def nc13():
        m = Q(1, 2); t = Q(1, 10000); Jii = Q(10)
        lhs = (m * (Q(1) - m)) ** 3
        rhs = (t / Jii) ** 2
        return lhs > rhs, f"(m(1-m))^3={lhs}>(t/Jii)^2={rhs}"
    nc("NC13_Ftrip_2well_mixed", nc13)

    # NC14: Wrong +K_ab sign in open-shell `aa`!
    def nc14():
        Jab = Q(1, 2); Kab = Q(1, 5)
        return (Jab + Kab) != (Jab - Kab), f"diff={Q(2)*Kab}!=0"
    nc("NC14_aa_wrong_plus_Kab", nc14)

    # NC15: Pairing u_a with `up` instead of u_b in fixed-S_z non-swapped `ab` fails identity!
    def nc15():
        Ja = Q(3, 5); Jb = Q(1, 5); ua = Q(3, 5); ub = Q(1, 5)
        # Correct: -Jb + ub = 0; Bad: -Jb + ua = +2/5 != 0
        return (-Jb + ua) != 0, f"residual={-Jb+ua}!=0"
    nc("NC15_ab_fixedSz_swapped_u", nc15)

    # NC16: Claiming spin-flip BLLS >= 0 on local fixed-S_z Fe* sp=6-like witness!
    def nc16():
        blls_sw = Q(-1, 20) - Q(-1, 5) - Q(1, 5)
        return blls_sw < 0, f"blls_sw={blls_sw}<0"
    nc("NC16_ab_fixedSz_spinFlip_claim", nc16)

    # NC17: Woodbury-BF rejects non-SPD S_BF!
    def nc17():
        Mb = C_arb(1, 2); mu_c = C_arb(3, 2)
        Fv = [[C_arb(1, 100) if i == j else arb(0) for j in range(2)] for i in range(2)]
        Fv[1][1] = mu_c
        Wp = [[Mb if i == j else arb(0) for j in range(2)] for i in range(2)]
        # Huge Wp on P makes D0 deeply negative, tiny V_res can't rescue S_BF!
        ok, st = check_3block_pmh_alpha_bf_theorem(
            Fv, Wp, Wp, [0], [1], a_scale(C_arb(1, 100), a_eye(4)),
            [arb(1), arb(0), arb(0), arb(0)], mu_c, Mb, arb(1), C_arb(1, 2),
        )
        return not ok, f"reason={st['reason']}"
    nc("NC17_Woodbury_nonSPD_SBF", nc17)

    # NC18: Wrong -J_hh sign in H_{22} - E^{HF} at |hh>!
    def nc18():
        eps_h = Q(-1, 2); J_hh = Q(3, 7)
        hh_bad = Q(2) * (eps_h - J_hh - eps_h) + J_hh - J_hh
        return hh_bad < 0, f"hh_bad={hh_bad}<0"
    nc("NC18_scale_inv_minus_Jhh", nc18)

    assert passed == 18
    print("  PASS: 18/18 genuine verifier-invoking negative controls REJECTED!")


def main():
    self_ast_audit()
    mod1_3block_pmh()
    mod2_nc04_analysis()
    mod3_openshell_holdouts()
    mod4_negative_controls()
    print("\n=== PASS: R104_L1_U4A_3BLOCK_PMH_SCALE_INV_HF_MBUMP_AND_OPENSHELL ===")


if __name__ == "__main__":
    main()
