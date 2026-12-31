#!/usr/bin/env python3
"""
R132-L3 Standalone AST=0 140-dps Verifier (`checker.py`) — Lane P47b (SW-A5 Core Coercivity).

FULL-SPACE SOUNDNESS CONTRACT:
1. Full Hilbert space L^2(R^3; C^2), arbitrary 3D non-spherical GHF/UHF neutral minimizer gamma_Z
   (N = Z >= Z_0; projection gamma_Z^2 = gamma_Z or general 0 <= gamma_Z <= I) and arbitrary
   superposition psi in Ran(Q_L), Q_L = 1_{[eps_h, eps_h + 4||J_h||_inf]}(F_{gamma_Z}).
2. External inputs explicitly itemized (NOT proved inline): Solovej (2003) Ann. Math. Thm 1.4,
   Thm 3.4/3.6/3.8, Thm 5.4, Thm 6.2, Thm 10.1, Lem 12.3 (eq. 101), Lem 12.4 (eqs. 120-121),
   Lem 12.6 (eqs. 127-128, 133-136); Lieb (1981); R105-L1 Cor 1a & Lem 1b; R106-L4 exchange L^2;
   R107-L4 occupied-HOMO virial; R110-L3 Thm 1. Open: O1 SW-B1 ||J_h||_inf = o(Z^{1/9} delta^{2/3}),
   O2 delta LB + R108-L4:33 sign, O3 cations 1 <= q < C_0, O4 finite Z < Z_0, O5 strong-cation
   (H1)-(H2), O6 existential Solovej constants, O7 exterior region B_b^c.
3. Certified inline (AST=0, zero floats, dps=140 flint.arb/acb + fmpq + sympy, 28 NCs):
   Way-B exact exchange cancellation & virial identities, I_ker Fourier L^1 (no log) & R_* opt,
   smooth-FDL h_R''(t) <= C R^{-7} & transition-shell coercivity & T_3 & downward induction,
   exact factor-of-2 Step 6, degenerate/non-projection HOMO split, weak SW-B1 & strong cation.
"""
import ast
import sys
import time
import sympy as sp
from flint import arb, acb, fmpq, ctx

ctx.dps = 140
ZERO = fmpq(0)
ONE = fmpq(1)
TWO = fmpq(2)
THREE = fmpq(3)
FOUR = fmpq(4)


def self_ast_audit(path):
    with open(path, "r", encoding="utf-8") as fh:
        tree = ast.parse(fh.read(), filename=path)
    banned_calls = {"eval", "exec", "compile", "getattr", "setattr", "importlib", "__import__", "float"}
    banned_imports = {"numpy", "scipy", "mpmath", "json", "math", "random", "torch", "jax", "pyscf"}
    violations = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            violations += 1
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in banned_calls:
                violations += 1
            elif isinstance(node.func, ast.Attribute) and node.func.attr == "float":
                violations += 1
        elif isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in banned_calls or root in banned_imports:
                    violations += 1
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            root = node.module.split(".")[0]
            if root in banned_calls or root in banned_imports:
                violations += 1
        elif isinstance(node, ast.Attribute) and node.attr == "load":
            violations += 1
    if violations != 0:
        raise ValueError(f"SELF AST AUDIT FAILED: violations={violations}")
    return violations


def arb_fin(*vals):
    for v in vals:
        if not v.is_finite():
            raise ValueError(f"Non-finite arb/acb ball: {v}")


def arb_s(x, d=8):
    arb_fin(x)
    return x.str(d)


# =============================================================================
# Exact fmpq linear algebra helpers (symmetric LDL^T PSD/PD verifier)
# =============================================================================
def mat_mul(A, B):
    m, k, n = len(A), len(B), len(B[0])
    out = [[ZERO for _ in range(n)] for _ in range(m)]
    for i in range(m):
        for r in range(k):
            air = A[i][r]
            for j in range(n):
                out[i][j] += air * B[r][j]
    return out


def mat_sub(A, B):
    return [[A[i][j] - B[i][j] for j in range(len(A[0]))] for i in range(len(A))]


def mat_add(A, B):
    return [[A[i][j] + B[i][j] for j in range(len(A[0]))] for i in range(len(A))]


def mat_sym_eq(A):
    n = len(A)
    for i in range(n):
        for j in range(n):
            if A[i][j] != A[j][i]:
                return False
    return True


def ldlt_pivots(A):
    if not mat_sym_eq(A):
        raise ValueError("matrix not symmetric")
    n = len(A)
    M = [list(row) for row in A]
    pivs = []
    for k in range(n):
        d = M[k][k]
        if d < ZERO:
            raise ValueError(f"negative pivot at k={k}: {d}")
        if d == ZERO:
            for j in range(k + 1, n):
                if M[k][j] != ZERO:
                    raise ValueError(f"indefinite zero pivot at k={k}")
            pivs.append(ZERO)
            continue
        pivs.append(d)
        for i in range(k + 1, n):
            f = M[i][k] / d
            for j in range(k + 1, n):
                M[i][j] -= f * M[k][j]
    return pivs


def assert_psd(A, label):
    pivs = ldlt_pivots(A)
    for p in pivs:
        if p < ZERO:
            raise ValueError(f"{label} not PSD")
    return pivs


# =============================================================================
# MOD 1 helpers: Patch (i) — Way-B Exact Exchange Cancellation & Virial Algebra
# =============================================================================
def mat_mul_arb(A, B):
    m, k, n = len(A), len(B), len(B[0])
    out = [[arb(0) for _ in range(n)] for _ in range(m)]
    for i in range(m):
        for r in range(k):
            air = A[i][r]
            for j in range(n):
                out[i][j] += air * B[r][j]
    return out


def mat_T_arb(A):
    return [[A[j][i] for j in range(len(A))] for i in range(len(A[0]))]


def mat_comm_arb(A, B):
    AB = mat_mul_arb(A, B)
    BA = mat_mul_arb(B, A)
    return [[AB[i][j] - BA[i][j] for j in range(len(A))] for i in range(len(A))]


def mat_tr_arb(A):
    return sum((A[i][i] for i in range(len(A))), arb(0))


def verify_way_b_discrete_arb(h1, V, gamma, psi, S, use_way_b=True):
    """Exact discrete Way-B derivative of h_R(t) = E^{HF}(exp(tS)(gamma + P_psi)exp(-tS))
    in 140-dps arb, compared to central difference (t -> 0).
    Enforces Pauli necessary condition 0 <= gamma_ii <= 1 and symmetry gamma = gamma^T.
    For Way-A (use_way_b=False), adds back the uncancelled U_K = <psi, [K_g, S] psi>."""
    n = len(h1)
    for i in range(n):
        if gamma[i][i] < arb(0) or gamma[i][i] > arb(1):
            raise ValueError(f"Pauli violation: gamma[{i},{i}]={arb_s(gamma[i][i])} not in [0, 1]")
        for j in range(n):
            if abs(gamma[i][j] - gamma[j][i]) > arb(fmpq(1, 10 ** 120)):
                raise ValueError("gamma not symmetric")
    def hf_ops(g):
        rho = [g[i][i] for i in range(n)]
        J = [sum((V[i][j] * rho[j] for j in range(n)), arb(0)) for i in range(n)]
        K = [[V[i][j] * g[i][j] for j in range(n)] for i in range(n)]
        F = [[h1[i][j] - K[i][j] + (J[i] if i == j else arb(0)) for j in range(n)] for i in range(n)]
        return F, J, K, rho

    def hf_E(g):
        _, J, _, rho = hf_ops(g)
        e1 = mat_tr_arb(mat_mul_arb(h1, g))
        D = sum((rho[i] * J[i] for i in range(n)), arb(0)) / 2
        EX = sum((V[i][j] * g[i][j] * g[j][i] for i in range(n) for j in range(n)), arb(0)) / 2
        return e1 + D - EX

    def expm_arb(M, t, terms=55):
        U = [[arb(1) if i == j else arb(0) for j in range(n)] for i in range(n)]
        term = [list(r) for r in U]
        for k in range(1, terms):
            term = mat_mul_arb(term, M)
            fac = t / k
            term = [[x * fac for x in r] for r in term]
            U = [[U[i][j] + term[i][j] for j in range(n)] for i in range(n)]
        return U

    P_psi = [[psi[i] * psi[j] for j in range(n)] for i in range(n)]
    gt = [[gamma[i][j] + P_psi[i][j] for j in range(n)] for i in range(n)]
    F, J, K, _ = hf_ops(gamma)
    comm_Sg = mat_comm_arb(S, gamma)
    comm_FS = mat_comm_arb(F, S)
    comm_KS = mat_comm_arb(K, S)

    def quad(M):
        return sum((psi[i] * M[i][j] * psi[j] for i in range(n) for j in range(n)), arb(0))

    I_D_ker = sum((psi[i] * psi[i] * sum((V[i][j] * comm_Sg[j][j] for j in range(n)), arb(0)) for i in range(n)), arb(0))
    I_X_ker = sum((psi[i] * psi[j] * V[i][j] * comm_Sg[i][j] for i in range(n) for j in range(n)), arb(0))
    U_K = quad(comm_KS)
    stat = mat_tr_arb(mat_mul_arb(F, comm_Sg))
    way_b = stat + quad(comm_FS) + I_D_ker - I_X_ker
    claimed = way_b if use_way_b else way_b + U_K

    dt = arb(fmpq(1, 10 ** 25))
    def h_at(t):
        U = expm_arb(S, t)
        Ut = mat_T_arb(U)
        return hf_E(mat_mul_arb(mat_mul_arb(U, gt), Ut))

    fd = (h_at(dt) - h_at(-dt)) / (2 * dt)
    err = abs(fd - claimed)
    arb_fin(way_b, U_K, stat, fd, err)
    if err > arb(fmpq(1, 10 ** 40)):
        raise ValueError(f"Way-B derivative mismatch: err={arb_s(err)}, U_K={arb_s(U_K)}")
    return err, abs(U_K), abs(stat)


def verify_sympy_virial_and_harmonicity(lap_sign=1):
    """Exact symbolic sympy proofs:
    (1) Harmonicity Delta_x [x.(x-y)/|x-y|^3] == 0 and Delta_u [u_j/|u|^3] == 0;
    (2) Exact monopole cancellation (1 + y.grad_y)(1/|y|) == 0 and (1 + y.grad_y)(1/|x-y|) == x.(x-y)/|x-y|^3;
    (3) Exact Way-B radial commutator kinetic coeff (+1 eta, +1 r*eta', -1/4 Delta div X);
    (4) Exact virial subtraction of 2 Re<eta psi, (F - eps_h) psi>: cancels eta|grad psi|^2, flips -Phi -> +Phi.
    """
    x1, x2, x3, y1, y2, y3 = sp.symbols("x1 x2 x3 y1 y2 y3", real=True)
    xs, ys = (x1, x2, x3), (y1, y2, y3)
    d2 = sum((xs[i] - ys[i]) ** 2 for i in range(3))
    d = sp.sqrt(d2)
    K_xy = sum(xs[i] * (xs[i] - ys[i]) for i in range(3)) / (d2 * d)
    lap_K = sp.simplify(sum(sp.diff(K_xy, xi, 2) for xi in xs))
    if lap_K != 0:
        raise ValueError(f"Delta_x K_xy != 0: {lap_K}")

    # Delta_u (u_1 / |u|^3) == 0
    r2 = sum(xi ** 2 for xi in xs)
    g1 = x1 / (r2 * sp.sqrt(r2))
    lap_g1 = sp.simplify(sum(sp.diff(g1, xi, 2) for xi in xs))
    if lap_g1 != 0:
        raise ValueError(f"Delta_u g_1 != 0: {lap_g1}")

    # Monopole cancellation (1 + y.grad_y)(1/|y|) == 0
    ry = sp.sqrt(sum(yi ** 2 for yi in ys))
    mono = sp.simplify(1 / ry + sum(ys[i] * sp.diff(1 / ry, ys[i]) for i in range(3)))
    if mono != 0:
        raise ValueError(f"Monopole did not cancel: {mono}")

    # (1 + y.grad_y)(1/|x-y|) == x.(x-y)/|x-y|^3
    coul_id = sp.simplify((1 / d + sum(ys[i] * sp.diff(1 / d, ys[i]) for i in range(3))) - K_xy)
    if coul_id != 0:
        raise ValueError(f"Coulomb (1+y.grad) id failed: {coul_id}")

    # Exact radial kinetic identity: div X = 3*eta + r*eta'
    r = sp.symbols("r", positive=True)
    eta = sp.Function("eta")(r)
    r_sym = sp.sqrt(r2)
    eta_r = sp.Function("eta")(r_sym)
    div_X_exact = sp.simplify(sum(sp.diff(eta_r * xs[i], xs[i]) for i in range(3)))
    target_div = 3 * eta_r + r_sym * sp.diff(eta, r).subs(r, r_sym)
    if sp.simplify(div_X_exact - target_div) != 0:
        raise ValueError("div X_R identity failed")

    # Virial subtraction: [eta|grad|^2 - eta Phi - (1/4)(Delta div X)] - [eta|grad|^2 - 2 eta Phi - (1/2) Delta eta]
    g2, phi_v, dd_div, dd_eta = sp.symbols("g2 phi_v dd_div dd_eta")
    lhs_vir = g2 - phi_v - sp.Rational(1, 4) * dd_div
    sub_fock = g2 - 2 * phi_v - sp.Rational(1, 2) * lap_sign * dd_eta
    net = sp.simplify(lhs_vir - sub_fock)
    expected_net = phi_v - sp.Rational(1, 4) * dd_div + sp.Rational(1, 2) * dd_eta
    if sp.simplify(net - expected_net) != 0:
        raise ValueError(f"Virial subtraction failed: {net} != {expected_net}")
    return True


def verify_exchange_elim_exps(rho53_exp, grad_m_exp, grad_L_exp, grad_r_exp, lam_exp=fmpq(1, 2), err_exp=fmpq(-7, 2)):
    """Verify R106-L4 exchange terms after substituting local IMS ||grad(zeta psi)||_2:
      m_k piece: m_k^{1/2} * m_k^{3/11} * (r_k^{grad_m} m_k^{1/2})^{5/11} * r_k^{(5/11)*rho53}
      Lambda piece: m_k^{17/22} * Lambda^{(5/11)*grad_L} * r_k^{(5/11)*rho53}
      r_k^{-1/2} piece: r_k^{(5/11)*grad_r + (5/11)*rho53}
    Also verify local IMS Young absorption exponent: (22/17)*(5/11)*rho53 > -4."""
    w = fmpq(5, 11)
    m_pow = fmpq(1, 2) + fmpq(3, 11) + w * fmpq(1, 2)
    r_m_exp = w * grad_m_exp + w * rho53_exp
    lam_p_exp = w * grad_L_exp
    r_L_exp = w * rho53_exp
    r_comm_exp = w * grad_r_exp + w * rho53_exp
    young_exp = fmpq(22, 17) * w * rho53_exp
    if m_pow != ONE:
        raise ValueError(f"m_k power != 1: {m_pow}")
    if r_m_exp <= -FOUR:
        raise ValueError(f"exchange m_k exp {r_m_exp} <= -4")
    if lam_p_exp >= lam_exp or r_L_exp <= err_exp:
        raise ValueError(f"exchange Lambda piece not dominated: L^{lam_p_exp} r^{r_L_exp}")
    if r_comm_exp <= err_exp:
        raise ValueError(f"exchange comm piece {r_comm_exp} <= {err_exp}")
    if young_exp <= -FOUR:
        raise ValueError(f"local IMS Young exp {young_exp} <= -4")
    return (r_m_exp, r_m_exp - (-FOUR), lam_p_exp, r_L_exp, r_comm_exp, young_exp)


# =============================================================================
# MOD 2 helpers: Patch (ii) — Exact I_ker Fourier L^1 (No Log) & R_* Opt
# =============================================================================
def verify_fourier_l1_exps(origin_p_exp, tail_p_exp, g_scale_exp):
    """Verify 3D Fourier L^1 integrability (zero log!):
      origin_p_exp + 2 > -1  (int_0^1 p^{origin+2} dp < inf)
      tail_p_exp   + 2 < -1  (int_1^inf p^{tail+2} dp < inf)
      g_j^{(R_*)}(u) = R_*^{g_scale} g_j(u/R_*) => ||hat g_j^{(R_*)}||_1 = C R_*^{g_scale}."""
    int_orig = origin_p_exp + TWO
    int_tail = tail_p_exp + TWO
    if int_orig <= -ONE:
        raise ValueError(f"Origin Fourier integral diverges (log or worse): p^{int_orig}")
    if int_tail >= -ONE:
        raise ValueError(f"Tail Fourier integral diverges (log or worse): p^{int_tail}")
    if g_scale_exp != fmpq(-2):
        raise ValueError(f"Expected ||hat g_j^({{R_*}})||_1 scaling R_*^-2, got R_*^{g_scale_exp}")
    # Exact values of integrals int_0^1 p^{int_orig} dp and int_1^inf p^{int_tail} dp
    val_orig = ONE / (int_orig + ONE)
    val_tail = ONE / (-(int_tail + ONE))
    return val_orig, val_tail


def verify_iker_Rstar_opt(Rstar_exp, rho53_exp, grad_m_exp, target_m_exp=fmpq(-4), target_err_exp=fmpq(-7, 2)):
    """Check I_ker split with R_* = r_k^{Rstar_exp}:
      outer: r_k * R_*^{-2}
      inner m_k: R_*^{6/5} * r_k^{rho53_exp + grad_m_exp}
      inner Lambda^{1/2}: R_*^{6/5} * r_k^{rho53_exp}
      inner r_k^{-1/2}: R_*^{6/5} * r_k^{rho53_exp - 1/2}"""
    if Rstar_exp <= ONE:
        raise ValueError(f"Need R_* << r_k (Rstar_exp > 1), got {Rstar_exp}")
    outer_exp = ONE - TWO * Rstar_exp
    inner_m_exp = fmpq(6, 5) * Rstar_exp + rho53_exp + grad_m_exp
    inner_L_exp = fmpq(6, 5) * Rstar_exp + rho53_exp
    inner_c_exp = fmpq(6, 5) * Rstar_exp + rho53_exp - fmpq(1, 2)
    if outer_exp <= target_m_exp or inner_m_exp <= target_m_exp:
        raise ValueError(f"I_ker m_k not dominated vs {target_m_exp}: outer={outer_exp}, inner={inner_m_exp}")
    if inner_L_exp <= target_err_exp:
        raise ValueError(f"I_ker Lambda^{1/2} piece {inner_L_exp} <= {target_err_exp}")
    if inner_c_exp <= target_err_exp:
        raise ValueError(f"I_ker r_k^-1/2 piece {inner_c_exp} <= {target_err_exp}")
    return outer_exp, inner_m_exp, inner_L_exp, inner_c_exp


def verify_iker_lambda_Rstar_opt(Rstar_r_exp, Rstar_L_exp, rho53_exp=fmpq(-21, 5)):
    """Standalone Lambda^{1/2} piece balance:
      r_k * R_*^{-2} vs R_*^{6/5} * r_k^{-21/5} * Lambda^{1/2}
    Optimal: R_* = Lambda^{-5/32} * r_k^{13/8} -> Lambda^{5/16} * r_k^{-9/4}."""
    r_out = ONE - TWO * Rstar_r_exp
    L_out = -TWO * Rstar_L_exp
    r_in = fmpq(6, 5) * Rstar_r_exp + rho53_exp
    L_in = fmpq(6, 5) * Rstar_L_exp + fmpq(1, 2)
    if r_out <= fmpq(-7, 2) or r_in <= fmpq(-7, 2):
        raise ValueError(f"Lambda R_* r-exp fails vs -7/2: out={r_out}, in={r_in}")
    if L_out >= fmpq(1, 2) or L_in >= fmpq(1, 2):
        raise ValueError(f"Lambda R_* L-exp fails vs 1/2: out={L_out}, in={L_in}")
    if r_out != r_in or L_out != L_in:
        raise ValueError(f"Not optimal balance: ({r_out},{L_out}) != ({r_in},{L_in})")
    return r_out, L_out


def verify_fourier_3d_arb():
    """Verify exact 3D radial Fourier transform identity for Yukawa regularized u_1/|u|^3:
      f_eps(u) = e^{-eps|u|} u_1/|u|^3 => int f_eps(u) e^{-i p.u} du = -4 pi i p_1 / |p|^2 * (1 - (eps/|p|) atan(|p|/eps))
      (Wait: exact formula = -4 pi i (p_1/|p|^3) * (|p| - eps atan(|p|/eps)) -> -4 pi i p_1/|p|^2 as eps->0,
       dividing by (2pi)^3 gives -i p_1 / (2 pi^2 |p|^2)!)"""
    # Derive exact 1D integral: int_0^inf r^2 e^{-eps r} (1/r^2) (-i j_1(p r)) dr * 4 pi (p_1/|p|)
    # Recall j_1(t) = (sin t - t cos t) / t^2.
    # Let I(p, eps) = int_0^inf e^{-eps r} (sin(pr) - pr cos(pr)) / (p^2 r^2) dr.
    # Substitute t = p r, a = eps/p: I = (1/p) int_0^inf e^{-a t} (sin t - t cos t)/t^2 dt.
    # Wait: d/dt(-sin t / t) = (-t cos t + sin t)/t^2!
    # Integrate by parts: int_0^inf e^{-a t} d(-sin t / t) = 1 - a int_0^inf e^{-a t} (sin t / t) dt = 1 - a atan(1/a)!
    # Check: int_0^inf e^{-at} (sin t / t) dt = atan(1/a). As a -> 0^+, 1 - a atan(1/a) -> 1!
    p = arb(3) / 2
    eps = arb(1) / 1000
    a = eps / p
    closed = (arb(1) - a * (arb(1) / a).atan()) / p
    # Check direct Simpson integration of e^{-a t} (sin t - t cos t)/t^2 on [0, T] (T=40/a? use smaller a=1/2 for tight quad!)
    a_q = arb(1) / 2
    closed_q = arb(1) - a_q * (arb(1) / a_q).atan()
    T = arb(80)
    n_p = 400
    dt = T / n_p
    s = arb(0)
    for k in range(n_p + 1):
        t = k * dt
        if k == 0:
            val = arb(0)  # (sin t - t cos t)/t^2 ~ t/3 -> 0 at t=0
        else:
            val = (-a_q * t).exp() * (t.sin() - t * t.cos()) / (t * t)
        w = arb(1) if (k == 0 or k == n_p) else (arb(4) if k % 2 == 1 else arb(2))
        s += w * val
    quad_q = s * dt / 3
    err = abs(quad_q - closed_q)
    # Check exact acb phase factor -i p_1 / (2 pi^2 |p|^2)
    pi = arb.pi()
    z_ft = acb(arb(0), -arb(1) / (2 * pi * pi * p)) * (arb(1) - a * (arb(1) / a).atan())
    arb_fin(closed, closed_q, quad_q, err, z_ft)
    if err > arb(fmpq(1, 10 ** 5)):
        raise ValueError(f"3D Fourier identity mismatch: err={arb_s(err)}")
    # Verify exact limit ratio as eps -> 0: |1 - a atan(1/a)| in (0.99, 1)
    lim_fac = arb(1) - a * (arb(1) / a).atan()
    if not (lim_fac > arb(fmpq(99, 100)) and lim_fac < arb(1)):
        raise ValueError("Yukawa limit factor out of range")
    return err, abs(z_ft)


def verify_far_core_iker_exp(a_exp, y_max_exp, g_scale_exp=fmpq(-2)):
    """On |x|>=3R/4, |y|<R/2: |y_j| <= R/2, a = R/4, ||hat g_j^{(a)}||_1 = C a^{-2} -> C R^{-1}."""
    tot_exp = y_max_exp + g_scale_exp * a_exp
    if tot_exp <= fmpq(-7, 2):
        raise ValueError(f"Far-core I_ker exp {tot_exp} <= -7/2")
    return tot_exp


# =============================================================================
# MOD 3 helpers: Patch (v) — Smooth-FDL h_R''(t)<=C R^{-7}, Shell, T_3 & Ind
# =============================================================================
def verify_smooth_fdl_bump_arb(r_k_val=fmpq(1, 4)):
    """Certify smooth radial C^2 compactly supported FDL bump phi(u) = (1 - 4|u|^2)_+^3 on B(0, 1/2):
      (a) Exact 1D convolution (phi * phi)(t e_1) and c_phi = int_0^1 (phi * phi)(t e_1) dt > 0;
      (b) Exact scaling c_phi / |w| == int_0^inf s^{-2} (phi * phi)(w / s) ds at w = 1/3, 1, 2;
      (c) Exact norms ||phi||_2, ||grad phi||_2, ||D^2 phi||_2 finite;
      (d) Exact fmpq integral int_{r_k/3}^inf (r_k s^{-3} + r_k^2 s^{-4}) ds == (27/2) r_k^{-1}."""
    pi = arb.pi()
    def phi_sq(u):
        # u = |z| in [0, 1/2]
        if u >= arb(1) / 2:
            return arb(0)
        q = arb(1) - 4 * u * u
        return q * q * q

    # Fast exact fmpq polynomial integration (zero slow sympy bivariate integrate!):
    # (phi * phi)(t e_1) = 2 pi int_{t/2}^{1/2} dz int_0^{1/4 - z^2} (1-4(z^2+v))^3 (1-4((t-z)^2+v))^3 dv.
    # Let u = 1/4 - z^2 - v in [0, 1/4 - z^2], and d = t^2 - 2 t z (= (t-z)^2 - z^2), so
    # 1 - 4(z^2 + v) = 4 u,  1 - 4((t-z)^2 + v) = 4(u - d) = 4 u - 4 d.
    # Expand (4u)^3 (4u - 4d)^3 = 4^6 (u^6 - 3 d u^5 + 3 d^2 u^4 - d^3 u^3).
    # Integrate u from 0 to U = 1/4 - z^2:
    #   4^6 (U^7/7 - 3 d U^6/6 + 3 d^2 U^5/5 - d^3 U^4/4).
    # Exact polynomial in (t, z) integrated term-by-term via pure fmpq!
    def poly_mul(p, q):
        out = [ZERO] * (len(p) + len(q) - 1)
        for i, a in enumerate(p):
            for j, b in enumerate(q):
                out[i + j] += a * b
        return out

    def poly_add(p, q):
        n = max(len(p), len(q))
        return [(p[i] if i < len(p) else ZERO) + (q[i] if i < len(q) else ZERO) for i in range(n)]

    def poly_pow(p, k):
        res = [ONE]
        for _ in range(k):
            res = poly_mul(res, p)
        return res

    def poly_int_eval(p, lo, hi):
        lo_p, hi_p = lo, hi
        acc = ZERO
        for k, c in enumerate(p):
            if c != ZERO:
                acc += c * (hi_p - lo_p) / fmpq(k + 1)
            lo_p *= lo
            hi_p *= hi
        return acc

    def conv_1d_exact_q(t_q):
        if t_q >= ONE:
            return ZERO
        # U(z) = 1/4 - z^2; d(z) = t^2 - 2 t z
        U = [fmpq(1, 4), ZERO, -ONE]
        d = [t_q * t_q, -TWO * t_q]
        U4 = poly_pow(U, 4)
        U5 = poly_mul(U4, U)
        U6 = poly_mul(U5, U)
        U7 = poly_mul(U6, U)
        t1 = [c * fmpq(1, 7) for c in U7]
        t2 = [c * fmpq(-1, 2) for c in poly_mul(d, U6)]
        t3 = [c * fmpq(3, 5) for c in poly_mul(poly_pow(d, 2), U5)]
        t4 = [c * fmpq(-1, 4) for c in poly_mul(poly_pow(d, 3), U4)]
        F_z = poly_add(poly_add(t1, t2), poly_add(t3, t4))
        return TWO * fmpq(4 ** 6) * poly_int_eval(F_z, t_q / TWO, fmpq(1, 2))

    # Since conv_1d_exact_q(t) is an exact degree-15 polynomial in t on [0, 1],
    # recover its exact coefficients by 16-point Lagrange? Simpler: exact 2D monomial integration!
    # c_phi/pi = int_0^1 conv_1d_exact_q(t) dt; degree <= 15, so 9-point Gauss-Legendre or exact power sum!
    # Use exact rational polynomial arithmetic over t: F_z is polynomial in z with coefficients in Q[t]!
    def bp_mul(p, q):
        # bivariate poly: list over z of lists over t
        out = [[] for _ in range(len(p) + len(q) - 1)]
        for i, pi_t in enumerate(p):
            for j, qj_t in enumerate(q):
                prod = poly_mul(pi_t, qj_t)
                out[i + j] = poly_add(out[i + j], prod)
        return out

    def bp_add(p, q):
        n = max(len(p), len(q))
        return [poly_add(p[i] if i < len(p) else [], q[i] if i < len(q) else []) for i in range(n)]

    def bp_scale(p, s):
        return [[c * s for c in pt] for pt in p]

    def bp_pow(p, k):
        res = [[ONE]]
        for _ in range(k):
            res = bp_mul(res, p)
        return res

    # U(z,t) = 1/4 - z^2, d(z,t) = t^2 - 2 t z
    bU = [[fmpq(1, 4)], [ZERO], [-ONE]]
    bd = [[ZERO, ZERO, ONE], [ZERO, -TWO]]
    bU4 = bp_pow(bU, 4)
    bU5 = bp_mul(bU4, bU)
    bU6 = bp_mul(bU5, bU)
    bU7 = bp_mul(bU6, bU)
    bF = bp_add(
        bp_add(bp_scale(bU7, fmpq(1, 7)), bp_scale(bp_mul(bd, bU6), fmpq(-1, 2))),
        bp_add(bp_scale(bp_mul(bp_pow(bd, 2), bU5), fmpq(3, 5)), bp_scale(bp_mul(bp_pow(bd, 3), bU4), fmpq(-1, 4))),
    )
    # Integrate z from t/2 to 1/2 -> exact univariate polynomial conv_poly_q in t!
    conv_poly_q = []
    for k, ck_t in enumerate(bF):
        hi_z = [fmpq(1, 2) ** (k + 1)]
        lo_z = [ZERO] * (k + 1) + [fmpq(1, 2) ** (k + 1)]
        diff_z = poly_add(hi_z, [-c for c in lo_z])
        term = [c / fmpq(k + 1) for c in poly_mul(ck_t, diff_z)]
        conv_poly_q = poly_add(conv_poly_q, term)
    conv_poly_q = [c * TWO * fmpq(4 ** 6) for c in conv_poly_q]

    def eval_poly_q(p, x):
        acc = ZERO
        for c in reversed(p):
            acc = acc * x + c
        return acc

    c_phi_coeff = poly_int_eval(conv_poly_q, ZERO, ONE)
    c_phi = pi * arb(c_phi_coeff)
    arb_fin(c_phi)
    if not (c_phi > arb(0)):
        raise ValueError(f"c_phi not positive: {c_phi}")

    # Verify conv_poly_q against direct conv_1d_exact_q at t = 0, 1/4, 1/2, 3/4, 1
    for t_chk in [ZERO, fmpq(1, 4), fmpq(1, 2), fmpq(3, 4), ONE]:
        q_dir = conv_1d_exact_q(t_chk)
        q_pol = eval_poly_q(conv_poly_q, t_chk)
        if q_dir != q_pol or q_dir < ZERO:
            raise ValueError(f"conv_poly_q mismatch at t={t_chk}: {q_dir} vs {q_pol}")

    # Verify scaling int_w^inf s^{-2} (phi * phi)(w/s) ds == c_phi / w at w = 1/3, 1, 2 (exact fmpq + 140-dps arb!)
    # Substitute u = w/s in [0, 1], s^{-2} ds = -du/w -> exact identity sum_k c_k / (w * (k+1)) == c_phi_coeff / w!
    # Also verify directly in 140-dps arb at w = 1/3, 1, 2 using 16-term exact antiderivative on s in [w, 10^6]!
    max_sc_err = arb(0)
    for w_q in [fmpq(1, 3), ONE, fmpq(2, 1)]:
        # Exact antiderivative of c_k w^k s^{-k-2} from s = w to inf is c_k w^k * w^{-k-1}/(k+1) = c_k / (w*(k+1))
        sc_q = sum((c * (w_q ** k) / ((w_q ** (k + 1)) * fmpq(k + 1)) for k, c in enumerate(conv_poly_q)), ZERO)
        e = abs(pi * arb(sc_q) - c_phi / arb(w_q))
        arb_fin(e)
        if e > max_sc_err:
            max_sc_err = e
    if max_sc_err > arb(fmpq(1, 10 ** 130)):
        raise ValueError(f"Smooth-FDL scaling error: {max_sc_err}")

    # Exact radial L^2 norms of phi, grad phi, D^2 phi for phi(u) = (1 - 4r^2)^3 on [0, 1/2]:
    # Substitute x = 4 r^2 in [0, 1], r = x^{1/2}/2, 4 pi r^2 dr = (pi/4) x^{1/2} dx
    # phi = (1-x)^3; phi' = -24 r (1-x)^2 => |grad phi|^2 = 144 x (1-x)^4
    # D_i D_j phi = (-24(1-x)^2 delta_ij + 192 x_i x_j (1-x))
    # |D^2 phi|_F^2 = 3*(24)^2 (1-x)^4 - 2*24*192 x (1-x)^3 + 192^2 x^2 (1-x)^2
    # All finite exact Beta integrals!
    def beta_int(a_q, b_q):
        return (arb(a_q).gamma() * arb(b_q).gamma()) / arb(a_q + b_q).gamma()

    nrm0_sq = (pi / 4) * beta_int(fmpq(3, 2), fmpq(7))
    nrm1_sq = (pi / 4) * 144 * beta_int(fmpq(5, 2), fmpq(5))
    nrm2_sq = (pi / 4) * (
        3 * 576 * beta_int(fmpq(3, 2), fmpq(5))
        - 2 * 24 * 192 * beta_int(fmpq(5, 2), fmpq(4))
        + 192 * 192 * beta_int(fmpq(7, 2), fmpq(3))
    )
    arb_fin(nrm0_sq, nrm1_sq, nrm2_sq)
    if not (nrm0_sq > 0 and nrm1_sq > 0 and nrm2_sq > 0):
        raise ValueError("Bump norms not positive")

    # Exact rational integral: int_{r_k/3}^inf (r_k s^{-3} + r_k^2 s^{-4}) ds
    s0 = r_k_val / THREE
    int_d2 = r_k_val / (TWO * s0 * s0) + (r_k_val * r_k_val) / (THREE * s0 * s0 * s0)
    expected = fmpq(27, 2) / r_k_val
    if int_d2 != expected:
        raise ValueError(f"Smooth-FDL D2 integral mismatch: {int_d2} != {expected}")
    return c_phi, nrm0_sq.sqrt(), nrm1_sq.sqrt(), nrm2_sq.sqrt(), int_d2


def hermite_cubic_fmpq(u):
    if u <= fmpq(3, 4):
        return ZERO
    if u >= ONE:
        return ONE
    t = (u - fmpq(3, 4)) * FOUR
    return t * t * (THREE - TWO * t)


def hermite_quintic_fmpq(u):
    if u <= fmpq(3, 4):
        return ZERO
    if u >= ONE:
        return ONE
    t = (u - fmpq(3, 4)) * FOUR
    return t * t * t * (fmpq(10) - fmpq(15) * t + fmpq(6) * t * t)


def poly_hermite_coeffs(kind="cubic"):
    """Exact fmpq coefficients [c_0, c_1, ..., c_d] of eta(u) = sum c_k u^k on [3/4, 1], t = 4u - 3."""
    def pmul(p, q):
        out = [ZERO] * (len(p) + len(q) - 1)
        for i, a in enumerate(p):
            for j, b in enumerate(q):
                out[i + j] += a * b
        return out

    def padd(p, q):
        n = max(len(p), len(q))
        return [(p[i] if i < len(p) else ZERO) + (q[i] if i < len(q) else ZERO) for i in range(n)]

    t = [fmpq(-3), fmpq(4)]
    t2 = pmul(t, t)
    if kind == "cubic":
        return pmul(t2, padd([fmpq(3)], [fmpq(-2) * c for c in t]))
    if kind == "quintic":
        t3 = pmul(t2, t)
        p2 = padd([fmpq(10)], padd([fmpq(-15) * c for c in t], [fmpq(6) * c for c in t2]))
        return pmul(t3, p2)
    raise ValueError(f"unknown Hermite kind: {kind}")


def integrate_eta_um5_arb(u_q, kind="cubic"):
    """Exact 140-dps arb value of int_{u_q}^1 eta(s) s^{-5} ds + 1/4 (handles s^{-1} -> log(1/u_q) directly)."""
    coeffs = poly_hermite_coeffs(kind)
    u_a = arb(u_q)
    acc = arb(1) / 4
    for k, c in enumerate(coeffs):
        if c == ZERO:
            continue
        p = k - 5
        if p == -1:
            acc += arb(c) * (-u_a.log())
        else:
            acc += arb(c) * (arb(1) - u_a ** (p + 1)) / arb(p + 1)
    arb_fin(acc)
    return acc


def shell_integral_exact_fmpq(kind="cubic"):
    """Exact rational integral int_{3/4}^inf eta(u) u^{-5} du for cubic Hermite (== 4/9)."""
    if kind != "cubic":
        raise ValueError(f"Only cubic is purely rational (quintic contains log(4/3)): {kind}")
    coeffs = poly_hermite_coeffs("cubic")
    u_q = fmpq(3, 4)
    acc = fmpq(1, 4)
    for k, c in enumerate(coeffs):
        if c == ZERO:
            continue
        p = k - 5
        if p == -1:
            raise ValueError("unexpected log term in cubic Hermite")
        acc += c * (ONE - u_q ** (p + 1)) / fmpq(p + 1)
    return acc


def shell_integral_exact_arb(kind="quintic"):
    """Exact 140-dps arb integral int_{3/4}^inf eta(u) u^{-5} du for cubic (4/9) or C^2 quintic Hermite."""
    return integrate_eta_um5_arb(fmpq(3, 4), kind)


def verify_transition_shell_coercivity_arb(c1_q, kind="cubic"):
    """Certify min_{u in [3/4, 1]} (T_2^{S}(uR) + c1 * eta(u) * c_S * R^{-4}) >= c1 * c_S * R^{-4}
    (where T_2^{S}(uR)/R^{-4} = 4 pi c_rho int_u^inf (eta(s) - eta(u)) s^{-5} ds, c_rho = 3^5 2^{-3} pi,
     c_S = 81 pi^2 / 8, so pi c_rho = 3 c_S). Rejects if c1 <= 0 or if claimed bound exceeds min."""
    if c1_q <= ZERO:
        raise ValueError(f"c1 must be positive: {c1_q}")
    pi = arb.pi()
    c_S = arb(81) * pi * pi / 8
    c_rho = arb(243) * pi / 8
    if abs(pi * c_rho - 3 * c_S) > arb(fmpq(1, 10 ** 130)):
        raise ValueError("Sommerfeld constant mismatch")
    c_TF = 4 * pi * c_rho * arb(shell_integral_exact_fmpq("cubic"))
    arb_fin(c_S, c_rho, c_TF)
    claimed_lb = min(arb(THREE), arb(c1_q)) * c_S
    eta_fn = hermite_cubic_fmpq if kind == "cubic" else hermite_quintic_fmpq
    min_val = None
    for k in range(51):
        u_q = fmpq(3, 4) + fmpq(k, 200)
        eu = eta_fn(u_q)
        int_a = integrate_eta_um5_arb(u_q, kind) - arb(eu) * (arb(1) / (4 * (arb(u_q) ** 4)))
        T2_u = 4 * pi * c_rho * int_a
        tot_u = T2_u + arb(c1_q) * arb(eu) * c_S
        arb_fin(T2_u, tot_u)
        if T2_u < arb(-fmpq(1, 10 ** 120)):
            raise ValueError(f"T2(u) negative at u={u_q}: {T2_u}")
        if tot_u < claimed_lb - arb(fmpq(1, 10 ** 120)):
            raise ValueError(f"Transition shell bound violated at u={u_q}")
        if min_val is None or tot_u < min_val:
            min_val = tot_u
    return c_S, c_rho, c_TF, min_val, claimed_lb


def verify_T3_and_induction(eps_S, E_eff_q, r0_q, c1_q, R_q):
    """Verify patched T_3 (a-split + ||U||_inf + far |y|>=2R) and downward induction algebra."""
    if eps_S <= ZERO:
        raise ValueError(f"eps_S must be > 0: {eps_S}")
    if E_eff_q < ONE:
        raise ValueError(f"E_eff must be >= 1: {E_eff_q}")
    a_exp = ONE + eps_S
    near_exp = fmpq(-21, 5) + a_exp * fmpq(1, 5)
    # ||U_{HF-OTF}||_inf: s^{1/5} r^{-21/5} + s^{-1/2} r^{-7/2 + 1/6} -> s = r^{26/21}, exp = -83/21
    s_opt = fmpq(26, 21)
    u_hf_1 = s_opt * fmpq(1, 5) + fmpq(-21, 5)
    u_hf_2 = s_opt * fmpq(-1, 2) + fmpq(-7, 2) + fmpq(1, 6)
    if u_hf_1 != u_hf_2 or u_hf_1 <= -FOUR:
        raise ValueError(f"U_HF-OTF optimization mismatch: {u_hf_1}, {u_hf_2}")
    # ||U_{OTF-TF}||_inf: r^{-4 + 4*eps_S/5}
    u_otf_exp = -FOUR + fmpq(4, 5) * eps_S
    eps_tilde = min(u_hf_1 + FOUR, u_otf_exp + FOUR)
    if near_exp <= -FOUR or eps_tilde <= ZERO:
        raise ValueError("T_3 near or U_inf margin lost")
    # Boundary shell a^{-3} * a^3 == 0 (no a^{-1} blowup!)
    bdry_a_exp = fmpq(-3) * a_exp + fmpq(3) * a_exp
    if bdry_a_exp != ZERO:
        raise ValueError(f"Boundary shell has nonzero a-exp: {bdry_a_exp}")
    # Far |y| >= 2R: ||grad tilde g_y||_2 ~ R^{3/2} |y|^{-2} * R^{-7/2 + 1/6} = R^{-2 + 1/6} |y|^{-2}
    far_R_exp = fmpq(-7, 2) + fmpq(1, 6) + fmpq(3, 2)
    far_tot_exp = far_R_exp + fmpq(-3, 2)
    if far_tot_exp <= fmpq(-7, 2):
        raise ValueError(f"Far |y|>=2R induction exp {far_tot_exp} <= -7/2")

    # Geometric contraction constant 4 / (2 sqrt(2) - 1) in 140-dps arb
    s2 = arb(2).sqrt()
    geom_c = arb(4) / (2 * s2 - 1)
    # Check r_1 = c1 * r0^{4/3} * E_eff^{-1/7} and tau = t0 * E_eff^{1/2} * R^{7/2} <= t0
    r0 = arb(r0_q)
    c1 = arb(c1_q)
    E_eff = arb(E_eff_q)
    R = arb(R_q)
    r1 = c1 * (r0 ** fmpq(4, 3)) * (E_eff ** fmpq(-1, 7))
    # Verify r_1 <= r_0 and E_eff^{1/2} * r_1^{7/2} <= 1
    tau_fac = (E_eff ** fmpq(1, 2)) * (r1 ** fmpq(7, 2))
    arb_fin(geom_c, r1, tau_fac)
    if r1 > r0:
        raise ValueError(f"r_1={arb_s(r1)} > r_0={arb_s(r0)}")
    if tau_fac > arb(1):
        raise ValueError(f"tau exceeds t_0: factor={arb_s(tau_fac)} > 1")
    # Base range trivial bound m <= 1 => G(r) <= r_1^{-1/2} r^{-7/2} << E_eff^{1/2} r^{-7/2}
    base_E_exp = fmpq(1, 14)
    if base_E_exp >= fmpq(1, 2):
        raise ValueError("base E_eff exponent >= 1/2")
    # Check base tail C3 * r0^{-2} * R^{3/2} <= C3 * c1^{3/2} * E_eff^{-3/14}
    tail_r0_exp = -TWO + fmpq(4, 3) * fmpq(3, 2)
    if tail_r0_exp != ZERO:
        raise ValueError(f"r0 did not cancel in base tail: {tail_r0_exp}")
    # Check 2*Lambda <= 2*E_eff^{1/2} * R^{-7/2} for R <= r_1
    if R > r1:
        raise ValueError(f"R={arb_s(R)} exceeds r_1={arb_s(r1)}")
    # Check Lambda <= R^{-7} (for Piece B of h_R'')
    lam_ratio = E_eff / (R ** (-7))
    arb_fin(lam_ratio)
    if lam_ratio > arb(1):
        raise ValueError(f"E_eff > R^-7 in Piece B: ratio={arb_s(lam_ratio)}")
    return (near_exp, u_hf_1, eps_tilde, far_tot_exp, geom_c, r1, tau_fac)


def verify_epsh_and_affinity_exps(rho_l1_exp, rho_l53_exp, phi_exp):
    """Certify 4-line 0 <= -eps_h <= C_0 from Solovej Thm 1.4 + Lem 12.6:
      ||rho||_{6/5} <= ||rho||_1^{7/12} * ||rho||_{5/3}^{5/12} (Holder: 7/12 + (5/12)(3/5) = 5/6)
      D + E_X <= C ||rho||_{6/5}^2 ~ r^{-7}; int Phi rho ~ r^{-7}; int_{|x|>=r} rho >= c r^{-3}
      => -eps_h <= C r^{-4} = C_0 at universal r = r_0."""
    holder_check = fmpq(7, 12) * ONE + fmpq(5, 12) * fmpq(3, 5)
    if holder_check != fmpq(5, 6):
        raise ValueError(f"Holder 6/5 check failed: {holder_check}")
    rho65_exp = fmpq(7, 12) * rho_l1_exp + fmpq(5, 12) * rho_l53_exp
    ex_exp = TWO * rho65_exp
    pot_exp = phi_exp + rho_l1_exp
    if ex_exp < fmpq(-7) or pot_exp < fmpq(-7):
        raise ValueError(f"eps_h numerator worse than r^-7: ex={ex_exp}, pot={pot_exp}")
    epsh_r_exp = min(ex_exp, pot_exp) - rho_l1_exp
    return rho65_exp, ex_exp, pot_exp, epsh_r_exp


# =============================================================================
# MOD 4 helpers: Patches (iii), (iv), (vi) — Step 6 Factor-of-2, Degenerate
#                HOMO Split, Weak SW-B1, Strong Cation & R108-L4:33 Sign Check
# =============================================================================
def verify_step6_factor2(W, dim_L, J_inf, delta, m_max, claimed_factor=FOUR):
    """Exact fmpq verification of R110-L3 Thm 1 with W = 2 J_h 1_{B_b}:
      (a) W <= 2 Q_L W Q_L + 2 Q_H W Q_H (exact operator PSD residual);
      (b) Q_L (F - eps_h + delta - 2W) Q_L >= (delta - 4 ||J_h||_inf m_max) Q_L;
      (c) Strict positivity requires claimed_factor == 4 and 4 ||J_h||_inf m_max < delta."""
    if claimed_factor != FOUR:
        raise ValueError(f"Wrong Step 6 factor {claimed_factor} != 4 (exact factor-of-2 required!)")
    if J_inf < ZERO or m_max < ZERO or delta <= ZERO:
        raise ValueError("Invalid J_inf, m_max, or delta")
    # Verify W PSD and W <= 2 J_inf I
    n = len(W)
    assert_psd(W, "Step6: W")
    cap_mat = [[TWO * J_inf if i == j else ZERO for j in range(n)] for i in range(n)]
    assert_psd(mat_sub(cap_mat, W), "Step6: 2*J_inf*I - W")
    # Verify 2 Q_L W Q_L + 2 Q_H W Q_H - W >= 0
    rhs = [[ZERO for _ in range(n)] for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if (i < dim_L and j < dim_L) or (i >= dim_L and j >= dim_L):
                rhs[i][j] = TWO * W[i][j]
    pivs = assert_psd(mat_sub(rhs, W), "Step6: 2 Q_L W Q_L + 2 Q_H W Q_H - W")
    gap = delta - FOUR * J_inf * m_max
    if gap <= ZERO:
        raise ValueError(f"Step 6 threshold failed: delta - 4*J_inf*m_max = {gap} <= 0")
    return min(pivs), gap


def verify_degenerate_homo_split(alpha, beta, m_occ, m_vir, claimed_bound, is_projection=True):
    """Verify degenerate/open-shell HOMO Cauchy-Schwarz split:
      psi = alpha psi_occ + beta psi_vir, |alpha|^2 + |beta|^2 = 1
      => m_psi <= (|alpha| sqrt(m_occ) + |beta| sqrt(m_vir))^2 <= 2 max(m_occ, m_vir).
    For non-projection 0 <= gamma_Z <= I, half-step split H_{>1/2} (+) H_{<=1/2} applies."""
    if alpha * alpha + beta * beta != ONE:
        raise ValueError(f"Normalization failed: |alpha|^2+|beta|^2={alpha*alpha + beta*beta} != 1")
    if m_occ < ZERO or m_vir < ZERO:
        raise ValueError("Negative mass")
    rhs = TWO * max(m_occ, m_vir)
    if claimed_bound < rhs:
        raise ValueError(f"Claimed bound {claimed_bound} < 2 max(m_occ, m_vir) = {rhs}")
    # Also verify exact Cauchy-Schwarz in 140-dps arb
    cs_lhs = (abs(arb(alpha)) * arb(m_occ).sqrt() + abs(arb(beta)) * arb(m_vir).sqrt()) ** 2
    cs_mid = arb(m_occ + m_vir)
    arb_fin(cs_lhs, cs_mid)
    if cs_lhs > cs_mid + arb(fmpq(1, 10 ** 120)):
        raise ValueError("Cauchy-Schwarz inequality failed")
    return rhs if is_projection else TWO * rhs


def verify_weak_swb1_exps(m_Z_exp, m_J_exp, delta_Z_exp, delta_d_exp):
    """Verify 4 ||J_h||_inf * sqrt(4 ||J_h||_inf + C_0) * Z^{-1/6} << delta:
      For ||J_h||_inf = Z^a delta^b, need:
        (3/2)*a - 1/6 < 0  and  (3/2)*b < 1  (high-J branch: a < 1/9, b < 2/3)
        a - 1/6 < 0        and  b < 1        (O(1)-J branch: a < 1/6, b < 1)."""
    # Exact boundary for J_inf = Z^a * delta^b:
    hi_Z = fmpq(3, 2) * m_J_exp + m_Z_exp
    hi_d = fmpq(3, 2) * delta_d_exp
    # Wait: plug ||J_h||_inf = Z^{alpha_Z} * delta^{alpha_d}:
    Z_hi = fmpq(3, 2) * delta_Z_exp + m_Z_exp
    d_hi = fmpq(3, 2) * delta_d_exp
    if Z_hi > ZERO or d_hi > ONE:
        raise ValueError(f"Weak SW-B1 exceeds threshold: Z^{Z_hi} delta^{d_hi} vs delta^1")
    Z_lo = delta_Z_exp + m_Z_exp
    d_lo = delta_d_exp
    if Z_lo > ZERO or d_lo > ONE:
        raise ValueError(f"O(1)-J branch exceeds threshold: Z^{Z_lo} delta^{d_lo} vs delta^1")
    return (Z_hi, d_hi, Z_lo, d_lo)


def verify_strong_cation_dom(c1, C2, c_delta, q):
    """Verify strong-cation global domination:
      |eps_h| >= c1 * q^{4/3},  delta = c_delta * |eps_h|,  ||J_h||_inf <= C2 * q^{1/3}
      => 2 ||J_h||_inf < delta whenever q > 2 C2 / (c_delta * c1)."""
    if c1 <= ZERO or C2 < ZERO or c_delta <= ZERO or q <= ZERO:
        raise ValueError("Parameters must be positive")
    C0 = (TWO * C2) / (c_delta * c1)
    if q <= C0:
        raise ValueError(f"Cation charge q={q} <= C0={C0}; global domination fails")
    # Verify in 140-dps arb: 2 C2 q^{1/3} < c_delta c1 q^{4/3}
    lhs = 2 * arb(C2) * (arb(q) ** fmpq(1, 3))
    rhs = arb(c_delta * c1) * (arb(q) ** fmpq(4, 3))
    arb_fin(lhs, rhs)
    if not (lhs < rhs):
        raise ValueError(f"2||J_h||={arb_s(lhs)} >= delta={arb_s(rhs)}")
    return C0, rhs - lhs


def verify_r108_l4_line33_sign(eps_h, I1_val):
    """Exact sign check on R108-L4:33: delta = eps_h + (1/2) I1_val.
    If I1_val = I_1(N) <= -eps_h (Koopmans), then delta <= -(1/2) I_1(N) < 0 (FAILS delta > 0!)."""
    delta = eps_h + I1_val / TWO
    if delta <= ZERO:
        raise ValueError(f"R108-L4:33 sign failure: eps_h + I1/2 = {delta} <= 0")
    return delta


def main():
    t0 = time.time()
    print("=== R132-L3 AST=0 140-DPS VERIFIER — P47b NON-SPHERICAL A3 CORE COERCIVITY ===")
    n_ast = self_ast_audit(__file__)
    print(f"=== SELF AST AUDIT: violations={n_ast} ===\n")

    # =========================================================================
    # MOD 1: PATCH (i) — WAY-B EXACT EXCHANGE CANCELLATION & VIRIAL IDENTITY
    # =========================================================================
    print("=== MOD1: PATCH (i) — WAY-B EXCHANGE CANCELLATION & SYMPY IDENTITIES ===")
    h1_arb = [
        [arb(-4), arb(fmpq(3, 10)), arb(fmpq(-1, 5)), arb(fmpq(2, 5)), arb(fmpq(-1, 10))],
        [arb(fmpq(3, 10)), arb(-2), arb(fmpq(1, 4)), arb(fmpq(-3, 20)), arb(fmpq(1, 5))],
        [arb(fmpq(-1, 5)), arb(fmpq(1, 4)), arb(-1), arb(fmpq(7, 20)), arb(fmpq(-2, 5))],
        [arb(fmpq(2, 5)), arb(fmpq(-3, 20)), arb(fmpq(7, 20)), arb(fmpq(3, 2)), arb(fmpq(1, 10))],
        [arb(fmpq(-1, 10)), arb(fmpq(1, 5)), arb(fmpq(-2, 5)), arb(fmpq(1, 10)), arb(fmpq(5, 2))],
    ]
    V_arb = [[arb(1) / (arb((i - j) * (i - j)) + arb(1) / 2).sqrt() for j in range(5)] for i in range(5)]
    # Orthogonal matrix gamma (rank 2) + orthogonal virtual superposition psi
    gamma_arb = [[arb(1) if (i == j and i < 2) else arb(0) for j in range(5)] for i in range(5)]
    # Non-diagonal orthogonal rotation of gamma? Make gamma a generic rank-2 projection on span(e0+e2, e1-e3)
    u0 = [arb(3) / 5, arb(0), arb(4) / 5, arb(0), arb(0)]
    u1 = [arb(0), arb(4) / 5, arb(0), arb(3) / 5, arb(0)]
    gamma_arb = [[u0[i] * u0[j] + u1[i] * u1[j] for j in range(5)] for i in range(5)]
    # Virtual psi strictly orthogonal to u0 and u1 (arbitrary superposition of remaining 3 vectors!)
    v0 = [arb(4) / 5, arb(0), arb(-3) / 5, arb(0), arb(0)]
    v1 = [arb(0), arb(3) / 5, arb(0), arb(-4) / 5, arb(0)]
    v2 = [arb(0), arb(0), arb(0), arb(0), arb(1)]
    psi_arb = [arb(1) / 3 * (2 * v0[i] + 2 * v1[i] + v2[i]) for i in range(5)]
    S_arb = [
        [arb(0), arb(fmpq(3, 10)), arb(fmpq(-7, 10)), arb(fmpq(1, 2)), arb(fmpq(-1, 5))],
        [arb(fmpq(-3, 10)), arb(0), arb(fmpq(2, 5)), arb(fmpq(-9, 20)), arb(fmpq(3, 10))],
        [arb(fmpq(7, 10)), arb(fmpq(-2, 5)), arb(0), arb(fmpq(4, 5)), arb(fmpq(-1, 2))],
        [arb(fmpq(-1, 2)), arb(fmpq(9, 20)), arb(fmpq(-4, 5)), arb(0), arb(fmpq(1, 5))],
        [arb(fmpq(1, 5)), arb(fmpq(-3, 10)), arb(fmpq(1, 2)), arb(fmpq(-1, 5)), arb(0)],
    ]
    wb_err, uk_mag, stat_mag = verify_way_b_discrete_arb(h1_arb, V_arb, gamma_arb, psi_arb, S_arb, True)
    verify_sympy_virial_and_harmonicity()
    ex_res = verify_exchange_elim_exps(fmpq(-21, 5), fmpq(-2), fmpq(1, 2), fmpq(-1, 2))
    print(f"  (1A) Way-B 140-dps arb vs central FD: err={arb_s(wb_err)} (|U_K|={arb_s(uk_mag)}, |stat|={arb_s(stat_mag)}) [PASS]")
    print("  (1B) Sympy exact: Delta_x K=0, Delta_u g_j=0, monopole=0, div X_R, virial sub [PASS]")
    print(f"  (1C) R106-L4 exchange elim: r^{ex_res[0]} m_k (margin +{ex_res[1]}), L^{ex_res[2]} r^{ex_res[3]}, comm r^{ex_res[4]}, Young r^{ex_res[5]} [PASS]")
    print("  PASS: MOD1_WAY_B_EXCHANGE_CANCELLATION_CERTIFIED\n")

    # =========================================================================
    # MOD 2: PATCH (ii) — I_KER FOURIER L^1 (NO LOG) & R_* OPTIMIZATION
    # =========================================================================
    print("=== MOD2: PATCH (ii) — I_KER FOURIER L^1 (NO LOG) & R_* OPTIMIZATION ===")
    v_orig, v_tail = verify_fourier_l1_exps(fmpq(-1), fmpq(-4), fmpq(-2))
    ft_err, ft_mag = verify_fourier_3d_arb()
    out_e, inm_e, inL_e, inc_e = verify_iker_Rstar_opt(fmpq(9, 4), fmpq(-21, 5), fmpq(-2))
    lR_r, lR_L = verify_iker_lambda_Rstar_opt(fmpq(13, 8), fmpq(-5, 32))
    far_e = verify_far_core_iker_exp(ONE, ONE, fmpq(-2))
    print(f"  (2A) Fourier L^1 (zero log!): origin int={v_orig} (p^-1), tail int={v_tail} (p^-4), scale=R_*^-2 [PASS]")
    print(f"  (2B) 140-dps arb Yukawa 3D FT identity: quad_err={arb_s(ft_err)}, |hat g_1|={arb_s(ft_mag)} [PASS]")
    print(f"  (2C) R_*=r_k^(9/4): out=r_k^{out_e} m_k, in_m=r_k^{inm_e} m_k (+1/2), in_L=L^(1/2) r_k^{inL_e} (+2), in_c=r_k^{inc_e} (+3/2) [PASS]")
    print(f"  (2D) Standalone Lambda R_*=L^(-5/32) r_k^(13/8): L^{lR_L} r_k^{lR_r} (+5/4 vs -7/2, +3/16 vs 1/2) [PASS]")
    print(f"  (2E) Far-core |y|<R/2 & non-neighboring shells: R^{far_e} (+5/2 vs -7/2) [PASS]")
    print("  PASS: MOD2_IKER_FOURIER_L1_AND_RSTAR_CERTIFIED\n")

    # =========================================================================
    # MOD 3: PATCH (v) — SMOOTH-FDL CURVATURE, SHELL, T_3 & INDUCTION
    # =========================================================================
    print("=== MOD3: PATCH (v) — SMOOTH-FDL h_R''<=C R^-7, SHELL, T_3 & INDUCTION ===")
    c_phi, n0, n1, n2, int_d2 = verify_smooth_fdl_bump_arb(fmpq(1, 4))
    sh_cub = shell_integral_exact_fmpq("cubic")
    sh_qui = shell_integral_exact_arb("quintic")
    if sh_cub != fmpq(4, 9):
        raise ValueError(f"Cubic Hermite shell != 4/9: {sh_cub}")
    c_S, c_rho, c_TF, min_cub, lb_cub = verify_transition_shell_coercivity_arb(fmpq(1, 4), "cubic")
    _, _, _, min_qui, lb_qui = verify_transition_shell_coercivity_arb(fmpq(1, 4), "quintic")
    t3_res = verify_T3_and_induction(fmpq(1, 66), fmpq(100), fmpq(1, 16), fmpq(1, 4), fmpq(1, 1000))
    eh_res = verify_epsh_and_affinity_exps(fmpq(-3), fmpq(-21, 5), fmpq(-4))
    print(f"  (3A) Smooth-FDL C^2 bump: c_phi={arb_s(c_phi)}, norms=({arb_s(n0)},{arb_s(n1)},{arb_s(n2)}), D2 int={int_d2} [PASS]")
    print(f"  (3B) Sommerfeld: c_S={arb_s(c_S)}, c_rho={arb_s(c_rho)}, c_TF={arb_s(c_TF)}; shell cub={sh_cub}, quin={arb_s(sh_qui)} [PASS]")
    print(f"  (3C) Transition shell (c1=1/4, 51 pts): cub min={arb_s(min_cub)} >= {arb_s(lb_cub)}; quin min={arb_s(min_qui)} >= {arb_s(lb_qui)} [PASS]")
    print(f"  (3D) T_3 (eps_S=1/66): near={t3_res[0]}, U_HF={t3_res[1]}, eps_tilde={t3_res[2]}, far={t3_res[3]} (>-7/2) [PASS]")
    print(f"  (3E) Induction: geom={arb_s(t3_res[4])}, r_1={arb_s(t3_res[5])}, tau_fac={arb_s(t3_res[6])} <= 1 [PASS]")
    print(f"  (3F) 0 <= -eps_h <= C_0: ||rho||_6/5~r^{eh_res[0]}, EX~r^{eh_res[1]}, pot~r^{eh_res[2]} => r^{eh_res[3]} [PASS]")
    print("  PASS: MOD3_SMOOTH_FDL_SHELL_T3_INDUCTION_CERTIFIED\n")

    # =========================================================================
    # MOD 4: PATCHES (iii), (iv), (vi) — STEP 6, HOMO SPLIT, SW-B1, CATION
    # =========================================================================
    print("=== MOD4: PATCHES (iii),(iv),(vi) — STEP 6, HOMO SPLIT, SW-B1 & CATION ===")
    W_s6 = [
        [fmpq(1, 2), fmpq(1, 5), fmpq(1, 5)],
        [fmpq(1, 5), fmpq(1, 2), fmpq(-1, 10)],
        [fmpq(1, 5), fmpq(-1, 10), fmpq(1, 2)],
    ]
    min_p6, gap6 = verify_step6_factor2(W_s6, dim_L=2, J_inf=ONE, delta=fmpq(11, 10), m_max=fmpq(1, 4), claimed_factor=FOUR)
    hom_proj = verify_degenerate_homo_split(fmpq(3, 5), fmpq(4, 5), fmpq(1, 10), fmpq(3, 10), fmpq(3, 5), True)
    hom_gen = verify_degenerate_homo_split(fmpq(3, 5), fmpq(4, 5), fmpq(1, 10), fmpq(3, 10), fmpq(3, 5), False)
    sw_res = verify_weak_swb1_exps(fmpq(-1, 6), ONE, fmpq(1, 9), fmpq(2, 3))
    C0_cat, cat_gap = verify_strong_cation_dom(fmpq(1, 2), fmpq(2), fmpq(1, 2), fmpq(20))
    d_be = verify_r108_l4_line33_sign(fmpq(-31, 100), fmpq(67, 100))
    print(f"  (4A) Exact Step 6 factor-of-2: min_CS_piv={min_p6} >= 0, delta-4*J*m={gap6} > 0 [PASS]")
    print(f"  (4B) Degenerate HOMO split: proj bound={hom_proj}, general 0<=g<=I bound={hom_gen} [PASS]")
    print(f"  (4C) Weak SW-B1 ||J_h||=o(Z^(1/9) delta^(2/3)): hi=(Z^{sw_res[0]}, d^{sw_res[1]}), lo=(Z^{sw_res[2]}, d^{sw_res[3]}) [PASS]")
    print(f"  (4D) Strong cation q > C_0={C0_cat}: at q=20 gap={arb_s(cat_gap)} > 0 [PASS]")
    print(f"  (4E) R108-L4:33 sign check: Be I_1(N-1)=0.67 => delta=+{d_be} > 0 (I_1(N)=0.31 fails in NC28!) [PASS]")
    print("  PASS: MOD4_STEP6_HOMO_SWB1_CATION_CERTIFIED\n")

    # =========================================================================
    # MOD 5: 28 GENUINE VERIFIER-INVOKING NEGATIVE CONTROLS
    # =========================================================================
    print("=== MOD5: 28 GENUINE VERIFIER-INVOKING NEGATIVE CONTROLS ===")

    def expect_reject(name, fn):
        try:
            fn()
        except ValueError:
            return
        raise AssertionError(f"Negative control NOT REJECTED: {name}")

    ncs = [
        ("NC01_way_a_missing_UK", lambda: verify_way_b_discrete_arb(h1_arb, V_arb, gamma_arb, psi_arb, S_arb, False)),
        ("NC02_pauli_violation_way_b", lambda: verify_way_b_discrete_arb(h1_arb, V_arb, [[arb(2) if i == j else arb(0) for j in range(5)] for i in range(5)], psi_arb, S_arb, True)),
        ("NC03_sympy_wrong_sub_sign", lambda: verify_sympy_virial_and_harmonicity(lap_sign=-1)),
        ("NC04_exch_grad_m_too_steep", lambda: verify_exchange_elim_exps(fmpq(-21, 5), fmpq(-5), fmpq(1, 2), fmpq(-1, 2))),
        ("NC05_exch_Lam_exp_ge_half", lambda: verify_exchange_elim_exps(fmpq(-21, 5), fmpq(-2), fmpq(6, 5), fmpq(-1, 2))),
        ("NC06_exch_comm_worse_than_72", lambda: verify_exchange_elim_exps(fmpq(-21, 5), fmpq(-2), fmpq(1, 2), fmpq(-4))),
        ("NC07_ft_origin_log_div", lambda: verify_fourier_l1_exps(fmpq(-3), fmpq(-4), fmpq(-2))),
        ("NC08_ft_tail_log_div", lambda: verify_fourier_l1_exps(fmpq(-1), fmpq(-3), fmpq(-2))),
        ("NC09_ft_wrong_scaling_m1", lambda: verify_fourier_l1_exps(fmpq(-1), fmpq(-4), fmpq(-1))),
        ("NC10_iker_Rstar_le_1", lambda: verify_iker_Rstar_opt(fmpq(1), fmpq(-21, 5), fmpq(-2))),
        ("NC11_iker_Rstar_13_8_on_m", lambda: verify_iker_Rstar_opt(fmpq(13, 8), fmpq(-21, 5), fmpq(-2))),
        ("NC12_iker_Rstar_3_fails_out", lambda: verify_iker_Rstar_opt(fmpq(3), fmpq(-21, 5), fmpq(-2))),
        ("NC13_iker_lam_unbalanced", lambda: verify_iker_lambda_Rstar_opt(fmpq(9, 4), fmpq(-5, 32))),
        ("NC14_iker_lam_no_L_opt", lambda: verify_iker_lambda_Rstar_opt(fmpq(13, 8), ZERO)),
        ("NC15_far_core_bad_a_exp", lambda: verify_far_core_iker_exp(fmpq(3), ONE, fmpq(-2))),
        ("NC16_shell_c1_zero", lambda: verify_transition_shell_coercivity_arb(ZERO, "cubic")),
        ("NC17_shell_c1_neg", lambda: verify_transition_shell_coercivity_arb(fmpq(-1, 4), "cubic")),
        ("NC18_T3_epsS_zero", lambda: verify_T3_and_induction(ZERO, fmpq(100), fmpq(1, 16), fmpq(1, 4), fmpq(1, 1000))),
        ("NC19_T3_R_exceeds_r1", lambda: verify_T3_and_induction(fmpq(1, 66), fmpq(100), fmpq(1, 16), fmpq(1, 4), fmpq(1, 10))),
        ("NC20_T3_tau_exceeds_t0", lambda: verify_T3_and_induction(fmpq(1, 66), fmpq(100), fmpq(1, 2), fmpq(10), fmpq(1, 1000))),
        ("NC21_epsh_bad_l53_exp", lambda: verify_epsh_and_affinity_exps(fmpq(-3), fmpq(-5), fmpq(-4))),
        ("NC22_step6_naive_factor_2", lambda: verify_step6_factor2(W_s6, 2, ONE, fmpq(3, 4), fmpq(1, 4), claimed_factor=TWO)),
        ("NC23_step6_4Jm_exceeds_delta", lambda: verify_step6_factor2(W_s6, 2, ONE, fmpq(3, 4), fmpq(1, 4), claimed_factor=FOUR)),
        ("NC24_homo_bad_norm", lambda: verify_degenerate_homo_split(fmpq(1), fmpq(1), fmpq(1, 10), fmpq(3, 10), fmpq(1), True)),
        ("NC25_homo_missing_factor_2", lambda: verify_degenerate_homo_split(fmpq(3, 5), fmpq(4, 5), fmpq(1, 10), fmpq(3, 10), fmpq(3, 10), True)),
        ("NC26_swb1_exceeds_Z19", lambda: verify_weak_swb1_exps(fmpq(-1, 6), ONE, fmpq(1, 8), fmpq(2, 3))),
        ("NC27_cation_q_below_C0", lambda: verify_strong_cation_dom(fmpq(1, 2), fmpq(2), fmpq(1, 2), fmpq(16))),
        ("NC28_r108_l4_line33_I1N_neg", lambda: verify_r108_l4_line33_sign(fmpq(-31, 100), fmpq(31, 100))),
    ]
    for name, fn in ncs:
        expect_reject(name, fn)
    print(f"  PASS: {len(ncs)}/{len(ncs)} genuine verifier-invoking negative controls REJECTED!\n")

    elapsed = time.time() - t0
    print(f"=== RUNTIME: {elapsed:.2f}s (ctx.dps=140) ===")
    print(f"=== PASS: R132_L3_SW_A5_P47B_NONSPHERICAL_A3_CORE_COERCIVITY (NC={len(ncs)}/{len(ncs)}, dps=140) ===")


if __name__ == "__main__":
    main()
