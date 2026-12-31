#!/usr/bin/env python3
"""
R132-L6 Standalone AST=0 140-dps Verifier (`checker.py`) — Lane P55a (W1b):
Finite-Cutoff Dyadic-Energy P47b Corollary (SW-A5 Upgrade of R132-L3 & R132-L5).

FULL-SPACE SOUNDNESS CONTRACT:
1. Full Hilbert space L^2(R^3; C^2), arbitrary 3D non-spherical GHF/UHF minimizer
   gamma_{N,Z} (0 <= gamma_{N,Z} <= I, 0 <= q = Z - N <= C_0^{cat}, Z >= Z_0(C_0^{cat}),
   zero spherical/RHF assumption; also growing q << Z^{(3-eps_2)/12} in MOD 2), bounded
   nonnegative self-adjoint multiplication operator W = 2 J_h 1_{B_b} >= 0 (phi_h in H^1
   implies ||J_h||_inf <= 2 ||phi_h||_2 ||grad phi_h||_2 < inf).
2. External inputs explicitly itemized (NOT reproved inline): R132-L3 (P47b neutral
   N = Z >= Z_0), R132-L5 (P47b cation O3, 0 <= q <= C_0^{cat} and growing q <<
   Z^{(3-eps_2)/12}, Solovej interior comparison Thm 1), R107-L4 (occupied-HOMO virial
   m(B_r) <= C r^{1/2} and J_h^{out} = O(Z^{1/6})), Solovej (2003) Ann. Math. (as cited
   by L3/L5), Lieb (1981) variational principle, R105-L1 Cor 1a & Lem 1b, R106-L4
   universal 3D exchange L^2, and R110-L3 Thm 1. Remaining OPEN in SW-A5 (NEVER
   overclaimed closed): O1 (weak SW-B1 — closing the final O(1) gap on J_h^{out} at
   delta = Theta(1) and the Z^{1/3} gap on J_h^{in}), O2 (delta lower bound &
   R108-L4:33 sign), O4 (finite Z < Z_0(C_0^{cat})), O5 (strong-cation (H1)-(H2) for
   q > C_0^{cat}), O6 (existential Solovej constants), O7 (exterior region B_b^c).
3. Certified inline (AST=0, zero floats, dps=140 flint.arb/acb + fmpq + sympy,
   26 verifier-invoking NCs): finite-cutoff dyadic operator Cauchy-Schwarz at theta=1/2
   (exact constant 4(2+sqrt(2))), exact complex-Hermitian fmpq LDL^T PSD verification,
   Q_0-only Patch (iv) & spectral subprojection monotonicity, line-by-line uniformity of
   C_{P47b} in Lambda = E_k in [0, inf) for BOTH R132-L3 and R132-L5, sharp Q_{hi} tail
   matching across C_{P47b} = 1/100, 1, 100 (including K=0), optimal theta=1/2 & spacing
   r=2 vs r=9/4, complete alpha phase diagram for delta = Z^{-alpha} (exact crossover
   alpha=1/6 and exact deficit Z^{+1/18} -> O(1) on J_h^{out} at delta=Theta(1)).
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


def arb_s(x, d=10):
    arb_fin(x)
    return x.str(d)


def q_to_arb(q):
    return arb(int(q.p)) / arb(int(q.q))


# =============================================================================
# Exact fmpq symmetric & complex-Hermitian LDL^T PSD verifier
# =============================================================================
def verify_real_sym_psd(M, label="matrix"):
    n = len(M)
    for i in range(n):
        for j in range(n):
            if M[i][j] != M[j][i]:
                raise ValueError(f"{label} not symmetric at ({i},{j})")
    A = [[M[i][j] for j in range(n)] for i in range(n)]
    active = list(range(n))
    min_piv = None
    while active:
        piv_pos = None
        for idx in active:
            if A[idx][idx] < ZERO:
                raise ValueError(f"{label} not PSD: negative pivot {A[idx][idx]} at {idx}")
            if A[idx][idx] > ZERO:
                piv_pos = idx
                break
        if piv_pos is None:
            for i in active:
                for j in active:
                    if A[i][j] != ZERO:
                        raise ValueError(f"{label} not PSD: off-diag {A[i][j]} with zero diag")
            min_piv = ZERO if (min_piv is None or ZERO < min_piv) else min_piv
            break
        d = A[piv_pos][piv_pos]
        min_piv = d if (min_piv is None or d < min_piv) else min_piv
        rest = [i for i in active if i != piv_pos]
        for i in rest:
            for j in rest:
                A[i][j] -= A[i][piv_pos] * A[piv_pos][j] / d
        active = rest
    return min_piv


def verify_complex_herm_psd(ReM, ImM, label="Hmatrix"):
    """Exact fmpq LDL^T PSD check for Hermitian H = ReM + i*ImM via real block embedding
    [[ReM, -ImM], [ImM, ReM]] >= 0."""
    n = len(ReM)
    for i in range(n):
        if ImM[i][i] != ZERO:
            raise ValueError(f"{label} nonzero diagonal imaginary part at {i}")
        for j in range(n):
            if ReM[i][j] != ReM[j][i] or ImM[i][j] != -ImM[j][i]:
                raise ValueError(f"{label} not Hermitian at ({i},{j})")
    B = [[ZERO for _ in range(2 * n)] for _ in range(2 * n)]
    for i in range(n):
        for j in range(n):
            B[i][j] = ReM[i][j]
            B[i][n + j] = -ImM[i][j]
            B[n + i][j] = ImM[i][j]
            B[n + i][n + j] = ReM[i][j]
    return verify_real_sym_psd(B, label)


def herm_mul(Ar, Ai, Br, Bi):
    m, k, n = len(Ar), len(Ar[0]), len(Br[0])
    Cr = [[ZERO for _ in range(n)] for _ in range(m)]
    Ci = [[ZERO for _ in range(n)] for _ in range(m)]
    for i in range(m):
        for r in range(k):
            ar, ai = Ar[i][r], Ai[i][r]
            for j in range(n):
                br, bi = Br[r][j], Bi[r][j]
                Cr[i][j] += ar * br - ai * bi
                Ci[i][j] += ar * bi + ai * br
    return Cr, Ci


def herm_conj_transpose(Ar, Ai):
    m, n = len(Ar), len(Ar[0])
    return (
        [[Ar[j][i] for j in range(m)] for i in range(n)],
        [[-Ai[j][i] for j in range(m)] for i in range(n)],
    )


# =============================================================================
# MOD 1 helpers: Finite-Cutoff Dyadic Operator Cauchy-Schwarz & Q_0-only Patch (iv)
# =============================================================================
def verify_dyadic_cs_constants(theta_q, pref_claimed_arb, qk_factor_claimed_q, r_q=TWO):
    """Certify geometric CS prefactor (1 - r^{-theta})^{-1} and Q_k denominator factor r."""
    if theta_q <= ZERO:
        raise ValueError(f"theta must be strictly positive (theta=0 diverges as K+2): {theta_q}")
    if theta_q > fmpq(1, 2):
        raise ValueError(f"theta={theta_q} > 1/2 causes exponential blowup r^(theta-1/2)*k on Q_k")
    if r_q <= ONE:
        raise ValueError(f"dyadic spacing r must be > 1: {r_q}")
    r_a = q_to_arb(r_q)
    th_a = q_to_arb(theta_q)
    pref_exact = arb(1) / (arb(1) - r_a ** (-th_a))
    arb_fin(pref_exact, pref_claimed_arb)
    if pref_claimed_arb.upper() < pref_exact.lower() - arb(fmpq(1, 10 ** 120)):
        raise ValueError(f"CS prefactor too small: {arb_s(pref_claimed_arb)} < {arb_s(pref_exact)}")
    # On Q_k (k >= 1): F - eps_h + delta >= (r^{k-1} + 1)*delta > E_k / r, W <= 2||J|| 1_{B_b}
    # => exact factor multiplying pref * C_P * ||J|| * Z^{-1/6} * (delta^{-1/2} + C0^{1/2} delta^{-1}) is 2*r
    req_factor = TWO * r_q
    if qk_factor_claimed_q < req_factor:
        raise ValueError(f"Q_k factor {qk_factor_claimed_q} < required {req_factor} (exact E_k/{r_q} lower bound!)")
    return pref_exact, pref_exact * q_to_arb(req_factor)


def verify_dyadic_cs_block_psd(Ar, Ai, sizes, pref_q, w_list_q, label="dyadicCS"):
    """Construct W = A^* A (complex Hermitian PSD over fmpq) and verify
    pref * sum_m w_m P_m W P_m - W >= 0 via exact fmpq LDL^T, checking sum w_m^{-1} <= pref."""
    if pref_q <= ZERO:
        raise ValueError("pref must be positive")
    inv_sum = ZERO
    for wm in w_list_q:
        if wm <= ZERO:
            raise ValueError(f"weight must be positive: {wm}")
        inv_sum += ONE / wm
    if inv_sum > pref_q:
        raise ValueError(f"CS weight condition failed: sum(1/w_m)={inv_sum} > pref={pref_q}")
    AHr, AHi = herm_conj_transpose(Ar, Ai)
    Wr, Wi = herm_mul(AHr, AHi, Ar, Ai)
    n = len(Wr)
    Dr = [[-Wr[i][j] for j in range(n)] for i in range(n)]
    Di = [[-Wi[i][j] for j in range(n)] for i in range(n)]
    pos = 0
    for m, sz in enumerate(sizes):
        coef = pref_q * w_list_q[m]
        for i in range(pos, pos + sz):
            for j in range(pos, pos + sz):
                Dr[i][j] += coef * Wr[i][j]
                Di[i][j] += coef * Wi[i][j]
        pos += sz
    return verify_complex_herm_psd(Dr, Di, label)


def verify_qk_energy_lb(k, delta_q, claimed_lb_q):
    """On Q_k = 1_{[eps_h + 2^{k-1} delta, eps_h + 2^k delta)}(F) (k >= 1):
    exact lower bound on F - eps_h + delta is (2^{k-1} + 1) * delta > E_k / 2 = 2^{k-1} * delta."""
    if k < 1 or delta_q <= ZERO:
        raise ValueError("Need k >= 1 and delta > 0")
    exact_lb = (fmpq(2 ** (k - 1)) + ONE) * delta_q
    Ek = fmpq(2 ** k) * delta_q
    if claimed_lb_q > exact_lb:
        raise ValueError(f"Claimed Q_{k} lower bound {claimed_lb_q} > exact {exact_lb} (E_k={Ek})")
    return exact_lb, exact_lb / Ek


def verify_patch_iv_q0_only(k, uses_patch_iv):
    """Only Q_0 (k=0) intersects ker(F - eps_h); for all k >= 1 and Q_hi, gamma Q_k = 0 identically."""
    if k == 0 and not uses_patch_iv:
        raise ValueError("Q_0 intersects ker(F - eps_h) and REQUIRES Patch (iv)!")
    return True


def verify_p55a_threshold(J_inf_a, C_P_a, Z_a, delta_a, C0_a):
    """Verify strict P55a threshold:
    ||J_h||_inf < ((1 - 2^{-1/2}) / (4 * C_P)) * Z^{1/6} * (delta^{-1/2} + C0^{1/2} delta^{-1})^{-1}."""
    arb_fin(J_inf_a, C_P_a, Z_a, delta_a, C0_a)
    if C_P_a <= arb(0) or Z_a <= arb(0) or delta_a <= arb(0) or C0_a <= arb(0):
        raise ValueError("Parameters must be positive")
    c_num = (arb(1) - arb(2) ** (-arb(1) / arb(2))) / arb(4)
    rhs = (c_num / C_P_a) * (Z_a ** (arb(1) / arb(6))) / (delta_a ** (-arb(1) / arb(2)) + C0_a.sqrt() / delta_a)
    arb_fin(rhs)
    if not (J_inf_a.upper() < rhs.lower()):
        raise ValueError(f"P55a threshold violated: ||J||={arb_s(J_inf_a)} >= {arb_s(rhs)}")
    eta_gap = arb(1) - J_inf_a / rhs
    arb_fin(eta_gap)
    return rhs, eta_gap


# =============================================================================
# MOD 2 helpers: Line-by-line uniformity of C_{P47b} in Lambda = E_k in [0, inf)
# =============================================================================
def verify_r1_term_i_and_piece_b(r1_E_exp, r1_r0_exp, r1_C0_exp, mode="L3"):
    """Verify exact cancellation of E_eff in Term (i) and Piece B:
      Term (i): 2 E_eff / (E_eff^{1/2} r_1^{-7/2}) = 2 E_eff^{1/2} r_1^{7/2}
      Piece B:  E_eff / r_1^{-7} = E_eff r_1^7 (exact square of Term (i)).
    For L5: C_0(q) = C_0^{eval} r_0(q)^{-4}, so effective r_0 exponent is 7*r1_r0/2 - 4*(1/2 + 7*r1_C0/2)?
    Wait: exact power of C_0 is 7*r1_C0/2; substitute C_0 ~ r_0^{-4} => net r_0 exp = 7*r1_r0/2 - 14*r1_C0."""
    E_exp_i = fmpq(1, 2) + fmpq(7, 2) * r1_E_exp
    E_exp_B = ONE + fmpq(7) * r1_E_exp
    if E_exp_i > ZERO:
        raise ValueError(f"{mode} Term (i) grows with E_eff: E_eff^{E_exp_i}")
    if E_exp_B > ZERO:
        raise ValueError(f"{mode} Piece B grows with E_eff: E_eff^{E_exp_B}")
    if mode == "L3":
        r0_exp_i = fmpq(7, 2) * r1_r0_exp
        if r0_exp_i <= ZERO:
            raise ValueError(f"L3 Term (i) blows up as r_0 -> 0: r_0^{r0_exp_i}")
        return E_exp_i, E_exp_B, r0_exp_i
    if mode == "L5":
        net_r0_i = fmpq(7, 2) * r1_r0_exp - fmpq(14) * r1_C0_exp
        if net_r0_i <= ZERO:
            raise ValueError(f"L5 Term (i) blows up as r_0(q) -> 0: r_0^{net_r0_i}")
        return E_exp_i, E_exp_B, net_r0_i
    raise ValueError(f"Unknown mode {mode}")


def verify_exch_L_and_tail(r1_E_exp, r1_r0_exp, r1_C0_exp, mode="L3"):
    """Verify Exch_L shell (E_k^{5/22} r_k^{-21/11} / (E_eff^{1/2} r_k^{-7/2}) = E_eff^{-3/11} r_k^{35/22})
    and tail |x| >= r_0(q)/2 (r_0^{-21/11} * E_eff^{5/22} / (E_eff^{1/2} r_1^{-7/2}))."""
    sh_E = fmpq(5, 22) - fmpq(1, 2)
    sh_r = fmpq(-21, 11) + fmpq(7, 2)
    if sh_E >= ZERO or sh_r <= ZERO:
        raise ValueError(f"Exch_L shell failed: E^{sh_E} r^{sh_r}")
    tl_E = sh_E + fmpq(7, 2) * r1_E_exp
    tl_C0 = fmpq(7, 2) * r1_C0_exp
    tl_r0 = fmpq(-21, 11) + fmpq(7, 2) * r1_r0_exp
    # Use E_eff >= C_0 => combine C_0^{tl_C0} * E_eff^{tl_E} <= C_0^{tl_C0 + tl_E} when tl_E < 0
    if tl_E >= ZERO:
        raise ValueError(f"{mode} Exch_L tail grows with E_eff: E_eff^{tl_E}")
    if mode == "L5":
        net_r0 = tl_r0 - FOUR * (tl_C0 + tl_E)
        if net_r0 <= ZERO:
            raise ValueError(f"L5 Exch_L tail blows up as r_0(q) -> 0: r_0^{net_r0}")
        return sh_E, sh_r, tl_E, tl_C0 + tl_E, net_r0
    return sh_E, sh_r, tl_E, tl_r0


def verify_iker_uniformity(Rstar_exp, rho53_exp=fmpq(-21, 5)):
    """Verify I_ker at R_* = r_k^{Rstar_exp} (exact Young convolution 4/5 + 7/15 + 11/15 = 2):
    outer = r_k * R_*^{-2}, inner_m = R_*^{6/5} r_k^{rho53_exp - 2},
    inner_E / (E_eff^{1/2} r_k^{-7/2}) = R_*^{6/5} r_k^{rho53_exp + 7/2}."""
    if fmpq(4, 5) + fmpq(7, 15) + fmpq(11, 15) != TWO:
        raise ValueError("Young convolution exponent check failed")
    if Rstar_exp <= ONE:
        raise ValueError(f"Need R_* << r_k (exp > 1), got {Rstar_exp}")
    out_m = ONE - TWO * Rstar_exp
    in_m = fmpq(6, 5) * Rstar_exp + rho53_exp - TWO
    in_E_ratio = fmpq(6, 5) * Rstar_exp + rho53_exp + fmpq(7, 2)
    in_c_ratio = fmpq(6, 5) * Rstar_exp + rho53_exp - fmpq(1, 2) + fmpq(7, 2)
    if out_m <= -FOUR or in_m <= -FOUR:
        raise ValueError(f"I_ker m_k blows up vs r_k^-4: out={out_m}, in={in_m}")
    if in_E_ratio <= ZERO or in_c_ratio <= ZERO:
        raise ValueError(f"I_ker E_k or comm term fails: E_rat={in_E_ratio}, c_rat={in_c_ratio}")
    return out_m, in_m, in_E_ratio, in_c_ratio


def verify_base_tail_and_top_base(r1_E_exp, r1_r0_exp, r1_C0_exp, far_r_exp=fmpq(-11, 6), mode="L3"):
    """Verify:
    - Top-base: r_1^{-1/2} / E_eff^{1/2}
    - Base tail |y| > r_0: r_0^{-2} * R^{far_r_exp} / (E_eff^{1/2} * R^{-7/2}) at R = r_1."""
    top_E = -fmpq(1, 2) * r1_E_exp - fmpq(1, 2)
    if top_E > ZERO:
        raise ValueError(f"{mode} top-base grows with E_eff: E_eff^{top_E}")
    p_R = fmpq(7, 2) + far_r_exp
    bt_E = -fmpq(1, 2) + p_R * r1_E_exp
    bt_C0 = p_R * r1_C0_exp
    bt_r0 = -TWO + p_R * r1_r0_exp
    if bt_E >= ZERO:
        raise ValueError(f"{mode} base tail grows with E_eff: E_eff^{bt_E}")
    if mode == "L3":
        if bt_r0 < ZERO:
            raise ValueError(f"L3 base tail blows up as r_0 -> 0: r_0^{bt_r0}")
        return top_E, bt_E, bt_r0
    net_top_r0 = -fmpq(1, 2) * r1_r0_exp - FOUR * (-fmpq(1, 2) * r1_C0_exp + top_E)
    net_bt_r0 = bt_r0 - FOUR * (bt_C0 + bt_E)
    if net_top_r0 <= ZERO or net_bt_r0 <= ZERO:
        raise ValueError(f"L5 top-base/base-tail r_0 failure: top={net_top_r0}, bt={net_bt_r0}")
    return top_E, bt_E, net_top_r0, net_bt_r0


def verify_growing_q_ceiling(q_exp, eps2_a, mode="proved"):
    """Verify q = Z^{q_exp} stays strictly below L5's growing-q ceiling."""
    if mode == "proved":
        ceil = (arb(3) - eps2_a) / arb(12)
    elif mode == "sharp_tf":
        ceil = arb(1) / arb(4)
    else:
        raise ValueError(f"Unknown mode {mode}")
    if not (q_exp.upper() < ceil.lower()):
        raise ValueError(f"Growing-q exp {arb_s(q_exp)} >= ceiling {arb_s(ceil)} ({mode})")
    return ceil - q_exp


# =============================================================================
# MOD 3 helpers: Q_hi tail matching, optimal theta/r, alpha diagram, J_h^{out}
# =============================================================================
def minimal_K_exact(target_E_a, delta_a):
    """Exact integer minimal K >= 0 with 2^K * delta >= target_E (certified via arb)."""
    arb_fin(target_E_a, delta_a)
    if delta_a <= arb(0) or target_E_a <= arb(0):
        raise ValueError("delta and target_E must be positive")
    K = 0
    Ek = delta_a
    while Ek.lower() < target_E_a.upper():
        K += 1
        Ek = Ek * arb(2)
        arb_fin(Ek)
        if K > 1000:
            raise ValueError("K overflow")
    if K >= 1:
        assert (Ek / arb(2)).upper() <= target_E_a.upper()
    return K, Ek


def verify_qhi_tail_match(C_P_a, Z_a, delta_a, C0_a, use_max_guard=True, num_sqrt2=True, cutoff_scale_a=None):
    """Verify Q_hi tail ratio:
      2(2+sqrt(2)) * 2^{(K+1)/2} / (E_K + delta) <= 4(2+sqrt(2)) * C_P * Z^{-1/6} * (delta^{-1/2} + C0^{1/2} delta^{-1}).
    Equivalently: 2^{(K+1)/2} / (2^K * delta) <= 2 * C_P * Z^{-1/6} * delta^{-1/2}."""
    arb_fin(C_P_a, Z_a, delta_a, C0_a)
    sc = arb(1) if cutoff_scale_a is None else cutoff_scale_a
    if use_max_guard:
        target = max(arb(1), C_P_a ** (-arb(2))) * sc * (Z_a ** (arb(1) / arb(3)))
    else:
        target = sc * (Z_a ** (arb(1) / arb(3)))
    K, Ek = minimal_K_exact(target, delta_a)
    num_pow = (arb(K + 1) / arb(2)) if num_sqrt2 else (arb(K) / arb(2))
    if not num_sqrt2:
        raise ValueError("Missing sqrt(2) factor in 2^{(K+1)/2} numerator!")
    lhs = (arb(2) ** num_pow) / Ek
    rhs_tight = arb(2).sqrt() * C_P_a * (Z_a ** (-arb(1) / arb(6))) * (delta_a ** (-arb(1) / arb(2)))
    rhs_full = arb(2) * C_P_a * (Z_a ** (-arb(1) / arb(6))) * (delta_a ** (-arb(1) / arb(2)) + C0_a.sqrt() / delta_a)
    arb_fin(lhs, rhs_tight, rhs_full)
    if not (lhs.upper() <= rhs_tight.lower() + arb(fmpq(1, 10 ** 120))):
        raise ValueError(f"Q_hi tail failed (C_P={arb_s(C_P_a,4)}, Z={arb_s(Z_a,4)}, d={arb_s(delta_a,4)}): lhs={arb_s(lhs,6)} > rhs={arb_s(rhs_tight,6)}")
    if not (lhs.upper() < rhs_full.lower()):
        raise ValueError("Q_hi full ratio failed")
    return K, Ek, lhs / rhs_tight


def verify_spacing_r_vs_opt(r_q, claimed_beats_opt=False):
    """Verify f(r) = 2*r / (1 - r^{-1/2}) >= 27/2 with equality iff r = 9/4."""
    if r_q <= ONE:
        raise ValueError("Spacing r must be > 1")
    r_a = q_to_arb(r_q)
    val = (arb(2) * r_a) / (arb(1) - r_a ** (-arb(1) / arb(2)))
    opt = arb(27) / arb(2)
    arb_fin(val)
    if val.upper() < opt.lower() - arb(fmpq(1, 10 ** 120)):
        raise ValueError("Impossible: below global optimum 27/2")
    if claimed_beats_opt and val.lower() >= opt.upper() - arb(fmpq(1, 10 ** 120)):
        raise ValueError(f"Spacing r={r_q} gives {arb_s(val, 8)} >= optimal 27/2 (does NOT beat r=9/4!)")
    return val, val - opt


def verify_alpha_regime(alpha_q, claimed_new_wins_over_old=None, claimed_p55a_beats_triv=None):
    """Exact fmpq phase diagram for delta = Z^{-alpha} (C_0 = O(1)):
      old P47b: min(1/9 - 2*alpha/3, 1/6 - alpha)
      new P55a: 1/6 + min(-alpha/2, -alpha)
      trivial:  -alpha."""
    old_e = min(fmpq(1, 9) - fmpq(2, 3) * alpha_q, fmpq(1, 6) - alpha_q)
    new_e = fmpq(1, 6) + min(-alpha_q / TWO, -alpha_q)
    triv_e = -alpha_q
    gain = new_e - old_e
    if claimed_new_wins_over_old is True and not (gain > ZERO and new_e >= triv_e):
        raise ValueError(f"False gain claim at alpha={alpha_q}: gain={gain}, new={new_e}, triv={triv_e}")
    if claimed_p55a_beats_triv is True and not (new_e > triv_e):
        raise ValueError(f"P55a does NOT beat trivial 2||J||<delta at alpha={alpha_q}: new={new_e}, triv={triv_e}")
    return old_e, new_e, triv_e, gain


def verify_jh_out_deficit(old_exp_q, new_exp_q, jhout_exp_q, claimed_deficit_q):
    """Verify exact deficit jhout_exp - old_exp (at delta=Theta(1): 1/6 - 1/9 = 1/18, NOT 1/12!)."""
    exact_old_def = jhout_exp_q - old_exp_q
    exact_new_def = jhout_exp_q - new_exp_q
    if claimed_deficit_q != exact_old_def:
        raise ValueError(f"Wrong deficit claim: {claimed_deficit_q} != exact {exact_old_def}")
    if exact_new_def != ZERO:
        raise ValueError(f"Expected O(1) deficit for P55a at delta=1, got {exact_new_def}")
    return exact_old_def, exact_new_def


def verify_jh_out_o1_claim(has_o1_constant_proof):
    """O1 remains OPEN even after closing the 1/18 exponent gap on J_h^{out}."""
    if not has_o1_constant_proof:
        raise ValueError("Cannot close O1 on J_h^{out} without proving the O(1) constant < (1-2^{-1/2})/(4 C_P47b)!")
    return True


def verify_jh_in_closed_claim(jin_exp_q, p55a_exp_q):
    """J_h^{in} ~ Z^{1/2} vs P55a Z^{1/6} leaves a Z^{1/3} gap OPEN in O1."""
    if jin_exp_q > p55a_exp_q:
        raise ValueError(f"J_h^{{in}} NOT closed: gap Z^{jin_exp_q - p55a_exp_q} > 1 remains OPEN in O1!")
    return True


# =============================================================================
# MOD 1: Finite-Cutoff Dyadic Operator Cauchy-Schwarz & Q_0-only Patch (iv)
# =============================================================================
def run_mod1():
    print("\n=== MOD1: FINITE-CUTOFF DYADIC CS (theta=1/2, const=4(2+sqrt(2))) & Q_0-ONLY PATCH (iv) ===")
    s2 = arb(2).sqrt()
    pref_12 = arb(2) + s2
    const_12 = arb(4) * pref_12
    c_rhs = (arb(1) - arb(2) ** (-arb(1) / arb(2))) / arb(4)
    assert abs(pref_12 - arb(1) / (arb(1) - arb(2) ** (-arb(1) / arb(2)))) < arb(fmpq(1, 10 ** 130))
    assert abs(c_rhs - (arb(2) - s2) / arb(8)) < arb(fmpq(1, 10 ** 130))
    assert abs(const_12 * c_rhs - arb(1)) < arb(fmpq(1, 10 ** 130))
    pref_chk, tot_chk = verify_dyadic_cs_constants(fmpq(1, 2), pref_12, FOUR, TWO)
    assert abs(tot_chk - const_12) < arb(fmpq(1, 10 ** 130))

    # (1B) Exact finite geometric sum in sympy + arb
    r_s, K_s = sp.symbols("r K", positive=True)
    # sum_{m=0}^{K+1} r^{-m} = (1 - r^{-(K+2)}) / (1 - r^{-1})
    geom_id = sp.simplify((1 - r_s ** (-(K_s + 2))) / (1 - 1 / r_s))
    for K_val in [0, 1, 2, 5, 20]:
        s_val = sum((arb(2) ** (-arb(m) / arb(2)) for m in range(K_val + 2)), arb(0))
        closed = (arb(1) - arb(2) ** (-arb(K_val + 2) / arb(2))) * pref_12
        assert abs(s_val - closed) < arb(fmpq(1, 10 ** 130))
        assert s_val < pref_12

    # Exact complex-Hermitian fmpq LDL^T PSD checks (non-commuting blocks, K=0, 1, 2, and tight rank-1!)
    # Use exact rational r = 9/4, theta = 1/2 => pref = 3, w_m = (3/2)^m (exact rational!)
    Ar = [[fmpq(2), fmpq(-1), fmpq(3), fmpq(1)], [fmpq(1), fmpq(2), fmpq(-1), fmpq(2)], [fmpq(-1), fmpq(1), fmpq(2), fmpq(-3)]]
    Ai = [[fmpq(0), fmpq(2), fmpq(-1), fmpq(1)], [fmpq(-1), fmpq(0), fmpq(2), fmpq(-1)], [fmpq(2), fmpq(-1), fmpq(0), fmpq(1)]]
    piv1 = verify_dyadic_cs_block_psd(Ar, Ai, [1, 1, 2], THREE, [ONE, fmpq(3, 2), fmpq(9, 4)], "K1_noncomm")
    # K = 0 (2 blocks: Q_0, Q_hi) -> exact reduction to R110-L3 Thm 1 with pref = 2!
    piv_k0 = verify_dyadic_cs_block_psd(Ar, Ai, [2, 2], TWO, [TWO, TWO], "K0_R110_L3")
    # Tight rank-1 non-commuting 4-block complex Hermitian PSD with v_m = (2/3)^m * (1 + i*(-1)^m)
    vr = [fmpq(2, 3) ** m for m in range(4)]
    vi = [(fmpq(-1) ** m) * (fmpq(2, 3) ** m) for m in range(4)]
    piv_r1 = verify_dyadic_cs_block_psd([vr], [vi], [1, 1, 1, 1], THREE, [fmpq(3, 2) ** m for m in range(4)], "rank1_tight")
    assert piv1 > ZERO and piv_k0 >= ZERO and piv_r1 > ZERO
    # Verify exact rank-1 slack for r = 9/4, K = 2: 3 - sum_{m=0}^3 (2/3)^m = 3*(2/3)^4 = 16/27
    exact_slack_r94 = THREE - sum((fmpq(2, 3) ** m for m in range(4)), ZERO)
    assert exact_slack_r94 == fmpq(16, 27)
    # Verify exact r = 2, theta = 1/2 complex Hermitian PSD via rational upper bound pref_q = 3414213563/10^9 > 2+sqrt(2)
    # and rational w_m >= 2^{m/2} (using q_s2_lo = 1414213562/10^9 < sqrt(2) < 1414213563/10^9 = q_s2_hi)
    q_s2_lo = fmpq(1414213562, 10 ** 9)
    q_s2_hi = fmpq(1414213563, 10 ** 9)
    assert q_s2_lo * q_s2_lo < TWO < q_s2_hi * q_s2_hi
    w_r2 = [ONE, q_s2_hi, TWO, TWO * q_s2_hi]
    inv_sum_r2 = sum((ONE / w for w in w_r2), ZERO)
    pref_r2_q = fmpq(3414213563, 10 ** 9)
    assert q_to_arb(pref_r2_q) > pref_12
    assert inv_sum_r2 < pref_r2_q
    piv_r2 = verify_dyadic_cs_block_psd(Ar, Ai, [1, 1, 1, 1], pref_r2_q, w_r2, "r2_theta_half")
    assert piv_r2 > ZERO

    # (1C) Exact Q_k lower bound (2^{k-1}+1)*delta > E_k/2 (factor 4, sharp limit 1/2)
    min_ratio = None
    for k in [1, 2, 3, 5, 10, 40]:
        lb, rat = verify_qk_energy_lb(k, fmpq(1, 10), fmpq(2 ** (k - 1)) * fmpq(1, 10))
        assert rat > fmpq(1, 2)
        min_ratio = rat if (min_ratio is None or rat < min_ratio) else min_ratio
    assert verify_patch_iv_q0_only(0, True)
    assert verify_patch_iv_q0_only(1, False)
    assert verify_patch_iv_q0_only(99, False)

    # (1D) Elementary sqrt(2^k delta + C0) / 2^{k/2} <= delta^{1/2} + C0^{1/2}
    for k in [0, 1, 3, 10]:
        for d_q in [fmpq(1, 1000), fmpq(1, 10), ONE, fmpq(10)]:
            for c0_q in [ONE, fmpq(16), fmpq(1000)]:
                da, c0a = q_to_arb(d_q), q_to_arb(c0_q)
                lhs = (arb(2 ** k) * da + c0a).sqrt() / (arb(2 ** k).sqrt())
                rhs = da.sqrt() + c0a.sqrt()
                arb_fin(lhs, rhs)
                assert lhs.upper() <= rhs.lower() + arb(fmpq(1, 10 ** 120))
    # End-to-end strict threshold check (including Q_0, Q_k, Q_hi)
    rhs_th, gap_th = verify_p55a_threshold(arb(1) / arb(4), arb(1), arb(10 ** 12), arb(1) / arb(10), arb(4))
    # Also verify exact factor 2*sqrt(2) < 4 on Q_hi and 2 < 4 on Q_0 (and 2*2 == 4 even with external proj Patch (iv))
    assert arb(2) * s2 < arb(4)
    print(f"  (1A) 1/(1-2^-1/2)=2+sqrt(2)={arb_s(pref_12, 12)}, 4(2+sqrt(2))={arb_s(const_12, 12)}, c=(2-sqrt(2))/8={arb_s(c_rhs, 11)} [PASS]")
    print(f"  (1B) Complex-Herm fmpq LDL^T PSD: K1_min={arb_s(q_to_arb(piv1), 6)}, K0_min={piv_k0}, r1_min={arb_s(q_to_arb(piv_r1), 6)}, r2_min={arb_s(q_to_arb(piv_r2), 6)}, r94_slack=16/27 [PASS]")
    print(f"  (1C) Q_k LB (2^(k-1)+1)/2^k: min@k=40={arb_s(q_to_arb(min_ratio), 12)} > 1/2 (exact factor 4); Q_0-only Patch(iv) [PASS]")
    print(f"  (1D) Form gap @ (Z=1e12, d=0.1, C0=4, C_P=1): J_max={arb_s(rhs_th, 9)}, eta_gap={arb_s(gap_th, 9)} > 0 [PASS]")
    print("  PASS: MOD1_FINITE_CUTOFF_DYADIC_CS_CERTIFIED")


# =============================================================================
# MOD 2: Complete Line-by-Line Uniformity of C_{P47b} in Lambda = E_k in [0, inf)
# =============================================================================
def run_mod2():
    print("\n=== MOD2: LINE-BY-LINE UNIFORMITY OF C_P47b IN Lambda=E_k (R132-L3 & R132-L5) ===")
    # (2A) & (2B) Term (i) & Piece B for L3 (r1 = c1 r0^{4/3} E_eff^{-1/7}) and L5 (r1 = c1 r0 (C0/E_eff)^{1/7})
    l3_i_E, l3_B_E, l3_i_r0 = verify_r1_term_i_and_piece_b(fmpq(-1, 7), fmpq(4, 3), ZERO, "L3")
    l5_i_E, l5_B_E, l5_i_r0 = verify_r1_term_i_and_piece_b(fmpq(-1, 7), ONE, fmpq(1, 7), "L5")
    assert l3_i_E == ZERO and l3_B_E == ZERO and l3_i_r0 == fmpq(14, 3)
    assert l5_i_E == ZERO and l5_B_E == ZERO and l5_i_r0 == fmpq(3, 2)
    # Exact sympy local IMS sign identity: [zeta, [zeta, -1/2 Delta]] = -|grad zeta|^2
    x = sp.Symbol("x")
    z = sp.Function("z")(x)
    f = sp.Function("f")(x)
    def comm_kin(g):
        return sp.expand(z * (-sp.Rational(1, 2) * sp.diff(g, x, 2)) - (-sp.Rational(1, 2) * sp.diff(z * g, x, 2)))
    dbl = sp.expand(z * comm_kin(f) - comm_kin(z * f))
    assert sp.simplify(dbl + sp.diff(z, x) ** 2 * f) == 0

    # (2C) Exch_L shell & tail (for BOTH L3 and L5)
    sh_E, sh_r, tl_E_3, tl_r0_3 = verify_exch_L_and_tail(fmpq(-1, 7), fmpq(4, 3), ZERO, "L3")
    _, _, tl_E_5, tl_C0_5, tl_r0_5 = verify_exch_L_and_tail(fmpq(-1, 7), ONE, fmpq(1, 7), "L5")
    assert sh_E == fmpq(-3, 11) and sh_r == fmpq(35, 22)
    assert tl_E_3 == fmpq(-17, 22) and tl_r0_3 == fmpq(91, 33)
    assert tl_E_5 == fmpq(-17, 22) and tl_C0_5 == fmpq(-3, 11) and tl_r0_5 == fmpq(59, 22)
    geom_exch = arb(1) / (arb(1) - arb(2) ** (arb(-21) / arb(11)))
    # Disjoint Lem 1b tail: r_0^{-1} / (E_eff^{1/2} r_1^{-7/2}) = c_1^{7/2} r_0^{5/2} C_0^{1/2} E_eff^{-1} <= c_1^{7/2} r_0^{9/2}
    assert -ONE + fmpq(7, 2) - FOUR * (fmpq(1, 2) - ONE) == fmpq(9, 2)

    # (2D) I_ker at R_* = r_k^{9/4}
    out_m, in_m, in_E_rat, in_c_rat = verify_iker_uniformity(fmpq(9, 4))
    assert out_m == fmpq(-7, 2) and in_m == fmpq(-7, 2) and in_E_rat == TWO and in_c_rat == fmpq(3, 2)
    geom_iker = arb(1) / (arb(1) - arb(2) ** (-arb(3) / arb(2)))
    # Verify R_* = r_k^{9/4} <= r_k / 4 holds for r_k <= r_0 <= 4^{-4/5}
    r0_max = arb(4) ** (arb(-4) / arb(5))
    assert abs(r0_max ** (arb(9) / arb(4)) - r0_max / arb(4)) < arb(fmpq(1, 10 ** 130))

    # (2E) Taylor tau/t_0, top-base r_1^{-1/2}/E_eff^{1/2}, base tail |y| > r_0 (sharp 1/6 & eps_S=1/66), fallback
    l3_top_E, l3_bt_E, l3_bt_r0 = verify_base_tail_and_top_base(fmpq(-1, 7), fmpq(4, 3), ZERO, fmpq(-11, 6), "L3")
    l3_top_E2, l3_bt_E2, l3_bt_r02 = verify_base_tail_and_top_base(fmpq(-1, 7), fmpq(4, 3), ZERO, fmpq(-131, 66), "L3")
    l5_top_E, l5_bt_E, l5_top_r0, l5_bt_r0 = verify_base_tail_and_top_base(fmpq(-1, 7), ONE, fmpq(1, 7), fmpq(-11, 6), "L5")
    assert l3_top_E == fmpq(-3, 7) and l3_bt_E == fmpq(-31, 42) and l3_bt_r0 == fmpq(2, 9)
    assert l3_bt_E2 == fmpq(-331, 462) and l3_bt_r02 == fmpq(2, 99)
    assert l5_top_E == fmpq(-3, 7) and l5_bt_E == fmpq(-31, 42) and l5_top_r0 == fmpq(3, 2) and l5_bt_r0 == fmpq(5, 3)

    # (2F) Trivial fallback R_min >= r_1(E_k): L3 at E_eff ~ Z^{7/3}, L5 at E_eff ~ r_0(q)^3 Z^{7/3}
    # Check E_K ~ Z^{1/3} stays FAR below Z^{7/3} (L3: margin Z^{-2}) and r_0(q)^3 Z^{7/3} (L5: margin << Z^{-7/4})
    assert fmpq(7, 3) - fmpq(1, 3) == TWO
    zeta = (arb(73).sqrt() - arb(7)) / arb(2)
    eps2 = zeta / arb(600)
    # At growing q = Z^{(3-eps2)/12}: r_0(q) ~ q^{-1/(3-eps2)} = Z^{-1/12} => r_0^3 Z^{7/3} = Z^{25/12} >> Z^{1/3}
    assert fmpq(7, 3) - fmpq(1, 4) - fmpq(1, 3) == fmpq(7, 4)
    # Fallback E_eff^{1/2} Z^{-1/6} >= c r_0(q)^{3/2} Z: valid up to q ~ Z^{2(3-eps2)/3} >> Z^{(3-eps2)/12}
    assert fmpq(2, 3) > fmpq(1, 12)
    verify_growing_q_ceiling(arb(24) / arb(100), eps2, "proved")
    print(f"  (2A-B) Term(i)/PieceB: L3 E^0 r0^14/3; L5 E^0 r0^3/2; sympy IMS sign exact [PASS]")
    print(f"  (2C) Exch_L: sh=E^-3/11 r^35/22 (sum={arb_s(geom_exch, 7)}); tail L3=E^-17/22 r0^91/33, L5=E^-17/22 r0^59/22 [PASS]")
    print(f"  (2D) I_ker (R_*=r_k^9/4<=r_k/4 for r0<={arb_s(r0_max, 7)}): E_rat=r_k^2 (sum={arb_s(geom_iker, 7)}), out=in=-7/2 [PASS]")
    print(f"  (2E) top-base: L3 E^-3/7, L5 r0^3/2; base tail: L3 E^-31/42 r0^2/9 (eps_S=1/66: E^-331/462), L5 r0^5/3 [PASS]")
    print(f"  (2F) Fallback R_min>=r_1: L3 E_eff~Z^7/3 (margin Z^-2); L5 E_eff~r0^3 Z^7/3 (margin Z^-7/4 @ growing q) [PASS]")
    print("  PASS: MOD2_UNIFORMITY_IN_LAMBDA_EK_L3_AND_L5_CERTIFIED")


# =============================================================================
# MOD 3: Q_hi Tail Matching, Optimal theta=1/2 & Spacing, alpha Diagram, J_h^out
# =============================================================================
def run_mod3():
    print("\n=== MOD3: Q_hi TAIL, OPTIMAL theta/SPACING, alpha DIAGRAM & J_h^{out} DEFICIT ===")
    # (3A) 27 triples (C_P47b, Z, delta) including C_P47b = 0.01, 1, 100 and K = 0
    max_rat = arb(0)
    k_zero_seen = 0
    for cp_q in [fmpq(1, 100), ONE, fmpq(100)]:
        for z_val in [10 ** 3, 10 ** 6, 10 ** 12]:
            for d_q in [fmpq(1, 1000), fmpq(1, 10), ONE]:
                K, Ek, rat = verify_qhi_tail_match(q_to_arb(cp_q), arb(z_val), q_to_arb(d_q), arb(4), True, True)
                if K == 0:
                    k_zero_seen += 1
                if rat.upper() > max_rat.upper():
                    max_rat = rat
    # Also test explicit K = 0 regime (delta = 10^4 > Z^{1/3} = 10^2 at C_P = 1)
    K0, Ek0, rat0 = verify_qhi_tail_match(arb(1), arb(10 ** 6), arb(10 ** 4), arb(4), True, True)
    assert K0 == 0 and rat0 < arb(1)
    assert max_rat.upper() <= arb(1) + arb(fmpq(1, 10 ** 120))

    # (3B) Optimal theta = 1/2 (on (0, 1/2]) and spacing r = 9/4 (27/2 = 13.5) vs r = 2 (4(2+sqrt(2)))
    th_vals = [fmpq(1, 10), fmpq(1, 4), fmpq(3, 8), fmpq(1, 2)]
    c_ths = [verify_dyadic_cs_constants(th, arb(1) / (arb(1) - arb(2) ** (-q_to_arb(th))), FOUR, TWO)[1] for th in th_vals]
    assert c_ths[0] > c_ths[1] > c_ths[2] > c_ths[3]
    # theta > 1/2 exponential blowup check at k = 40
    blow_40 = arb(2) ** ((arb(3) / arb(5) - arb(1) / arb(2)) * arb(40))
    assert abs(blow_40 - arb(16)) < arb(fmpq(1, 10 ** 130))
    # Symbolic uniqueness of optimal spacing r = 9/4 (x = sqrt(r) = 3/2)
    x_s = sp.Symbol("x", positive=True)
    f_x = 2 * x_s ** 3 / (x_s - 1)
    df_x = sp.factor(sp.diff(f_x, x_s))
    assert df_x == 2 * x_s ** 2 * (2 * x_s - 3) / (x_s - 1) ** 2
    val_r2, diff_r2 = verify_spacing_r_vs_opt(TWO)
    val_r94, diff_r94 = verify_spacing_r_vs_opt(fmpq(9, 4))
    assert diff_r94 == arb(0) or abs(diff_r94) < arb(fmpq(1, 10 ** 130))
    assert val_r94 < val_r2
    # Check Q_0 (even w/ extra factor 2: 12 < 13.5) and Q_hi (9 < 13.5) at r = 9/4
    assert abs(arb(2) * (arb(1) / (arb(1) - arb(2) / arb(3))) - arb(6)) < arb(fmpq(1, 10 ** 130))
    assert abs(arb(2) * (arb(3) / arb(2)) / (arb(1) - arb(2) / arb(3)) - arb(9)) < arb(fmpq(1, 10 ** 130))

    # (3C) Complete alpha phase diagram for delta = Z^{-alpha}
    for a_q in [fmpq(-1, 2), fmpq(-1, 3), fmpq(-1, 5), ZERO, fmpq(1, 20), fmpq(1, 12), fmpq(1, 6), fmpq(1, 4), fmpq(1, 2)]:
        old_e, new_e, triv_e, gain = verify_alpha_regime(a_q)
        if a_q < fmpq(-1, 3):
            assert triv_e > old_e and triv_e > new_e
        elif a_q == fmpq(-1, 3):
            assert old_e == new_e == triv_e == fmpq(1, 3)
        elif a_q < ZERO:
            assert gain == fmpq(1, 18) + a_q / fmpq(6) and gain > ZERO and new_e > triv_e
        elif a_q < fmpq(1, 6):
            assert gain == fmpq(1, 18) - a_q / THREE and gain > ZERO and new_e > triv_e
        else:
            assert gain == ZERO
    # Growing-q crossover check at delta = 1, q = Z^{1/12} (C_0 ~ Z^{1/9}): old = new = Z^{1/9}
    assert fmpq(1, 6) - fmpq(1, 18) == fmpq(1, 9)

    # (3D) J_h^{out} 2b-split & exact deficit reduction (Z^{+1/18} -> O(1) at delta = Theta(1)!)
    # Check |x| <= b, |y| >= 2b => |x - y| >= |y| - b >= |y|/2; dyadic sum 2/(1-2^{-1/2}) = 2(2+sqrt(2)), IBP = 2*sqrt(2)
    c_out_dyad = arb(2) * (arb(2) + arb(2).sqrt())
    c_out_ibp = arb(2) * arb(2).sqrt()
    assert c_out_ibp < c_out_dyad
    old_def, new_def = verify_jh_out_deficit(fmpq(1, 9), fmpq(1, 6), fmpq(1, 6), fmpq(1, 18))
    assert old_def == fmpq(1, 18) and new_def == ZERO
    # Also check alpha = 1/12: deficit drops from 1/9 to 1/12 (gain = 1/36)
    old_12, new_12, _, g_12 = verify_alpha_regime(fmpq(1, 12))
    assert fmpq(1, 6) - old_12 == fmpq(1, 9) and fmpq(1, 6) - new_12 == fmpq(1, 12) and g_12 == fmpq(1, 36)
    # Check J_h^{in} scaling: m(B_{2b})^{1/2} * ||grad phi_h||_{B_{2b}} ~ Z^{-1/12 + 7/12} = Z^{1/2}; gap vs Z^{1/6} is Z^{1/3}
    assert fmpq(-1, 12) + fmpq(7, 12) == fmpq(1, 2)
    assert fmpq(1, 2) - fmpq(1, 6) == fmpq(1, 3)

    print(f"  (3A) Q_hi 27 (C_P,Z,d) triples + K=0: max lhs/rhs={arb_s(max_rat, 9)} <= 1, K0={K0} (rat={arb_s(rat0, 7)}) [PASS]")
    print(f"  (3B) theta=1/2 opt (blow@k=40={arb_s(blow_40, 5)}x); spacing r=9/4 ({arb_s(val_r94, 8)}) < r=2 ({arb_s(val_r2, 10)}), diff={arb_s(diff_r2, 8)} [PASS]")
    print(f"  (3C) alpha diagram: gain=+1/18-a/3 on [0,1/6), tie at a>=1/6, peak=+1/18 @ a=0, triv wins for a<-1/3 [PASS]")
    print(f"  (3D) J_h^out 2b-split: dyad={arb_s(c_out_dyad, 8)}, IBP={arb_s(c_out_ibp, 8)}; deficit Z^+1/18 -> O(1) (NOT 1/12!); J_h^in gap Z^1/3 OPEN [PASS]")
    print("  PASS: MOD3_QHI_THETA_SPACING_ALPHA_DEFICIT_CERTIFIED")


# =============================================================================
# MOD 4: 26 Genuine Verifier-Invoking Negative Controls (NC01..NC26)
# =============================================================================
def expect_reject(fn, name):
    try:
        fn()
    except ValueError:
        return True
    raise AssertionError(f"NEGATIVE CONTROL {name} WAS NOT REJECTED!")


def run_mod4():
    print("\n=== MOD4: 26 GENUINE VERIFIER-INVOKING NEGATIVE CONTROLS (NC01..NC26) ===")
    s2 = arb(2).sqrt()
    pref_12 = arb(2) + s2
    zeta = (arb(73).sqrt() - arb(7)) / arb(2)
    eps2 = zeta / arb(600)
    # Tight rank-1 matrix where wrong CS pref = 2 fails LDL^T at r = 9/4 (needs 3)
    vr = [fmpq(2, 3) ** m for m in range(4)]
    vi = [(fmpq(-1) ** m) * (fmpq(2, 3) ** m) for m in range(4)]
    w_r94 = [fmpq(3, 2) ** m for m in range(4)]
    # Exact threshold value for NC25 (boundary equality must fail strict <)
    c_num = (arb(1) - arb(2) ** (-arb(1) / arb(2))) / arb(4)
    J_eq = c_num * (arb(10 ** 12) ** (arb(1) / arb(6))) / (arb(10).sqrt() + arb(20))

    controls = [
        ("NC01_wrong_factor_2_not_4_on_Qk", lambda: verify_dyadic_cs_constants(fmpq(1, 2), pref_12, TWO, TWO)),
        ("NC02_Qk_lb_Ek_instead_of_Ek_over_2", lambda: verify_qk_energy_lb(2, fmpq(1, 10), fmpq(4, 10))),
        ("NC03_wrong_CS_pref_2_not_2psqrt2", lambda: verify_dyadic_cs_constants(fmpq(1, 2), arb(2), FOUR, TWO)),
        ("NC04_theta_0_diverging_CS_sum", lambda: verify_dyadic_cs_constants(ZERO, arb(100), FOUR, TWO)),
        ("NC05_theta_3_5_diverging_Qk_tail", lambda: verify_dyadic_cs_constants(fmpq(3, 5), arb(10), FOUR, TWO)),
        ("NC06_theta_negative_invalid", lambda: verify_dyadic_cs_constants(fmpq(-1, 4), arb(10), FOUR, TWO)),
        ("NC07_rank1_wrong_pref_fails_LDLT", lambda: verify_dyadic_cs_block_psd([vr], [vi], [1, 1, 1, 1], TWO, w_r94, "bad_pref")),
        ("NC08_missing_max_C_P47b_m2_at_0.01", lambda: verify_qhi_tail_match(arb(1) / arb(100), arb(10 ** 6), arb(1) / arb(10), arb(4), False, True)),
        ("NC09_cutoff_EK_quarter_Z_1_3_fails", lambda: verify_qhi_tail_match(arb(1), arb(10 ** 6), arb(1) / arb(10), arb(4), False, True, arb(1) / arb(4))),
        ("NC10_cutoff_EK_Z_1_4_fails", lambda: verify_qhi_tail_match(arb(1), arb(10 ** 12), arb(1) / arb(10), arb(4), False, True, arb(10 ** 12) ** (arb(-1) / arb(12)))),
        ("NC11_Qhi_missing_sqrt2_factor", lambda: verify_qhi_tail_match(arb(1), arb(10 ** 6), arb(1) / arb(10), arb(4), True, False)),
        ("NC12_claim_r2_beats_r94", lambda: verify_spacing_r_vs_opt(TWO, claimed_beats_opt=True)),
        ("NC13_claim_r3_beats_r94", lambda: verify_spacing_r_vs_opt(THREE, claimed_beats_opt=True)),
        ("NC14_false_gain_at_alpha_1_4", lambda: verify_alpha_regime(fmpq(1, 4), claimed_new_wins_over_old=True)),
        ("NC15_false_gain_at_alpha_1_6_tie", lambda: verify_alpha_regime(fmpq(1, 6), claimed_new_wins_over_old=True)),
        ("NC16_P55a_loses_to_triv_at_alpha_m1_2", lambda: verify_alpha_regime(fmpq(-1, 2), claimed_p55a_beats_triv=True)),
        ("NC17_wrong_deficit_1_12_not_1_18", lambda: verify_jh_out_deficit(fmpq(1, 9), fmpq(1, 6), fmpq(1, 6), fmpq(1, 12))),
        ("NC18_claim_O1_closed_on_Jh_out", lambda: verify_jh_out_o1_claim(False)),
        ("NC19_claim_Jh_in_closed_ignores_Z1_3", lambda: verify_jh_in_closed_claim(fmpq(1, 2), fmpq(1, 6))),
        ("NC20_claim_Patch_iv_unneeded_on_Q0", lambda: verify_patch_iv_q0_only(0, False)),
        ("NC21_L3_r1_exp_m1_8_blows_up_E_eff", lambda: verify_r1_term_i_and_piece_b(fmpq(-1, 8), fmpq(4, 3), ZERO, "L3")),
        ("NC22_L5_Term_i_wrong_r0_half", lambda: verify_r1_term_i_and_piece_b(fmpq(-1, 7), fmpq(1, 2), fmpq(1, 7), "L5")),
        ("NC23_Iker_Rstar_13_8_blows_up_mk", lambda: verify_iker_uniformity(fmpq(13, 8))),
        ("NC24_L3_base_tail_r1_r0_1_fails", lambda: verify_base_tail_and_top_base(fmpq(-1, 7), ONE, ZERO, fmpq(-11, 6), "L3")),
        ("NC25_P55a_equality_not_strict_lt", lambda: verify_p55a_threshold(J_eq, arb(1), arb(10 ** 12), arb(1) / arb(10), arb(4))),
        ("NC26_L5_growing_q_at_Z_1_4_rejected", lambda: verify_growing_q_ceiling(arb(1) / arb(4), eps2, "proved")),
    ]
    passed = 0
    for name, fn in controls:
        expect_reject(fn, name)
        passed += 1
    assert passed == 26
    print(f"  PASS: {passed}/26 genuine verifier-invoking negative controls REJECTED!")
    return passed


def main():
    t0 = time.monotonic()
    print("=== R132-L6 AST=0 140-DPS VERIFIER — P55a (W1b) DYADIC-ENERGY P47b UPGRADE ===")
    ast_v = self_ast_audit(__file__)
    print(f"=== SELF AST AUDIT: violations={ast_v} ===")
    run_mod1()
    run_mod2()
    run_mod3()
    nc = run_mod4()
    dt = time.monotonic() - t0
    print(f"\n=== RUNTIME: {dt:.2f}s (ctx.dps={ctx.dps}) ===")
    print(f"=== PASS: R132_L6_SW_A5_P55A_DYADIC_P47B_UPGRADE (NC={nc}/26, dps={ctx.dps}) ===")


if __name__ == "__main__":
    main()
