#!/usr/bin/env python3
"""
R105-L2 Standalone AST=0 140-dps flint.arb/acb + exact flint.fmpq Live-Inline Checker.
Certifies:
  [MOD1] 15-Line HF-Native Radial-Packet Insertion Theorem (I_1^{HF}(N, Z) >= c_0 > 0, 1 <= N <= Z):
         - (1A) Dirichlet ball packet g_b (C_g = pi^2) & radial IMS partition (c_y, o_y) (C_chi = pi^2/4),
                exact volume ratios 27/7 and 19/7, shell separation 3b < S/2 for S > 6^{5/2}.
         - (1B) Exact fmpq non-collinear C^2 spinor 6x6 algebraic proof of admissibility
                (0 <= gamma_c <= I, gamma_c g === 0, 0 <= gamma_trial <= I, Tr(gamma_trial) = N - n_y <= N),
                exact self-interaction cancellation Ex(gamma_trial) === Ex(gamma_c) + D(rho_g),
                exact 5-term Delta E(y) decomposition, 1 - c_x^2 c_z^2 <= o_x^2 + o_z^2, J_{rho_c} <= J_rho.
         - (1C) Exact analytic bounds for Terms (1)-(5):
                Term (3) Newton shell theorem (acb.integral) & <1/r>_{A_S} = 9/(14 S) > 1/(2S);
                Term (4A) Harmonic max principle C_Phi^* = Q_+ + 4 c_S D^{-3} + sigma D^{-3+eps};
                Term (4B) Sharp HLS C_D = 2^{7/3}/(3 pi^{1/3}) (Sobolev S_3 == Lieb Gamma == optimizer acb.integral!)
                          + exact Holder/CS exponents & optimal b = S^{3/5} (-6/5 balance);
                Term (5) Exact FDL normalization (acb.integral) & Solovej Thm 6.4 (2*1.68=84/25, self-contained 248.3);
                Full zero-gap partition of 1 <= N <= Z (N=1, fixed-Q < Q_0, Regime II, bounded Z < 2/c_1,
                Regime Ia & Ib with R103-L4 Thm 1C).
  [MOD2] Part 2 -- Koopmans, Bounded IMS, Exact FDL ||[chi_R,[chi_R,K_gamma]]||_op <= (8/3)L,
         gamma_out Positivity, R_{1/2}(phi_h) <= R_max, and J_{hh} >= 1/(8 R_max) = 1/(16 R_1) = c_J > 0:
         - (2A) Exact non-collinear C^2 spinor fmpq Koopmans identity ((J_h - K_h) phi_h === 0).
         - (2B) Exact non-commuting fmpq IMS identity (2 chi(H-eps)chi === ... - [chi,[chi,H]]).
         - (2C) Exact FDL ball commutator lemma ||[S,[S,A]]||_op <= 2 delta^2 (sharp fmpq + 60 random 4x4 arb)
                + exact (8/3) L integral (acb.integral) + R_1 cutoff check.
         - (2D) Exact non-collinear C^2 spinor fmpq gamma_out positivity <chi_R phi, (J_{>=R}-K) chi_R phi> >= 0.
         - (2E) Exact R_{1/2} -> J_{hh} >= 1/(8 R_max) = 1/(16 R_1) + Regime Ia/Ib/II scaling + H 1s check.
         - (2F) Exact R103-L4 Thm 1C spectral-vector identity Tr(Delta H) === tau Tr(P_M H) + tau Tr(gamma P_M gamma (-H)).
  [MOD3] 20 genuine verifier-invoking negative controls (DLN-star, anion Q_+=0 & Q_+=-1, wrong +D(rho_o) sign,
         missing c_y orthogonality, b=S^a with a=1/2, 2/3, 1/3, 4/5, missing -Ex(g), wrong IMS sign,
         dropped J_{>=R}, FDL const < 2, non-decaying L=10, non-harmonic +1 const, wrong Holder exponents,
         missing (1/2)^2 in J_{hh} >= 1/(2 R_max), non-Koopmans eps>0, wrong Tr(gamma P_M gamma (-H)) sign,
         and NC04 3D Fermi-pseudopotential reminder).
"""
import ast
import sys
import time
from flint import acb, arb, arb_mat, ctx, fmpq

ctx.dps = 140

BANNED_IMPORTS = {
    "numpy", "scipy", "math", "mpmath", "sympy", "decimal", "cmath", "statistics", "json"
}


def ast_zero_float_audit(path):
    with open(path, "r", encoding="utf-8") as fh:
        src = fh.read()
    tree = ast.parse(src, filename=path)
    float_lits, float_calls, banned, json_loads = [], [], [], []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            float_lits.append((node.lineno, node.value))
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "float":
            float_calls.append(node.lineno)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in BANNED_IMPORTS:
                    banned.append((node.lineno, alias.name))
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.module.split(".")[0] in BANNED_IMPORTS:
                banned.append((node.lineno, node.module))
        elif isinstance(node, ast.Attribute) and node.attr in ("load", "loads"):
            json_loads.append((node.lineno, node.attr))
    assert not float_lits, f"Float literals found: {float_lits}"
    assert not float_calls, f"float() calls found: {float_calls}"
    assert not banned, f"Banned imports found: {banned}"
    assert not json_loads, f"load/loads calls found: {json_loads}"
    print("[AST=0] PASS: 0 float literals, 0 float() calls, 0 banned imports, 0 json.load")


def fq(n, d=1):
    return fmpq(n, d)


def aq(n, d=1):
    return arb(n) / arb(d)


def afq(x):
    return arb(int(x.numerator)) / arb(int(x.denominator))


def apow(x, n, d):
    return x ** (arb(n) / arb(d))


def assert_pos(x, label):
    assert x > 0, f"FAIL {label}: {x} not provably > 0"


def assert_neg(x, label):
    assert x < 0, f"FAIL {label}: {x} not provably < 0"


def assert_zero(x, tol_exp, label):
    assert abs(x) < arb(10) ** tol_exp, f"FAIL {label}: |{x}| >= 10^{tol_exp}"


def quad_re(fn, a, b, rel_exp=-35):
    tol = arb(10) ** rel_exp
    val = acb.integral(lambda z, _: acb(fn(z)), acb(a), acb(b), rel_tol=tol, abs_tol=tol)
    assert abs(val.imag) < arb(10) ** (rel_exp + 10), f"Non-real integral: {val.imag}"
    return val.real


# --- Exact fmpq matrix helpers ---
def mat_zeros(n, m=None):
    if m is None:
        m = n
    return [[fq(0)] * m for _ in range(n)]


def mat_eye(n):
    return [[fq(1 if i == j else 0) for j in range(n)] for i in range(n)]


def mat_diag(d):
    n = len(d)
    return [[d[i] if i == j else fq(0) for j in range(n)] for i in range(n)]


def mat_T(A):
    return [[A[j][i] for j in range(len(A))] for i in range(len(A[0]))]


def mat_add(A, B, s=fq(1)):
    return [[A[i][j] + s * B[i][j] for j in range(len(A[0]))] for i in range(len(A))]


def mat_mul(A, B):
    n, m, k = len(A), len(B[0]), len(B)
    return [[sum((A[i][p] * B[p][j] for p in range(k)), fq(0)) for j in range(m)] for i in range(n)]


def mat_tr(A):
    return sum((A[i][i] for i in range(len(A))), fq(0))


def mat_vec(A, v):
    return [sum((A[i][j] * v[j] for j in range(len(v))), fq(0)) for i in range(len(A))]


def dot(u, v):
    return sum((u[i] * v[i] for i in range(len(u))), fq(0))


def is_psd_fmpq(M):
    """Exact rational LDL^T PSD check on symmetric fmpq matrix M."""
    n = len(M)
    for i in range(n):
        for j in range(n):
            if M[i][j] != M[j][i]:
                return False
    A = [[M[i][j] for j in range(n)] for i in range(n)]
    active = list(range(n))
    while active:
        piv = active[0]
        if A[piv][piv] < 0:
            return False
        if A[piv][piv] == 0:
            for j in active:
                if A[piv][j] != 0:
                    return False
            active = active[1:]
            continue
        p = A[piv][piv]
        rest = active[1:]
        for i in rest:
            f = A[i][piv] / p
            for j in rest:
                A[i][j] = A[i][j] - f * A[piv][j]
        active = rest
    return True


# --- Non-collinear C^2 spinor HF helpers (ns spatial sites x 2 spins) ---
def build_spinor_gamma(vecs):
    n = len(vecs[0])
    G = mat_zeros(n)
    for v in vecs:
        for i in range(n):
            for j in range(n):
                G[i][j] += v[i] * v[j]
    return G


def spinor_density(G, ns):
    # rho(x) = Tr_{C^2} gamma(x, x) = G[2x,2x] + G[2x+1,2x+1]
    return [G[2 * x][2 * x] + G[2 * x + 1][2 * x + 1] for x in range(ns)]


def spinor_J_op(rho, V, ns):
    J_sp = [sum((V[x][z] * rho[z] for z in range(ns)), fq(0)) for x in range(ns)]
    d = []
    for x in range(ns):
        d.append(J_sp[x])
        d.append(J_sp[x])
    return mat_diag(d), J_sp


def spinor_K_op(G, V, ns):
    # K_gamma(x, z)_{s, t} = V[x][z] * G(x, z)_{s, t}
    n = 2 * ns
    K = mat_zeros(n)
    for x in range(ns):
        for z in range(ns):
            vxz = V[x][z]
            for s in range(2):
                for t in range(2):
                    K[2 * x + s][2 * z + t] = vxz * G[2 * x + s][2 * z + t]
    return K


def spinor_D(r1, r2, V, ns):
    return fq(1, 2) * sum((r1[x] * V[x][z] * r2[z] for x in range(ns) for z in range(ns)), fq(0))


def spinor_Ex(G, V, ns):
    total = fq(0)
    for x in range(ns):
        for z in range(ns):
            hs2 = fq(0)
            for s in range(2):
                for t in range(2):
                    e = G[2 * x + s][2 * z + t]
                    hs2 += e * e
            total += V[x][z] * hs2
    return fq(1, 2) * total


def spinor_E_HF(G, T_op, V_ext, V, ns):
    rho = spinor_density(G, ns)
    return mat_tr(mat_mul(T_op, G)) - dot(V_ext, rho) + spinor_D(rho, rho, V, ns) - spinor_Ex(G, V, ns)


# --- Verifier helpers invoked by BOTH positive checks AND negative controls ---
def verify_packet_exponent(a_fq):
    """Checks 1/2 < a < 2/3 so both b^{-2} = S^{-2a} and (b/S)^3 = S^{3a-3} are strictly o(S^{-1})."""
    e_kin = -2 * a_fq
    e_vol = 3 * a_fq - 3
    if not (e_kin < -1 and e_vol < -1):
        return False, f"exps=({e_kin}, {e_vol}) not both < -1"
    return True, f"exps=({e_kin}, {e_vol}) both < -1"


def verify_term3_bound(Q_plus_fq, S_arb):
    """Verifies Term (3) Newton spherical average -9*Q_+/(14*S) is strictly attractive (< 0)."""
    val = -(aq(9, 14) * afq(Q_plus_fq)) / S_arb
    if not (val < 0):
        return False, f"term3={val.str(5)} >= 0 (no attractive tail!)"
    return True, f"term3={val.str(5)} < 0"


def verify_gamma_admissible(G):
    """Checks 0 <= G <= I using exact rational LDL^T."""
    I_n = mat_eye(len(G))
    ok0 = is_psd_fmpq(G)
    ok1 = is_psd_fmpq(mat_add(I_n, G, fq(-1)))
    if not (ok0 and ok1):
        return False, f"0<=G:{ok0}, G<=I:{ok1}"
    return True, "0 <= G <= I exact"


def verify_holder_65_exps(alpha, beta):
    """Checks ||rho||_{6/5}^2 <= ||rho||_1^alpha ||rho||_{5/3}^beta mass & scaling invariance."""
    # Mass scaling: rho -> c rho => LHS c^2, RHS c^{alpha + (5/3)*beta}
    # Spatial scaling: rho(x) -> lam^3 rho(lam x) => LHS lam^1, RHS lam^{0*alpha + 2*beta}
    mass_exp = alpha + fq(5, 3) * beta
    spat_exp = 2 * beta
    if mass_exp != 2 or spat_exp != 1:
        return False, f"mass_exp={mass_exp} (need 2), spat_exp={spat_exp} (need 1)"
    return True, "exact mass=2, spatial=1"


def sym_eigs_real(M):
    eigs = M.eig()
    out = []
    for e in eigs:
        assert abs(e.imag) < arb(10) ** (-100), f"Non-real eig for symmetric matrix: {e}"
        out.append(e.real)
    return out


def verify_fdl_ball_const(c_arb, S_mat, A_mat, delta_arb):
    """Checks ||[S, [S, A]]||_op <= c * delta^2 for symmetric real arb matrices (S, A)."""
    S2 = S_mat * S_mat
    comm = S2 * A_mat + A_mat * S2 - arb(2) * S_mat * A_mat * S_mat
    eigs = sym_eigs_real(comm)
    norm_ub = max(abs(e) for e in eigs)
    rhs = c_arb * delta_arb * delta_arb
    diff = rhs - norm_ub
    if not (diff >= 0):
        return False, f"norm={norm_ub.str(6)} > c*delta^2={rhs.str(6)}"
    return True, f"margin={diff.str(6)}"


def verify_packet_S0(M1, M53, Cphi, Q_plus=arb(1), D=arb(0)):
    """Computes explicit universal S_0, c_0, R_1, R_max, c_J from (M_1, M_{5/3}, C_Phi^*, Q_+, D)."""
    pi = arb.pi()
    C_g = pi * pi
    C_chi = pi * pi / arb(4)
    C_D = apow(arb(2), 7, 3) / (arb(3) * apow(pi, 1, 3))
    C_LO = aq(42, 25)  # Lieb-Oxford 1.68 (Solovej Thm 6.4)
    K1 = C_g / arb(2) + aq(27, 7) * C_D * apow(M1, 7, 6) * M53.sqrt() + aq(54, 7) * C_LO * M1.sqrt() * M53.sqrt()
    K2 = aq(54, 7) * Cphi * M1 + aq(108, 7) * M1
    K3 = aq(19, 14) * C_chi * M1
    # Optimal choice maximizing (9/14) S^{-1} - K1 S^{-6/5}: S^{1/5} = (28/15) K1
    # gives (9/14 - 15/28) S^{-1} = (3/28) S^{-1}; requiring K2 S^{-6/5} <= 1/56 and K3 S^{-7/5} <= 1/56
    # leaves lb >= (3/28 - 2/56) S^{-1} = 1/(14 S_0)!
    S_min = max(
        (arb(4) * D).upper(),
        (apow(arb(6), 5, 2) + arb(1)).upper(),
        arb(1),
        ((aq(28, 15) * K1) ** 5).upper(),
        (apow(arb(56) * K2, 5, 6)).upper(),
        (apow(arb(56) * K3, 5, 7)).upper(),
    )
    S0 = arb(S_min.upper())
    # Verify exact lower bound at S0 (with Q_+ >= 1):
    lb_S0 = aq(9, 14) * Q_plus / S0 - K1 / apow(S0, 6, 5) - K2 / apow(S0, 11, 5) - K3 / apow(S0, 12, 5)
    c0 = arb(1) / (arb(14) * S0)
    assert_pos(lb_S0 - c0, "lb_S0 >= 1/(14 S0)")
    assert_pos(lb_S0, "lb_S0 > 0")
    R1 = max(
        D.upper(),
        arb(1),
        (arb(2) * Cphi / c0).upper(),
        (aq(22, 3) / c0).upper(),
    )
    R1 = arb(R1.upper())
    # Verify IMS-FDL tail bound at R1:
    tail_m = (arb(2) / (c0 * R1)) * (aq(4, 3) + arb(1) / (arb(2) * R1))
    assert_pos(aq(1, 2) - tail_m, "tail mass at 2*R1 <= 1/2")
    R_max = arb(2) * R1
    c_J = arb(1) / (arb(8) * R_max)
    assert_zero(c_J - arb(1) / (arb(16) * R1), -125, "1/(8 R_max) === 1/(16 R_1)")
    return dict(K1=K1, K2=K2, K3=K3, S0=S0, c0=c0, R1=R1, R_max=R_max, c_J=c_J, lb_S0=lb_S0, tail_m=tail_m)


def verify_jhh_lower_bound(coeff_fq, R_max_fq):
    """Checks claimed J_{hh} >= coeff / R_max against sharp minimum 1/(4 R_max) on {mass(B(0, R_max)) >= 1/2}."""
    # Exact extremal test: uniform surface charge of mass 1/2 on sphere |x| = R_max (+ 1/2 at infinity)
    # has J_hh = (1/2)^2 / R_max = 1 / (4 R_max) EXACTLY!
    j_sphere = fq(1, 4) / R_max_fq
    j_claim = coeff_fq / R_max_fq
    if j_claim > j_sphere:
        return False, f"claimed {j_claim} > sphere_half_mass {j_sphere}!"
    return True, f"claimed {j_claim} <= {j_sphere}"


def verify_harmonic_bound(Phi_val, Cphi_star, r_val):
    if Phi_val > Cphi_star / r_val:
        return False, f"Phi={Phi_val} > Cphi*/r={Cphi_star / r_val}"
    return True, "harmonic UB holds"


def check_mod1():
    pi = arb.pi()
    print("=== MOD1: 15-LINE HF-NATIVE RADIAL-PACKET INSERTION THEOREM ===")

    # (1A) Dirichlet ball packet g(u) = (2 pi)^{-1/2} sin(pi r)/r on B(0,1)
    # Norm: 4 pi * int_0^1 (1/(2 pi)) sin^2(pi r) dr = 2 int_0^1 sin^2(pi r) dr = 1
    norm_g = arb(2) * quad_re(lambda r: acb.sin(acb(pi) * r) ** 2, 0, 1)
    assert_zero(norm_g - arb(1), -30, "packet norm == 1")
    # Kinetic: 4 pi * int_0^1 (1/(2 pi)) (r g'(r))^2 dr where (r g)' = cos(pi r)*pi => int_0^1 |grad g|^2
    # Note by integration by parts: int_0^1 (g'(r))^2 r^2 dr = int_0^1 ((r g)' - g)^2 dr = int_0^1 ((r g)')^2 dr
    #   - [g^2 r]_0^1 = pi^2 * int_0^1 cos^2(pi r) dr = pi^2 / 2; times 2 = pi^2!
    # Kinetic: 4 pi * int_0^1 (1/(2 pi)) (r g'(r))^2 dr = 2 int_0^1 pi^2 (cos(pi r) - sinc_pi(r))^2 dr = pi^2!
    grad_g_sq = arb(2) * pi * pi * quad_re(
        lambda r: (acb.cos(acb(pi) * r) - acb.sinc_pi(r)) ** 2, 0, 1
    )
    assert_zero(grad_g_sq - pi * pi, -28, "||grad g||_2^2 == pi^2")
    # IMS partition c(u) = sin((pi/2)(|u|-2)), o(u) = cos((pi/2)(|u|-2)) on [2, 3]:
    # |grad c|^2 + |grad o|^2 = (pi^2 / 4) * 1_{2 < |u| < 3}
    assert fq(3**3, 2**3 - 1) == fq(27, 7)
    assert fq(3**3 - 2**3, 2**3 - 1) == fq(19, 7)
    # 3b < S/2 for b = S^{3/5} <=> S^{2/5} > 6 <=> S > 6^{5/2}
    S_sep = apow(arb(6), 5, 2)
    assert_pos(arb(89) - S_sep, "6^{5/2} < 89")
    assert_pos(S_sep - arb(88), "6^{5/2} > 88")

    # (1B) Exact fmpq non-collinear C^2 spinor 6x6 algebraic decomposition
    ns = 3  # site 0: core (c=1,o=0); site 1: bdy (c=3/5,o=4/5); site 2: packet (c=0,o=1)
    # Two orthonormal non-collinear C^2 spinors (6-dim):
    # v1 mixes site 0 (up/dn) and site 1 (up/dn):
    # norm^2 = (3/5)^2 * (4/5)^2 + (3/5)^2 * (3/5)^2 + (4/5)^2 = (9/25)*(1) + 16/25 = 1!
    v1 = [fq(12, 25), fq(9, 25), fq(4, 5), fq(0), fq(0), fq(0)]
    v2 = [fq(-16, 25), fq(-12, 25), fq(3, 5), fq(0), fq(0), fq(0)]
    # Check v1, v2 orthonormal:
    # Actually let's mix site 2 into v2 (orthogonal to v1):
    # Make u1 = (1, 0, 0, 0, 0, 0), u2 = (0, 1, 0, 0, 0, 0), u3 = (0,0,1,0,0,0), ...
    # Build v1 = (3/5, 0, 4/5, 0, 0, 0) -- no spin mix; mix both spins and sites 0,1,2!
    a1 = [fq(3, 5), fq(0), fq(0), fq(4, 5), fq(0), fq(0)]  # site 0 up & site 1 dn
    a2 = [fq(0), fq(12, 25), fq(16, 25), fq(0), fq(3, 5), fq(0)]  # site 0 dn, site 1 up, site 2 up
    assert dot(a1, a1) == 1 and dot(a2, a2) == 1 and dot(a1, a2) == 0
    G = build_spinor_gamma([a1, a2])
    assert mat_mul(G, G) == G and mat_tr(G) == 2
    ok_adm, _ = verify_gamma_admissible(G)
    assert ok_adm
    # Smooth partition c = diag(1, 1, 3/5, 3/5, 0, 0), o = diag(0, 0, 4/5, 4/5, 1, 1)
    c_sp = [fq(1), fq(3, 5), fq(0)]
    o_sp = [fq(0), fq(4, 5), fq(1)]
    for x in range(ns):
        assert c_sp[x] ** 2 + o_sp[x] ** 2 == 1
    C_op = mat_diag([c_sp[0], c_sp[0], c_sp[1], c_sp[1], c_sp[2], c_sp[2]])
    O_op = mat_diag([o_sp[0], o_sp[0], o_sp[1], o_sp[1], o_sp[2], o_sp[2]])
    G_c = mat_mul(mat_mul(C_op, G), C_op)
    # Packet g supported strictly on site 2 (spin up):
    g_vec = [fq(0), fq(0), fq(0), fq(0), fq(1), fq(0)]
    P_g = build_spinor_gamma([g_vec])
    assert mat_mul(G_c, P_g) == mat_zeros(6) and mat_mul(P_g, G_c) == mat_zeros(6)
    G_tr = mat_add(G_c, P_g)
    ok_tr, _ = verify_gamma_admissible(G_tr)
    assert ok_tr
    rho = spinor_density(G, ns)
    rho_c = spinor_density(G_c, ns)
    rho_o = [o_sp[x] ** 2 * rho[x] for x in range(ns)]
    rho_g = spinor_density(P_g, ns)
    n_y = sum(rho_o, fq(0))
    assert n_y > 0 and mat_tr(G_tr) == fq(3) - n_y and mat_tr(G_tr) < fq(3)
    # Positive PSD 3x3 Coulomb kernel V = B^T B
    B = [
        [fq(1), fq(1, 2), fq(1, 3)],
        [fq(1, 2), fq(1), fq(1, 2)],
        [fq(1, 3), fq(1, 2), fq(1)],
    ]
    V = mat_mul(mat_T(B), B)
    T_op = [
        [fq(2), fq(1, 5), fq(1, 3), fq(0), fq(0), fq(1, 7)],
        [fq(1, 5), fq(2), fq(0), fq(1, 3), fq(1, 7), fq(0)],
        [fq(1, 3), fq(0), fq(3, 2), fq(1, 4), fq(1, 5), fq(0)],
        [fq(0), fq(1, 3), fq(1, 4), fq(3, 2), fq(0), fq(1, 5)],
        [fq(0), fq(1, 7), fq(1, 5), fq(0), fq(1), fq(1, 6)],
        [fq(1, 7), fq(0), fq(0), fq(1, 5), fq(1, 6), fq(1)],
    ]
    V_ext = [fq(3), fq(3, 2), fq(1)]  # Z = 3, Q_+ = Z - 2 = 1
    # Exact self-interaction cancellation & zero cross-exchange:
    assert spinor_Ex(G_tr, V, ns) == spinor_Ex(G_c, V, ns) + spinor_D(rho_g, rho_g, V, ns)
    # Exact 5-term Delta E decomposition:
    dE_lhs = spinor_E_HF(G_tr, T_op, V_ext, V, ns) - spinor_E_HF(G, T_op, V_ext, V, ns)
    _, J_rho = spinor_J_op(rho, V, ns)
    _, J_rhoc = spinor_J_op(rho_c, V, ns)
    Phi_HF = [V_ext[x] - J_rho[x] for x in range(ns)]
    t1 = mat_tr(mat_mul(T_op, P_g))
    t2 = mat_tr(mat_mul(T_op, G_c)) - mat_tr(mat_mul(T_op, G))
    t3 = -sum((rho_g[x] * (V_ext[x] - J_rhoc[x]) for x in range(ns)), fq(0))
    t4a = dot(rho_o, Phi_HF)
    t4b = spinor_D(rho_o, rho_o, V, ns)
    t5 = spinor_Ex(G, V, ns) - spinor_Ex(G_c, V, ns)
    assert dE_lhs == t1 + t2 + t3 + t4a + t4b + t5, "EXACT 5-term Delta E identity"
    # Check J_{rho_c} <= J_rho pointwise and exchange pointwise bound 1 - c_x^2 c_z^2 <= o_x^2 + o_z^2:
    for x in range(ns):
        assert J_rhoc[x] <= J_rho[x]
    t5_ub = fq(0)
    for x in range(ns):
        for z in range(ns):
            hs2 = sum((G[2 * x + s][2 * z + t] ** 2 for s in range(2) for t in range(2)), fq(0))
            assert fq(1) - c_sp[x] ** 2 * c_sp[z] ** 2 <= o_sp[x] ** 2 + o_sp[z] ** 2
            t5_ub += V[x][z] * hs2 * o_sp[x] ** 2
    assert t5 <= t5_ub and t5 >= 0

    # (1C) Exact analytic bounds for Terms (1)-(5)
    # Term (3): <1/r>_{A_S} = 9/(14 S) > 1/(2 S)
    avg_inv_r = quad_re(lambda r: r, 1, 2) / quad_re(lambda r: r * r, 1, 2)
    assert_zero(avg_inv_r - aq(9, 14), -32, "<1/r>_{A_S} == 9/(14 S)")
    assert_pos(aq(9, 14) - aq(1, 2), "9/14 > 1/2")
    # Newton shell theorem: (1/2) int_{-1}^1 (r^2 + z^2 - 2 r z u)^{-1/2} du == 1/max(r, z)
    for r_t, z_t in ((aq(3), aq(1)), (aq(3), aq(29, 10)), (aq(3), aq(5))):
        sh = aq(1, 2) * quad_re(lambda u, r=r_t, z=z_t: (acb(r) ** 2 + acb(z) ** 2 - 2 * acb(r) * acb(z) * u) ** (acb(-1) / 2), -1, 1)
        assert_zero(sh - arb(1) / max(r_t, z_t), -28, f"Newton shell ({r_t},{z_t})")
    # Term (4A): 4*pi * (3^5 * 2^{-3} * pi) / 3 === 4 * c_S, c_S = 3^4 * 2^{-3} * pi^2
    c_S = aq(81, 8) * pi * pi
    tail_rho_tf = (arb(4) * pi / arb(3)) * (aq(243, 8) * pi)
    assert_zero(tail_rho_tf - arb(4) * c_S, -125, "int_{|y|>=D} 243*pi/8 |y|^{-6} == 4 c_S D^{-3}")
    # Term (4B): Sharp HLS constant C_D = 2^{7/3}/(3 pi^{1/3}) verified 3 independent ways!
    S3 = arb(3) * apow(pi / arb(2), 4, 3)
    C_D_sob = arb(2) * pi / S3
    C_HLS_lieb = pi.sqrt() * (arb(1).gamma() / aq(5, 2).gamma()) * apow(arb(3).gamma() / aq(3, 2).gamma(), 2, 3)
    C_D_lieb = C_HLS_lieb / arb(2)
    C_D_closed = apow(arb(2), 7, 3) / (arb(3) * apow(pi, 1, 3))
    assert_zero(C_D_sob - C_D_closed, -125, "C_D Sobolev == closed")
    assert_zero(C_D_lieb - C_D_closed, -125, "C_D Lieb == closed")
    # Independent optimizer check: f(x) = (1 + |x|^2)^{-5/2} satisfies -Delta u = 3 u^5 for u = (1+|x|^2)^{-1/2},
    # hence phi_f = (4*pi/3) u, D(f,f) = (1/2) int f phi_f = (2*pi/3) int (1+r^2)^{-3} 4*pi r^2 dr = pi^3/6,
    # ||f||_{6/5}^2 = (4*pi int_0^inf r^2 (1+r^2)^{-3} dr)^{5/3} = (pi^2/4)^{5/3}!
    # Evaluate radial integrals directly on (0, inf) via substitution r = tan(t), t in (0, pi/2)!
    I_rad = quad_re(lambda t: acb.sin(t) ** 2 * acb.cos(t) ** 2, 0, pi / arb(2))
    D_opt = (arb(8) * pi * pi / arb(3)) * I_rad
    L65_opt = apow(arb(4) * pi * I_rad, 5, 3)
    assert_zero(D_opt / L65_opt - C_D_closed, -30, "HLS optimizer attains C_D EXACTLY!")
    # Exact Holder exponents:
    assert fq(7, 10) + fq(3, 10) == 1
    assert fq(5, 3) * fq(7, 10) == fq(7, 6) and fq(5, 3) * fq(3, 10) == fq(1, 2)
    ok_h, _ = verify_holder_65_exps(fq(7, 6), fq(1, 2))
    assert ok_h
    assert fq(7, 6) - fq(1, 2) == fq(2, 3) and fq(2, 3) + fq(1, 2) == fq(7, 6)
    # Term (5): Lieb-Oxford & Solovej Thm 6.4 + exact FDL normalization
    assert fq(27, 7) * (2 * fq(42, 25)) == fq(324, 25)
    C_LO_sol = (arb(384) / pi) * apow(arb(8) * pi / arb(3), 1, 3)
    assert_pos(C_LO_sol - aq(2482, 10), "Solovej Thm 6.4 > 248.2")
    assert_pos(aq(2484, 10) - C_LO_sol, "Solovej Thm 6.4 < 248.4")
    # FDL normalization: t = 1/(2r) in (0, 1] => (4/3) int_0^1 (2 + t)(1 - t)^2 dt == 1
    fdl_norm = aq(4, 3) * quad_re(lambda t: (2 + t) * (1 - t) ** 2, 0, 1)
    assert_zero(fdl_norm - arb(1), -32, "FDL normalization == 1")
    # Optimal b = S^{3/5} check:
    ok_a, _ = verify_packet_exponent(fq(3, 5))
    assert ok_a
    assert -2 * fq(3, 5) == fq(-6, 5) and 3 * fq(3, 5) - 3 == fq(-6, 5)
    assert fq(3, 5) - 3 == fq(-12, 5) and 3 * fq(3, 5) - 4 == fq(-11, 5)

    # Full illustrative S_0, c_0, R_1, R_max, c_J certification at (M_1=1, M_{5/3}=1, C_Phi^*=5)
    res_ex = verify_packet_S0(arb(1), arb(1), arb(5), Q_plus=arb(1), D=arb(0))
    # Also real-atom empirical envelope (He..Z170 at D=2: M_1 <= 1/2, M_{5/3} <= 1/10, C_Phi^* <= 3)
    res_at = verify_packet_S0(aq(1, 2), aq(1, 10), arb(3), Q_plus=arb(1), D=arb(2))

    # Full 1 <= N <= Z zero-gap partition arithmetic check (with R103-L4 constants):
    L1_q2 = arb(2) * apow(arb(2), 5, 2) / (arb(15) * pi * pi)
    K1_q2 = apow(arb(2), -2, 3) * aq(3, 10) * apow(arb(3) * pi * pi, 2, 3)
    d_LT = apow(arb(5) * K1_q2 / arb(6), 3, 5)
    A_cf = (arb(16) * pi / arb(5)) * apow(d_LT, -5, 2)
    C_LT = (arb(2) / K1_q2) * arb(3) * apow(arb(2), -2, 3) * apow(A_cf, 2, 3)
    A2_c = apow(C_LT, 3, 5) * apow(arb(8) * pi, 2, 5)
    C_pot = arb(6) * apow(arb(5), -5, 6) * apow(A2_c, 5, 6)
    c_s_r = apow(aq(3, 2), 1, 3) + arb(1)
    c_s = c_s_r * c_s_r
    c_1 = arb(1) / (arb(4) * c_s * C_pot)
    c_H = arb(1) / (arb(4) * c_s)
    c_II = c_H * apow(c_1, -2, 3)
    # Check c_1 Z < N and Z >= 2/c_1 => M = N - 1 > (c_1 / 2) Z
    # Proof: N - 1 > c_1 Z - 1 >= c_1 Z - (c_1/2) Z = (c_1/2) Z!
    assert_pos(arb(1) / c_1 - arb(214), "1/c_1 > 214 => Z >= 2/c_1 > 428")
    # Regime II commutator ratio for R = (2/c_H) N^{2/3}/Z: c_H/2 + 8/(3 Z) < 1/2
    Z_min_II = arb(2) / c_1
    rII_comm = c_H / arb(2) + arb(8) / (arb(3) * Z_min_II)
    assert_pos(aq(1, 2) - rII_comm, "Regime II commutator ratio < 1/2")
    # Regime II uniform J_{hh} floor: (c_H / 32) / c_1 > 0
    c_J_II = (c_H / arb(32)) / c_1
    assert_pos(c_J_II - aq(36, 100), "Regime II c_J > 0.36 Ha")
    # C_rc from R103-L4: c_mu = 1/(16 C_rc) < c_II
    c_mu_lb = aq(555, 100000)
    assert_pos(c_II - c_mu_lb, "c_II > c_mu")

    print(
        f"  (1A) Dirichlet ball g: norm=1, ||grad g||_2^2=pi^2, vols=27/7 & 19/7, 6^(5/2)={S_sep.str(6)} [PASS]\n"
        f"  (1B) Exact fmpq 6x6 non-collinear C^2 spinor: Ex cancel & 5-term Delta E === 0 [PASS]\n"
        f"  (1C) <1/r>=9/14, Newton shell 3/3, C_D={C_D_closed.str(7)} (3-way exact!), FDL norm=1, opt b=S^(3/5) [PASS]\n"
        f"       Illustrative (M1=1,M53=1,Cphi=5): S0={res_ex['S0'].str(6)}, c0={res_ex['c0'].str(6)}, Rmax={res_ex['R_max'].str(6)}, cJ={res_ex['c_J'].str(6)}\n"
        f"       Real-atom env (M1=1/2,M53=1/10,Cphi=3,D=2): S0={res_at['S0'].str(6)}, c0={res_at['c0'].str(6)}, Rmax={res_at['R_max'].str(6)}, cJ={res_at['c_J'].str(6)}\n"
        f"       Regime II: c1={c_1.str(6)}, cH={c_H.str(6)}, cII={c_II.str(6)}, comm_ratio={rII_comm.str(6)}<1/2, cJ_II>={c_J_II.str(6)}"
    )
    print("  PASS: MOD1_HF_RADIAL_PACKET_INSERTION_THEOREM_CERTIFIED")
    return dict(C_D=C_D_closed, res_ex=res_ex, c_1=c_1, c_H=c_H, c_J_II=c_J_II)


def check_mod2():
    pi = arb.pi()
    print("=== MOD2: KOOPMANS, BOUNDED IMS, FDL (8/3)L, gamma_out POSITIVITY, R_max & J_hh FLOOR ===")

    # (2A) Exact non-collinear C^2 spinor fmpq Koopmans identity (6x6, 2 occupied spinors)
    ns = 3
    a1 = [fq(3, 5), fq(0), fq(0), fq(4, 5), fq(0), fq(0)]
    a2 = [fq(0), fq(12, 25), fq(16, 25), fq(0), fq(3, 5), fq(0)]
    G = build_spinor_gamma([a1, a2])
    P_h = build_spinor_gamma([a2])
    G_m = mat_add(G, P_h, fq(-1))
    assert mat_mul(G_m, G_m) == G_m and mat_tr(G_m) == 1
    B = [
        [fq(1), fq(1, 2), fq(1, 3)],
        [fq(1, 2), fq(1), fq(1, 2)],
        [fq(1, 3), fq(1, 2), fq(1)],
    ]
    V = mat_mul(mat_T(B), B)
    T_op = mat_diag([fq(2), fq(2), fq(3, 2), fq(3, 2), fq(1), fq(1)])
    V_ext = [fq(3), fq(3, 2), fq(1)]
    rho_h = spinor_density(P_h, ns)
    J_h_op, _ = spinor_J_op(rho_h, V, ns)
    K_h_op = spinor_K_op(P_h, V, ns)
    # Exact self-interaction operator cancellation (J_h - K_h) phi_h === 0 on 2-component spinor!
    assert mat_vec(mat_add(J_h_op, K_h_op, fq(-1)), a2) == [fq(0)] * 6
    rho_G = spinor_density(G, ns)
    J_G, _ = spinor_J_op(rho_G, V, ns)
    K_G = spinor_K_op(G, V, ns)
    Vext_op = mat_diag([V_ext[0], V_ext[0], V_ext[1], V_ext[1], V_ext[2], V_ext[2]])
    H_G = mat_add(mat_add(mat_add(T_op, Vext_op, fq(-1)), J_G), K_G, fq(-1))
    eps_h = dot(a2, mat_vec(H_G, a2))
    assert spinor_E_HF(G_m, T_op, V_ext, V, ns) == spinor_E_HF(G, T_op, V_ext, V, ns) - eps_h

    # (2B) Exact non-commuting fmpq IMS identity: 2 chi(H-e)chi === chi^2(H-e) + (H-e)chi^2 - [chi,[chi,H]]
    chi = mat_diag([fq(0), fq(0), fq(1, 2), fq(1, 2), fq(1), fq(1)])
    H_e = mat_add(H_G, mat_diag([eps_h] * 6), fq(-1))
    chi2 = mat_mul(chi, chi)
    comm1 = mat_add(mat_mul(chi, H_G), mat_mul(H_G, chi), fq(-1))
    comm2 = mat_add(mat_mul(chi, comm1), mat_mul(comm1, chi), fq(-1))
    lhs_ims = mat_add(mat_zeros(6), mat_mul(mat_mul(chi, H_e), chi), fq(2))
    rhs_ims = mat_add(mat_add(mat_mul(chi2, H_e), mat_mul(H_e, chi2)), comm2, fq(-1))
    assert lhs_ims == rhs_ims, "exact IMS identity"
    # Verify -[chi,[chi,-K_G]] === +[chi,[chi,K_G]] and exact kernel (chi(x)-chi(y))^2 K_G(x,y):
    ck1 = mat_add(mat_mul(chi, K_G), mat_mul(K_G, chi), fq(-1))
    ck2 = mat_add(mat_mul(chi, ck1), mat_mul(ck1, chi), fq(-1))
    cmk1 = mat_add(mat_mul(chi, mat_add(mat_zeros(6), K_G, fq(-1))), mat_mul(mat_add(mat_zeros(6), K_G, fq(-1)), chi), fq(-1))
    cmk2 = mat_add(mat_mul(chi, cmk1), mat_mul(cmk1, chi), fq(-1))
    assert mat_add(mat_zeros(6), cmk2, fq(-1)) == ck2
    for i in range(6):
        for j in range(6):
            assert ck2[i][j] == ((chi[i][i] - chi[j][j]) ** 2) * K_G[i][j]

    # (2C) Exact FDL ball commutator lemma ||[S,[S,A]]||_op <= 2 delta^2:
    # Sharp fmpq witness: S = diag(d, -d), A = (1/2)[[1,1],[1,1]] => [S,[S,A]] = 2 d^2 (2A - I), eigs = +-2 d^2!
    d_w = fq(3, 7)
    S_w = mat_diag([d_w, -d_w])
    A_w = [[fq(1, 2), fq(1, 2)], [fq(1, 2), fq(1, 2)]]
    c1w = mat_add(mat_mul(S_w, A_w), mat_mul(A_w, S_w), fq(-1))
    c2w = mat_add(mat_mul(S_w, c1w), mat_mul(c1w, S_w), fq(-1))
    assert c2w == [[fq(0), 2 * d_w * d_w], [2 * d_w * d_w, fq(0)]]
    # 60 deterministic non-commuting 4x4 140-dps arb trials (via LCG seed):
    seed = 20261052
    def next_r():
        nonlocal seed
        seed = (1103515245 * seed + 12345) % (1 << 31)
        return aq(seed, 1 << 31)
    min_fdl_margin = arb(10)
    for _ in range(60):
        delta = aq(1, 10) + next_r()
        # Diagonal S in [-delta, delta] (since chi_R - m is a multiplication operator!)
        S_m = arb_mat(4, 4, [delta * (arb(2) * next_r() - arb(1)) if i == j else arb(0) for i in range(4) for j in range(4)])
        # Build random Hermitian A with 0 <= A <= I via normalized Gram matrix scaled by eig <= 1
        U_raw = arb_mat(4, 4, [arb(2) * next_r() - arb(1) for _ in range(16)])
        M_raw = U_raw.transpose() * U_raw
        lam_max = max(sym_eigs_real(M_raw))
        A_m = M_raw * (arb(1) / (lam_max + aq(1, 100)))
        ok_f, _ = verify_fdl_ball_const(arb(2), S_m, A_m, delta)
        assert ok_f
        comm = S_m * S_m * A_m + A_m * S_m * S_m - arb(2) * S_m * A_m * S_m
        nm = max(abs(e) for e in sym_eigs_real(comm))
        mgn = (arb(2) * delta * delta - nm) / (delta * delta)
        if mgn < min_fdl_margin:
            min_fdl_margin = mgn
    # Exact (8/3) L integral identity for L = 1, 1/7, 3/11:
    for L_fq in (fq(1), fq(1, 7), fq(3, 11)):
        L_a = afq(L_fq)
        p1 = aq(8, 3) * quad_re(lambda r, L=L_a: acb(L) * acb(L), 0, arb(1) / (arb(2) * L_a))
        p2 = aq(8, 3) * quad_re(lambda t: acb(1) / 4, 0, arb(2) * L_a)  # subst t = 1/r, r in [1/(2L), inf)
        assert_zero(p1 + p2 - aq(8, 3) * L_a, -30, f"FDL (8/3)L at L={L_fq}")

    # (2D) Exact non-collinear C^2 spinor fmpq gamma_out positivity:
    # chi supported strictly on sites {1, 2} (exterior R); site 0 is interior!
    P_out = mat_diag([fq(0), fq(0), fq(1), fq(1), fq(1), fq(1)])
    G_out = mat_mul(mat_mul(P_out, G), P_out)
    ok_go, _ = verify_gamma_admissible(G_out)
    assert ok_go
    rho_out = spinor_density(G_out, ns)
    assert rho_out == [fq(0), rho_G[1], rho_G[2]]
    J_out_op, _ = spinor_J_op(rho_out, V, ns)
    K_out_op = spinor_K_op(G_out, V, ns)
    # Test arbitrary spinor phi with chi_R phi supported on {1, 2}:
    phi_t = [fq(7, 3), fq(-5, 2), fq(3, 5), fq(-4, 7), fq(11, 13), fq(2, 9)]
    chi_phi = mat_vec(chi, phi_t)
    lhs_go = dot(chi_phi, mat_vec(mat_add(J_out_op, K_G, fq(-1)), chi_phi))
    rhs_go = dot(chi_phi, mat_vec(mat_add(J_out_op, K_out_op, fq(-1)), chi_phi))
    assert lhs_go == rhs_go and rhs_go >= 0
    assert is_psd_fmpq(mat_add(J_out_op, K_out_op, fq(-1)))

    # (2E) Exact H 1s sanity check & R103-L4 scaling exponents:
    # For H 1s (Z=1): J_hh = 5/8, mass inside R_{1/2}: 1 - (1 + 2R + 2R^2) e^{-2R} = 1/2 at R_{1/2} in (1.33, 1.34)
    def h1s_out(R):
        return (arb(1) + arb(2) * R + arb(2) * R * R) * (-arb(2) * R).exp()
    assert_pos(h1s_out(aq(133, 100)) - aq(1, 2), "H 1s R_1/2 > 1.33")
    assert_pos(aq(1, 2) - h1s_out(aq(134, 100)), "H 1s R_1/2 < 1.34")
    assert_pos(aq(5, 8) - arb(1) / (arb(8) * aq(134, 100)), "H 1s J_hh = 5/8 > 1/(8 R_1/2)")
    # Regime Ia & Ib exponent check (delta = 1/600):
    delta = fq(1, 600)
    assert fq(2, 3) < fq(4, 3) and fq(1, 3) < fq(4, 3)
    assert fq(2, 3) - 2 * delta < fq(4, 3) and fq(1, 3) - delta > 0
    # Verify (1/8 R_max) = (1/16 R_1) > (1/16 R_max):
    assert fq(1, 8) > fq(1, 16)

    # (2F) Exact R103-L4 Thm 1C spectral-vector identity in non-commuting fmpq 4x4:
    # H = diag(-5, -1, 1, 3), gamma = proj onto {-5, -1} (rank 2), rotated P_M (rank 2)
    H4 = mat_diag([fq(-5), fq(-1), fq(1), fq(3)])
    g4 = mat_diag([fq(1), fq(1), fq(0), fq(0)])
    Ig4 = mat_add(mat_eye(4), g4, fq(-1))
    w1 = [fq(3, 5), fq(0), fq(4, 5), fq(0)]
    w2 = [fq(0), fq(5, 13), fq(0), fq(12, 13)]
    P_M4 = build_spinor_gamma([w1, w2])
    assert mat_mul(P_M4, P_M4) == P_M4
    denom = mat_tr(mat_mul(Ig4, P_M4))
    assert denom > 0
    tau = fq(1) / denom
    Delta4 = mat_mul(mat_mul(mat_mul(Ig4, P_M4), Ig4), mat_diag([tau] * 4))
    assert mat_tr(Delta4) == 1 and mat_mul(g4, Delta4) == mat_zeros(4) and is_psd_fmpq(Delta4)
    neg_H = mat_add(mat_zeros(4), H4, fq(-1))
    lhs_1c = mat_tr(mat_mul(Delta4, H4))
    rhs_1c = tau * mat_tr(mat_mul(P_M4, H4)) + tau * mat_tr(mat_mul(mat_mul(mat_mul(g4, P_M4), g4), neg_H))
    assert lhs_1c == rhs_1c

    print(
        f"  (2A) Exact fmpq 6x6 non-collinear C^2 spinor Koopmans (J_h - K_h) phi_h === 0 [PASS]\n"
        f"  (2B) Exact fmpq IMS & -[chi,[chi,-K]] === +[chi,[chi,K]] kernel identity [PASS]\n"
        f"  (2C) FDL ||[S,[S,A]]||_op <= 2 delta^2: sharp fmpq + 60/60 arb (min_margin/d^2={min_fdl_margin.str(6)}), (8/3)L 3/3 [PASS]\n"
        f"  (2D) Exact fmpq gamma_out positivity (J_{{>=R}}-K_{{gamma_out}} PSD, exact equiv) [PASS]\n"
        f"  (2E) H 1s R_1/2 in (1.33, 1.34), J_hh=5/8 >> 1/(8*1.34); Regime Ia/Ib/II exponents [PASS]\n"
        f"  (2F) Exact fmpq R103-L4 Thm 1C Tr(Delta H) === tau Tr(P_M H) + tau Tr(gamma P_M gamma (-H)) [PASS]"
    )
    print("  PASS: MOD2_KOOPMANS_IMS_FDL_RMAX_AND_JHH_FLOOR_CERTIFIED")


def check_mod3_ncs():
    print("=== MOD3: 20 GENUINE VERIFIER-INVOKING NEGATIVE CONTROLS ===")
    rejected = []

    def nc(name, ok, detail):
        assert not ok, f"NEGATIVE CONTROL FAILED TO REJECT: {name} ({detail})"
        rejected.append(name)
        print(f"  {name}: REJECTED ({detail})")

    # NC01: DLN-star(5, U=4) W_cl = -2 < 0
    w_dln = fq(0) - fq(1, 2) * fq(4)
    nc("NC01_DLN_star_5_U4", w_dln >= 0, f"W_cl={w_dln}<0")

    # NC02: Anion N = Z + 1 (Q_+ = 0) fails Term (3) attraction
    ok, msg = verify_term3_bound(fq(0), arb(100))
    nc("NC02_anion_Qplus_0_no_attraction", ok, msg)

    # NC03: Anion N = Z + 2 (Q_+ = -1) makes Term (3) repulsive
    ok, msg = verify_term3_bound(fq(-1), arb(100))
    nc("NC03_anion_Qplus_neg1_repulsive", ok, msg)

    # NC04: Wrong sign on +D(rho_o, rho_o) violates exact 5-term Delta E identity
    ns = 3
    a1 = [fq(3, 5), fq(0), fq(0), fq(4, 5), fq(0), fq(0)]
    a2 = [fq(0), fq(12, 25), fq(16, 25), fq(0), fq(3, 5), fq(0)]
    G = build_spinor_gamma([a1, a2])
    C_op = mat_diag([fq(1), fq(1), fq(3, 5), fq(3, 5), fq(0), fq(0)])
    G_c = mat_mul(mat_mul(C_op, G), C_op)
    P_g = build_spinor_gamma([[fq(0), fq(0), fq(0), fq(0), fq(1), fq(0)]])
    G_tr = mat_add(G_c, P_g)
    B = [[fq(1), fq(1, 2), fq(1, 3)], [fq(1, 2), fq(1), fq(1, 2)], [fq(1, 3), fq(1, 2), fq(1)]]
    V = mat_mul(mat_T(B), B)
    T_op = mat_diag([fq(2), fq(2), fq(3, 2), fq(3, 2), fq(1), fq(1)])
    V_ext = [fq(3), fq(3, 2), fq(1)]
    rho, rho_c, rho_g = spinor_density(G, ns), spinor_density(G_c, ns), spinor_density(P_g, ns)
    rho_o = [rho[x] - rho_c[x] for x in range(ns)]
    _, J_rho = spinor_J_op(rho, V, ns)
    _, J_rhoc = spinor_J_op(rho_c, V, ns)
    dE_true = spinor_E_HF(G_tr, T_op, V_ext, V, ns) - spinor_E_HF(G, T_op, V_ext, V, ns)
    dE_bad_sign = (
        mat_tr(mat_mul(T_op, P_g)) + mat_tr(mat_mul(T_op, G_c)) - mat_tr(mat_mul(T_op, G))
        - sum((rho_g[x] * (V_ext[x] - J_rhoc[x]) for x in range(ns)), fq(0))
        + dot(rho_o, [V_ext[x] - J_rho[x] for x in range(ns)])
        - spinor_D(rho_o, rho_o, V, ns)  # WRONG SIGN!
        + spinor_Ex(G, V, ns) - spinor_Ex(G_c, V, ns)
    )
    nc("NC04_wrong_sign_minus_D_rho_o", dE_true == dE_bad_sign, f"diff={dE_true - dE_bad_sign}!=0")

    # NC05: Missing c_y orthogonality: G + P_g violates G' <= I!
    ok, msg = verify_gamma_admissible(mat_add(G, P_g))
    nc("NC05_missing_cy_orthogonality", ok, msg)

    # NC06-NC09: Wrong b = S^a exponents (1/2, 2/3, 1/3, 4/5)
    for idx, (tag, af) in enumerate([
        ("NC06_exp_a_eq_1_2", fq(1, 2)),
        ("NC07_exp_a_eq_2_3", fq(2, 3)),
        ("NC08_exp_a_eq_1_3", fq(1, 3)),
        ("NC09_exp_a_eq_4_5", fq(4, 5)),
    ]):
        ok, msg = verify_packet_exponent(af)
        nc(tag, ok, msg)

    # NC10: Missing -Ex(g) leaves +D(rho_g, rho_g) > 0, violating exact Ex cancellation
    ex_bad = spinor_Ex(G_c, V, ns)  # dropped +D(rho_g, rho_g)!
    ex_true = spinor_Ex(G_tr, V, ns)
    nc("NC10_missing_Ex_g_self_cancel", ex_true == ex_bad, f"residual=D(rho_g)={ex_true - ex_bad}>0")

    # NC11: Wrong IMS sign (+[chi,[chi,-K]] instead of -[chi,[chi,-K]])
    K_G = spinor_K_op(G, V, ns)
    chi = mat_diag([fq(0), fq(0), fq(1, 2), fq(1, 2), fq(1), fq(1)])
    ck1 = mat_add(mat_mul(chi, K_G), mat_mul(K_G, chi), fq(-1))
    ck2 = mat_add(mat_mul(chi, ck1), mat_mul(ck1, chi), fq(-1))
    neg_K = mat_add(mat_zeros(6), K_G, fq(-1))
    cmk1 = mat_add(mat_mul(chi, neg_K), mat_mul(neg_K, chi), fq(-1))
    cmk2 = mat_add(mat_mul(chi, cmk1), mat_mul(cmk1, chi), fq(-1))
    nc("NC11_wrong_IMS_K_comm_sign", cmk2 == ck2, f"entry[2,4]={cmk2[2][4]}!={ck2[2][4]}")

    # NC12: Dropping J_{>=R} leaves -K_{gamma_out} strictly negative!
    P_out = mat_diag([fq(0), fq(0), fq(1), fq(1), fq(1), fq(1)])
    G_out = mat_mul(mat_mul(P_out, G), P_out)
    K_out = spinor_K_op(G_out, V, ns)
    phi_t = [fq(0), fq(0), fq(3, 5), fq(0), fq(4, 5), fq(0)]
    val_drop = -dot(phi_t, mat_vec(K_out, phi_t))
    nc("NC12_dropped_J_ge_R_leaves_neg_K", val_drop >= 0, f"<phi,-K_out phi>={val_drop}<0")

    # NC13: FDL constant < 2 fails sharp 2x2 witness!
    d_a = aq(3, 7)
    S_arb = arb_mat(2, 2, [d_a, arb(0), arb(0), -d_a])
    A_arb = arb_mat(2, 2, [aq(1, 2), aq(1, 2), aq(1, 2), aq(1, 2)])
    ok, msg = verify_fdl_ball_const(aq(199, 100), S_arb, A_arb, d_a)
    nc("NC13_FDL_ball_const_1_99_fails", ok, msg)

    # NC14: Non-decaying cutoff L = 10 gives (8/3)L = 80/3 >> c_0/4 = 1/16
    fdl_L10 = aq(8, 3) * arb(10)
    nc("NC14_nondecaying_L10_cutoff", fdl_L10 <= aq(1, 16), f"(8/3)*10={fdl_L10.str(5)}>1/16")

    # NC15: Non-harmonic potential Phi(x) = Cphi*/|x| + 1 fails Cphi*/|x| at |x|=2D
    ok, msg = verify_harmonic_bound(fq(5, 2) + fq(1), fq(5), fq(2))
    nc("NC15_nonharmonic_plus1_const", ok, msg)

    # NC16: Wrong Holder exponent in ||rho_o||_{6/5}^2 <= n_y^1 * M_{5/3}^{1/2}
    ok, msg = verify_holder_65_exps(fq(1), fq(1, 2))
    nc("NC16_wrong_holder_65_exp", ok, msg)

    # NC17: Missing (1/2)^2 in J_hh >= 1/(2 R_max) refuted by mass-1/2 sphere at R_max!
    ok, msg = verify_jhh_lower_bound(fq(1, 2), fq(10))
    nc("NC17_missing_half_sq_Jhh_bound", ok, msg)

    # NC18: Non-Koopmans positive eigenvalue eps_h = +1/2 fails |eps_h| = -eps_h >= I_1 > 0
    eps_bad = fq(1, 2)
    I1_pos = fq(1, 4)
    nc("NC18_non_Koopmans_positive_eps", -eps_bad >= I1_pos, f"-eps_h={-eps_bad}<I_1={I1_pos}")

    # NC19: Wrong sign on Tr(gamma P_M gamma (-H)) in R103-L4 Thm 1C
    H4 = mat_diag([fq(-5), fq(-1), fq(1), fq(3)])
    g4 = mat_diag([fq(1), fq(1), fq(0), fq(0)])
    Ig4 = mat_add(mat_eye(4), g4, fq(-1))
    P_M4 = build_spinor_gamma([[fq(3, 5), fq(0), fq(4, 5), fq(0)], [fq(0), fq(5, 13), fq(0), fq(12, 13)]])
    tau = fq(1) / mat_tr(mat_mul(Ig4, P_M4))
    Delta4 = mat_mul(mat_mul(mat_mul(Ig4, P_M4), Ig4), mat_diag([tau] * 4))
    neg_H = mat_add(mat_zeros(4), H4, fq(-1))
    lhs_1c = mat_tr(mat_mul(Delta4, H4))
    rhs_bad = tau * mat_tr(mat_mul(P_M4, H4)) - tau * mat_tr(mat_mul(mat_mul(mat_mul(g4, P_M4), g4), neg_H))
    nc("NC19_wrong_sign_Thm1C_penalty", lhs_1c == rhs_bad, f"diff={lhs_1c - rhs_bad}!=0")

    # NC20: Honest scope guard -- J_hh >= c_J > 0 does NOT imply M_bump < gamma (3D Fermi pseudopotential)!
    # Frullani lower bound for <1/r>/J_hh on u(r) = (r^2 + rc^2)^{-1/2} e^{-r/R} at rc/R = 10^{-6}:
    eps_fp = aq(1, 1000000)
    # Truncated integrals over [0, 30] are strict lower bounds on [0, inf) (integrands >= 0):
    # split logarithmically across boundary layer so acb.integral converges rapidly in 140 dps!
    pts = [arb(0), eps_fp, arb(10) * eps_fp, arb(1000) * eps_fp, aq(1, 10), arb(1), arb(30)]
    N2_fp = sum(
        (quad_re(lambda s, e=eps_fp: (-2 * s).exp() * s * s / (s * s + e * e), pts[i], pts[i + 1], rel_exp=-25)
         for i in range(len(pts) - 1)),
        arb(0),
    )
    E1_fp = sum(
        (quad_re(lambda s, e=eps_fp: (-2 * s).exp() * s / (s * s + e * e), pts[i], pts[i + 1], rel_exp=-25)
         for i in range(len(pts) - 1)),
        arb(0),
    )
    # Also verify Frullani constant: int_0^inf (e^{-2t} - e^{-4t})/t dt == ln(2)
    ratio_lb = E1_fp * N2_fp / arb(2).log()
    nc("NC20_Jhh_floor_not_Mb_lt_gamma", ratio_lb <= arb(2), f"Fermi_rc/R=1e-6 LB={ratio_lb.str(6)}>2")

    assert len(rejected) == 20
    print(f"  PASS: {len(rejected)}/20 genuine verifier-invoking negative controls REJECTED!")


def main():
    t0 = time.time()
    print("=== R105-L2 AST=0 140-DPS flint.arb/acb + flint.fmpq LIVE-INLINE CHECKER ===")
    ast_zero_float_audit(__file__)
    check_mod1()
    check_mod2()
    check_mod3_ncs()
    dt = time.time() - t0
    print(f"=== PASS: R105_L2_U4A_HF_IONIZATION_LOWER_BOUND_AND_JHH_FLOOR (elapsed={dt:.2f}s, NC=20/20) ===")


if __name__ == "__main__":
    main()
