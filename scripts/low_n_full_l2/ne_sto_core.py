#!/usr/bin/env python3
"""R87-L1 Core Module: Exact Rational Multi-STO Neutral Ne (Z=10, 1s^2 2s^2 2p^6)
Wavefunction, Elementary Closed-Form Coulomb Potentials, Orbital Energies,
and Modified Riccati-Bessel Green's Functions (l = 0, 1, 2) in 80-dps flint.arb.

STRICT AST=0: ZERO float literals anywhere in this file!
"""
from __future__ import annotations

from fractions import Fraction
from flint import arb, acb, arb_mat, ctx


def _fact(n: int) -> int:
    r = 1
    for i in range(2, n + 1):
        r *= i
    return r

DPS = 80
ctx.dps = DPS

Z_NE = 10


def q(num: int, den: int = 1) -> arb:
    return arb(num) / arb(den)


def qf(fr: Fraction) -> arb:
    return arb(fr.numerator) / arb(fr.denominator)


def arb_interval(lo: arb, hi: arb) -> arb:
    """Create tight arb ball containing [lo, hi]."""
    mid = (lo + hi) / arb(2)
    rad = (hi - lo) / arb(2)
    if rad.lower() < arb(0):
        rad = arb(0)
    return arb(mid, rad)


def sto_norm_arb(n: int, z: arb) -> arb:
    """Normalization N such that int_0^inf (N r^n e^{-z r})^2 dr = 1."""
    return ((arb(2) * z) ** (n + q(1, 2))) / arb(_fact(2 * n)).sqrt()


def sto_int_arb(p: int, a: arb) -> arb:
    """Exact int_0^inf r^p e^{-a r} dr = p! / a^{p+1}."""
    return arb(_fact(p)) / (a ** (p + 1))


def build_sto_terms(basis: list[tuple[int, Fraction]], coeffs: list[Fraction]) -> list[tuple[int, arb, arb]]:
    """Expand sum_i coeffs[i] * N_i * r^{n_i} e^{-z_i r} into (n, z, amp) triples."""
    terms = []
    for (n, zf), cf in zip(basis, coeffs):
        z = qf(zf)
        amp = qf(cf) * sto_norm_arb(n, z)
        terms.append((n, z, amp))
    return terms


def radial_overlap_arb(t1: list[tuple[int, arb, arb]], t2: list[tuple[int, arb, arb]]) -> arb:
    tot = arb(0)
    for n1, z1, a1 in t1:
        for n2, z2, a2 in t2:
            tot += a1 * a2 * sto_int_arb(n1 + n2, z1 + z2)
    return tot


def normalize_terms_arb(terms: list[tuple[int, arb, arb]]) -> list[tuple[int, arb, arb]]:
    nrm = radial_overlap_arb(terms, terms).sqrt()
    return [(n, z, a / nrm) for n, z, a in terms]


def orthogonalize_terms_arb(
    u_target: list[tuple[int, arb, arb]],
    u_ref: list[tuple[int, arb, arb]],
) -> list[tuple[int, arb, arb]]:
    """Exact Gram-Schmidt u_target <- normalize(u_target - <u_ref|u_target> u_ref)."""
    ov = radial_overlap_arb(u_ref, u_target)
    combined = list(u_target) + [(n, z, -ov * a) for n, z, a in u_ref]
    return normalize_terms_arb(combined)


def merge_density_pairs(terms: list[tuple[int, arb, arb]]) -> list[tuple[int, arb, arb]]:
    """Expand u(r)^2 into combined (p, alpha, coeff) triples with unique (p, alpha)."""
    bucket: dict[tuple[int, str], tuple[int, arb, arb]] = {}
    for i, (n1, z1, a1) in enumerate(terms):
        for j, (n2, z2, a2) in enumerate(terms):
            p = n1 + n2
            alpha = z1 + z2
            key = (p, alpha.str(40, radius=False))
            c = a1 * a2
            if key in bucket:
                p0, al0, c0 = bucket[key]
                bucket[key] = (p0, al0, c0 + c)
            else:
                bucket[key] = (p, alpha, c)
    return list(bucket.values())


def scale_density_pairs(pairs: list[tuple[int, arb, arb]], factor: arb) -> list[tuple[int, arb, arb]]:
    return [(p, alpha, factor * c) for p, alpha, c in pairs]


def build_ne_orbitals() -> dict:
    """Build exact rational multi-STO Ne (1s^2 2s^2 2p^6) radial orbitals in 80-dps arb."""
    s_basis = [
        (1, Fraction(19, 2)),
        (1, Fraction(15, 1)),
        (2, Fraction(5, 2)),
        (2, Fraction(9, 2)),
    ]
    p_basis = [
        (2, Fraction(17, 10)),
        (2, Fraction(33, 10)),
        (2, Fraction(6, 1)),
    ]
    c1s = [Fraction(56559, 59384), Fraction(2528, 60899), Fraction(-692, 94553), Fraction(847, 36672)]
    c2s = [Fraction(1159, 3434), Fraction(-2119, 41253), Fraction(-72257, 89924), Fraction(-18440, 65191)]
    c2p = [Fraction(43840, 94279), Fraction(21092, 41549), Fraction(12308, 97067)]

    u1s = normalize_terms_arb(build_sto_terms(s_basis, c1s))
    u2s = orthogonalize_terms_arb(build_sto_terms(s_basis, c2s), u1s)
    u2p = normalize_terms_arb(build_sto_terms(p_basis, c2p))

    d1s = merge_density_pairs(u1s)
    d2s = merge_density_pairs(u2s)
    d2p = merge_density_pairs(u2p)
    dH = (
        scale_density_pairs(d1s, arb(2))
        + scale_density_pairs(d2s, arb(2))
        + scale_density_pairs(d2p, arb(6))
    )
    return {
        "u1s": u1s,
        "u2s": u2s,
        "u2p": u2p,
        "d1s": d1s,
        "d2s": d2s,
        "d2p": d2p,
        "dH": dH,
        "Z": arb(Z_NE),
    }


def eval_terms_arb(terms: list[tuple[int, arb, arb]], r: arb) -> arb:
    tot = arb(0)
    for n, z, a in terms:
        tot += a * (r ** n) * (-(z * r)).exp()
    return tot


def eval_terms_acb(terms: list[tuple[int, acb, acb]], r: acb) -> acb:
    tot = acb(0)
    for n, z, a in terms:
        tot += a * (r ** n) * (-(z * r)).exp()
    return tot


def eval_abs_terms_arb(terms: list[tuple[int, arb, arb]], r: arb) -> arb:
    return abs(eval_terms_arb(terms, r))


def terms_to_acb(terms: list[tuple[int, arb, arb]]) -> list[tuple[int, acb, acb]]:
    return [(n, acb(z), acb(a)) for n, z, a in terms]


def r_J_from_pairs_arb(pairs: list[tuple[int, arb, arb]], r: arb) -> arb:
    """Exact closed-form r * J(r) for any radial density sum c r^p e^{-alpha r}."""
    tot = arb(0)
    for p, alpha, c in pairs:
        x = alpha * r
        poly = arb(0)
        fact_j = arb(1)
        xp = arb(1)
        for j in range(p):
            if j > 0:
                fact_j *= arb(j)
                xp *= x
            poly += (arb(p - j) / (arb(p) * fact_j)) * xp
        norm_c = c * arb(_fact(p)) / (alpha ** (p + 1))
        tot += norm_c * (arb(1) - (-x).exp() * poly)
    return tot


def r_J_from_pairs_acb(pairs: list[tuple[int, arb, arb]], r: acb) -> acb:
    """Exact closed-form r * J(r) in acb for rigorous acb.integral cell integration."""
    tot = acb(0)
    for p, alpha, c in pairs:
        ac = acb(alpha)
        x = ac * r
        poly = acb(0)
        fact_j = acb(1)
        xp = acb(1)
        for j in range(p):
            if j > 0:
                fact_j *= acb(j)
                xp *= x
            poly += (acb(p - j) / (acb(p) * fact_j)) * xp
        norm_c = acb(c) * acb(_fact(p)) / (ac ** (p + 1))
        tot += norm_c * (acb(1) - (-x).exp() * poly)
    return tot


def J_from_pairs_arb(pairs: list[tuple[int, arb, arb]], r: arb) -> arb:
    return r_J_from_pairs_arb(pairs, r) / r


def J_from_pairs_acb(pairs: list[tuple[int, arb, arb]], r: acb) -> acb:
    return r_J_from_pairs_acb(pairs, r) / r


def r_W_arb(ne: dict, r: arb) -> arb:
    """Exact r * W(r) = Z - r * V_H(r) >= 0 (strictly positive & decreasing for Ne!)."""
    return ne["Z"] - r_J_from_pairs_arb(ne["dH"], r)


def r_W_acb(ne: dict, r: acb) -> acb:
    return acb(ne["Z"]) - r_J_from_pairs_acb(ne["dH"], r)


def W_arb(ne: dict, r: arb) -> arb:
    return r_W_arb(ne, r) / r


def W_acb(ne: dict, r: acb) -> acb:
    return r_W_acb(ne, r) / r


def r_V2_arb(ne: dict, J00: arb, r: arb) -> arb:
    """Exact r * (2 J_2p(r) - J_00/2)."""
    return arb(2) * r_J_from_pairs_arb(ne["d2p"], r) - (J00 / arb(2)) * r


def r_V2_acb(ne: dict, J00: arb, r: acb) -> acb:
    return acb(2) * r_J_from_pairs_acb(ne["d2p"], r) - acb(J00 / arb(2)) * r


def exact_J_matrix_element_arb(
    u_a: list[tuple[int, arb, arb]],
    u_b: list[tuple[int, arb, arb]],
    d_pairs: list[tuple[int, arb, arb]],
) -> arb:
    """Exact closed-form <u_a | J_d | u_b> using elementary int_0^inf r^m e^{-beta r} dr!"""
    # For each density term (p, alpha, c):
    #   r J_d(r) = norm_c * [1 - e^{-alpha r} sum_{j=0}^{p-1} ((p-j)/(p j!)) alpha^j r^j]
    # Multiply by u_a(r) u_b(r) / r -> elementary Gamma integrals!
    tot = arb(0)
    for n1, z1, a1 in u_a:
        for n2, z2, a2 in u_b:
            ab = a1 * a2
            zz = z1 + z2
            m = n1 + n2 - 1  # power of r in u_a(r) u_b(r) / r
            for p, alpha, c in d_pairs:
                norm_c = c * arb(_fact(p)) / (alpha ** (p + 1))
                val = sto_int_arb(m, zz)
                fact_j = arb(1)
                aj = arb(1)
                for j in range(p):
                    if j > 0:
                        fact_j *= arb(j)
                        aj *= alpha
                    coeff_j = arb(p - j) / (arb(p) * fact_j)
                    val -= coeff_j * aj * sto_int_arb(m + j, zz + alpha)
                tot += ab * norm_c * val
    return tot


def exact_h1_matrix_element_arb(
    u_a: list[tuple[int, arb, arb]],
    u_b: list[tuple[int, arb, arb]],
    l: int,
    Z: arb,
) -> arb:
    """Exact <u_a | -1/2 d^2/dr^2 + l(l+1)/(2r^2) - Z/r | u_b>."""
    tot = arb(0)
    ll = arb(l * (l + 1)) / arb(2)
    for n1, z1, a1 in u_a:
        for n2, z2, a2 in u_b:
            zz = z1 + z2
            t_val = arb(0)
            for c1, p1 in [(arb(n1), n1 - 1), (-z1, n1)]:
                for c2, p2 in [(arb(n2), n2 - 1), (-z2, n2)]:
                    if p1 >= 0 and p2 >= 0:
                        t_val += q(1, 2) * c1 * c2 * sto_int_arb(p1 + p2, zz)
            if l > 0:
                t_val += ll * sto_int_arb(n1 + n2 - 2, zz)
            v_val = -Z * sto_int_arb(n1 + n2 - 1, zz)
            tot += a1 * a2 * (t_val + v_val)
    return tot


def exact_multipole_K_elem_arb(
    u_a: list[tuple[int, arb, arb]],
    u_b: list[tuple[int, arb, arb]],
    u_occ: list[tuple[int, arb, arb]],
    k: int,
) -> arb:
    """Exact R^k(a, occ; occ, b) = int int u_a(r) u_occ(r) (r_<^k/r_>^{k+1}) u_occ(s) u_b(s) dr ds."""
    # Symmetric: 2 * int_0^inf u_occ(r) u_b(r) r^{-k-1} [int_0^r u_a(s) u_occ(s) s^k ds] dr
    # Expand each product as sum of monomials r^p e^{-alpha r}!
    p1 = []
    for n1, z1, a1 in u_a:
        for n2, z2, a2 in u_occ:
            p1.append((n1 + n2 + k, z1 + z2, a1 * a2))
    p2 = []
    for n1, z1, a1 in u_occ:
        for n2, z2, a2 in u_b:
            p2.append((n1 + n2 - k - 1, z1 + z2, a1 * a2))

    # Wait: symmetric integral is I(p1, p2) + I(p2_swapped, p1_swapped)
    def half_int(inner_list, outer_list):
        s_tot = arb(0)
        for pi, zi, ci in inner_list:
            # int_0^r s^{pi} e^{-zi s} ds = (pi!/zi^{pi+1}) * [1 - e^{-zi r} sum_{j=0}^{pi} (zi r)^j / j!]
            norm_i = ci * arb(_fact(pi)) / (zi ** (pi + 1))
            for po, zo, co in outer_list:
                val = sto_int_arb(po, zo)
                fact_j = arb(1)
                zj = arb(1)
                for j in range(pi + 1):
                    if j > 0:
                        fact_j *= arb(j)
                        zj *= zi
                    val -= (zj / fact_j) * sto_int_arb(po + j, zo + zi)
                s_tot += norm_i * co * val
        return s_tot

    if u_a is u_b:
        return arb(2) * half_int(p1, p2)
    p1b = [(n1 + n2 + k, z1 + z2, a1 * a2) for n1, z1, a1 in u_b for n2, z2, a2 in u_occ]
    p2b = [(n1 + n2 - k - 1, z1 + z2, a1 * a2) for n1, z1, a1 in u_occ for n2, z2, a2 in u_a]
    return half_int(p1, p2) + half_int(p1b, p2b)


def compute_ne_integrals(ne: dict) -> dict:
    """Compute exact 80-dps arb norms, orthogonality, Fock energies, gap, J00, E_HF."""
    u1s, u2s, u2p = ne["u1s"], ne["u2s"], ne["u2p"]
    dH, d2p, Z = ne["dH"], ne["d2p"], ne["Z"]

    n1s = radial_overlap_arb(u1s, u1s)
    n2s = radial_overlap_arb(u2s, u2s)
    n2p = radial_overlap_arb(u2p, u2p)
    ov12 = radial_overlap_arb(u1s, u2s)

    h1s = exact_h1_matrix_element_arb(u1s, u1s, 0, Z)
    h2s = exact_h1_matrix_element_arb(u2s, u2s, 0, Z)
    h2p = exact_h1_matrix_element_arb(u2p, u2p, 1, Z)

    J1s_H = exact_J_matrix_element_arb(u1s, u1s, dH)
    J2s_H = exact_J_matrix_element_arb(u2s, u2s, dH)
    J2p_H = exact_J_matrix_element_arb(u2p, u2p, dH)
    J00 = exact_J_matrix_element_arb(u2p, u2p, d2p)

    # Exact closed-shell exchange expectation values:
    # <1s|K|1s> = R^0(1s,1s;1s,1s) + R^0(1s,2s;2s,1s) + R^1(1s,2p;2p,1s)
    K1s = (
        exact_multipole_K_elem_arb(u1s, u1s, u1s, 0)
        + exact_multipole_K_elem_arb(u1s, u1s, u2s, 0)
        + exact_multipole_K_elem_arb(u1s, u1s, u2p, 1)
    )
    K2s = (
        exact_multipole_K_elem_arb(u2s, u2s, u1s, 0)
        + exact_multipole_K_elem_arb(u2s, u2s, u2s, 0)
        + exact_multipole_K_elem_arb(u2s, u2s, u2p, 1)
    )
    K2p = (
        q(1, 3) * exact_multipole_K_elem_arb(u2p, u2p, u1s, 1)
        + q(1, 3) * exact_multipole_K_elem_arb(u2p, u2p, u2s, 1)
        + exact_multipole_K_elem_arb(u2p, u2p, u2p, 0)
        + q(2, 5) * exact_multipole_K_elem_arb(u2p, u2p, u2p, 2)
    )

    eps1s = h1s + J1s_H - K1s
    eps2s = h2s + J2s_H - K2s
    eps2p = h2p + J2p_H - K2p
    gap = -eps2p
    E_hf = (h1s + eps1s) + (h2s + eps2s) + arb(3) * (h2p + eps2p)

    # Exact radial Fock coupling <1s|f_HF|2s>
    h12 = exact_h1_matrix_element_arb(u1s, u2s, 0, Z)
    J12_H = exact_J_matrix_element_arb(u1s, u2s, dH)
    K12 = (
        exact_multipole_K_elem_arb(u1s, u2s, u1s, 0)
        + exact_multipole_K_elem_arb(u1s, u2s, u2s, 0)
        + exact_multipole_K_elem_arb(u1s, u2s, u2p, 1)
    )
    f12 = h12 + J12_H - K12

    return {
        "n1s": n1s, "n2s": n2s, "n2p": n2p, "ov12": ov12,
        "eps1s": eps1s, "eps2s": eps2s, "eps2p": eps2p,
        "gap": gap, "J00": J00, "E_hf": E_hf, "f12": f12,
    }


# ---------------------------------------------------------------------------
# Modified Riccati-Bessel functions s_l(z) = z i_l(z), e_l(z) = z k_l(z)
# for l = 0, 1, 2 (pure elementary functions, both arb and acb!)
# ---------------------------------------------------------------------------
def s_bessel_arb(l: int, z: arb) -> arb:
    if l == 0:
        return z.sinh()
    if l == 1:
        return z.cosh() - z.sinh() / z
    if l == 2:
        z2 = z * z
        return (arb(1) + arb(3) / z2) * z.sinh() - (arb(3) / z) * z.cosh()
    raise ValueError(f"Unsupported l={l}")


def e_bessel_arb(l: int, z: arb) -> arb:
    ez = (-z).exp()
    if l == 0:
        return ez
    if l == 1:
        return ez * (arb(1) + arb(1) / z)
    if l == 2:
        return ez * (arb(1) + arb(3) / z + arb(3) / (z * z))
    raise ValueError(f"Unsupported l={l}")


def s_bessel_acb(l: int, z: acb) -> acb:
    if l == 0:
        return z.sinh()
    if l == 1:
        if abs(z).upper() < q(1, 100):
            z2 = z * z
            return (z2 / acb(3)) * (acb(1) + z2 / acb(10) + z2 * z2 / acb(280))
        return z.cosh() - z.sinh() / z
    if l == 2:
        if abs(z).upper() < q(1, 100):
            z2 = z * z
            return (z2 * z / acb(15)) * (acb(1) + z2 / acb(14) + z2 * z2 / acb(504))
        z2 = z * z
        return (acb(1) + acb(3) / z2) * z.sinh() - (acb(3) / z) * z.cosh()
    raise ValueError(f"Unsupported l={l}")


def e_bessel_acb(l: int, z: acb) -> acb:
    ez = (-z).exp()
    if l == 0:
        return ez
    if l == 1:
        return ez * (acb(1) + acb(1) / z)
    if l == 2:
        return ez * (acb(1) + acb(3) / z + acb(3) / (z * z))
    raise ValueError(f"Unsupported l={l}")


def _exact_tri_int_arb(
    outer_terms: list[tuple[int, arb, arb]],
    inner_terms: list[tuple[int, arb, arb]],
) -> arb:
    """EXACT closed-form int_0^inf [sum c_o r^{p_o} e^{-a_o r}] * [int_0^r sum c_i s^{p_i} e^{-a_i s} ds] dr.
    Requires all p_o >= 0, p_i >= 0, a_o > 0, a_i > 0, and a_o + a_i > 0!
    """
    tot = arb(0)
    for pi, ai, ci in inner_terms:
        norm_i = ci * arb(_fact(pi)) / (ai ** (pi + 1))
        for po, ao, co in outer_terms:
            val = sto_int_arb(po, ao)
            fact_j = arb(1)
            aj = arb(1)
            for j in range(pi + 1):
                if j > 0:
                    fact_j *= arb(j)
                    aj *= ai
                val -= (aj / fact_j) * sto_int_arb(po + j, ao + ai)
            tot += norm_i * co * val
    return tot


def build_exact_w_func_terms_arb(
    l: int,
    c_kin: arb,
    k: arb,
    u_terms: list[tuple[int, arb, arb]],
) -> tuple[arb, list[tuple[int, arb, arb]], list[tuple[int, arb, arb]]]:
    """Build exact closed-form representation of w(r) = (G_l u)(r) for l = 0 or l = 1!
    Every term is purely elementary:
      w(r) = pref * [ e_l(k r) * C_const + sum_j coeff_j * r^{p_j} * e^{-z_j r} ]
    Returns (pref, e_l_const_pairs, poly_exp_terms) where:
      - e_l_const_pairs: list of (const, ) multiplied by e_l(k r) (actually just C_const!)
      - poly_exp_terms: list of (p, z, c) representing sum c * r^p * e^{-z r}
    Derivation:
      For l=0:
        w(r) = pref * [ e^{-kr} * (C_s - sum_{p,a,c} c_j r^p e^{-(z+k)r})
                       + sinh(kr) * (sum_{p,a,c} c_j r^p e^{-(z+k)r}) ]
      Wait: even simpler! The e^{kr} * e^{-(z+k)r} = e^{-zr} AND e^{-kr} * e^{-(z+k)r} = e^{-(z+2k)r}!
      Wait: even cleaner, keep C_s * e_l(kr) + sum c * r^p * e^{-z r} + sum d * r^p * e^{-(z+2k) r}!
      Let's verify for l=0:
        int_0^r u(y) sinh(ky) dy = C_s + (1/2) sum_u [ -I_dec(r) + I_grow(r) ]
      where:
        int_0^r y^n e^{-(z+k)y} dy = norm - e^{-(z+k)r} P_d(r)
        int_0^r y^n e^{-(z-k)y} dy = norm - e^{-(z-k)r} P_g(r)   (if z != k; true for ALL Ne STOs since min z = 1.7 > k ~ 0.99!)
      And:
        int_r^inf y^n e^{-(z+k)y} dy = e^{-(z+k)r} P_d(r)
      Substitute into e^{-kr} * int_0^r + (e^{kr}-e^{-kr})/2 * int_r^inf:
        ALL growing e^{+kr} CANCEL EXACTLY! Only e^{-kr} (from C_s) and e^{-zr} (from P_d, P_g) remain!
    """
    pref = arb(2) / (c_kin * k)
    C_const = arb(0)
    poly_terms: list[tuple[int, arb, arb]] = []

    def int_0_inf_poly(n: int, alpha: arb) -> arb:
        return arb(_fact(n)) / (alpha ** (n + 1))

    def tail_poly_coeffs(n: int, alpha: arb) -> list[tuple[int, arb]]:
        """Coefficients (j, c_j) such that int_r^inf y^n e^{-alpha y} dy = e^{-alpha r} sum c_j r^j."""
        fn = arb(_fact(n))
        return [(j, fn / (arb(_fact(j)) * (alpha ** (n - j + 1)))) for j in range(n + 1)]

    if l == 0:
        # w(r)/pref = e^{-kr} int_0^r u(y) (e^{ky}-e^{-ky})/2 dy + (e^{kr}-e^{-kr})/2 int_r^inf u(y) e^{-ky} dy
        # Expand:
        #   = C_s * e^{-kr}
        #     + e^{-kr} * [-(1/2) * (-e^{-(z-k)r} P_g(r)) + (1/2) * (-e^{-(z+k)r} P_d(r))]
        #     + (e^{kr}-e^{-kr})/2 * e^{-(z+k)r} P_d(r)
        # Notice the -(1/2) e^{-(z+2k)r} P_d cancels +(1/2) ... Wait, check signs carefully!
        #   int_0^r y^n e^{-(z-k)y} dy = norm_g - e^{-(z-k)r} P_g(r)   [coeff +1/2]
        #   int_0^r y^n e^{-(z+k)y} dy = norm_d - e^{-(z+k)r} P_d(r)   [coeff -1/2]
        #   -> C_s = sum a * (norm_g - norm_d) / 2
        #   -> e^{-kr} * [-(1/2) e^{-(z-k)r} P_g(r) + (1/2) e^{-(z+k)r} P_d(r)]
        #            = -(1/2) e^{-zr} P_g(r) + (1/2) e^{-(z+2k)r} P_d(r)
        #   -> +(1/2)(e^{kr} - e^{-kr}) e^{-(z+k)r} P_d(r)
        #            = +(1/2) e^{-zr} P_d(r) - (1/2) e^{-(z+2k)r} P_d(r)
        #   -> e^{-(z+2k)r} P_d(r) CANCELS IDENTICALLY!!
        #   RESULT:
        #     w(r)/pref = C_s * e^{-kr} + (1/2) sum a * e^{-zr} * [P_d(r) - P_g(r)] !!
        #   OH HOW GORGEOUS!! Check at r=0: w(0)=0 => C_s + (1/2) sum a*(norm_d - norm_g) = 0 IDENTICALLY!
        for n, z, a in u_terms:
            ad = z + k
            ag = z - k
            assert ag.lower() > arb(0), f"Need z > k, got z={z}, k={k}"
            C_const += q(1, 2) * a * (int_0_inf_poly(n, ag) - int_0_inf_poly(n, ad))
            for j, cd in tail_poly_coeffs(n, ad):
                poly_terms.append((j, z, q(1, 2) * a * cd))
            for j, cg in tail_poly_coeffs(n, ag):
                poly_terms.append((j, z, -q(1, 2) * a * cg))
        # Combine C_const * e^{-kr} as a single term (0, k, C_const)!
        return pref, [(0, k, C_const)], poly_terms

    if l == 1:
        # Same miracle for l = 1!
        # e_1(kr) = (1 + 1/(kr)) e^{-kr}
        # s_1(kr) = (1 - 1/(kr)) e^{kr}/2 + (1 + 1/(kr)) e^{-kr}/2
        # All e^{-(z+2k)r} cancel identically!
        #   w(r)/pref = C_s * (1 + 1/(kr)) e^{-kr}
        #             + (1/2) (1 - 1/(kr)) e^{-zr} * P_d_eff(r)
        #             - (1/2) (1 + 1/(kr)) e^{-zr} * P_g_eff(r)
        # where:
        #   P_d_eff(r) comes from u(y) * (1 + 1/(ky)) e^{-(z+k)y}
        #   P_g_eff(r) comes from u(y) * (1 - 1/(ky)) e^{-(z-k)y}
        const_terms = []
        # Expand u * (1 + 1/(ky)) and u * (1 - 1/(ky))
        for n, z, a in u_terms:
            ad = z + k
            ag = z - k
            assert ag.lower() > arb(0), f"Need z > k, got z={z}, k={k}"
            for nn, mult_d, mult_g in [(n, arb(1), arb(1)), (n - 1, arb(1) / k, -arb(1) / k)]:
                C_const += q(1, 2) * a * (
                    mult_g * int_0_inf_poly(nn, ag) + mult_d * int_0_inf_poly(nn, ad)
                )
                for j, cd in tail_poly_coeffs(nn, ad):
                    poly_terms.append((j, z, q(1, 2) * a * mult_d * cd))
                    poly_terms.append((j - 1, z, -q(1, 2) * a * mult_d * cd / k))
                for j, cg in tail_poly_coeffs(nn, ag):
                    # from e_1 * (-e^{-(z-k)r} P_g) [coeff -(1/2)(1+1/(kr))]
                    poly_terms.append((j, z, -q(1, 2) * a * mult_g * cg))
                    poly_terms.append((j - 1, z, -q(1, 2) * a * mult_g * cg / k))
        # WAIT: the exact e^{-(z+2k)r} cancellation gives:
        #   w(r)/pref = C_const*(1+1/(kr))*e^{-kr} + (1/2)*(1-1/(kr))*e^{-zr}*P_d(r) - (1/2)*(1+1/(kr))*e^{-zr}*P_g(r)
        # where P_d comes from u(y)*(1+1/(ky)) and P_g from u(y)*(1-1/(ky))!
        # Double-checked against r->0: P_d(0)=norm_d, P_g(0)=norm_g, so coeff of 1/(kr) is:
        #   C_const - (1/2)*norm_d - (1/2)*norm_g = 0 identically!
        const_terms.append((0, k, C_const))
        const_terms.append((-1, k, C_const / k))
        return pref, const_terms, poly_terms

    raise ValueError(f"Unsupported l={l}")


def eval_w_exact_arb(w_rep, r: arb) -> arb:
    pref, c_terms, p_terms = w_rep
    tot = arb(0)
    for p, z, c in c_terms:
        tot += c * (r ** p) * (-(z * r)).exp()
    for p, z, c in p_terms:
        tot += c * (r ** p) * (-(z * r)).exp()
    return pref * tot


def eval_w_exact_acb(w_rep, r: acb) -> acb:
    pref, c_terms, p_terms = w_rep
    pr = acb(pref)
    tot = acb(0)
    for p, z, c in c_terms:
        tot += acb(c) * (r ** p) * (-(acb(z) * r)).exp()
    for p, z, c in p_terms:
        tot += acb(c) * (r ** p) * (-(acb(z) * r)).exp()
    return pr * tot


def exact_G_l_mat_elem_arb(
    l: int,
    c_kin: arb,
    k: arb,
    u_a: list[tuple[int, arb, arb]],
    u_b: list[tuple[int, arb, arb]],
) -> arb:
    """EXACT 80-digit closed-form <u_a | G_l | u_b> for l = 0 and l = 1 (ZERO quadrature error!).
    Uses:
      l=0: s_0(kr) = (e^{kr} - e^{-kr})/2, e_0(kr) = e^{-kr}
      l=1: s_1(kr) = (1 - 1/(kr)) e^{kr}/2 + (1 + 1/(kr)) e^{-kr}/2, e_1(kr) = (1 + 1/(kr)) e^{-kr}
    Note: uses exact symmetric formula int_0^inf u_a(x) e_l(kx) int_0^x u_b(y) s_l(ky) dy dx + (a <-> b).
    For the growing e^{ky} term inside int_0^x, we apply integration by parts / flip order:
      int_0^inf f(x) e^{-a x} [int_0^x g(y) e^{b y} dy] dx = int_0^inf g(y) e^{b y} [int_y^inf f(x) e^{-a x} dx] dy
    which ONLY contains decaying exponentials e^{-(a - b) y} (a = z_a + k > k = b, so a - b = z_a > 0 ALWAYS!).
    """
    pref = arb(2) / (c_kin * k)
    if l == 0:
        # e_0(kx) = e^{-kx}, s_0(ky) = (e^{ky} - e^{-ky}) / 2
        def half_l0(ua, ub):
            # Term 1 (decaying -e^{-ky}): -(1/2) int_0^inf ua(x) e^{-(z_a+k)x} int_0^x ub(y) e^{-(z_b+k)y} dy dx
            out1 = [(n, z + k, -q(1, 2) * a) for n, z, a in ua]
            in1 = [(n, z + k, a) for n, z, a in ub]
            t1 = _exact_tri_int_arb(out1, in1)
            # Term 2 (growing +e^{ky}): swap order!
            # +(1/2) int_0^inf ub(y) e^{ky} [int_y^inf ua(x) e^{-(z_a+k)x} dx] dy
            # int_y^inf x^{na} e^{-Aa x} dx = e^{-Aa y} sum_{j=0}^{na} (na!/(j! Aa^{na-j+1})) y^j
            # Multiply by ub(y) e^{ky} -> decaying exponent (zb + za) > 0!
            t2 = arb(0)
            for na, za, aa in ua:
                Aa = za + k
                fact_na = arb(_fact(na))
                for nb, zb, ab in ub:
                    for j in range(na + 1):
                        coeff_j = fact_na / (arb(_fact(j)) * (Aa ** (na - j + 1)))
                        t2 += q(1, 2) * aa * ab * coeff_j * sto_int_arb(nb + j, zb + za)
            return t1 + t2

        if u_a is u_b:
            return pref * arb(2) * half_l0(u_a, u_b)
        return pref * (half_l0(u_a, u_b) + half_l0(u_b, u_a))

    if l == 1:
        # e_1(kx) = (1 + 1/(kx)) e^{-kx}
        # s_1(ky) = (1 - 1/(ky)) e^{ky}/2 + (1 + 1/(ky)) e^{-ky}/2
        def expand_e1(u):
            res = []
            for n, z, a in u:
                res.append((n, z + k, a))
                res.append((n - 1, z + k, a / k))
            return res

        def expand_s1_dec(u):
            res = []
            for n, z, a in u:
                res.append((n, z + k, q(1, 2) * a))
                res.append((n - 1, z + k, q(1, 2) * a / k))
            return res

        def expand_s1_grow(u):
            res = []
            for n, z, a in u:
                res.append((n, z, q(1, 2) * a))
                res.append((n - 1, z, -q(1, 2) * a / k))
            return res

        def half_l1(ua, ub):
            out1 = expand_e1(ua)
            in1 = expand_s1_dec(ub)
            t1 = _exact_tri_int_arb(out1, in1)
            # Growing term: swap order so int_y^inf e1(kx) ua(x) dx cancels e^{ky}!
            t2 = arb(0)
            out_e = expand_e1(ua)
            in_g = expand_s1_grow(ub)
            for na, Aa, aa in out_e:
                # Aa = za + k; e^{ky} cancels -k leaving (zb_only + za) > 0!
                za_only = Aa - k
                fact_na = arb(_fact(na))
                for nb, zb_only, ab in in_g:
                    for j in range(na + 1):
                        coeff_j = fact_na / (arb(_fact(j)) * (Aa ** (na - j + 1)))
                        t2 += aa * ab * coeff_j * sto_int_arb(nb + j, zb_only + za_only)
            return t1 + t2

        if u_a is u_b:
            return pref * arb(2) * half_l1(u_a, u_b)
        return pref * (half_l1(u_a, u_b) + half_l1(u_b, u_a))

    raise ValueError(f"Unsupported l={l}")


def G_l_diag_ub(l: int, c_kin: arb, k: arb, a: arb, b: arb) -> arb:
    """Exact upper bound on max_{x, y in [a, b]} G_l(x, y) where G_l = (c_kin T_l + s_0)^{-1}.
    Since s_l(z) is strictly increasing and e_l(z) is strictly decreasing for z > 0:
      G_l(x, y) = (2 / (c_kin * k)) * s_l(k r_<) * e_l(k r_>)
                <= (2 / (c_kin * k)) * s_l(k b) * e_l(k a)   for x, y in [a, b]!
    (Wait: even tighter! On the diagonal x = y, s_l(z) e_l(z) is strictly increasing in z
     for l=0,1,2, so max_{x,y in [a,b]} G_l(x,y) is attained at x = y = b!
     Using s_l(kb) e_l(kb) for G_l(x,y) when x<=y: since e_l(y) <= e_l(x),
     s_l(kx) e_l(ky) <= s_l(kx) e_l(kx) <= s_l(kb) e_l(kb)!)
    """
    pref = arb(2) / (c_kin * k)
    return (pref * s_bessel_arb(l, k * b) * e_bessel_arb(l, k * b)).upper()


def apply_G_l_to_vec_arb(
    l: int,
    c_kin: arb,
    k: arb,
    u_terms: list[tuple[int, arb, arb]],
    r_grid: list[arb],
    tol: arb,
) -> list[arb]:
    """Compute w(r) = (G_l u)(r) accurately at grid points r_grid via acb.integral."""
    # For smooth multi-STO u(r), integrate on [0, r_grid[-1]] with prefix/suffix sums!
    # Not used in inner loop; we use exact precomputed cell integrals in WW module.
    raise NotImplementedError


def apply_G_l_to_sto_acb_func(
    l: int,
    c_kin: arb,
    k: arb,
    u_terms: list[tuple[int, arb, arb]],
):
    """Return a function w(r_arb) that evaluates exact (G_l u)(r) in 80-dps arb."""
    pref = arb(2) / (c_kin * k)
    u_acb = terms_to_acb(u_terms)
    tol = q(1, 10**10)
    # Tail bound for int_R^inf e_l(k s) |u(s)| ds where R = 16
    R_inf = arb(16)

    def eval_w(r: arb) -> arb:
        sr = s_bessel_arb(l, k * r)
        er = e_bessel_arb(l, k * r)
        in_val = acb.integral(
            lambda x, _: s_bessel_acb(l, acb(k) * x) * eval_terms_acb(u_acb, x),
            arb(0), r, rel_tol=tol,
        ).real
        out_val = acb.integral(
            lambda x, _: e_bessel_acb(l, acb(k) * x) * eval_terms_acb(u_acb, x),
            r, R_inf, rel_tol=tol,
        ).real
        # Tiny exponential tail bound on [R_inf, inf):
        tail = arb(0)
        e_R = e_bessel_arb(l, k * R_inf)
        for n, z, a in u_terms:
            tail += abs(a) * e_R * (R_inf ** n) * (-(z * R_inf)).exp() / z
        return pref * (er * in_val + sr * arb_interval(out_val - tail, out_val + tail))

    return eval_w


def main():
    ne = build_ne_orbitals()
    ints = compute_ne_integrals(ne)
    print("=== R87-L1: EXACT RATIONAL MULTI-STO NEUTRAL Ne (Z=10) (80-DPS ARB) ===")
    for key in ["n1s", "n2s", "n2p", "ov12", "eps1s", "eps2s", "eps2p", "gap", "J00", "E_hf", "f12"]:
        print(f"  {key:6s} = {ints[key].str(16)}")
    print(f"  W(0.1) = {W_arb(ne, q(1, 10)).str(12)}")
    print(f"  W(1.0) = {W_arb(ne, arb(1)).str(12)}")
    print(f"  W(4.0) = {W_arb(ne, arb(4)).str(12)}")
    print(f"  J2p(0) = {J_from_pairs_arb(ne['d2p'], q(1, 1000)).str(12)}")
    # Check Riccati-Bessel Wronskian sanity at z = 1/2
    for l in [0, 1, 2]:
        z = q(1, 2)
        dz = q(1, 10**12)
        sl = s_bessel_arb(l, z)
        el = e_bessel_arb(l, z)
        dsl = (s_bessel_arb(l, z + dz) - s_bessel_arb(l, z - dz)) / (arb(2) * dz)
        del_ = (e_bessel_arb(l, z + dz) - e_bessel_arb(l, z - dz)) / (arb(2) * dz)
        wr = sl * del_ - dsl * el
        print(f"  Wronskian(l={l}, z=0.5) = {wr.str(12)} (exact = -1)")


if __name__ == "__main__":
    main()
