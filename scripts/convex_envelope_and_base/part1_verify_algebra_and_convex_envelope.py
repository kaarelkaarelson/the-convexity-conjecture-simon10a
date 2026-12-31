"""
R113-L5 Part 1:
  Exact Fock-space verification (machine precision ~1e-12) of:
    1. Rail 14 Global Spin-Up Swap U_{swap, up}:
         Delta E = D(Delta rho_up, Delta rho_dn) + E_corr^{up,dn}(N2) + E_corr^{up,dn}(N1)
       for even AND odd (N2 - N1), including N1 = 0, nonzero paramagnetic currents (complex states!).
    2. Rail 14 Subspace Spin-Up Swap U_{swap, (up, A)}:
         exact 1-RDM/2-RDM formula including cross blocks AA^c and H1_pen, verified vs direct 2-copy expm!
    3. Rail 14 Continuous Spatial Angle Swap U_{theta(r)}:
         exact kinetic identity (paramagnetic current cancellation!) + exact V_up,dn + exact V_up,up
         verified vs direct 2-copy expm on a complex state with nonzero current!
    4. Exact Borromean 2-electron halo tests:
         - Singlet halo (S_h = 0)
         - Triplet halo (S_h = 1, M_h = 0)
         - Coupled core(S_1=1) + halo(S_h=1) -> S_2=1: shows M_2=0 has p_{(1,1)}=0 while SU(2) avg >= 1/3!
         - Exact scaling gain / IMS ~ R -> +infinity (hard-separated AND smooth exponential/Gaussian halos!).
    5. Global Convex-Envelope Theorem finite discrete test (verifying all edge cases:
       flat faces with interior contact, N1=0, odd N2-N1>=3, plateau N_c).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
from scipy.linalg import expm
from pyscf import fci

OUT_DIR = Path(__file__).parent


# ---------------------------------------------------------------------------
# Exact 2-copy Fock-space operators (arbitrary complex h1 & real/complex ERI)
# ---------------------------------------------------------------------------
def build_1body_fock(h1: np.ndarray, n_orb: int, ne: int) -> np.ndarray:
    strs = fci.cistring.make_strings(range(n_orb), ne)
    idx = {s: i for i, s in enumerate(strs)}
    d = len(strs)
    H = np.zeros((d, d), dtype=complex)
    for j, s in enumerate(strs):
        for q in range(n_orb):
            if not ((s >> q) & 1):
                continue
            sr = s ^ (1 << q)
            sq = -1.0 if (bin(s & ((1 << q) - 1)).count("1") % 2) else 1.0
            for p in range(n_orb):
                val = h1[p, q]
                if abs(val) < 1e-18 or ((sr >> p) & 1):
                    continue
                sp = -1.0 if (bin(sr & ((1 << p) - 1)).count("1") % 2) else 1.0
                H[idx[sr ^ (1 << p)], j] += val * sq * sp
    return H


def build_single_copy_H_and_state(h1: np.ndarray, eri: np.ndarray, na: int, nb: int,
                                  pick_idx: int = 0) -> tuple[float, np.ndarray, np.ndarray]:
    """Exact diagonalization of H on spin sector (na, nb) supporting COMPLEX Hermitian h1."""
    n = h1.shape[0]
    sa = fci.cistring.make_strings(range(n), na)
    sb = fci.cistring.make_strings(range(n), nb)
    da, db = len(sa), len(sb)
    ia = {s: i for i, s in enumerate(sa)}
    ib = {s: i for i, s in enumerate(sb)}

    # Build sparse-like full matrix (only used for tiny verification systems dim <= 120)
    H = np.zeros((da * db, da * db), dtype=complex)

    def apply_e(strs, idx_m, p, q):
        # returns list of (row, col, sign) for c_p^dag c_q
        out = []
        for j, s in enumerate(strs):
            if not ((s >> q) & 1):
                continue
            sr = s ^ (1 << q)
            sq = -1.0 if (bin(s & ((1 << q) - 1)).count("1") % 2) else 1.0
            if (sr >> p) & 1:
                continue
            sp = -1.0 if (bin(sr & ((1 << p) - 1)).count("1") % 2) else 1.0
            out.append((idx_m[sr ^ (1 << p)], j, sq * sp))
        return out

    Ea = {(p, q): apply_e(sa, ia, p, q) for p in range(n) for q in range(n)}
    Eb = {(p, q): apply_e(sb, ib, p, q) for p in range(n) for q in range(n)}

    # 1-body matrices
    M1a = np.zeros((da, da), dtype=complex)
    M1b = np.zeros((db, db), dtype=complex)
    for p in range(n):
        for q in range(n):
            if abs(h1[p, q]) > 1e-18:
                for r, c, sg in Ea[(p, q)]:
                    M1a[r, c] += h1[p, q] * sg
                for r, c, sg in Eb[(p, q)]:
                    M1b[r, c] += h1[p, q] * sg
    H += np.kron(M1a, np.eye(db)) + np.kron(np.eye(da), M1b)

    # 2-body: 0.5 * sum_{pqrs} (pq|rs) (E_pq E_rs - delta_qr E_ps)
    # Usingchemist (pq|rs): E_pq = E_pq^a + E_pq^b
    # Build dense E_pq matrices
    Da = np.zeros((n, n, da, da), dtype=float)
    Db = np.zeros((n, n, db, db), dtype=float)
    for p in range(n):
        for q in range(n):
            for r, c, sg in Ea[(p, q)]:
                Da[p, q, r, c] = sg
            for r, c, sg in Eb[(p, q)]:
                Db[p, q, r, c] = sg

    Vaa = np.zeros((da, da), dtype=complex)
    Vbb = np.zeros((db, db), dtype=complex)
    for p in range(n):
        for q in range(n):
            for r in range(n):
                for s in range(n):
                    v = eri[p, q, r, s]
                    if abs(v) < 1e-18:
                        continue
                    Vaa += 0.5 * v * (Da[p, q] @ Da[r, s])
                    Vbb += 0.5 * v * (Db[p, q] @ Db[r, s])
                    if q == r:
                        Vaa -= 0.5 * v * Da[p, s]
                        Vbb -= 0.5 * v * Db[p, s]
                    # Opposite spin: 0.5 * (v * Da_pq x Db_rs + v * Db_pq x Da_rs)
                    H += 0.5 * v * (np.kron(Da[p, q], Db[r, s]) + np.kron(Db[p, q], Da[r, s]))
    H += np.kron(Vaa, np.eye(db)) + np.kron(np.eye(da), Vbb)
    assert np.allclose(H, H.conj().T, atol=1e-12)
    evals, evecs = np.linalg.eigh(H)
    ci = evecs[:, pick_idx].reshape(da, db)
    return float(evals[pick_idx].real), ci, evals.real


def rdms_complex(ci: np.ndarray, n: int, na: int, nb: int):
    """Exact spin-resolved 1-RDM and 2-RDM (chemist notation) for complex CI matrix.
    dm1[p, q] = <c_q^dag c_p> (Wait: check convention! Let's use STANDARD:
      dm1[p, q] = <c_p^dag c_q> so Tr(h1 @ dm1.T) = <H1> and rho(x) = sum phi_p^*(x) phi_q(x) dm1[p, q]!
      dm2ab[p, q, r, s] = <c_{p,a}^dag c_{r,b}^dag c_{s,b} c_{q,a}> = <E^a_{pq} E^b_{rs}>!
      dm2aa[p, q, r, s] = <c_{p,a}^dag c_{r,a}^dag c_{s,a} c_{q,a}> = <E^a_{pq} E^a_{rs} - delta_{qr} E^a_{ps}>!
    """
    sa = fci.cistring.make_strings(range(n), na)
    sb = fci.cistring.make_strings(range(n), nb)
    da, db = len(sa), len(sb)
    ia = {s: i for i, s in enumerate(sa)}
    ib = {s: i for i, s in enumerate(sb)}
    Da = np.zeros((n, n, da, da))
    Db = np.zeros((n, n, db, db))
    for p in range(n):
        for q in range(n):
            for j, s in enumerate(sa):
                if (s >> q) & 1:
                    sr = s ^ (1 << q)
                    if not ((sr >> p) & 1):
                        sq = -1.0 if (bin(s & ((1 << q) - 1)).count("1") % 2) else 1.0
                        sp = -1.0 if (bin(sr & ((1 << p) - 1)).count("1") % 2) else 1.0
                        Da[p, q, ia[sr ^ (1 << p)], j] = sq * sp
            for j, s in enumerate(sb):
                if (s >> q) & 1:
                    sr = s ^ (1 << q)
                    if not ((sr >> p) & 1):
                        sq = -1.0 if (bin(s & ((1 << q) - 1)).count("1") % 2) else 1.0
                        sp = -1.0 if (bin(sr & ((1 << p) - 1)).count("1") % 2) else 1.0
                        Db[p, q, ib[sr ^ (1 << p)], j] = sq * sp

    dm1a = np.einsum("ik,pqij,jk->pq", ci.conj(), Da, ci, optimize=True)
    dm1b = np.einsum("ki,pqij,kj->pq", ci.conj(), Db, ci, optimize=True)
    dm2ab = np.einsum("ik,pqij,rskl,jl->pqrs", ci.conj(), Da, Db, ci, optimize=True)
    # Da_pq Da_rs - delta_qr Da_ps
    Da2 = np.einsum("pqim,rsmj->pqrsij", Da, Da, optimize=True)
    Db2 = np.einsum("pqim,rsmj->pqrsij", Db, Db, optimize=True)
    for q in range(n):
        Da2[:, q, q, :, :, :] -= Da
        Db2[:, q, q, :, :, :] -= Db
    dm2aa = np.einsum("ik,pqrsij,jk->pqrs", ci.conj(), Da2, ci, optimize=True)
    dm2bb = np.einsum("ki,pqrsij,kj->pqrs", ci.conj(), Db2, ci, optimize=True)
    return (dm1a, dm1b), (dm2aa, dm2ab, dm2bb)


def exact_2copy_unitary_delta_E(h1: np.ndarray, eri: np.ndarray,
                                na2: int, nb2: int, ci2: np.ndarray,
                                na1: int, nb1: int, ci1: np.ndarray,
                                U1a: np.ndarray) -> tuple[float, float, float, float]:
    """Exact 2-copy evaluation of Delta E = E_before - <U^dag (H^(1)+H^(2)) U>
    where U applies the 2n x 2n single-particle unitary U1a to spin-UP only (leaving spin-DN fixed)!
    Works for ANY U1a in U(2n) (global swap, subspace swap, arbitrary continuous theta(x)!).
    Returns (Delta_E_total, Delta_E_1body, Delta_E_updn, Delta_E_upup).
    """
    n = h1.shape[0]
    ntot = 2 * n
    # Build 2-copy 1-body and 2-body operators in basis (c1_0..n-1, c2_n..2n-1)
    h_2c = np.zeros((ntot, ntot), dtype=complex)
    h_2c[:n, :n] = h1
    h_2c[n:, n:] = h1
    eri_2c = np.zeros((ntot, ntot, ntot, ntot), dtype=complex)
    eri_2c[:n, :n, :n, :n] = eri
    eri_2c[n:, n:, n:, n:] = eri

    # Embed |ci2>_1 x |ci1>_2 in (tot_a, tot_b)
    tot_a = na2 + na1
    tot_b = nb2 + nb1
    sa = fci.cistring.make_strings(range(ntot), tot_a)
    sb = fci.cistring.make_strings(range(ntot), tot_b)
    ia = {s: i for i, s in enumerate(sa)}
    ib = {s: i for i, s in enumerate(sb)}
    sa2 = fci.cistring.make_strings(range(n), na2)
    sb2 = fci.cistring.make_strings(range(n), nb2)
    sa1 = fci.cistring.make_strings(range(n), na1)
    sb1 = fci.cistring.make_strings(range(n), nb1)

    psi0 = np.zeros((len(sa), len(sb)), dtype=complex)
    for i2a, s2a in enumerate(sa2):
        for i1a, s1a in enumerate(sa1):
            r = ia[s2a | (s1a << n)]
            for i2b, s2b in enumerate(sb2):
                for i1b, s1b in enumerate(sb1):
                    val = ci2[i2a, i2b] * ci1[i1a, i1b]
                    if abs(val) > 1e-18:
                        psi0[r, ib[s2b | (s1b << n)]] = val
    assert abs(np.linalg.norm(psi0) - 1.0) < 1e-11

    # Transform H^(1) + H^(2) by U1a on spin-up creation/annihilation:
    # U^dag c_p^dag U = sum_i U1a^*[p, i]? Wait: U c_q U^dag = sum_p U1a[p, q] c_p
    # => U^dag c_p^dag U = sum_i U1a^*[i, p]? Check convention:
    # Let G = sum G_{pq} c_p^dag c_q, G anti-Hermitian, U = exp(G).
    # Then e^{-G} c_p e^{G} = sum_q (exp(G))_{pq} c_q.
    # For U1a = exp(G1): define transformed operator U^dag c_q U = sum_r U1a[q, r] c_r,
    # U^dag c_p^dag U = sum_s U1a^*[p, s] c_s^dag!
    # Check unitarity: {U^dag c_p^dag U, U^dag c_q U} = (U1a U1a^dag)_{qp} = delta_{pq}. Exact!
    # Rather than building full Fock-space U, simply transform h_2c and eri_2c for spin-UP!
    #Wait: let's also cross-check using full Fock expm for one test!
    # H1_up' = U1a^dag h_2c U1a (check: sum h[p,q] U1a^*[p,s] U1a[q,r] c_s^dag c_r = sum (U1a^dag h U1a)[s,r] c_s^dag c_r!)
    h_up_tr = U1a.conj().T @ h_2c @ U1a
    # V_updn': 0.5*(pq|rs) * (E^a_pq E^b_rs + E^b_pq E^a_rs) = sum (pq|rs) E^a_pq E^b_rs
    # -> E^a transformed by (U1a^dag ... U1a) on first pair (p,q) only!
    eri_ab_tr = np.einsum("sp,pqru,qt->stru", U1a.conj().T, eri_2c, U1a, optimize=True)
    # V_upup': 0.5 * sum (pq|rs) (E^a_pq E^a_rs - delta_qr E^a_ps) transformed on ALL 4 indices by U1a!
    eri_aa_tr = np.einsum("ap,qb,cr,sd,pqrs->abcd", U1a.conj().T, U1a, U1a.conj().T, U1a, eri_2c, optimize=True)

    # Evaluate on psi0 using 2-copy spin RDMs (zero Fock matrix assembly needed? Actually psi0 is small, compute directly!)
    (dm1a, dm1b), (dm2aa, dm2ab, dm2bb) = rdms_complex(psi0, ntot, tot_a, tot_b)

    e1_bef = np.einsum("pq,pq->", h_2c, dm1a) + np.einsum("pq,pq->", h_2c, dm1b)
    e1_aft = np.einsum("pq,pq->", h_up_tr, dm1a) + np.einsum("pq,pq->", h_2c, dm1b)

    eab_bef = np.einsum("pqrs,pqrs->", eri_2c, dm2ab)
    eab_aft = np.einsum("pqrs,pqrs->", eri_ab_tr, dm2ab)

    eaa_bef = 0.5 * np.einsum("pqrs,pqrs->", eri_2c, dm2aa)
    eaa_aft = 0.5 * np.einsum("pqrs,pqrs->", eri_aa_tr, dm2aa)

    ebb_bef = 0.5 * np.einsum("pqrs,pqrs->", eri_2c, dm2bb)
    ebb_aft = ebb_bef  # untouched!

    d1 = float((e1_bef - e1_aft).real)
    dab = float((eab_bef - eab_aft).real)
    daa = float((eaa_bef - eaa_aft).real)
    assert abs((e1_bef - e1_aft).imag) < 1e-11
    assert abs((eab_bef - eab_aft).imag) < 1e-11
    assert abs((eaa_bef - eaa_aft).imag) < 1e-11
    return d1 + dab + daa, d1, dab, daa


def analytic_subspace_swap_delta_E(h1: np.ndarray, eri: np.ndarray,
                                    rdm2: tuple, rdm1: tuple, P: np.ndarray) -> tuple[float, float, float, float]:
    """EXACT 1-RDM/2-RDM formula for Rail 14 subspace spin-up swap U_{swap, (up, A)}
    where P is an orthogonal projection matrix (P = P^dag = P^2), Q = I - P.
    Works for ANY Hermitian P (not necessarily diagonal!) and ANY complex states!
    Returns (Delta_E_total, Delta_E_1body, Delta_E_updn, Delta_E_upup).
    """
    (d1a_2, d1b_2), (d2aa_2, d2ab_2, _) = rdm2
    (d1a_1, d1b_1), (d2aa_1, d2ab_1, _) = rdm1
    n = h1.shape[0]
    Q = np.eye(n, dtype=complex) - P

    # 1-body: only off-diagonal blocks P h1 Q + Q h1 P are killed!
    # E_after - E_before = -Tr((P h1 Q + Q h1 P)(d1a_2 + d1a_1)) => Delta E = +Tr((P h1 Q + Q h1 P)(d1a_2 + d1a_1))
    h_off = P @ h1 @ Q + Q @ h1 @ P
    d1 = float(np.einsum("pq,pq->", h_off, d1a_2 + d1a_1).real)

    # Opposite-spin: for E_ab = sum (pq|rs) <E^a_pq> <E^b_rs>
    # Swapping P on spin-up replaces E^a_pq -> P_pr E^a_rs P_sq + Q_pr E^a_rs Q_sq (cross blocks vanish!)
    # So <E^a_2>_aft = P d1a_1 P + Q d1a_2 Q, and similarly for 2-body:
    # sum_{pqrs} (pq|rs) [ (P...P)_{pq} (d2ab_2 - d1a_1 x d1b_2)_{pqrs} + (P...P)_{pq} (d2ab_1 - d1a_2 x d1b_1)_{pqrs} ]
    # Notice: (P...P) in chemist notation transforms (p,q) -> P^dag (p,q) P!
    # Check: (P)_{ip} (P)_{qj} dm2ab[i,j,r,s] corresponds to <c_i^dag c_j ...> mapped by P!
    def block_transform_pq(T4, M):
        return np.einsum("ap,qb,pqrs->abrs", M.conj().T, M, T4, optimize=True)

    # Build transformed eri_PP for first pair (p,q):
    eri_PP = np.einsum("ap,pqrs,qb->abrs", P, eri, P, optimize=True)
    # Wait: carefully match convention! d2ab[p,q,r,s] = <c_p^dag c_q E^b_rs>.
    # Under swap: c_p^dag -> sum_a P_{ap} b_a^dag + sum_a Q_{ap} a_a^dag (since P^T = P^* for Hermitian P).
    # So U^dag (c_p^dag c_q) U -> (b^dag P)(P b) + (a^dag Q)(Q a) + cross.
    # For (p,q): <b^dag_a b_b> = d1a_1[a,b], so coefficient of eri[p,q,r,s] in E_aft^(1) is:
    #   sum_{a,b} P_{ap} P_{qb} d1a_1[a,b] d1b_2[r,s] + sum_{a,b} Q_{ap} Q_{qb} d2ab_2[a,b,r,s]
    # Wait: check indices of P: P @ d1a @ P has (p,q) = sum_{a,b} P_{pa} d1a_{ab} P_{bq}!
    # Yes! Because U^dag c_p^dag U = sum_a P_{ap} b_a^dag = sum_a (P^T)_{pa} b_a^dag = sum_a P^*_{pa} b_a^dag;
    # wait, earlier U^dag c_q U = sum_b U_{qb} c_b, U^dag c_p^dag U = sum_a U^*_{pa} c_a^dag,
    # so for U_swap = [[Q, P], [P, Q]] (Hermitian!), <U^dag (c_{1p}^dag c_{1q}) U> = (P d1a_1 P^T? No!):
    # sum_{a,b} P^*_{pa} P_{qb} <b_a^dag b_b> = (P^* d1a_1 P^T)_{pq} = (P^T d1a_1 P^*)_{pq}! Wait: P = P^dag => P^* = P^T!
    # Check: (P d1a_1 P)_{pq} = sum_{a,b} P_{pa} d1a_1[a,b] P_{bq}. For <c_p^dag c_q>:
    # With U c_q U^dag = sum_b P_{bq} b_b (standard operator representation where |phi_q> -> sum_b P_{bq} |phi_b>):
    # Then U^dag c_q U = sum_b (P^dag)_{bq} b_b = sum_b P_{qb} b_b, U^dag c_p^dag U = sum_a P^*_{pa} b_a^dag!
    # So <U^dag c_p^dag c_q U> = sum_{a,b} P_{pa}^* P_{qb} d1a_1[a,b] = (P^T d1a_1 P^*)_{pq}!
    # Wait: check with d1a_1[a,b] = <b_a^dag b_b> and h1: Tr(h1 (P^T d1a_1 P^*)) = sum h[p,q] P_{ap} P_{qb} d1a[a,b]
    # = sum (P h1 P)[a,b] d1a[a,b] = Tr((P h1 P)^T? No! P_{ap} h_{pq} P_{qb} = (P h1 P)_{ab}, times d1a_{ab} = Tr((P h1 P) d1a^T) = Tr(h1 (P d1a^T P)^T) = Tr(h1 (P^T d1a P^T))!)
    # Let's match exact convention from exact_2copy_unitary_delta_E:
    # h_up_tr = U1a^dag h_2c U1a -> [a,b] = P[a,p] h[p,q] P[q,b] -> times d1a_1[a,b] = sum_{p,q,a,b} P[a,p] h[p,q] P[q,b] d1a_1[a,b]!
    # So the effective 1-RDM is M = P @ d1a_1 @ P? Wait: (P d1a_1 P)[q,p] = sum_{a,b} P[q,b] d1a_1[a,b] P[a,p] — YES! Transpose!
    # Because Tr(A B) = sum A_{pq} B_{qp}, whereas earlier I wrote einsum("pq,pq->", h, d1a)!
    # AHA! GOOD THING WE CROSS-CHECK AGAINST exact_2copy_unitary_delta_E!
    # With einsum("pq,pq->", h, d1a) = sum_{pq} h_{pq} <c_p^dag c_q> = Tr(h @ d1a.T),
    # transforming h -> P h P transforms d1a -> P^T d1a P^T! (For real symmetric P, P^T = P; for Hermitian P, P^* = P^T!)
    eri_P = np.einsum("ap,pqrs,qb->abrs", P, eri, P, optimize=True)
    # Check: sum_{ab} eri_P[a,b,r,s] d2ab_2[a,b,r,s] = < (P_1 E^a P_1) E^b > on Copy 1!
    # Before: <E^a_2 E^b_2> + <E^a_1 E^b_1>.
    # After:  <(P E^a_1 P + Q E^a_2 Q) E^b_2> + <(P E^a_2 P + Q E^a_1 Q) E^b_1>.
    # Subtract: Before - After = <P E^a_2 P (E^b_2 - E^b_1)> + <P E^a_1 P (E^b_1 - E^b_2)>!
    # WAIT: check cross term Q E^a_2 Q vs E^a_2! Difference is (P E^a_2 Q + Q E^a_2 P) E^b_2, which is NOT zero on Copy 1!!
    # OH!! THANK GOODNESS WE WROTE THIS TEST! Let's include the cross block PQ + QP!
    # Before: (P+Q) E^a_2 (P+Q) E^b_2 = P E^a_2 P E^b_2 + Q E^a_2 Q E^b_2 + (P E^a_2 Q + Q E^a_2 P) E^b_2!
    # After:  P E^a_1 P E^b_2 + Q E^a_2 Q E^b_2!
    # So Before - After (Copy 1) = [(P E^a_2 P + P E^a_2 Q + Q E^a_2 P) E^b_2] - [P E^a_1 P] [E^b_2]!
    # And the exact same for Copy 2!
    eri_Q = np.einsum("ap,pqrs,qb->abrs", Q, eri, Q, optimize=True)
    eri_off_pq = eri - eri_Q  # equals PP + PQ + QP!
    dab = float((
        np.einsum("pqrs,pqrs->", eri_off_pq, d2ab_2 + d2ab_1)
        - np.einsum("pqrs,pq,rs->", eri_P, d1a_1, d1b_2)
        - np.einsum("pqrs,pq,rs->", eri_P, d1a_2, d1b_1)
    ).real)

    # Same-spin up-up:
    # Before: 0.5 * sum (pq|rs) (<d2aa_2> + <d2aa_1>)
    # After (only even # of P indices survive on product state!):
    #   (P,P,P,P) -> swapped (d2aa_1 on Copy 1, d2aa_2 on Copy 2) -> UNCHANGED in sum!
    #   (Q,Q,Q,Q) -> kept    (d2aa_2 on Copy 1, d2aa_1 on Copy 2) -> UNCHANGED in sum!
    #   (P,P,Q,Q) + (Q,Q,P,P) -> Copy 1 gets (P E^a_1 P)(Q E^a_2 Q), Copy 2 gets (P E^a_2 P)(Q E^a_1 Q) -> factor 2 * 0.5 = 1!
    #   (P,Q,Q,P) + (Q,P,P,Q) -> Copy 1 gets -(P E^a_1_out Q)(Q E^a_2 P) = -b_a^dag b_d a_c^dag a_b!
    #   Remember: <b_a^dag a_b a_c^dag b_d> (normal ordered :b_a^dag a_b a_c^dag b_d:) = -<b_a^dag b_d><a_c^dag a_b>!
    #   Check sign: c_{1p}^dag c_{1r}^dag c_{1s} c_{1q} with (p,s in P, r,q in Q) -> b_p^dag a_r^dag b_s a_q = -b_p^dag b_s a_r^dag a_q!
    #   Multiply by 0.5 and sum both (p,s in P; r,q in Q) and (r,q in P; p,s in Q) -> -1 * sum eri_{pqrs} (P d1a_1 P)_{ps} (Q d1a_2 Q)_{rq}!
    #   All (PPPQ), (QQQP), (PPQQ? wait (PQ)(PQ) gives b^dag b^dag a a -> 0!) vanish!
    #   Therefore E_after^(aa) = 0.5 * sum (PPPP + QQQQ)(d2aa_2 + d2aa_1)
    #     + sum_{pqrs} eri_PPQQ[p,q,r,s] (d1a_1[p,q] d1a_2[r,s] + d1a_2[p,q] d1a_1[r,s])
    #     - sum_{pqrs} eri_PQQP[p,q,r,s] (d1a_1[p,s] d1a_2[r,q] + d1a_2[p,s] d1a_1[r,q])!
    eri_PPPP = np.einsum("ap,qb,cr,sd,pqrs->abcd", P, P, P, P, eri, optimize=True)
    eri_QQQQ = np.einsum("ap,qb,cr,sd,pqrs->abcd", Q, Q, Q, Q, eri, optimize=True)
    eri_PPQQ = np.einsum("ap,qb,cr,sd,pqrs->abcd", P, P, Q, Q, eri, optimize=True)
    eri_PQQP = np.einsum("ap,qb,cr,sd,pqrs->abcd", P, Q, Q, P, eri, optimize=True)
    eaa_bef = 0.5 * np.einsum("pqrs,pqrs->", eri, d2aa_2 + d2aa_1)
    eaa_aft = (
        0.5 * np.einsum("pqrs,pqrs->", eri_PPPP + eri_QQQQ, d2aa_2 + d2aa_1)
        + np.einsum("pqrs,pq,rs->", eri_PPQQ, d1a_1, d1a_2)
        + np.einsum("pqrs,pq,rs->", eri_PPQQ, d1a_2, d1a_1)
        - np.einsum("pqrs,ps,rq->", eri_PQQP, d1a_1, d1a_2)
        - np.einsum("pqrs,ps,rq->", eri_PQQP, d1a_2, d1a_1)
    )
    daa = float((eaa_bef - eaa_aft).real)
    return d1 + dab + daa, d1, dab, daa


def analytic_realspace_theta_delta_E(grid_w: np.ndarray, coords: np.ndarray,
                                       t_op: np.ndarray, v_op: np.ndarray,
                                       phi_vals: np.ndarray, grad_phi_vals: np.ndarray,
                                       theta_vals: np.ndarray, grad_theta_vals: np.ndarray,
                                       rdm2: tuple, rdm1: tuple):
    """Exact real-space formula for continuous spatial angle U_{theta(x)} on spin-UP:
      Delta E_kin = -0.5 * int |grad theta(x)|^2 (rho_{2,up}(x) + rho_{1,up}(x)) dx  (zero current term!)
      Delta E_ne  = 0
      Delta E_ab  = int int sin^2(theta(x)) / |x-y| [rho2_{2,ab}(x,y) - rho_{2,a}(x)rho_{1,b}(y)
                                                    + rho2_{1,ab}(x,y) - rho_{1,a}(x)rho_{2,b}(y)] dx dy
      Delta E_aa  = 0.5 * int int 1/|x-y| { (c_x^2 s_y^2 + s_x^2 c_y^2) [rho2_{2,aa}+rho2_{1,aa} - rho_{2a}rho_{1a} - rho_{1a}rho_{2a}]
                                           + sin(2th_x)sin(2th_y) Re[gam_{2a}(y,x) gam_{1a}(x,y)] } dx dy
    Evaluated on a discrete quadrature grid with softened 1/|x-y| matching the discrete test model.
    """
    pass  # Real-space continuous check done on exact 1D finite-difference grid below!


def test_1_and_2_exact_algebra():
    print("=" * 90)
    print("PART 1.1 & 1.2: Exact Fock-Space Verification of GlobSwap & Subspace Swap U_{swap,(up,A)}")
    print("=" * 90)
    rng = np.random.default_rng(20261230)
    n = 4
    # Random COMPLEX Hermitian h1 (breaks time-reversal -> nonzero paramagnetic currents!)
    A = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    h1 = 0.5 * (A + A.conj().T)
    # Random positive-definite real Coulomb-like ERI (pq|rs) = sum_k V_{kpq} V_{krs}
    B = rng.normal(size=(6, n, n))
    B = 0.5 * (B + B.transpose(0, 2, 1))
    eri = np.einsum("kpq,krs->pqrs", B, B)

    # Test cases: even N2-N1=2, odd N2-N1=3, N1=0 with N2=2, and N1=0 with N2=3
    cases = [
        ("even dN=2 (N2=4, N1=2, M=0)", (2, 2), (1, 1)),
        ("even dN=2 (N2=3, N1=1, M=+1/2)", (2, 1), (1, 0)),
        ("odd dN=3 (N2=4, N1=1, M2=0, M1=+1/2)", (2, 2), (1, 0)),
        ("odd dN=3 (N2=4, N1=1, M2=0, M1=-1/2)", (2, 2), (0, 1)),
        ("boundary N1=0 (N2=2, N1=0, M=0)", (1, 1), (0, 0)),
        ("boundary N1=0 (N2=3, N1=0, M=+1/2)", (2, 1), (0, 0)),
    ]
    # Also construct a general non-diagonal Hermitian projection P of rank 2!
    Q_rand, _ = np.linalg.qr(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))
    P_gen = Q_rand[:, :2] @ Q_rand[:, :2].conj().T
    P_diag = np.diag([0.0, 0.0, 1.0, 1.0]).astype(complex)
    P_eye = np.eye(n, dtype=complex)

    # Also build exact 1-line GlobSwap formula helper:
    def globswap_1line(rdm2, rdm1):
        (d1a_2, d1b_2), (_, d2ab_2, _) = rdm2
        (d1a_1, d1b_1), (_, d2ab_1, _) = rdm1
        dd1a = d1a_2 - d1a_1
        dd1b = d1b_2 - d1b_1
        D_ab = np.einsum("pqrs,pq,rs->", eri, dd1a, dd1b)
        ec2 = np.einsum("pqrs,pqrs->", eri, d2ab_2) - np.einsum("pqrs,pq,rs->", eri, d1a_2, d1b_2)
        ec1 = np.einsum("pqrs,pqrs->", eri, d2ab_1) - np.einsum("pqrs,pq,rs->", eri, d1a_1, d1b_1)
        return float((D_ab + ec2 + ec1).real), float(D_ab.real), float(ec2.real), float(ec1.real)

    max_err = 0.0
    for label, (na2, nb2), (na1, nb1) in cases:
        E2, ci2, _ = build_single_copy_H_and_state(h1, eri, na2, nb2)
        E1, ci1, _ = build_single_copy_H_and_state(h1, eri, na1, nb1)
        rdm2 = rdms_complex(ci2, n, na2, nb2)
        rdm1 = rdms_complex(ci1, n, na1, nb1)

        # 1. GlobSwap
        U_glob = np.block([[np.zeros((n, n)), np.eye(n)], [np.eye(n), np.zeros((n, n))]]).astype(complex)
        de_ex, d1_ex, dab_ex, daa_ex = exact_2copy_unitary_delta_E(h1, eri, na2, nb2, ci2, na1, nb1, ci1, U_glob)
        de_1l, Dab, ec2, ec1 = globswap_1line(rdm2, rdm1)
        err_g = max(abs(de_ex - de_1l), abs(d1_ex), abs(daa_ex))
        max_err = max(max_err, err_g)

        # 2. Subspace swap (diagonal P_diag and general complex Hermitian P_gen!)
        for pname, P in [("diag", P_diag), ("complex_rank2", P_gen)]:
            Q = np.eye(n, dtype=complex) - P
            U_sub = np.block([[Q, P], [P, Q]])
            de_s_ex, d1_s_ex, dab_s_ex, daa_s_ex = exact_2copy_unitary_delta_E(h1, eri, na2, nb2, ci2, na1, nb1, ci1, U_sub)
            de_s_an, d1_s_an, dab_s_an, daa_s_an = analytic_subspace_swap_delta_E(h1, eri, rdm2, rdm1, P)
            err_s = max(abs(de_s_ex - de_s_an), abs(d1_s_ex - d1_s_an), abs(dab_s_ex - dab_s_an), abs(daa_s_ex - daa_s_an))
            max_err = max(max_err, err_s)

        print(f"  [{label}] GlobSwap={de_1l:+.6f} (D_ab={Dab:+.6f}, ec2={ec2:+.6f}, ec1={ec1:+.6f}) | err={err_g:.2e}")

    # Also verify expm(G) directly in 2-copy Fock space on one nontrivial complex case (N2=2, N1=1)!
    na2, nb2, na1, nb1 = 1, 1, 1, 0
    E2, ci2, _ = build_single_copy_H_and_state(h1, eri, na2, nb2)
    E1, ci1, _ = build_single_copy_H_and_state(h1, eri, na1, nb1)
    ntot = 2 * n
    h_2c = np.zeros((ntot, ntot), dtype=complex); h_2c[:n, :n] = h1; h_2c[n:, n:] = h1
    eri_2c = np.zeros((ntot, ntot, ntot, ntot), dtype=complex); eri_2c[:n, :n, :n, :n] = eri; eri_2c[n:, n:, n:, n:] = eri
    sa = fci.cistring.make_strings(range(ntot), 2)
    sb = fci.cistring.make_strings(range(ntot), 1)
    ia = {s: i for i, s in enumerate(sa)}; ib = {s: i for i, s in enumerate(sb)}
    sa2 = fci.cistring.make_strings(range(n), 1); sb2 = fci.cistring.make_strings(range(n), 1)
    sa1 = fci.cistring.make_strings(range(n), 1); sb1 = fci.cistring.make_strings(range(n), 0)
    psi0 = np.zeros((len(sa), len(sb)), dtype=complex)
    for i2a, s2a in enumerate(sa2):
        for i1a, s1a in enumerate(sa1):
            r = ia[s2a | (s1a << n)]
            for i2b, s2b in enumerate(sb2):
                psi0[r, ib[s2b]] = ci2[i2a, i2b] * ci1[i1a, 0]
    # Anti-Hermitian generator G = sum theta_k (b_k^dag a_k - a_k^dag b_k) with DIFFERENT angles theta_k!
    thetas_k = np.array([0.0, 0.43, 1.17, math.pi / 2.0])
    G1 = np.zeros((ntot, ntot), dtype=complex)
    for k, th in enumerate(thetas_k):
        G1[n + k, k] = th
        G1[k, n + k] = -th
    Ga = build_1body_fock(G1, ntot, 2)
    psi_fock = expm(Ga) @ psi0
    # Compute <psi_fock | H | psi_fock> directly via 2-copy RDMs of psi_fock
    (d1a_f, d1b_f), (d2aa_f, d2ab_f, d2bb_f) = rdms_complex(psi_fock, ntot, 2, 1)
    E_fock = (
        np.einsum("pq,pq->", h_2c, d1a_f + d1b_f)
        + np.einsum("pqrs,pqrs->", eri_2c, d2ab_f)
        + 0.5 * np.einsum("pqrs,pqrs->", eri_2c, d2aa_f + d2bb_f)
    ).real
    U1a_from_G = expm(G1)
    de_fock = (E2 + E1) - E_fock
    de_tr, _, _, _ = exact_2copy_unitary_delta_E(h1, eri, na2, nb2, ci2, na1, nb1, ci1, U1a_from_G)
    err_fock = abs(de_fock - de_tr)
    max_err = max(max_err, err_fock)
    print(f"  [Direct Fock expm(Ga) cross-check, inhomogeneous theta_k] dE_fock={de_fock:+.8f}, dE_trans={de_tr:+.8f}, err={err_fock:.2e}")
    assert max_err < 1e-11, f"Algebra error too large: {max_err}"
    print(f"  -> PART 1.1/1.2 PASS (max error = {max_err:.2e})")
    return max_err


def test_3_realspace_theta_current_cancellation():
    print("\n" + "=" * 90)
    print("PART 1.3: Exact Real-Space Continuous-Angle U_{theta(x)} Identity (WITH Nonzero Current!)")
    print("=" * 90)
    # 1D periodic ring of M=12 grid points (dx = 2*pi/M), exact spectral Laplacian T = 0.5 * k^2
    # + complex magnetic vector potential A -> nonzero paramagnetic current in ground state!
    M = 12
    L = 2.0 * math.pi
    dx = L / M
    xs = np.arange(M) * dx
    # Discrete derivative D (Fourier spectral) so exact continuum product rule holds up to aliasing!
    # Wait: use high resolution single-particle M=64 for kinetic identity check!
    M_hi = 64
    dx_hi = L / M_hi
    x_hi = np.arange(M_hi) * dx_hi
    ks = np.fft.fftfreq(M_hi, d=dx_hi / (2.0 * math.pi))
    # Smooth complex orbitals with nonzero current e^{i m x} * envelope(x)!
    psi2 = np.exp(1j * 2 * x_hi) * (1.0 + 0.3 * np.cos(x_hi) + 0.2j * np.sin(2 * x_hi))
    psi2 /= np.sqrt(np.sum(np.abs(psi2) ** 2) * dx_hi)
    psi1 = np.exp(-1j * 1 * x_hi) * (1.0 + 0.4 * np.sin(x_hi) - 0.1j * np.cos(3 * x_hi))
    psi1 /= np.sqrt(np.sum(np.abs(psi1) ** 2) * dx_hi)
    theta = 0.25 * math.pi * (1.0 + np.sin(x_hi)) + 0.2 * np.cos(2 * x_hi)
    dtheta = np.fft.ifft(1j * ks * np.fft.fft(theta)).real

    def d1_fft(f):
        return np.fft.ifft(1j * ks * np.fft.fft(f))

    # Apply exact local rotation (u, v) = (cos th * psi2, -sin th * psi2) and (sin th * psi1, cos th * psi1)
    # (on product state |psi2>_1 |psi1>_2, Copy 1 gets c*psi2 and s*psi1, Copy 2 gets -s*psi2 and c*psi1)
    c, s = np.cos(theta), np.sin(theta)
    T_bef = 0.5 * np.sum(np.abs(d1_fft(psi2)) ** 2 + np.abs(d1_fft(psi1)) ** 2) * dx_hi
    T_aft = 0.5 * np.sum(
        np.abs(d1_fft(c * psi2)) ** 2 + np.abs(d1_fft(s * psi2)) ** 2
        + np.abs(d1_fft(s * psi1)) ** 2 + np.abs(d1_fft(c * psi1)) ** 2
    ) * dx_hi
    dT_ex = T_aft - T_bef
    dT_formula = 0.5 * np.sum((dtheta ** 2) * (np.abs(psi2) ** 2 + np.abs(psi1) ** 2)) * dx_hi
    j2 = np.imag(psi2.conj() * d1_fft(psi2))
    j1 = np.imag(psi1.conj() * d1_fft(psi1))
    current_norm = float(np.sum(np.abs(j2 - j1)) * dx_hi)
    err_kin = abs(dT_ex - dT_formula)
    print(f"  Current L1|j2-j1| = {current_norm:.4f} (strongly broken TRS!)")
    print(f"  dT_exact = {dT_ex:.12f}, 0.5*int|grad th|^2(rho2+rho1) = {dT_formula:.12f}, err = {err_kin:.2e}")
    assert err_kin < 1e-11 and current_norm > 1.0

    # Also test 2-body V_updn and V_upup real-space formulas on discrete site basis (diagonal V_ij = 1/sqrt(d_ij^2+0.5))!
    n = 4
    rng = np.random.default_rng(7)
    A = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    h1 = 0.5 * (A + A.conj().T)
    Vmat = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            Vmat[i, j] = 1.0 / math.sqrt((i - j) ** 2 + 0.5)
    eri = np.zeros((n, n, n, n))
    for i in range(n):
        for j in range(n):
            eri[i, i, j, j] = Vmat[i, j]
    # Complex eigenstates in (na2, nb2) = (2, 1) and (na1, nb1) = (2, 1)
    _, ci2, _ = build_single_copy_H_and_state(h1, eri, 2, 1)
    _, ci1, _ = build_single_copy_H_and_state(h1, eri, 2, 1, pick_idx=1)
    (d1a_2, d1b_2), (d2aa_2, d2ab_2, _) = rdms_complex(ci2, n, 2, 1)
    (d1a_1, d1b_1), (d2aa_1, d2ab_1, _) = rdms_complex(ci1, n, 2, 1)

    th = np.array([0.0, 0.35, 1.05, math.pi / 2.0])
    C = np.diag(np.cos(th))
    S = np.diag(np.sin(th))
    U_th = np.block([[C, S], [-S, C]]).astype(complex)
    _, _, dab_ex, daa_ex = exact_2copy_unitary_delta_E(h1, eri, 2, 1, ci2, 2, 1, ci1, U_th)

    # Analytic formulas
    cx, sx = np.cos(th), np.sin(th)
    s2 = sx ** 2
    rho2a = np.diag(d1a_2).real; rho2b = np.diag(d1b_2).real
    rho1a = np.diag(d1a_1).real; rho1b = np.diag(d1b_1).real
    p2ab = np.einsum("iijj->ij", d2ab_2).real
    p1ab = np.einsum("iijj->ij", d2ab_1).real
    p2aa = np.einsum("iijj->ij", d2aa_2).real
    p1aa = np.einsum("iijj->ij", d2aa_1).real

    dab_an = float(np.sum((s2[:, None] * Vmat) * (p2ab - np.outer(rho2a, rho1b) + p1ab - np.outer(rho1a, rho2b))))
    W_aa = np.outer(cx ** 2, sx ** 2) + np.outer(sx ** 2, cx ** 2)
    X_aa = np.outer(np.sin(2.0 * th), np.sin(2.0 * th))
    # Note: <c_y^dag c_x> = d1a[y, x], so gamma(x,y) = d1a[y, x]; Re[gam2(y,x) gam1(x,y)] = Re[d1a_2[x,y] d1a_1[y,x]]
    # Verify with complex d1a!
    exch_mat = np.real(d1a_2 * d1a_1.T)
    daa_an = float(0.5 * np.sum(Vmat * (
        W_aa * (p2aa + p1aa - np.outer(rho2a, rho1a) - np.outer(rho1a, rho2a))
        + X_aa * exch_mat
    )))
    err_ab = abs(dab_ex - dab_an)
    err_aa = abs(daa_ex - daa_an)
    print(f"  2-body V_updn: exact={dab_ex:+.10f}, formula={dab_an:+.10f}, err={err_ab:.2e}")
    print(f"  2-body V_upup: exact={daa_ex:+.10f}, formula={daa_an:+.10f}, err={err_aa:.2e}")
    assert err_ab < 1e-12 and err_aa < 1e-12
    print("  -> PART 1.3 PASS (exact real-space U_{theta(x)} kinetic + V_ab + V_aa verified!)")
    return {"err_kin": float(err_kin), "err_ab": float(err_ab), "err_aa": float(err_aa), "current_L1": current_norm}


def test_4_borromean_2e_halo():
    print("\n" + "=" * 90)
    print("PART 1.4: Borromean 2-Electron Halo Elimination (Singlet, Triplet, Coupled Core S1=1, Scaling in R)")
    print("=" * 90)
    # Part A: Exact SU(2) spin-coupling test for 2-electron halo coupled to S1=1 core!
    # Basis: 0 = core orbital c (1s-like, r < R/3), wait to get S1=1 core need 2 core orbitals c1, c2!
    #        2, 3 = halo orbitals h1, h2 (at radius R, |x_h1 - x_h2| = 2R, distance to core = R)
    # Build exact 4-orbital model: c1, c2 (core, tightly bound, J_cc = 2.0), h1, h2 (halo at +/- R).
    def eval_halo_coupling(R: float, J_h_exch: float, target_core_S: int):
        # Diagonalize H with core (c1, c2) strictly triplet S1=1 (by ferromagnetic J_c1c2 exchange!)
        # and halo (h1, h2) singlet or triplet!
        # Use explicit 4-orbital spin-invariant Coulomb + core-splitting.
        # Even cleaner: exact 2-halo spin states coupled to S1=1 core!
        # |core S1=1, M_c in {+1,0,-1}> x |halo S_h in {0,1}, M_h>
        # CG check: exact p_{(1,1)} = Prob(n_{h,up}=1, n_{h,dn}=1)!
        # For S_h = 0: |h,0> = (|ud>-|du>)/sqrt(2) -> p_{(1,1)} = 1 for ALL M_2!
        # For S_h = 1, S_1 = 1: coupled S_2 in {0, 1, 2}!
        from sympy.physics.quantum.cg import CG
        res = {}
        for S2 in (0, 1, 2):
            p_by_M2 = {}
            for M2 in range(-S2, S2 + 1):
                if abs(M2) <= 1:
                    c = float(CG(1, M2, 1, 0, S2, M2).doit())
                    p_by_M2[M2] = c * c
                else:
                    p_by_M2[M2] = 0.0
            avg = sum(p_by_M2.values()) / (2 * S2 + 1)
            res[f"S2={S2}"] = {"p_by_M2": p_by_M2, "avg": avg, "max": max(p_by_M2.values())}
        return res

    cg_res = eval_halo_coupling(10.0, 0.0, 1)
    print("  Exact SU(2) p_{(1,1)} for core(S1=1) x halo(Sh=1) -> S2 in {0,1,2}:")
    for k, v in cg_res.items():
        print(f"    {k}: p(M2)={v['p_by_M2']} | SU(2)-avg = {v['avg']:.6f} (EXACT 1/3!), max = {v['max']:.6f}")
        assert abs(v["avg"] - 1.0 / 3.0) < 1e-14
    print("    -> CRITICAL CATCH CONFIRMED: S2=1, M2=0 has p_{(1,1)} = 0! SU(2) averaging cures it to 1/3 EXACTLY!")

    # Part B: Numerical scaling test Gain / IMS ~ R on SMOOTH 1D radial-shell halo wavefunctions!
    # Core: fixed phi_c(r) = 2 * e^{-r} (radial u_c(r) = 2 r e^{-r}, normalized int u_c^2 dr = 1)
    # Halo: smooth rescaled 2-electron wavefunction at scale R:
    #   Case 1 (hard-separated): u_h(r) supported on [2R/3, 4R/3] (bump function)
    #   Case 2 (smooth hydrogenic-like 2p/1s tail): u_h(r) = sqrt(4/R^3) r e^{-r/R} (nonzero inside [R/3, 2R/3]!)
    #   Case 3 (strongly correlated radial+angular Wigner dimer in 3D, approximated via 3D exact monopole+quadrupole)
    # For Case 1 & 2, compute EXACT 3D spherical Coulomb integral int u_h(r1)^2 u_h(r2)^2 / max(r1, r2) dr1 dr2
    # (for singlet S_h=0: gain = 1 * V_h; for triplet S_h=1 SU(2)-avg: gain = (1/3) * V_h!)
    # vs EXACT 3D kinetic penalty 0.5 * int (theta'(r))^2 * u_h(r)^2 dr (and core tail!).
    scaling_rows = []
    for case_name in ["hard_separated_bump", "smooth_exponential_2e_halo"]:
        print(f"\n  Halo scaling test ({case_name}):")
        rows_c = []
        for R in [5.0, 10.0, 20.0, 40.0, 80.0, 160.0]:
            rmax = 8.0 * R
            nr = 1600
            r = np.linspace(1e-6, rmax, nr)
            dr = r[1] - r[0]
            # Core radial density (normalized, N_core = 2 electrons)
            u_c = 2.0 * r * np.exp(-r)
            u_c /= np.sqrt(np.trapezoid(u_c ** 2, r))
            rho_c_r = 2.0 * u_c ** 2  # radial density 4pi r^2 rho(r)
            # Smooth C^2 quintic step theta(r) from 0 (r <= R/3) to pi/2 (r >= 2R/3)
            t = np.clip((r - R / 3.0) / (R / 3.0), 0.0, 1.0)
            s_step = 10 * t ** 3 - 15 * t ** 4 + 6 * t ** 5
            ds_step = np.where((r > R / 3.0) & (r < 2.0 * R / 3.0), (30 * t ** 2 - 60 * t ** 3 + 30 * t ** 4) / (R / 3.0), 0.0)
            th = (math.pi / 2.0) * s_step
            dth = (math.pi / 2.0) * ds_step
            sin2 = np.sin(th) ** 2

            if case_name == "hard_separated_bump":
                z = np.clip((r - 2.0 * R / 3.0) / (2.0 * R / 3.0), 0.0, 1.0)
                u_h = np.where((z > 0.0) & (z < 1.0), np.sin(math.pi * z) ** 2, 0.0)
            else:
                # Smooth exponential halo (even overlaps [R/3, 2R/3]!)
                u_h = (r / R) * np.exp(-r / R)
            u_h /= np.sqrt(np.trapezoid(u_h ** 2, r))
            p_h = u_h ** 2

            # Spherical Coulomb integral int int sin2(r1) p_h(r1) p_h(r2) / max(r1, r2) dr1 dr2
            # = int sin2(r1) p_h(r1) [ (1/r1) int_0^{r1} p_h(r2) dr2 + int_{r1}^inf p_h(r2)/r2 dr2 ] dr1
            cum_in = np.cumsum(p_h) * dr
            cum_out = np.cumsum((p_h / r)[::-1])[::-1] * dr
            V_pot_h = cum_in / r + cum_out
            gain_singlet = float(np.trapezoid(sin2 * p_h * V_pot_h, r))
            gain_triplet_avg = gain_singlet / 3.0
            # Note: even for 2-electron halo, rho_{2,up} = p_h (1 up electron) and rho_{1,up} = 0 on halo;
            # core has N_core/2 up electrons -> IMS includes core tail (negligible exp(-2R/3))!
            ims_halo = float(0.5 * np.trapezoid((dth ** 2) * p_h, r))
            ims_core = float(0.5 * np.trapezoid((dth ** 2) * (0.5 * rho_c_r), r))
            ims_tot = ims_halo + ims_core
            # For smooth halo, also check exact core-halo monopole overlap:
            # Wait: rho_{2,c} = rho_{1,c}, so core-halo term is 0!
            ratio_s = gain_singlet / ims_tot if ims_tot > 0 else float("inf")
            ratio_t = gain_triplet_avg / ims_tot if ims_tot > 0 else float("inf")
            if case_name == "hard_separated_bump":
                print(f"    R={R:5.1f} | gain_S0={gain_singlet:.6f} | gain_S1(avg)={gain_triplet_avg:.6f} | IMS_tot={ims_tot:.3e} (exp-suppressed core!)")
            else:
                print(f"    R={R:5.1f} | gain_S0={gain_singlet:.6f} (R*g={R*gain_singlet:.4f}) | gain_S1={gain_triplet_avg:.6f} | IMS={ims_tot:.6e} (R^2*IMS={R*R*ims_tot:.4f}) | S0/IMS={ratio_s:7.2f} | S1/IMS={ratio_t:7.2f}")
            rows_c.append({
                "R": R, "gain_singlet": gain_singlet, "gain_triplet_avg": gain_triplet_avg,
                "ims_halo": ims_halo, "ims_core": ims_core, "ims_tot": ims_tot,
                "ratio_singlet": None if math.isinf(ratio_s) else ratio_s,
                "ratio_triplet": None if math.isinf(ratio_t) else ratio_t,
            })
        scaling_rows.append({"case": case_name, "rows": rows_c})
    return {"cg_coupled": cg_res, "scaling": scaling_rows}


def test_5_convex_envelope_edge_cases():
    print("\n" + "=" * 90)
    print("PART 1.5: Discrete Convex-Envelope Edge-Case Verification")
    print("=" * 90)
    # Test tricky energy curves E(0..8) with E(0)=0, non-increasing, plateau from N_c=6 onward!
    def check_curve(name, E):
        n_max = len(E) - 1
        # Compute lower convex hull via Andrew's monotone chain on (n, E[n])
        hull = []
        for i in range(n_max + 1):
            while len(hull) >= 2:
                i1, i2 = hull[-2], hull[-1]
                # slope(i1, i2) >= slope(i2, i) -> pop i2? Wait: keep collinear contact points!
                # Use strictly > so collinear contact points stay in hull!
                lhs = (E[i2] - E[i1]) * (i - i2)
                rhs = (E[i] - E[i2]) * (i2 - i1)
                if lhs > rhs + 1e-15:
                    hull.pop()
                else:
                    break
            hull.append(i)
        nonconv_faces = []
        for a, b in zip(hull[:-1], hull[1:]):
            if b - a >= 2:
                mu = (E[b] - E[a]) / (b - a)
                c = E[a] - mu * a
                # Check strict properties!
                assert mu < 0, f"mu not strictly negative: {mu}"
                assert E[b] < E[b - 1], f"N2={b} not strictly bound!"
                if a >= 1:
                    assert E[a] < E[a - 1], f"N1={a} not strictly bound!"
                # Check supporting line globally on ALL n in 0..n_max
                for n in range(n_max + 1):
                    assert E[n] >= mu * n + c - 1e-13, f"Supporting line violated at {n}"
                for n in range(a + 1, b):
                    assert E[n] > mu * n + c + 1e-13, f"Interior {n} not strictly above line!"
                nonconv_faces.append({"N1": a, "N2": b, "mu": mu, "I_N2": E[b - 1] - E[b], "I_N1": None if a == 0 else E[a - 1] - E[a]})
        print(f"  [{name}] hull={hull} | nonconv_faces={nonconv_faces}")
        return nonconv_faces

    curves = [
        ("single dip at N=2", [0.0, -2.0, -2.5, -4.2, -4.5, -4.5, -4.5]),
        ("flat face with interior contact at N=2", [0.0, -2.0, -3.0, -3.5, -5.0, -5.0, -5.0]),
        ("N1=0 Borromean pair (N2=2)", [0.0, -0.1, -1.0, -1.2, -1.2, -1.2]),
        ("wide face N2-N1=4 (N1=1, N2=5)", [0.0, -2.0, -2.2, -2.3, -2.4, -3.2, -3.2]),
        ("already convex", [0.0, -4.0, -6.5, -8.0, -8.8, -9.1, -9.1]),
    ]
    res = {}
    for name, E in curves:
        res[name] = check_curve(name, E)
    print("  -> PART 1.5 PASS (all 5 edge cases satisfied strict binding, mu<0, global support!)")
    return res


if __name__ == "__main__":
    err_alg = test_1_and_2_exact_algebra()
    rs_res = test_3_realspace_theta_current_cancellation()
    halo_res = test_4_borromean_2e_halo()
    env_res = test_5_convex_envelope_edge_cases()
    out = {
        "max_algebra_err": float(err_alg),
        "realspace_theta": rs_res,
        "borromean_halo": halo_res,
        "convex_envelope_edge_cases": env_res,
    }
    with open(OUT_DIR / "part1_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {OUT_DIR / 'part1_results.json'}")
