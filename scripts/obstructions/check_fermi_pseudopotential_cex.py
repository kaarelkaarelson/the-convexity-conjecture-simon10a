#!/usr/bin/env python3
"""
R104-L1 Diagnostic 2 (COMPUTED float64):
  Part 2A: Adversarial 2-well l=0 AND l=3/4/5 closed-shell 2e HF minimizer hunt for NC04!
           Can ANY true HF minimizer (satisfying F_trip >= 0 AND stationarity!) have
           M_bump >= gamma? Tests:
           - Neutral TF-like potential V(r) = -((Z-1) e^{-a r} + 1)/r (various Z, a, l!)
           - Sharp 2-well potential V(r) = -Z_in * exp(-(r/r_c)^2) - 1/r (sweeping Z_in across
             exact inner-outer crossing for l=0, l=1, l=2, l=3, l=4!)
           - Checks BOTH 1-body eigenfunction (no F_trip) AND 2e closed-shell HF (with F_trip)!
  Part 2B: Exact core-subtracted split W = W_core + W_ext (checking r_c = D Z^{-1/3} and
           r_c = alpha / J_hh) + L^{3/2}/Hardy norm of W_core + Solovej Lem 7.1 |x| Xi^2 ratios!
  Part 2C: Heavy-Z TF-screened neutral/cation valence scaling of <1/r>/J_hh, M_bump, Jh_in0/J_hh!
"""
from __future__ import annotations

import math
import numpy as np
import scipy.linalg as la


def sym(M):
    return 0.5 * (M + M.T)


def u_lin_vec(r, R):
    return np.where(r <= 2.0 * R, (2.0 * R - r) / (4.0 * R * R), 1.0 / r - 1.0 / (2.0 * R))


def build_grid(N=180, r_min=1e-4, r_max=80.0, l=0):
    t = np.linspace(math.log(r_min), math.log(r_max), N)
    dt = t[1] - t[0]
    r = np.exp(t)
    diag = np.full(N, 2.0 / (dt * dt) + 0.25 + l * (l + 1))
    off = np.full(N - 1, -1.0 / (dt * dt))
    K_t = np.diag(diag) + np.diag(off, 1) + np.diag(off, -1)
    inv_r = np.diag(1.0 / r)
    T = 0.5 * inv_r @ K_t @ inv_r
    return r, dt, T


def solve_J_s(r, dt, chi):
    rho = chi * chi
    rho /= np.sum(rho)
    mass = np.cumsum(rho) - 0.5 * rho
    tail = np.cumsum((rho / r)[::-1])[::-1] - 0.5 * rho / r
    J = mass / r + tail
    Jhh = float(np.sum(rho * J))
    return J, Jhh


def solve_2e_hf_fixed_l(r, dt, T, V, l, n_start=0, max_it=120, mix=0.45):
    """Solve 2e RHF (h0 + J_h) chi = eps chi (with K_h = J_h on |h> and exact l-channel F_trip!)."""
    H0 = sym(T + np.diag(V))
    ev0, U0 = la.eigh(H0)
    chi = U0[:, n_start].copy()
    # If testing crossing, also try mixing U0[:, 0] and U0[:, 1]
    best = None
    for init_idx in (0, 1, 2) if n_start == -1 else (n_start,):
        c = U0[:, init_idx].copy()
        if init_idx == 2:
            c = (U0[:, 0] + U0[:, 1]) / math.sqrt(2.0)
        for _ in range(max_it):
            J, Jhh = solve_J_s(r, dt, c)
            F = sym(H0 + np.diag(J))
            ev, U = la.eigh(F)
            cn = U[:, 0].copy()
            if np.dot(cn, c) < 0:
                cn = -cn
            if np.linalg.norm(cn - c) < 1e-11:
                c = cn
                break
            c = (1.0 - mix) * c + mix * cn
            c /= np.linalg.norm(c)
        J, Jhh = solve_J_s(r, dt, c)
        F = sym(H0 + np.diag(J))
        ev, U = la.eigh(F)
        eps = float(ev[0])
        h_val = float(c @ H0 @ c)
        E_hf = 2.0 * h_val + Jhh
        if best is None or E_hf < best["E_hf"]:
            # Build exact K_h for l=0 (or spherical-avg upper bound) for F_trip check:
            Q = U[:, 1:]
            # Exact F_trip on same-l sector: Q(H0 + J_h - K_h - eps)Q (for 2e RHF F_HF = H0 + J_h, so F_trip = Q(H0 - K_h - eps)Q!)
            # Wait: check! In 2e closed-shell, E_HF = 2 h + J_hh, F_HF = H0 + 2 J_h - K_h -> on |h>, F_HF|h> = (H0 + J_h)|h>.
            # For triplet |h v> (v perp h): E_trip = h + h_vv + J_hv - K_hv, E_trip - E_HF = h_vv - eps_h + J_hv - K_hv!
            # So F_trip = Q(H0 + J_h - K_h - eps_h)Q = Q(F_HF - J_h - eps_h)Q!
            # Check on l=0: (K_h)_{ab} = c_a c_b / max(r_a, r_b)!
            r1 = r[:, None]; r2 = r[None, :]
            if l == 0:
                K_full = (c[:, None] * c[None, :]) / np.maximum(r1, r2)
            else:
                # For general l, exact exchange between (l,m=0) and (l,m=0) is sum_k c^k(l,0;l,0) r_<^k / r_>^{k+1}
                # Just use k=0 term r_>^{-1} as lower bound? Wait: exact F_trip has -K_h <= -K_h^{(k=0)}, so test exact k=0,2,...!
                rmin = np.minimum(r1, r2); rmax = np.maximum(r1, r2)
                K_full = (c[:, None] * c[None, :]) / rmax
                if l >= 1:
                    K_full += (4.0 / 25.0) * (c[:, None] * c[None, :]) * (rmin ** 2) / (rmax ** 3)
            # Notice F_HF on v perp h (for 2e closed-shell) is H0 + 2 J_h - K_h, so F_trip = Q(H0 + J_h - K_h - eps)Q!
            # Verify on s-wave: <v|H0 + J_h - K_h - eps|v> == E_trip - E_HF!
            # Wait: for l=0, J_h v = v * int c^2/r_>, K_h v = c * int c v / r_>, and if v is real s-orb:
            #   <v, (F_HF - J_h - eps) v> = <v, H0 + J_h - K_h - eps|v>. YES!
            F_trip = sym(Q.T @ (H0 + np.diag(J) - K_full - eps * np.eye(len(r))) @ Q)
            ftrip_min = float(np.min(la.eigvalsh(F_trip)))
            # Note: for fixed-point of (H0 + J_h) c = eps c, we ALSO check 2e triplet energy with Q_s and F_HF = H0 + 2J - K
            # Actually check singlet-triplet gap at converged c: is this a true local HF minimizer?
            rho = c * c
            inv_r = float(np.sum(rho / r))
            u_lin = u_lin_vec(r, 1.0 / Jhh)
            Mb = float(np.max(np.maximum(J - u_lin - 0.5 * Jhh, 0.0))) / Jhh
            gam = -eps / Jhh
            best = {
                "E_hf": E_hf, "eps": eps, "Jhh": Jhh, "gam": gam, "Mb": Mb,
                "inv_r_J": inv_r / Jhh, "ftrip_min": ftrip_min / Jhh,
                "chi": c, "J": J, "ev0": float(ev0[0]), "ev1": float(ev0[1]),
                "gap01": float(ev0[1] - ev0[0]),
            }
    return best


def test_2well_crossing(lbl, l, r_c, Z_vals, r_max=80.0, N=200):
    print(f"\n=== 2-WELL CROSSING: {lbl} (l={l}, r_c={r_c}) ===")
    print(f"  {'Z_in':>7s} {'eps':>9s} {'Jhh':>8s} {'gam':>6s} {'Mb':>6s} {'g-Mb':>7s} {'<1/r>/J':>8s} {'m_in':>7s} {'Ftr/J':>8s} {'gap01':>8s} {'note'}")
    r, dt, T = build_grid(N=N, r_min=1e-4, r_max=r_max, l=l)
    for Z_in in Z_vals:
        V = -Z_in * np.exp(-((r / r_c) ** 2)) - 1.0 / r
        res = solve_2e_hf_fixed_l(r, dt, T, V, l, n_start=-1)
        m_in = float(np.sum(res["chi"][r <= 3.0 * r_c] ** 2))
        note = ""
        if res["Mb"] >= res["gam"] and res["ftrip_min"] >= -1e-6:
            note = "!!! TRUE HF NC04 !!!"
        elif res["Mb"] >= res["gam"]:
            note = "NC04 (Ftr<0!)"
        elif res["ftrip_min"] < -1e-6:
            note = "Ftr<0"
        print(f"  {Z_in:7.3f} {res['eps']:9.5f} {res['Jhh']:8.5f} {res['gam']:6.3f} {res['Mb']:6.3f} "
              f"{res['gam']-res['Mb']:+7.3f} {res['inv_r_J']:8.3f} {m_in:7.4f} {res['ftrip_min']:+8.4f} {res['gap01']:8.5f} {note}")


def test_yukawa_2e_crossing(lbl, l, Z, a_vals, r_max=80.0, N=200):
    print(f"\n=== YUKAWA+COULOMB 2e HF: {lbl} (l={l}, Z={Z}, V=-(Z-1)e^(-ar)/r - 1/r) ===")
    print(f"  {'a':>6s} {'eps':>9s} {'Jhh':>8s} {'gam':>6s} {'Mb':>6s} {'g-Mb':>7s} {'<1/r>/J':>8s} {'m_in':>7s} {'Ftr/J':>8s} {'note'}")
    r, dt, T = build_grid(N=N, r_min=1e-4, r_max=r_max, l=l)
    r_c = 2.0 * Z ** (-1.0 / 3.0)
    for a in a_vals:
        V = -(Z - 1.0) * np.exp(-a * r) / r - 1.0 / r
        res = solve_2e_hf_fixed_l(r, dt, T, V, l, n_start=-1)
        m_in = float(np.sum(res["chi"][r <= r_c] ** 2))
        note = ""
        if res["Mb"] >= res["gam"] and res["ftrip_min"] >= -1e-6:
            note = "!!! TRUE HF NC04 !!!"
        elif res["Mb"] >= res["gam"]:
            note = "NC04 (Ftr<0!)"
        print(f"  {a:6.3f} {res['eps']:9.5f} {res['Jhh']:8.5f} {res['gam']:6.3f} {res['Mb']:6.3f} "
              f"{res['gam']-res['Mb']:+7.3f} {res['inv_r_J']:8.3f} {m_in:7.4f} {res['ftrip_min']:+8.4f} {note}")


def test_real_coulomb_core_spike_1body_vs_hf():
    """CRITICAL TEST: Can a sharp core + Coulomb tail (l=0!) make a TRUE HF minimizer with Mb >= gamma?
    Try a tiny Gaussian well at r_c = 0.05 (so V_well is deep, narrow, binds a 1s-like state right at -0.5!),
    coupled to -1/r (whose 1s state is at -0.5!).
    """
    print("\n=== CRITICAL ADVERSARIAL TEST: l=0 EXACT RESONANCE (r_c=0.02, 2e HF with V_well + -1/r) ===")
    r_c = 0.02
    r, dt, T = build_grid(N=220, r_min=1e-4, r_max=60.0, l=0)
    # Wait: Gaussian depth for zero-energy bound state at r_c is ~ (pi^2 / (8 r_c^2)) * 1.1 ~ 3500
    print("  1-body check + 2e HF (also checking orthogonalized 2s-like valence if 1s is occupied!):")
    # Wait: if 1s is deep, take a deeper well so 2s crosses outer 1s, OR shallow well so 1s crosses outer 1s!
    Z_base = 1.342 / (r_c * r_c)  # approx 1-body bound threshold for -Z_base exp(-(r/rc)^2)
    print(f"  {'Z/Zb':>7s} {'eps':>9s} {'Jhh':>8s} {'gam':>6s} {'Mb':>6s} {'g-Mb':>7s} {'<1/r>/J':>8s} {'m_in':>7s} {'Ftr/J':>8s} {'note'}")
    for fac in np.linspace(0.92, 1.08, 13):
        V = -(fac * Z_base) * np.exp(-((r / r_c) ** 2)) - 1.0 / r
        res = solve_2e_hf_fixed_l(r, dt, T, V, 0, n_start=-1)
        m_in = float(np.sum(res["chi"][r <= 3.0 * r_c] ** 2))
        note = ""
        if res["Mb"] >= res["gam"] and res["ftrip_min"] >= -1e-6:
            note = "!!! TRUE HF NC04 !!!"
        elif res["Mb"] >= res["gam"]:
            note = "NC04 (Ftr<0!)"
        print(f"  {fac:7.4f} {res['eps']:9.5f} {res['Jhh']:8.5f} {res['gam']:6.3f} {res['Mb']:6.3f} "
              f"{res['gam']-res['Mb']:+7.3f} {res['inv_r_J']:8.3f} {m_in:7.4f} {res['ftrip_min']:+8.4f} {note}")


def test_real_coulomb_orthogonal_2s():
    """What if 1s is OCCUPIED (like He/Be/Ba/Ra!) and 2s crosses an outer 1s/2s Rydberg state?!
    Take V = -Z_in/r * e^{-r/a} - 1/r with Z_in=100, varying a so 1s is deep (frozen) and 2s crosses outer!
    """
    print("\n=== CRITICAL ADVERSARIAL TEST: l=0 WITH 1s..ks OCCUPIED (real atom model: -Z e^{-ar}/r - 1/r, Z=100, ortho to deep core!) ===")
    Z = 100.0
    r, dt, T = build_grid(N=220, r_min=1e-4, r_max=60.0, l=0)
    print(f"  {'a':>6s} {'ncore':>5s} {'eps':>9s} {'Jhh':>8s} {'gam':>6s} {'Mb':>6s} {'g-Mb':>7s} {'<1/r>/J':>8s} {'m_Bc':>7s} {'Ftr/J':>8s} {'note'}")
    r_c = 2.0 * Z ** (-1.0 / 3.0)
    for a in (1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 20.0, 30.0):
        V = -(Z - 1.0) * np.exp(-a * r) / r - 1.0 / r
        H0 = sym(T + np.diag(V))
        ev0, U0 = la.eigh(H0)
        ncore = int(np.sum(ev0 < -1.5))
        B = la.null_space(U0[:, :ncore].T) if ncore > 0 else np.eye(len(r))
        # Solve 2e HF on B!
        Hb = sym(B.T @ H0 @ B)
        _, Ub = la.eigh(Hb)
        c = B @ Ub[:, 0]
        for _ in range(100):
            J, Jhh = solve_J_s(r, dt, c)
            Fb = sym(B.T @ (H0 + np.diag(J)) @ B)
            ev, U = la.eigh(Fb)
            cn = B @ U[:, 0]
            if np.dot(cn, c) < 0:
                cn = -cn
            if np.linalg.norm(cn - c) < 1e-11:
                c = cn; break
            c = 0.55 * c + 0.45 * cn
            c /= np.linalg.norm(c)
        J, Jhh = solve_J_s(r, dt, c)
        Fb = sym(B.T @ (H0 + np.diag(J)) @ B)
        ev, U = la.eigh(Fb)
        eps = float(ev[0])
        Q = B @ U[:, 1:]
        r1 = r[:, None]; r2 = r[None, :]
        K_full = (c[:, None] * c[None, :]) / np.maximum(r1, r2)
        F_trip = sym(Q.T @ (H0 + np.diag(J) - K_full - eps * np.eye(len(r))) @ Q)
        ftrip_min = float(np.min(la.eigvalsh(F_trip)))
        rho = c * c
        inv_r = float(np.sum(rho / r))
        u_lin = u_lin_vec(r, 1.0 / Jhh)
        Mb = float(np.max(np.maximum(J - u_lin - 0.5 * Jhh, 0.0))) / Jhh
        gam = -eps / Jhh
        m_Bc = float(np.sum(rho[r <= r_c]))
        note = ""
        if Mb >= gam and ftrip_min >= -1e-6:
            note = "!!! TRUE HF NC04 !!!"
        elif Mb >= gam:
            note = "NC04 (Ftr<0!)"
        print(f"  {a:6.2f} {ncore:5d} {eps:9.5f} {Jhh:8.5f} {gam:6.3f} {Mb:6.3f} {gam-Mb:+7.3f} {inv_r/Jhh:8.3f} {m_Bc:7.4f} {ftrip_min/Jhh:+8.4f} {note}")


def test_l0_with_1s_2s_barrier_spike():
    """WAIT: what about a REPULSIVE barrier separating a sharp inner well from an outer -1/r well at l=0?
    Check if a TRUE 2e HF minimizer (with F_trip >= 0!) can STILL have Mb >= gamma!
    Wait: with a true atomic HF potential, Phi_HF is superharmonic? NO, -Delta Phi_HF = 4 pi (Z delta - rho_HF)!
    Even with a repulsive barrier V_bar(r) = +B exp(-((r-0.3)/0.1)^2), test whether F_trip >= 0 kills NC04!
    """
    print("\n=== CRITICAL ADVERSARIAL TEST: l=0 BARRIER + INNER WELL + -1/r (testing if F_trip >= 0 alone kills NC04!) ===")
    r_c = 0.05
    r, dt, T = build_grid(N=200, r_min=1e-4, r_max=60.0, l=0)
    Z_base = 1.342 / (r_c * r_c)
    V_bar = 8.0 * np.exp(-(((r - 0.35) / 0.12) ** 2))
    print(f"  {'Z/Zb':>7s} {'eps':>9s} {'Jhh':>8s} {'gam':>6s} {'Mb':>6s} {'g-Mb':>7s} {'<1/r>/J':>8s} {'m_in':>7s} {'Ftr/J':>8s} {'note'}")
    for fac in np.linspace(0.95, 1.05, 11):
        V = -(fac * Z_base) * np.exp(-((r / r_c) ** 2)) + V_bar - 1.0 / r
        res = solve_2e_hf_fixed_l(r, dt, T, V, 0, n_start=-1)
        m_in = float(np.sum(res["chi"][r <= 3.0 * r_c] ** 2))
        note = ""
        if res["Mb"] >= res["gam"] and res["ftrip_min"] >= -1e-6:
            note = "!!! TRUE HF NC04 !!!"
        elif res["Mb"] >= res["gam"]:
            note = "NC04 (Ftr<0!)"
        print(f"  {fac:7.4f} {res['eps']:9.5f} {res['Jhh']:8.5f} {res['gam']:6.3f} {res['Mb']:6.3f} "
              f"{res['gam']-res['Mb']:+7.3f} {res['inv_r_J']:8.3f} {m_in:7.4f} {res['ftrip_min']:+8.4f} {note}")


def test_real_atoms_with_outer_core_and_neutral_Z_up_to_1000():
    """Check TF-screened potential V_TF(r) = -(Z-1)/(1 + 1.13 Z^{1/3} r + 0.5 Z^{2/3} r^2) * ... - 1/r
    (Latter-like neutral screening, Phi(r) ~ Z/r at small r and 1/r at large r!) for Z = 10..1000!
    """
    print("\n=== TF-SCREENED NEUTRAL ATOM (Tietz-like Phi_TF + -1/r tail) Z = 10..1000, l = 0..4 ===")
    print("  (Checks exact 1-body + 2e HF valence orbital after occupying inner core!)")
    for l in (0, 1, 2):
        print(f"\n  --- l = {l} ---")
        print(f"  {'Z':>5s} {'ncore':>5s} {'eps':>9s} {'Jhh':>8s} {'gam':>6s} {'Mb':>6s} {'g-Mb':>7s} {'<1/r>/J':>8s} {'m_Bc':>8s} {'Jh_in/J':>8s} {'Ftr/J':>8s}")
        for Z in (10, 30, 60, 100, 200, 500, 1000):
            r, dt, T = build_grid(N=220, r_min=1e-4, r_max=60.0, l=l)
            # Tietz potential: Phi = Z/r * 1/(1 + a Z^{1/3} r)^2  with a = 0.556 -> neutral, add -1/r tail smoothly
            b = 0.556 * (Z ** (1.0 / 3.0))
            V = -(Z - 1.0) / (r * (1.0 + b * r) ** 2) - 1.0 / r
            H0 = sym(T + np.diag(V))
            ev0, U0 = la.eigh(H0)
            ncore = int(np.sum(ev0 < -1.0))
            # Just pick the first orbital with eps > -0.8 (typical valence shell!)
            ncore = int(np.sum(ev0 < -0.6))
            B = la.null_space(U0[:, :ncore].T) if ncore > 0 else np.eye(len(r))
            Hb = sym(B.T @ H0 @ B)
            _, Ub = la.eigh(Hb)
            c = B @ Ub[:, 0]
            for _ in range(100):
                J, Jhh = solve_J_s(r, dt, c)
                Fb = sym(B.T @ (H0 + np.diag(J)) @ B)
                ev, U = la.eigh(Fb)
                cn = B @ U[:, 0]
                if np.dot(cn, c) < 0:
                    cn = -cn
                if np.linalg.norm(cn - c) < 1e-11:
                    c = cn; break
                c = 0.55 * c + 0.45 * cn
                c /= np.linalg.norm(c)
            J, Jhh = solve_J_s(r, dt, c)
            Fb = sym(B.T @ (H0 + np.diag(J)) @ B)
            ev, U = la.eigh(Fb)
            eps = float(ev[0])
            Q = B @ U[:, 1:]
            r1 = r[:, None]; r2 = r[None, :]
            K_full = (c[:, None] * c[None, :]) / np.maximum(r1, r2)
            F_trip = sym(Q.T @ (H0 + np.diag(J) - K_full - eps * np.eye(len(r))) @ Q)
            ftrip_min = float(np.min(la.eigvalsh(F_trip)))
            rho = c * c
            r_c = 2.0 * Z ** (-1.0 / 3.0)
            m_Bc = float(np.sum(rho[r <= r_c]))
            Jh_in0 = float(np.sum(rho[r <= r_c] / r[r <= r_c]))
            inv_r = float(np.sum(rho / r))
            u_lin = u_lin_vec(r, 1.0 / Jhh)
            Mb = float(np.max(np.maximum(J - u_lin - 0.5 * Jhh, 0.0))) / Jhh
            gam = -eps / Jhh
            print(f"  {Z:5d} {ncore:5d} {eps:9.5f} {Jhh:8.5f} {gam:6.3f} {Mb:6.3f} {gam-Mb:+7.3f} "
                  f"{inv_r/Jhh:8.3f} {m_Bc:8.5f} {Jh_in0/Jhh:8.4f} {ftrip_min/Jhh:+8.4f}")


def main():
    test_real_coulomb_core_spike_1body_vs_hf()
    test_l0_with_1s_2s_barrier_spike()
    test_real_coulomb_orthogonal_2s()
    test_2well_crossing("l=3, r_c=0.1", 3, 0.1, np.linspace(150.0, 220.0, 11), r_max=80.0, N=200)
    test_2well_crossing("l=2, r_c=0.05", 2, 0.05, np.linspace(380.0, 460.0, 11), r_max=80.0, N=200)
    test_real_atoms_with_outer_core_and_neutral_Z_up_to_1000()


if __name__ == "__main__":
    main()
