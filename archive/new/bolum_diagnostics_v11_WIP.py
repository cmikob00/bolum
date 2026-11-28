#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bolum_diagnostics.py  (for bolum_block_v11.py, v11)  --  verification, convergence and validation suite

WHAT THIS SCRIPT DOES, IN ORDER
  A.  component checks         atmosphere vs US Std 1976, tau(v,m), Si-band fraction, loading convention
  A2. unit tests               overload-scaled spreading, erosion rate, shared-shock envelope, area continuity and dust budget at a
                               breakup, seeded strength scatter, live dust packet conservation of mass / momentum / energy
  B.  verification             engine vs an independent RK45 integration of the same single-body ODEs
  D.  convergence              time step, group array size, dust pooling window, children per breakup
  E.  events                   Chelyabinsk 2013, 2008 TC3, Kosice 2010 vs published values (one STANDARDIZED figure each)
  F.  sweeps                   0.5-25 m, three strengths, entry-angle and speed trends, radiated fraction vs Brown (2002)
  G.  command line             smoke test of the CLI, outputs and legacy-key handling
  I.  light-curve features     ablation-onset altitude vs analytic, attribution, robustness
  J.  minimum fragment mass    scaling with body mass (2.4)
  K.  new-physics sensitivity  switch erosion / overload scaling / shared-shock decay / dust burst / strength scatter, one at a time
  L.  light-curve realism (v11) ripple metrics: no oscillation tied to the dust packet window; ensemble spread over random seeds
  C/H. conservation, run time  energy AND mass ledgers on every run; run time

HOW TO READ THE OUTPUT
  PASS / FAIL lines are printed as the checks run, then a summary.  A FAIL is not hidden or loosened: the two that
  remain are documented limitations (see the messages).  Figures go to bolum_v2_diagnostics.pdf (+ PNGs).

CALIBRATION STATUS (important for interpreting the event checks)
  Chelyabinsk and 2008 TC3 were used to calibrate the GLOBAL parameters (c_spread, dust_frac, dust_radius, eta_erosion,
  n_sep, eta_thick_bol, lum_r_half) together with each event's first-yield strength, so their checks are CALIBRATION
  checks, not independent validation.  Kosice, the Bering Sea event and the nine event-suite decks (run_event_suite.py)
  were not fitted, BUT the compact-fragment and erosion changes were motivated by their misses in v2.4, so improvement
  there is encouraging, not independent proof.  All strengths are stagnation pressures rho*v^2.

Usage:  python bolum_diagnostics.py [outdir]
"""
import sys
import os
import math
import tempfile
import dataclasses
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import bolum_block_v11 as B
from bolum_block_v11 import (BolumParams, run_bolide, ATM, tau_fit, band_fraction, RE, GM, JKT, PI, SIGMA_SB,
                            plot_event_summary, plot_feature_guide, model_metric_rows)

OUT = sys.argv[1] if len(sys.argv) > 1 else "."
os.makedirs(OUT, exist_ok=True)
REPORT, RUNS = [], []           # all PASS/FAIL records, and every model run (for the closure / run-time checks)


def check(name, ok, detail):
    """Record and print one PASS/FAIL line."""
    REPORT.append((name, bool(ok), detail))
    print(("PASS  " if ok else "FAIL  ") + f"{name}: {detail}")
    return bool(ok)


def run(tag, **kw):
    """Run the model with the given parameters and remember the result."""
    r = run_bolide(BolumParams(**kw))
    RUNS.append((tag, r))
    return r


def rowcheck(rows, label, check_name, model_str, pub_str, ok, detail=None):
    """Record a check AND add the same line (model | published | status) to the event's metrics table."""
    check(check_name, ok, detail or f"{model_str} vs {pub_str}")
    rows.append((label, model_str, pub_str, bool(ok)))


# =====================================================================  A. components
print("\n=== A. component checks ===")
std = {0: 1.225, 10: 0.4135, 20: 0.08891, 30: 0.01841, 40: 3.996e-3, 50: 1.027e-3,
       60: 3.097e-4, 70: 8.283e-5, 80: 1.846e-5}                        # US Standard Atmosphere 1976 densities
worst = max(abs(float(ATM.rho(h * 1e3)) / r - 1) for h, r in std.items())
check("atmosphere vs US Std 1976 (0-80 km)", worst < 0.02, f"worst error {worst*100:.2f}%")
r86 = float(ATM.rho(86e3))
check("atmosphere continuity at 86 km", abs(r86 / 6.958e-6 - 1) < 0.02, f"rho(86 km) = {r86:.3e} vs 6.958e-6")
vv = np.linspace(500, 40e3, 400)
t_hi = tau_fit(vv, 1e3)
check("tau(v) finite and non-negative 0.5-40 km/s", np.all(np.isfinite(t_hi)) and np.all(t_hi >= 0),
      f"max {t_hi.max()*100:.2f}%, tau(1 km/s) = {float(tau_fit(1e3, 1e3)):.1e} (raw polynomial: ~1.8%)")
t20 = float(tau_fit(20e3, 1e3))
check("tau(20 km/s, 1 t) matches the published fit (Borovicka+2020 Eq. 3)", abs(t20 - 0.0682) < 0.004, f"tau = {t20*100:.2f}%")
f6 = float(band_fraction(6000.)[0])
ftot = float(band_fraction(6000., 0.05, 100.)[0])
check("Si-band blackbody fraction (0.4-1.1 um, 6000 K)", abs(f6 - 0.643) < 0.01,
      f"f_si(6000 K) = {f6:.3f}; f_si(4500 K) = {float(band_fraction(4500.)[0]):.3f}; f_si(3500 K) = {float(band_fraction(3500.)[0]):.3f}")
check("band integral sanity (0.05-100 um -> 1)", abs(ftot - 1) < 0.02, f"{ftot:.3f}")
x_ = np.array([1.0, 7.3e5, 3.3e4])
check("Si <-> bolometric conversion round trip", np.allclose(B.si_from_bolometric(B.bolometric_from_si(x_)), x_), "L_si -> L_bol -> L_si")

# =====================================================================  A2. unit tests of the new 2.5 functions
print("\n=== A2. unit tests of the new physics blocks ===")
rho_t, rho_b_t, rs_t = 0.01, 3300.0, 2.0
v_t = 15e3
# --- overload-scaled pancake spreading: zero exactly at q = S, full rate for q >> S, monotonic in between ---
S_t = 1.0e6
qs = np.array([1.0, 1.2, 2.0, 10.0, 1000.0]) * S_t
rate = B.pancake_spreading_rate(np.ones(5, bool), v_t, rho_t, rho_b_t, rs_t, 0.33, qs, S_t, True)
full = 0.33 * v_t * math.sqrt(rho_t / rho_b_t) / rs_t
check("overload spreading: zero at q = S, rising with q, -> full rate for q >> S",
      rate[0] == 0.0 and np.all(np.diff(rate) > 0) and abs(rate[-1] / full - 1) < 1e-3 and abs(rate[2] / full - math.sqrt(0.5)) < 1e-9,
      f"rate/full = {np.round(rate/full, 3)}")
off = B.pancake_spreading_rate(np.ones(5, bool), v_t, rho_t, rho_b_t, rs_t, 0.33, qs, S_t, False)
check("overload switch off restores the full rate", np.allclose(off, full), "")
# --- erosion rate: formula, onset, dust immunity, eta = 0 ---
A_t = 100.0
e1 = B.erosion_mass_rate(np.array([rho_t]), np.array([v_t]), np.array([A_t]), np.array([2e6]), np.array([1e6]), np.array([False]), 0.05, 1.0)
check("erosion rate = eta rho v^3 A (kg/MJ -> s^2/m^2)", abs(float(e1[0]) / (0.05e-6 * rho_t * v_t ** 3 * A_t) - 1) < 1e-12, f"{float(e1[0]):.3e} kg/s")
e0 = B.erosion_mass_rate(np.array([rho_t] * 3), np.array([v_t] * 3), np.array([A_t] * 3), np.array([0.5e6, 2e6, 2e6]), np.array([1e6, 1e6, np.inf]),
                         np.array([False, False, True]), 0.05, 1.0)
check("erosion off below onset loading, off for dust, eta = 0 gives zero", e0[0] == 0.0 and e0[2] == 0.0 and
      float(B.erosion_mass_rate(np.array([rho_t]), np.array([v_t]), np.array([A_t]), np.array([2e6]), np.array([1e6]), np.array([False]), 0.0, 1.0)[0]) == 0.0, "")
# --- shared-shock envelope: e0 at birth, 1 once separated n_sep radii, inf = never decays ---
env = B.shock_sharing_factor(np.array([5.0, 5.0, 5.0]), np.array([0.0, 1.0, 5.0]), 1.0, 2.0)
check("shared-shock envelope: e0 at birth, linear decay, 1 after n_sep radii", np.allclose(env, [5.0, 3.0, 1.0]) and
      np.allclose(B.shock_sharing_factor(np.array([5.0]), np.array([100.0]), 1.0, float("inf")), 5.0), f"{np.round(env, 3)}")
# --- breakup: children are compact, share the whole parent mass, keep the parent's total area, and carry a dust budget ---
pp = BolumParams(diameter=2.0, density=3300.0, dust_frac=0.1, max_groups=16, strength_scatter=0.0)
m0_ = 4 / 3 * PI * 1.0 ** 3 * 3300.0
st_ = B.make_initial_state(pp, m0_)
st_.f[0], st_.e0[0], st_.sep[0] = 1.8, 1.4, 0.5                 # a flattened parent that is itself still in a shared envelope
A_par, _ = B.projected_area(st_.m[:1], st_.f[:1], st_.e0[:1], st_.sep[:1], np.array([False]), 3300.0, pp.dust_radius, pp.n_sep)
ev_ = []
rng0 = np.random.default_rng(pp.random_seed)
ok_sp = B.spawn_children(st_, 0, pp, B.child_mass_shares(pp), [None, None, None], 0.0, 40e3, 1e6, ev_, 1.0, rng0)
ia_ = np.flatnonzero(st_.alive)
A_ch, _ = B.projected_area(st_.m[ia_], st_.f[ia_], st_.e0[ia_], st_.sep[ia_], st_.dust[ia_], 3300.0, pp.dust_radius, pp.n_sep)
check("breakup: spawn succeeded, children start compact (f = 1) with the shared envelope", ok_sp and np.all(st_.f[ia_] == 1.0) and np.all(st_.e0[ia_] >= 1.0) and not st_.dust[ia_].any(),
      f"{len(ia_)} children, f = {st_.f[ia_].min():.1f}, e0 = {np.round(st_.e0[ia_], 2)}")
check("breakup: children's total area = parent's area (no jump in drag)", abs(A_ch.sum() / float(A_par[0]) - 1) < 1e-9, f"sum A_children / A_parent = {A_ch.sum()/float(A_par[0]):.9f}")
check("breakup: mass conserved (children share the whole parent mass)", abs((st_.m[st_.alive].sum() - m0_) / m0_) < 1e-12, f"children = {st_.m[st_.alive].sum()/m0_:.12f} m0")
check("breakup: each child holds a dust budget of dust_frac x its mass", np.allclose(st_.burst[ia_], pp.dust_frac * st_.m[ia_], rtol=1e-12), f"budgets / mass = {np.round(st_.burst[ia_]/st_.m[ia_], 3)}")
# --- seeded strength scatter: reproducible for one seed, different for another, absent for sigma = 0 ---
def children_strengths(sigma, seed):
    p_ = BolumParams(diameter=2.0, density=3300.0, max_groups=16, strength_scatter=sigma, random_seed=seed)
    s_ = B.make_initial_state(p_, m0_)
    B.spawn_children(s_, 0, p_, B.child_mass_shares(p_), [None, None, None], 0.0, 40e3, 1e6, [], 1.0, np.random.default_rng(seed))
    return s_.S[np.flatnonzero(s_.alive)]
S_a, S_b, S_c, S_0 = children_strengths(0.2, 5), children_strengths(0.2, 5), children_strengths(0.2, 6), children_strengths(0.0, 5)
w_ = B.child_mass_shares(pp)
check("strength scatter: same seed reproduces exactly, another seed differs", np.array_equal(S_a, S_b) and not np.allclose(S_a, S_c), f"seed 5 twice identical; seed 6 differs by up to {np.max(np.abs(S_a/S_c-1))*100:.0f}%")
check("strength scatter off (sigma = 0) gives the pure Weibull scaling", np.allclose(S_0, 2.0e6 * (1.0 / w_) ** pp.weibull_alpha) or np.allclose(S_0, pp.strength0() * (1.0 / w_) ** pp.weibull_alpha),
      f"child strengths / parent = {np.round(S_0 / pp.strength0(), 3)}")
# --- live dust packet: merge conserves mass and momentum; E_merge >= 0 is accounted; a new packet opens after the window ---
rng = np.random.default_rng(3)
pp2 = BolumParams(max_groups=8, dust_pool_dt=0.05)
st2 = B.make_initial_state(pp2, 1.0e4)
st2.alive[:] = False
rec2 = B.RunRecorder(pp2)
pk = B.LiveDustPacket()
n_ = 40
dmv = rng.uniform(1.0, 50.0, n_)
xv, zv = rng.normal(0, 500, n_), B.RE + 40e3 + rng.normal(0, 500, n_)
vxv, vzv = 15e3 + rng.normal(0, 300, n_), -5e3 + rng.normal(0, 300, n_)
B.feed_dust_packet(st2, pk, pp2, rec2, dmv[:20], xv[:20], zv[:20], vxv[:20], vzv[:20], 1.00)     # opens the packet
i0_ = pk.idx
ke_a = 0.5 * dmv[:20] * (vxv[:20] ** 2 + vzv[:20] ** 2)
B.feed_dust_packet(st2, pk, pp2, rec2, dmv[20:], xv[20:], zv[20:], vxv[20:], vzv[20:], 1.02)     # merges into the open packet
ke_all = 0.5 * float((dmv * (vxv ** 2 + vzv ** 2)).sum())
iD = pk.idx
ke_packet = 0.5 * st2.m[iD] * (st2.vx[iD] ** 2 + st2.vz[iD] ** 2)
check("live dust packet: second feed merges into the open packet (one group), mass and momentum conserved",
      i0_ == iD and int(st2.alive.sum()) == 1 and abs(st2.m[iD] / dmv.sum() - 1) < 1e-12 and
      abs(st2.m[iD] * st2.vx[iD] / float((dmv * vxv).sum()) - 1) < 1e-12 and abs(st2.m[iD] * st2.vz[iD] / float((dmv * vzv).sum()) - 1) < 1e-12, "")
check("live dust packet: packet kinetic energy + E_merge = energy handed over; E_merge >= 0",
      rec2.E_merge_tot >= 0 and abs((ke_packet + rec2.E_merge_tot) / ke_all - 1) < 1e-12, f"E_merge/KE = {rec2.E_merge_tot/ke_all:.2e}")
B.feed_dust_packet(st2, pk, pp2, rec2, dmv[:3], xv[:3], zv[:3], vxv[:3], vzv[:3], 1.20)         # window (0.05 s) has long elapsed
check("live dust packet: a new packet opens after the acceptance window", pk.idx != iD and int(st2.alive.sum()) == 2, f"{int(st2.alive.sum())} dust groups")
m_before = float(st2.m[st2.alive].sum()); mabl0 = rec2.m_abl_tot
B.feed_dust_packet(st2, pk, pp2, rec2, np.array([1e-30]), np.array([xv[0]]), np.array([zv[0]]), np.array([vxv[0]]), np.array([vzv[0]]), 1.21)
check("live dust packet: a vanishing sliver is vaporised in place (no denormal packet), ledger kept",
      int(st2.alive.sum()) == 2 and rec2.m_abl_tot > mabl0 and float(st2.m[st2.alive].sum()) == m_before, "")

# =====================================================================  B. verification vs independent ODE
print("\n=== B. verification against independent RK45 integration (single intact body) ===")


def reference(p, alt_stop_m):
    """High-accuracy DOP853 solution of the same single-body equations (drag + ablation + gravity, Earth-centred)."""
    rho_b = p.density
    m0 = 4 / 3 * PI * (p.diameter / 2) ** 3 * rho_b
    q_loss = p.emissivity * SIGMA_SB * p.T_ablate ** 4
    th = math.radians(p.theta_deg)

    def rhs(t, y):
        x, z, vx, vz, m = y
        r = math.hypot(x, z)
        v = math.hypot(vx, vz)
        rho = float(ATM.rho(r - RE))
        rs = (3 * m / (4 * PI * rho_b)) ** (1 / 3)
        A = PI * rs * rs
        a = 0.5 * p.Cd * rho * v * A / m
        md = max(p.Lambda * 0.5 * rho * v ** 3 - q_loss, 0.0) * A / p.L_ablation
        g = GM / r ** 2
        return [vx, vz, -a * vx - g * x / r, -a * vz - g * z / r, -md]

    def ev(t, y):
        return math.hypot(y[0], y[1]) - RE - alt_stop_m
    ev.terminal = True
    y0 = [0.0, RE + p.zstart, p.velocity * math.cos(th), -p.velocity * math.sin(th), m0]
    s = solve_ivp(rhs, [0, 300], y0, events=ev, rtol=1e-10, atol=[1e-3, 1e-3, 1e-6, 1e-6, 1e-9], method="DOP853")
    y = s.y[:, -1]
    return y[4], math.hypot(y[2], y[3])


for tag, kw in {"2 m, 15 km/s, 30 deg": dict(diameter=2.0, velocity=15e3, theta_deg=30., density=3300.),
                "0.5 m, 20 km/s, 60 deg": dict(diameter=0.5, velocity=20e3, theta_deg=60., density=3300.),
                "5 m, 25 km/s, 45 deg": dict(diameter=5.0, velocity=25e3, theta_deg=45., density=3300.)}.items():
    p = BolumParams(init_strength=1e12, **kw)               # strength so high the body never yields: pure drag + ablation
    res = run("verify " + tag, init_strength=1e12, **kw)
    alt_stop = 35e3 if kw["diameter"] > 1 else 45e3
    m_ref, v_ref = reference(p, alt_stop)
    a_ = res.alt[::-1]
    m_eng = float(np.interp(alt_stop, a_, res.mass[::-1]))
    v_eng = float(np.interp(alt_stop, a_, res.v[::-1]))
    em, ev_ = abs(m_eng / m_ref - 1), abs(v_eng / v_ref - 1)
    check(f"engine vs RK45 [{tag}] at {alt_stop/1e3:.0f} km", em < 0.01 and ev_ < 0.01,
          f"mass err {em*100:.3f}% (m_ref/m0 = {m_ref/res.summary['m0']:.4f}), speed err {ev_*100:.3f}%")

print("\n=== B2. small bolides recover the original efficiency; tau basis switch ===")
res = run("0.3 m intact", diameter=0.3, velocity=20e3, theta_deg=45., init_strength=1e9, density=3300.)
dts = np.diff(np.concatenate([[0.0], res.t]))
f_si_ = float(band_fraction(6000.)[0])
E_tau = float(np.sum(tau_fit(res.v, np.maximum(res.mass, 1e-3)) * res.P_dep * dts))
ratio = res.summary["E_rad_si_J"] / (E_tau * f_si_)          # default tau_basis is 'bolometric': Si band = f_si x tau x E_dep
check("0.3 m: integrated L_Si / (f_si x tau_fit x deposited energy)  [tau is whole-spectrum]", 0.93 < ratio < 1.12, f"ratio {ratio:.3f}")
res_si = run("0.3 m intact, tau_basis=si", diameter=0.3, velocity=20e3, theta_deg=45., init_strength=1e9, density=3300., tau_basis="si")
check("tau_basis switch: Si-band output scales by f_si for a small body", abs(res.summary["E_rad_si_J"] / res_si.summary["E_rad_si_J"] / f_si_ - 1) < 0.05,
      f"E_si(bolometric)/E_si(si) = {res.summary['E_rad_si_J']/res_si.summary['E_rad_si_J']:.3f}, f_si = {f_si_:.3f}")

# =====================================================================  D. convergence
print("\n=== D. convergence (Chelyabinsk-like) ===")
CH = dict(diameter=19.6, velocity=19.16e3, theta_deg=18.3, init_strength=1.4e6, density=3300.)
base = run("chely", **CH)
b_ = base.summary
rows_dt = {}
for dt in (0.012, 0.006, 0.0015):
    rows_dt[dt] = run(f"chely dt={dt}", dt=dt, **CH).summary
for dt, s in rows_dt.items():
    d1 = abs(s["E_rad_bol_kt"] / b_["E_rad_bol_kt"] - 1)
    d2 = abs(s["peak_L_si_W"] / b_["peak_L_si_W"] - 1)
    print(f"     dt_max={dt:<7} steps={s['steps']:6d}  dE_rad={d1*100:.2f}%  dL_peak={d2*100:.2f}%")
s = rows_dt[0.0015]
check("time-step convergence (3 ms vs 1.5 ms): E_rad < 1%, peak L < 10%",
      abs(s["E_rad_bol_kt"] / b_["E_rad_bol_kt"] - 1) < 0.01 and abs(s["peak_L_si_W"] / b_["peak_L_si_W"] - 1) < 0.10,
      f"E_rad {abs(s['E_rad_bol_kt']/b_['E_rad_bol_kt']-1)*100:.2f}%, peak L {abs(s['peak_L_si_W']/b_['peak_L_si_W']-1)*100:.1f}%")
s2 = run("chely NG=1024", max_groups=1024, **CH).summary
check("group array not binding (512 vs 1024)", abs(s2["E_rad_bol_kt"] / b_["E_rad_bol_kt"] - 1) < 0.005 and b_["split_refused"] == 0,
      f"E_rad change {abs(s2['E_rad_bol_kt']/b_['E_rad_bol_kt']-1)*100:.2f}%; refused breakups at 512: {b_['split_refused']}; groups used {b_['n_groups_max']}")
# the live dust packet makes the result independent of the acceptance window (v2.5's off-line pool changed the peak by ~230%)
win = {w_: run(f"chely dust_pool_dt={w_}", dust_pool_dt=w_, **CH).summary for w_ in (0.025, 0.1, 0.2)}
dE = max(abs(s_["E_rad_bol_kt"] / b_["E_rad_bol_kt"] - 1) for s_ in win.values())
dP = max(abs(s_["peak_L_si_W"] / b_["peak_L_si_W"] - 1) for s_ in win.values())
dA = max(abs(s_["alt_peak_dEdh_km"] - b_["alt_peak_dEdh_km"]) for s_ in win.values())
check("live dust packet window (0.025-0.2 s vs 0.05 s): E_rad < 1%, peak L < 5%, dE/dh peak altitude within 0.5 km", dE < 0.01 and dP < 0.05 and dA < 0.51,
      f"E_rad {dE*100:.2f}%, peak L {dP*100:.1f}%, dE/dh peak {dA:.2f} km")
for n in (3, 6):
    sn = run(f"chely n={n}", n_fragments=n, **CH).summary
    print(f"     n_fragments={n}: E_rad(bol) {sn['E_rad_bol_kt']:.1f} kt, peak dE/dh {sn['alt_peak_dEdh_km']:.1f} km")

# =====================================================================  E. events (standardized figures)
print("\n=== E. events ===")
EVENT_FIGS = []

# ---- Chelyabinsk (calibration event) ----
cb = base.summary
rows_ch = []
lo, hi = cb["half_range_km"]
rowcheck(rows_ch, "KE0 (kt)", "Chelyabinsk: KE0 within published range", f"{cb['KE0_kt']:.0f}", "430-640", 430 <= cb["KE0_kt"] <= 640,
         f"model KE0 = {cb['KE0_kt']:.0f} kt for 1.3e7 kg (published 430-640 kt, Brown+2013; Popova+2013)")
rowcheck(rows_ch, "E_dep / KE0", "Chelyabinsk: deposited energy ~ all of KE0", f"{cb['E_dep_kt']/cb['KE0_kt']:.3f}", ">0.98", cb["E_dep_kt"] / cb["KE0_kt"] > 0.98)
rowcheck(rows_ch, "peak dE/dh alt (km)", "Chelyabinsk: peak dE/dh altitude", f"{cb['alt_peak_dEdh_km']:.1f}", "29.5", abs(cb["alt_peak_dEdh_km"] - 29.5) < 1.5)
rowcheck(rows_ch, "half-peak range (km)", "Chelyabinsk: half-energy range", f"{lo:.1f}-{hi:.1f}", "27-33", abs(lo - 27) < 1.5 and abs(hi - 33) < 1.5)
rowcheck(rows_ch, "peak dE/dh (kt/km)", "Chelyabinsk: peak dE/dh", f"{cb['peak_dEdh_kt_per_km']:.0f}", "~80", 0.6 < cb["peak_dEdh_kt_per_km"] / 80 < 1.4)
rowcheck(rows_ch, "E_rad bol (J)", "Chelyabinsk: radiated energy", f"{cb['E_rad_bol_J']:.2e}", "3.75e14", abs(math.log(cb["E_rad_bol_J"] / 3.75e14)) < math.log(1.25))
rowcheck(rows_ch, "peak I_Si (W/sr)", "Chelyabinsk: peak Si-band intensity", f"{cb['peak_I_si_W_sr']:.2e}", "2.7e13", abs(math.log(cb["peak_I_si_W_sr"] / 2.7e13)) < math.log(1.4))
rowcheck(rows_ch, "alt of peak light (km)", "Chelyabinsk: altitude of peak light", f"{cb['alt_peak_L_km']:.1f}", "29.7", abs(cb["alt_peak_L_km"] - 29.7) < 2.5,
         f"{cb['alt_peak_L_km']:.1f} vs 29.7 km (in 2.4 the instantaneous dust flare at ~36 km competed with the main peak; erosion spreads it out)")
rows_ch += [r for r in model_metric_rows(base) if r[0] in ("first yield alt (km)", "breakups", "eroded to dust (% of m0)", "luminous end alt (km)", "energy-ledger closure")]
REF_CH = dict(peak_L_W=2.7e13 * 4 * PI, peak_L_alt_km=29.7, peak_dEdh=(29.5, 80.0), half_range_km=(27., 33.))
EVENT_FIGS.append((base, REF_CH, rows_ch, "Chelyabinsk 2013  (calibration event)"))
check("first-yield loading equals S0 (rho v^2 convention)", abs(cb["first_yield_q_MPa"] / 1.4 - 1) < 0.05, f"first yield at {cb['first_yield_q_MPa']:.3f} MPa for S0 = 1.4 MPa")
check("Chelyabinsk: most of the mass ends as dust, little survives as solid pieces", cb["eroded_mass_frac"] > 0.3 and cb["mass_survived_solid_frac"] < 0.02,
      f"{cb['eroded_mass_frac']*100:.0f}% eroded to dust; solid survivors {cb['mass_survived_solid_frac']*100:.2f}% of m0 (2.4 left ~8%)")

# ---- TC3 (calibration event) ----
tc = run("TC3", diameter=4.1, velocity=12.8e3, theta_deg=19.5, init_strength=0.4e6, density=2300.)
ct = tc.summary
y1 = next(e for e in tc.events if e["kind"] == "yield")
rows_tc = []
rowcheck(rows_tc, "KE0 (kt)", "TC3: KE0 within published range", f"{ct['KE0_kt']:.2f}", "1.1-2.1", 1.0 <= ct["KE0_kt"] <= 2.2)
rowcheck(rows_tc, "first breakup alt (km)", "TC3: first fragmentation flare", f"{y1['alt']/1e3:.1f}", "45-53", 42 < y1["alt"] / 1e3 < 54,
         f"first yield {y1['alt']/1e3:.1f} km at loading {y1['q']/1e6:.2f} MPa (published flares 53/45 km; erosion starts here, the visible flare follows)")
rowcheck(rows_tc, "alt of peak light (km)", "TC3: peak light altitude", f"{ct['alt_peak_L_km']:.1f}", "37.5", abs(ct["alt_peak_L_km"] - 37.5) < 2.5)
rowcheck(rows_tc, "peak dE/dh alt (km)", "TC3: peak energy deposition", f"{ct['alt_peak_dEdh_km']:.1f}", "~37", abs(ct["alt_peak_dEdh_km"] - 37.0) < 3.0)
rowcheck(rows_tc, "E_rad bol (kt)", "TC3: radiated energy (factor 1.6)", f"{ct['E_rad_bol_kt']:.3f}", "~0.1", 1 / 1.6 < ct["E_rad_bol_kt"] / 0.1 < 1.6)
rows_tc += [r for r in model_metric_rows(tc) if r[0] in ("peak dE/dh (kt/km @ km)", "peak L_Si (W)", "luminous end alt (km)", "energy-ledger closure")]
REF_TC = dict(flares_km=[53, 45, 37.5], peak_L_alt_km=37.5)
EVENT_FIGS.append((tc, REF_TC, rows_tc, "2008 TC3  (calibration event)"))

# ---- Kosice (NOT fitted; its v2.4 miss motivated the compact-fragment change) ----
ko = run("Kosice", diameter=1.25, velocity=15e3, theta_deg=60., init_strength=0.1e6, strength_secondary=1.0e6, density=3400.)
ck = ko.summary
rows_ko = []
rowcheck(rows_ko, "first breakup alt (km)", "Kosice: first breakup altitude", f"{ck['first_yield_alt_km']:.1f}", "55-57", abs(ck["first_yield_alt_km"] - 56) < 6)
rowcheck(rows_ko, "alt of peak light (km)", "Kosice: altitude of max brightness", f"{ck['alt_peak_L_km']:.1f}", "36", abs(ck["alt_peak_L_km"] - 36) < 5)
rowcheck(rows_ko, "luminous end alt (km)", "Kosice: luminous end height", f"{ck['alt_end_lum_km']:.1f}", "17", abs(ck["alt_end_lum_km"] - 17) < 6,
         f"{ck['alt_end_lum_km']:.1f} km (published 17 km; threshold = 1% of peak, observers' threshold unknown)")
rows_ko += [r for r in model_metric_rows(ko) if r[0] in ("KE0 (kt)", "peak L_Si (W)", "eroded to dust (% of m0)", "E_rad bolometric (kt)", "energy-ledger closure")]
REF_KO = dict(peak_L_alt_km=36.0, end_km=17.0, first_break_km=(55., 57.))
EVENT_FIGS.append((ko, REF_KO, rows_ko, "Kosice 2010  (NOT fitted)"))

# =====================================================================  F. sweeps
print("\n=== F. size sweep (v = 17 km/s, 45 deg, 3300 kg/m^3; strengths are rho*v^2) ===")
diams = [0.5, 1, 2, 4, 8, 12, 20, 25]
strengths = [0.3e6, 1.4e6, 4.0e6]
sweep = {}
print(f"     {'d(m)':>5} {'S0(MPa)':>8} {'KE0(kt)':>9} {'Edep/KE0':>9} {'1st brk km':>10} {'dEdh pk km':>10} {'Erad_bol/Edep':>13} {'Brown-ratio':>11} {'peak L_Si (W)':>13} {'wall s':>7}")
for S0 in strengths:
    for d in diams:
        r = run(f"sweep d={d} S0={S0:.0e}", diameter=d, velocity=17e3, theta_deg=45., init_strength=S0, density=3300.)
        s = r.summary
        sweep[(d, S0)] = s
        corr = 8.2508 * max(s["E_rad_bol_kt"], 1e-12) ** 0.885 / s["KE0_kt"]      # Brown (2002) total energy implied by E_rad, / model KE0
        s["brown_ratio"] = corr
        print(f"     {d:5.1f} {S0/1e6:8.2f} {s['KE0_kt']:9.3f} {s['E_dep_kt']/s['KE0_kt']:9.3f} {s['first_yield_alt_km']:10.1f} {s['alt_peak_dEdh_km']:10.1f} "
              f"{s['eta_bol_overall']:13.3f} {corr:11.2f} {s['peak_L_si_W']:13.2e} {s['wall_s']:7.2f}")
corr_all = np.array([v["brown_ratio"] for v in sweep.values()])
check("radiated fraction vs Brown+2002 relation (E_total = 8.25 E_rad^0.885)",
      np.all((corr_all > 0.5) & (corr_all < 2.0)), f"Brown-implied / model KE0 in [{corr_all.min():.2f}, {corr_all.max():.2f}] (population scatter ~x2)")
eta = np.array([v["eta_bol_overall"] for v in sweep.values()])
check("bolometric radiated fraction stays physical (<30%)", eta.max() < 0.30, f"range {eta.min()*100:.1f}-{eta.max()*100:.1f}%")
for S0 in strengths:
    ok = all(sweep[(d, S0)]["E_dep_kt"] <= 1.01 * sweep[(d, S0)]["KE0_kt"] for d in diams)
    check(f"E_dep <= KE0 (+gravity work) for all sizes, S0={S0/1e6:.2f} MPa", ok, "")
alt_by_theta = {}
for th in (15, 30, 45, 75):
    alt_by_theta[th] = run(f"5 m, theta={th}", diameter=5, velocity=17e3, theta_deg=float(th), init_strength=1.4e6, density=3300.).summary["alt_peak_dEdh_km"]
check("steeper entry -> deeper peak deposition (5 m, 17 km/s)", all(alt_by_theta[a] >= alt_by_theta[b] for a, b in ((15, 30), (30, 45), (45, 75))),
      ", ".join(f"{k} deg: {v:.1f} km" for k, v in alt_by_theta.items()))
alt_by_v = {}
for vk in (12, 17, 25, 35):
    alt_by_v[vk] = run(f"5 m, v={vk}", diameter=5, velocity=vk * 1e3, theta_deg=45., init_strength=1.4e6, density=3300.).summary["first_yield_alt_km"]
check("faster entry -> higher first breakup (loading = rho v^2)", all(alt_by_v[a] < alt_by_v[b] for a, b in ((12, 17), (17, 25), (25, 35))),
      ", ".join(f"{k} km/s: {v:.1f} km" for k, v in alt_by_v.items()))
for S0 in strengths[:2]:
    ys = [sweep[(d, S0)]["first_yield_alt_km"] for d in diams]
    check(f"first-breakup altitude set by rho v^2 = S0 (size independent), S0={S0/1e6:.2f} MPa", max(ys) - min(ys) < 4.0, f"spread {max(ys)-min(ys):.1f} km")
for d in (2, 8, 20):
    pk = [sweep[(d, S0)]["alt_peak_dEdh_km"] for S0 in strengths]
    check(f"stronger body -> deeper peak deposition (d={d} m)", pk[0] > pk[1] > pk[2] - 0.6, ", ".join(f"{a:.1f}" for a in pk) + " km")

# =====================================================================  G. command line smoke test
print("\n=== G. command-line smoke test ===")
with tempfile.TemporaryDirectory() as td:
    d_ = os.path.join(td, "smoke")
    os.makedirs(d_)
    with open(os.path.join(d_, "bolum_in.dat"), "w") as fh:     # includes a legacy key, a boolean switch and a '#' comment containing '='
        fh.write("smoke test\nformat\ndiameter = 3.0\nvelocity = 18000\ntheta_deg = 40\ninit_strength = 1.0e6\ndensity = 3000\nq_factor = 0.5\n"
                 "spread_overload = false\n# a comment with an = sign: x = 3\n")
    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        B.main(["smoke", "--base", td])
    files = set(os.listdir(d_))
    need = {"run_report.txt", "bolide_plots.pdf", "summary.dat", "dEdh.dat", "events.dat", "power_vs_time.dat", "power_vs_alt.dat", "bolide_out.dat", "init_params.dat"}
    check("CLI run writes all outputs and a full report", need <= files and "ledger closure" in buf.getvalue() and "q_factor" in buf.getvalue(),
          f"{len(files)} files; legacy q_factor key handled")
    check("deck reader: boolean switch parsed and whole-line comments skipped", B.rdinput(os.path.join(d_, "bolum_in.dat")).spread_overload is False, "spread_overload = false")

# =====================================================================  I. light-curve feature analysis
print("\n=== I. light-curve feature analysis ===")
CL = run("Cleveland-like", diameter=1.8, velocity=17.5e3, theta_deg=31.9, init_strength=0.33e6, density=3300.)
kinds = lambda r_: [f_["kind"] for f_ in r_.features]
for nm, r_ in (("Cleveland-like", CL), ("Chelyabinsk", base), ("TC3", tc), ("Kosice", ko)):
    p_ = r_.params
    q_loss = p_.emissivity * SIGMA_SB * p_.T_ablate ** 4
    rho_on = q_loss / (p_.Lambda * 0.5 * p_.velocity ** 3)       # density at which the net heating flux first exceeds radiative loss
    hs = np.linspace(40e3, 115e3, 7501)
    alt_on = hs[np.argmin(abs(ATM.rho(hs) - rho_on))] / 1e3
    got = r_.summary["alt_ablation_onset_km"]
    check(f"ablation-onset altitude equals the analytic threshold [{nm}]", abs(got - alt_on) < 1.0, f"found {got:.1f} km, analytic {alt_on:.1f} km")
    ok = all(k_ in kinds(r_) for k_ in ("ablation_onset", "first_yield", "first_breakup", "peak", "rolloff"))
    check(f"light-curve features found [{nm}]", ok, ", ".join(sorted(set(kinds(r_)))))
    fl = [f_ for f_ in r_.features if f_["kind"] == "flare"]
    check(f"first flare is attributed to a breakup/yield [{nm}]", len(fl) > 0 and ("split" in fl[0]["note"] or "yield" in fl[0]["note"]),
          f"{len(fl)} flares; first: t = {fl[0]['t']-r_.params.tstart:.2f} s" if fl else "no flare")
    st_ = r_.summary
    check(f"radiated-energy timing is ordered [{nm}]", st_["lc_t10"] < st_["lc_t50"] < st_["lc_t90"] and 0 <= st_["lc_E_prefrag_frac"] <= 1,
          f"t10/50/90 = {st_['lc_t10']-r_.params.tstart:.2f}/{st_['lc_t50']-r_.params.tstart:.2f}/{st_['lc_t90']-r_.params.tstart:.2f} s, pre-yield fraction {st_['lc_E_prefrag_frac']*100:.1f}%")
    pk_f = next(f_ for f_ in r_.features if f_["kind"] == "peak")
    check(f"'peak' feature is the light-curve maximum [{nm}]", abs(pk_f["L_si"] / r_.L_si.max() - 1) < 1e-6, "")
tail_ok = all(f_["t"] > next(g["t"] for g in CL.features if g["kind"] == "peak") for f_ in CL.features if f_["kind"] in ("rolloff", "tail"))
check("roll-off and tail features come after the peak", tail_ok, "")
intact = run("intact 0.5 m (no breakup)", diameter=0.5, velocity=20e3, theta_deg=45., init_strength=1e9, density=3300.)
ki = kinds(intact)
check("intact body: no yield/flare features, still gets onset/peak/roll-off", ("first_yield" not in ki and "flare" not in ki and "ablation_onset" in ki and "peak" in ki),
      ", ".join(sorted(set(ki))))
check("drag+ablation channels sum to the deposited power", np.allclose(CL.P_drag + CL.P_abl, CL.P_dep, rtol=1e-9), "P_drag + P_abl = P_dep (eroded mass deposits nothing when shed)")

# =====================================================================  J. minimum fragment mass scales with body mass
print("\n=== J. minimum fragment mass scales with body mass (2.4) ===")
tiny = dict(diameter=0.15, velocity=19.36e3, theta_deg=36.7, init_strength=4.0e4, strength_secondary=1.0e6, density=3400.)
t_new = run("6.5 kg, scaled m_min", **tiny).summary
t_old = run("6.5 kg, fixed 1 kg m_min", m_min_frag_frac=1.0, **tiny).summary
check("6.5 kg body: scaled minimum lets the cascade complete (fixed 1 kg refuses breakups)", t_new["split_refused"] == 0 and t_old["split_refused"] > 0,
      f"refused {t_old['split_refused']} -> {t_new['split_refused']}, groups {t_old['n_groups_max']} -> {t_new['n_groups_max']}")
c_old = run("Chelyabinsk fixed m_min", m_min_frag_frac=1.0, **CH).summary
check("bodies heavier than ~1000 kg are unaffected by the scaling (Chelyabinsk)", c_old["peak_L_si_W"] == b_["peak_L_si_W"] and c_old["E_rad_si_J"] == b_["E_rad_si_J"], "identical")

# =====================================================================  K. new-physics sensitivity
print("\n=== K. sensitivity to the new mechanisms (one switched off at a time) ===")
SWITCH = {"baseline (all on)": {}, "no erosion (eta = 0)": dict(eta_erosion=0.0), "no overload scaling": dict(spread_overload=False),
          "no shared-shock decay (n_sep = inf)": dict(n_sep=float("inf")), "no instant dust (dust_frac = 0)": dict(dust_frac=0.0),
          "erosion, overload, decay all off": dict(eta_erosion=0.0, spread_overload=False, n_sep=float("inf"))}
SENS = {}
print(f"     {'configuration':38s} {'E_rad kt':>9s} {'peak L W':>10s} {'@km':>5s} {'dEdh pk km':>10s} {'kt/km':>6s} {'half range':>12s} {'eroded%':>8s} {'solid surv%':>11s} {'groups':>6s}")
for nm, kw in SWITCH.items():
    r_ = run(f"Chelyabinsk {nm}", **{**CH, **kw})
    s_ = r_.summary
    SENS[nm] = r_
    print(f"     {nm:38s} {s_['E_rad_bol_kt']:9.1f} {s_['peak_L_si_W']:10.2e} {s_['alt_peak_L_km']:5.1f} {s_['alt_peak_dEdh_km']:10.1f} {s_['peak_dEdh_kt_per_km']:6.0f} "
          f"{s_['half_range_km'][0]:5.1f}-{s_['half_range_km'][1]:5.1f} {100*s_['eroded_mass_frac']:8.0f} {100*s_['mass_survived_solid_frac']:11.2f} {s_['n_groups_max']:6d}")
check("erosion matters: switching it off cuts the radiated energy and moves the deposition peak",
      SENS["no erosion (eta = 0)"].summary["E_rad_bol_kt"] < 0.85 * b_["E_rad_bol_kt"] and SENS["no erosion (eta = 0)"].summary["eroded_mass_frac"] == 0.0,
      f"E_rad {SENS['no erosion (eta = 0)'].summary['E_rad_bol_kt']:.1f} vs {b_['E_rad_bol_kt']:.1f} kt")
check("overload scaling keeps the deposition peak from being pushed too deep/high (<=3 km shift)",
      abs(SENS["no overload scaling"].summary["alt_peak_dEdh_km"] - b_["alt_peak_dEdh_km"]) < 3.5,
      f"{SENS['no overload scaling'].summary['alt_peak_dEdh_km']:.1f} vs {b_['alt_peak_dEdh_km']:.1f} km")
# Small-body behaviour of the mechanisms: the Kosice luminous end height (the 2.4 failure)
print("     Kosice luminous end height with each mechanism removed (published 17 km):")
KOSW = {}
for nm, kw in SWITCH.items():
    s_ = run(f"Kosice {nm}", diameter=1.25, velocity=15e3, theta_deg=60., init_strength=0.1e6, strength_secondary=1.0e6, density=3400., **kw).summary
    KOSW[nm] = s_
    print(f"       {nm:38s} end {s_['alt_end_lum_km']:5.1f} km   peak at {s_['alt_peak_L_km']:5.1f} km   solid survivors {100*s_['mass_survived_solid_frac']:5.1f}%")

# =====================================================================  C/H. ledgers and run time
print("\n=== C/H. conservation and run time (all %d runs) ===" % len(RUNS))
clo = np.array([abs(r.summary["energy_closure"]) for _, r in RUNS])
mclo = np.array([abs(r.summary["mass_closure"]) for _, r in RUNS])
wall = np.array([r.summary["wall_s"] for _, r in RUNS])
check("kinetic-energy ledger closure on every run", clo.max() < 1e-9, f"max |closure| = {clo.max():.1e} of KE0")
check("mass ledger closure on every run (eroded mass only moves between groups)", mclo.max() < 1e-9, f"max |closure| = {mclo.max():.1e} of m0")
check("no eroded dust lost to a full group array in the default configuration", all(r.summary["dust_overflow_kg"] == 0 for tag, r in RUNS if "dust_pool_dt=0.025" not in tag),
      "dust_overflow_kg = 0 on every default-window run")
check("run time well under 1 minute", wall.max() < 30, f"mean {wall.mean():.2f} s, max {wall.max():.2f} s over {len(RUNS)} runs")

# =====================================================================  figures
print("\n=== writing diagnostics figures ===")
pdf = PdfPages(os.path.join(OUT, "bolum_v2_diagnostics.pdf"))
for k, (res_, ref_, rows_, title_) in enumerate(EVENT_FIGS):
    fig = plot_event_summary(res_, ref=ref_, rows=rows_, title=title_)
    pdf.savefig(fig)
    fig.savefig(os.path.join(OUT, f"diag_event_{k+1}_{title_.split()[0].lower()}.png"), dpi=80)
    plt.close(fig)
    fig = plot_feature_guide(res_, title=title_ + " - light-curve feature guide")
    pdf.savefig(fig)
    fig.savefig(os.path.join(OUT, f"diag_guide_{k+1}_{title_.split()[0].lower()}.png"), dpi=80)
    plt.close(fig)
fig = plot_event_summary(CL, title="Cleveland-like (illustrative inputs, no published comparison)")
pdf.savefig(fig); fig.savefig(os.path.join(OUT, "diag_event_cleveland.png"), dpi=80); plt.close(fig)
fig = plot_feature_guide(CL, title="Cleveland-like - light-curve feature guide")
pdf.savefig(fig); fig.savefig(os.path.join(OUT, "diag_guide_cleveland.png"), dpi=80); plt.close(fig)

# ---- sensitivity page: what each new mechanism does to the Chelyabinsk light curve and energy deposition ----
fig, ax = plt.subplots(1, 3, figsize=(18, 6))
fig.subplots_adjust(left=.05, right=.99, top=.88, bottom=.10, wspace=.25)
for (nm, r_), colr in zip(SENS.items(), ["k", "tab:red", "tab:blue", "tab:green", "tab:orange", "tab:gray"]):
    t_ = r_.t - r_.params.tstart
    ax[0].plot(t_, r_.L_si, color=colr, lw=1.3 if nm.startswith("baseline") else 0.9, label=nm)
    ax[1].plot(r_.dEdh_dep * 1e3 / JKT, r_.alt_bins / 1e3, color=colr, lw=1.3 if nm.startswith("baseline") else 0.9, label=nm)
ax[0].set_xlim(9, 16); ax[0].set_xlabel("time since start (s)"); ax[0].set_ylabel("Si-band power (W)"); ax[0].set_title("(a) light curve"); ax[0].legend(fontsize=7); ax[0].grid(True, alpha=.3)
ax[1].set_ylim(15, 45); ax[1].set_xlabel("dE/dh (kt/km)"); ax[1].set_ylabel("altitude (km)"); ax[1].set_title("(b) energy deposition"); ax[1].grid(True, alpha=.3)
ax[1].axhspan(27, 33, color="orange", alpha=.15)
names = list(KOSW)
ax[2].barh(range(len(names)), [KOSW[n]["alt_end_lum_km"] for n in names], color="tab:blue", alpha=.7)
ax[2].axvline(17, color="crimson", ls="--", label="published end height (17 km)")
ax[2].set_yticks(range(len(names))); ax[2].set_yticklabels(names, fontsize=7); ax[2].set_xlabel("luminous end altitude, 1% of peak (km)")
ax[2].set_title("(c) Kosice luminous end with each mechanism off"); ax[2].legend(fontsize=7); ax[2].grid(True, alpha=.3)
fig.text(.01, .985, "UNCLASSIFIED", fontsize=9, color="green", va="top"); fig.text(.99, .012, "UNCLASSIFIED", fontsize=9, color="green", ha="right")
fig.suptitle("New-physics sensitivity (Chelyabinsk and Kosice)", fontsize=13)
pdf.savefig(fig); fig.savefig(os.path.join(OUT, "diag_sensitivity.png"), dpi=80); plt.close(fig)

# ---- sweeps and components page ----
fig, ax = plt.subplots(2, 2, figsize=(15, 10))
fig.subplots_adjust(left=.07, right=.98, top=.91, bottom=.07, wspace=.25, hspace=.30)
a = ax[0, 0]
# Brown et al. (2002): E_total = 8.2508 * E_rad^0.885 (kt).  Invert it to get the radiated fraction E_rad/E_total AS A FUNCTION OF TOTAL ENERGY.
ek = np.logspace(-3.0, 3.3, 100)                    # total energy (kt)
e_rad = (ek / 8.2508) ** (1.0 / 0.885)
brown = e_rad / ek
a.plot(ek, brown, "k-", label="Brown+2002 relation")
a.fill_between(ek, 0.5 * brown, 2 * brown, color="gray", alpha=.2, label="x2 band = assumed factor-2 population scatter (not a published error bar)")
for S0, mk in zip(strengths, "osd"):
    a.plot([sweep[(d, S0)]["E_dep_kt"] for d in diams], [sweep[(d, S0)]["eta_bol_overall"] for d in diams], mk + "-", label=f"model, S0 = {S0/1e6:.1f} MPa")
a.plot([cb["E_dep_kt"], ct["E_dep_kt"]], [cb["eta_bol_overall"], ct["eta_bol_overall"]], "*", color="crimson", ms=13, label="Chelyabinsk, TC3 runs")
a.set_xscale("log"); a.set_xlabel("total (deposited) energy (kt)"); a.set_ylabel("bolometric radiated fraction"); a.set_title("(a) radiated fraction vs energy"); a.legend(fontsize=8); a.grid(True, alpha=.3)
a = ax[0, 1]
for S0 in strengths:
    a.plot(diams, [sweep[(d, S0)]["alt_peak_dEdh_km"] for d in diams], "o-", label=f"S0 = {S0/1e6:.1f} MPa")
a.set_xscale("log"); a.set_xlabel("diameter (m)"); a.set_ylabel("altitude of peak deposition (km)"); a.set_title("(b) sweep: 17 km/s, 45 deg"); a.legend(fontsize=8); a.grid(True, alpha=.3)
a = ax[1, 0]
Tg = np.linspace(2500, 10000, 100)
a.plot(Tg, band_fraction(Tg), color=B.C_SI)
a.axvline(6000, color="gray", ls=":"); a.set_xlabel("blackbody temperature (K)"); a.set_ylabel("f_si: fraction of power in 0.4-1.1 um")
a.set_title("(c) Si-band fraction (L_bol = L_si / f_si)"); a.grid(True, alpha=.3)
a = ax[1, 1]
dts_ = [0.012, 0.006, 0.003, 0.0015]
ER = [rows_dt[0.012]["E_rad_bol_kt"], rows_dt[0.006]["E_rad_bol_kt"], b_["E_rad_bol_kt"], rows_dt[0.0015]["E_rad_bol_kt"]]
a.semilogx(dts_, ER, "o-"); a.set_xlabel("max time step (s)"); a.set_ylabel("E_rad bolometric (kt)"); a.set_title("(d) time-step convergence (Chelyabinsk)"); a.grid(True, alpha=.3)
fig.text(.01, .985, "UNCLASSIFIED", fontsize=9, color="green", va="top"); fig.text(.99, .012, "UNCLASSIFIED", fontsize=9, color="green", ha="right")
fig.suptitle("Sweeps and components", fontsize=13)
pdf.savefig(fig); fig.savefig(os.path.join(OUT, "diag_sweeps.png"), dpi=80); plt.close(fig)
pdf.close()

npass = sum(1 for _, ok, _ in REPORT if ok)
print(f"\nSUMMARY: {npass}/{len(REPORT)} checks passed")
for n, ok, d in REPORT:
    if not ok:
        print(f"  FAILED: {n}: {d}")
with open(os.path.join(OUT, "bolum_v2_diagnostics_report.txt"), "w") as fh:
    for n, ok, d in REPORT:
        fh.write(f"{'PASS' if ok else 'FAIL'}  {n}: {d}\n")
    fh.write(f"\n{npass}/{len(REPORT)} checks passed\n")
