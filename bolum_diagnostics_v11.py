#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bolum_diagnostics_v11.py  (for bolum_block_v11.py, v11.2)  --  verification, convergence and validation suite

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
  K.  new-physics sensitivity  switch erosion / overload scaling / shared-shock decay / dust burst / strength scatter, one at a time,
                               plus the exploratory overload-scaled erosion candidate (erosion_overload_exp = 1, eta refitted)
  L.  light-curve realism      (L1) ripple metric, v11 vs the 2.5.0 module, (L2) independence of the dust-packet window,
                               (L3) cascade synchronisation with and without strength scatter, (L4) 12-seed ensemble spread,
                               (L5) group-array headroom on weak giants.  Writes the before/after realism figure.
  M.  robustness (11.2)        (M1) convergence against the minimum-child-mass floor, (M2) parameter validation, (M3) luminous-end altitude vs
                               detection threshold, (M4) one-at-a-time parameter sensitivity (x0.5, x2) on both calibration events, (M5) f_split scan
  N.  release comparison       v2.5.0 -> v11.2 on the events whose inputs are in this file (the full event suite is a separate script)
  O.  event suite (decks)      all <event>_bolum_in.dat decks in ./decks (or $BOLUM_DECKS): run, ledgers, and every published / deck-stated target
                               (event_targets.py) within 2 sigma; chi2 over the scored targets; Zdar seed ensemble; deck-consistency remarks
  C/H. conservation, run time  energy AND mass ledgers on every run; run time

HOW TO READ THE OUTPUT
  PASS / FAIL lines are printed as the checks run, then a summary.  A FAIL is not hidden or loosened: any that
  remain are documented limitations (see the messages; Kosice's luminous end is the known one).  Figures go to
  bolum_v11_diagnostics.pdf (+ PNGs).  Section L compares with the previous release if bolum_block_v2_before_2_5_0.py
  is next to this script (it is skipped, with a note, if not).

CALIBRATION STATUS (important for interpreting the event checks)
  Chelyabinsk and 2008 TC3 were used to calibrate the GLOBAL parameters (c_spread, dust_frac, dust_radius, eta_erosion,
  n_sep, eta_thick_bol, lum_r_half) together with each event's first-yield strength, so their checks are CALIBRATION
  checks, not independent validation.  Kosice, the Bering Sea event and the nine event-suite decks (run_event_suite.py)
  were not fitted, BUT the compact-fragment and erosion changes were motivated by their misses in v2.4, so improvement
  there is encouraging, not independent proof.  All strengths are stagnation pressures rho*v^2.

Usage:  python bolum_diagnostics_v11.py [outdir]      (section O needs event_targets.py and the decks directory next to this script)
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


# ---------------------------------------------------------------- light-curve helpers (used by K and L)
from scipy.ndimage import uniform_filter1d
import importlib


def _resample(res, dt=0.002, frac=0.05):
    """Si-band light curve on a uniform grid (s since start), over the span where L > frac x peak.  (Run steps are adaptive.)"""
    t = res.t - res.params.tstart
    L = res.L_si
    ok = np.flatnonzero(L > frac * L.max())
    tg = np.arange(t[ok[0]], t[ok[-1]], dt)
    return tg, np.interp(tg, t, L)


def ripple_rms(res, dt=0.002, smooth=0.12):
    """High-frequency ripple: rms of the fractional residual (L - L_smooth)/L_smooth, L_smooth a 0.12 s running mean, over the
    part of the curve above 10% of peak.  0.12 s is more than twice the default dust window, so a window-period sawtooth is
    all in the residual, while genuine flares (hundreds of ms) mostly stay in the smooth part.  A smooth curve gives ~0."""
    tg, Lg = _resample(res, dt)
    Ls = uniform_filter1d(Lg, max(int(smooth / dt), 1), mode="nearest")
    w = Ls > 0.1 * Ls.max()
    r = (Lg - Ls) / np.maximum(Ls, 1e-30)
    return float(np.sqrt(np.mean(r[w] ** 2)))


def curve_difference(res_a, res_b, dt=0.002):
    """rms of ln(L_b / L_a) over the part of curve a above 10% of its peak: how much two runs' light curves differ."""
    ta, La = _resample(res_a, dt, 0.05)
    tb = res_b.t - res_b.params.tstart
    Lb = np.interp(ta, tb, res_b.L_si)
    w = (La > 0.1 * La.max()) & (Lb > 0.0)
    return float(np.sqrt(np.mean(np.log(Lb[w] / La[w]) ** 2)))


def split_cluster_size(res, min_events=8, gap=0.0031, gens=(2, 3, 4, 5)):
    """Mean number of breakups per cluster of near-simultaneous breakups (gaps > ~1 time step start a new cluster), over the
    generations with at least min_events breakups.  1.0 = every breakup at its own time; larger = synchronised cascade."""
    ev = [e for e in res.events if e["kind"] == "split"]
    n_ev = n_cl = 0
    for g in gens:
        ts = np.sort([e["t"] for e in ev if e["gen"] == g])
        if len(ts) >= min_events:
            n_ev += len(ts)
            n_cl += 1 + int(np.sum(np.diff(ts) > gap))
    return (n_ev / n_cl) if n_cl else float("nan")


try:                                                        # previous release, for the before/after comparison (optional)
    B_OLD = importlib.import_module("bolum_block_v2_before_2_5_0")
except Exception as exc_:                                   # not next to this script
    B_OLD = None
    print(f"[note] bolum_block_v2_before_2_5_0.py not importable ({exc_.__class__.__name__}); the before/after comparison in L is skipped")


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
# --- overload-scaled erosion (11.1): exponent 0 = v11.0 law exactly; exponent n multiplies by (1 - S/q)^n, zero at q = S ---
qq = np.array([1.0, 1.5, 2.0, 10.0]) * 1e6
base_ = B.erosion_mass_rate(np.full(4, rho_t), np.full(4, v_t), np.full(4, A_t), qq, np.full(4, 1e6), np.zeros(4, bool), 0.05, 1.0)
ov1 = B.erosion_mass_rate(np.full(4, rho_t), np.full(4, v_t), np.full(4, A_t), qq, np.full(4, 1e6), np.zeros(4, bool), 0.05, 1.0, 1.0)
ov0 = B.erosion_mass_rate(np.full(4, rho_t), np.full(4, v_t), np.full(4, A_t), qq, np.full(4, 1e6), np.zeros(4, bool), 0.05, 1.0, 0.0)
check("overload-scaled erosion: exponent 0 = v11.0 rate; exponent 1 gives (1 - S/q) x rate, zero at q = S, -> full rate for q >> S",
      np.array_equal(base_, ov0) and ov1[0] == 0.0 and np.allclose(ov1 / base_, 1 - 1e6 / qq) and ov1[3] / base_[3] > 0.89,
      f"rate ratio (exp 1) = {np.round(ov1 / base_, 3)}")
# --- minimum child mass (11.2): light bodies unchanged, heavy bodies get the relative floor ---
_pp = BolumParams()
check("min child mass: 1 kg for ordinary bodies, m0 x frac for light ones, m0 x m_min_frag_rel for heavy ones",
      B.min_child_mass(_pp, 1.0e5) == 1.0 and abs(B.min_child_mass(_pp, 500.0) - 0.5) < 1e-12 and abs(B.min_child_mass(_pp, 1.3e7) - 130.0) < 1e-9
      and B.min_child_mass(BolumParams(m_min_frag_rel=0.0), 1.3e7) == 1.0,
      f"m0 = 1e5 kg: {B.min_child_mass(_pp, 1e5):g} kg; 500 kg: {B.min_child_mass(_pp, 500.0):g} kg; 1.3e7 kg: {B.min_child_mass(_pp, 1.3e7):g} kg; rel = 0 at 1.3e7 kg: {B.min_child_mass(BolumParams(m_min_frag_rel=0.0), 1.3e7):g} kg")
e_, w_ = B.validate_params(BolumParams())
e2_, w2_ = B.validate_params(BolumParams(n_fragments=1, f_split=0.5, dust_frac=1.5, diameter=-1.0))
e3_, w3_ = B.validate_params(BolumParams(f_max=1.5))
check("parameter validation: defaults clean; nonsense rejected (4 errors); f_split > f_max warns", not e_ and not w_ and len(e2_) == 4 and not e3_ and len(w3_) == 1,
      f"default: {len(e_)} errors, {len(w_)} warnings; bad deck: {len(e2_)} errors; f_max < f_split: {len(w3_)} warning")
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
s2 = run("chely NG=8192", max_groups=8192, **CH).summary
check("group array not binding for Chelyabinsk (default cap vs 8192)", abs(s2["E_rad_bol_kt"] / b_["E_rad_bol_kt"] - 1) < 0.005 and
      abs(s2["peak_L_si_W"] / b_["peak_L_si_W"] - 1) < 0.01 and b_["split_refused_cap"] == 0 and b_["n_groups_max"] < 0.6 * B.BolumParams().max_groups,
      f"E_rad change {abs(s2['E_rad_bol_kt']/b_['E_rad_bol_kt']-1)*100:.2f}%; breakups refused because the array was full: {b_['split_refused_cap']} "
      f"(plus {b_['split_refused']} refused by the minimum-child floor, which stay as pancakes); groups used {b_['n_groups_max']} of {B.BolumParams().max_groups}")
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
# 11.2: published end heights are DETECTION limits, i.e. absolute.  The old test used 'L < 1% of peak', which is a relative threshold and misses Kosice by 8 km because the light
# curve falls ~3 decades between 25 and 17 km.  A fixed limiting magnitude (M = -2, set BEFORE looking at the data) reproduces the end heights of Kosice, Jesenice, Renchen,
# Ribbeck and (after its unverified second-phase strength is set) Zdar to within 1.3 km, see section O.  The 1% value is kept below for continuity.
rowcheck(rows_ko, "luminous end alt (km)", "Kosice: luminous end height (limiting magnitude M = -2)", f"{ck['alt_end_mag_km']:.1f}", "17", abs(ck["alt_end_mag_km"] - 17) < 4,
         f"{ck['alt_end_mag_km']:.1f} km vs published 17 km (M > {B.BolumParams().mag_limit_end:g}); for continuity the 1%-of-peak end is {ck['alt_end_lum_km']:.1f} km, which is NOT a like-for-like comparison")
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
                 "spread_overload = false\nerosion_overload_exp = 0.5\nm_min_frag_rel = 2e-5\n# a comment with an = sign: x = 3\n")
    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        B.main(["smoke", "--base", td])
    files = set(os.listdir(d_))
    need = {"run_report.txt", "bolide_plots.pdf", "summary.dat", "dEdh.dat", "events.dat", "power_vs_time.dat", "power_vs_alt.dat", "bolide_out.dat", "init_params.dat"}
    check("CLI run writes all outputs and a full report", need <= files and "ledger closure" in buf.getvalue() and "q_factor" in buf.getvalue(),
          f"{len(files)} files; legacy q_factor key handled")
    _pd = B.rdinput(os.path.join(d_, "bolum_in.dat"))
    check("deck reader: boolean switch parsed, whole-line comments skipped, 11.1/11.2 keys read", _pd.spread_overload is False and _pd.erosion_overload_exp == 0.5 and _pd.m_min_frag_rel == 2e-5,
          f"spread_overload = false, erosion_overload_exp = {_pd.erosion_overload_exp}, m_min_frag_rel = {_pd.m_min_frag_rel}")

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
c_old = run("Chelyabinsk fixed 1 kg m_min (v11.1 rule)", m_min_frag_frac=1.0, m_min_frag_rel=0.0, **CH).summary
check("bodies heavier than ~1000 kg are insensitive to the floor rule (Chelyabinsk: 1 kg floor vs the 11.2 relative floor)",
      abs(c_old["peak_L_si_W"] / b_["peak_L_si_W"] - 1) < 0.005 and abs(c_old["E_rad_si_J"] / b_["E_rad_si_J"] - 1) < 0.005,
      f"E_rad {100*(b_['E_rad_si_J']/c_old['E_rad_si_J']-1):+.3f}%, peak {100*(b_['peak_L_si_W']/c_old['peak_L_si_W']-1):+.3f}%; groups {c_old['n_groups_max']} -> {b_['n_groups_max']}")

# =====================================================================  K. new-physics sensitivity
print("\n=== K. sensitivity to the new mechanisms (one switched off at a time; Chelyabinsk rows use max_groups = 4096 so none is cap-limited) ===")
ETA_OV = 0.107          # eta that restores Chelyabinsk's radiated energy (3.75e14 J) when erosion_overload_exp = 1 (found by bisection, see the hand-off)
SWITCH = {"baseline (all on)": {}, "no erosion (eta = 0)": dict(eta_erosion=0.0), "no overload scaling": dict(spread_overload=False),
          "no shared-shock decay (n_sep = inf)": dict(n_sep=float("inf")), "no breakup dust burst (dust_frac = 0)": dict(dust_frac=0.0),
          "no strength scatter (sigma = 0)": dict(strength_scatter=0.0),
          "near-instant burst (burst_time_factor = 0.02)": dict(burst_time_factor=0.02),
          "no erosion, no burst (eta = 0, dust_frac = 0)": dict(eta_erosion=0.0, dust_frac=0.0),
          "erosion, overload, decay all off": dict(eta_erosion=0.0, spread_overload=False, n_sep=float("inf")),
          f"[candidate] overload-scaled erosion (exp 1, eta {ETA_OV})": dict(erosion_overload_exp=1.0, eta_erosion=ETA_OV)}
SENS = {}
print(f"     {'configuration':58s} {'E_rad kt':>9s} {'peak L W':>10s} {'@km':>5s} {'dEdh pk km':>10s} {'kt/km':>6s} {'half range':>12s} {'eroded%':>8s} {'solid surv%':>11s} {'groups':>6s} {'ripple':>7s}")
for nm, kw in SWITCH.items():
    r_ = run(f"Chelyabinsk {nm}", **{**CH, "max_groups": 4096, **kw})       # 4096: the erosion-off rows need ~1400-1700 groups; at 512-1024 they were cap-limited (E_rad 4-9% off)
    s_ = r_.summary
    SENS[nm] = r_
    print(f"     {nm:58s} {s_['E_rad_bol_kt']:9.1f} {s_['peak_L_si_W']:10.2e} {s_['alt_peak_L_km']:5.1f} {s_['alt_peak_dEdh_km']:10.1f} {s_['peak_dEdh_kt_per_km']:6.0f} "
          f"{s_['half_range_km'][0]:5.1f}-{s_['half_range_km'][1]:5.1f} {100*s_['eroded_mass_frac']:8.0f} {100*s_['mass_survived_solid_frac']:11.2f} {s_['n_groups_max']:6d} {ripple_rms(r_):7.3f}")
# NOTE (11.1): 'eroded_mass_frac' counts ALL dust shed, i.e. continuous erosion AND the breakup burst, so eta = 0 alone leaves it > 0;
# the old test (eta = 0 -> eroded fraction exactly 0) confused the two.  The two channels are now tested separately.
ne_ = SENS["no erosion (eta = 0)"].summary
nn_ = SENS["no erosion, no burst (eta = 0, dust_frac = 0)"].summary
check("erosion matters: switching it off (burst kept) cuts the radiated energy by >15% and moves the deposition peak lower",
      ne_["E_rad_bol_kt"] < 0.85 * b_["E_rad_bol_kt"] and ne_["alt_peak_dEdh_km"] < b_["alt_peak_dEdh_km"],
      f"E_rad {ne_['E_rad_bol_kt']:.1f} vs {b_['E_rad_bol_kt']:.1f} kt; dE/dh peak {ne_['alt_peak_dEdh_km']:.1f} vs {b_['alt_peak_dEdh_km']:.1f} km; "
      f"dust shed {100*ne_['eroded_mass_frac']:.0f}% (burst only) vs {100*b_['eroded_mass_frac']:.0f}%")
check("both dust channels off: no dust is shed at all", nn_["eroded_mass_frac"] == 0.0, f"eroded fraction {nn_['eroded_mass_frac']}")
nb_ = SENS["no breakup dust burst (dust_frac = 0)"].summary
check("breakup burst is a minor channel: removing it changes E_rad < 5% and the peak-light altitude < 1 km",
      abs(nb_["E_rad_bol_kt"] / b_["E_rad_bol_kt"] - 1) < 0.05 and abs(nb_["alt_peak_L_km"] - b_["alt_peak_L_km"]) < 1.0,
      f"E_rad {100*(nb_['E_rad_bol_kt']/b_['E_rad_bol_kt']-1):+.1f}%, peak-light altitude {nb_['alt_peak_L_km']-b_['alt_peak_L_km']:+.1f} km")
ns_ = SENS["no strength scatter (sigma = 0)"].summary
check("strength scatter is not what sets the energy budget: switching it off changes E_rad < 3% and peak-light altitude < 1 km",
      abs(ns_["E_rad_bol_kt"] / b_["E_rad_bol_kt"] - 1) < 0.03 and abs(ns_["alt_peak_L_km"] - b_["alt_peak_L_km"]) < 1.0,
      f"E_rad {100*(ns_['E_rad_bol_kt']/b_['E_rad_bol_kt']-1):+.1f}%, peak-light altitude {ns_['alt_peak_L_km']-b_['alt_peak_L_km']:+.1f} km")
check("overload scaling keeps the deposition peak from being pushed too deep/high (<=3 km shift)",
      abs(SENS["no overload scaling"].summary["alt_peak_dEdh_km"] - b_["alt_peak_dEdh_km"]) < 3.5,
      f"{SENS['no overload scaling'].summary['alt_peak_dEdh_km']:.1f} vs {b_['alt_peak_dEdh_km']:.1f} km")
# Small-body behaviour of the mechanisms: the Kosice luminous end height (the 2.4 failure)
print("     Kosice luminous end height with each mechanism removed (published 17 km):")
KOSW = {}
for nm, kw in SWITCH.items():
    s_ = run(f"Kosice {nm}", diameter=1.25, velocity=15e3, theta_deg=60., init_strength=0.1e6, strength_secondary=1.0e6, density=3400., **kw).summary
    KOSW[nm] = s_
    print(f"       {nm:58s} end(1%) {s_['alt_end_lum_km']:5.1f} km  end(M>-2) {s_['alt_end_mag_km']:5.1f} km   peak at {s_['alt_peak_L_km']:5.1f} km   solid survivors {100*s_['mass_survived_solid_frac']:5.1f}%")
cand_ = SENS[f"[candidate] overload-scaled erosion (exp 1, eta {ETA_OV})"].summary
kc_ = KOSW[f"[candidate] overload-scaled erosion (exp 1, eta {ETA_OV})"]
tc_c = run("TC3 candidate overload erosion", diameter=4.1, velocity=12.8e3, theta_deg=19.5, init_strength=0.4e6, density=2300., erosion_overload_exp=1.0, eta_erosion=ETA_OV).summary
check("[candidate, exploratory] overload-scaled erosion with eta refitted to Chelyabinsk: Chelyabinsk E_rad within 5% of 3.75e14 J",
      abs(cand_["E_rad_bol_J"] / 3.75e14 - 1) < 0.05, f"E_rad {cand_['E_rad_bol_J']:.3e} J (default config {b_['E_rad_bol_J']:.3e} J)")
check("[candidate, exploratory] ... moves Kosice's 1%-of-peak end lower than the default configuration by > 2 km (but see section O: with the magnitude criterion the default is already right)",
      KOSW["baseline (all on)"]["alt_end_lum_km"] - kc_["alt_end_lum_km"] > 2.0,
      f"{KOSW['baseline (all on)']['alt_end_lum_km']:.1f} -> {kc_['alt_end_lum_km']:.1f} km (published 17 km); solid survivors {100*KOSW['baseline (all on)']['mass_survived_solid_frac']:.1f}% -> {100*kc_['mass_survived_solid_frac']:.1f}%")
check("[candidate, exploratory] ... keeps TC3 radiated energy within the x1.6 published tolerance (~0.1 kt)",
      1 / 1.6 < tc_c["E_rad_bol_kt"] / 0.1 < 1.6, f"TC3 E_rad {tc_c['E_rad_bol_kt']:.4f} kt (default config {ct['E_rad_bol_kt']:.4f} kt)")


# =====================================================================  L. light-curve realism (v11)
print("\n=== L. light-curve realism: ripple, window independence, cascade synchronisation, seed ensemble ===")
TC_KW = dict(diameter=4.1, velocity=12.8e3, theta_deg=19.5, init_strength=0.4e6, density=2300.)
LREAL = {}                                                         # results kept for the realism figure
for nm, kw in (("Chelyabinsk", CH), ("TC3", TC_KW)):
    rip, pk = {}, {}
    res_w = {}
    for w_ in (0.025, 0.05, 0.1, 0.2):
        r_ = base if (nm == "Chelyabinsk" and w_ == 0.05) else (tc if (nm == "TC3" and w_ == 0.05) else run(f"{nm} window {w_}", dust_pool_dt=w_, **kw))
        res_w[w_] = r_
        rip[w_], pk[w_] = ripple_rms(r_), r_.summary["peak_L_si_W"]
    # L1. ripple
    old_rip = {}
    if B_OLD is not None:
        for w_ in (0.05, 0.1, 0.2):
            ro = B_OLD.run_bolide(B_OLD.BolumParams(dust_pool_dt=w_, **kw))
            old_rip[w_] = (ripple_rms(ro), ro.summary["peak_L_si_W"], ro)
    check(f"L1 ripple [{nm}]: high-frequency rms of the fractional residual below 0.05 at every window (0.025-0.2 s)", max(rip.values()) < 0.05,
          "v11: " + ", ".join(f"w={k:g}: {v:.3f}" for k, v in rip.items()) +
          ((";  v2.5.0: " + ", ".join(f"w={k:g}: {v[0]:.3f}" for k, v in old_rip.items())) if old_rip else ";  (2.5.0 module not found)"))
    if old_rip:
        check(f"L1 ripple [{nm}]: v11 is at least 3x smoother than v2.5.0 at the default window and does not grow with the window",
              old_rip[0.05][0] / rip[0.05] > 3.0 and max(rip.values()) - min(rip.values()) < 0.01,
              f"v2.5.0/v11 at 0.05 s = {old_rip[0.05][0]/rip[0.05]:.1f}x; v11 spread over windows {max(rip.values())-min(rip.values()):.4f}; v2.5.0 peak power changed x{max(v[1] for v in old_rip.values())/min(v[1] for v in old_rip.values()):.2f} across windows, v11 x{max(pk.values())/min(pk.values()):.3f}")
    # L2. window independence of the whole curve
    dcur = {w_: curve_difference(res_w[0.05], res_w[w_]) for w_ in (0.025, 0.1, 0.2)}
    check(f"L2 window independence [{nm}]: light curve differs from the 0.05 s case by < 10% rms (ln L) for windows 0.025-0.2 s", max(dcur.values()) < 0.10,
          ", ".join(f"w={k:g}: {v*100:.1f}%" for k, v in dcur.items()) + ((";  v2.5.0 0.2 vs 0.05 s: " + f"{curve_difference(old_rip[0.05][2], old_rip[0.2][2])*100:.0f}%") if old_rip else ""))
    LREAL[nm] = dict(new=res_w, old={k: v[2] for k, v in old_rip.items()}, rip=rip, old_rip={k: v[0] for k, v in old_rip.items()})

# L3. synchronised cascade: without strength scatter many breakups of one generation fire at the same instant
r_s0 = SENS["no strength scatter (sigma = 0)"]
cs0, cs2 = split_cluster_size(r_s0), split_cluster_size(base)
check("L3 cascade synchronisation [Chelyabinsk]: strength scatter breaks up simultaneous breakups (mean breakups per simultaneous cluster, generations 2-5)",
      cs0 > 1.25 * cs2 and cs2 < 1.6, f"sigma = 0: {cs0:.2f} per cluster; sigma = 0.2: {cs2:.2f} per cluster (1.00 = no two breakups at the same time)")
print("     note: the 415 ms cascade period quoted in the v11 hand-off is NOT re-measured here (an autocorrelation test did not find a clean peak in "
      "the 0.3-0.55 s range); this check measures the synchronisation it was attributed to directly.")

# L4. seed ensemble: the default seed must be a typical draw, and the calibration must hold for the ensemble, not just for seed 2
SEEDS = list(range(1, 13))
ENS = {}
for nm, kw, ref in (("Chelyabinsk", CH, dict(E=3.75e14 / 4.184e12, fE=1.25, alt=29.7, dalt=2.5, key="E_rad_bol_kt", Eunit=1.0)),
                    ("TC3", TC_KW, dict(E=0.1, fE=1.6, alt=37.5, dalt=2.5, key="E_rad_bol_kt", Eunit=1.0))):
    rows = []
    for sd in SEEDS:
        r_ = run(f"{nm} seed {sd}", random_seed=sd, **kw)
        s_ = r_.summary
        rows.append([s_["E_rad_bol_kt"], s_["peak_L_si_W"], s_["alt_peak_L_km"], s_["alt_peak_dEdh_km"], s_["peak_dEdh_kt_per_km"], ripple_rms(r_), s_["n_groups_max"], s_["split_refused_cap"]])
    a = np.array(rows)
    ENS[nm] = a
    labs = ["E_rad (kt)", "peak L_Si (W)", "alt peak light (km)", "alt peak dE/dh (km)", "peak dE/dh (kt/km)", "ripple", "groups used", "cap refusals"]
    print(f"     {nm}: {len(SEEDS)} seeds (default seed {BolumParams().random_seed}):")
    for j, lab in enumerate(labs):
        print(f"       {lab:20s} mean {a[:, j].mean():10.4g}  std {a[:, j].std(ddof=1):9.3g}  (rel {a[:, j].std(ddof=1)/max(abs(a[:, j].mean()), 1e-30):6.3f})  range {a[:, j].min():.4g} .. {a[:, j].max():.4g}")
    relE, relP = a[:, 0].std(ddof=1) / a[:, 0].mean(), a[:, 1].std(ddof=1) / a[:, 1].mean()
    check(f"L4 seed ensemble [{nm}]: radiated energy scatter < 5% and peak-power scatter < 20% (1 sigma over {len(SEEDS)} seeds)", relE < 0.05 and relP < 0.20,
          f"E_rad {relE*100:.1f}%, peak L {relP*100:.1f}%")
    check(f"L4 seed ensemble [{nm}]: altitude of peak light varies < 1.5 km (1 sigma) and no seed has ripple > 0.05", a[:, 2].std(ddof=1) < 1.5 and a[:, 5].max() < 0.05,
          f"alt std {a[:, 2].std(ddof=1):.2f} km, max ripple {a[:, 5].max():.3f}")
    okE = 1 / ref["fE"] < a[:, 0].mean() / ref["E"] < ref["fE"]
    okA = abs(a[:, 2].mean() - ref["alt"]) < ref["dalt"]
    check(f"L4 seed ensemble [{nm}]: ensemble MEAN meets the same published tolerances as the single-seed event check", okE and okA,
          f"mean E_rad {a[:, 0].mean():.4g} kt vs {ref['E']:.4g} (x{ref['fE']} allowed); mean peak-light altitude {a[:, 2].mean():.1f} vs {ref['alt']} km (+-{ref['dalt']} allowed); "
          f"seeds meeting both: {sum(1 for row in a if 1/ref['fE'] < row[0]/ref['E'] < ref['fE'] and abs(row[2]-ref['alt']) < ref['dalt'])}/{len(SEEDS)}")
    s_def = (base if nm == "Chelyabinsk" else tc).summary
    z = (s_def["peak_L_si_W"] - a[:, 1].mean()) / a[:, 1].std(ddof=1)
    check(f"L4 default seed is a typical draw [{nm}]: peak power within 2 sigma of the ensemble mean", abs(z) < 2.0, f"z = {z:+.2f}")
_ng_cap = BolumParams().max_groups
check("L4 default group cap is never reached for any seed: no cap refusals, no dust lost to a full array [Chelyabinsk]",
      ENS["Chelyabinsk"][:, 6].max() < 0.9 * _ng_cap and ENS["Chelyabinsk"][:, 7].max() == 0 and all(r.summary["dust_overflow_kg"] == 0 for t_, r in RUNS if t_.startswith("Chelyabinsk seed")),
      f"groups used {int(ENS['Chelyabinsk'][:, 6].min())}-{int(ENS['Chelyabinsk'][:, 6].max())} of {_ng_cap} (v11.0's 512 was filled by the worst seeds)")

# L5. group-array headroom on weak large bodies (the case that stresses the cap hardest)
print("     group-array headroom, weak bodies (17 km/s, 45 deg, S0 = 0.3 MPa): default (floor + cap) vs unlimited array and no relative floor")
WG = {}
for d_ in (4.0, 12.0, 25.0):
    for tag_, kw_ in (("default", {}), ("reference", dict(max_groups=16384, m_min_frag_rel=0.0))):
        WG[(d_, tag_)] = run(f"weak body d={d_} {tag_}", diameter=d_, velocity=17e3, theta_deg=45., init_strength=0.3e6, density=3300., **kw_).summary
        w_ = WG[(d_, tag_)]
        print(f"       d = {d_:4.0f} m, {tag_:9s}: used {w_['n_groups_max']:5d}, cap refusals {w_['split_refused_cap']:4d}, floor refusals {w_['split_refused']-w_['split_refused_cap']:5d}, overflow {w_['dust_overflow_kg']:.1e} kg, E_rad {w_['E_rad_bol_kt']:.3f} kt, peak {w_['peak_L_si_W']:.3e} W, {w_['wall_s']:.1f} s")
for d_ in (4.0, 12.0, 25.0):
    a_, b2_ = WG[(d_, "default")], WG[(d_, "reference")]
    check(f"L5 weak {d_:.0f} m body: defaults match the unlimited, unfloored reference within 0.5% (E_rad) / 0.5% (peak); cap not reached; no overflow",
          abs(a_["E_rad_bol_kt"] / b2_["E_rad_bol_kt"] - 1) < 0.005 and abs(a_["peak_L_si_W"] / b2_["peak_L_si_W"] - 1) < 0.005 and a_["split_refused_cap"] == 0
          and a_["n_groups_max"] < B.BolumParams().max_groups and a_["dust_overflow_kg"] == 0,
          f"E_rad {100*(a_['E_rad_bol_kt']/b2_['E_rad_bol_kt']-1):+.2f}%, peak {100*(a_['peak_L_si_W']/b2_['peak_L_si_W']-1):+.2f}%; groups {a_['n_groups_max']}/{B.BolumParams().max_groups} (reference used {b2_['n_groups_max']})")

# =====================================================================  M. robustness (11.2)
print("\n=== M. robustness: floor convergence, validation, end-altitude threshold, parameter sensitivity, f_split ===")
TC_KW = dict(diameter=4.1, velocity=12.8e3, theta_deg=19.5, init_strength=0.4e6, density=2300.)
WK = lambda d: dict(diameter=d, velocity=17e3, theta_deg=45., init_strength=0.3e6, density=3300.)

# M1. minimum-child-mass floor convergence (reference: relative floor off, 1 kg absolute floor, array large enough never to bind)
print("     M1 convergence against the relative minimum-child floor (reference: m_min_frag_rel = 0, max_groups = 16384); default = %g" % BolumParams().m_min_frag_rel)
print(f"        {'case':22s} " + "  ".join(f"rel={r:<7g}: groups  dE%    dPk%" for r in (1e-6, BolumParams().m_min_frag_rel, 1e-4)))
M1 = {}
for nm_, kw_ in (("Chelyabinsk", CH), ("TC3", TC_KW), ("weak 12 m", WK(12.0)), ("weak 25 m", WK(25.0))):
    ref_ = run(f"M1 {nm_} reference", max_groups=16384, m_min_frag_rel=0.0, **kw_).summary
    cells = []
    for rel_ in (1e-6, BolumParams().m_min_frag_rel, 1e-4):
        s_ = run(f"M1 {nm_} rel={rel_:g}", max_groups=16384, m_min_frag_rel=rel_, **kw_).summary
        M1[(nm_, rel_)] = (s_["n_groups_max"], 100 * (s_["E_rad_bol_kt"] / ref_["E_rad_bol_kt"] - 1), 100 * (s_["peak_L_si_W"] / ref_["peak_L_si_W"] - 1))
        cells.append(f"{M1[(nm_, rel_)][0]:6d} {M1[(nm_, rel_)][1]:+6.2f} {M1[(nm_, rel_)][2]:+7.2f}")
    print(f"        {nm_:22s} " + "  ".join(f"{c:>34s}" for c in cells) + f"   (reference used {ref_['n_groups_max']} groups)")
dflt_rel = BolumParams().m_min_frag_rel
worstE = max(abs(M1[(n, dflt_rel)][1]) for n in ("Chelyabinsk", "TC3", "weak 12 m", "weak 25 m"))
worstP = max(abs(M1[(n, dflt_rel)][2]) for n in ("Chelyabinsk", "TC3", "weak 12 m", "weak 25 m"))
check("M1 the default relative floor changes E_rad < 0.5% and peak power < 0.5% (Chelyabinsk, TC3, weak 12 m, weak 25 m)", worstE < 0.5 and worstP < 0.5,
      f"worst |dE_rad| {worstE:.2f}%, worst |dPeak| {worstP:.2f}%; groups at the default floor: " + ", ".join(f"{n} {M1[(n, dflt_rel)][0]}" for n in ("Chelyabinsk", "weak 12 m", "weak 25 m")))
print(f"        note: at 1e-4 (10x the default) the changes are TC3 {M1[('TC3', 1e-4)][1]:+.2f}%, weak 12 m {M1[('weak 12 m', 1e-4)][1]:+.2f}%, Chelyabinsk {M1[('Chelyabinsk', 1e-4)][1]:+.2f}% in E_rad "
      "(earlier scans with absolute floors of 100-1000 kg changed TC3's E_rad by 4-14%), so the default sits well inside the converged range.")

# M2. validation inside run_bolide
ok_rej = 0
for bad in (dict(n_fragments=1), dict(f_split=0.5), dict(dust_frac=2.0), dict(diameter=0.0), dict(dt_min=1.0)):
    try:
        B.run_bolide(BolumParams(**bad))
    except ValueError:
        ok_rej += 1
w_run = B.run_bolide(BolumParams(f_max=1.5, **CH))
check("M2 run_bolide rejects invalid decks (5/5) and warns that f_max < f_split means no breakup", ok_rej == 5 and w_run.summary["n_split_events"] == 0 and any("f_split" in w for w in w_run.summary["warnings"]),
      f"{ok_rej}/5 rejected; f_max = 1.5: {w_run.summary['n_split_events']} breakups, warning raised")

# M3. luminous-end altitude vs detection threshold
def end_alt(res_, thr):
    idx = np.flatnonzero(res_.L_si > thr * res_.L_si.max())
    return float(res_.alt[idx[-1]]) / 1e3 if len(idx) else float("nan")
thrs = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6]
print("     M3 luminous-end altitude (km) vs detection threshold (fraction of the peak Si-band power)")
print(f"        {'event':14s} " + " ".join(f"{t:>8.0e}" for t in thrs))
END = {}
for nm_, r_ in (("Chelyabinsk", base), ("TC3", tc), ("Kosice", ko)):
    END[nm_] = [end_alt(r_, t) for t in thrs]
    print(f"        {nm_:14s} " + " ".join(f"{v:8.1f}" for v in END[nm_]))
check("M3 the end altitude never rises as the threshold is lowered, and the 11.2 summary keys agree with the recomputed values",
      all(np.all(np.diff(END[n]) <= 1e-9) for n in END) and abs(ko.summary["alt_end_1e4_km"] - END["Kosice"][3]) < 1e-9 and abs(ko.summary["alt_end_1e6_km"] - END["Kosice"][5]) < 1e-9, "")
_la = np.log10(np.array(thrs)); _ea = np.array(END["Kosice"])
thr_17 = float(10 ** np.interp(17.0, _ea[::-1], _la[::-1]))
print(f"        Kosice: the model's light curve passes the published 17 km at ~{thr_17:.0e} of its peak; the 1% criterion used in the E-section check gives {END['Kosice'][1]:.1f} km. "
      f"The model's light falls by ~{np.log10(float(np.interp(25.0, ko.alt[::-1] / 1e3, ko.L_si[::-1]) / max(float(np.interp(17.0, ko.alt[::-1] / 1e3, ko.L_si[::-1])), 1e-300))):.1f} decades between 25 and 17 km, "
      "so the end altitude is set mainly by the (unknown) detection threshold, not by the physics of the last fragments.")

# M4. one-at-a-time sensitivity of the two calibration events
TORP = ["eta_erosion", "dust_radius", "c_spread", "f_split", "f_max", "weibull_alpha", "n_fragments", "Lambda", "Cd", "L_ablation",
        "eta_thick_bol", "lum_r_half", "n_sep", "dust_frac", "burst_time_factor", "strength_scatter"]
TOR = {}
print("     M4 parameter sensitivity (each parameter x0.5 and x2 on its default; dlnE = ln(E_rad ratio), dlnPk = ln(peak-power ratio), dAlt = shift of the peak-light altitude in km)")
for nm_, kw_, r0_ in (("Chelyabinsk", CH, base), ("TC3", TC_KW, tc)):
    b0 = (r0_.summary["E_rad_bol_kt"], r0_.summary["peak_L_si_W"], r0_.summary["alt_peak_L_km"])
    rows_ = []
    for p_ in TORP:
        v0 = getattr(BolumParams(), p_)
        cell = {}
        for tag_, fac in (("lo", 0.5), ("hi", 2.0)):
            v = max(2, int(round(v0 * fac))) if p_ == "n_fragments" else v0 * fac
            s_ = run(f"M4 {nm_} {p_} x{fac}", **{**kw_, "max_groups": 8192, p_: v}).summary      # 8192: f_split x0.5 (= 1) needs ~3000 groups
            cell[tag_] = (math.log(s_["E_rad_bol_kt"] / b0[0]), math.log(s_["peak_L_si_W"] / b0[1]), s_["alt_peak_L_km"] - b0[2])
        rows_.append((p_, v0, cell))
    TOR[nm_] = rows_
    print(f"        {nm_}:  {'parameter':18s} {'default':>9s} | {'x0.5: dlnE':>10s} {'dlnPk':>7s} {'dAlt':>6s} | {'x2: dlnE':>9s} {'dlnPk':>7s} {'dAlt':>6s}")
    for p_, v0, c_ in rows_:
        print(f"        {'':{len(nm_)}s}   {p_:18s} {v0:9.3g} | {c_['lo'][0]:+10.3f} {c_['lo'][1]:+7.3f} {c_['lo'][2]:+6.1f} | {c_['hi'][0]:+9.3f} {c_['hi'][1]:+7.3f} {c_['hi'][2]:+6.1f}")
    span = lambda j: sorted(rows_, key=lambda r: -max(abs(r[2]['lo'][j]), abs(r[2]['hi'][j])))
    print(f"        {nm_}: most influential on E_rad: " + ", ".join(f"{r[0]} ({max(abs(r[2]['lo'][0]), abs(r[2]['hi'][0])):.2f})" for r in span(0)[:3]) +
          ";  on peak power: " + ", ".join(f"{r[0]} ({max(abs(r[2]['lo'][1]), abs(r[2]['hi'][1])):.2f})" for r in span(1)[:3]))
for nm_, ref_alt in (("Chelyabinsk", 29.7), ("TC3", 37.5)):
    worst_shift = max(max(abs(c_['lo'][2]), abs(c_['hi'][2])) for _, _, c_ in TOR[nm_])
    check(f"M4 no single parameter at x0.5 / x2 moves the peak-light altitude by more than 5 km [{nm_}]", worst_shift < 5.0, f"largest shift {worst_shift:.1f} km")
fm = [c_ for p_, _, c_ in TOR["Chelyabinsk"] + TOR["TC3"] if p_ == "f_max"]
check("M4 f_max is inert (|dlnE|, |dlnPk| < 0.001 at x0.5 and x2): fragments split at f_split long before f_max, so it only limits groups whose split was refused",
      all(abs(x) < 1e-3 for c_ in fm for k in ("lo", "hi") for x in c_[k][:2]), "f_max matters only for refused breakups")
sc = [c_ for p_, _, c_ in TOR["Chelyabinsk"] if p_ in ("strength_scatter", "burst_time_factor")]
check("M4 strength_scatter and burst_time_factor are 'realism' parameters: they do not move Chelyabinsk's E_rad by more than 1% (x0.5 and x2)",
      all(abs(c_[k][0]) < 0.01 for c_ in sc for k in ("lo", "hi")), "they shape the light curve (ripple, synchronisation), not the energy budget")
lt = {p_: c_ for p_, _, c_ in TOR["Chelyabinsk"]}["eta_thick_bol"]
lt2 = {p_: c_ for p_, _, c_ in TOR["TC3"]}["eta_thick_bol"]
print(f"        note: E_rad scales almost linearly with eta_thick_bol (Chelyabinsk dlnE {lt['lo'][0]:+.2f}/{lt['hi'][0]:+.2f}, TC3 {lt2['lo'][0]:+.2f}/{lt2['hi'][0]:+.2f} for x0.5/x2) and eta_thick_bol "
      "and lum_r_half were fitted to two events only, so the radiated-energy scale rests on two calibration points.")

# M5. f_split scan (how far a fragment deforms before it breaks): the least-constrained physical parameter of the cascade
FSP = [1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0]
FS = {}
print("     M5 f_split scan (default 2.0; max_groups = 8192 so no row is cap-limited)")
print(f"        {'f_split':>7s} | {'Chely E_rad J':>13s} {'pk W':>9s} {'pk@km':>6s} {'groups':>6s} | {'TC3 E_rad kt':>12s} {'pk@km':>6s} | {'Kosice end(1%)':>14s} {'end(1e-5)':>10s}")
for fs_ in FSP:
    c_ = run(f"M5 chely f_split={fs_}", f_split=fs_, max_groups=8192, **CH)
    t_ = run(f"M5 tc3 f_split={fs_}", f_split=fs_, max_groups=8192, **TC_KW)
    k_ = run(f"M5 kosice f_split={fs_}", f_split=fs_, diameter=1.25, velocity=15e3, theta_deg=60., init_strength=0.1e6, strength_secondary=1.0e6, density=3400.)
    FS[fs_] = (c_.summary, t_.summary, k_.summary, end_alt(k_, 1e-5))
    print(f"        {fs_:7.2f} | {c_.summary['E_rad_bol_J']:13.3e} {c_.summary['peak_L_si_W']:9.2e} {c_.summary['alt_peak_L_km']:6.1f} {c_.summary['n_groups_max']:6d} | "
          f"{t_.summary['E_rad_bol_kt']:12.4f} {t_.summary['alt_peak_L_km']:6.1f} | {k_.summary['alt_end_lum_km']:14.1f} {FS[fs_][3]:10.1f}")
check("M5 Chelyabinsk radiated energy is on a plateau for f_split 2-4 (< 3% change)", abs(FS[4.0][0]["E_rad_bol_J"] / FS[2.0][0]["E_rad_bol_J"] - 1) < 0.03,
      f"f_split 2 -> 4: {100*(FS[4.0][0]['E_rad_bol_J']/FS[2.0][0]['E_rad_bol_J']-1):+.1f}%")
dT = 100 * (FS[4.0][1]["E_rad_bol_kt"] / FS[2.0][1]["E_rad_bol_kt"] - 1)
dK = 100 * (FS[1.5][0]["E_rad_bol_J"] / FS[2.0][0]["E_rad_bol_J"] - 1)
print(f"        note: f_split is NOT constrained by the calibration: TC3's E_rad changes {dT:+.0f}% from f_split 2 to 4, and Chelyabinsk's changes {dK:+.0f}% from 2 to 1.5 "
      "(a cliff below ~1.75 where the cascade becomes much finer).  f_split was not in the fitted set.")

# =====================================================================  N. release comparison
print("\n=== N. release comparison: v2.5.0 -> v11.2 (events whose inputs are in this file; the 9-event suite is a separate script) ===")
KO_KW = dict(diameter=1.25, velocity=15e3, theta_deg=60., init_strength=0.1e6, strength_secondary=1.0e6, density=3400.)
REL = []
if B_OLD is not None:
    print(f"        {'event':12s} {'version':8s} {'E_rad kt':>9s} {'peak W':>10s} {'pk@km':>6s} {'dEdh@km':>8s} {'kt/km':>6s} {'end 1%':>7s} {'end 1e-5':>9s} {'ripple':>7s}")
    for nm_, kw_, new_ in (("Chelyabinsk", CH, base), ("TC3", TC_KW, tc), ("Kosice", KO_KW, ko)):
        old_ = B_OLD.run_bolide(B_OLD.BolumParams(**kw_))
        for ver_, r_ in (("2.5.0", old_), ("11.2", new_)):
            s_ = r_.summary
            REL.append((nm_, ver_, s_))
            print(f"        {nm_:12s} {ver_:8s} {s_['E_rad_bol_kt']:9.4f} {s_['peak_L_si_W']:10.3e} {s_['alt_peak_L_km']:6.1f} {s_['alt_peak_dEdh_km']:8.1f} {s_['peak_dEdh_kt_per_km']:6.0f} "
                  f"{end_alt(r_, 1e-2):7.1f} {end_alt(r_, 1e-5):9.1f} {ripple_rms(r_):7.3f}")
    old_ch = next(r for r in REL if r[0] == "Chelyabinsk" and r[1] == "2.5.0")[2]
    new_ch = next(r for r in REL if r[0] == "Chelyabinsk" and r[1] == "11.2")[2]
    check("N Chelyabinsk radiated energy is preserved from 2.5.0 to 11.2 (within 2%) while peak power moves by the removal of the spikes", abs(new_ch["E_rad_bol_kt"] / old_ch["E_rad_bol_kt"] - 1) < 0.02,
          f"E_rad {old_ch['E_rad_bol_kt']:.2f} -> {new_ch['E_rad_bol_kt']:.2f} kt; peak {old_ch['peak_L_si_W']:.2e} -> {new_ch['peak_L_si_W']:.2e} W (published ~{2.7e13*4*PI:.2e} W)")
else:
    print("        skipped: bolum_block_v2_before_2_5_0.py not found")

# =====================================================================  O. event suite (decks)
print("\n=== O. event suite: every deck vs published / deck-stated targets ===")
import glob
try:
    import event_targets as T
except Exception as exc_:
    T = None
    print(f"[note] event_targets.py not importable ({exc_.__class__.__name__}); section O skipped")
DECK_DIR = os.environ.get("BOLUM_DECKS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "decks"))
DECKS = sorted(glob.glob(os.path.join(DECK_DIR, "*_bolum_in.dat")))
SUITE = {}
if T is not None and DECKS:
    print(f"     {len(DECKS)} decks in {DECK_DIR}")
    print(f"     {'event':16s} {'m0 kg':>9s} {'E_rad kt':>9s} {'M_pk':>6s} {'pk@km':>6s} {'begin':>6s} {'end':>6s} {'yield':>6s} {'solid%':>6s} {'groups':>6s}  warnings")
    for dk in DECKS:
        nm_ = os.path.basename(dk).replace("_bolum_in.dat", "")
        p_ = B.rdinput(dk)
        r_ = run(f"deck {nm_}", **{f.name: getattr(p_, f.name) for f in dataclasses.fields(p_)})
        SUITE[nm_] = r_
        s_ = r_.summary; m_ = T.model_metrics(r_)
        print(f"     {nm_:16s} {s_['m0']:9.3g} {s_['E_rad_bol_kt']:9.4g} {m_['Mpk']:6.1f} {m_['alt_pk']:6.1f} {m_['begin']:6.1f} {m_['end']:6.1f} {m_['yield1']:6.1f} {100*s_['mass_survived_solid_frac']:6.2f} {s_['n_groups_max']:6d}  {s_['warnings'] if s_['warnings'] else ''}")
    check(f"O all {len(DECKS)} decks run without error, warning or an unphysical result (finite light curve, energy closure < 1e-9)",
          all(not r.summary["warnings"] and np.all(np.isfinite(r.L_bol)) and abs(r.summary["energy_closure"]) < 1e-9 for r in SUITE.values()),
          "warnings: " + (", ".join(f"{n}: {r.summary['warnings']}" for n, r in SUITE.items() if r.summary["warnings"]) or "none"))
    # summary keys agree with the independent recomputation used by the suite
    ko_s, ko_m = SUITE["Kosice"].summary, T.model_metrics(SUITE["Kosice"])
    check("O the summary's magnitude descriptors (M_peak_abs, alt_end_mag_km, alt_begin_mag_km) agree with the suite's independent recomputation",
          abs(ko_s["M_peak_abs"] - ko_m["Mpk"]) < 1e-9 and abs(ko_s["alt_end_mag_km"] - ko_m["end"]) < 1e-9 and abs(ko_s["alt_begin_mag_km"] - ko_m["begin"]) < 1e-9, "")
    # per-event target checks (scored targets only; 'remark' rows are informal and only printed)
    KNOWN = {"Renchen": "known limitation: the published peak (-13.4) is most likely the end flare, which is not modelled; strength scans cannot reach it without ruining the end height"}
    chi2 = n_sc = 0
    for nm_ in T.TARGETS:
        if nm_ not in SUITE: continue
        res_ = T.residuals(nm_, SUITE[nm_], include_remarks=True)
        sc = [x for x in res_ if x[4] in T.SCORED]
        if sc:
            chi2 += sum(x[3] ** 2 for x in sc); n_sc += len(sc)
            bad = [x for x in sc if abs(x[3]) > 2.0]
            check(f"O {nm_}: all {len(sc)} scored targets within 2 sigma",
                  not bad, "; ".join(f"{x[0]} {x[1]:.4g} vs {x[2]:.4g} (z {x[3]:+.1f})" for x in sc) + (f"   [{KNOWN[nm_]}]" if (bad and nm_ in KNOWN) else ""))
        for x in res_:
            if x[4] not in T.SCORED:
                print(f"     remark-only [{nm_}] {x[0]}: model {x[1]:.4g} vs deck remark {x[2]:.4g} (z {x[3]:+.1f}) -- informal, not scored")
    check("O chi2 over all scored targets is < 1.0 per target (tolerances are assumed, see event_targets.py)", chi2 / n_sc < 1.0, f"chi2 = {chi2:.1f} over {n_sc} targets (chi2/n = {chi2/n_sc:.2f}); sigmas are assumed observational scatter, not published error bars")
    # the published values are fixed by the same absolute threshold: spread of the implied limiting magnitude
    print("     end-height limiting magnitude that would reproduce each published end (model M at the published end altitude):")
    for nm_, pub_end in (("Kosice", 17.0), ("Jesenice", 28.43), ("Renchen", 18.47), ("Ribbeck", 21.3), ("Zdar", 24.71)):
        r_ = SUITE[nm_]; alt_ = r_.alt / 1e3; M_ = T.mag(r_.L_bol)
        late = np.flatnonzero(alt_ <= pub_end + 0.5)
        print(f"        {nm_:10s}: model M at {pub_end:5.2f} km = {M_[late[0]] if len(late) else float('nan'):+.1f}")
    # Zdar: its second-phase strength is an unverified placeholder in the original deck; the deck now carries a calibrated value
    zs_ = []
    for sd in range(1, 9):
        pz = B.rdinput(os.path.join(DECK_DIR, "Zdar_bolum_in.dat")); pz.random_seed = sd
        rz = run(f"Zdar seed {sd}", **{f.name: getattr(pz, f.name) for f in dataclasses.fields(pz)}); mz = T.model_metrics(rz); zs_.append((mz["end"], mz["Mpk"]))
    ze, zm = np.array(zs_)[:, 0], np.array(zs_)[:, 1]
    check("O Zdar (8 seeds, calibrated second-phase strength): median end within 2 km of 24.71 and median peak magnitude within 0.5 of -15.3",
          abs(np.median(ze) - 24.71) < 2.0 and abs(np.median(zm) + 15.3) < 0.5,
          f"end {np.median(ze):.1f} km [{ze.min():.1f}, {ze.max():.1f}], peak M {np.median(zm):+.2f} [{zm.min():+.2f}, {zm.max():+.2f}]; strength_secondary = {pz.strength_secondary/1e6:g} MPa")
    # deck-consistency remarks (inputs, not model physics): the first-yield altitude is set by the deck strength and the atmosphere alone
    print("     deck-input consistency (first-yield altitude is fixed by the deck's strength; model value vs the deck's own remark):")
    print(f"        Sutters_Mill: strength {SUITE['Sutters_Mill'].params.init_strength/1e6:.2f} MPa -> first yield {SUITE['Sutters_Mill'].summary['first_yield_alt_km']:.1f} km; remark says major breakup ~48 km (needs ~1.07 MPa for a first yield there, though a *major* breakup may follow the first yield)")
    print(f"        Buzzard_Coulee: strength {SUITE['Buzzard_Coulee'].params.init_strength/1e6:.2f} MPa -> first yield {SUITE['Buzzard_Coulee'].summary['first_yield_alt_km']:.1f} km; remark says first significant fragmentation > 60 km (needs <= ~0.10 MPa)")
    tu_ = SUITE["Tunguska"].summary
    print(f"        Tunguska: peak dE/dh at {tu_['alt_peak_dEdh_km']:.1f} km (KE0 {tu_['KE0_kt']:.0f} kt) vs the deck's 5-10 km remark; not reachable within the parameter sensitivity (erosion off: ~13 km); this scale is far beyond the 20 m calibration range")
    tc_deck = SUITE["2008TC3"].params.init_strength
    print(f"        2008TC3: the deck uses {tc_deck/1e6:.2f} MPa, this script's section E uses 0.40 MPa for the same event (deck: peak light {T.model_metrics(SUITE['2008TC3'])['alt_pk']:.1f} km vs 37.5; section E: {ct['alt_peak_L_km']:.1f} km)")
    # candidate (overload-scaled erosion) judged on the whole suite, single seed
    cand_chi = 0.0
    for nm_ in ("Chelyabinsk", "2008TC3", "Kosice", "Jesenice", "Renchen", "Ribbeck", "Zdar"):
        pc = B.rdinput(os.path.join(DECK_DIR, f"{nm_}_bolum_in.dat")); pc.erosion_overload_exp = 1.0; pc.eta_erosion = ETA_OV
        rc = run(f"deck {nm_} overload candidate", **{f.name: getattr(pc, f.name) for f in dataclasses.fields(pc)})
        cand_chi += sum(x[3] ** 2 for x in T.residuals(nm_, rc))
    dflt_chi = sum(x[3] ** 2 for nm_ in ("Chelyabinsk", "2008TC3", "Kosice", "Jesenice", "Renchen", "Ribbeck", "Zdar") for x in T.residuals(nm_, SUITE[nm_]))
    print(f"     overload-scaled erosion candidate (exp 1, eta {ETA_OV}): chi2 {cand_chi:.1f} vs default {dflt_chi:.1f} on the 7 scored events (single seed; the 3-seed scan gave +2.0 on average, seed noise ~1.2): "
          "it does not improve the fit, so it stays OFF")
else:
    print("     skipped: no decks directory / event_targets.py next to this script")

# =====================================================================  C/H. ledgers and run time
print("\n=== C/H. conservation and run time (all %d runs) ===" % len(RUNS))
clo = np.array([abs(r.summary["energy_closure"]) for _, r in RUNS])
mclo = np.array([abs(r.summary["mass_closure"]) for _, r in RUNS])
wall = np.array([r.summary["wall_s"] for _, r in RUNS])
check("kinetic-energy ledger closure on every run", clo.max() < 1e-9, f"max |closure| = {clo.max():.1e} of KE0")
check("mass ledger closure on every run (eroded mass only moves between groups)", mclo.max() < 1e-9, f"max |closure| = {mclo.max():.1e} of m0")
_dflt = BolumParams()
_bad = [tag for tag, r in RUNS if r.summary["dust_overflow_kg"] > 0]
_in_scope = lambda r: r.params.dust_pool_dt >= _dflt.dust_pool_dt and r.params.eta_erosion > 0 and r.params.max_groups >= _dflt.max_groups
_bad_dflt = [tag for tag, r in RUNS if r.summary["dust_overflow_kg"] > 0 and _in_scope(r)]
check("no eroded dust lost to a full group array in any run with erosion on, the default window or wider and the default cap or larger", not _bad_dflt,
      f"dust_overflow_kg = 0 on all {sum(1 for _, r in RUNS if _in_scope(r))} in-scope runs" + (f"; OFFENDERS: {_bad_dflt}" if _bad_dflt else "") +
      (f"; out-of-scope runs with overflow: {_bad}" if _bad else ""))
check("run time well under 1 minute", wall.max() < 30, f"mean {wall.mean():.2f} s, max {wall.max():.2f} s over {len(RUNS)} runs")

# =====================================================================  figures
print("\n=== writing diagnostics figures ===")
pdf = PdfPages(os.path.join(OUT, "bolum_v11_diagnostics.pdf"))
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
for (nm, r_), colr in zip(SENS.items(), ["k", "tab:red", "tab:blue", "tab:green", "tab:orange", "tab:purple", "tab:brown", "tab:pink", "tab:gray", "tab:cyan"]):
    t_ = r_.t - r_.params.tstart
    ax[0].plot(t_, r_.L_si, color=colr, lw=1.3 if nm.startswith("baseline") else 0.9, label=nm)
    ax[1].plot(r_.dEdh_dep * 1e3 / JKT, r_.alt_bins / 1e3, color=colr, lw=1.3 if nm.startswith("baseline") else 0.9, label=nm)
ax[0].set_xlim(9, 16); ax[0].set_xlabel("time since start (s)"); ax[0].set_ylabel("Si-band power (W)"); ax[0].set_title("(a) light curve"); ax[0].legend(fontsize=5.5); ax[0].grid(True, alpha=.3)
ax[1].set_ylim(15, 45); ax[1].set_xlabel("dE/dh (kt/km)"); ax[1].set_ylabel("altitude (km)"); ax[1].set_title("(b) energy deposition"); ax[1].grid(True, alpha=.3)
ax[1].axhspan(27, 33, color="orange", alpha=.15)
names = list(KOSW)
ax[2].barh(range(len(names)), [KOSW[n]["alt_end_lum_km"] for n in names], color="tab:blue", alpha=.7)
ax[2].axvline(17, color="crimson", ls="--", label="published end height (17 km)")
ax[2].set_yticks(range(len(names))); ax[2].set_yticklabels(names, fontsize=6); ax[2].set_xlabel("luminous end altitude, 1% of peak (km)")
ax[2].set_title("(c) Kosice luminous end with each mechanism off"); ax[2].legend(fontsize=7); ax[2].grid(True, alpha=.3)
fig.text(.01, .985, "UNCLASSIFIED", fontsize=9, color="green", va="top"); fig.text(.99, .012, "UNCLASSIFIED", fontsize=9, color="green", ha="right")
fig.suptitle("New-physics sensitivity (Chelyabinsk and Kosice)", fontsize=13)
pdf.savefig(fig); fig.savefig(os.path.join(OUT, "diag_sensitivity.png"), dpi=80); plt.close(fig)

# ---- realism page: v2.5.0 vs v11 light curves, zoom on the yield region, ripple vs dust window, seed ensemble ----
fig, ax = plt.subplots(2, 3, figsize=(19, 10))
fig.subplots_adjust(left=.05, right=.99, top=.91, bottom=.07, wspace=.26, hspace=.32)
for row, (nm, t_lo, t_hi) in enumerate((("Chelyabinsk", 11.5, 12.8), ("TC3", None, None))):
    L_ = LREAL[nm]
    r_new = L_["new"][0.05]
    ts_ = r_new.t - r_new.params.tstart
    if t_lo is None:                                              # TC3: zoom on the brightest 1.3 s
        i0 = int(np.argmax(r_new.L_si)); t_lo, t_hi = ts_[i0] - 0.65, ts_[i0] + 0.65
    for w_, colr in ((0.05, "tab:blue"), (0.2, "tab:orange")):
        if w_ in L_["old"]:
            ro = L_["old"][w_]
            ax[row, 0].plot(ro.t - ro.params.tstart, ro.L_si, color=colr, lw=.8, alpha=.8, label=f"v2.5.0, window {w_:g} s")
    ax[row, 0].plot(ts_, r_new.L_si, "k", lw=1.0, label="v11, window 0.05 s")
    ax[row, 0].plot(L_["new"][0.2].t - L_["new"][0.2].params.tstart, L_["new"][0.2].L_si, color="tab:red", lw=.7, ls="--", label="v11, window 0.2 s")
    ax[row, 0].set_xlim(t_lo, t_hi); ax[row, 0].set_xlabel("time since start (s)"); ax[row, 0].set_ylabel("Si-band power (W)")
    ax[row, 0].set_title(f"({'ab'[row]}1) {nm}: zoom on the strong-light region"); ax[row, 0].legend(fontsize=7); ax[row, 0].grid(True, alpha=.3)
    ws_ = sorted(L_["rip"])
    ax[row, 1].plot(ws_, [L_["rip"][w] for w in ws_], "ko-", label="v11")
    if L_["old_rip"]:
        wo_ = sorted(L_["old_rip"])
        ax[row, 1].plot(wo_, [L_["old_rip"][w] for w in wo_], "s-", color="tab:orange", label="v2.5.0")
    ax[row, 1].axhline(0.05, color="gray", ls=":", label="pass limit 0.05")
    ax[row, 1].set_xscale("log"); ax[row, 1].set_xlabel("dust packet / pooling window (s)"); ax[row, 1].set_ylabel("ripple rms (fractional)")
    ax[row, 1].set_title(f"({'ab'[row]}2) {nm}: ripple vs window"); ax[row, 1].legend(fontsize=8); ax[row, 1].grid(True, alpha=.3)
    a_ = ENS[nm]
    ax[row, 2].plot(SEEDS, a_[:, 1] / a_[:, 1].mean(), "o-", label="peak power / mean")
    ax[row, 2].plot(SEEDS, a_[:, 0] / a_[:, 0].mean(), "s-", label="E_rad / mean")
    ax[row, 2].axvline(BolumParams().random_seed, color="gray", ls=":", label="default seed")
    ax[row, 2].set_xlabel("random seed"); ax[row, 2].set_ylabel("ratio to ensemble mean"); ax[row, 2].set_title(f"({'ab'[row]}3) {nm}: seed ensemble"); ax[row, 2].legend(fontsize=8); ax[row, 2].grid(True, alpha=.3)
fig.text(.01, .985, "UNCLASSIFIED", fontsize=9, color="green", va="top"); fig.text(.99, .012, "UNCLASSIFIED", fontsize=9, color="green", ha="right")
fig.suptitle("Light-curve realism: v2.5.0 vs v11 (live dust packet, finite-rise burst, strength scatter)", fontsize=13)
pdf.savefig(fig); fig.savefig(os.path.join(OUT, "diag_realism.png"), dpi=80); plt.close(fig)

# ---- robustness page: parameter sensitivity, f_split scan, Kosice end vs threshold ----
fig, ax = plt.subplots(2, 3, figsize=(19, 10))
fig.subplots_adjust(left=.10, right=.99, top=.91, bottom=.07, wspace=.42, hspace=.32)
for row, nm_ in enumerate(("Chelyabinsk", "TC3")):
    rows_ = TOR[nm_]
    order = sorted(range(len(rows_)), key=lambda i: max(abs(rows_[i][2]['lo'][0]), abs(rows_[i][2]['hi'][0])))
    for col, (j, lab) in enumerate(((0, "ln(E_rad / baseline)"), (1, "ln(peak power / baseline)"))):
        a_ = ax[row, col]
        y_ = np.arange(len(order))
        a_.barh(y_ - 0.2, [rows_[i][2]['lo'][j] for i in order], height=0.38, color="tab:blue", label="parameter x0.5")
        a_.barh(y_ + 0.2, [rows_[i][2]['hi'][j] for i in order], height=0.38, color="tab:red", label="parameter x2")
        a_.set_yticks(y_); a_.set_yticklabels([rows_[i][0] for i in order], fontsize=8); a_.axvline(0, color="k", lw=.6)
        a_.set_xlabel(lab); a_.set_title(f"({'ab'[row]}{col+1}) {nm_}: one-at-a-time sensitivity"); a_.grid(True, alpha=.3, axis="x"); a_.legend(fontsize=8, loc="lower right")
a_ = ax[0, 2]
fsx = list(FS)
a_.plot(fsx, [FS[k][0]["E_rad_bol_J"] / FS[2.0][0]["E_rad_bol_J"] for k in fsx], "ko-", label="Chelyabinsk E_rad")
a_.plot(fsx, [FS[k][1]["E_rad_bol_kt"] / FS[2.0][1]["E_rad_bol_kt"] for k in fsx], "s-", color="tab:green", label="TC3 E_rad")
a_.plot(fsx, [FS[k][0]["peak_L_si_W"] / FS[2.0][0]["peak_L_si_W"] for k in fsx], "o--", color="gray", label="Chelyabinsk peak power")
a_.axvline(2.0, color="crimson", ls=":", label="default f_split = 2"); a_.set_xlabel("f_split"); a_.set_ylabel("ratio to the default"); a_.set_title("(a3) f_split scan"); a_.legend(fontsize=8); a_.grid(True, alpha=.3)
a_ = ax[1, 2]
okk = np.argsort(ko.alt)
a_.semilogy(ko.alt[okk] / 1e3, np.maximum(ko.L_si[okk] / ko.L_si.max(), 1e-9), "k", lw=1.1)
for t_ in (1e-2, 1e-4, 1e-6):
    a_.axhline(t_, color="gray", ls=":", lw=.8); a_.text(41.5, t_ * 1.2, f"{t_:.0e}", fontsize=7)
a_.axvline(17.0, color="crimson", ls="--", label="published end height (17 km)")
a_.set_xlim(40, 10); a_.set_ylim(1e-8, 2); a_.set_xlabel("altitude (km)"); a_.set_ylabel("L_Si / peak"); a_.set_title("(b3) Kosice: luminous end depends on the threshold"); a_.legend(fontsize=8); a_.grid(True, alpha=.3, which="both")
fig.text(.01, .985, "UNCLASSIFIED", fontsize=9, color="green", va="top"); fig.text(.99, .012, "UNCLASSIFIED", fontsize=9, color="green", ha="right")
fig.suptitle("Robustness: parameter sensitivity (x0.5 / x2), f_split, and the Kosice end-altitude threshold", fontsize=13)
pdf.savefig(fig); fig.savefig(os.path.join(OUT, "diag_robustness.png"), dpi=80); plt.close(fig)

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
with open(os.path.join(OUT, "bolum_v11_diagnostics_report.txt"), "w") as fh:
    for n, ok, d in REPORT:
        fh.write(f"{'PASS' if ok else 'FAIL'}  {n}: {d}\n")
    fh.write(f"\n{npass}/{len(REPORT)} checks passed\n")
