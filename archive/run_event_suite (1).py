#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_event_suite.py -- run every deck in a folder, compare with the published numbers transcribed with the decks,
and (optionally) show BEFORE / AFTER against an older copy of the model.

Usage:
    python run_event_suite.py DECK_DIR                              # current model only
    python run_event_suite.py DECK_DIR --before OLD_bolum_block_v2.py   # side-by-side before/after
DECK_DIR holds NAME_bolum_in.txt files (as downloaded) or NAME/bolum_in.dat folders.

Peak powers from published absolute magnitudes use Borovicka et al. (2020) Eq. 5:  I = 1500 W x 10^(-0.4 M)  (whole spectrum).
Deck strengths come from the papers (rho*v^2 convention); where a deck says TYPICAL or CHOSEN the value is not event-specific.
These events were NOT used to calibrate the model.  "Before" runs use the old module with ITS OWN defaults.
"""
import os, sys, importlib.util
import numpy as np

M2W = lambda M: 1500.0 * 10 ** (-0.4 * M)
PUB = {   # per deck: published targets (None = not available)
 "jesenice_2009":   dict(end=18.0,  peakL=M2W(-15.0),  first=55.0),
 "zdar_2014":       dict(end=24.71, peakL=M2W(-15.3)),
 "renchen_2018":    dict(end=18.47, peakL=M2W(-13.4)),
 "en150826":        dict(end=28.43, peakL=M2W(-11.5),  first=69.0),
 "en141117":        dict(end=26.17, peakL=M2W(-12.8),  begin=94.71, dur=15.0),
 "en080418":        dict(end=25.05, peakL=M2W(-12.7)),
 "ribbeck_2024bx1": dict(end=21.26, peakL=M2W(-14.4),  first=55.0, peak_alt=34.5, begin=93.3, dur=5.95),
 "bering_2018_usg": dict(peak_alt=25.6, Erad=1.3e14),
 "bering_2018_infra": dict(peak_alt=25.6, Erad=1.3e14),
}

def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m

def end_alt(res, frac):
    idx = np.flatnonzero(res.L_si > frac * res.L_si.max())
    return float(res.alt[idx[-1]]) / 1e3 if len(idx) else float("nan")

def lum_duration(res, h_begin, frac=1e-3):
    a = res.alt / 1e3
    ib = np.flatnonzero(a <= h_begin)
    idx = np.flatnonzero(res.L_si > frac * res.L_si.max())
    return float(res.t[idx[-1]] - res.t[ib[0]]) if len(ib) and len(idx) else float("nan")

def list_decks(decks_dir):
    out = []
    for name in sorted(os.listdir(decks_dir)):
        if name.endswith("_bolum_in.txt"):
            out.append((name[:-len("_bolum_in.txt")], os.path.join(decks_dir, name)))
        elif os.path.isfile(os.path.join(decks_dir, name, "bolum_in.dat")):
            out.append((name, os.path.join(decks_dir, name, "bolum_in.dat")))
    return out

def run_all(B, decks_dir):
    rows = {}
    for name, f in list_decks(decks_dir):
        p = B.rdinput(f)
        r = B.run_bolide(p); s = r.summary; pub = PUB.get(name, {})
        rows[name] = dict(name=name, p=p, s=s, pub=pub, end3=end_alt(r, 1e-3),
                          dur=lum_duration(r, pub["begin"]) if "begin" in pub else float("nan"))
    return rows

def stats(rows):
    real = [d for d in rows.values() if d["pub"]]
    rr = np.array([d["s"]["peak_L_bol_W"] / d["pub"]["peakL"] for d in real if "peakL" in d["pub"]])
    ee = np.array([d["end3"] - d["pub"]["end"] for d in real if "end" in d["pub"]])
    return dict(n=len(rr), gm=float(np.exp(np.mean(np.log(rr)))), sd=float(np.std(np.log(rr))),
                end_bias=float(np.mean(ee)), end_mae=float(np.mean(np.abs(ee))),
                refused=int(sum(d["s"]["split_refused"] for d in rows.values())),
                n_refused=int(sum(1 for d in rows.values() if d["s"]["split_refused"])))

def fmt(x, f, w):
    return (f"{x:{f}}" if np.isfinite(x) else "-").rjust(w)

def table_single(rows):
    out = [f"{'event':20s} {'d(m)':>5s} {'KE0 kt':>8s} {'peak L_bol W':>12s} {'(pub)':>9s} {'ratio':>6s} | {'peak alt':>8s} {'(pub)':>6s} | {'end@1e-3':>8s} {'(pub)':>6s} | {'E_rad J':>9s} {'(pub)':>8s} | {'dur s':>6s} {'(pub)':>6s} | refused"]
    for d in rows.values():
        s, pub = d["s"], d["pub"]
        ratio = s["peak_L_bol_W"] / pub["peakL"] if "peakL" in pub else float("nan")
        out.append(f"{d['name']:20s} {d['p'].diameter:5.2f} {s['KE0_kt']:8.4f} {s['peak_L_bol_W']:12.2e} {pub.get('peakL', float('nan')):9.2e} {fmt(ratio,'.2f',6)} | "
                   f"{s['alt_peak_L_km']:8.1f} {fmt(pub.get('peak_alt', float('nan')),'.1f',6)} | {d['end3']:8.1f} {fmt(pub.get('end', float('nan')),'.1f',6)} | "
                   f"{s['E_rad_bol_J']:9.2e} {pub.get('Erad', float('nan')):8.1e} | {fmt(d['dur'],'.2f',6)} {fmt(pub.get('dur', float('nan')),'.2f',6)} | {s['split_refused']}")
    return "\n".join(out)

def table_compare(old, new):
    out = ["BEFORE -> AFTER   (peak power ratio = model / published;  end@1e-3 = altitude of last sample above 1e-3 of peak, km)"]
    out.append(f"{'event':20s} | {'peak-power ratio':>17s} | {'end@1e-3 (pub)':>19s} | {'E_rad J (pub)':>23s} | {'refused':>9s} | {'groups max':>10s} | {'duration s (pub)':>18s}")
    for k in new:
        o, n = old[k], new[k]; pub = n["pub"]
        def ratio(d): return d["s"]["peak_L_bol_W"] / pub["peakL"] if "peakL" in pub else float("nan")
        e_pub = f"({pub['Erad']:.1e})" if "Erad" in pub else ""
        end_pub = f"({pub['end']:.1f})" if "end" in pub else ""
        d_pub = f"({pub['dur']:.2f})" if "dur" in pub else ""
        out.append(f"{k:20s} | {fmt(ratio(o),'.2f',7)} -> {fmt(ratio(n),'.2f',6)}  | {fmt(o['end3'],'.1f',5)} -> {fmt(n['end3'],'.1f',5)} {end_pub:>7s} | "
                   f"{o['s']['E_rad_bol_J']:.2e} -> {n['s']['E_rad_bol_J']:.2e} {e_pub:>9s} | {o['s']['split_refused']:>3d} -> {n['s']['split_refused']:<3d} | "
                   f"{o['s']['n_groups_max']:>4d} -> {n['s']['n_groups_max']:<4d} | {fmt(o['dur'],'.2f',5)} -> {fmt(n['dur'],'.2f',5)} {d_pub}")
    so, sn = stats(old), stats(new)
    out.append("")
    out.append(f"peak-power ratio over {sn['n']} events:  geometric mean {so['gm']:.2f} -> {sn['gm']:.2f}   (1.00 is perfect);   scatter (std of ln) {so['sd']:.2f} -> {sn['sd']:.2f}")
    out.append(f"luminous-end altitude minus published (events with an end height):  mean bias {so['end_bias']:+.1f} -> {sn['end_bias']:+.1f} km;  mean |error| {so['end_mae']:.1f} -> {sn['end_mae']:.1f} km")
    out.append(f"refused breakups (all decks): {so['refused']} in {so['n_refused']} decks -> {sn['refused']} in {sn['n_refused']} decks")
    return "\n".join(out)

if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    decks_dir = args[0] if args else "decks"
    here = os.path.dirname(os.path.abspath(__file__))
    Bnew = load_module(os.path.join(here, "bolum_block_v2.py"), "bolum_new")
    new = run_all(Bnew, decks_dir)
    print(f"bolum v{Bnew.__version__} - {len(new)} decks")
    if "--before" in sys.argv:
        Bold = load_module(sys.argv[sys.argv.index("--before") + 1], "bolum_old")
        old = run_all(Bold, decks_dir)
        print(f"BEFORE = v{Bold.__version__}, AFTER = v{Bnew.__version__}\n")
        print(table_compare(old, new))
        print("\n--- AFTER, full table ---")
    print(table_single(new))
    s = stats(new)
    print(f"\npeak-power ratio model/published over {s['n']} events: geometric mean {s['gm']:.2f}, scatter {s['sd']:.2f}; "
          f"end-altitude bias {s['end_bias']:+.1f} km (mean |err| {s['end_mae']:.1f} km)")
