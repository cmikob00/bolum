#!/usr/bin/env python3
"""run_event_suite_v11.py -- run every <event>_bolum_in.dat deck and compare with published / deck-stated targets.

Usage:  python run_event_suite_v11.py [deck_dir=decks] [outdir=suite_out] [--before bolum_block_v2_before_2_5_0] [--seed N] [--set key=value ...]
Writes  suite_results.csv (one row per event and version), suite_residuals.csv (one row per target), suite_lightcurves.png.
Targets and tolerances live in event_targets.py (tolerances are ASSUMED observational/model scatter, not published error bars).
Magnitudes: whole-spectrum convention of Borovicka et al. (2020), I = 1500 W x 10^(-0.4 M).  End/begin heights use limiting magnitudes -2 / -4."""
import sys, os, glob, importlib, csv, math, argparse
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.getcwd())
import event_targets as T

ap = argparse.ArgumentParser()
ap.add_argument("deck_dir", nargs="?", default="decks"); ap.add_argument("outdir", nargs="?", default="suite_out")
ap.add_argument("--module", default="bolum_block_v11"); ap.add_argument("--before", default=None)
ap.add_argument("--seed", type=int, default=None); ap.add_argument("--set", nargs="*", default=[], help="override parameters on the CURRENT module, e.g. --set eta_erosion=0.1")
a = ap.parse_args()
NEW = importlib.import_module(a.module); OLD = importlib.import_module(a.before) if a.before else None
os.makedirs(a.outdir, exist_ok=True)
over = {k: float(v) for k, v in (kv.split("=") for kv in a.set)}
rows, resid, curves = [], [], {}
for deck in sorted(glob.glob(os.path.join(a.deck_dir, "*_bolum_in.dat"))):
    name = os.path.basename(deck).replace("_bolum_in.dat", "")
    for ver, M in (("new", NEW), ("old", OLD)):
        if M is None: continue
        p = M.rdinput(deck)
        if a.seed is not None and hasattr(p, "random_seed"): p.random_seed = a.seed
        if ver == "new":
            for k, v in over.items(): setattr(p, k, v)
        try:
            r = M.run_bolide(p)
        except Exception as e:
            print(f"{name:18s} {ver}: ERROR {e!r}"); continue
        m = T.model_metrics(r); s = r.summary
        m.update(event=name, version=ver, m0=s["m0"], E_kt=s["E_rad_bol_kt"], solid=100 * s["mass_survived_solid_frac"], groups=s["n_groups_max"], wall=s["wall_s"],
                 end1=s["alt_end_lum_km"], warn=len(s.get("warnings", [])), ke0=s["KE0_kt"])
        rows.append(m); curves[(name, ver)] = r
        if ver == "new":
            for metric, mod, val, z, src in T.residuals(name, r, include_remarks=True): resid.append((name, metric, mod, val, z, src))
print(f"{'event':16s} {'ver':4s} {'m0 kg':>9s} {'KE0 kt':>9s} {'E_rad kt':>9s} {'M_pk':>6s} {'pk@km':>6s} {'dEdh@':>6s} {'kt/km':>8s} {'begin':>6s} {'end':>6s} {'end1%':>6s} {'yield':>6s} {'solid%':>6s} {'grp':>5s} {'s':>4s}")
for m in rows:
    print(f"{m['event']:16s} {m['version']:4s} {m['m0']:9.3g} {m['ke0']:9.3g} {m['E_kt']:9.4g} {m['Mpk']:6.1f} {m['alt_pk']:6.1f} {m['alt_dEdh']:6.1f} {m['dEdh']:8.3g} {m['begin']:6.1f} {m['end']:6.1f} {m['end1']:6.1f} {m['yield1']:6.1f} {m['solid']:6.2f} {m['groups']:5d} {m['wall']:4.1f}")
tot = sum(z * z for *_, z, src in resid if src in T.SCORED); n = sum(1 for *_, src in resid if src in T.SCORED)
print(f"\nTARGET RESIDUALS (current module; z = (model - target)/sigma; |z| > 2 flagged; 'remark' rows are informal deck remarks and are not scored)")
print(f"{'event':16s} {'metric':8s} {'model':>10s} {'target':>10s} {'z':>6s}  src")
for name, metric, mod, val, z, src in resid:
    print(f"{name:16s} {metric:8s} {mod:10.4g} {val:10.4g} {z:+6.2f}  {src}" + ("   <-- |z|>2" if abs(z) > 2 else ""))
print(f"chi2 = {tot:.1f} over {n} scored targets (chi2/n = {tot/max(n,1):.2f})")
cols = ["event", "version", "m0", "ke0", "E_kt", "Mpk", "alt_pk", "alt_dEdh", "dEdh", "begin", "end", "end1", "yield1", "solid", "groups", "wall", "warn"]
with open(os.path.join(a.outdir, "suite_results.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
with open(os.path.join(a.outdir, "suite_residuals.csv"), "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["event", "metric", "model", "target", "z", "source"]); w.writerows(resid)
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    names = sorted({k[0] for k in curves}); nc = 3; nr = math.ceil(len(names) / nc)
    fig, ax = plt.subplots(nr, nc, figsize=(5.6 * nc, 3.1 * nr)); ax = np.atleast_1d(ax).ravel()
    for i, nm in enumerate(names):
        for ver, col, lab in (("old", "tab:orange", "v2.5.0"), ("new", "k", "current")):
            if (nm, ver) in curves:
                r = curves[(nm, ver)]; ax[i].plot(r.alt / 1e3, T.mag(r.L_bol), color=col, lw=.9, label=lab)
        for metric, val, sig, kind, src in T.TARGETS.get(nm, []):
            if metric in ("end", "begin"): ax[i].axvline(val, color="crimson", ls="--", lw=.8)
            if metric == "Mpk": ax[i].axhline(val, color="crimson", ls=":", lw=.8)
        ax[i].set_title(nm, fontsize=10); ax[i].invert_xaxis(); ax[i].invert_yaxis(); ax[i].set_ylim(5, None); ax[i].grid(True, alpha=.3)
        if i == 0: ax[i].legend(fontsize=7)
    for j in range(len(names), len(ax)): ax[j].axis("off")
    fig.supxlabel("altitude (km)   [red: published begin/end heights (dashed), peak magnitude (dotted)]"); fig.supylabel("absolute magnitude (whole spectrum)"); fig.tight_layout()
    fig.savefig(os.path.join(a.outdir, "suite_lightcurves.png"), dpi=70)
except Exception as e:
    print("figure skipped:", e)
