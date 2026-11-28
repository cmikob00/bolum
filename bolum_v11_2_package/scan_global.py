import sys, json, numpy as np, importlib, concurrent.futures as cf
import event_targets as T
EV = ["Chelyabinsk","2008TC3","Kosice","Jesenice","Renchen","Ribbeck","Zdar"]
PER = {"Zdar": {"strength_secondary": 4.0e6}}
SEEDS = (1,2,3)
VARS = {
 "default": {},
 "overload exp1 eta.107": dict(erosion_overload_exp=1.0, eta_erosion=0.107),
 "f_split 1.75": dict(f_split=1.75), "f_split 2.5": dict(f_split=2.5), "f_split 3.0": dict(f_split=3.0),
 "eta_thick x0.85": dict(eta_thick_bol=None, _f=("eta_thick_bol",0.85)), "eta_thick x1.15": dict(_f=("eta_thick_bol",1.15)),
 "lum_r_half x0.7": dict(_f=("lum_r_half",0.7)), "lum_r_half x1.4": dict(_f=("lum_r_half",1.4)),
 "c_spread x0.7": dict(_f=("c_spread",0.7)), "c_spread x1.4": dict(_f=("c_spread",1.4)),
 "eta_erosion 0.03": dict(eta_erosion=0.03), "eta_erosion 0.08": dict(eta_erosion=0.08),
}
def one(args):
    vname, ev, seed = args
    import bolum_block_v11 as B
    p = B.rdinput(f"decks/{ev}_bolum_in.dat"); p.random_seed = seed
    ov = dict(VARS[vname]); f = ov.pop("_f", None); ov.pop("eta_thick_bol", None) if f else None
    for k, v in {**ov, **PER.get(ev, {})}.items(): setattr(p, k, v)
    if f: setattr(p, f[0], getattr(p, f[0]) * f[1])
    r = B.run_bolide(p)
    return vname, ev, seed, T.residuals(ev, r)
if __name__ == "__main__":
    jobs = [(v, e, s) for v in VARS for e in EV for s in SEEDS]
    out = {}
    with cf.ProcessPoolExecutor(max_workers=min(8, __import__("os").cpu_count())) as ex:
        for vname, ev, seed, res in ex.map(one, jobs):
            out.setdefault(vname, {}).setdefault(ev, []).append(res)
    import pickle; pickle.dump(out, open("scan_global.pkl", "wb"))
    print(f"{'variant':24s} {'chi2/seed':>9s} {'n':>3s} | " + " ".join(f"{e[:6]:>7s}" for e in EV))
    for v, d in out.items():
        chi = np.mean([sum(z*z for ev in EV for (_,_,_,z,_) in d[ev][i]) for i in range(len(SEEDS))]); n = sum(len(d[ev][0]) for ev in EV)
        per = [np.mean([sum(z*z for (_,_,_,z,_) in d[ev][i]) for i in range(len(SEEDS))]) for ev in EV]
        print(f"{v:24s} {chi:9.1f} {n:3d} | " + " ".join(f"{x:7.2f}" for x in per))
