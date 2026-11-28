"""event_targets.py -- published (or deck-stated) targets for the event suite, with tolerances.

Every target: (metric, value, sigma, kind, source).  kind 'ln' => residual z = ln(model/value)/sigma, 'abs' => (model-value)/sigma.
sigma is an ASSUMED observational/model tolerance chosen by the code author, not a published error bar.
Sources: [diag] constants already used in bolum_diagnostics_v11.py;  [deck] numbers quoted in the event's *_bolum_in.dat comments;
         [remark] informal remark in a deck (weak: not a verified literature value).
Metrics: E_J (bolometric radiated energy, J), Mpk (peak absolute magnitude, whole spectrum, I = 1500 W 10^-0.4M), alt_pk (altitude of peak light, km),
         alt_dEdh (altitude of peak dE/dh), dEdh (kt/km), end (km, last M < MLIM_END), begin (km, first M < MLIM_BEGIN), yield1 (first-yield altitude, km)."""
import numpy as np
MLIM_END, MLIM_BEGIN = -2.0, -4.0
PI = np.pi
TARGETS = {
 "Chelyabinsk": [("E_J", 3.75e14, 0.22, "ln", "diag"), ("alt_pk", 29.7, 2.5, "abs", "diag"), ("Lpk", 2.7e13 * 4 * PI, 0.4, "ln", "diag"), ("dEdh", 80.0, 0.3, "ln", "diag")],
 "2008TC3":     [("E_J", 0.1 * 4.184e12, 0.3, "ln", "diag"), ("alt_pk", 37.5, 2.5, "abs", "diag"), ("yield1", 49.0, 5.0, "abs", "diag")],   # published flares 53/45 km -> first yield 45-53
 "Kosice":      [("alt_pk", 36.0, 5.0, "abs", "diag"), ("end", 17.0, 2.0, "abs", "diag"), ("yield1", 56.0, 6.0, "abs", "diag")],
 "Jesenice":    [("Mpk", -11.5, 0.5, "abs", "deck"), ("end", 28.43, 2.0, "abs", "deck"), ("begin", 90.04, 6.0, "abs", "deck"), ("yield1", 69.0, 4.0, "abs", "deck")],
 "Renchen":     [("Mpk", -13.4, 0.5, "abs", "deck"), ("end", 18.47, 2.0, "abs", "deck"), ("begin", 80.40, 6.0, "abs", "deck")],
 "Ribbeck":     [("Mpk", -14.4, 0.5, "abs", "deck"), ("end", 21.3, 2.0, "abs", "deck"), ("begin", 93.3, 6.0, "abs", "deck"), ("alt_pk", 35.2, 2.5, "abs", "deck"), ("yield1", 55.0, 4.0, "abs", "deck")],
 "Zdar":        [("Mpk", -15.3, 0.5, "abs", "deck"), ("end", 24.71, 2.0, "abs", "deck"), ("begin", 98.06, 6.0, "abs", "deck")],
 # weak, informal remarks in the decks (reported, not scored)
 "Sutters_Mill":   [("yield1", 48.0, 5.0, "abs", "remark")],
 "Buzzard_Coulee": [("yield1", 60.0, 5.0, "abs", "remark")],
 "Tunguska":       [("alt_dEdh", 7.5, 2.5, "abs", "remark")],
}
SCORED = ("diag", "deck")
def mag(L): return -2.5 * np.log10(np.maximum(L, 1e-30) / 1500.0)
def model_metrics(res):
    s = res.summary; L = res.L_bol; alt = res.alt / 1e3; M = mag(L)
    le = np.flatnonzero(M < MLIM_END); lb = np.flatnonzero(M < MLIM_BEGIN); pk = int(np.argmax(L))
    return dict(E_J=s["E_rad_bol_J"], Mpk=float(M[pk]), Lpk=float(L[pk]), alt_pk=float(alt[pk]), alt_dEdh=s["alt_peak_dEdh_km"], dEdh=s["peak_dEdh_kt_per_km"],
                end=float(alt[le[-1]]) if len(le) else float("nan"), begin=float(alt[lb[0]]) if len(lb) else float("nan"), yield1=s["first_yield_alt_km"])
def residuals(name, res, include_remarks=False):
    m = model_metrics(res); out = []
    for metric, val, sig, kind, src in TARGETS.get(name, []):
        if src not in SCORED and not include_remarks: continue
        mod = m[metric]
        z = (np.log(mod / val) if kind == "ln" else (mod - val)) / sig
        out.append((metric, mod, val, z, src))
    return out
