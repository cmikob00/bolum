# BOLUM hand-off summary, version 11.2

## Project goal (unchanged)
Fast reduced-order Python model of bolide entry, fragmentation and light output, 0.1 m to 20+ m, run time well under a minute, Si-band (0.4-1.1 um) light with bolometric recoverable.  Strengths are stagnation pressure rho v^2.

## State
* `bolum_block_v11.py` is version **11.2**, `bolum_diagnostics_v11.py` passes **140 of 141** checks (the one failure is Renchen's peak magnitude, a documented limitation).  All 18 decks run, 1.7 s mean per run, energy ledger 1.8e-14, mass ledger 9e-15.
* Defaults changed from v11.0 by < 0.3% in E_rad and < 0.2% in peak power (floor rule below).

## Changes since the v11 hand-off
1. **Group array and minimum child mass.**  The array is 88-98% solid fragments, set by cascade depth.  New `m_min_frag_rel = 1e-5` (floor = max(min(1 kg, 1e-3 m0), 1e-5 m0)); `max_groups` 512 -> 2048.  Chelyabinsk 521 -> 367 groups; weak 25 m 1620 -> 157 groups, 4.4 -> 2.1 s.  Cap refusals (warn) are now separate from floor refusals (silent, expected).
2. **Overload-scaled erosion** (`erosion_overload_exp`, default 0 = v11.0 bit-identical).  **Stays OFF**: on the full suite it is worse than the default (chi2 +2.1 vs seed noise ~1.2; Kosice and Zdar worse).  Its original motivation (Kosice's end) came from the wrong end criterion, see 4.
3. **Validation** (`validate_params`): bad decks raise; `f_split > f_max` (silently disables all breakups) and `Lambda > 1` warn.
4. **End/begin heights are absolute detection limits.**  New params `mag_limit_end = -2`, `mag_limit_begin = -4` and summary keys `M_peak_abs`, `alt_end_mag_km`, `alt_begin_mag_km` (whole-spectrum convention I = 1500 W x 10^(-0.4 M)).  At M = -2 the model ends at Kosice 16.5 km (pub 17), Jesenice 29.4 (28.43), Renchen 19.8 (18.47), Ribbeck 21.7 (21.3).  The 1%-of-peak end (`alt_end_lum_km`, Kosice 25.0 km) is kept but is not a like-for-like comparison: the light falls ~3 decades between 25 and 17 km.  The diagnostics' Kosice check now uses the magnitude criterion and prints the 1% value.
5. **Event suite** (`run_event_suite_v11.py`, `event_targets.py`, section O of the diagnostics).  18 decks, both versions, residual table, light-curve grid.  25 scored targets over 7 events (Chelyabinsk, TC3, Kosice from the diagnostics constants; Jesenice, Renchen, Ribbeck, Zdar from their deck comments).  **chi2 = 16.2 (0.65 per target).  Tolerances are assumed observational scatter, not published error bars.**
6. **Zdar deck calibrated** (event-specific input, not a model parameter): `strength_secondary` 1 -> 4 MPa.  8-seed ensemble: 1 MPa end 30.2 km, 2 -> 27.6, 3 -> 26.5, 4 -> 23.9 [21.0, 27.2], 5 -> 21.4; 4 MPa also gives peak M -15.32.  Matches published end 24.71 km and peak -15.3.  Seed scatter +-3 km.  Replace with the paper's value if known.
7. **Global calibration scan** (`scan_global.py`, `results/calibration_scan_results.txt`): 13 variants x 7 events x 3 seeds.  The default is at a broad minimum within seed noise; **no global parameter was changed**.  `f_split` is now constrained from above (2.5: +5.3, 3.0: +11.6 in chi2); 1.75 and 2.0 are indistinguishable.

## Results at a glance (default code, seed 2, decks as supplied except Zdar)
| Event | E_rad | Peak M | Peak km | End (M>-2) | Published checks |
|---|---|---|---|---|---|
| Chelyabinsk | 90.1 kt (3.77e14 J) | -28.6 | 28.9 | 11.5 | E 3.75e14 J, peak 29.7 km, dE/dh 109 vs ~80 kt/km |
| 2008TC3 (deck 0.3 MPa) | 0.114 kt | -20.6 | 39.2 | 18.5 | E ~0.1 kt, peak 37.5 km |
| Kosice | 0.0037 kt | -17.8 | 33.5 | 16.5 | end 17 km |
| Jesenice | 9.9e-6 kt | -11.3 | 41.0 | 29.4 | M -11.5, end 28.43 |
| Renchen | 2.7e-5 kt | -12.0 | 33.9 | 19.8 | M -13.4 (miss), end 18.47 |
| Ribbeck | 1.06e-4 kt | -14.1 | 35.4 | 21.6 | M -14.4, end 21.3, flares 35.2 km |
| Zdar | 4.5e-4 kt | -15.3 | 32.6 | 27.0 | M -15.3, end 24.71 (median of 8 seeds 23.9) |

All 18 events are in `results/suite_results.csv`; per-target z-scores in `results/suite_residuals.csv`.

## Known weaknesses
* **Renchen peak** -12.0 vs -13.4 (z +2.9): insensitive to first-phase strength; second-phase 2-3 MPa gains ~1 mag but moves the end to 24-25 km.  Most likely the end flare (not modelled).
* **Begin heights**: model is already M -0.4 to -4 at the 100 km start; at M = -4 errors are -6.5, +4.2, -4.5, -1.3 km (no systematic bias, ~6 km scatter).
* **Light-level residuals**: the four small events are ~0.15-0.3 mag dim; Chelyabinsk peak power ~+20-25% and peak dE/dh +36%.  `eta_thick_bol`/`lum_r_half` do not move the small events; a size-dependent luminous efficiency is an untested hypothesis.  E_rad scales ~linearly with `eta_thick_bol`, fitted to two events.
* **Tunguska** peak dE/dh 16.8 km vs the deck's 5-10 km remark; the lowest reachable is ~13 km (erosion off); this scale is far beyond the 20 m calibration range.  Informal remark, not a verified target.
* **Deck-input inconsistencies** (remarks unverified): Sutter's Mill 0.3 MPa -> first yield 58.6 km (remark 48 km needs ~1.07 MPa); Buzzard Coulee 0.5 MPa -> 46.7 km (remark > 60 km needs ~0.10 MPa); TC3 deck 0.3 MPa vs the diagnostics' section E 0.4 MPa.
* `f_split` and `c_spread` are only weakly constrained; Zdar's end is stochastic (+-3 km); not modelled: melt-layer/temperature-driven ablation, spin, plasma chirps, end flare.

## Open items
* Documentation rows for the live packet, burst release, strength scatter, minimum-child floor and magnitude limits in `bolum_formulation_sources.md` (not uploaded).
* Decide whether to replace the Zdar placeholder with the paper's value, and review the Sutter's Mill / Buzzard Coulee strengths.
* Peak dE/dh (+36%), the small-event dimness, and merging of small co-moving fragments for weak giants.

## Files
`bolum_block_v11.py`, `bolum_diagnostics_v11.py` (needs `event_targets.py` and `decks/` next to it), `run_event_suite_v11.py`, `event_targets.py`, `scan_global.py`, `decks/` (18 decks, Zdar calibrated), `results/` (diagnostics PDF and report, suite CSVs and figure, before/after log, calibration scan).
