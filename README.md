# BOLUM v11.2 package

Tested with Python 3.12, numpy 2.5, scipy 1.18, matplotlib 3.11.  Needs only those three.  Everything runs from this directory.

## Files
| File | Purpose |
|---|---|
| `bolum_block_v11.py` | the model (version 11.2); `python bolum_block_v11.py -h` for the command line |
| `bolum_block_v2_before_2_5_0.py` | your previous release, used for the before/after comparisons |
| `bolum_diagnostics_v11.py` | full verification / convergence / validation suite (sections A-O, 141 checks) |
| `run_event_suite_v11.py` | runs every deck, both versions, prints event table and target residuals |
| `event_targets.py` | published / deck-stated targets and the ASSUMED tolerances used by the suite and section O |
| `scan_global.py` | the 13-variant x 7-event x 3-seed global-parameter scan (about 6 min on one core) |
| `decks/` | the 18 event decks (Zdar's `strength_secondary` is calibrated to 4 MPa, see the comment in that deck) |
| `results/` | outputs from the runs described in `BOLUM_handoff_v11_2.md` |
| `BOLUM_handoff_v11_2.md` | state, results, known weaknesses, open items |

## Run
```
python bolum_diagnostics_v11.py out            # ~10 min; writes out/bolum_v11_diagnostics.pdf, ..._report.txt, PNGs; expect 140/141 (Renchen peak is a known limitation)
python run_event_suite_v11.py decks suite_out --before bolum_block_v2_before_2_5_0     # ~1 min
python run_event_suite_v11.py decks suite_out --set eta_erosion=0.05 f_split=2          # override any parameter on the current module
python bolum_block_v11.py decks/Chelyabinsk_bolum_in.dat                               # one deck (see -h)
python scan_global.py                          # global scan; writes scan_global.pkl and prints the chi2 table
```
The diagnostics skip the before/after parts (with a note) if `bolum_block_v2_before_2_5_0.py` is missing, and section O if `event_targets.py` or `decks/` is missing.
Set `BOLUM_DECKS=/path/to/decks` to point the diagnostics at a different deck directory.

## Notes
* Run times assume one core; results are deterministic for a given `random_seed` (default 2).
* Target tolerances in `event_targets.py` are assumed scatter, not published error bars.
* The decks other than Zdar are exactly as you supplied them.
