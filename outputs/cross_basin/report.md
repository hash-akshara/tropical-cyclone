# Phase 11: Frozen models on every basin

Frozen models (trained on Indian Ocean only) scored on past storms of every other basin, using the same ERA5 + GridSat inputs they were trained on (SETCD). No refitting.

Generated 2026-11-18 06:31 UTC. Phase model: `outputs/frozen_v2/phase_classifier_m4_full.joblib`. Indian Ocean reference is the validation split (the test split stays locked); val was used for some model choices, so it is mildly optimistic.

## Coverage

| Group | Storms | Fixes | Status |
|---|---:|---:|---|
| WP | 1,185 | 41,354 | tested_weaker |
| EP | 786 | 22,000 | tested_weaker |
| NA | 607 | 16,825 | tested_weaker |
| SP | 434 | 14,367 | tested_weaker |
| SA | 2 | 41 | limited |
| ALL_OTHER_BASINS | 3,014 | 94,587 | reference |
| ALL_IO_VAL | 145 | 4,331 | reference |
| NI_VAL | 42 | 783 | reference |
| SI_VAL | 103 | 3,548 | reference |

## +6h forecast

| Group | Fixes | Track err M4 (km) | Const. vel. (km) | Skill vs CV | Map wind MAE (kt) | Persistence (kt) | Wind bias (kt) | Wind 80% cover | Inside map circle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| WP | 31,543 | 34.9 | 33.8 | -3.2% | 3.3 | 3.9 | -1.1 | 85.8% | 63.6% |
| EP | 21,019 | 27.8 | 25.5 | -9.1% | 2.9 | 3.5 | -0.7 | 85.2% | 69.6% |
| NA | 16,201 | 43.2 | 38.8 | -11.4% | 3.1 | 3.3 | -0.9 | 86.7% | 59.0% |
| SP | 10,490 | 31.5 | 32.9 | 4.2% | 3.0 | 3.7 | -0.6 | 84.8% | 63.9% |
| SA | 39 | 38.3 | 42.2 | 9.3% | 2.1 | 2.1 | -0.3 | 92.3% | 48.7% |
| ALL_OTHER_BASINS | 79,292 | 34.3 | 32.5 | -5.4% | 3.1 | 3.6 | -0.9 | 85.7% | 64.3% |
| ALL_IO_VAL | 3,255 | 27.4 | 29.3 | 6.6% | 2.8 | 3.5 | -0.4 | 82.4% | 65.0% |
| NI_VAL | 561 | 30.6 | 33.5 | 8.5% | 2.9 | 3.6 | -0.4 | 85.0% | 62.9% |
| SI_VAL | 2,694 | 26.7 | 28.5 | 6.1% | 2.8 | 3.4 | -0.4 | 81.8% | 65.4% |

## +12h forecast

| Group | Fixes | Track err M4 (km) | Const. vel. (km) | Skill vs CV | Map wind MAE (kt) | Persistence (kt) | Wind bias (kt) | Wind 80% cover | Inside map circle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| WP | 30,451 | 76.9 | 77.0 | 0.2% | 6.6 | 7.5 | -3.3 | 78.7% | 56.1% |
| EP | 20,233 | 65.3 | 58.6 | -11.5% | 5.7 | 6.9 | -2.7 | 82.4% | 61.7% |
| NA | 15,594 | 104.9 | 91.8 | -14.3% | 7.9 | 6.4 | -5.8 | 72.0% | 47.9% |
| SP | 10,102 | 68.8 | 75.0 | 8.3% | 5.5 | 7.1 | -1.9 | 81.3% | 61.3% |
| SA | 37 | 83.0 | 89.6 | 7.4% | 3.9 | 3.6 | -2.1 | 78.4% | 56.8% |
| ALL_OTHER_BASINS | 76,417 | 78.4 | 74.9 | -4.7% | 6.5 | 7.0 | -3.5 | 78.7% | 56.6% |
| ALL_IO_VAL | 3,136 | 57.6 | 66.2 | 13.0% | 4.8 | 6.6 | -0.1 | 80.9% | 65.3% |
| NI_VAL | 534 | 57.6 | 70.5 | 18.3% | 4.8 | 6.7 | -0.1 | 83.0% | 63.7% |
| SI_VAL | 2,602 | 57.6 | 65.3 | 11.8% | 4.8 | 6.6 | -0.1 | 80.4% | 65.6% |

## +24h forecast

| Group | Fixes | Track err M4 (km) | Const. vel. (km) | Skill vs CV | Map wind MAE (kt) | Persistence (kt) | Wind bias (kt) | Wind 80% cover | Inside map circle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| WP | 28,279 | 178.2 | 187.5 | 5.0% | 11.7 | 13.8 | -6.4 | 81.8% | 48.9% |
| EP | 18,664 | 153.9 | 143.5 | -7.2% | 10.2 | 12.9 | -5.8 | 71.7% | 53.6% |
| NA | 14,384 | 264.5 | 229.5 | -15.3% | 15.4 | 11.4 | -13.0 | 57.7% | 33.6% |
| SP | 9,329 | 164.7 | 185.4 | 11.2% | 9.8 | 13.2 | -4.3 | 79.2% | 57.4% |
| SA | 33 | 178.7 | 181.0 | 1.3% | 5.5 | 5.8 | -3.0 | 78.8% | 45.5% |
| ALL_OTHER_BASINS | 70,689 | 187.5 | 184.1 | -1.9% | 11.8 | 13.0 | -7.3 | 73.9% | 48.2% |
| ALL_IO_VAL | 2,898 | 130.2 | 158.8 | 18.0% | 8.2 | 12.2 | -0.4 | 81.5% | 65.2% |
| NI_VAL | 480 | 120.5 | 158.7 | 24.1% | 8.2 | 12.0 | 0.2 | 82.9% | 63.7% |
| SI_VAL | 2,418 | 132.2 | 158.8 | 16.8% | 8.2 | 12.2 | -0.6 | 81.3% | 65.5% |

## Rapid intensification and alerts (+24h)

| Group | RI events | ROC-AUC | PR-AUC | Base rate | L1 POD / FAR | L2 POD / FAR (onset ≥64 kt) |
|---|---:|---:|---:|---:|---:|---:|
| WP | 1,870 | 0.841 | 0.267 | 6.6% | 0.57 / 0.74 | 0.84 / 0.51 |
| EP | 1,066 | 0.841 | 0.242 | 5.7% | 0.58 / 0.77 | 0.70 / 0.45 |
| NA | 629 | 0.816 | 0.198 | 4.4% | 0.46 / 0.79 | 0.49 / 0.48 |
| SP | 569 | 0.826 | 0.239 | 6.1% | 0.48 / 0.77 | 0.80 / 0.55 |
| SA | 0 | — | — | —% | — / 1.00 | 0.33 / 0.00 |
| ALL_OTHER_BASINS | 4,134 | 0.836 | 0.244 | 5.8% | 0.54 / 0.76 | 0.73 / 0.50 |
| ALL_IO_VAL | 160 | 0.865 | 0.275 | 5.5% | 0.65 / 0.79 | 0.86 / 0.61 |
| NI_VAL | 27 | 0.833 | 0.244 | 5.6% | 0.41 / 0.81 | 0.75 / 0.67 |
| SI_VAL | 133 | 0.877 | 0.287 | 5.5% | 0.70 / 0.79 | 0.88 / 0.60 |

## Life-cycle phase and satellite intensity

| Group | Phase M4 acc | Phase M4 macro-F1 | Fusion MAE (kt) | Fusion bias (kt) | CNN MAE (kt) | ERA5-only MAE (kt) |
|---|---:|---:|---:|---:|---:|---:|
| WP | 79.7% | 0.751 | 9.5 | -2.6 | 11.6 | 13.4 |
| EP | 75.7% | 0.712 | 10.5 | -7.9 | 10.7 | 13.8 |
| NA | 66.9% | 0.631 | 10.0 | -6.7 | 12.0 | 12.0 |
| SP | 82.1% | 0.799 | 9.3 | -1.9 | 10.7 | 12.4 |
| SA | 75.6% | 0.488 | 6.2 | -4.1 | 5.8 | 12.9 |
| ALL_OTHER_BASINS | 76.8% | 0.731 | 9.8 | -4.8 | 11.3 | 13.1 |
| ALL_IO_VAL | 83.5% | 0.813 | 8.6 | -1.4 | 9.9 | 11.7 |
| NI_VAL | 85.8% | 0.835 | 8.2 | -1.2 | 9.8 | 9.3 |
| SI_VAL | 83.0% | 0.809 | 8.7 | -1.5 | 10.0 | 12.2 |

## Verdicts used by the live map

- **Western North Pacific (WP)**: Tested; skill is clearly lower than in the Indian Ocean for track and wind.
- **Eastern North Pacific (EP)**: Tested; skill is clearly lower than in the Indian Ocean for track (no better than straight-line extrapolation).
- **North Atlantic (NA)**: Tested; skill is clearly lower than in the Indian Ocean for track (no better than straight-line extrapolation) and wind.
- **South Pacific (SP)**: Tested; skill is clearly lower than in the Indian Ocean for track.
- **South Atlantic (SA)**: Only 2 past storms available, too few for a reliable test.
