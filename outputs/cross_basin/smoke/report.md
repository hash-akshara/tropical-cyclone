# Phase 11: Frozen models on every basin

Frozen models (trained on Indian Ocean only) scored on past storms of every other basin, using the same ERA5 + GridSat inputs they were trained on (SETCD). No refitting.

Generated 2026-11-16 19:09 UTC. Phase model: `outputs/frozen_v2/phase_classifier_m4_full.joblib`. Indian Ocean reference is the validation split (the test split stays locked); val was used for some model choices, so it is mildly optimistic.

## Coverage

| Group | Storms | Fixes | Status |
|---|---:|---:|---|
| WP | 5 | 176 | limited |
| EP | 5 | 208 | limited |
| NA | 5 | 110 | limited |
| SP | 5 | 145 | limited |
| ALL_OTHER_BASINS | 20 | 639 | reference |
| ALL_IO_VAL | 145 | 4,331 | reference |
| NI_VAL | 42 | 783 | reference |
| SI_VAL | 103 | 3,548 | reference |

## +6h forecast

| Group | Fixes | Track err M4 (km) | Const. vel. (km) | Skill vs CV | Map wind MAE (kt) | Persistence (kt) | Wind bias (kt) | Wind 80% cover | Inside map circle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| WP | 148 | 26.9 | 29.3 | 8.3% | 3.6 | 4.8 | -0.4 | 81.1% | 73.6% |
| EP | 203 | 25.4 | 24.5 | -3.7% | 3.5 | 4.4 | -1.0 | 84.7% | 71.4% |
| NA | 105 | 33.6 | 32.2 | -4.2% | 2.1 | 3.0 | -0.4 | 91.4% | 66.7% |
| SP | 106 | 31.8 | 36.2 | 12.4% | 4.5 | 6.9 | -0.6 | 74.5% | 57.5% |
| ALL_OTHER_BASINS | 562 | 28.5 | 29.4 | 3.1% | 3.4 | 4.7 | -0.7 | 83.1% | 68.5% |
| ALL_IO_VAL | 3,255 | 27.4 | 29.3 | 6.6% | 2.8 | 3.5 | -0.4 | 82.4% | 65.0% |
| NI_VAL | 561 | 30.6 | 33.5 | 8.5% | 2.9 | 3.6 | -0.4 | 85.0% | 62.9% |
| SI_VAL | 2,694 | 26.7 | 28.5 | 6.1% | 2.8 | 3.4 | -0.4 | 81.8% | 65.4% |

## +12h forecast

| Group | Fixes | Track err M4 (km) | Const. vel. (km) | Skill vs CV | Map wind MAE (kt) | Persistence (kt) | Wind bias (kt) | Wind 80% cover | Inside map circle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| WP | 143 | 53.6 | 63.3 | 15.4% | 6.4 | 9.2 | 0.1 | 75.5% | 73.4% |
| EP | 198 | 57.5 | 55.0 | -4.7% | 6.8 | 8.6 | -2.7 | 79.8% | 66.7% |
| NA | 100 | 77.9 | 74.4 | -4.6% | 5.2 | 6.2 | -3.0 | 83.0% | 61.0% |
| SP | 101 | 70.3 | 79.8 | 11.8% | 10.2 | 13.3 | -4.2 | 66.3% | 55.4% |
| ALL_OTHER_BASINS | 542 | 62.6 | 65.4 | 4.2% | 7.0 | 9.2 | -2.3 | 76.8% | 65.3% |
| ALL_IO_VAL | 3,136 | 57.6 | 66.2 | 13.0% | 4.8 | 6.6 | -0.1 | 80.9% | 65.3% |
| NI_VAL | 534 | 57.6 | 70.5 | 18.3% | 4.8 | 6.7 | -0.1 | 83.0% | 63.7% |
| SI_VAL | 2,602 | 57.6 | 65.3 | 11.8% | 4.8 | 6.6 | -0.1 | 80.4% | 65.6% |

## +24h forecast

| Group | Fixes | Track err M4 (km) | Const. vel. (km) | Skill vs CV | Map wind MAE (kt) | Persistence (kt) | Wind bias (kt) | Wind 80% cover | Inside map circle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| WP | 133 | 125.8 | 153.1 | 17.8% | 11.6 | 17.1 | 2.0 | 79.7% | 66.2% |
| EP | 188 | 130.5 | 132.6 | 1.6% | 11.4 | 16.0 | -5.6 | 75.5% | 65.4% |
| NA | 90 | 193.7 | 171.9 | -12.7% | 9.3 | 11.9 | -6.4 | 70.0% | 37.8% |
| SP | 91 | 162.3 | 197.9 | 18.0% | 20.4 | 24.3 | -10.2 | 53.8% | 58.2% |
| ALL_OTHER_BASINS | 502 | 146.4 | 156.9 | 6.7% | 12.7 | 17.1 | -4.6 | 71.7% | 59.4% |
| ALL_IO_VAL | 2,898 | 130.2 | 158.8 | 18.0% | 8.2 | 12.2 | -0.4 | 81.5% | 65.2% |
| NI_VAL | 480 | 120.5 | 158.7 | 24.1% | 8.2 | 12.0 | 0.2 | 82.9% | 63.7% |
| SI_VAL | 2,418 | 132.2 | 158.8 | 16.8% | 8.2 | 12.2 | -0.6 | 81.3% | 65.5% |

## Rapid intensification and alerts (+24h)

| Group | RI events | ROC-AUC | PR-AUC | Base rate | L1 POD / FAR | L2 POD / FAR (onset ≥64 kt) |
|---|---:|---:|---:|---:|---:|---:|
| WP | 10 | 0.773 | 0.283 | 7.5% | 0.50 / 0.76 | 0.73 / 0.60 |
| EP | 12 | 0.836 | 0.226 | 6.4% | 0.75 / 0.81 | 0.91 / 0.25 |
| NA | 4 | 0.958 | 0.618 | 4.4% | 0.75 / 0.80 | 1.00 / 0.43 |
| SP | 19 | 0.637 | 0.257 | 20.9% | 0.05 / 0.80 | 0.69 / 0.08 |
| ALL_OTHER_BASINS | 45 | 0.715 | 0.216 | 9.0% | 0.40 / 0.80 | 0.81 / 0.34 |
| ALL_IO_VAL | 160 | 0.865 | 0.275 | 5.5% | 0.65 / 0.79 | 0.86 / 0.61 |
| NI_VAL | 27 | 0.833 | 0.244 | 5.6% | 0.41 / 0.81 | 0.75 / 0.67 |
| SI_VAL | 133 | 0.877 | 0.287 | 5.5% | 0.70 / 0.79 | 0.88 / 0.60 |

## Life-cycle phase and satellite intensity

| Group | Phase M4 acc | Phase M4 macro-F1 | Fusion MAE (kt) | Fusion bias (kt) | CNN MAE (kt) | ERA5-only MAE (kt) |
|---|---:|---:|---:|---:|---:|---:|
| WP | 84.1% | 0.809 | 7.4 | 0.9 | 9.6 | 11.6 |
| EP | 69.7% | 0.691 | 10.4 | -6.7 | 13.2 | 13.1 |
| NA | 87.3% | 0.738 | 13.8 | -8.1 | 13.4 | 13.8 |
| SP | 89.0% | 0.883 | 10.4 | -5.8 | 12.4 | 17.9 |
| ALL_OTHER_BASINS | 81.1% | 0.811 | 10.3 | -4.8 | 12.2 | 13.8 |
| ALL_IO_VAL | 83.5% | 0.813 | 8.6 | -1.4 | 9.9 | 11.7 |
| NI_VAL | 85.8% | 0.835 | 8.2 | -1.2 | 9.8 | 9.3 |
| SI_VAL | 83.0% | 0.809 | 8.7 | -1.5 | 10.0 | 12.2 |

## Verdicts used by the live map

- **Western North Pacific (WP)**: Only 5 past storms available, too few for a reliable test.
- **Eastern North Pacific (EP)**: Only 5 past storms available, too few for a reliable test.
- **North Atlantic (NA)**: Only 5 past storms available, too few for a reliable test.
- **South Pacific (SP)**: Only 5 past storms available, too few for a reliable test.
