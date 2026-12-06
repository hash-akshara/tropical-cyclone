# Phase 12 Global Model Freeze Manifest

All models below were fitted on the **global train split only** (all basins). The test split was not opened, loaded, scored or inspected before this freeze. The Indian-Ocean freeze (`outputs/frozen/`, `FREEZE_MANIFEST.md`) is unchanged.

Frozen: 2026-11-19 11:48:20

## 1. Split & environment

- Split table: `outputs/global/split_assignment_global.parquet`, SHA-256 `f8d338a11a926ad396fd3ed6fe33170b811046c5825436713ab7d9997bab5769`
- Row table: `outputs/global/global_table.parquet`, SHA-256 `dd2760ccd3d5b5c01ea8c185dc59b9e0b5c5ee0ec5fcf3a7d88e3c5d39fc7245`
- Indian Ocean storms keep their Phase 4a split; other basins: seeded (42) 70/15/15 split stratified by basin x reached RI x reached 64 kt; the 2 South Atlantic storms are in train.
- Phase 11 scored the old frozen models on all non-IO storms (including today's test storms). Nothing was fitted or tuned on those scores.
- Refreeze note (2026-11-19): a first freeze (kept in `outputs/frozen_global_v0_cnn42_1epoch/`) wrongly included the 1-epoch timing-check CNN for seed 42. That CNN was retrained in full and everything refrozen here. The test split was still locked; only the validation report had been run.

Storms by basin and split:

```
split  test  train  val   All
basin                        
EP      118    550  118   786
NA       92    423   92   607
NI       44    196   42   282
SA        0      2    0     2
SI      102    480  103   685
SP       65    304   65   434
WP      178    829  178  1185
All     599   2784  598  3981
```

Package versions: `python` 3.14.0, `platform` macOS-26.5.2-arm64-arm-64bit-Mach-O, `numpy` 2.5.4, `pandas` 3.0.6, `sklearn` 1.9.1, `scipy` 1.18.1, `torch` 2.14.1, `joblib` 1.6.0

## 2. Hyperparameters & thresholds

- Forecast / CQR / noisy regressors: `{'max_iter': 150, 'early_stopping': True, 'n_iter_no_change': 10, 'learning_rate': 0.08, 'max_depth': 6, 'random_state': 42}`
- RI classifiers: `{'class_weight': None, 'max_iter': 150, 'early_stopping': True, 'n_iter_no_change': 10, 'learning_rate': 0.08, 'max_depth': 6, 'random_state': 42}`
- Phase classifiers: `{'class_weight': 'balanced', 'max_iter': 150, 'early_stopping': True, 'n_iter_no_change': 10, 'random_state': 42}`
- ERA5-only intensity: max_iter=200, otherwise as forecast regressors
- CNN: up to 40 epochs, patience 7; Fusion: up to 60 epochs, patience 15; seeds 42/1/2; epoch picked on val MAE
- t1_clean = `0.108962`, t1_noisy = `0.109626` (re-derived on train OOF, POD >= 0.70); L2: +24 h q90 wind >= 64.0 kt; B1: V >= 50 kt; B2: V >= 35 kt and 12 h change >= 10 kt
- CQR widening deltas are per basin (NI, SI, WP, EP, NA, SP; SA uses SP) plus pooled ALL

## 3. Feature lists

- History (24): `['LAT', 'LON', 'hour_sin', 'hour_cos', 'doy_sin', 'doy_cos', 'basin_NI', 'basin_SI', 'basin_WP', 'basin_EP', 'basin_NA', 'basin_SP', 'is_sh', 'current_usa_wind', 'storm_age_hours', 'disp_north_prev6h', 'disp_east_prev6h', 'delta_wind_prev6h', 'disp_north_prev12h', 'disp_east_prev12h', 'delta_wind_prev12h', 'disp_north_prev24h', 'disp_east_prev24h', 'delta_wind_prev24h']`
- ERA5 (15): `['shear_mag_kt', 'shear_u_ms', 'shear_v_ms', 'steer_u_ms', 'steer_v_ms', 'steer_spd_kt', 'q700_ring_gkg', 'min_msl_hpa', 'max_wind10_kt', 'mean_wind10_kt', 'mean_t2m_c', 't300_center_c', 'warm_core_k', 'vort850_cyc_1e5s', 'vort850_peak_1e5s']` (`vort850_cyc_1e5s` = vorticity x sign(lat))
- IR stats (7): `['ir_stat_min', 'ir_stat_center_mean', 'ir_stat_frac_lt_220', 'ir_stat_frac_lt_240', 'ir_stat_center_frac_lt_220', 'ir_stat_center_frac_lt_240', 'ir_stat_std']`
- Phase Model 4: history + ERA5 + IR stats (46)

## 4. Artifact inventory

| File | Bytes | SHA-256 |
|---|---:|---|
| `forecast_m3_hist_disp_north_6h.joblib` | 446,912 | `4a61867208636b1358bdf7e3ec77af75423d60650499c09c95203316c8963d28` |
| `forecast_m4_era5_disp_north_6h.joblib` | 598,798 | `8b7a414d01ca7e82fa6cd254f22fc9113dd832633447cf527ecc5c2a217541b0` |
| `cqr_reg_disp_north_6h_q10.joblib` | 601,374 | `7307db51e606ffb5fd6aa28aa32a92cba1197d3d934cd1c6d9227ccec8df6f48` |
| `cqr_reg_disp_north_6h_q50.joblib` | 601,374 | `f71a0129c7bd06e137dbe88e82b6b3456762256b352eea1f1831b926d4279ea0` |
| `cqr_reg_disp_north_6h_q90.joblib` | 597,454 | `7100f51a2bd6f6e1e59cf550935ebd4b1cf89500f6b540e7c62d0f82df5ca45b` |
| `forecast_m3_hist_disp_east_6h.joblib` | 557,816 | `59acaad10977752a9f9a94f2b3e5d63657bcb3cce9b716be70937ba36bc03ab3` |
| `forecast_m4_era5_disp_east_6h.joblib` | 599,022 | `b318b4d0fb4e1dbd965240656d495620f08d4c738a61f32e8b82e13015e47e71` |
| `cqr_reg_disp_east_6h_q10.joblib` | 601,150 | `fc777c2cfc68b4a77c07f4481baaac7f388f3d9d5782e1b59a59beb518b431fe` |
| `cqr_reg_disp_east_6h_q50.joblib` | 596,222 | `1732706d7c84201dbe66b1326d7cc4428b0ce5b53a714702f11948867c5a4c1d` |
| `cqr_reg_disp_east_6h_q90.joblib` | 601,374 | `a85f08931fb725f5391190180df2dc8608bf709fb31aeb7769afacd8e0d6d05a` |
| `forecast_m3_hist_delta_wind_6h.joblib` | 554,936 | `6529feca4c16787d463a9d0d97ff76c731285ce64756ea715293da44286da5c9` |
| `forecast_m4_era5_delta_wind_6h.joblib` | 593,918 | `74eae5a31eff50b32aae9b7f76904b09de6e1dd466b9dd913135c253ba8794d7` |
| `cqr_reg_delta_wind_6h_q10.joblib` | 601,198 | `e89c93f0d422045ce3334ff3e57840ea7679e78e2ad04648cbcedf4039f068ef` |
| `cqr_reg_delta_wind_6h_q50.joblib` | 601,198 | `7abf2d67822778be4e7bf32f89d2af98be3da6a48b858704c7b70d55100352fd` |
| `cqr_reg_delta_wind_6h_q90.joblib` | 557,614 | `732a56f798f47c3b795222aefa4225fb3148c8e9c1d5c1d88b066226a0d24f50` |
| `forecast_m3_hist_disp_north_12h.joblib` | 558,456 | `71b487711df1819ec5c71eead611be6dfeb952a4baceafa793bf679f7ba562fa` |
| `forecast_m4_era5_disp_north_12h.joblib` | 601,342 | `fd1010d5e5d1b1386bebdb53f76292cbdb3b452d46fe06621e104c434780c8f6` |
| `cqr_reg_disp_north_12h_q10.joblib` | 600,894 | `2f4e3737a9696ead2bc85d16ea010f8f35923ca884575cbe680b699bebf9386d` |
| `cqr_reg_disp_north_12h_q50.joblib` | 601,342 | `41b7db88bb7adbff187d7b8a5282c94e7d8a543ad3202198a251497d540df063` |
| `cqr_reg_disp_north_12h_q90.joblib` | 600,446 | `ab868ebf3c8175bfa69c8d422de93f9fbba30b13516b6094741bdcc131a1f6d4` |
| `forecast_m3_hist_disp_east_12h.joblib` | 552,184 | `30905215813afc4cc6d4fa3fbe39ddcc4791ce320dd2ca139a119990575b2fdb` |
| `forecast_m4_era5_disp_east_12h.joblib` | 601,230 | `1446f20c149561dab83edfb1f67b0e70f79f7c98111e8fd23d58bdfc4764d4a7` |
| `cqr_reg_disp_east_12h_q10.joblib` | 599,662 | `eac628f9448f5f65aa80e2fd2dee2894413e76dc2451d285c58d71bc67015e0d` |
| `cqr_reg_disp_east_12h_q50.joblib` | 597,534 | `5347f089e6d323db5855983900c22a00511990f8a380bce0ad2cc568fa55c980` |
| `cqr_reg_disp_east_12h_q90.joblib` | 600,670 | `47734abdde5b32e2f10c9c4d5908405d687cec3d65122bd01a9bb1bc5fe3fec4` |
| `forecast_m3_hist_delta_wind_12h.joblib` | 554,008 | `dabdf7268ca57e7830471123fcd4461e0600108426b464cc9977fdc3ca05e2bf` |
| `forecast_m4_era5_delta_wind_12h.joblib` | 597,470 | `28972bdd21107b7412f011f1792b2950c9207d95e90dccea8a902207301fb319` |
| `cqr_reg_delta_wind_12h_q10.joblib` | 601,054 | `986596098376ec808d49bc048c3f37d5a9978fe1a581841e997550c2035bb103` |
| `cqr_reg_delta_wind_12h_q50.joblib` | 597,134 | `140bb081338ff9e03d1757b4c542839e5e407082f5a3ad70b2de5335d88e6303` |
| `cqr_reg_delta_wind_12h_q90.joblib` | 598,478 | `4f605def86f2fe1e4a3cf5675cb9707dfa438359b134a01d8be71ee535ccdd16` |
| `forecast_m3_hist_disp_north_24h.joblib` | 562,648 | `834926db7dc11027c7fd3ab4a6e7a873e3f15a73f7155644d99acbeb229096d3` |
| `forecast_m4_era5_disp_north_24h.joblib` | 599,150 | `e570430f10e923e405d9f16fb3b574f1e25526882222cbde3863e8935d52a808` |
| `cqr_reg_disp_north_24h_q10.joblib` | 597,022 | `f4fd01caf6b65eca20f032cf5e42de5ceba2fd0205a475c2451e29748e38c170` |
| `cqr_reg_disp_north_24h_q50.joblib` | 601,054 | `3a585e8b16bb80288c2a4902758ec7f1098b6bd5a196435b52ce54486980a0db` |
| `cqr_reg_disp_north_24h_q90.joblib` | 601,166 | `03ffaac68d73a47a18dafa0f4226a239aefa4d17bd16b4ef3358998a17abc707` |
| `forecast_m3_hist_disp_east_24h.joblib` | 558,056 | `9244de44c4a3eb5346a81e68855e5874c8d37905858957214cc5fb481c74b869` |
| `forecast_m4_era5_disp_east_24h.joblib` | 597,134 | `02b11dfebe9a90fac57dcde3b5155e073436b664b5ea9859a88d1b988496977e` |
| `cqr_reg_disp_east_24h_q10.joblib` | 598,254 | `3f66bdd922a3979cc948bf20a34cda2f305c206bdc13c7a844a62bee9bcbfbd5` |
| `cqr_reg_disp_east_24h_q50.joblib` | 597,806 | `0686e56c10d5f95069b855d2ca29c04807b7d7c2c9c299f69447e6d297b09c57` |
| `cqr_reg_disp_east_24h_q90.joblib` | 599,934 | `67608096967cd8096dceabf643fe51ded0d99cd6f28935eca3eaba947b35f296` |
| `forecast_m3_hist_delta_wind_24h.joblib` | 555,176 | `2eedc85aad63bbf8595226315a2f4927d41d406b6b8fc4d1811f5d3628b37f99` |
| `forecast_m4_era5_delta_wind_24h.joblib` | 599,742 | `ee4445cac58753dcb76a1b73b54e7393aa1e15eb8ac5e6959fb397fdff8d6b78` |
| `cqr_reg_delta_wind_24h_q10.joblib` | 600,862 | `aa8dbc0e74c0181fdb1432a391f893c112fe29f7f83d174d118aa991dab86923` |
| `cqr_reg_delta_wind_24h_q50.joblib` | 599,182 | `bd9031a5f07533a605643131801869c6cc0dc87750860b65d89bacc21636913c` |
| `cqr_reg_delta_wind_24h_q90.joblib` | 599,742 | `2a20731943d63b7605ed016ea0eb17b5858c3dceec9ab843669d4cc8da8bccf3` |
| `cqr_deltas.json` | 2,177 | `07bee3e89e83f747a91b8173821495acc8f33e197f474b4d3ac63986d35ef5e4` |
| `alert_thresholds.json` | 103 | `09d76c413b0ec98e1340893c05ef890c7d8c4f979694d3b0ba45b5409f47ba09` |
| `noisy_cqr_deltas_24h.json` | 199 | `64ea109213963d76076a4d77ec1cfd141e4d6978b1b362310d82a8a2ce74fc3b` |
| `ri_classifier_full_clean.joblib` | 600,376 | `361fa394e1c1005be51d5cf9bdc0fdf8c4ab5f0dae6aa9bb5f136407bf416c53` |
| `ri_classifier_full_noisy.joblib` | 605,592 | `938d63bd4740147921efe3bb14a0217fb18df8e486194ec05f4646b6f05c5538` |
| `ri_isotonic_calibrator_clean.joblib` | 2,631 | `ecc18e9b5e89bf726dd3a9d2c121e89d96a9fc1d4aea6b816d9937155995a1ce` |
| `ri_isotonic_calibrator_noisy.joblib` | 2,567 | `8c0e0f0696c0761f05131165118e2ece0b460983ddcc5f76df123a583c1a25da` |
| `noisy_cqr_reg_delta_wind_24h_q10.joblib` | 606,654 | `f0373861efeb84bb219a87fadf6ad6c5f3f1195d4a40624c987989ffb94fc8e0` |
| `noisy_cqr_reg_delta_wind_24h_q50.joblib` | 606,542 | `b8923b7491cdb87edea64d7aff9bf59de0a2ce2c90294f713bc44dcdf34a8579` |
| `noisy_cqr_reg_delta_wind_24h_q90.joblib` | 606,094 | `af9d67062c7b8021299d90fcb363a1458b09a3b2474b8cbcb339153dd479da63` |
| `phase_classifier_m2_hist.joblib` | 2,197,464 | `d195cc2110712cf4451361cdb056ecd76a864fec4167e78b8754c7c66e6a621b` |
| `phase_classifier_m4_full.joblib` | 2,242,968 | `af22ebf30a6ff6b5ca57a12cf570944b49f5b9a967813c127215d09a0e9863b2` |
| `phase_majority_class.json` | 54 | `2de5f912b2bb6e11aab1faa38c018dfac86a5729d549fd768b8b224f9b30ee67` |
| `intensity_era5_only_regressor.joblib` | 757,864 | `91f418ec926e2ee6ca3d96796a14697a76b9036402ed2c6b63d86601205c1851` |
| `era5_standardization.json` | 1,541 | `5e5d88aeb5752680892d45646828ede0037b53a051fa292fdf3b7032707e8b03` |
| `ir_normalization.parquet` | 2,263 | `9b1d9dd4ee06bf43faf55232eb9c5f1da9b437890d3bc57df8bf9f201d8e46a0` |
| `intensity_cnn_seed42.pt` | 4,002,935 | `e6a5b7888b55ce3ccab3cd574c6b52bfb5fca15e4bd4dd9b5e85f73d7b897a65` |
| `intensity_cnn_seed1.pt` | 4,002,890 | `7b20162caa02a2f134d45becb94464d92b236f58f5cc7797171202169dc37718` |
| `intensity_cnn_seed2.pt` | 4,002,890 | `9698706dc98cff68311b52cddc9a7b9671e3e1b176869c2b778325f5e00a8ddb` |
| `intensity_fusion_seed42.pt` | 4,113,881 | `d913a32b7c62d36d299364087e5d762bde65883da63a57372a97130629a93a97` |
| `intensity_fusion_seed1.pt` | 4,113,829 | `ce1c44257a12450e0c6e89dfd33f5d25e56ef9e9626a165d79c06b4879a61212` |
| `intensity_fusion_seed2.pt` | 4,113,829 | `79c2609d82a96e0a1dacbe673ad8da6f7c0e27c2df14508d7206783bb18ab0c6` |

Network training record (best epoch on val):

- `intensity_cnn_seed42.pt`: {'best_epoch': 40, 'best_val_mae': 9.199, 'epochs_run': 40}
- `intensity_cnn_seed1.pt`: {'best_epoch': 7, 'best_val_mae': 10.207, 'epochs_run': 14}
- `intensity_cnn_seed2.pt`: {'best_epoch': 8, 'best_val_mae': 10.056, 'epochs_run': 15}
- `intensity_fusion_seed42.pt`: {'best_epoch': 54, 'best_val_mae': 8.485, 'epochs_run': 60}
- `intensity_fusion_seed1.pt`: {'best_epoch': 58, 'best_val_mae': 8.452, 'epochs_run': 60}
- `intensity_fusion_seed2.pt`: {'best_epoch': 57, 'best_val_mae': 8.49, 'epochs_run': 60}

## 5. Pre-registered test protocol (one run, needs approval file)

Reported pooled, per basin (NI, SI, WP, EP, NA, SP) and for the IO-only subset (comparable to Phase 10):
1. Track error (mean, median km) and wind MAE / bias at +6/+12/+24 h for persistence, constant velocity, M3, M4 and the map's CQR median.
2. CQR 80% coverage and mean width per target and horizon.
3. RI (+24 h): ROC-AUC, PR-AUC, Brier skill; L1 vs B2 on RI events; L2 vs B1 on 64 kt onset (POD, FAR, PSS).
4. Satellite intensity: Fusion and CNN ensembles and ERA5-only regressor, MAE / bias / 4-stage accuracy.
5. Life-cycle phase: Model 2 and Model 4 accuracy and macro-F1.
6. Side by side, the old Indian-Ocean frozen models on the same test rows.
The live map's basin labels (`basin_skill.json`) are rebuilt from these test results.

## 6. Not refrozen

- Scale-free clusters and 48 h cluster classifiers (IO dashboard only) stay in `outputs/frozen/`.
