# Phase 10 Model Freeze Manifest

This manifest establishes the complete cryptographic inventory and fixed reporting protocol for the frozen model artifacts.
All models listed here were fitted **strictly on the train split only** (no train+val refitting).
The test split was not opened, loaded, scored, or inspected in any manner during or prior to this freeze.

## 1. Cryptographic Split & Environment Integrity
- **Split Assignment Table**: `outputs/split_assignment.parquet`
- **Split Assignment SHA-256**: `01b7c32388c9c4bb32423c5720785710a3806c649abb872c1104d9a293f7a5d3`
- **Package Versions**:
  - `python`: 3.14.0 (v3.14.0:ebf955df7a8, Oct  7 2025, 08:20:14) [Clang 16.0.0 (clang-1600.0.26.6)]
  - `numpy`: 2.5.4
  - `pandas`: 3.0.6
  - `scikit-learn`: 1.9.1
  - `scipy`: 1.18.1
  - `torch`: 2.14.1
  - `joblib`: 1.6.0

## 2. Fixed Operational Hyperparameters & Thresholds
- **HistGradientBoosting Regressors (Forecasting & Quantiles)**:
  - `max_iter = 150`, `early_stopping = True`, `n_iter_no_change = 10`, `learning_rate = 0.08`, `max_depth = 6`, `random_state = 42`
- **HistGradientBoosting Classifiers (Phase Classification)**:
  - `max_iter = 150`, `early_stopping = True`, `n_iter_no_change = 10`, `random_state = 42`, `class_weight = 'balanced'`
- **HistGradientBoosting Classifiers (RI Classification)**:
  - `max_iter = 150`, `early_stopping = True`, `n_iter_no_change = 10`, `learning_rate = 0.08`, `max_depth = 6`, `random_state = 42`, `class_weight = None`
- **Operational Alert Thresholds**:
  - $t_1$ (Clean Watch Threshold on calibrated RI probability): `0.079208`
  - $t_{1\text{-noisy}}$ (Noisy-Trained Watch Threshold on calibrated RI probability): `0.070845`
  - $L_2$ Warning Threshold: $\text{forecast } q_{90} \text{ wind at } +24\text{ h} \ge 64.0\text{ kt}$
  - Baseline $B_1$: $\text{current\_usa\_wind} \ge 50.0\text{ kt}$
  - Baseline $B_2$: $\text{current\_usa\_wind} \ge 35.0\text{ kt} \land \Delta_{12\text{h}} \ge 10.0\text{ kt}$

## 3. Exact Feature Lists
- **History Features (18 features)**:
  `['LAT', 'LON', 'hour_sin', 'hour_cos', 'doy_sin', 'doy_cos', 'is_si', 'current_usa_wind', 'storm_age_hours', 'disp_north_prev6h', 'disp_east_prev6h', 'delta_wind_prev6h', 'disp_north_prev12h', 'disp_east_prev12h', 'delta_wind_prev12h', 'disp_north_prev24h', 'disp_east_prev24h', 'delta_wind_prev24h']`
- **ERA5 Physical Features (15 features)**:
  `['shear_mag_kt', 'shear_u_ms', 'shear_v_ms', 'steer_u_ms', 'steer_v_ms', 'steer_spd_kt', 'q700_ring_gkg', 'min_msl_hpa', 'max_wind10_kt', 'mean_wind10_kt', 'mean_t2m_c', 't300_center_c', 'warm_core_k', 'vort850_1e5s', 'vort850_peak_1e5s']`
- **History + ERA5 Full Features (33 features)**: 18 History + 15 ERA5 features.
- **IR Frame Summary Statistics (7 features)**:
  `['ir_stat_min', 'ir_stat_center_mean', 'ir_stat_frac_lt_220', 'ir_stat_frac_lt_240', 'ir_stat_center_frac_lt_220', 'ir_stat_center_frac_lt_240', 'ir_stat_std']`
- **Phase Classifier Model 4 (40 features)**: 18 History + 15 ERA5 + 7 IR stats.
- **Scale-Free Cluster Features (17 features)**: 12-point normalized wind curve, `norm_time_to_peak`, `norm_max_24h_rise`, `straightness`, `poleward_frac`, sign-corrected `heading_diff`.
- **48-Hour Real-Time Features (39 features)**: Initial & 48h intensity, trend, coordinates, genesis month, and 0h/48h ERA5 fields.

## 4. Frozen Artifact Inventory and Cryptographic Hashes
| Artifact Filename | Relative Path | Size (Bytes) | SHA-256 Hash |
| :--- | :--- | :---: | :--- |
| `alert_thresholds.json` | `outputs/frozen/alert_thresholds.json` | 82 | `664e921a7170380e208e49814ea4a162c547c264c891965587e93e67b7bde0bd` |
| `cluster_48h_clf_k2_base3.joblib` | `outputs/frozen/cluster_48h_clf_k2_base3.joblib` | 201,424 | `dedfc29ccbcf1a75fe83d302d703e558808f1abb6c9229eb5061dbeef1272712` |
| `cluster_48h_clf_k2_full.joblib` | `outputs/frozen/cluster_48h_clf_k2_full.joblib` | 314,000 | `70e2c7838884eafdbd9f65439413a5bb3a14b1bac12989524b4a223987cd6a19` |
| `cluster_48h_clf_k3_base3.joblib` | `outputs/frozen/cluster_48h_clf_k3_base3.joblib` | 596,224 | `2d871e335414924e6e0f61713542a994285a4962889746425771dd4fdaf12e04` |
| `cluster_48h_clf_k3_full.joblib` | `outputs/frozen/cluster_48h_clf_k3_full.joblib` | 798,800 | `04d1f02947ffaaea1c24f33bd5d784a35100a38a851b7dae7297da2dcfd52351` |
| `cluster_kmeans_k2.joblib` | `outputs/frozen/cluster_kmeans_k2.joblib` | 3,143 | `708bb669734752c58efa508ad9c0dfba0a96c8ae881e984fdf4fa036f49de3c1` |
| `cluster_kmeans_k3.joblib` | `outputs/frozen/cluster_kmeans_k3.joblib` | 3,287 | `4c0b16c2e1732cde7177f534722706f63c0dc2f30b54b51d21fbcb8e160d3532` |
| `cluster_metadata.json` | `outputs/frozen/cluster_metadata.json` | 361 | `0cfccd967517b17f2433c86ecdd771fe71bc7642a664e0d281cc6d750e72b0f2` |
| `cluster_scale_free_scaler.joblib` | `outputs/frozen/cluster_scale_free_scaler.joblib` | 1,439 | `617b96220b29c971a8755db0d0a9191f7dd3fe3263c262e5842f7fd7c9ad6cc9` |
| `cqr_deltas.json` | `outputs/frozen/cqr_deltas.json` | 1,089 | `8030d2680c6520f07910d949c4f09219fdf25d4b66b55a4368d9bdfcf4e6ff5c` |
| `cqr_reg_delta_wind_12h_q10.joblib` | `outputs/frozen/cqr_reg_delta_wind_12h_q10.joblib` | 470,998 | `44250e9af9352b8434fe1b1fdea512128d951c91aa4b9c7fe45238b125bf9eb2` |
| `cqr_reg_delta_wind_12h_q50.joblib` | `outputs/frozen/cqr_reg_delta_wind_12h_q50.joblib` | 563,390 | `90a4bbf8937380ae9b15ee1538aa0a7f6959f58bffc2040aa1d36c6264ff4b0a` |
| `cqr_reg_delta_wind_12h_q90.joblib` | `outputs/frozen/cqr_reg_delta_wind_12h_q90.joblib` | 503,982 | `6838475205ec468cfe4453813acafce6fc5179e8da6043620d45b2d996689893` |
| `cqr_reg_delta_wind_24h_q10.joblib` | `outputs/frozen/cqr_reg_delta_wind_24h_q10.joblib` | 548,302 | `60d908bac98c9a258cc1d346c4518ce43fe32ec0f9bc517590d824d1c29f887e` |
| `cqr_reg_delta_wind_24h_q50.joblib` | `outputs/frozen/cqr_reg_delta_wind_24h_q50.joblib` | 575,854 | `2397749255b14c81815da41cef9a1139b682e030fe1fe4eb541ac303a2bc3738` |
| `cqr_reg_delta_wind_24h_q90.joblib` | `outputs/frozen/cqr_reg_delta_wind_24h_q90.joblib` | 568,798 | `630ceef44675a0c320a7aa01dacc9bc02650d051f1a4bf10ca4df8bdde7241d6` |
| `cqr_reg_delta_wind_6h_q10.joblib` | `outputs/frozen/cqr_reg_delta_wind_6h_q10.joblib` | 322,926 | `52bec1c18c4ea01c2e4e326291f933cd4db168b657ba9cf984f81adaa03be7b3` |
| `cqr_reg_delta_wind_6h_q50.joblib` | `outputs/frozen/cqr_reg_delta_wind_6h_q50.joblib` | 293,870 | `2b403696f55714c963a8fcb57b4f71b6aa95081e6ec8fed67d1b5b62e311863c` |
| `cqr_reg_delta_wind_6h_q90.joblib` | `outputs/frozen/cqr_reg_delta_wind_6h_q90.joblib` | 290,246 | `3d288cc9a22acb6c8a355c797e357972acd77b25ba44c95bd6a06bec8c938cdb` |
| `cqr_reg_disp_east_12h_q10.joblib` | `outputs/frozen/cqr_reg_disp_east_12h_q10.joblib` | 585,150 | `78d3f2fdea8c1a5e0eb0a95e6a0115568084a59a546b9af748ca304e16a30a15` |
| `cqr_reg_disp_east_12h_q50.joblib` | `outputs/frozen/cqr_reg_disp_east_12h_q50.joblib` | 577,870 | `3e62b202897a35d43ad635e8594a22bc5c94a7eb2cf264bddecefd5352fa6817` |
| `cqr_reg_disp_east_12h_q90.joblib` | `outputs/frozen/cqr_reg_disp_east_12h_q90.joblib` | 587,502 | `0a4fcc6be87b024f627607960a9440ee34f97f4b9d255516e54b37724c970c5c` |
| `cqr_reg_disp_east_24h_q10.joblib` | `outputs/frozen/cqr_reg_disp_east_24h_q10.joblib` | 580,526 | `1c28cbdff44e67d6607086a2d899ccd563663b464da2099d25bbcb6364cb1b84` |
| `cqr_reg_disp_east_24h_q50.joblib` | `outputs/frozen/cqr_reg_disp_east_24h_q50.joblib` | 575,486 | `b3af09da4e035937fb5553395b79a3c404ad324e61d20d3139e02cf1c0ca408b` |
| `cqr_reg_disp_east_24h_q90.joblib` | `outputs/frozen/cqr_reg_disp_east_24h_q90.joblib` | 582,766 | `d7ecc39dea97282f457db0b0a1b425e1d099fd6945c757852f9da71e10717124` |
| `cqr_reg_disp_east_6h_q10.joblib` | `outputs/frozen/cqr_reg_disp_east_6h_q10.joblib` | 583,166 | `c18f1068f1c87e6eae58494fb0ea06171cfe2a9203cd873321a5a821a5137af5` |
| `cqr_reg_disp_east_6h_q50.joblib` | `outputs/frozen/cqr_reg_disp_east_6h_q50.joblib` | 589,438 | `859565488004669fc88d468f1f1387ddea6277f77384e72055111733c11425cb` |
| `cqr_reg_disp_east_6h_q90.joblib` | `outputs/frozen/cqr_reg_disp_east_6h_q90.joblib` | 475,302 | `3e9fe9d2fa83d4ed0b998cffc8e42993ecb8dcb05f0909d5dd70316690642caf` |
| `cqr_reg_disp_north_12h_q10.joblib` | `outputs/frozen/cqr_reg_disp_north_12h_q10.joblib` | 445,134 | `9fe0e89eb760046b7181838c7268a58bb2b7e79f73f36afc627a3336d130567a` |
| `cqr_reg_disp_north_12h_q50.joblib` | `outputs/frozen/cqr_reg_disp_north_12h_q50.joblib` | 569,694 | `11450be393986d289dcae161d6892c565e0e7ea07173f981aad6a902af894e8d` |
| `cqr_reg_disp_north_12h_q90.joblib` | `outputs/frozen/cqr_reg_disp_north_12h_q90.joblib` | 574,958 | `92ff59abdfa466f66ef28b4349030a944800543115262d8f00dd140118f04c96` |
| `cqr_reg_disp_north_24h_q10.joblib` | `outputs/frozen/cqr_reg_disp_north_24h_q10.joblib` | 572,574 | `33f011ba50fe87ab8dc34be178fc93030852c2cf05668b60e49e592db3e2355b` |
| `cqr_reg_disp_north_24h_q50.joblib` | `outputs/frozen/cqr_reg_disp_north_24h_q50.joblib` | 580,190 | `f74ad260820486635925fcf6a968ef885d9a6837391bcf713a645bc917b9e40f` |
| `cqr_reg_disp_north_24h_q90.joblib` | `outputs/frozen/cqr_reg_disp_north_24h_q90.joblib` | 586,910 | `b901e102aa85cc5a2b96ba91519463e27fbd4c5e191c172291fef3f5c8a22d0e` |
| `cqr_reg_disp_north_6h_q10.joblib` | `outputs/frozen/cqr_reg_disp_north_6h_q10.joblib` | 445,614 | `b05c4d274ecfdb12c931278b27f2af9f41bf663bfecba09f397216726209b25f` |
| `cqr_reg_disp_north_6h_q50.joblib` | `outputs/frozen/cqr_reg_disp_north_6h_q50.joblib` | 564,030 | `b7a7016e4a91063ddeaf62cd5776317cfc3d9101d38d9ae8aca7857f2a9ebdd0` |
| `cqr_reg_disp_north_6h_q90.joblib` | `outputs/frozen/cqr_reg_disp_north_6h_q90.joblib` | 560,214 | `e66ae409641dab87b8de1632d27a4709aadd9e77a058cdaa4bf9383e86a4da70` |
| `era5_standardization.json` | `outputs/frozen/era5_standardization.json` | 1,536 | `36ae19153c34a29074ae1a72bee15f0afeaf9a9368e3684216692801291db8a6` |
| `forecast_m3_hist_delta_wind_12h.joblib` | `outputs/frozen/forecast_m3_hist_delta_wind_12h.joblib` | 505,240 | `19d7574e832deca05b976164861837cebd68272bb2a6a17a78f0d3ca4705dc55` |
| `forecast_m3_hist_delta_wind_24h.joblib` | `outputs/frozen/forecast_m3_hist_delta_wind_24h.joblib` | 508,424 | `c0a62d58d4847148674cfa48e8df4b5daf043d51e8bb55db393793f6a1411789` |
| `forecast_m3_hist_delta_wind_6h.joblib` | `outputs/frozen/forecast_m3_hist_delta_wind_6h.joblib` | 309,544 | `7e60930e7c1c92ec2eb6259d253929dd9df1cb1705a41be5223a9ffaadba87c4` |
| `forecast_m3_hist_disp_east_12h.joblib` | `outputs/frozen/forecast_m3_hist_disp_east_12h.joblib` | 514,552 | `10a0a6f0d0b1d19271c1cea569af3fc9c880bee996b5b64c14c954114dcf523b` |
| `forecast_m3_hist_disp_east_24h.joblib` | `outputs/frozen/forecast_m3_hist_disp_east_24h.joblib` | 506,424 | `440fc9ec6a1c0284ce7288a7d87f8042b692cb85749806e26ed432f2cc4f5e76` |
| `forecast_m3_hist_disp_east_6h.joblib` | `outputs/frozen/forecast_m3_hist_disp_east_6h.joblib` | 246,920 | `176727d076c7542b9b847d63dab35bc1affbb82515445f58c792e1b5e30d8e94` |
| `forecast_m3_hist_disp_north_12h.joblib` | `outputs/frozen/forecast_m3_hist_disp_north_12h.joblib` | 521,384 | `d6ab7a9c563c8472c551913dc2767910b00e97b785f00d8cddd4b73e658f0a8d` |
| `forecast_m3_hist_disp_north_24h.joblib` | `outputs/frozen/forecast_m3_hist_disp_north_24h.joblib` | 524,456 | `ef86fac1770fe2935746a7cbbdb9a1e56c1696b4893ba34fe7bd3b6b1b5bcc0e` |
| `forecast_m3_hist_disp_north_6h.joblib` | `outputs/frozen/forecast_m3_hist_disp_north_6h.joblib` | 270,224 | `53b1f59085c0ab73a555270ee3b403024e95e61a6741848210055c1500cc55a2` |
| `forecast_m4_era5_delta_wind_12h.joblib` | `outputs/frozen/forecast_m4_era5_delta_wind_12h.joblib` | 557,134 | `6a5ac0519ca5998af76c0458de089a6a5e52d74915eb1d01d24246e0c3328dc9` |
| `forecast_m4_era5_delta_wind_24h.joblib` | `outputs/frozen/forecast_m4_era5_delta_wind_24h.joblib` | 569,486 | `d1fd3d2d16efc6735b0175554ae054ad54aa99ba39ebb4c76b10f17bee30baf8` |
| `forecast_m4_era5_delta_wind_6h.joblib` | `outputs/frozen/forecast_m4_era5_delta_wind_6h.joblib` | 345,470 | `7c2c831a2ec87ef64262cd4fd9e8092717aa3c57710b235f6f9799469bcdb5af` |
| `forecast_m4_era5_disp_east_12h.joblib` | `outputs/frozen/forecast_m4_era5_disp_east_12h.joblib` | 582,814 | `afddecf45c28a347dad7ea69ed371eb6ff2ab497dd3a7515ab1c9a77bebc9cdc` |
| `forecast_m4_era5_disp_east_24h.joblib` | `outputs/frozen/forecast_m4_era5_disp_east_24h.joblib` | 587,934 | `d5b97970ffe9af3c08e4a55af9ebe230939364eb58d83b785d1bee663a9f8193` |
| `forecast_m4_era5_disp_east_6h.joblib` | `outputs/frozen/forecast_m4_era5_disp_east_6h.joblib` | 570,526 | `8d6f571d3720d83fe6ac4780a33daf45fbc8863efa348443e5f52d4812c315a2` |
| `forecast_m4_era5_disp_north_12h.joblib` | `outputs/frozen/forecast_m4_era5_disp_north_12h.joblib` | 572,062 | `024a9e2bbac5e0697f9002670a12d9a8716f6a5457e3a9535c11483bbf6c79ee` |
| `forecast_m4_era5_disp_north_24h.joblib` | `outputs/frozen/forecast_m4_era5_disp_north_24h.joblib` | 577,294 | `5cfe4ac8c55300319ec4e135fdf096abef0b4d57fe9732bbc3b919d8a02bcd12` |
| `forecast_m4_era5_disp_north_6h.joblib` | `outputs/frozen/forecast_m4_era5_disp_north_6h.joblib` | 376,294 | `0cec3a25412ff23a1d96cdc20043b7f59502555e66f6703f58b958e12e99467e` |
| `intensity_cnn_seed1.pt` | `outputs/frozen/intensity_cnn_seed1.pt` | 4,002,890 | `4d0d552a8db537fcd33ef8fb6ea6bbc666ac4d3bab41ed9e6147408384bdcace` |
| `intensity_cnn_seed2.pt` | `outputs/frozen/intensity_cnn_seed2.pt` | 4,002,890 | `1be83d9bd9d2de6a04bbeed56e9808bb23a2b3dd78795b926407cef09eac4bcc` |
| `intensity_cnn_seed42.pt` | `outputs/frozen/intensity_cnn_seed42.pt` | 4,002,620 | `2223ab7d7f22c819209b5dc5dbfb48b12aa26ff05a8ffcd0113cf35746d37796` |
| `intensity_era5_only_regressor.joblib` | `outputs/frozen/intensity_era5_only_regressor.joblib` | 726,520 | `f5b6b0b292701236a5479f6912a1d3025f9cfadee8eeb02b7095690e06324b36` |
| `intensity_fusion_seed1.pt` | `outputs/frozen/intensity_fusion_seed1.pt` | 4,113,829 | `f9dc90430b287dc6cad1493ef1dd81d122a5d9b25647650539f3099052a066cb` |
| `intensity_fusion_seed2.pt` | `outputs/frozen/intensity_fusion_seed2.pt` | 4,113,829 | `860c6c5302da19c1bfac6ebb063a73020be3d75feb245c5b3db4b9d6eb1dc5dd` |
| `intensity_fusion_seed42.pt` | `outputs/frozen/intensity_fusion_seed42.pt` | 4,113,453 | `ebb1daef57be9fe3642abeba29fd1a9eec66c33c043838a0bc3370fa1ba0faa9` |
| `ir_normalization.parquet` | `outputs/frozen/ir_normalization.parquet` | 2,263 | `b8f727400e79e0753dc602076018b266b8f196956401c83e994e21f3f15bb775` |
| `noisy_cqr_deltas_24h.json` | `outputs/frozen/noisy_cqr_deltas_24h.json` | 84 | `45029d1601bc00f98bb493eb5fbc602c4c7a97d0cf2427df830f0f61de15e6e5` |
| `noisy_cqr_reg_delta_wind_24h_q10.joblib` | `outputs/frozen/noisy_cqr_reg_delta_wind_24h_q10.joblib` | 425,230 | `23394bf52f3c4609f5d86dd11cd0e1f9fcc881dc38fc2ee696d37cd91558f846` |
| `noisy_cqr_reg_delta_wind_24h_q50.joblib` | `outputs/frozen/noisy_cqr_reg_delta_wind_24h_q50.joblib` | 425,230 | `198bd1e4f7f0edc043473417c4de36a71adf221703b513c98eba2c8d04fe2fcf` |
| `noisy_cqr_reg_delta_wind_24h_q90.joblib` | `outputs/frozen/noisy_cqr_reg_delta_wind_24h_q90.joblib` | 425,230 | `8878f6d3c7ade6fc9f5c3820df137cd75e7b40fcd00a2536177ef9974074764b` |
| `phase_classifier_m2_hist.joblib` | `outputs/frozen/phase_classifier_m2_hist.joblib` | 2,195,432 | `52f83475a7b1f0126970bf0d29b6146309f5d2a261ef6c6bca75a56f1c0a795e` |
| `phase_classifier_m4_full.joblib` | `outputs/frozen/phase_classifier_m4_full.joblib` | 2,240,776 | `983b23d368f13a7fa7a691e166fe82410572318f6b18ea6945dfd6f24921095a` |
| `phase_majority_class.json` | `outputs/frozen/phase_majority_class.json` | 54 | `2de5f912b2bb6e11aab1faa38c018dfac86a5729d549fd768b8b224f9b30ee67` |
| `ri_classifier_full_clean.joblib` | `outputs/frozen/ri_classifier_full_clean.joblib` | 589,624 | `5c52672b44635c3e13f2647fab364412a9804ea7ad9d8e89a321be773ca0b7dc` |
| `ri_classifier_full_noisy.joblib` | `outputs/frozen/ri_classifier_full_noisy.joblib` | 412,440 | `9c3a3dfe9a2789553e48b49c39b56a5314daee83be09ed6c1ed9733907ce4f59` |
| `ri_isotonic_calibrator_clean.joblib` | `outputs/frozen/ri_isotonic_calibrator_clean.joblib` | 1,543 | `47a11d82cd4b37e45bf126858a3a6c900a9591b9f55aca78d3564f8f7a90006d` |
| `ri_isotonic_calibrator_noisy.joblib` | `outputs/frozen/ri_isotonic_calibrator_noisy.joblib` | 1,767 | `6e01a127019cc7424a95810af4bdaa4e6045a1304a4eec7ac2582c75bc802faa` |

## 5. Pre-Registered Final Evaluation Protocol
The following fixed list specifies the exact deliverables and metrics to be reported upon final evaluation on the test split, recorded prior to unblinding test data:
1. **Forecasting Performance (+6, +12, +24 h)**:
   - Great-Circle position error (mean, median in km).
   - Wind forecast MAE and signed bias (in kt).
   - Broken down for Pooled, North Indian (NI), and South Indian (SI) basins.
   - Evaluated across: (1) Persistence, (2) Constant Velocity, (3) History-Only (M3), and (4) History+ERA5 (M4).
2. **Conformal Uncertainty Ranges**:
   - 80% coverage share and mean interval width per horizon (+6, +12, +24 h) and target (North disp, East disp, Wind change).
   - Reported Pooled, NI, and SI.
3. **Rapid Intensification (RI) Classification (+24 h)**:
   - ROC-AUC, PR-AUC, and Brier skill score.
   - Reliability calibration table across probability bins.
4. **Operational Alert Rules & Baselines**:
   - Rules: $L_1$ (Watch: Prob $\ge t_1$), $L_2$ (Warning: $q_{90} \ge 64$ kt), $L_3$ (Urgent: $L_1 \land L_2$).
   - Baselines: $B_1$ ($V \ge 50$ kt), $B_2$ ($V \ge 35 \land \Delta_{12\text{h}} \ge 10$ kt).
   - Evaluated on $E_1$ (RI $\ge 30$ kt/24h) and $E_{2\text{-onset}}$ ($V < 64$ kt at $t$ to $V \ge 64$ kt at $t+24$h).
   - Metrics: Alerts issued, POD, False Alarm Ratio (FAR), Peirce Skill Score (PSS), lead time in hours (median, IQR) for event storms, count of unalerted event storms, and alert burden (alerts/storm).
   - Storm-level bootstrap 95% confidence intervals (1,000 replicates) for differences: $L_1 - B_2$ on $E_1$, $L_2 - B_1$ on $E_{2\text{-onset}}$, and $L_2 - B_2$ on $E_{2\text{-onset}}$.
5. **Satellite Intensity Estimation**:
   - Models: Fusion ensemble (seeds 42, 1, 2), CNN ensemble (seeds 42, 1, 2), and ERA5-only regressor.
   - Metrics: MAE, RMSE, signed bias, 4-class stage accuracy, full confusion matrix, signed bias by true 4-class stage and era (pre-1996 vs 1996+), pooled and by basin.
6. **Real-Time Operational Stress Test (Estimated Inputs)**:
   - Evaluated using satellite-estimated wind time series and rebuilt causal lags with noisy-trained models.
   - Metrics: +24 h wind forecast MAE, RI ROC-AUC, RI PR-AUC, $L_1$ and $L_2$ POD, FAR, and Peirce skill score.
7. **Life-Cycle Phase Classification**:
   - Models: Model 1 (Majority class), Model 2 (History-only), Model 4 (History + ERA5 + IR stats).
   - Metrics: Overall 4-class accuracy and macro-F1 score.
8. **Scale-Free Clustering & 48-Hour Real-Time Prediction**:
   - Evaluated for $k = 2$ and $k = 3$.
   - Cluster assignment shares and measured medians (peak wind, duration, heading turn, straightness).
   - 48-hour cluster classification accuracy: Full 39-feature model vs 3-feature baseline (basin + $w_0 + w_{48}$) vs most-common-cluster baseline, with storm-level bootstrap 95% confidence intervals for accuracy differences.


## 6. Post-Freeze Errata (added 2026-10-27, review findings)
The artifacts and hashes above are unchanged. These notes correct statements and record known defects:
1. **Train-only claim, intensity networks**: the CNN and Fusion checkpoints (`intensity_cnn_seed*.pt`, `intensity_fusion_seed*.pt`) were trained on train only, but the saved epoch was selected by best validation MAE (Phase 7c/7d). Validation intensity scores are therefore optimistic.
2. **Default hyperparameters**: `noisy_cqr_reg_delta_wind_24h_q*.joblib` and `cluster_48h_clf_k*_*.joblib` were fitted with scikit-learn defaults (`random_state=42` only), not the Section 2 settings.
3. **Phase classifier Model 4 feature misalignment**: `phase_classifier_m4_full.joblib` was fitted with ERA5 and IR-stat features joined by position after unlocated rows were dropped. 3,591 train rows (~17%) received another row's features (2,866 from a different storm). Inference (Phase 10 eval, dashboard) joins correctly, so this model's test metrics reflect a train/inference mismatch. `phase10a_freeze_models.py` is fixed; the artifact has not been refitted. Model 2 (history-only) is unaffected.
4. **Alert thresholds**: `t1_clean` and `t1_noisy` are constants carried over from the Phase 9 / 9b runs (smallest train-OOF threshold with POD >= 0.70), not recomputed from the frozen calibrators.
5. **ERA5 `vort850_1e5s`** is raw relative vorticity (positive = cyclonic in NI, negative in SI), not hemisphere-corrected; `vort850_peak_1e5s` is corrected. Models without `is_si` (ERA5-only regressor, Fusion MLP) see a hemisphere-ambiguous feature.
6. **Test results**: the Phase 10 test run (lock dated Wed Oct 21 12:31:31 2026) printed metrics to the console only. `phase10_final_eval.py` now also writes a log to `outputs/`.
