# E-FRESCO: Energy-Budgeted and Freshness-Aware Client Selection

Code for the paper *"Energy-Budgeted and Freshness-Aware Client Selection in Federated Learning for Activity Recognition with Variable Device Availability"* (International Journal of Intelligent Engineering and Systems, under review).

The per-seed results, raw run traces, and power logs are archived on Zenodo: **[Zenodo DOI]**.

## Requirements

- Python 3.11 or newer
- `pip install -r requirements.txt`
- The UCI HAR dataset, downloaded with `python unduh_ucihar.py` into `data/UCI HAR Dataset/`

## Where each result in the paper comes from

| Paper item | Script(s) | Output |
|---|---|---|
| Table 3 (energy and time per device type) | `calib_compute_v2.py`, `analyze_power.py`, `build_calibration_v2.py` | `calibration.json` |
| Energy estimator, Section 3.2 | `validate_estimators.py` | `validasi_estimator.json` |
| Tuning of V, γ, n_min, Section 4.4 | `tune_dev_val.py`, `acuan_dev_val.py`, `kunci_config_val.py`, `param_fresco.py` | `fresco_config_val.json`, `param_fresco.json` |
| Tuning of EACS-FL, Section 4.5 | `tune_eacs_val.py` | `tune_eacs_val.json` |
| Central reference and target accuracy, Table 8 | `acuan.py`, `tabel8_val.py` | `konfirmasi_val.json` |
| Main comparison, Tables 4, 5, 7 and Fig. 2 | `konfirmasi_val.py` → `analisis_val.py`, `analisis_7b_val.py`, `ringkas_ijies_val.py` → `gambar_val.py` | `konfirmasi_val.json`, `analisis_konfirmasi_val.json` |
| Added selectors, Table 6 | `konfirmasi_r22.py` → `analisis_r22.py` | `konfirmasi_r22.json`, `analisis_r22.json` |
| Training all clients, Section 5.2 | `uji_no_selection.py` | `uji_no_selection.json` |
| Ablation and sensitivity, Section 5.2 and Fig. 3 | `sensitivitas_val.py`, `sensitivitas_rpi4_val.py` → `analisis_sensitivitas_val.py`, `analisis_n_val.py` → `gambar_val.py` | `sens_val_*.json`, `analisis_sensitivitas_val.json` |
| Waiting times, Table 9 | `waktu_tunggu.py` | `waktu_tunggu.json` |
| Per-activity and weakest-client accuracy, Table 10 | `akurasi_rinci.py` | `akurasi_rinci.json` |
| Changed recording, heartbeat and arrival conditions, Table 11 | `sensitivitas_r24.py` → `analisis_r24.py`, `cek_r24_emin.py` | `sens_val_r24_*.json`, `analisis_r24.json` |
| Accuracy–energy curves and budget versus waiting, Fig. 4 | `sensitivitas_r25.py`, `kurva_r25b.py`, `tradeoff_r25.py` → `gambar_r25_gabung.py` | `kurva_r25b.json`, `tradeoff_r25.json` |
| Selection time with 10,000 clients, Section 5.1 | `overhead_n.py` | `overhead_n.json` |
| Real-device test, Sections 4.7 and 5.3, Fig. 5 | `pilot_acuan.py`, `rd_param_s6.py`, `rd_server.py` (Raspberry Pi 5), `rd_klien.py` and `rd_beban.py` (clients), `log_baterai_s6.py` (phone power log) → `rd_s6_analisis.py` → `naskah_s6.py` | `rd_s6_analisis.json` |
| Original configuration V = 3, Section 5.2 | `konfirmasi.py` with `fresco_config.json` | `konfirmasi.json` |

The usage of each script is described in its docstring. Results are written next to the scripts; raw runs are written to `*_raw/` folders.

## Shared modules

Several scripts reuse functions from base modules, so files with and without the suffix `_val` are both needed. Files ending in `_val` use validation data for tuning, as described in Section 4.4; the base files hold the shared code.

| Module | Role |
|---|---|
| `config.py`, `inputs.py` | Settings of the simulated care home (Table 2) |
| `schedule.py`, `dataset.py` | Recording, availability and data-release schedule; subject allocation |
| `model.py` | Linear softmax classifier |
| `cost_model.py`, `server_state.py` | Energy and time model (Eqs. 3, 4, 11, 12) and server-side state |
| `client_selection.py` | E-FRESCO (Eqs. 5–9) |
| `baselines.py`, `baselines_r22.py` | The eight compared methods, and WICS, EACS-FL and the oldest-eligible control |
| `simulation.py`, `fl_loop.py` | Federated training loop |
| `metrik.py` | Smoothed accuracy and the measures in Section 4.6 |
| `konfirmasi.py`, `analisis.py`, `analisis_7b.py`, `analisis_n.py`, `analisis_sensitivitas.py`, `sensitivitas.py`, `tune_dev.py` | Shared run and analysis code used by the `_val` scripts |
| `buat_gambar.py`, `gambar_n.py`, `naskah_tabel.py` | Shared figure and table code |

## Seeds

- Tuning: seeds 43–62
- Reported results: seeds 2000–2029
- Real-device pilot: seeds 43–45; real-device runs: seeds 2000–2004

## Use of generative AI

The code was written with the assistance of Claude (Anthropic) and was reviewed, run and verified by the authors.

## License

Code: MIT License (see `LICENSE`). The UCI HAR dataset is not included and remains under its own license.

## Citation

If you use this code, please cite the paper above (citation details will be added after publication).
