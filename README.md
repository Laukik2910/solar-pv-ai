# Solar PV AI – Anomaly Detection & Fault Classification

Software/AI part of the major project *"AI Powered Predictive Fault Detection for Solar Panel System"*.
It covers the AI engine and a Streamlit showcase. The ESP32 firmware, MQTT backend and Flutter app come later and reuse this code.

```
raw window ─► raw data check ─► features (per-unit) ─► range guard ─► Isolation Forest ─► classifier ─► decision ─► health
(200 samples)  (impossible?)     (relative to normal)   (never seen?)   "is it unusual?"   "which fault?"  (Unknown if unsure) (0-100)
```

## 1. Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## 2. Data (GPVS-Faults)

Put the **MPPT CSVs** from Mendeley (DOI 10.17632/n76t439f65.1) into `data/raw/`:

```
data/raw/F0M.csv  F1M.csv  F2M.csv  F3M.csv  F4M.csv  F5M.csv  F6M.csv  F7M.csv
```

Then check them:

```bash
python scripts/inspect_data.py
```

This prints the columns, row counts and the **sampling interval**. If it says one 50 Hz cycle is
not 200 samples, set `features.window_size` (and `window_step`) in `config/config.yaml` to that number.
If a column name is reported missing, add its spelling to `ALIASES` in `src/solarpv/data.py`.

No real data yet? `python scripts/make_sample_data.py` creates **synthetic** GPVS-shaped files in
`data/sample/` so everything runs. The app shows a warning while synthetic data is in use.
Synthetic results mean nothing scientifically. Only report numbers from the real data.

## 3. Train

**Recommended: train from raw data.** The raw CSVs go through exactly the same feature code that
live inference uses, so training and prediction can never drift apart.

```bash
python scripts/train.py                           # both feature sets, from raw
python scripts/train.py --sets hardware           # only one
python scripts/train.py --label-mode whole_file   # reproduce Wali & Khan (2021) labelling
```

You can also train from the **Train models** page in the app (same code, with sliders for the settings).

**Optional: processed data (faster reruns).** This converts raw data to window features once.
It gives identical results, because it's the same code saved to disk.

```bash
python scripts/build_processed.py                                    # once (re-run if settings change)
python scripts/train.py --processed data/processed/full_windows.csv
python scripts/train.py --processed data/processed/hardware_windows.csv
```

An external processed file also works if it has numeric feature columns and a `label` column
(class ids as in `config.yaml`). Without our `processing.json` next to it, Live replay and raw-window
prediction can't be used, because the app can't recreate its features from raw samples.

**Outputs** in `models/<feature_set>/`:

| File | What |
|---|---|
| `bundle.joblib` | Everything the pipeline needs: models, thresholds, feature order, references, config, metrics. The app loads this. |
| `xgb.pkl`, `rf.pkl`, `iforest.pkl` | The individual trained models as plain pickles |
| `xgb_model.json` | XGBoost in its own version-safe format (use this for the future backend) |
| `metrics.json` | All test results |
| `feature_importance.csv`, `shap_summary.png` | Explainability (SHAP only if `shap` imports cleanly) |
| `per_unit_reference.json` | The "normal operation" values used for per-unit scaling |

Pickle/joblib files are tied to library versions, so keep `requirements.txt` versions when sharing models.

**If SHAP fails** with `_ARRAY_API not found` (OpenCV built for NumPy 1.x): run
`pip install --upgrade opencv-python`. Training continues without the plot either way.

## 4. Run the app

```bash
streamlit run app/streamlit_app.py
```

The app has five pages:

- **Train models:** train from the browser, with settings, progress and a results table.
- **Overview & data:** raw signals per scenario and the features used.
- **Model performance:** XGBoost vs Random Forest, confusion matrix, per-class report, Isolation Forest flag rates, feature importance and SHAP.
- **Live replay:** streams windows from a file as if they were coming from the ESP32, showing the health gauge, status, AI confidence, recommendation and history.
- **Manual input:** enter sensor readings (PV V/I, DC-link V, AC V/I, frequency). A realistic window is built from a real recorded window and sent through the full pipeline. Impossible values give "Sensor / data problem".

## 5. EDA (graphs for the report)

**Interactive:** the **EDA** page in the app has 8 tabs:
1. dataset and class balance
2. fault onset
3. distributions
4. fault signatures
5. correlation
6. operating point
7. PCA
8. separability

**For the report:** export the same analyses as PNG figures and CSV tables:

```bash
python scripts/eda_report.py                  # all GPVS signals  -> reports/eda/full/
python scripts/eda_report.py --set hardware   # ESP32 signals     -> reports/eda/hardware/
```

| Output | Shows |
|---|---|
| `fig01_class_balance` | Windows per class (imbalance) |
| `fig02_onset_F1..F7` | Raw signals before and after each fault starts |
| `fig03_boxplots_mean/std` | Each signal's distribution per class |
| `fig04_fault_signatures` | % change of each signal vs Normal for every fault |
| `fig05_correlation_all/normal` | How signals relate (physics check) |
| `fig06_operating_point` | Vpv vs Ipv per window |
| `fig07_pca` | All features in 2-D: are classes separable? |
| `fig08_separability` | Best single features before any model |
| `table01..04` | Dataset summary, descriptive stats, fault signatures, separability |

All EDA uses physical units (not per-unit), so the plots read naturally.

## 6. Other tools

```bash
python scripts/predict_csv.py some_log.csv --model hardware --out results.csv   # batch scoring
python -m pytest tests                                                           # smoke tests
```

## Key design decisions (useful for the viva)

| Decision | Why |
|---|---|
| **Per-unit scaling** (`features.per_unit`). | Every signal is divided by its RMS during normal operation, so features mean "relative to normal". This is what makes the model transferable to a differently sized system after `scripts/calibrate_reference.py`. |
| **Out-of-range guard.** | Tree models can't extrapolate. An input far outside the training range would silently be treated as "a bit high". Such inputs are reported as a data problem instead. |
| **Live classifier chosen on validation data** (`main_classifier: auto`). | XGBoost and Random Forest are both trained, and the better validation macro-F1 is used live. The test set is never used for the choice, so the reported test score stays honest. |
| **Balanced class weights.** | F3 (grid anomaly) has about half the data of the other classes. |
| **Two feature sets.** `full` uses all 13 GPVS signals plus derived ones. `hardware` uses only Vpv, Ipv, Ppv, AC voltage/current magnitude, frequency, AC power and efficiency proxy. | `full` is the benchmark against published papers. `hardware` uses only what our ESP32 can measure, so we never train on information unavailable at deployment. |
| **Window statistics:** mean, std, min, max and delta per signal over 200 samples. | Same idea as Wali & Khan (2021). One window = one grid cycle, which carries more information than a single sample. |
| **Fault-onset handling** (`label_mode`). | GPVS faults are injected roughly halfway through each run. Labelling the whole file as faulty mislabels the healthy first half. The default drops it. |
| **Time-ordered split, non-overlapping windows.** | A random split leaks neighbouring windows between train and test and inflates accuracy. |
| **Isolation Forest trained on Normal only.** Threshold = 98th percentile of Normal validation scores. | It is unsupervised, so it can flag faults never seen in training. The false-alarm rate is fixed at about 2% by design. |
| **Decision rule.** | A fault is reported only if XGBoost confidence ≥ 0.60. If the Isolation Forest says abnormal but XGBoost is unsure or says Normal, the result is **"Unknown anomaly"** rather than a forced wrong label. |
| **Data check before AI.** | Out-of-range readings (e.g. −127 °C from a DS18B20) give "Sensor / data problem", not a solar fault. |
| **Health score is our own index.** | `0.30·normal_behaviour + 0.35·p_normal + 0.20·efficiency + 0.15·ac_stability`, each 0–1 where 1 = good. The weights are in the config. It is not an industry standard. |

## Project layout

```
config/config.yaml      all settings (classes, windows, model params, thresholds, health weights)
src/solarpv/
  config.py             config loading, paths
  data.py               GPVS loading, column aliases, onset labelling, synthetic generator
  features.py           derived signals + window features (same code for training & inference)
  training.py           IF + XGBoost + RF training, evaluation, saving
  eda.py                EDA computations (used by the app page and eda_report.py)
  inference.py          Predictor: validity check → IF → XGBoost → decision → health
  health.py             health score
  api.py                FastAPI stub for the future backend (not used yet)
scripts/                inspect_data, make_sample_data, build_processed, train,
                        eda_report, predict_csv, calibrate_reference
app/streamlit_app.py    showcase
tests/                  smoke tests
```

## Extending later

- **New dataset** (e.g. the HIL inverter dataset): add its classes in the config, write a loader in `data.py` that returns `{class_id: dataframe}`, then train as usual.
- **Your own ESP32 data:** log CSVs with the hardware signal names (`Vpv, Ipv, Vabc, Iabc, Vf`).
  1. Record normal operation and run `python scripts/calibrate_reference.py normal.csv --model hardware --out-name prototype`. This rescales "normal" to your system.
  2. Score logs with `predict_csv.py` or the API.
  3. Real proof needs labelled prototype data (normal plus safely created faults). Add it as extra class files and retrain. Add `Temp` and `Irr` to `signals` and `hardware_signals` at that point.
  
  Note that the GPVS sampling rate (kHz) is far higher than a typical ESP32 log, so match the sampling rate and window size before trusting any prediction.
- **CNN-LSTM comparison:** reuse the windows from `features.build_window_table` (raw windows instead of statistics) in a separate `models_dl.py`.
- **Backend:** `uvicorn solarpv.api:app --app-dir src` and post windows from MQTT to it.


## Backend and ESP32 (phase 2)

`backend/` contains the FastAPI server, the MQTT bridge, the ESP32 firmware sketch and an ESP32 simulator.
It uses the trained `models/hardware` model. See `backend/README.md`.

## Mobile app

Open `http://<laptop-ip>:8000/` on a phone, or build the Android APK: see `android/README.md`.
