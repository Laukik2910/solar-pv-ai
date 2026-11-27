"""Streamlit showcase for the Solar PV AI models.

Run from the project root:
    streamlit run app/streamlit_app.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from solarpv.config import load_config, resolve  # noqa: E402
from solarpv.data import find_data_dir, is_synthetic, label_file, read_gpvs_file  # noqa: E402
from solarpv import eda  # noqa: E402
from solarpv.data import load_dataset  # noqa: E402
from solarpv.inference import Predictor  # noqa: E402
from solarpv.training import save_bundle, train_feature_set  # noqa: E402

st.set_page_config(page_title="Solar PV AI", page_icon="☀️", layout="wide")

STATUS_COLORS = {"Normal": "#1f9d55", "Fault": "#d64545", "Unknown anomaly": "#e08a00",
                 "Sensor / data problem": "#7a5af8"}
BAND_COLORS = {"Healthy": "#1f9d55", "Warning": "#e0b000", "Degraded": "#e08a00", "Critical": "#d64545"}


# ----------------------------------------------------------------- loaders
@st.cache_resource
def get_cfg():
    return load_config()


@st.cache_resource
def get_predictor(feature_set: str):
    path = resolve(get_cfg()["paths"]["models_dir"]) / feature_set / "bundle.joblib"
    if not path.exists():
        return None
    return Predictor.load(feature_set)


@st.cache_data
def get_raw(class_id: int) -> pd.DataFrame:
    cfg = get_cfg()
    d = find_data_dir(cfg)
    df = read_gpvs_file(d / cfg["data"]["file_pattern"].format(idx=class_id), cfg["signals"])
    return label_file(df, class_id, cfg).drop(columns=["_segment"], errors="ignore")


def data_dir_info():
    try:
        d = find_data_dir(get_cfg())
        return d, is_synthetic(d)
    except FileNotFoundError:
        return None, None


@st.cache_data(show_spinner="Preparing EDA data…")
def get_eda(feature_set: str):
    cfg = get_cfg()
    d = find_data_dir(cfg)
    raw = eda.load_unlabelled(cfg, d)
    labelled = {k: label_file(v, k, cfg) for k, v in raw.items()}
    return raw, eda.dataset_summary(raw, cfg), eda.window_table_physical(labelled, cfg, feature_set)


# ----------------------------------------------------------------- widgets
def gauge(score, band):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=score if score is not None else 0,
        number={"suffix": "/100"},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": BAND_COLORS.get(band, "#888")},
               "steps": [{"range": [0, 40], "color": "rgba(214,69,69,0.15)"},
                         {"range": [40, 60], "color": "rgba(224,138,0,0.15)"},
                         {"range": [60, 80], "color": "rgba(224,176,0,0.15)"},
                         {"range": [80, 100], "color": "rgba(31,157,85,0.15)"}]},
        title={"text": f"System health · {band}"}))
    fig.update_layout(height=260, margin=dict(l=20, r=20, t=50, b=10))
    return fig


def status_card(p):
    color = STATUS_COLORS.get(p.status, "#888")
    issues = "<br>".join(p.issues)
    st.markdown(
        f"""<div style="border-left:6px solid {color};padding:12px 16px;border-radius:8px;
        background:rgba(128,128,128,0.08)">
        <div style="font-size:0.8rem;opacity:0.7">STATUS</div>
        <div style="font-size:1.4rem;font-weight:700;color:{color}">{p.label}</div>
        <div>AI confidence: <b>{p.confidence:.0%}</b> &nbsp;·&nbsp; anomaly score: <b>{p.anomaly_score:.2f}</b>
        {'(abnormal)' if p.is_anomaly else '(within normal)'}</div>
        <div style="margin-top:6px"><b>Recommended action:</b> {p.recommendation}</div>
        <div style="color:{color};margin-top:6px">{issues}</div></div>""",
        unsafe_allow_html=True)


def prob_chart(probs):
    s = pd.Series(probs).sort_values()
    fig = px.bar(s, orientation="h", labels={"value": "probability", "index": ""})
    fig.update_layout(height=280, showlegend=False, margin=dict(l=10, r=10, t=10, b=10))
    fig.update_xaxes(range=[0, 1])
    return fig


# ----------------------------------------------------------------- sidebar
cfg = get_cfg()
names = {k: v["name"] for k, v in cfg["classes"].items()}
st.sidebar.title("☀️ Solar PV AI")
page = st.sidebar.radio("Page", ["Train models", "Overview & data", "EDA", "Model performance",
                                 "Live replay", "Manual input"])
fs = st.sidebar.radio("Model (feature set)", cfg["features"]["sets"],
                      format_func=lambda x: {"full": "Full (all GPVS signals)",
                                             "hardware": "Hardware (ESP32 sensors only)"}.get(x, x))
pred = get_predictor(fs)
data_dir, synthetic = data_dir_info()
if synthetic:
    st.sidebar.warning("Running on SYNTHETIC sample data. Put the GPVS CSVs in data/raw and retrain.")
if pred is None and page not in ("Train models", "EDA"):
    st.error(f"No trained model for '{fs}'. Train it on the 'Train models' page "
             "or run `python scripts/train.py`.")
    st.stop()
M = pred.b["metrics"] if pred else None
if pred:
    st.sidebar.caption(f"Trained {pred.b['trained_at']} on {pred.b['data_source']}. "
                       f"Live classifier: **{pred.main_name}**.")

# ----------------------------------------------------------------- pages
if page == "Train models":
    st.title("Train models")
    st.caption(f"Data folder: `{data_dir}`" + ("  ⚠️ synthetic sample" if synthetic else "")
               + ". Training always starts from the raw CSVs, so training and live inference use "
               "exactly the same feature code.")
    c = st.columns(3)
    sets = c[0].multiselect("Feature sets", ["full", "hardware"], default=cfg["features"]["sets"])
    modes = ["drop_pre_fault", "relabel_normal", "whole_file"]
    label_mode = c[1].selectbox("Fault-onset handling", modes, index=modes.index(cfg["data"]["label_mode"]),
                                help="GPVS faults start about halfway through each file. "
                                     "drop_pre_fault discards the healthy first half (recommended).")
    window = c[2].number_input("Window size (samples)", 50, 5000, cfg["features"]["window_size"], step=50,
                               help="Run scripts/inspect_data.py: use the number of samples in one 50 Hz cycle.")
    with st.expander("Model settings"):
        a, b, d = st.columns(3)
        main_clf = a.selectbox("Live classifier", ["auto", "xgboost", "random_forest"],
                               index=["auto", "xgboost", "random_forest"].index(cfg["models"]["main_classifier"]),
                               help="auto = better validation macro-F1 wins")
        per_unit = b.checkbox("Per-unit scaling", cfg["features"]["per_unit"],
                              help="Signals relative to normal operation - needed to reuse the model "
                                   "on a differently sized system (your prototype).")
        balance = d.checkbox("Balance classes", cfg["models"]["balance_classes"])
        n_est = a.slider("XGBoost trees", 100, 1000, cfg["models"]["xgboost"]["n_estimators"], 50)
        depth = b.slider("XGBoost max depth", 2, 12, cfg["models"]["xgboost"]["max_depth"])
        lr = d.select_slider("XGBoost learning rate", [0.01, 0.03, 0.05, 0.08, 0.1, 0.2, 0.3],
                             cfg["models"]["xgboost"]["learning_rate"])
        if_pct = a.slider("Isolation Forest false-alarm target (%)", 0.5, 10.0,
                          float(cfg["models"]["isolation_forest"]["threshold_percentile"]), 0.5)
        conf = b.slider("Min fault confidence", 0.3, 0.95, float(cfg["decision"]["min_fault_confidence"]), 0.05)

    if st.button("🚀 Train", type="primary", disabled=not sets or data_dir is None):
        import copy
        run_cfg = copy.deepcopy(cfg)
        run_cfg["data"]["label_mode"] = label_mode
        run_cfg["features"]["window_size"] = run_cfg["features"]["window_step"] = int(window)
        run_cfg["features"]["per_unit"] = per_unit
        run_cfg["models"].update(main_classifier=main_clf, balance_classes=balance)
        run_cfg["models"]["xgboost"].update(n_estimators=n_est, max_depth=depth, learning_rate=lr)
        run_cfg["models"]["isolation_forest"]["threshold_percentile"] = if_pct
        run_cfg["decision"]["min_fault_confidence"] = conf
        source = "synthetic" if synthetic else f"GPVS ({data_dir.name})"
        with st.status("Training…", expanded=True) as status:
            st.write("Loading and labelling data…")
            dataset = load_dataset(run_cfg, data_dir)
            st.write(", ".join(f"F{k}: {len(v):,} rows" for k, v in dataset.items()))
            results = {}
            for s_ in sets:
                st.write(f"Training **{s_}** (Isolation Forest, XGBoost, Random Forest)…")
                bundle = train_feature_set(dataset, run_cfg, s_, source)
                save_bundle(bundle, run_cfg)
                results[s_] = bundle["metrics"]
                st.write(f"✅ {s_}: live classifier = {bundle['main_classifier']} "
                         f"({bundle['metrics']['training_seconds']} s)")
            status.update(label="Training complete", state="complete")
        get_predictor.clear()
        st.dataframe(pd.DataFrame({
            s_: {"XGBoost accuracy": m["xgboost"]["accuracy"], "XGBoost macro-F1": m["xgboost"]["macro_f1"],
                 "Random Forest accuracy": m["random_forest"]["accuracy"],
                 "Random Forest macro-F1": m["random_forest"]["macro_f1"],
                 "IF fault recall": m["isolation_forest"]["fault_recall"],
                 "IF false-alarm rate": m["isolation_forest"]["false_alarm_rate"],
                 "System exact match": m["system"]["exact_match_accuracy"],
                 "Missed-fault rate": m["system"]["missed_fault_rate"]}
            for s_, m in results.items()}).style.format("{:.2%}"), width="stretch")
        st.success("Models saved to models/. The other pages now use them.")

elif page == "Overview & data":
    st.title("AI-powered fault detection for solar PV systems")
    st.markdown(
        "Pipeline: **raw window → data check → Isolation Forest (is it unusual?) → "
        "XGBoost (which fault?) → decision rule → health score**. "
        "Random Forest is trained as a baseline.")
    c = st.columns(4)
    c[0].metric("Classes", len(M["class_ids"]))
    c[1].metric("Features", M["n_features"])
    c[2].metric("Windows (train/val/test)", "/".join(str(v) for v in M["n_windows"].values()))
    c[3].metric("Window size", f"{cfg['features']['window_size']} samples")

    st.subheader("Raw signals")
    cls = st.selectbox("Scenario file", list(names), format_func=lambda k: f"F{k} – {names[k]}")
    raw = get_raw(cls)
    sigs = st.multiselect("Signals", cfg["signals"], default=["Vpv", "Ipv", "Vdc"])
    n = st.slider("Samples to show", 500, min(20000, len(raw)), min(4000, len(raw)), step=500)
    if sigs:
        fig = px.line(raw.iloc[:n][sigs], labels={"index": "sample", "value": "value"})
        fig.update_layout(height=380, margin=dict(t=10))
        st.plotly_chart(fig, width="stretch")
    st.caption(f"Label mode: `{cfg['data']['label_mode']}` – GPVS faults start about halfway "
               "through each experiment, so the pre-fault part is handled per config.")

    st.subheader("Features used by this model")
    st.write(", ".join(f"`{f}`" for f in pred.features))

elif page == "EDA":
    st.title("Exploratory data analysis")
    st.caption("All values in physical units (V, A, W, Hz). One point = one window of "
               f"{cfg['features']['window_size']} samples. Use the sidebar model switch to "
               "change the feature set (full = all signals, hardware = ESP32 signals only).")
    if data_dir is None:
        st.error("No data found in data/raw.")
        st.stop()
    raw_all, summary, T = get_eda(fs)
    feat_cols = [c for c in T.columns if c not in ("label", "split", "source_file", "window_idx", "class")]
    sig_avail = [s_ for s_ in eda.KEY_SIGNALS if f"{s_}_mean" in T]
    def unit(s_):
        base = s_.rsplit("_", 1)[0] if s_.rsplit("_", 1)[-1] in ("mean", "std", "min", "max", "delta") else s_
        return eda.UNITS.get(base, "")

    tabs = st.tabs(["1 · Dataset", "2 · Fault onset", "3 · Distributions", "4 · Fault signatures",
                    "5 · Correlation", "6 · Operating point", "7 · PCA", "8 · Separability"])

    with tabs[0]:
        st.subheader("Files and class balance")
        st.dataframe(summary, hide_index=True, width="stretch")
        cnt = T["class"].value_counts().sort_index()
        fig = px.bar(cnt, labels={"value": "windows", "index": ""}, text_auto=True)
        fig.update_layout(height=380, showlegend=False)
        st.plotly_chart(fig, width="stretch")
        st.caption(f"Label mode `{cfg['data']['label_mode']}`: 'Rows used' is what remains after "
                   "fault-onset handling. Unequal bars = class imbalance (handled by class weights).")
        st.subheader("Descriptive statistics (raw signals, Normal file)")
        st.dataframe(raw_all[0].describe().T.round(4), width="stretch")

    with tabs[1]:
        st.subheader("What happens when the fault starts")
        a, b = st.columns(2)
        f_idx = a.selectbox("File", [k for k in raw_all if k != 0],
                            format_func=lambda k: f"F{k} – {names[k]}", key="eda_onset_file")
        sigs = b.multiselect("Signals", cfg["signals"], default=["Ipv", "Vpv", "Vdc"], key="eda_onset_sig")
        seg, onset = eda.onset_segment(raw_all[f_idx], cfg)
        step = max(len(seg) // 4000, 1)
        for s_ in sigs:
            fig = px.line(seg[s_].iloc[::step], labels={"index": "sample", "value": f"{s_} ({unit(s_)})"})
            fig.add_vline(x=onset, line_dash="dash", line_color="red",
                          annotation_text="nominal fault onset")
            fig.update_layout(height=230, showlegend=False, margin=dict(t=25, b=10))
            st.plotly_chart(fig, width="stretch", key=f"onset_{s_}")
        st.caption("The red line is the configured onset (fault_onset_fraction). If the change "
                   "clearly happens elsewhere, adjust it in config.yaml.")

    with tabs[2]:
        st.subheader("How each signal is distributed per class")
        a, b, c = st.columns(3)
        sig = a.selectbox("Signal", sig_avail, key="eda_dist_sig")
        stat = b.selectbox("Window statistic", cfg["features"]["stats"] + ["delta"], key="eda_dist_stat")
        kind = c.radio("Plot", ["Box", "Violin", "Histogram"], horizontal=True, key="eda_dist_kind")
        col = f"{sig}_{stat}"
        lab = f"{col} ({unit(sig)})"
        if kind == "Box":
            fig = px.box(T, x="class", y=col, color="class", labels={col: lab, "class": ""})
        elif kind == "Violin":
            fig = px.violin(T, x="class", y=col, color="class", box=True, labels={col: lab, "class": ""})
        else:
            fig = px.histogram(T, x=col, color="class", barmode="overlay", opacity=0.55, nbins=60,
                               labels={col: lab})
        fig.update_layout(height=480, showlegend=kind == "Histogram")
        st.plotly_chart(fig, width="stretch")
        st.caption("Boxes that don't overlap with F0 Normal = that signal alone reveals the fault.")

    with tabs[3]:
        st.subheader("Fault signatures: average of each signal per class, and % change vs Normal")
        prof = eda.class_profile(T, sig_avail)
        delta = prof[[c for c in prof.columns if c.endswith("Δ%")]]
        fig = px.imshow(delta.round(1), text_auto=True, aspect="auto", color_continuous_scale="RdBu_r",
                        color_continuous_midpoint=0, labels=dict(color="% vs Normal"))
        fig.update_layout(height=430)
        st.plotly_chart(fig, width="stretch")
        st.dataframe(prof[[c for c in prof.columns if not c.endswith("Δ%")]].round(4), width="stretch")
        st.caption("Red = higher than normal, blue = lower. Mean values only; some faults "
                   "show up in variability (std) rather than the mean - check tab 3 with 'std'.")

    with tabs[4]:
        st.subheader("Correlation between signals")
        a, b = st.columns(2)
        stat = a.selectbox("Statistic", cfg["features"]["stats"], key="eda_corr_stat")
        only_n = b.checkbox("Normal windows only", False)
        corr = eda.correlation(T, sig_avail, stat, only_n)
        fig = px.imshow(corr.round(2), text_auto=True, zmin=-1, zmax=1, color_continuous_scale="RdBu_r")
        fig.update_layout(height=520)
        st.plotly_chart(fig, width="stretch")
        st.caption("Strongly correlated signals carry similar information. Expected pairs: "
                   "Ipv–Ppv (power = V×I), Iabc–Pac. Normal-only shows the healthy physical relationships.")

    with tabs[5]:
        st.subheader("PV operating point (window means)")
        a, b = st.columns(2)
        x = a.selectbox("X axis", [f"{s_}_mean" for s_ in sig_avail], index=0, key="eda_op_x")
        y = b.selectbox("Y axis", [f"{s_}_mean" for s_ in sig_avail], index=1, key="eda_op_y")
        fig = px.scatter(T.sample(min(len(T), 5000), random_state=0), x=x, y=y, color="class",
                         opacity=0.6, labels={x: f"{x} ({unit(x)})", y: f"{y} ({unit(y)})"})
        fig.update_layout(height=520)
        st.plotly_chart(fig, width="stretch")
        st.caption("Vpv vs Ipv is the panel's operating point: shading / open-circuit faults move "
                   "the cloud away from Normal; controller faults spread it out.")

    with tabs[6]:
        st.subheader("PCA: all features compressed to 2 dimensions")
        pc, var = eda.pca_2d(T, feat_cols)
        fig = px.scatter(pc, x="PC1", y="PC2", color="class", opacity=0.6,
                         labels={"PC1": f"PC1 ({var[0]:.0%} of variance)",
                                 "PC2": f"PC2 ({var[1]:.0%} of variance)"})
        fig.update_layout(height=560)
        st.plotly_chart(fig, width="stretch")
        st.caption("Separate clusters = classes are distinguishable from the features. Overlap here "
                   "doesn't mean the model can't separate them; PCA keeps only 2 directions.")

    with tabs[7]:
        st.subheader("Which single features separate the classes best")
        sep = eda.separability(T, feat_cols)
        fig = px.bar(sep[::-1], orientation="h", labels={"value": "between / within class variance",
                                                         "index": ""})
        fig.update_layout(height=480, showlegend=False)
        st.plotly_chart(fig, width="stretch")
        st.caption("Computed from the data alone (before any model). Compare with the model's "
                   "feature importance on the Model performance page.")

elif page == "Model performance":
    st.title(f"Model performance – {fs} feature set")
    st.caption("All numbers are on the held-out TEST windows (last 15% of each file in time). "
               f"Live classifier: **{M.get('main_classifier', 'xgboost')}**, chosen on validation data "
               f"(validation macro-F1: {', '.join(f'{k} {v:.3f}' for k, v in M.get('validation_macro_f1', {}).items())}).")
    x, r, i, s = M["xgboost"], M["random_forest"], M["isolation_forest"], M["system"]
    c = st.columns(4)
    c[0].metric("XGBoost accuracy", f"{x['accuracy']:.2%}")
    c[1].metric("XGBoost macro-F1", f"{x['macro_f1']:.2%}")
    c[2].metric("IF fault recall", f"{i['fault_recall']:.2%}")
    c[3].metric("IF false-alarm rate", f"{i['false_alarm_rate']:.2%}")

    st.subheader("Model comparison")
    st.dataframe(pd.DataFrame({
        "Model": ["XGBoost", "Random Forest"],
        "Accuracy": [x["accuracy"], r["accuracy"]],
        "Macro precision": [x["macro_precision"], r["macro_precision"]],
        "Macro recall": [x["macro_recall"], r["macro_recall"]],
        "Macro F1": [x["macro_f1"], r["macro_f1"]],
    }).style.format({c: "{:.3f}" for c in ["Accuracy", "Macro precision", "Macro recall", "Macro F1"]}),
        hide_index=True, width="stretch")
    st.markdown(f"**Full system** (IF + XGBoost + decision rule): exact-match accuracy "
                f"**{s['exact_match_accuracy']:.2%}**, unknown-anomaly rate {s['unknown_rate']:.2%}, "
                f"missed-fault rate {s['missed_fault_rate']:.2%}.")

    col1, col2 = st.columns([3, 2])
    with col1:
        st.subheader("Confusion matrix (XGBoost)")
        cm = np.array(x["confusion_matrix"])
        lbl = [f"F{c}" for c in M["class_ids"]]
        fig = px.imshow(cm, x=lbl, y=lbl, text_auto=True, color_continuous_scale="Blues",
                        labels=dict(x="Predicted", y="Actual"))
        fig.update_layout(height=450)
        st.plotly_chart(fig, width="stretch")
    with col2:
        st.subheader("Per-class report")
        pc = pd.DataFrame(x["per_class"]).T
        pc = pc.loc[[n for n in M["class_names"] if n in pc.index], ["precision", "recall", "f1-score", "support"]]
        st.dataframe(pc.style.format("{:.3f}", subset=["precision", "recall", "f1-score"]),
                     width="stretch")
        st.subheader("Isolation Forest flag rate per class")
        st.dataframe(pd.Series(i["per_class_flag_rate"], name="flagged").to_frame()
                     .style.format("{:.1%}"), width="stretch")

    st.subheader("Top features (live classifier importance)")
    imp = pd.Series(pred.clf.feature_importances_, index=pred.features).nlargest(15)[::-1]
    fig = px.bar(imp, orientation="h", labels={"value": "importance", "index": ""})
    fig.update_layout(height=450, showlegend=False)
    st.plotly_chart(fig, width="stretch")
    shap_png = resolve(cfg["paths"]["models_dir"]) / fs / "shap_summary.png"
    if shap_png.exists():
        st.subheader("SHAP summary")
        st.image(str(shap_png))

elif page == "Live replay":
    st.title("Live replay")
    st.caption("Replays windows from a scenario file as if they were arriving from the ESP32.")
    c = st.columns([2, 1, 1])
    cls = c[0].selectbox("Scenario", list(names), format_func=lambda k: f"F{k} – {names[k]}")
    raw = get_raw(cls)
    W = pred.window_size
    n_win = len(raw) // W
    start = c[1].number_input("Start window", 0, max(n_win - 1, 0), int(n_win * 0.85))
    steps = c[2].number_input("Windows to play", 1, 200, 30)
    speed = st.slider("Delay per window (s)", 0.0, 1.0, 0.15)

    if st.button("▶ Play", type="primary"):
        top, hist_ph = st.empty(), st.empty()
        history = []
        for k in range(int(start), min(int(start) + int(steps), n_win)):
            p = pred.predict_window(raw.iloc[k * W:(k + 1) * W])
            history.append({"window": k, "health": p.health["score"], "anomaly": p.anomaly_score,
                            "status": p.label})
            with top.container():
                a, b, cc = st.columns([1.1, 1.4, 1.2])
                a.plotly_chart(gauge(p.health["score"], p.health["band"]), width="stretch",
                               key=f"g{k}")
                with b:
                    status_card(p)
                    last = raw.iloc[k * W:(k + 1) * W]
                    m = st.columns(3)
                    m[0].metric("PV voltage", f"{last.Vpv.mean():.1f} V")
                    m[1].metric("PV current", f"{last.Ipv.mean():.2f} A")
                    m[2].metric("PV power", f"{(last.Vpv * last.Ipv).mean():.0f} W")
                cc.plotly_chart(prob_chart(p.probabilities), width="stretch", key=f"p{k}")
            h = pd.DataFrame(history)
            fig = go.Figure()
            fig.add_scatter(x=h.window, y=h.health, name="health", mode="lines+markers")
            fig.add_scatter(x=h.window, y=h.anomaly * 100, name="anomaly ×100", mode="lines")
            fig.update_layout(height=280, yaxis_range=[0, 105], margin=dict(t=10))
            hist_ph.plotly_chart(fig, width="stretch", key=f"h{k}")
            time.sleep(speed)
        st.dataframe(pd.DataFrame(history)["status"].value_counts().rename("windows"))

elif page == "Manual input":
    st.title("Manual input – sensor readings")
    st.caption("Enter readings the way sensors report them. A realistic window is built from a real "
               "recorded window (keeping its waveform shape and noise) and passed through the full "
               "pipeline: data check → features → Isolation Forest → classifier → health.")
    W = pred.window_size
    c0, c1 = st.columns([2, 1])
    base_cls = c0.selectbox("Start from a recorded window of", list(names),
                            format_func=lambda k: f"F{k} – {names[k]}")
    raw = get_raw(base_cls)
    n_win = len(raw) // W
    k = c1.number_input("Window (test region)", int(n_win * 0.85), n_win - 1, int(n_win * 0.9))
    base = raw.iloc[k * W:(k + 1) * W].reset_index(drop=True)
    ref = base.mean()
    key = f"{base_cls}-{k}"

    st.markdown("**Sensor readings** (defaults = the selected recorded window)")
    a, b, c = st.columns(3)
    vpv = a.number_input("PV voltage Vpv (V)", value=round(float(ref.Vpv), 2), step=1.0, key="vpv" + key)
    ipv = b.number_input("PV current Ipv (A)", value=round(float(ref.Ipv), 3), step=0.1, key="ipv" + key)
    vdc = c.number_input("DC-link voltage Vdc (V)", value=round(float(ref.Vdc), 2), step=1.0, key="vdc" + key)
    vac = a.number_input("AC voltage magnitude Vabc", value=round(float(ref.Vabc), 3), step=1.0, key="vac" + key)
    iac = b.number_input("AC current magnitude Iabc", value=round(float(ref.Iabc), 4), step=0.05, key="iac" + key)
    f = c.number_input("Frequency (Hz)", value=round(float(ref.Vf), 3), step=0.1, key="f" + key)

    def ratio(new, old):
        return new / old if abs(old) > 1e-9 else 1.0

    w = base.copy()
    w["Vpv"] *= ratio(vpv, ref.Vpv)
    w["Ipv"] *= ratio(ipv, ref.Ipv)
    w["Vdc"] *= ratio(vdc, ref.Vdc)
    for col in ["va", "vb", "vc", "Vabc"]:
        w[col] *= ratio(vac, ref.Vabc)
    for col in ["ia", "ib", "ic", "Iabc"]:
        w[col] *= ratio(iac, ref.Iabc)
    for col in ["Vf", "If"]:
        w[col] += f - ref.Vf

    ppv, pac = (w.Vpv * w.Ipv).mean(), (w.Vabc * w.Iabc).mean()
    m = st.columns(3)
    m[0].metric("PV power", f"{ppv:.1f} W", f"{ppv - (base.Vpv * base.Ipv).mean():+.1f}")
    m[1].metric("AC power (proxy)", f"{pac:.1f}", f"{pac - (base.Vabc * base.Iabc).mean():+.1f}")
    m[2].metric("Efficiency proxy", f"{pac / ppv:.3f}" if ppv else "–")

    p = pred.predict_window(w)
    a, b, c = st.columns([1.1, 1.4, 1.2])
    a.plotly_chart(gauge(p.health["score"], p.health["band"]), width="stretch")
    with b:
        status_card(p)
        if p.health["components"]:
            st.caption("Health components (1 = good)")
            st.json({kk: round(v, 3) for kk, v in p.health["components"].items()})
    if p.probabilities:
        c.plotly_chart(prob_chart(p.probabilities), width="stretch")
    with st.expander("See the window the model received"):
        sig = st.multiselect("Signals", list(w.columns), default=["Ipv", "Vpv"])
        if sig:
            st.plotly_chart(px.line(w[sig]), width="stretch")
