"""
================================================================================
 PhysioDrive Analytics Suite
 Developed by PhD Farah Ridha
--------------------------------------------------------------------------------
 A research-grade, interactive application for the analysis and visualization
 of multi-modal driver biosignals (ECG, BVP, EDA, Respiration), designed for
 drowsiness and physiological-state monitoring research (HADRIAN-LAS dataset
 and compatible formats).

 Run with:
     streamlit run physiodrive_app.py

 Requirements (see requirements.txt):
     streamlit, plotly, pandas, numpy, scipy, neurokit2, openpyxl
================================================================================
"""

import io
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import signal as sig

try:
    import neurokit2 as nk
    NK_AVAILABLE = True
except ImportError:
    NK_AVAILABLE = False


# ==============================================================================
# 1. APP CONFIG & DARK "RESEARCH LAB" THEME
# ==============================================================================

st.set_page_config(
    page_title="PhysioDrive Analytics Suite",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

DARK_CSS = """
<style>
    .stApp {
        background-color: #0e1117;
        color: #e6e6e6;
    }
    .main-header {
        font-size: 2.1rem;
        font-weight: 700;
        color: #4FD1C5;
        padding-bottom: 0;
        margin-bottom: 0;
    }
    .sub-header {
        font-size: 1.0rem;
        color: #9aa5b1;
        margin-top: 0;
        padding-top: 0;
    }
    .metric-card {
        background-color: #161b22;
        border: 1px solid #2d333b;
        border-radius: 10px;
        padding: 14px 18px;
        margin-bottom: 8px;
    }
    .section-title {
        color: #4FD1C5;
        font-size: 1.15rem;
        font-weight: 600;
        border-bottom: 1px solid #2d333b;
        padding-bottom: 6px;
        margin-top: 18px;
        margin-bottom: 10px;
    }
    div[data-testid="stSidebar"] {
        background-color: #10141a;
    }
    .stDownloadButton button, .stButton button {
        background-color: #1f6f6a;
        color: white;
        border-radius: 6px;
        border: none;
    }
    .stDownloadButton button:hover, .stButton button:hover {
        background-color: #2a9d94;
    }
</style>
"""
st.markdown(DARK_CSS, unsafe_allow_html=True)

PLOTLY_TEMPLATE = "plotly_dark"

SIGNAL_COLORS = {
    "ECG": "#FF6B6B",
    "BVP": "#4FD1C5",
    "EDA": "#F6C90E",
    "Resp": "#8A8FFF",
}


# ==============================================================================
# 2. CONSTANTS — dataset-specific configuration
# ==============================================================================

DEFAULT_FS = 400.0  # Hz — HADRIAN-LAS biosignals are pre-resampled to this rate
SAMPLES_PER_5MIN_CHUNK = int(5 * 60 * DEFAULT_FS)  # 120,000 samples

FILTER_CONFIG = {
    "ECG":  {"type": "band", "low": 0.5,  "high": 40},
    "BVP":  {"type": "band", "low": 0.5,  "high": 8},
    "Resp": {"type": "band", "low": 0.05, "high": 1},
    "EDA":  {"type": "low",  "cutoff": 1},
}

MAX_DISPLAY_POINTS = 6000  # downsampling cap for smooth interactive plotting

WINDOW_PRESETS = {
    "5 seconds": 5,
    "10 seconds": 10,
    "30 seconds": 30,
    "Full chunk": None,
    "Custom": "custom",
}


# ==============================================================================
# 3. DATA STRUCTURES
# ==============================================================================

@dataclass
class LoadedRecording:
    driver_id: str
    fs: float
    raw_df: pd.DataFrame
    clean_df: Optional[pd.DataFrame] = None
    chunk_options: list = field(default_factory=list)


# ==============================================================================
# 4. CORE SIGNAL PROCESSING (mirrors the offline feature-extraction pipeline)
# ==============================================================================

def normalize_chunk_label(raw_label: str) -> str:
    """Normalizes a chunk label to: 'start', '1'..'36', 'adverse meteorological event', 'end'."""
    s = str(raw_label).strip().lower()
    s = s.replace("chunk-", "").replace("chunk_", "").replace("chunk", "").strip()
    return s


def standardize_chunk_column(df: pd.DataFrame) -> pd.DataFrame:
    """Finds the chunk column regardless of capitalization ('chunk'/'Chunks'/...) and renames it."""
    candidates = [c for c in df.columns if c.strip().lower() in ("chunk", "chunks")]
    if not candidates:
        raise KeyError(f"No chunk column found. Available columns: {df.columns.tolist()}")
    if candidates[0] != "chunk":
        df = df.rename(columns={candidates[0]: "chunk"})
    return df


def sniff_separator(raw_bytes: bytes) -> str:
    """Detects whether the file uses ',' or ';' as a separator from its header line."""
    first_line = raw_bytes.split(b"\n", 1)[0].decode("utf-8", errors="ignore")
    return ";" if first_line.count(";") > first_line.count(",") else ","


@st.cache_data(show_spinner=False)
def load_biosignal_csv(file_bytes: bytes, driver_id: str) -> pd.DataFrame:
    """Loads a single driver's raw biosignal CSV (ECG/BVP/EDA/Resp + chunk + TIMESTAMP)."""
    sep = sniff_separator(file_bytes)
    df = pd.read_csv(io.BytesIO(file_bytes), sep=sep)
    df.columns = [c.strip() for c in df.columns]
    df = standardize_chunk_column(df)

    required = {"TIMESTAMP", "Resp", "ECG", "BVP", "EDA"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing expected columns in {driver_id}: {missing}")

    df["driver_id"] = driver_id
    df["chunk_norm"] = df["chunk"].apply(normalize_chunk_label)
    return df


def clip_outliers(series: pd.Series, n_std: float = 5.0) -> pd.Series:
    mean, std = series.mean(), series.std()
    return series.clip(mean - n_std * std, mean + n_std * std)


def bandpass_filter(data: np.ndarray, lowcut: float, highcut: float, fs: float, order: int = 4) -> np.ndarray:
    nyq = 0.5 * fs
    low, high = max(lowcut / nyq, 1e-5), min(highcut / nyq, 0.999)
    b, a = sig.butter(order, [low, high], btype="band")
    return sig.filtfilt(b, a, data)


def lowpass_filter(data: np.ndarray, cutoff: float, fs: float, order: int = 4) -> np.ndarray:
    nyq = 0.5 * fs
    b, a = sig.butter(order, cutoff / nyq, btype="low")
    return sig.filtfilt(b, a, data)


@st.cache_data(show_spinner=False)
def clean_recording(raw_df: pd.DataFrame, fs: float) -> pd.DataFrame:
    """Full cleaning pass: dedupe/interpolate, clip outliers, apply per-signal filters."""
    g = raw_df.sort_values("TIMESTAMP").drop_duplicates(subset="TIMESTAMP").copy()
    signal_cols = ["Resp", "ECG", "BVP", "EDA"]
    g[signal_cols] = g[signal_cols].interpolate(method="linear", limit=int(fs), limit_direction="both")
    g = g.dropna(subset=signal_cols)

    for col in signal_cols:
        g[col] = clip_outliers(g[col])
        cfg = FILTER_CONFIG[col]
        try:
            if cfg["type"] == "band":
                g[col + "_clean"] = bandpass_filter(g[col].values, cfg["low"], cfg["high"], fs)
            else:
                g[col + "_clean"] = lowpass_filter(g[col].values, cfg["cutoff"], fs)
        except ValueError:
            g[col + "_clean"] = g[col]
    return g.reset_index(drop=True)


# ------------------------------------------------------------------------------
# Feature extraction (NeuroKit2-based) — same logic as the offline pipeline
# ------------------------------------------------------------------------------

def extract_ecg_features(ecg_signal: np.ndarray, fs: float) -> dict:
    feats, peaks = {}, None
    try:
        signals, info = nk.ecg_process(ecg_signal, sampling_rate=fs)
        hrv = nk.hrv(info, sampling_rate=fs, show=False)
        feats["ecg_hr_mean"] = signals["ECG_Rate"].mean()
        feats["ecg_hr_std"] = signals["ECG_Rate"].std()
        for col in ["HRV_RMSSD", "HRV_SDNN", "HRV_pNN50", "HRV_LF", "HRV_HF", "HRV_LFHF"]:
            feats[col.lower()] = hrv[col].values[0] if col in hrv.columns else np.nan
        peaks = np.where(signals["ECG_R_Peaks"].values == 1)[0]
    except Exception:
        feats = {k: np.nan for k in
                 ["ecg_hr_mean", "ecg_hr_std", "hrv_rmssd", "hrv_sdnn", "hrv_pnn50", "hrv_lf", "hrv_hf", "hrv_lfhf"]}
    return feats, peaks


def extract_eda_features(eda_signal: np.ndarray, fs: float) -> dict:
    feats, scr_onsets = {}, None
    try:
        signals, info = nk.eda_process(eda_signal, sampling_rate=fs)
        feats["eda_scl_mean"] = signals["EDA_Tonic"].mean()
        feats["eda_scl_std"] = signals["EDA_Tonic"].std()
        feats["eda_scr_count"] = len(info["SCR_Peaks"])
        amps = signals["EDA_Phasic"].values
        feats["eda_scr_amplitude_mean"] = np.mean(amps[amps > 0]) if np.any(amps > 0) else 0.0
        scr_onsets = np.asarray(info.get("SCR_Onsets", []))
    except Exception:
        feats = {k: np.nan for k in
                 ["eda_scl_mean", "eda_scl_std", "eda_scr_count", "eda_scr_amplitude_mean"]}
    return feats, scr_onsets


def extract_bvp_features(bvp_signal: np.ndarray, fs: float) -> dict:
    feats, peaks = {}, None
    try:
        signals, info = nk.ppg_process(bvp_signal, sampling_rate=fs)
        feats["bvp_rate_mean"] = signals["PPG_Rate"].mean()
        feats["bvp_rate_std"] = signals["PPG_Rate"].std()
        peaks = np.asarray(info["PPG_Peaks"])
        if len(peaks) > 3:
            ibi = np.diff(peaks) / fs * 1000
            feats["bvp_rmssd"] = np.sqrt(np.mean(np.diff(ibi) ** 2))
        else:
            feats["bvp_rmssd"] = np.nan
    except Exception:
        feats = {k: np.nan for k in ["bvp_rate_mean", "bvp_rate_std", "bvp_rmssd"]}
    return feats, peaks


def extract_resp_features(resp_signal: np.ndarray, fs: float) -> dict:
    feats = {}
    try:
        signals, info = nk.rsp_process(resp_signal, sampling_rate=fs)
        feats["resp_rate_mean"] = signals["RSP_Rate"].mean()
        feats["resp_rate_std"] = signals["RSP_Rate"].std()
        feats["resp_amplitude_mean"] = signals["RSP_Amplitude"].mean()
    except Exception:
        feats = {k: np.nan for k in ["resp_rate_mean", "resp_rate_std", "resp_amplitude_mean"]}
    return feats


def extract_baseline_features(start_df: pd.DataFrame, fs: float) -> dict:
    """Lightweight baseline stats from the short ~25s 'Start' chunk."""
    feats = {}
    try:
        ecg_signals, _ = nk.ecg_process(start_df["ECG_clean"].values, sampling_rate=fs)
        feats["baseline_ecg_hr_mean"] = ecg_signals["ECG_Rate"].mean()
    except Exception:
        feats["baseline_ecg_hr_mean"] = np.nan
    try:
        eda_signals, _ = nk.eda_process(start_df["EDA_clean"].values, sampling_rate=fs)
        feats["baseline_eda_scl_mean"] = eda_signals["EDA_Tonic"].mean()
    except Exception:
        feats["baseline_eda_scl_mean"] = np.nan
    try:
        bvp_signals, _ = nk.ppg_process(start_df["BVP_clean"].values, sampling_rate=fs)
        feats["baseline_bvp_rate_mean"] = bvp_signals["PPG_Rate"].mean()
    except Exception:
        feats["baseline_bvp_rate_mean"] = np.nan
    try:
        rsp_signals, _ = nk.rsp_process(start_df["Resp_clean"].values, sampling_rate=fs)
        feats["baseline_resp_rate_mean"] = rsp_signals["RSP_Rate"].mean()
    except Exception:
        feats["baseline_resp_rate_mean"] = np.nan
    return feats


def downsample_for_display(y: np.ndarray, max_points: int = MAX_DISPLAY_POINTS):
    """Returns (indices, values) decimated for smooth interactive plotting."""
    n = len(y)
    if n <= max_points:
        return np.arange(n), y
    step = int(np.ceil(n / max_points))
    idx = np.arange(0, n, step)
    return idx, y[idx]


# ==============================================================================
# 5. SIDEBAR — data ingestion & navigation
# ==============================================================================

st.markdown('<p class="main-header">🧬 PhysioDrive Analytics Suite</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-header">Developed by PhD Farah Ridha — Multi-modal biosignal analysis '
    'for driver drowsiness &amp; physiological monitoring research</p>',
    unsafe_allow_html=True,
)

if not NK_AVAILABLE:
    st.error(
        "NeuroKit2 is not installed in this environment. Run `pip install neurokit2` "
        "and restart the app to enable feature extraction and peak annotation."
    )

with st.sidebar:
    st.markdown('<p class="section-title">📁 Data Ingestion</p>', unsafe_allow_html=True)

    uploaded_files = st.file_uploader(
        "Load one or more biosignal CSV files (e.g. ID_53_BiosignalsData.csv)",
        type=["csv"],
        accept_multiple_files=True,
    )

    fs = st.number_input("Sampling frequency (Hz)", value=DEFAULT_FS, step=1.0, format="%.1f")

    if uploaded_files:
        driver_ids = [f.name.split("_BiosignalsData")[0].split(".csv")[0] for f in uploaded_files]
        selected_idx = st.selectbox(
            "Active driver / recording",
            options=list(range(len(uploaded_files))),
            format_func=lambda i: driver_ids[i],
        )
        active_file = uploaded_files[selected_idx]
        active_driver_id = driver_ids[selected_idx]
    else:
        active_file, active_driver_id = None, None

    st.markdown('<p class="section-title">🧭 Chunk Navigator</p>', unsafe_allow_html=True)
    st.caption("Jump through the ~180-min session: baseline, Chunk 1–36, adverse-weather chunk.")

# Stop here (with a friendly prompt) until data is loaded
if active_file is None:
    st.info("⬅️ Upload at least one `*_BiosignalsData.csv` file from the sidebar to begin.")
    st.markdown('<p class="section-title">ℹ️ About / Metadata</p>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="metric-card">
        <b>Lead Researcher / Author:</b> PhD Farah Ridha<br>
        <b>Application:</b> PhysioDrive Analytics Suite<br>
        <b>Scope:</b> Interactive exploration, cleaning, and NeuroKit2-based feature extraction
        of ECG, BVP, EDA, and Respiration signals collected during long, monotonous driving
        sessions, in support of driver drowsiness and low-arousal state detection research.<br>
        <b>Default sampling rate:</b> 400.0 Hz (120,000 samples / 5-min chunk)<br>
        <b>Compatible dataset:</b> HADRIAN-LAS (and any biosignal CSV following the same
        chunk / TIMESTAMP / Resp / ECG / BVP / EDA schema)
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.stop()

# ==============================================================================
# 6. LOAD & CLEAN ACTIVE RECORDING
# ==============================================================================

file_bytes = active_file.getvalue()
try:
    raw_df = load_biosignal_csv(file_bytes, active_driver_id)
except Exception as e:
    st.error(f"Failed to load {active_driver_id}: {e}")
    st.stop()

with st.spinner(f"Cleaning & filtering {active_driver_id} ({len(raw_df):,} samples)..."):
    clean_df = clean_recording(raw_df, fs)

chunk_options_norm = list(dict.fromkeys(clean_df["chunk_norm"]))  # preserves first-seen order


def chunk_display_name(norm_label: str) -> str:
    if norm_label == "start":
        return "Baseline (Start)"
    if norm_label == "end":
        return "End (post-task)"
    if norm_label == "adverse meteorological event":
        return "Chunk 37 — Adverse Meteorological Event"
    return f"Chunk {norm_label}"


ordered_driving = sorted(
    [c for c in chunk_options_norm if c not in ("start", "end", "adverse meteorological event")],
    key=lambda x: int(x) if x.isdigit() else 999,
)
display_order = (
    (["start"] if "start" in chunk_options_norm else [])
    + ordered_driving
    + (["adverse meteorological event"] if "adverse meteorological event" in chunk_options_norm else [])
    + (["end"] if "end" in chunk_options_norm else [])
)

with st.sidebar:
    selected_chunk_norm = st.selectbox(
        "Select chunk",
        options=display_order,
        format_func=chunk_display_name,
        index=1 if len(display_order) > 1 else 0,
    )

    st.markdown('<p class="section-title">🔍 Window Selector</p>', unsafe_allow_html=True)
    window_choice = st.radio("Zoom window", options=list(WINDOW_PRESETS.keys()), index=2)

chunk_df = clean_df[clean_df["chunk_norm"] == selected_chunk_norm].reset_index(drop=True)
n_samples_chunk = len(chunk_df)
chunk_duration_s = n_samples_chunk / fs if fs > 0 else 0

with st.sidebar:
    if window_choice == "Custom":
        max_start = max(int(chunk_duration_s) - 1, 0)
        start_s, end_s = st.slider(
            "Custom time range (s) within chunk",
            0, max(int(chunk_duration_s), 1),
            (0, min(30, max(int(chunk_duration_s), 1))),
        )
    elif window_choice == "Full chunk":
        start_s, end_s = 0, chunk_duration_s
    else:
        window_len = WINDOW_PRESETS[window_choice]
        max_start = max(chunk_duration_s - window_len, 0)
        start_s = st.slider("Window start (s)", 0.0, float(max_start), 0.0, step=1.0)
        end_s = start_s + window_len

    st.caption(f"Chunk length: {chunk_duration_s:.1f} s ({n_samples_chunk:,} samples)")

start_idx = int(start_s * fs)
end_idx = int(min(end_s * fs, n_samples_chunk))
view_df = chunk_df.iloc[start_idx:end_idx].reset_index(drop=True)
time_axis = np.arange(len(view_df)) / fs + start_s  # t = n / Fs, offset to window start


# ==============================================================================
# 7. MAIN TABS
# ==============================================================================

tab_explorer, tab_features, tab_about = st.tabs(
    ["📊 Signal Explorer", "🧪 Feature Extraction Engine", "ℹ️ About / Metadata"]
)

# ------------------------------------------------------------------------------
# TAB 1 — Multi-signal visualizer
# ------------------------------------------------------------------------------
with tab_explorer:
    st.markdown(
        f'<p class="section-title">Driver: {active_driver_id} — '
        f'{chunk_display_name(selected_chunk_norm)} — '
        f'Window: {start_s:.1f}s → {end_s:.1f}s</p>',
        unsafe_allow_html=True,
    )

    show_peaks = st.checkbox(
        "Overlay peak annotations (R-peaks / systolic peaks / SCR onsets)",
        value=True,
        disabled=not NK_AVAILABLE,
    )

    fig = make_subplots(
        rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.035,
        subplot_titles=("ECG", "BVP", "EDA", "Respiration"),
    )

    signal_map = [("ECG", 1), ("BVP", 2), ("EDA", 3), ("Resp", 4)]
    peak_indices = {}

    if show_peaks and NK_AVAILABLE and len(view_df) > int(fs * 2):
        _, ecg_peaks = extract_ecg_features(view_df["ECG_clean"].values, fs)
        _, scr_onsets = extract_eda_features(view_df["EDA_clean"].values, fs)
        _, bvp_peaks = extract_bvp_features(view_df["BVP_clean"].values, fs)
        peak_indices = {"ECG": ecg_peaks, "BVP": bvp_peaks, "EDA": scr_onsets}

    for sig_name, row in signal_map:
        idx, y_ds = downsample_for_display(view_df[sig_name + "_clean"].values)
        x_ds = time_axis[idx]
        fig.add_trace(
            go.Scatter(
                x=x_ds, y=y_ds, mode="lines", name=sig_name,
                line=dict(color=SIGNAL_COLORS[sig_name], width=1.3),
                hovertemplate=f"{sig_name}: %{{y:.3f}}<br>t=%{{x:.2f}}s<extra></extra>",
            ),
            row=row, col=1,
        )
        pk = peak_indices.get(sig_name)
        if pk is not None and len(pk) > 0:
            pk = pk[(pk >= 0) & (pk < len(view_df))]
            fig.add_trace(
                go.Scatter(
                    x=time_axis[pk], y=view_df[sig_name + "_clean"].values[pk],
                    mode="markers", name=f"{sig_name} peaks",
                    marker=dict(color="white", size=6, symbol="x"),
                    hovertemplate=f"{sig_name} peak<br>t=%{{x:.2f}}s<extra></extra>",
                ),
                row=row, col=1,
            )

    fig.update_layout(
        template=PLOTLY_TEMPLATE, height=780, showlegend=False,
        margin=dict(l=50, r=20, t=40, b=40),
        plot_bgcolor="#0e1117", paper_bgcolor="#0e1117",
    )
    fig.update_xaxes(title_text="Time (s)", row=4, col=1)
    st.plotly_chart(fig, use_container_width=True)

    if len(view_df) > MAX_DISPLAY_POINTS:
        st.caption(
            f"⚡ Display downsampled to ≤{MAX_DISPLAY_POINTS:,} points per trace for smooth "
            f"interaction ({len(view_df):,} raw samples in this window). Feature extraction "
            f"always uses the full-resolution signal."
        )

# ------------------------------------------------------------------------------
# TAB 2 — Feature extraction engine
# ------------------------------------------------------------------------------
with tab_features:
    st.markdown('<p class="section-title">Chunk-level Biometric Features</p>', unsafe_allow_html=True)

    if not NK_AVAILABLE:
        st.warning("Install NeuroKit2 to enable feature extraction.")
    else:
        compute_col, _ = st.columns([1, 3])
        with compute_col:
            run_extraction = st.button("▶ Extract features for this chunk", use_container_width=True)

        if run_extraction or "last_features" not in st.session_state:
            with st.spinner("Running ECG / EDA / BVP / Respiration feature extraction..."):
                ecg_feats, _ = extract_ecg_features(chunk_df["ECG_clean"].values, fs)
                eda_feats, _ = extract_eda_features(chunk_df["EDA_clean"].values, fs)
                bvp_feats, _ = extract_bvp_features(chunk_df["BVP_clean"].values, fs)
                resp_feats = extract_resp_features(chunk_df["Resp_clean"].values, fs)

                baseline_feats = {}
                start_df = clean_df[clean_df["chunk_norm"] == "start"]
                if len(start_df) > 0:
                    baseline_feats = extract_baseline_features(start_df, fs)

                all_feats = {**ecg_feats, **eda_feats, **bvp_feats, **resp_feats}
                if baseline_feats:
                    all_feats["delta_hr"] = all_feats.get("ecg_hr_mean", np.nan) - baseline_feats.get("baseline_ecg_hr_mean", np.nan)
                    all_feats["delta_eda_scl"] = all_feats.get("eda_scl_mean", np.nan) - baseline_feats.get("baseline_eda_scl_mean", np.nan)
                    all_feats["delta_bvp_rate"] = all_feats.get("bvp_rate_mean", np.nan) - baseline_feats.get("baseline_bvp_rate_mean", np.nan)
                    all_feats["delta_resp_rate"] = all_feats.get("resp_rate_mean", np.nan) - baseline_feats.get("baseline_resp_rate_mean", np.nan)

                st.session_state["last_features"] = {
                    "driver_id": active_driver_id,
                    "chunk": selected_chunk_norm,
                    **all_feats,
                }

        feats = st.session_state.get("last_features", {})

        if feats:
            groups = {
                "❤️ ECG / HRV": ["ecg_hr_mean", "ecg_hr_std", "hrv_rmssd", "hrv_sdnn", "hrv_pnn50", "hrv_lf", "hrv_hf", "hrv_lfhf"],
                "💧 EDA": ["eda_scl_mean", "eda_scl_std", "eda_scr_count", "eda_scr_amplitude_mean"],
                "🩸 BVP": ["bvp_rate_mean", "bvp_rate_std", "bvp_rmssd"],
                "🌬️ Respiration": ["resp_rate_mean", "resp_rate_std", "resp_amplitude_mean"],
                "📐 Baseline Δ (vs. Start)": ["delta_hr", "delta_eda_scl", "delta_bvp_rate", "delta_resp_rate"],
            }

            for group_name, cols in groups.items():
                st.markdown(f"**{group_name}**")
                present = [c for c in cols if c in feats]
                metric_cols = st.columns(len(present)) if present else []
                for mc, col_name in zip(metric_cols, present):
                    val = feats[col_name]
                    mc.metric(col_name.replace("_", " "), f"{val:.3f}" if pd.notna(val) else "N/A")

            st.markdown('<p class="section-title">📤 Export</p>', unsafe_allow_html=True)
            feats_df = pd.DataFrame([feats])

            csv_buf = feats_df.to_csv(index=False).encode("utf-8")
            excel_buf = io.BytesIO()
            with pd.ExcelWriter(excel_buf, engine="openpyxl") as writer:
                feats_df.to_excel(writer, index=False, sheet_name="features")

            ec1, ec2 = st.columns(2)
            ec1.download_button(
                "⬇ Download CSV", data=csv_buf,
                file_name=f"{active_driver_id}_{selected_chunk_norm}_features.csv",
                mime="text/csv", use_container_width=True,
            )
            ec2.download_button(
                "⬇ Download Excel", data=excel_buf.getvalue(),
                file_name=f"{active_driver_id}_{selected_chunk_norm}_features.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )

# ------------------------------------------------------------------------------
# TAB 3 — About / Metadata
# ------------------------------------------------------------------------------
with tab_about:
    st.markdown('<p class="section-title">About This Application</p>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="metric-card">
        <b>Lead Researcher / Author:</b> PhD Farah Ridha<br>
        <b>Application:</b> PhysioDrive Analytics Suite<br>
        <b>Purpose:</b> Interactive exploration, signal cleaning, and NeuroKit2-based feature
        extraction of ECG, BVP, EDA, and Respiration signals recorded during long, monotonous
        driving sessions — built to support driver drowsiness / low-arousal state detection
        research, and as a front-end companion to an offline batch feature-extraction pipeline.<br><br>
        <b>Signal processing pipeline (per signal):</b>
        <ul>
            <li>Duplicate/short-gap handling via linear interpolation</li>
            <li>Outlier clipping at ±5 standard deviations</li>
            <li>Band-pass filtering — ECG: 0.5–40 Hz · BVP: 0.5–8 Hz · Respiration: 0.05–1 Hz</li>
            <li>Low-pass filtering — EDA: 1 Hz</li>
        </ul>
        <b>Default sampling rate:</b> 400.0 Hz (120,000 samples per 5-minute chunk), t = n / Fs<br>
        <b>Compatible schema:</b> chunk, TIMESTAMP, Resp, ECG, BVP, EDA (HADRIAN-LAS and
        equivalent biosignal CSV formats)
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<p class="section-title">Currently Loaded Recording</p>', unsafe_allow_html=True)
    info_cols = st.columns(4)
    info_cols[0].metric("Driver ID", active_driver_id)
    info_cols[1].metric("Sampling Rate", f"{fs:.1f} Hz")
    info_cols[2].metric("Total Samples", f"{len(clean_df):,}")
    info_cols[3].metric("Chunks Detected", f"{len(chunk_options_norm)}")
