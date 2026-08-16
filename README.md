# PhysioDrive Analytics Suite

![PhysioDrive Analytics Suite](physiodrive_app.jpg)

# PhysioDrive Analytics Suite


### Developed by PhD Farah Ridha

Interactive Streamlit + Plotly application for analyzing and visualizing
multi-modal driver biosignals (ECG, BVP, EDA, Respiration) — built for
drowsiness and physiological-state monitoring research (HADRIAN-LAS and
compatible datasets).

## Setup (Anaconda)

```bash
conda create -n physiodrive python=3.10 -y
conda activate physiodrive
pip install -r requirements.txt
```

## Run

```bash
streamlit run physiodrive_app.py
```

This opens the app in your browser (default: http://localhost:8501).

## Using the app

1. **Upload** one or more `*_BiosignalsData.csv` files from the sidebar
   (expects columns: `chunk`/`Chunks`, `TIMESTAMP`, `Resp`, `ECG`, `BVP`, `EDA`;
   `,` or `;` separated — both are auto-detected).
2. **Pick the active driver** if you uploaded several files.
3. **Navigate chunks** — Baseline (Start), Chunk 1–36, the Adverse Meteorological
   Event chunk, and End are all selectable.
4. **Zoom the window** — 5s / 10s / 30s presets, full chunk, or a custom
   time range slider.
5. **Signal Explorer tab** — synchronized ECG/BVP/EDA/Respiration plots with
   optional peak overlays (R-peaks, BVP systolic peaks, EDA SCR onsets).
6. **Feature Extraction Engine tab** — NeuroKit2-based HRV/EDA/BVP/Respiration
   metrics for the selected chunk, plus delta-from-baseline values. Export to
   CSV or Excel.
7. **About / Metadata tab** — researcher credentials, pipeline description,
   and current recording info.

## Notes

- Sampling rate defaults to 400.0 Hz (matches the pre-processed HADRIAN-LAS
  biosignal files) but is editable in the sidebar.
- Plots are downsampled to ≤6000 points per trace for smooth interaction;
  feature extraction always runs on the full-resolution signal.
- Cleaning pipeline: linear interpolation for short gaps, ±5 SD outlier
  clipping, band-pass filters for ECG (0.5–40 Hz) / BVP (0.5–8 Hz) /
  Respiration (0.05–1 Hz), low-pass filter for EDA (1 Hz).
