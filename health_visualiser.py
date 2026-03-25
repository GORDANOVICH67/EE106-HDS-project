# -*- coding: utf-8 -*-
"""
EE106 — Digital Health Data Visualisation  (improved output edition)

Hospital-at-Home / Virtual Ward monitoring.
Biomarkers: Heart Rate, Respiration Rate, Temperature, SpO2.
Optional: triaxial accelerometer (ax, ay, az).

What's new vs draft_3:
  • Consistent clinical colour theme across every figure
  • Per-participant DASHBOARD  — all 4 biomarkers in one 2×2 panel with
    alert threshold bands and alert events marked
  • ALERT TIMELINE  — swimlane event plot showing exactly when each
    biomarker fired an alert (great for clinician review)
  • VIOLIN + STRIP plots  — richer distribution view than a plain histogram
  • HOURLY RHYTHM HEATMAP  — shows which time-of-day biomarker values peak
    (one figure per biomarker, all participants stacked as rows)
  • GROUP COMPARISON  — horizontal bar chart of mean ± 1 SD per participant
    for each biomarker, making cross-patient comparison instant
  • ALERT SUMMARY BAR CHART  — group-level alert burden at a glance
  • Correlation heatmap  — styled with diverging palette and annotations
  • All individual per-participant plots are still produced in their own
    sub-folder; group-level plots land in the top-level output folder.

Usage (Spyder):
  1. Put health_data_week1.csv in the same folder as this script.
  2. Run (F5).
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.gridspec as gridspec

try:
    import seaborn as sns
    HAS_SEABORN = True
except Exception:
    HAS_SEABORN = False


# ===========================================================================
# CONFIG  (edit these to match your dataset)
# ===========================================================================
CSV_PATH      = Path("health_data_week1.csv")
OUT_DIR       = Path("outputs_visualised")
N_PEOPLE      = 10
RESAMPLE_RULE = "1min"          # "" to disable
ZOOM_START    = "2026-02-01 10:00:00"
ZOOM_END      = "2026-02-01 12:00:00"
ID_COL: str | None = None
TS_COL: str | None = None

PREFERRED_ID_NAMES = [
    "participant_id","patient_id","subject_id","user_id",
    "id","participant","patient","subject",
]
PREFERRED_TS_NAMES = [
    "timestamp","datetime","date_time","recorded_at","time","date","ts",
]

ALIAS_MAP = {
    "heart_rate":       ["heart_rate","hr","heartrate"],
    "respiration_rate": ["respiration_rate","rr","resp_rate","respirationrate"],
    "temperature":      ["temperature","temp"],
    "spo2":             ["spo2","sp02","oxygen","oxygen_saturation"],
}
ACCEL_ALIASES = {
    "ax": ["ax","acc_x","accel_x","acceleration_x"],
    "ay": ["ay","acc_y","accel_y","acceleration_y"],
    "az": ["az","acc_z","accel_z","acceleration_z"],
}

AXIS_LIMITS = {
    "heart_rate":       (30,  200),
    "respiration_rate": (5,   40),
    "temperature":      (34,  41),
    "spo2":             (70,  100),
    "accel_magnitude":  (0,   None),
}

LABELS = {
    "heart_rate":       "Heart Rate (bpm)",
    "respiration_rate": "Respiration Rate (breaths/min)",
    "temperature":      "Temperature (°C)",
    "spo2":             "SpO₂ (%)",
    "accel_magnitude":  "Accel. Magnitude",
}

ALERT_RULES = {
    "heart_rate":       {"high": 120, "low": 40},
    "respiration_rate": {"high": 24,  "low": 8},
    "temperature":      {"high": 38.0,"low": 35.0},
    "spo2":             {"low": 92},
}

MAKE_PLOTS             = True
MAKE_STATS_PLOTS       = True
MAKE_CORRELATION_HEATMAP = True


# ===========================================================================
# THEME  — applied once at startup
# ===========================================================================
BIOMARKER_COLOURS = {
    "heart_rate":       "#E84545",   # red
    "respiration_rate": "#3A86FF",   # blue
    "temperature":      "#FF9500",   # amber
    "spo2":             "#2EC4B6",   # teal
    "accel_magnitude":  "#8338EC",   # purple
}
ALERT_COLOUR  = "#FF3333"
NORMAL_COLOUR = "#AAAAAA"
BAND_ALPHA    = 0.10   # shading alpha for threshold bands

def apply_theme() -> None:
    """Set a clean, clinical-looking matplotlib style."""
    mpl.rcParams.update({
        "figure.facecolor":    "white",
        "axes.facecolor":      "#F9F9F9",
        "axes.edgecolor":      "#CCCCCC",
        "axes.linewidth":      0.8,
        "axes.grid":           True,
        "grid.color":          "#E0E0E0",
        "grid.linewidth":      0.6,
        "grid.linestyle":      "--",
        "font.family":         "DejaVu Sans",
        "font.size":           10,
        "axes.titlesize":      11,
        "axes.titleweight":    "bold",
        "axes.labelsize":      9,
        "xtick.labelsize":     8,
        "ytick.labelsize":     8,
        "legend.fontsize":     8,
        "legend.framealpha":   0.9,
        "figure.dpi":          100,
        "savefig.dpi":         180,
        "savefig.bbox":        "tight",
        "savefig.facecolor":   "white",
        "lines.linewidth":     1.6,
        "lines.antialiased":   True,
    })


# ===========================================================================
# DATA PIPELINE  (identical logic to draft_3, no changes here)
# ===========================================================================
def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)

def norm(s: str) -> str:
    return "".join(ch for ch in str(s).lower().strip() if ch.isalnum())

def sanitize_filename(value: object, max_len: int = 80) -> str:
    s = str(value).strip()
    s = re.sub(r'[<>:"/\\|?*\x00-\x1F]', "_", s)
    s = re.sub(r"\s+", " ", s).strip().rstrip(" .")
    return (s if s else "UNKNOWN")[:max_len]

def find_best_column(columns: list[str], preferred: list[str]) -> str | None:
    col_norm  = {c: norm(c) for c in columns}
    pref_norm = [norm(p) for p in preferred]
    for p in pref_norm:
        for c, cn in col_norm.items():
            if cn == p: return c
    for p in pref_norm:
        for c, cn in col_norm.items():
            if p and p in cn: return c
    return None

def print_headers(path: Path) -> None:
    head = pd.read_csv(path, nrows=5, low_memory=False)
    print("\n=== CSV HEADERS ===")
    print(list(head.columns))
    print("===================\n")

def detect_id_timestamp(path: Path, id_col, ts_col) -> tuple[str, str]:
    head = pd.read_csv(path, nrows=200, low_memory=False)
    cols = list(head.columns)
    if id_col and ts_col:
        return id_col, ts_col
    det_id = id_col or find_best_column(cols, PREFERRED_ID_NAMES)
    det_ts = ts_col or find_best_column(cols, PREFERRED_TS_NAMES)
    if not det_ts:
        best_col, best_score = None, -1.0
        for c in cols:
            score = float(pd.to_datetime(head[c], errors="coerce").notna().mean())
            if score > best_score: best_col, best_score = c, score
        if best_score >= 0.4: det_ts = best_col
    if not det_id:
        best_col, best_score = None, -1.0
        for c in cols:
            s = head[c].dropna()
            if s.empty: continue
            score = 1.0 - s.astype(str).nunique() / max(1, len(s))
            if score > best_score: best_col, best_score = c, score
        if best_score >= 0.1: det_id = best_col
    if not det_id or not det_ts:
        raise ValueError("Could not auto-detect ID/timestamp columns.")
    print(f"Detected ID_COL = {det_id}\nDetected TS_COL = {det_ts}\n")
    return det_id, det_ts

def map_aliases(df: pd.DataFrame, alias_map: dict) -> pd.DataFrame:
    df = df.copy()
    cols_by_norm = {norm(c): c for c in df.columns}
    for std, aliases in alias_map.items():
        if std in df.columns: continue
        for a in aliases:
            a_col = cols_by_norm.get(norm(a))
            if a_col and a_col in df.columns:
                df[std] = df[a_col]; break
    return df

def coerce_numeric(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    df = df.copy()
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df

def parse_timestamp_with_detection(df: pd.DataFrame, ts_col: str):
    df  = df.copy()
    p0  = pd.to_datetime(df[ts_col], errors="coerce")
    pms = pd.to_datetime(df[ts_col], errors="coerce", unit="ms")
    ps  = pd.to_datetime(df[ts_col], errors="coerce", unit="s")
    best = max(
        [(float(p0.notna().mean()), p0, "datetime_string_or_iso"),
         (float(pms.notna().mean()),pms,"epoch_milliseconds"),
         (float(ps.notna().mean()), ps, "epoch_seconds")],
        key=lambda x: x[0])
    df[ts_col] = best[1]
    print(f"Timestamp mode chosen: {best[2]}")
    return df, best[2]

def drop_duplicates_and_merge(df: pd.DataFrame, id_col: str, ts_col: str) -> pd.DataFrame:
    df = df.drop_duplicates()
    df = df.groupby([id_col, ts_col], as_index=False).mean(numeric_only=True)
    return df

def resample_and_interpolate(df: pd.DataFrame, id_col: str, ts_col: str, rule) -> pd.DataFrame:
    df = df.copy().sort_values([id_col, ts_col]).set_index(ts_col)
    frames = []
    for pid, g in df.groupby(id_col):
        g2 = g.drop(columns=[id_col])
        if rule: g2 = g2.resample(rule).mean()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            g2 = g2.interpolate(method="time", limit_direction="both")
        g2[id_col] = pid
        frames.append(g2)
    return pd.concat(frames).reset_index().sort_values([id_col, ts_col])

def first_n_people(df: pd.DataFrame, id_col: str, n: int) -> pd.DataFrame:
    ids = df[id_col].dropna().astype(str).map(str.strip).unique().tolist()[:n]
    return df[df[id_col].astype(str).map(str.strip).isin(ids)].copy()

def apply_alerts(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    overall = pd.Series(False, index=df.index)
    for col, bounds in ALERT_RULES.items():
        if col not in df.columns: continue
        flag = pd.Series(False, index=df.index)
        if "high" in bounds and bounds["high"] is not None: flag |= df[col] > bounds["high"]
        if "low"  in bounds and bounds["low"]  is not None: flag |= df[col] < bounds["low"]
        df[f"alert_{col}"] = flag.astype(int)
        overall |= flag
    df["alert"] = overall.astype(int)
    return df


# ===========================================================================
# SHARED PLOT HELPERS
# ===========================================================================
def _add_threshold_bands(ax, col: str, ylim: tuple) -> None:
    """Shade the danger zones above/below clinical thresholds."""
    rules = ALERT_RULES.get(col, {})
    lo_y, hi_y = ylim
    if hi_y is None: hi_y = ax.get_ylim()[1]

    if "high" in rules and rules["high"] is not None:
        ax.axhline(rules["high"], color=ALERT_COLOUR, lw=0.9, ls="--", alpha=0.7)
        ax.axhspan(rules["high"], hi_y, color=ALERT_COLOUR, alpha=BAND_ALPHA)

    if "low" in rules and rules["low"] is not None:
        ax.axhline(rules["low"],  color=ALERT_COLOUR, lw=0.9, ls="--", alpha=0.7)
        ax.axhspan(lo_y, rules["low"], color=ALERT_COLOUR, alpha=BAND_ALPHA)


def _format_time_axis(ax) -> None:
    """Rotate and format the x-axis for datetime data."""
    ax.xaxis.set_major_formatter(mpl.dates.DateFormatter("%d %b\n%H:%M"))
    plt.setp(ax.get_xticklabels(), rotation=0, ha="center")


def _add_subtitle(fig, text: str) -> None:
    fig.text(0.5, 0.01, text, ha="center", va="bottom",
             fontsize=7, color="#888888", style="italic")


# ===========================================================================
# PLOT 1 — PER-PARTICIPANT DASHBOARD
#   2×2 grid of all biomarkers with threshold bands + alert event markers
# ===========================================================================
def plot_dashboard(g: pd.DataFrame, pid_safe: str, ts_col: str,
                   out_dir: Path) -> None:
    """
    Four-panel dashboard: one sub-plot per biomarker.
    Threshold bands shaded in red, individual alert moments marked with
    vertical dashed lines.
    """
    bio_cols = [c for c in ["heart_rate","respiration_rate","temperature","spo2"]
                if c in g.columns]
    if not bio_cols:
        return

    n = len(bio_cols)
    ncols = 2
    nrows = (n + 1) // 2

    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 4 * nrows),
                             sharex=False, constrained_layout=True)
    axes = np.array(axes).flatten()

    fig.suptitle(f"Clinical Dashboard — Participant {pid_safe}",
                 fontsize=13, fontweight="bold", y=1.01)

    for i, col in enumerate(bio_cols):
        ax = axes[i]
        colour = BIOMARKER_COLOURS.get(col, "#333333")
        lo, hi = AXIS_LIMITS.get(col, (None, None))

        # Main time-series line
        ax.plot(g[ts_col], g[col], color=colour, lw=1.5, alpha=0.9, zorder=3)

        # Threshold bands
        y_lo = lo if lo is not None else g[col].min() * 0.95
        y_hi = hi if hi is not None else g[col].max() * 1.05
        _add_threshold_bands(ax, col, (y_lo, y_hi))

        # Alert event markers (vertical lines at alert moments)
        alert_col = f"alert_{col}"
        if alert_col in g.columns:
            alert_times = g.loc[g[alert_col] == 1, ts_col]
            for t in alert_times:
                ax.axvline(t, color=ALERT_COLOUR, lw=0.5, alpha=0.4, zorder=2)

        if lo is not None or hi is not None:
            ax.set_ylim(lo, hi)

        ax.set_ylabel(LABELS.get(col, col), labelpad=4)
        ax.set_title(LABELS.get(col, col))
        _format_time_axis(ax)

        # Mini legend
        normal_patch = mpatches.Patch(color=colour, label="Reading")
        alert_patch  = mpatches.Patch(color=ALERT_COLOUR, alpha=0.5, label="Alert zone")
        ax.legend(handles=[normal_patch, alert_patch], loc="upper right",
                  framealpha=0.85, fontsize=7)

    # Hide any unused panels
    for j in range(len(bio_cols), len(axes)):
        axes[j].set_visible(False)

    _add_subtitle(fig, f"Resampled to {RESAMPLE_RULE} intervals. "
                       "Dashed red lines = clinical thresholds.")
    fig.savefig(out_dir / f"{pid_safe}_dashboard.png")
    plt.close(fig)


# ===========================================================================
# PLOT 2 — ALERT TIMELINE (swimlane event plot)
#   One row per biomarker; alert moments shown as coloured tick marks
# ===========================================================================
def plot_alert_timeline(g: pd.DataFrame, pid_safe: str, ts_col: str,
                        out_dir: Path) -> None:
    """
    Swimlane view: each row = one biomarker.
    A tick mark appears at every timestamp where an alert fired.
    Useful for seeing whether alerts cluster in time.
    """
    bio_cols = [c for c in ["heart_rate","respiration_rate","temperature","spo2"]
                if c in g.columns]
    alert_cols = [f"alert_{c}" for c in bio_cols if f"alert_{c}" in g.columns]
    if not alert_cols:
        return

    fig, ax = plt.subplots(figsize=(14, 1.5 * len(bio_cols) + 1),
                           constrained_layout=True)

    yticks, ylabels = [], []
    for i, col in enumerate(bio_cols):
        acol = f"alert_{col}"
        if acol not in g.columns:
            continue
        colour = BIOMARKER_COLOURS.get(col, "#333333")
        alert_times = g.loc[g[acol] == 1, ts_col]

        # Background stripe
        ax.axhspan(i - 0.4, i + 0.4, color=colour, alpha=0.06)

        # Tick marks for each alert event
        if not alert_times.empty:
            ax.vlines(alert_times, ymin=i - 0.35, ymax=i + 0.35,
                      color=colour, lw=1.2, alpha=0.8)

        # Annotation: count
        n_alerts = int(alert_times.shape[0])
        ax.text(g[ts_col].max(), i, f"  {n_alerts} alerts",
                va="center", ha="left", fontsize=8, color=colour)

        yticks.append(i)
        ylabels.append(LABELS.get(col, col))

    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels)
    ax.set_ylim(-0.6, len(bio_cols) - 0.4)
    ax.set_xlabel("Time")
    ax.set_title(f"Alert Timeline — Participant {pid_safe}", fontweight="bold")
    _format_time_axis(ax)
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    ax.grid(axis="y", visible=False)

    _add_subtitle(fig, "Each tick = one alert event. Colour matches biomarker.")
    fig.savefig(out_dir / f"{pid_safe}_alert_timeline.png")
    plt.close(fig)


# ===========================================================================
# PLOT 3 — VIOLIN + STRIP DISTRIBUTION
#   Richer than a histogram: shows shape, spread, and individual readings
# ===========================================================================
def plot_violin_distributions(g: pd.DataFrame, pid_safe: str,
                              out_dir: Path) -> None:
    """
    One violin plot per biomarker showing full distribution shape,
    interquartile box, median line, and individual data points as a strip.
    """
    bio_cols = [c for c in ["heart_rate","respiration_rate","temperature","spo2"]
                if c in g.columns]
    if not bio_cols:
        return

    fig, axes = plt.subplots(1, len(bio_cols),
                             figsize=(4 * len(bio_cols), 5),
                             constrained_layout=True)
    if len(bio_cols) == 1:
        axes = [axes]

    fig.suptitle(f"Biomarker Distributions — Participant {pid_safe}",
                 fontsize=12, fontweight="bold")

    for ax, col in zip(axes, bio_cols):
        colour = BIOMARKER_COLOURS.get(col, "#555555")
        data   = g[col].dropna().values
        label  = LABELS.get(col, col)

        if HAS_SEABORN and len(data) > 4:
            # Violin (distribution shape) + inner box + strip (raw points)
            sns.violinplot(y=data, ax=ax, color=colour, alpha=0.35,
                           inner="box", cut=0, linewidth=1.2)
            sns.stripplot(y=data, ax=ax, color=colour, alpha=0.25,
                          size=2.5, jitter=True)
        else:
            ax.boxplot(data, patch_artist=True,
                       boxprops=dict(facecolor=colour, alpha=0.4),
                       medianprops=dict(color="black", lw=1.5))

        # Threshold lines
        rules = ALERT_RULES.get(col, {})
        if "high" in rules and rules["high"] is not None:
            ax.axhline(rules["high"], color=ALERT_COLOUR, lw=1.2,
                       ls="--", label=f"High ({rules['high']})")
        if "low" in rules and rules["low"] is not None:
            ax.axhline(rules["low"],  color=ALERT_COLOUR, lw=1.2,
                       ls=":",  label=f"Low ({rules['low']})")

        lo, hi = AXIS_LIMITS.get(col, (None, None))
        if lo is not None or hi is not None:
            ax.set_ylim(lo, hi)

        ax.set_title(label.split("(")[0].strip(), fontsize=9)
        ax.set_ylabel(label)
        ax.set_xticks([])
        if rules:
            ax.legend(fontsize=7, loc="upper right")

        # Median annotation
        median = np.median(data)
        ax.text(0, median, f" med={median:.1f}",
                va="bottom", ha="left", fontsize=7, color="#333333")

    _add_subtitle(fig, "Violin = distribution shape  |  Box = IQR & median  "
                       "|  Dots = individual readings  |  Dashed = thresholds")
    fig.savefig(out_dir / f"{pid_safe}_violin_distributions.png")
    plt.close(fig)


# ===========================================================================
# PLOT 4 — CORRELATION HEATMAP (styled)
# ===========================================================================
def plot_correlation_heatmap(g: pd.DataFrame, pid_safe: str,
                             out_dir: Path) -> None:
    """
    Diverging colour heatmap of biomarker correlations.
    Values close to +1 (blue) or -1 (red) highlight strong relationships.
    """
    if not HAS_SEABORN:
        return
    bio_cols = [c for c in ["heart_rate","respiration_rate","temperature","spo2"]
                if c in g.columns]
    if len(bio_cols) < 2:
        return

    corr = g[bio_cols].corr()
    labels = [LABELS.get(c, c).replace(" (", "\n(") for c in bio_cols]

    fig, ax = plt.subplots(figsize=(6, 5), constrained_layout=True)
    cmap = sns.diverging_palette(10, 220, as_cmap=True)   # red→white→blue

    sns.heatmap(corr, ax=ax, cmap=cmap, vmin=-1, vmax=1,
                annot=True, fmt=".2f", annot_kws={"size": 10},
                xticklabels=labels, yticklabels=labels,
                linewidths=0.5, linecolor="#DDDDDD",
                square=True, cbar_kws={"shrink": 0.8, "label": "Pearson r"})

    ax.set_title(f"Biomarker Correlations — Participant {pid_safe}",
                 fontweight="bold", pad=14)
    _add_subtitle(fig, "Blue = positive correlation  |  Red = negative  |  "
                       "Values near ±1 = strong relationship")
    fig.savefig(out_dir / f"{pid_safe}_correlation_heatmap.png")
    plt.close(fig)


# ===========================================================================
# PLOT 5 — HOURLY RHYTHM HEATMAP  (group-level)
#   Rows = participants, columns = hour of day, colour = mean biomarker value
#   Reveals circadian patterns across the cohort
# ===========================================================================
def plot_hourly_heatmap(df_n: pd.DataFrame, id_col: str, ts_col: str,
                        out_dir: Path) -> None:
    """
    One figure per biomarker.
    Rows = participants, columns = hour of day (0-23).
    Cell colour = mean value at that hour for that participant.
    Highlights circadian patterns and unusual night-time readings.
    """
    bio_cols = [c for c in ["heart_rate","respiration_rate","temperature","spo2"]
                if c in df_n.columns]
    if not bio_cols:
        return

    df_h = df_n.copy()
    df_h["hour"] = df_h[ts_col].dt.hour

    for col in bio_cols:
        pivot = (df_h.groupby([id_col, "hour"])[col]
                     .mean()
                     .unstack(fill_value=np.nan))

        # Ensure all 24 hours present
        pivot = pivot.reindex(columns=range(24))

        n_parts = pivot.shape[0]
        fig_h   = max(2, n_parts * 0.55 + 1.5)
        fig, ax = plt.subplots(figsize=(14, fig_h), constrained_layout=True)

        colour = BIOMARKER_COLOURS.get(col, "#2196F3")
        cmap   = LinearSegmentedColormap.from_list(
            "bio", ["#FFFFFF", colour], N=256)

        lo, hi = AXIS_LIMITS.get(col, (None, None))
        im = ax.imshow(pivot.values, aspect="auto", cmap=cmap,
                       vmin=lo, vmax=hi, interpolation="nearest")

        # Alert threshold overlay: mark cells outside normal range
        rules = ALERT_RULES.get(col, {})
        alert_hi = rules.get("high")
        alert_lo = rules.get("low")
        for r, pid in enumerate(pivot.index):
            for c_idx in range(24):
                val = pivot.iloc[r, c_idx]
                if pd.isna(val): continue
                flagged = (alert_hi is not None and val > alert_hi) or \
                          (alert_lo is not None and val < alert_lo)
                if flagged:
                    ax.add_patch(plt.Rectangle(
                        (c_idx - 0.5, r - 0.5), 1, 1,
                        fill=False, edgecolor=ALERT_COLOUR, lw=1.5))

        cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
        cbar.set_label(LABELS.get(col, col), fontsize=9)

        ax.set_xticks(range(24))
        ax.set_xticklabels([f"{h:02d}:00" for h in range(24)], rotation=45, ha="right")
        ax.set_yticks(range(n_parts))
        ax.set_yticklabels(pivot.index.tolist())
        ax.set_xlabel("Hour of Day")
        ax.set_ylabel("Participant")
        ax.set_title(f"Hourly Rhythm Heatmap — {LABELS.get(col, col)}",
                     fontweight="bold")

        _add_subtitle(fig, "Colour = mean value for that hour. "
                           "Red border = value outside clinical threshold.")
        fig.savefig(out_dir / f"group_hourly_heatmap_{col}.png")
        plt.close(fig)


# ===========================================================================
# PLOT 6 — GROUP COMPARISON  (mean ± 1 SD horizontal bar chart)
#   One figure per biomarker; one bar per participant
# ===========================================================================
def plot_group_comparison(df_n: pd.DataFrame, id_col: str,
                          out_dir: Path) -> None:
    """
    Horizontal bar chart of mean ± 1 standard deviation per participant.
    Vertical dashed lines mark clinical thresholds.
    Makes individual-vs-cohort comparison immediate.
    """
    bio_cols = [c for c in ["heart_rate","respiration_rate","temperature","spo2"]
                if c in df_n.columns]
    if not bio_cols:
        return

    stats = (df_n.groupby(id_col)[bio_cols]
               .agg(["mean","std"])
               .round(2))

    for col in bio_cols:
        try:
            means = stats[(col, "mean")]
            stds  = stats[(col, "std")].fillna(0)
        except KeyError:
            continue

        colour = BIOMARKER_COLOURS.get(col, "#555555")
        lo, hi = AXIS_LIMITS.get(col, (None, None))
        rules  = ALERT_RULES.get(col, {})

        n = len(means)
        fig, ax = plt.subplots(figsize=(9, max(3, n * 0.55 + 1.5)),
                               constrained_layout=True)

        y_pos = range(n)
        bars = ax.barh(list(y_pos), means.values,
                       xerr=stds.values, color=colour, alpha=0.72,
                       error_kw=dict(ecolor="#555555", capsize=4, lw=1.2),
                       height=0.6, zorder=3)

        # Colour bars that are outside threshold red
        alert_hi = rules.get("high")
        alert_lo = rules.get("low")
        for bar, mean_val in zip(bars, means.values):
            if (alert_hi is not None and mean_val > alert_hi) or \
               (alert_lo is not None and mean_val < alert_lo):
                bar.set_facecolor(ALERT_COLOUR)
                bar.set_alpha(0.8)

        # Threshold lines
        if alert_hi is not None:
            ax.axvline(alert_hi, color=ALERT_COLOUR, lw=1.2, ls="--",
                       label=f"High threshold ({alert_hi})")
        if alert_lo is not None:
            ax.axvline(alert_lo, color=ALERT_COLOUR, lw=1.2, ls=":",
                       label=f"Low threshold ({alert_lo})")

        if lo is not None: ax.set_xlim(left=lo)
        if hi is not None: ax.set_xlim(right=hi)

        ax.set_yticks(list(y_pos))
        ax.set_yticklabels(means.index.tolist())
        ax.set_xlabel(LABELS.get(col, col))
        ax.set_ylabel("Participant")
        ax.set_title(f"Group Comparison — {LABELS.get(col, col)}",
                     fontweight="bold")
        ax.invert_yaxis()   # top participant at top
        if rules:
            ax.legend(fontsize=8)

        # Value labels on bars
        for bar, mean_val, std_val in zip(bars, means.values, stds.values):
            ax.text(bar.get_width() + std_val + 0.3, bar.get_y() + bar.get_height()/2,
                    f"{mean_val:.1f}", va="center", ha="left", fontsize=7.5)

        _add_subtitle(fig, "Bar = mean  |  Whisker = ±1 SD  |  "
                           "Red bar = mean outside clinical threshold")
        fig.savefig(out_dir / f"group_comparison_{col}.png")
        plt.close(fig)


# ===========================================================================
# PLOT 7 — ALERT SUMMARY BAR CHART  (group-level)
# ===========================================================================
def plot_alert_summary(summary_df: pd.DataFrame, out_dir: Path) -> None:
    """
    Vertical bar chart: alert count per participant.
    Coloured by alert burden (green→amber→red scale).
    """
    if summary_df.empty or "alerts" not in summary_df.columns:
        return

    df = summary_df.sort_values("alerts", ascending=False).copy()
    n  = len(df)

    fig, ax = plt.subplots(figsize=(max(7, n * 0.9), 5),
                           constrained_layout=True)

    max_alerts = df["alerts"].max() or 1
    colours = [
        plt.cm.RdYlGn_r(v / max_alerts)   # green=low, red=high
        for v in df["alerts"]
    ]

    bars = ax.bar(df["participant_id"].astype(str), df["alerts"],
                  color=colours, width=0.6, zorder=3)

    # Value labels above bars
    for bar, val in zip(bars, df["alerts"]):
        if val > 0:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.4,
                    str(int(val)), ha="center", va="bottom",
                    fontsize=9, fontweight="bold")

    ax.set_xlabel("Participant")
    ax.set_ylabel("Total Alert Events")
    ax.set_title("Alert Burden by Participant", fontweight="bold")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))

    _add_subtitle(fig, "Green = low alert burden  |  Red = high burden  |  "
                       "Each event = one 1-minute interval outside threshold.")
    fig.savefig(out_dir / "group_alert_summary.png")
    plt.close(fig)


# ===========================================================================
# PLOT 8 — ZOOMED TIME-SERIES  (single biomarker, detailed window)
# ===========================================================================
def plot_zoom_window(g: pd.DataFrame, pid_safe: str, ts_col: str,
                     out_dir: Path) -> None:
    """High-resolution look at the configured zoom window."""
    if not (ZOOM_START and ZOOM_END):
        return
    zs   = pd.to_datetime(ZOOM_START)
    ze   = pd.to_datetime(ZOOM_END)
    zoom = g[(g[ts_col] >= zs) & (g[ts_col] <= ze)]
    if zoom.empty:
        return

    bio_cols = [c for c in ["heart_rate","respiration_rate","temperature","spo2"]
                if c in zoom.columns]
    if not bio_cols:
        return

    n = len(bio_cols)
    fig, axes = plt.subplots(n, 1, figsize=(14, 2.8 * n), sharex=True,
                             constrained_layout=True)
    if n == 1:
        axes = [axes]

    fig.suptitle(f"Zoom Window — Participant {pid_safe}\n"
                 f"{ZOOM_START}  →  {ZOOM_END}",
                 fontsize=11, fontweight="bold")

    for ax, col in zip(axes, bio_cols):
        colour = BIOMARKER_COLOURS.get(col, "#333333")
        lo, hi = AXIS_LIMITS.get(col, (None, None))

        ax.plot(zoom[ts_col], zoom[col], color=colour, lw=1.8, zorder=3)
        ax.fill_between(zoom[ts_col], zoom[col],
                        alpha=0.12, color=colour)  # area fill for clarity

        y_lo = lo if lo is not None else zoom[col].min() * 0.95
        y_hi = hi if hi is not None else zoom[col].max() * 1.05
        _add_threshold_bands(ax, col, (y_lo, y_hi))

        if lo is not None or hi is not None:
            ax.set_ylim(lo, hi)

        ax.set_ylabel(LABELS.get(col, col), labelpad=4)

    _format_time_axis(axes[-1])
    axes[-1].set_xlabel("Time")
    _add_subtitle(fig, "Area fill for visual emphasis. "
                       "Dashed red = clinical thresholds.")
    fig.savefig(out_dir / f"{pid_safe}_zoom_window.png")
    plt.close(fig)


# ===========================================================================
# MAIN
# ===========================================================================
def main() -> None:
    apply_theme()
    ensure_dir(OUT_DIR)

    print_headers(CSV_PATH)
    id_col, ts_col = detect_id_timestamp(CSV_PATH, ID_COL, TS_COL)

    df = pd.read_csv(CSV_PATH, low_memory=False)
    df[id_col] = df[id_col].astype(str).map(str.strip)
    df = map_aliases(df, ALIAS_MAP)
    df = map_aliases(df, ACCEL_ALIASES)
    df, ts_mode = parse_timestamp_with_detection(df, ts_col)
    df = df.dropna(subset=[id_col, ts_col])

    biomarker_cols = [c for c in ["heart_rate","respiration_rate",
                                   "temperature","spo2"] if c in df.columns]
    accel_cols     = [c for c in ["ax","ay","az"] if c in df.columns]
    df = coerce_numeric(df, biomarker_cols + accel_cols)
    df = drop_duplicates_and_merge(df, id_col, ts_col)

    rule     = RESAMPLE_RULE.strip() if RESAMPLE_RULE.strip() else None
    df_clean = resample_and_interpolate(df, id_col, ts_col, rule)
    df_n     = first_n_people(df_clean, id_col, N_PEOPLE)

    if all(c in df_n.columns for c in ["ax","ay","az"]):
        df_n["accel_magnitude"] = np.sqrt(
            df_n["ax"]**2 + df_n["ay"]**2 + df_n["az"]**2)

    df_n = apply_alerts(df_n)
    df_n.to_csv(OUT_DIR / "health_data_cleaned_first_10.csv", index=False)

    (OUT_DIR / "run_metadata.txt").write_text(
        f"Timestamp column : {ts_col}\n"
        f"Timestamp mode   : {ts_mode}\n"
        f"Resample rule    : {rule}\n"
        f"Participants     : {N_PEOPLE}\n"
        f"Biomarkers found : {biomarker_cols}\n"
        f"Accel found      : {accel_cols}\n"
        f"Seaborn          : {HAS_SEABORN}\n",
        encoding="utf-8")

    # ── Per-participant plots ──────────────────────────────────────────────
    summary_rows = []
    for pid, g in df_n.groupby(id_col):
        pid_safe = sanitize_filename(pid)
        pid_dir  = OUT_DIR / f"participant_{pid_safe}"
        ensure_dir(pid_dir)
        print(f"  Plotting participant: {pid_safe}")

        g.to_csv(pid_dir / f"{pid_safe}_cleaned.csv", index=False)
        g[g["alert"] == 1].to_csv(pid_dir / f"{pid_safe}_alerts.csv", index=False)
        if biomarker_cols:
            g[biomarker_cols].describe().T.to_csv(
                pid_dir / f"{pid_safe}_biomarker_stats.csv")

        if MAKE_PLOTS:
            plot_dashboard(g, pid_safe, ts_col, pid_dir)
            plot_alert_timeline(g, pid_safe, ts_col, pid_dir)
            plot_zoom_window(g, pid_safe, ts_col, pid_dir)

        if MAKE_STATS_PLOTS:
            plot_violin_distributions(g, pid_safe, pid_dir)
            plot_correlation_heatmap(g, pid_safe, pid_dir)

        summary_rows.append({
            "participant_id":   str(pid),
            "participant_safe": pid_safe,
            "rows":             int(len(g)),
            "alerts":           int((g["alert"] == 1).sum()),
        })

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(OUT_DIR / "summary_first_10.csv", index=False)

    # ── Group-level plots ─────────────────────────────────────────────────
    print("  Plotting group-level charts...")
    plot_group_comparison(df_n, id_col, OUT_DIR)
    plot_hourly_heatmap(df_n, id_col, ts_col, OUT_DIR)
    plot_alert_summary(summary_df, OUT_DIR)

    print("\n✓  DONE")
    print(f"   Outputs → {OUT_DIR.resolve()}")
    print(f"   Timestamp mode : {ts_mode}")
    print(f"\nOutput files per participant (in participant_<id>/ sub-folders):")
    print("   *_dashboard.png          — 2×2 multi-biomarker overview with alert bands")
    print("   *_alert_timeline.png     — swimlane event plot of alert moments")
    print("   *_zoom_window.png        — detailed view of configured time window")
    print("   *_violin_distributions.png — distribution shape per biomarker")
    print("   *_correlation_heatmap.png  — biomarker correlation matrix")
    print("\nGroup-level output files (in top-level output folder):")
    print("   group_comparison_<biomarker>.png  — mean±SD bar chart per participant")
    print("   group_hourly_heatmap_<biomarker>.png — circadian rhythm heatmap")
    print("   group_alert_summary.png            — total alert burden per participant")


if __name__ == "__main__":
    main()
