from __future__ import annotations

import io
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.backends.backend_pdf import PdfPages


APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / "data"
FREQUENCY_COLUMN = "Freq [MHz]"
POINTS_PER_SWEEP = 1601
PHI = "\N{GREEK SMALL LETTER PHI}"

FILE_LABELS = {
    "aa.csv": "Wed H+H-",
    "bb.csv": "Wed H+V+",
    "cc.csv": "Wed H+V-",
    "dd.csv": "Wed V+V-",
    "ee.csv": "Wed V+H-",
    "ff.csv": "Wed H-V-",
    "1.csv": "Thu H+H-",
    "2.csv": "Thu H+V+",
    "3.csv": "Thu H+V-",
    "4.csv": "Thu V+V-",
    "5.csv": "Thu V+H-",
    "6.csv": "Thu H-V-",
}

GRAPH_CONFIGS = [
    ("Reflection amplitude", "R dB", "Amplitude (dB)"),
    ("Transmission amplitude", "T dB", "Amplitude (dB)"),
    ("Reflection phase", f"R {PHI}", "Phase (degrees)"),
    ("Transmission phase", f"T {PHI}", "Phase (degrees)"),
]


def dataset_label(filename: str) -> str:
    key = Path(filename).name.casefold()
    return FILE_LABELS.get(key, f"Uploaded {Path(filename).stem}")


def read_vna_csv(contents: bytes, filename: str, label: str) -> pd.DataFrame:
    raw = pd.read_csv(
        io.BytesIO(contents),
        header=None,
        names=[FREQUENCY_COLUMN, "Response", "Response Imaginary"],
    )
    block_starts = raw.index[
        raw[FREQUENCY_COLUMN].astype("string").str.strip().eq("BEGIN")
    ].tolist()
    channel_columns = [
        f"{label} R dB",
        f"{label} T dB",
        f"{label} R {PHI}",
        f"{label} T {PHI}",
    ]
    if len(block_starts) != len(channel_columns):
        raise ValueError(
            f"{filename} must contain four measurement sweeps; "
            f"found {len(block_starts)}."
        )

    raw[FREQUENCY_COLUMN] = (
        pd.to_numeric(raw[FREQUENCY_COLUMN], errors="coerce") / 1e6
    )
    raw["Response"] = pd.to_numeric(raw["Response"], errors="coerce")
    raw["Response Imaginary"] = pd.to_numeric(
        raw["Response Imaginary"], errors="coerce"
    )

    for block_index, column in enumerate(channel_columns):
        start = block_starts[block_index] + 1
        end = (
            block_starts[block_index + 1]
            if block_index + 1 < len(block_starts)
            else len(raw)
        )
        sweep = raw.iloc[start:end].dropna(subset=[FREQUENCY_COLUMN])
        if len(sweep) != POINTS_PER_SWEEP:
            raise ValueError(
                f"{filename} sweep {block_index + 1} has {len(sweep)} points; "
                f"expected {POINTS_PER_SWEEP}."
            )
        response = sweep["Response"]
        if block_index == 3 and sweep["Response Imaginary"].notna().any():
            response = np.degrees(
                np.arctan2(
                    sweep["Response Imaginary"],
                    sweep["Response"],
                )
            )
        raw[column] = np.nan
        raw.loc[sweep.index, column] = response

    missing_channels = [
        column for column in channel_columns if raw[column].notna().sum() == 0
    ]
    if missing_channels:
        raise ValueError(
            f"{filename} is missing one or more expected measurement sweeps."
        )

    result = (
        raw.dropna(subset=[FREQUENCY_COLUMN])
        .groupby(FREQUENCY_COLUMN, as_index=False)[channel_columns]
        .first()
    )
    if result.empty:
        raise ValueError(f"{filename} contains no numeric frequency data.")
    return result


def merge_datasets(datasets: list[pd.DataFrame]) -> pd.DataFrame:
    merged = datasets[0].copy()
    for dataset in datasets[1:]:
        merged = merged.merge(
            dataset,
            on=FREQUENCY_COLUMN,
            how="outer",
            validate="one_to_one",
        )
    return merged.sort_values(FREQUENCY_COLUMN).reset_index(drop=True)


def make_plot(
    data: pd.DataFrame,
    series: list[tuple[str, str]],
    title: str,
    ylabel: str,
    frequency_range: tuple[float, float],
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 5.5))
    palette = plt.get_cmap("tab20")
    plotted_any = False

    for index, (label, column) in enumerate(series):
        points = data.loc[
            data[FREQUENCY_COLUMN].between(*frequency_range),
            [FREQUENCY_COLUMN, column],
        ].dropna(subset=[FREQUENCY_COLUMN, column])
        if points.empty:
            continue
        ax.plot(
            points[FREQUENCY_COLUMN],
            points[column],
            label=label,
            color=palette(index % 20),
            linewidth=1.2,
        )
        plotted_any = True

    first_mode = max(1, int(np.ceil(frequency_range[0] / 175)))
    last_mode = int(np.floor(frequency_range[1] / 175))
    for mode_index, harmonic in enumerate(range(first_mode, last_mode + 1)):
        ax.axvline(
            175 * harmonic,
            label="LIPAc mode" if mode_index == 0 else "_nolegend_",
            color="lightgray",
            linewidth=0.7,
            linestyle="--",
            zorder=0,
        )

    ax.set_title(title)
    ax.set_xlabel("Frequency (MHz)")
    ax.set_ylabel(ylabel)
    ax.set_xlim(frequency_range)
    ax.grid(True, color="#e5e5e5", linewidth=0.6)
    if plotted_any or first_mode <= last_mode:
        ax.legend(loc="best", fontsize=8, ncol=2)
    else:
        ax.text(
            0.5,
            0.5,
            "No data in the selected frequency range.",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
    fig.tight_layout()
    return fig


st.set_page_config(page_title="VNA Data Explorer", layout="wide")
st.title("VNA Data Explorer")
st.caption(
    "Select datasets and graph types to explore the VNA measurements. "
    "Frequency matches are exact; no interpolation is applied."
)

with st.sidebar:
    st.header("Data")
    uploaded_files = st.file_uploader(
        "Add VNA CSV files",
        type=["csv"],
        accept_multiple_files=True,
        help="Files named 1.csv–6.csv are labeled as Thursday measurements.",
    )

sources: dict[str, tuple[str, bytes]] = {}
for path in sorted(DATA_DIR.glob("*.csv")):
    label = dataset_label(path.name)
    sources[label] = (path.name, path.read_bytes())

for uploaded_file in uploaded_files or []:
    label = dataset_label(uploaded_file.name)
    if label in sources:
        st.sidebar.info(
            f"Uploaded {uploaded_file.name} replaces the bundled data for {label}."
        )
    sources[label] = (uploaded_file.name, uploaded_file.getvalue())

if not sources:
    st.error("No CSV files found. Add CSV files to the data folder or upload them.")
    st.stop()

datasets: dict[str, pd.DataFrame] = {}
for label, (filename, contents) in sources.items():
    try:
        datasets[label] = read_vna_csv(contents, filename, label)
    except (OSError, UnicodeDecodeError, pd.errors.ParserError, ValueError) as exc:
        st.error(f"Could not load {filename}: {exc}")
        st.stop()

dataset_labels = list(datasets)
default_datasets = [
    label
    for label in dataset_labels
    if Path(sources[label][0]).stem.casefold() != "ff_sm"
]
if not default_datasets:
    default_datasets = dataset_labels

with st.sidebar:
    selected_datasets = st.multiselect(
        "Datasets / electrode pairs",
        options=dataset_labels,
        default=default_datasets,
    )

    st.header("Graphs")
    graph_columns = st.columns(2)
    selected_graphs = [
        config
        for index, config in enumerate(GRAPH_CONFIGS)
        if graph_columns[index % 2].checkbox(
            config[0],
            value=True,
            key=f"show_{index}",
        )
    ]

if not selected_datasets:
    st.info("Select at least one dataset to display graphs.")
    st.stop()

merged = merge_datasets([datasets[label] for label in selected_datasets])
frequency_min = float(merged[FREQUENCY_COLUMN].min())
frequency_max = float(merged[FREQUENCY_COLUMN].max())
default_frequency_max = min(frequency_max, max(frequency_min, 1000.0))

with st.sidebar:
    frequency_range = st.slider(
        "Frequency range (MHz)",
        min_value=frequency_min,
        max_value=frequency_max,
        value=(frequency_min, default_frequency_max),
        step=1.0,
    )

st.caption(
    f"{len(merged):,} exact frequency values across "
    f"{len(selected_datasets)} selected dataset(s)."
)

if not selected_graphs:
    st.info("Select at least one graph type.")
    st.stop()

plot_series: dict[str, list[tuple[str, str]]] = {}
for title, suffix, ylabel in GRAPH_CONFIGS:
    plot_series[title] = [
        (label, f"{label} {suffix}")
        for label in selected_datasets
        if f"{label} {suffix}" in merged.columns
    ]

for title, suffix, ylabel in selected_graphs:
    series = plot_series[title]
    fig = make_plot(merged, series, title, ylabel, frequency_range)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

pdf_buffer = io.BytesIO()
with PdfPages(pdf_buffer) as pdf:
    for title, suffix, ylabel in selected_graphs:
        fig = make_plot(
            merged,
            plot_series[title],
            title,
            ylabel,
            frequency_range,
        )
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

st.download_button(
    "Download selected graphs as PDF",
    data=pdf_buffer.getvalue(),
    file_name="VNA_selected_graphs.pdf",
    mime="application/pdf",
)
