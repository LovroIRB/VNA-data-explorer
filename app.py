from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import re
from uuid import uuid4
from zipfile import BadZipFile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import is_color_like, to_hex


APP_DIR = Path(__file__).resolve().parent
DATASETS_DIR = APP_DIR / "datasets"
XLSX_DIR = APP_DIR / "xlsx"
PDF_DIR = APP_DIR / "pdf"
COLOR_PALETTE_PATH = APP_DIR / "settings" / "color_palette.json"
PROFILE_DIR = APP_DIR / "settings" / "profiles"
FREQUENCY_COLUMN = "Freq [MHz]"
MAX_POINTS_PER_SWEEP = 2048
MAX_RECENT_COLORS = 12
# Exponential dB mapping calibrated so the slider midpoint is -10 dB.
DB_SLIDER_LOG_RATE = 2 * np.log(9)
PHI = "\N{GREEK SMALL LETTER PHI}"

FILE_LABELS = {
    "aa.csv": "Wed H+H-",
    "bb.csv": "Wed H+V+",
    "cc.csv": "Wed H+V-",
    "dd.csv": "Wed V+V-",
    "ee.csv": "Wed V+H-",
    "ff.csv": "Wed H-V-",
    "ff_sm.csv": "Wed V-H-",
    "1.csv": "Thu H+H-",
    "2.csv": "Thu H+V+",
    "3.csv": "Thu H+V-",
    "4.csv": "Thu V+V-",
    "5.csv": "Thu V+H-",
    "6.csv": "Thu H-V-",
}
DATASET_GROUPS = ("Wed", "Thu", "Workshop", "RF area")
ELECTRODE_CHOICES = ("H+", "H-", "V+", "V-")
ELECTRODE_TOKEN_PATTERN = r"H\+|H-|V\+|V-"
DATASET_LABEL_PATTERN = re.compile(
    rf"^(?P<dataset>.+)\s+"
    rf"(?P<s1>{ELECTRODE_TOKEN_PATTERN})"
    rf"(?P<s2>{ELECTRODE_TOKEN_PATTERN})$"
)
DATASET_FILE_PATTERN = re.compile(
    rf"^(?P<s1>{ELECTRODE_TOKEN_PATTERN})"
    rf"(?P<s2>{ELECTRODE_TOKEN_PATTERN})\.csv$",
    flags=re.IGNORECASE,
)

GRAPH_CONFIGS = [
    ("Reflection amplitude", "R dB", "Amplitude (dB)"),
    ("Transmission amplitude", "T dB", "Amplitude (dB)"),
    ("Reflection phase", f"R {PHI}", "Phase (degrees)"),
    ("Transmission phase", f"T {PHI}", "Phase (degrees)"),
]
GRAPH_Y_LIMITS = {
    "Reflection amplitude": (-100.0, 0.0),
    "Transmission amplitude": (-100.0, 0.0),
    "Reflection phase": (-180.0, 180.0),
    "Transmission phase": (-180.0, 180.0),
}
LINE_STYLE_OPTIONS = {
    "Solid": "-",
    "Dashed": "--",
    "Dotted": ":",
    "Dash-dot": "-.",
}


def dataset_label(filename: str) -> str:
    key = Path(filename).name.casefold()
    return FILE_LABELS.get(key, f"Uploaded {Path(filename).stem}")


def parse_dataset_label(label: str) -> tuple[str, str, str] | None:
    match = DATASET_LABEL_PATTERN.fullmatch(label.strip())
    if match is None:
        return None
    dataset = match.group("dataset").strip()
    if not dataset:
        return None
    return dataset, match.group("s1"), match.group("s2")


def dataset_group_widget_key(group: str) -> str:
    return dataset_widget_key("dataset_group", group)


def electrode_widget_key(component: str, electrode: str) -> str:
    return dataset_widget_key(f"{component}_electrode", electrode)


def other_dataset_widget_key(label: str) -> str:
    return dataset_widget_key("other_dataset", label)


def selected_dataset_labels(
    labels: list[str],
    selected_groups: set[str],
    selected_s1: set[str],
    selected_s2: set[str],
    selected_other_datasets: set[str],
) -> list[str]:
    selected: list[str] = []
    for label in labels:
        parsed = parse_dataset_label(label)
        if parsed is None:
            if label in selected_other_datasets:
                selected.append(label)
        elif (
            parsed[0] in selected_groups
            and parsed[1] in selected_s1
            and parsed[2] in selected_s2
        ):
            selected.append(label)
    return selected


def shared_dataset_label(path: Path) -> str | None:
    try:
        relative_path = path.relative_to(DATASETS_DIR)
    except ValueError:
        return None
    if len(relative_path.parts) != 2:
        return None

    match = DATASET_FILE_PATTERN.fullmatch(relative_path.name)
    if match is None:
        return None
    dataset = relative_path.parent.name.strip()
    if not dataset:
        return None
    label = (
        f"{dataset} "
        f"{match.group('s1').upper()}{match.group('s2').upper()}"
    )
    return label if parse_dataset_label(label) is not None else None


def dataset_widget_key(prefix: str, label: str) -> str:
    digest = hashlib.sha256(label.encode("utf-8")).hexdigest()
    return f"{prefix}_{digest}"


def load_color_palette() -> list[str]:
    try:
        raw_colors = json.loads(COLOR_PALETTE_PATH.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"Could not load saved colors from {COLOR_PALETTE_PATH}: {exc}"
        ) from exc

    if isinstance(raw_colors, list):
        colors = raw_colors
        is_legacy_palette = True
    elif (
        isinstance(raw_colors, dict)
        and raw_colors.get("version") == 1
        and isinstance(raw_colors.get("colors"), list)
    ):
        colors = raw_colors["colors"]
        is_legacy_palette = False
    else:
        raise ValueError(
            f"Saved color palette at {COLOR_PALETTE_PATH} has an unsupported format."
        )

    if not all(
        isinstance(color, str) and is_color_like(color) for color in colors
    ):
        raise ValueError(
            f"Saved color palette at {COLOR_PALETTE_PATH} contains invalid colors."
        )
    unique_colors = list(dict.fromkeys(to_hex(color) for color in colors))
    if is_legacy_palette:
        unique_colors.reverse()
    return unique_colors[:MAX_RECENT_COLORS]


def save_color_palette(colors: list[str]) -> None:
    COLOR_PALETTE_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = COLOR_PALETTE_PATH.with_suffix(".tmp")
    temporary_path.write_text(
        json.dumps({"version": 1, "colors": colors}, indent=2),
        encoding="utf-8",
    )
    temporary_path.replace(COLOR_PALETTE_PATH)


def remember_selected_color(color_key: str) -> None:
    remember_color(st.session_state[color_key])


def remember_color(value: str) -> None:
    color = to_hex(value)
    colors = list(st.session_state["saved_colors"])
    if not colors or colors[0] != color:
        colors = [color, *(saved for saved in colors if saved != color)]
        colors = colors[:MAX_RECENT_COLORS]
        save_color_palette(colors)
        st.session_state["saved_colors"] = colors


def apply_recent_color(color_key: str, color: str) -> None:
    st.session_state[color_key] = color
    remember_color(color)


def render_color_picker(color_key: str, identity: str) -> str:
    control_key = dataset_widget_key("color_control", identity)
    colors = st.session_state["saved_colors"]
    current_color = to_hex(st.session_state[color_key])
    style_rules = [
        f"""
        .st-key-{control_key} button[data-testid="stPopoverButton"] {{
            display: flex;
            align-items: center;
            justify-content: center;
            width: 1.5rem;
            min-width: 1.5rem;
            height: 1.5rem;
            min-height: 1.5rem;
            padding: 0;
            color: transparent;
            background: {current_color};
            border: 1px solid {current_color};
            border-radius: 0.2rem;
            transform: translateY(-0.55rem);
        }}
        .st-key-{control_key} > div[data-testid="stVerticalBlock"] {{
            gap: 0 !important;
        }}
        .st-key-{control_key} button[data-testid="stPopoverButton"] p,
        .st-key-{control_key} button[data-testid="stPopoverButton"] svg {{
            font-size: 0;
            margin: 0;
        }}
        """
    ]

    for index, color in enumerate(colors):
        swatch_key = dataset_widget_key(
            "recent_swatch",
            f"{identity}:{index}:{color}",
        )
        style_rules.append(
            f"""
            .st-key-{swatch_key} button {{
                width: 2rem !important;
                min-width: 2rem !important;
                height: 2rem !important;
                min-height: 2rem !important;
                padding: 0 !important;
                color: transparent !important;
                background: {color};
                border: 1px solid {color};
                border-radius: 0.2rem;
            }}
            .st-key-{swatch_key} button p {{
                color: transparent !important;
                margin: 0;
            }}
            .st-key-{swatch_key} button:hover {{
                filter: brightness(0.9);
            }}
            """
        )

    with st.container(key=control_key):
        st.markdown(
            f"<style>{''.join(style_rules)}</style>",
            unsafe_allow_html=True,
        )
        with st.popover("Color"):
            color = st.color_picker(
                "Custom color",
                key=color_key,
                on_change=remember_selected_color,
                args=(color_key,),
            )
            st.caption("Recent colors")
            if colors:
                swatch_columns = st.columns(6, gap="small")
                for index, recent_color in enumerate(colors):
                    swatch_key = dataset_widget_key(
                        "recent_swatch",
                        f"{identity}:{index}:{recent_color}",
                    )
                    with swatch_columns[index % len(swatch_columns)]:
                        with st.container(key=swatch_key):
                            st.button(
                                "■",
                                key=f"apply_{swatch_key}",
                                help="Use this recent color",
                                on_click=apply_recent_color,
                                args=(color_key, recent_color),
                            )
            else:
                st.caption("Colors you choose will appear here.")
    return color


def saved_profile_names() -> list[str]:
    PROFILE_DIR.mkdir(parents=True, exist_ok=True)
    return sorted(path.stem for path in PROFILE_DIR.glob("*.json"))


def profile_path(name: str) -> Path:
    return PROFILE_DIR / f"{name}.json"


def save_profile(name: str, profile: dict[str, object]) -> None:
    PROFILE_DIR.mkdir(parents=True, exist_ok=True)
    target_path = profile_path(name)
    temporary_path = target_path.with_suffix(".tmp")
    temporary_path.write_text(
        json.dumps(profile, indent=2),
        encoding="utf-8",
    )
    temporary_path.replace(target_path)


def validate_profile(
    profile: object,
    available_datasets: list[str],
) -> tuple[
    list[str],
    dict[str, dict[str, object]],
    dict[str, object],
    tuple[float, float],
    dict[str, dict[str, object]],
]:
    if not isinstance(profile, dict) or profile.get("version") != 1:
        raise ValueError("This profile is invalid or uses an unsupported version.")

    profile_datasets = profile.get("datasets")
    if not isinstance(profile_datasets, list) or not all(
        isinstance(label, str) for label in profile_datasets
    ):
        raise ValueError("The profile must contain a list of dataset labels.")
    selected_datasets = [
        label for label in profile_datasets if label in available_datasets
    ]
    if not selected_datasets:
        raise ValueError(
            "The profile does not select any currently available datasets."
        )

    raw_styles = profile.get("line_styles")
    if not isinstance(raw_styles, dict):
        raise ValueError("The profile must contain dataset line settings.")
    styles: dict[str, dict[str, object]] = {}
    for label, style in raw_styles.items():
        if label not in available_datasets:
            continue
        styles[label] = validate_line_style(style, f"line settings for {label}")

    lipac_style = validate_line_style(
        profile.get("lipac_style"),
        "LIPAc line settings",
    )
    raw_range = profile.get("frequency_range")
    if (
        not isinstance(raw_range, list)
        or len(raw_range) != 2
        or any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not np.isfinite(value)
            for value in raw_range
        )
        or raw_range[0] >= raw_range[1]
    ):
        raise ValueError(
            "The profile frequency range must contain two increasing numbers."
        )

    raw_graph_settings = profile.get("graph_settings", {})
    if not isinstance(raw_graph_settings, dict):
        raise ValueError("The profile graph settings are invalid.")
    graph_settings: dict[str, dict[str, object]] = {}
    graph_titles = {config[0] for config in GRAPH_CONFIGS}
    for title, settings in raw_graph_settings.items():
        if not isinstance(title, str) or title not in graph_titles:
            continue
        if not isinstance(settings, dict):
            raise ValueError(f"The profile has invalid graph settings for {title}.")
        visible = settings.get("visible")
        auto_scale = settings.get("auto_scale")
        y_range = settings.get("y_range")
        if not isinstance(visible, bool) or not isinstance(auto_scale, bool):
            raise ValueError(f"The profile has invalid graph settings for {title}.")
        if (
            not isinstance(y_range, list)
            or len(y_range) != 2
            or any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not np.isfinite(value)
                for value in y_range
            )
            or y_range[0] >= y_range[1]
        ):
            raise ValueError(f"The profile has an invalid y-range for {title}.")
        graph_settings[title] = {
            "visible": visible,
            "auto_scale": auto_scale,
            "y_range": (float(y_range[0]), float(y_range[1])),
        }

    return (
        selected_datasets,
        styles,
        lipac_style,
        (float(raw_range[0]), float(raw_range[1])),
        graph_settings,
    )


def validate_line_style(style: object, description: str) -> dict[str, object]:
    if not isinstance(style, dict):
        raise ValueError(f"The profile has invalid {description}.")
    color = style.get("color")
    line_type = style.get("line_type")
    width = style.get("width")
    if not isinstance(color, str) or not is_color_like(color):
        raise ValueError(f"The profile has an invalid color in {description}.")
    if not isinstance(line_type, str) or line_type not in LINE_STYLE_OPTIONS:
        raise ValueError(f"The profile has an invalid line type in {description}.")
    if (
        isinstance(width, bool)
        or not isinstance(width, (int, float))
        or not np.isfinite(width)
        or not 0.2 <= width <= 5.0
    ):
        raise ValueError(f"The profile has an invalid line width in {description}.")
    return {
        "color": to_hex(color),
        "line_type": line_type,
        "width": float(width),
    }


def profile_line_style(
    label: str,
    dataset_index: int,
) -> dict[str, object]:
    color_key = dataset_widget_key("line_color", label)
    style_key = dataset_widget_key("line_style", label)
    width_key = dataset_widget_key("line_width", label)
    line_type = st.session_state.get(style_key, "Solid")
    if line_type not in LINE_STYLE_OPTIONS:
        line_type = "Solid"
    color = st.session_state.get(
        color_key,
        to_hex(plt.get_cmap("tab20")(dataset_index % 20)),
    )
    if not is_color_like(color):
        color = to_hex(plt.get_cmap("tab20")(dataset_index % 20))
    return {
        "color": to_hex(color),
        "line_type": line_type,
        "width": float(st.session_state.get(width_key, 1.2)),
    }


def clamp_frequency_range(
    frequency_range: tuple[float, float],
    minimum: float,
    maximum: float,
) -> tuple[float, float]:
    lower = max(minimum, min(maximum, frequency_range[0]))
    upper = max(minimum, min(maximum, frequency_range[1]))
    if lower >= upper:
        return minimum, maximum
    return lower, upper


def suggested_y_range(
    data: pd.DataFrame,
    series: list[tuple[str, str]],
) -> tuple[float, float]:
    columns = [column for _, column in series if column in data]
    if not columns:
        return -1.0, 1.0
    values = data[columns].to_numpy(dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return -1.0, 1.0

    minimum = float(values.min())
    maximum = float(values.max())
    padding = max(
        (maximum - minimum) * 0.05,
        abs(minimum) * 0.01,
        abs(maximum) * 0.01,
        0.1,
    )
    return minimum - padding, maximum + padding


def clamp_y_range(
    y_range: object,
    bounds: tuple[float, float],
) -> tuple[float, float]:
    if (
        not isinstance(y_range, (tuple, list))
        or len(y_range) != 2
        or any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not np.isfinite(value)
            for value in y_range
        )
    ):
        return bounds

    lower = max(bounds[0], min(bounds[1], float(y_range[0])))
    upper = max(bounds[0], min(bounds[1], float(y_range[1])))
    if lower >= upper:
        return bounds
    return lower, upper


def y_range_to_slider_values(
    title: str,
    y_range: tuple[float, float],
) -> tuple[float, float]:
    minimum, maximum = GRAPH_Y_LIMITS[title]
    span = maximum - minimum

    def value_to_position(value: float) -> float:
        fraction = (maximum - value) / span
        if "amplitude" in title.casefold():
            fraction = np.log1p(
                fraction * np.expm1(DB_SLIDER_LOG_RATE)
            ) / DB_SLIDER_LOG_RATE
        return fraction * span

    return value_to_position(y_range[1]), value_to_position(y_range[0])


def slider_values_to_y_range(
    title: str,
    slider_values: tuple[float, float],
) -> tuple[float, float]:
    minimum, maximum = GRAPH_Y_LIMITS[title]
    span = maximum - minimum

    def position_to_value(position: float) -> float:
        fraction = position / span
        if "amplitude" in title.casefold():
            fraction = (
                np.expm1(fraction * DB_SLIDER_LOG_RATE)
                / np.expm1(DB_SLIDER_LOG_RATE)
            )
        return maximum - fraction * span

    return position_to_value(slider_values[1]), position_to_value(
        slider_values[0]
    )


def build_export_dataframe(
    data: pd.DataFrame,
    plot_series: dict[str, list[tuple[str, str]]],
    selected_graphs: list[tuple[str, str, str]],
    frequency_range: tuple[float, float],
) -> pd.DataFrame:
    visible_rows = data[FREQUENCY_COLUMN].between(*frequency_range)
    visible_data = data.loc[visible_rows].sort_values(FREQUENCY_COLUMN)
    export = pd.DataFrame(
        {
            "Frequency [MHz]": visible_data[FREQUENCY_COLUMN].to_numpy()
        }
    )
    for title, _, _ in selected_graphs:
        for label, column in plot_series[title]:
            export[f"{label} {title}"] = visible_data[column].to_numpy()
    return export


def xlsx_export_bytes(data: pd.DataFrame) -> bytes:
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        data.to_excel(writer, index=False, sheet_name="VNA data")
    return output.getvalue()


def next_numbered_export_path(
    directory: Path,
    stem: str,
    extension: str,
) -> Path:
    pattern = re.compile(
        rf"{re.escape(stem)}_(\d+){re.escape(extension)}"
    )
    used_numbers = {
        int(match.group(1))
        for path in directory.glob(f"{stem}_*{extension}")
        if (match := pattern.fullmatch(path.name))
    }
    number = 0
    while number in used_numbers:
        number += 1
    return directory / f"{stem}_{number:02}{extension}"


def persist_export(data: bytes, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as output:
        output.write(data)


def save_numbered_export(
    data: bytes,
    directory: Path,
    stem: str,
    extension: str,
) -> Path:
    while True:
        path = next_numbered_export_path(directory, stem, extension)
        try:
            persist_export(data, path)
        except FileExistsError:
            continue
        return path


def save_uploaded_dataset(label: str, contents: bytes) -> tuple[Path, bool]:
    parsed = parse_dataset_label(label)
    if parsed is None:
        raise ValueError(
            'Use a label in the form "<dataset> <S1><S2>" to save this upload.'
        )
    dataset, s1, s2 = parsed
    if (
        dataset in {".", ".."}
        or dataset.endswith((" ", "."))
        or re.search(r'[<>:"/\\|?*\x00-\x1f]', dataset)
        or re.fullmatch(
            r"(?:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\..*)?",
            dataset,
            flags=re.IGNORECASE,
        )
    ):
        raise ValueError("The dataset name cannot be used as a host folder name.")

    root = DATASETS_DIR.resolve()
    target_directory = (DATASETS_DIR / dataset).resolve()
    try:
        target_directory.relative_to(root)
    except ValueError as exc:
        raise ValueError("The dataset folder must stay inside ./datasets.") from exc

    target_path = target_directory / f"{s1}{s2}.csv"
    target_directory.mkdir(parents=True, exist_ok=True)
    created = False
    try:
        with target_path.open("xb") as target_file:
            created = True
            target_file.write(contents)
    except FileExistsError as exc:
        if target_path.is_symlink():
            raise FileExistsError(
                f"{target_path} is a symbolic link and was not changed."
            ) from exc
        if target_path.read_bytes() == contents:
            return target_path, False
        raise FileExistsError(
            f"{target_path} already contains different data and was not overwritten."
        ) from exc
    except OSError:
        if created:
            try:
                target_path.unlink(missing_ok=True)
            except OSError as cleanup_error:
                raise OSError(
                    f"Could not save {target_path}; removing its incomplete file "
                    f"also failed: {cleanup_error}"
                ) from cleanup_error
        raise
    return target_path, True


def delete_shared_dataset(path: Path) -> None:
    if path.is_symlink():
        raise ValueError("Symbolic-link dataset files are not deleted.")
    root = DATASETS_DIR.resolve()
    try:
        path.resolve().relative_to(root)
    except ValueError as exc:
        raise ValueError("The dataset file must stay inside ./datasets.") from exc
    path.unlink()


def read_single_trace_csv(contents: bytes, filename: str, label: str) -> pd.DataFrame:
    raw = pd.read_csv(io.BytesIO(contents), skiprows=2)
    columns = [str(column).strip().casefold() for column in raw.columns]
    if len(columns) < 2 or columns[:2] != ["frequency", "formatted data"]:
        raise ValueError(
            f"{filename} is not a supported single-trace CSV export."
        )

    for column in raw.columns[2:]:
        extra_data = pd.to_numeric(raw[column], errors="coerce").dropna()
        if not extra_data.empty and not np.isclose(extra_data, 0).all():
            raise ValueError(
                f"{filename} contains unsupported additional formatted data."
            )

    response_column = f"{label} R dB"
    trace = pd.DataFrame(
        {
            FREQUENCY_COLUMN: (
                pd.to_numeric(raw.iloc[:, 0], errors="coerce") / 1e6
            ),
            response_column: pd.to_numeric(raw.iloc[:, 1], errors="coerce"),
        }
    ).dropna(subset=[FREQUENCY_COLUMN, response_column])
    if not 1 <= len(trace) <= MAX_POINTS_PER_SWEEP:
        raise ValueError(
            f"{filename} has {len(trace)} trace points; "
            f"expected between 1 and {MAX_POINTS_PER_SWEEP}."
        )
    return (
        trace.groupby(FREQUENCY_COLUMN, as_index=False)[response_column]
        .first()
        .sort_values(FREQUENCY_COLUMN)
        .reset_index(drop=True)
    )


def read_vna_csv(contents: bytes, filename: str, label: str) -> pd.DataFrame:
    raw = pd.read_csv(
        io.BytesIO(contents),
        header=None,
        names=[FREQUENCY_COLUMN, "Response", "Response Imaginary"],
    )
    block_starts = raw.index[
        raw[FREQUENCY_COLUMN].astype("string").str.strip().eq("BEGIN")
    ].tolist()
    if not block_starts:
        return read_single_trace_csv(contents, filename, label)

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
        if not 1 <= len(sweep) <= MAX_POINTS_PER_SWEEP:
            raise ValueError(
                f"{filename} sweep {block_index + 1} has {len(sweep)} points; "
                f"expected between 1 and {MAX_POINTS_PER_SWEEP}."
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


def read_vna_xlsx(contents: bytes, filename: str) -> dict[str, pd.DataFrame]:
    try:
        raw = pd.read_excel(
            io.BytesIO(contents),
            sheet_name="VNA data",
            engine="openpyxl",
        )
    except (BadZipFile, OSError, ValueError) as exc:
        raise ValueError(f"{filename} is not a valid VNA XLSX export: {exc}") from exc

    if raw.empty or raw.columns[0] != "Frequency [MHz]":
        raise ValueError(
            f"{filename} must have a first column named `Frequency [MHz]`."
        )
    frequencies = pd.to_numeric(raw.iloc[:, 0], errors="coerce")
    valid_rows = frequencies.notna() & np.isfinite(frequencies)
    if not valid_rows.any():
        raise ValueError(f"{filename} contains no numeric frequency values.")

    imported: dict[str, dict[str, np.ndarray]] = {}
    for column in raw.columns[1:]:
        column_name = str(column).strip()
        graph = next(
            (
                (title, suffix)
                for title, suffix, _ in GRAPH_CONFIGS
                if column_name.endswith(f" {title}")
            ),
            None,
        )
        if graph is None:
            raise ValueError(
                f"{filename} contains unsupported data column `{column_name}`."
            )
        title, suffix = graph
        label = column_name[: -(len(title) + 1)].strip()
        if parse_dataset_label(label) is None:
            raise ValueError(
                f"{filename} has invalid dataset label `{label}` in "
                f"`{column_name}`."
            )
        dataset = imported.setdefault(
            label,
            {
                FREQUENCY_COLUMN: frequencies.loc[valid_rows].to_numpy(
                    dtype=float
                )
            },
        )
        data_column = f"{label} {suffix}"
        if data_column in dataset:
            raise ValueError(
                f"{filename} contains duplicate data for `{column_name}`."
            )
        dataset[data_column] = pd.to_numeric(
            raw[column],
            errors="coerce",
        ).loc[valid_rows].to_numpy(dtype=float)

    if not imported:
        raise ValueError(f"{filename} does not contain any VNA data columns.")

    return {
        label: pd.DataFrame(columns)
        .groupby(FREQUENCY_COLUMN, as_index=False)
        .first()
        .sort_values(FREQUENCY_COLUMN)
        .reset_index(drop=True)
        for label, columns in imported.items()
    }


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
    y_range: tuple[float, float] | None,
    line_styles: dict[str, tuple[str, str, float]],
    lipac_style: tuple[str, str, float],
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 5.5))
    plotted_any = False

    for label, column in series:
        points = data.loc[
            data[FREQUENCY_COLUMN].between(*frequency_range),
            [FREQUENCY_COLUMN, column],
        ].dropna(subset=[FREQUENCY_COLUMN, column])
        if points.empty:
            continue
        color, linestyle, linewidth = line_styles[label]
        ax.plot(
            points[FREQUENCY_COLUMN],
            points[column],
            label=label,
            color=color,
            linestyle=linestyle,
            linewidth=linewidth,
        )
        plotted_any = True

    first_mode = max(1, int(np.ceil(frequency_range[0] / 175)))
    last_mode = int(np.floor(frequency_range[1] / 175))
    mode_frequencies = [
        175 * harmonic for harmonic in range(first_mode, last_mode + 1)
    ]
    mode_color, mode_linestyle, mode_linewidth = lipac_style
    for mode_index, mode_frequency in enumerate(mode_frequencies):
        ax.axvline(
            mode_frequency,
            label="LIPAc mode" if mode_index == 0 else "_nolegend_",
            color=mode_color,
            linewidth=mode_linewidth,
            linestyle=mode_linestyle,
            zorder=0,
        )

    ax.set_title(title)
    ax.set_xlabel("Frequency (MHz)")
    ax.set_ylabel(ylabel)
    ax.set_xlim(frequency_range)
    if y_range is not None:
        ax.set_ylim(y_range)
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


st.set_page_config(page_title="Data Explorer", layout="wide")
st.title("Data Explorer")
st.subheader("Vector Network Analysis")
for widget_key in st.session_state.pop("pending_delete_widget_keys", set()):
    st.session_state.pop(widget_key, None)

if "uploaded_sources" not in st.session_state:
    st.session_state["uploaded_sources"] = {}
if "uploaded_labels" not in st.session_state:
    st.session_state["uploaded_labels"] = {}
if "uploaded_label_required" not in st.session_state:
    st.session_state["uploaded_label_required"] = set()
if "upload_widget_version" not in st.session_state:
    st.session_state["upload_widget_version"] = 0
if "delete_widget_version" not in st.session_state:
    st.session_state["delete_widget_version"] = 0

with st.sidebar:
    with st.container(key="upload_controls"):
        st.markdown(
            """
            <style>
            .st-key-upload_controls [data-testid="stFileUploaderDropzone"] {
                min-height: 0 !important;
                padding: 0 !important;
                border: 0 !important;
                background: transparent !important;
            }
            .st-key-upload_controls
            [data-testid="stFileUploaderDropzoneInstructions"] {
                display: none !important;
            }
            .st-key-upload_controls [data-testid="stFileUploaderDropzone"] button {
                width: 100% !important;
                min-height: 2.4rem !important;
            }
            .st-key-upload_controls .st-key-xlsx_export button,
            .st-key-upload_controls .st-key-pdf_export button,
            .st-key-upload_controls .st-key-xlsx_export button p,
            .st-key-upload_controls .st-key-pdf_export button p {
                font-size: 0.7rem !important;
            }
            </style>
            """,
            unsafe_allow_html=True,
        )
        upload_column, download_column = st.columns(
            2,
            gap="small",
            vertical_alignment="center",
        )
        uploaded_files = upload_column.file_uploader(
            "Upload",
            type=["csv", "xlsx"],
            accept_multiple_files=True,
            label_visibility="collapsed",
            key=f"data_upload_{st.session_state['upload_widget_version']}",
        )
        xlsx_download_slot = download_column.empty()
        pdf_download_slot = download_column.empty()
        xlsx_download_slot.button(
            "Download xlsx",
            icon=":material/download:",
            disabled=True,
            key="xlsx_export_disabled",
            width="stretch",
        )
        pdf_download_slot.button(
            "Download pdf",
            icon=":material/picture_as_pdf:",
            disabled=True,
            key="pdf_export_disabled",
            width="stretch",
        )
        export_status_slot = st.empty()

if "saved_colors" not in st.session_state:
    try:
        st.session_state["saved_colors"] = load_color_palette()
    except ValueError as exc:
        st.error(str(exc))
        st.stop()

delete_result = st.session_state.pop("delete_result", None)
if delete_result is not None:
    if delete_result["errors"]:
        st.sidebar.warning(
            f"Deleted {delete_result['deleted_files']} saved file(s); "
            "some files could not be deleted."
        )
        for error in delete_result["errors"]:
            st.sidebar.error(error)
    else:
        st.sidebar.success(
            f"Deleted {delete_result['deleted_files']} saved file(s) and "
            f"removed {delete_result['removed_uploads']} session upload(s)."
        )

shared_dataset_records: dict[str, tuple[str, str, bytes]] = {}
shared_dataset_paths: dict[str, Path] = {}
shared_dataset_warnings: list[str] = []
if DATASETS_DIR.exists():
    for path in sorted(DATASETS_DIR.rglob("*")):
        if not path.is_file() or path.suffix.casefold() != ".csv":
            continue
        relative_path = path.relative_to(DATASETS_DIR).as_posix()
        label = shared_dataset_label(path)
        if label is None:
            shared_dataset_warnings.append(
                f"Ignoring {relative_path}: expected "
                "`datasets/<dataset>/<S1><S2>.csv`."
            )
            continue
        if path.is_symlink():
            shared_dataset_warnings.append(
                f"Ignoring {relative_path}: symbolic-link CSV files are not loaded."
            )
            continue
        try:
            path.resolve().relative_to(DATASETS_DIR.resolve())
            contents = path.read_bytes()
        except ValueError:
            shared_dataset_warnings.append(
                f"Ignoring {relative_path}: file resolves outside ./datasets."
            )
            continue
        except OSError as exc:
            shared_dataset_warnings.append(
                f"Could not read {relative_path}: {exc}"
            )
            continue
        source_id = f"shared:{relative_path.casefold()}"
        shared_dataset_records[source_id] = (label, path.name, contents)
        shared_dataset_paths[source_id] = path

for warning in shared_dataset_warnings:
    st.sidebar.warning(warning)

if uploaded_files:
    uploaded_sources = dict(st.session_state["uploaded_sources"])
    uploaded_labels = dict(st.session_state["uploaded_labels"])
    label_required = set(st.session_state["uploaded_label_required"])
    existing_hashes = set()
    existing_labels = set()
    for label, _, contents in shared_dataset_records.values():
        existing_hashes.add(hashlib.sha256(contents).hexdigest())
        existing_labels.add(label)
    for upload_id, (filename, contents) in uploaded_sources.items():
        existing_hashes.add(hashlib.sha256(contents).hexdigest())
        if Path(filename).suffix.casefold() == ".xlsx":
            continue
        current_label = st.session_state.get(
            f"uploaded_label_{upload_id}",
            uploaded_labels.get(
                upload_id,
                ""
                if upload_id in st.session_state["uploaded_label_required"]
                else dataset_label(filename),
            ),
        )
        if isinstance(current_label, str) and current_label.strip():
            existing_labels.add(current_label.strip())

    for uploaded_file in uploaded_files:
        contents = uploaded_file.getvalue()
        is_xlsx = Path(uploaded_file.name).suffix.casefold() == ".xlsx"
        default_label = dataset_label(uploaded_file.name)
        content_hash = hashlib.sha256(contents).hexdigest()
        upload_id = uuid4().hex
        if is_xlsx and content_hash in existing_hashes:
            st.sidebar.warning(
                f"{uploaded_file.name} is already loaded; the duplicate "
                "workbook was ignored."
            )
            continue
        if is_xlsx:
            uploaded_labels[upload_id] = ""
        elif content_hash in existing_hashes or default_label in existing_labels:
            label_required.add(upload_id)
            uploaded_labels[upload_id] = ""
        else:
            existing_labels.add(default_label)
            uploaded_labels[upload_id] = default_label
        uploaded_sources[upload_id] = (uploaded_file.name, contents)
        existing_hashes.add(content_hash)
    st.session_state["uploaded_sources"] = uploaded_sources
    st.session_state["uploaded_labels"] = uploaded_labels
    st.session_state["uploaded_label_required"] = label_required
    st.session_state["upload_widget_version"] += 1
    st.rerun()

source_records: dict[str, tuple[str, str, bytes, str | None]] = {}
for source_id, (label, filename, contents) in shared_dataset_records.items():
    source_records[source_id] = (label, filename, contents, None)

for upload_id, (filename, contents) in st.session_state[
    "uploaded_sources"
].items():
    if Path(filename).suffix.casefold() == ".xlsx":
        continue
    label_key = f"uploaded_label_{upload_id}"
    uploaded_labels = st.session_state["uploaded_labels"]
    default_label = (
        ""
        if upload_id in st.session_state["uploaded_label_required"]
        else dataset_label(filename)
    )
    label = st.session_state.get(
        label_key,
        uploaded_labels.get(upload_id, default_label),
    )
    if not isinstance(label, str):
        label = uploaded_labels.get(upload_id, default_label)
    label = label.strip() or default_label
    uploaded_labels[upload_id] = label
    if any(
        shared_label == label and shared_contents == contents
        for shared_label, _, shared_contents in shared_dataset_records.values()
    ):
        continue
    source_records[f"uploaded:{upload_id}"] = (
        label,
        filename,
        contents,
        label_key,
    )

if any(record[3] is not None for record in source_records.values()):
    st.sidebar.markdown(
        '**Dataset naming:** `"<dataset> <S1><S2>"` '
        '(for example, `"Workshop H+H-"`).'
    )

for source_id, (label, filename, contents, label_key) in list(
    source_records.items()
):
    if label_key is not None:
        upload_id = source_id.partition(":")[2]
        requires_label = upload_id in st.session_state["uploaded_label_required"]
        default_label = "" if requires_label else dataset_label(filename)
        label = st.sidebar.text_input(
            f"Legend label for {filename}",
            value=label,
            key=label_key,
            help=(
                "This file matches data already loaded. Enter a unique label; "
                "existing data will not be replaced."
                if requires_label
                else "Used in graph legends and the dataset selector."
            ),
        ).strip()
        st.session_state["uploaded_labels"][upload_id] = label
        source_records[source_id] = (label, filename, contents, label_key)

sources: dict[str, tuple[str, bytes]] = {}
workbook_sources: list[tuple[str, bytes]] = []
accepted_uploads: list[tuple[str, str, bytes]] = []
for source_id, (label, filename, contents, _) in source_records.items():
    if not label:
        st.sidebar.warning(
            f"Enter a legend label for {filename} before adding this upload."
        )
        continue
    if label in sources:
        st.sidebar.error(
            f"The label “{label}” is already in use. Choose a unique label or "
            "delete the existing data before reusing it."
        )
        continue
    sources[label] = (filename, contents)
    if source_id.startswith("uploaded:"):
        accepted_uploads.append((source_id, label, contents))

for upload_id, (filename, contents) in st.session_state[
    "uploaded_sources"
].items():
    if Path(filename).suffix.casefold() == ".xlsx":
        workbook_sources.append((filename, contents))

if not sources and not workbook_sources:
    st.error(
        "No datasets are loaded. Upload CSV files or add them under "
        "`datasets/<dataset>/<S1><S2>.csv`."
    )
    st.stop()

datasets: dict[str, pd.DataFrame] = {}
for label, (filename, contents) in sources.items():
    try:
        datasets[label] = read_vna_csv(contents, filename, label)
    except (OSError, UnicodeDecodeError, pd.errors.ParserError, ValueError) as exc:
        st.error(f"Could not load {filename}: {exc}")
        st.stop()

for filename, contents in workbook_sources:
    try:
        workbook_datasets = read_vna_xlsx(contents, filename)
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        st.error(f"Could not load {filename}: {exc}")
        st.stop()
    duplicate_labels = [
        label for label in workbook_datasets if label in datasets
    ]
    for label in duplicate_labels:
        workbook_datasets.pop(label)
    if duplicate_labels:
        st.sidebar.warning(
            "Skipped workbook datasets that are already loaded: "
            + ", ".join(duplicate_labels)
            + ". Existing data was not replaced."
        )
    datasets.update(workbook_datasets)

if not datasets:
    st.error(f"No VNA datasets were found in the uploaded workbooks.")
    st.stop()

persisted_uploads = st.session_state.setdefault("persisted_uploads", set())
for source_id, label, contents in accepted_uploads:
    signature = (
        source_id,
        label,
        hashlib.sha256(contents).hexdigest(),
    )
    if signature in persisted_uploads:
        continue
    try:
        saved_path, created = save_uploaded_dataset(label, contents)
    except (OSError, ValueError) as exc:
        st.sidebar.error(f"Could not save upload “{label}”: {exc}")
    else:
        persisted_uploads.add(signature)
        relative_path = saved_path.relative_to(APP_DIR).as_posix()
        if created:
            st.sidebar.success(f"Saved upload to `{relative_path}`.")
        else:
            st.sidebar.info(f"Upload already saved at `{relative_path}`.")

dataset_labels = list(datasets)
default_datasets = dataset_labels
dataset_names = list(
    dict.fromkeys(
        [
            *DATASET_GROUPS,
            *(
                parsed[0]
                for label in dataset_labels
                if (parsed := parse_dataset_label(label)) is not None
            ),
        ]
    )
)
other_dataset_labels = [
    label for label in dataset_labels if parse_dataset_label(label) is None
]
for group in dataset_names:
    st.session_state.setdefault(
        dataset_group_widget_key(group),
        any(
            (parsed := parse_dataset_label(label)) is not None
            and parsed[0] == group
            for label in default_datasets
        ),
    )
for component in ("s1", "s2"):
    for electrode in ELECTRODE_CHOICES:
        st.session_state.setdefault(
            electrode_widget_key(component, electrode),
            True,
        )
for label in other_dataset_labels:
    st.session_state.setdefault(
        other_dataset_widget_key(label),
        label in default_datasets,
    )


@st.fragment
def render_profile_panel() -> None:
    with st.expander("Profiles"):
        try:
            profile_names = saved_profile_names()
        except OSError as exc:
            st.error(f"Could not list saved profiles: {exc}")
            st.stop()

        st.markdown(
            """
            <style>
            div[data-testid="stSelectboxVirtualDropdown"],
            div[role="listbox"] {
                width: max-content !important;
                min-width: min(80vw, 320px) !important;
                max-width: min(90vw, 420px) !important;
            }
            div[data-testid="stSelectboxVirtualDropdown"] [role="option"],
            div[role="listbox"] [role="option"] {
                white-space: nowrap !important;
            }
            .st-key-copy_profile_name button {
                width: 100% !important;
            }
            .st-key-copy_profile_name button > div {
                width: 100% !important;
                justify-content: center !important;
            }
            </style>
            """,
            unsafe_allow_html=True,
        )
        with st.form("saved_profile_form", border=False):
            profile_select_column, copy_profile_name_column, load_column = st.columns(
                [1.9, 1.1, 1.3],
                vertical_alignment="bottom",
            )
            profile_to_load = profile_select_column.selectbox(
                "Saved profiles",
                options=["", *profile_names],
                format_func=lambda value: value or "Choose a profile",
                key="profile_to_load",
            )
            copy_profile_name = copy_profile_name_column.form_submit_button(
                "Copy",
                icon=":material/arrow_downward:",
                help="Copy the selected saved profile name into the profile name field.",
                key="copy_profile_name",
                width="stretch",
            )
            load_profile = load_column.form_submit_button(
                "Load",
                key="load_profile",
                width="stretch",
            )
        if copy_profile_name:
            if profile_to_load:
                st.session_state["profile_name"] = profile_to_load
            else:
                st.info("Choose a saved profile first.")
        profile_name_column, save_column = st.columns(
            [2.56, 1.44],
            vertical_alignment="bottom",
        )
        profile_name = profile_name_column.text_input(
            "Profile name",
            key="profile_name",
        )
        if save_column.button("Save", width="stretch"):
            safe_name = re.sub(r"[^A-Za-z0-9 _-]", "", profile_name).strip(" ._-")
            if not safe_name:
                st.session_state["profile_message"] = (
                    "Enter a profile name using letters, numbers, spaces, "
                    "hyphens, or underscores."
                )
                st.session_state["profile_message_is_error"] = True
            else:
                selected_groups = [
                    group
                    for group in dataset_names
                    if st.session_state[dataset_group_widget_key(group)]
                ]
                selected_s1 = [
                    electrode
                    for electrode in ELECTRODE_CHOICES
                    if st.session_state[electrode_widget_key("s1", electrode)]
                ]
                selected_s2 = [
                    electrode
                    for electrode in ELECTRODE_CHOICES
                    if st.session_state[electrode_widget_key("s2", electrode)]
                ]
                selected_other = [
                    label
                    for label in other_dataset_labels
                    if st.session_state[other_dataset_widget_key(label)]
                ]
                selected_for_profile = selected_dataset_labels(
                    dataset_labels,
                    set(selected_groups),
                    set(selected_s1),
                    set(selected_s2),
                    set(selected_other),
                )
                if not selected_for_profile:
                    st.session_state["profile_message"] = (
                        "Select at least one dataset before saving a profile."
                    )
                    st.session_state["profile_message_is_error"] = True
                else:
                    profile_data = merge_datasets(
                        [datasets[label] for label in selected_for_profile]
                    )
                    minimum = float(profile_data[FREQUENCY_COLUMN].min())
                    maximum = float(profile_data[FREQUENCY_COLUMN].max())
                    default_maximum = min(
                        maximum,
                        max(minimum, 1000.0),
                    )
                    current_range = st.session_state.get(
                        "frequency_range",
                        (minimum, default_maximum),
                    )
                    current_range = clamp_frequency_range(
                        (float(current_range[0]), float(current_range[1])),
                        minimum,
                        maximum,
                    )
                    profile = {
                        "version": 1,
                        "datasets": selected_for_profile,
                        "dataset_groups": selected_groups,
                        "s1_electrodes": selected_s1,
                        "s2_electrodes": selected_s2,
                        "electrode_pairs": [
                            f"{s1}{s2}"
                            for s1 in selected_s1
                            for s2 in selected_s2
                        ],
                        "other_datasets": selected_other,
                        "line_styles": {
                            label: profile_line_style(label, dataset_labels.index(label))
                            for label in dataset_labels
                        },
                        "lipac_style": {
                            "color": to_hex(
                                st.session_state.get(
                                    "lipac_mode_color",
                                    "#B0B0B0",
                                )
                            ),
                            "line_type": st.session_state.get(
                                "lipac_mode_style",
                                "Dashed",
                            ),
                            "width": float(
                                st.session_state.get("lipac_mode_width", 0.8)
                            ),
                        },
                        "graph_settings": {
                            title: {
                                "visible": st.session_state.get(
                                    f"show_{index}",
                                    True,
                                ),
                                "auto_scale": st.session_state.get(
                                    f"graph_auto_scale_{index}",
                                    True,
                                ),
                                "y_range": list(
                                    st.session_state.get(
                                        f"graph_y_range_{index}",
                                        (-1.0, 1.0),
                                    )
                                ),
                            }
                            for index, (title, _, _) in enumerate(GRAPH_CONFIGS)
                        },
                        "frequency_range": list(current_range),
                    }
                    try:
                        save_profile(safe_name, profile)
                    except OSError as exc:
                        st.session_state["profile_message"] = (
                            f"Could not save profile: {exc}"
                        )
                        st.session_state["profile_message_is_error"] = True
                    else:
                        st.session_state["profile_message"] = (
                            f"Saved profile “{safe_name}”."
                        )
                        st.session_state["profile_message_is_error"] = False

        if load_profile and not profile_to_load:
            st.info("Choose a saved profile first.")

        if load_profile and profile_to_load:
            try:
                profile = json.loads(
                    profile_path(profile_to_load).read_text(encoding="utf-8")
                )
                (
                    profile_datasets,
                    profile_styles,
                    profile_lipac_style,
                    profile_range,
                    profile_graph_settings,
                ) = validate_profile(profile, dataset_labels)
            except FileNotFoundError:
                st.session_state["profile_message"] = (
                    f"Saved profile “{profile_to_load}” no longer exists."
                )
                st.session_state["profile_message_is_error"] = True
            except (OSError, json.JSONDecodeError, ValueError) as exc:
                st.session_state["profile_message"] = (
                    f"Could not load profile “{profile_to_load}”: {exc}"
                )
                st.session_state["profile_message_is_error"] = True
            else:
                saved_groups = profile.get("dataset_groups")
                if not isinstance(saved_groups, list) or not all(
                    isinstance(group, str) for group in saved_groups
                ):
                    saved_groups = list(
                        dict.fromkeys(
                            parsed[0]
                        for label in profile_datasets
                        if (parsed := parse_dataset_label(label)) is not None
                        )
                    )
                saved_s1 = profile.get("s1_electrodes")
                saved_s2 = profile.get("s2_electrodes")
                if (
                    not isinstance(saved_s1, list)
                    or not all(isinstance(electrode, str) for electrode in saved_s1)
                    or not isinstance(saved_s2, list)
                    or not all(isinstance(electrode, str) for electrode in saved_s2)
                ):
                    saved_pairs = profile.get("electrode_pairs")
                    if isinstance(saved_pairs, list) and all(
                        isinstance(pair, str) for pair in saved_pairs
                    ):
                        pair_components = [
                            (s1, s2)
                            for pair in saved_pairs
                            for s1 in ELECTRODE_CHOICES
                            for s2 in ELECTRODE_CHOICES
                            if f"{s1}{s2}" == pair
                        ]
                        saved_s1 = list(
                            dict.fromkeys(s1 for s1, _ in pair_components)
                        )
                        saved_s2 = list(
                            dict.fromkeys(s2 for _, s2 in pair_components)
                        )
                    else:
                        parsed_labels = [
                            parsed
                            for label in profile_datasets
                            if (parsed := parse_dataset_label(label)) is not None
                        ]
                        saved_s1 = list(
                            dict.fromkeys(parsed[1] for parsed in parsed_labels)
                        )
                        saved_s2 = list(
                            dict.fromkeys(parsed[2] for parsed in parsed_labels)
                        )
                saved_other = profile.get("other_datasets")
                if not isinstance(saved_other, list) or not all(
                    isinstance(label, str) for label in saved_other
                ):
                    saved_other = [
                        label
                        for label in profile_datasets
                        if parse_dataset_label(label) is None
                    ]
                for group in set(dataset_names).union(saved_groups):
                    st.session_state[dataset_group_widget_key(group)] = (
                        group in saved_groups
                    )
                for component, saved_electrodes in (
                    ("s1", saved_s1),
                    ("s2", saved_s2),
                ):
                    for electrode in ELECTRODE_CHOICES:
                        st.session_state[electrode_widget_key(component, electrode)] = (
                            electrode in saved_electrodes
                        )
                for label in other_dataset_labels:
                    st.session_state[other_dataset_widget_key(label)] = (
                        label in saved_other and label in dataset_labels
                    )
                st.session_state["pending_frequency_range"] = profile_range
                st.session_state.pop("frequency_min_exact", None)
                st.session_state.pop("frequency_max_exact", None)
                st.session_state.pop("frequency_range_last_synced", None)
                for label, style in profile_styles.items():
                    st.session_state[dataset_widget_key("line_color", label)] = (
                        style["color"]
                    )
                    st.session_state[
                        dataset_widget_key("line_style", label)
                    ] = style["line_type"]
                    st.session_state[
                        dataset_widget_key("line_width", label)
                    ] = style["width"]
                    if label in profile_datasets:
                        remember_color(str(style["color"]))
                st.session_state["lipac_mode_color"] = profile_lipac_style[
                    "color"
                ]
                st.session_state["lipac_mode_style"] = profile_lipac_style[
                    "line_type"
                ]
                st.session_state["lipac_mode_width"] = profile_lipac_style[
                    "width"
                ]
                remember_color(str(profile_lipac_style["color"]))
                for index, (title, _, _) in enumerate(GRAPH_CONFIGS):
                    graph_setting = profile_graph_settings.get(title)
                    st.session_state[f"show_{index}"] = (
                        graph_setting["visible"]
                        if graph_setting is not None
                        else True
                    )
                    st.session_state[f"graph_auto_scale_{index}"] = (
                        graph_setting["auto_scale"]
                        if graph_setting is not None
                        else True
                    )
                    y_range_key = f"graph_y_range_{index}"
                    slider_key = f"graph_y_slider_{index}"
                    number_min_key = f"graph_y_min_exact_{index}"
                    number_max_key = f"graph_y_max_exact_{index}"
                    if graph_setting is None:
                        st.session_state.pop(y_range_key, None)
                    else:
                        st.session_state[y_range_key] = graph_setting["y_range"]
                    st.session_state.pop(slider_key, None)
                    st.session_state.pop(number_min_key, None)
                    st.session_state.pop(number_max_key, None)
                missing_datasets = [
                    label
                    for label in profile.get("datasets", [])
                    if label not in dataset_labels
                ]
                if missing_datasets:
                    st.session_state["profile_message"] = (
                        "Loaded profile; unavailable datasets were skipped: "
                        + ", ".join(missing_datasets)
                    )
                    st.session_state["profile_message_is_error"] = False
                else:
                    st.session_state["profile_message"] = (
                        f"Loaded profile “{profile_to_load}”."
                    )
                    st.session_state["profile_message_is_error"] = False
                st.rerun(scope="app")

        if "profile_message" in st.session_state:
            message = st.session_state["profile_message"]
            is_error = st.session_state.get("profile_message_is_error", False)
            if is_error:
                st.error(message)
            else:
                st.success(message)
            st.session_state.pop("profile_message", None)
            st.session_state.pop("profile_message_is_error", None)

with st.sidebar:
    render_profile_panel()
    with st.expander("Traces", expanded=True):
        st.subheader("Datasets")
        group_columns = st.columns(2)
        dataset_options = [
            ("dataset", name) for name in dataset_names
        ] + [("other", label) for label in other_dataset_labels]
        for index, (option_type, label) in enumerate(dataset_options):
            key = (
                dataset_group_widget_key(label)
                if option_type == "dataset"
                else other_dataset_widget_key(label)
            )
            group_columns[index % len(group_columns)].checkbox(label, key=key)

        st.subheader("Electrode pairs")
        s1_column, s2_column = st.columns(2, gap="small")
        with s1_column:
            st.markdown("**S1**")
            for electrode in ELECTRODE_CHOICES:
                st.checkbox(
                    electrode,
                    key=electrode_widget_key("s1", electrode),
                )
        with s2_column:
            st.markdown("**S2**")
            for electrode in ELECTRODE_CHOICES:
                st.checkbox(
                    electrode,
                    key=electrode_widget_key("s2", electrode),
                )

    selected_groups = {
        group
        for group in dataset_names
        if st.session_state[dataset_group_widget_key(group)]
    }
    selected_s1 = {
        electrode
        for electrode in ELECTRODE_CHOICES
        if st.session_state[electrode_widget_key("s1", electrode)]
    }
    selected_s2 = {
        electrode
        for electrode in ELECTRODE_CHOICES
        if st.session_state[electrode_widget_key("s2", electrode)]
    }
    selected_other = {
        label
        for label in other_dataset_labels
        if st.session_state[other_dataset_widget_key(label)]
    }
    selected_datasets = selected_dataset_labels(
        dataset_labels,
        selected_groups,
        selected_s1,
        selected_s2,
        selected_other,
    )

    merged = (
        merge_datasets([datasets[label] for label in selected_datasets])
        if selected_datasets
        else None
    )
    plot_series: dict[str, list[tuple[str, str]]] = {}
    if merged is not None:
        for title, suffix, _ in GRAPH_CONFIGS:
            plot_series[title] = [
                (label, f"{label} {suffix}")
                for label in selected_datasets
                if f"{label} {suffix}" in merged.columns
            ]

    line_styles: dict[str, tuple[str, str, float]] = {}
    lipac_style = ("#B0B0B0", LINE_STYLE_OPTIONS["Dashed"], 0.8)
    if selected_datasets:
        with st.expander("Line colors and styles"):
            palette = plt.get_cmap("tab20")
            for label in selected_datasets:
                style_key = dataset_widget_key("line_color", label)
                line_style_key = dataset_widget_key("line_style", label)
                line_width_key = dataset_widget_key("line_width", label)
                st.session_state.setdefault(
                    style_key,
                    to_hex(palette(dataset_labels.index(label) % 20)),
                )
                st.session_state.setdefault(line_style_key, "Solid")
                st.session_state.setdefault(line_width_key, 1.2)
                control_row_key = dataset_widget_key("line_control_row", label)
                with st.container(key=control_row_key):
                    st.markdown(
                        f"""
                        <style>
                        .st-key-{control_row_key} > div[data-testid="stVerticalBlock"] {{
                            gap: 0.1rem !important;
                        }}
                        .st-key-{control_row_key} {{
                            margin-bottom: -0.5rem !important;
                        }}
                        .st-key-{control_row_key}
                        [data-testid="stSelectbox"] [data-baseweb="select"] {{
                            height: 1.5rem !important;
                            min-height: 1.5rem !important;
                        }}
                        .st-key-{control_row_key}
                        [data-testid="stSelectbox"] [data-baseweb="select"] > div {{
                            height: 1.5rem !important;
                            min-height: 1.5rem !important;
                        }}
                        .st-key-{control_row_key}
                        [data-testid="stNumberInput"] input,
                        .st-key-{control_row_key}
                        [data-testid="stNumberInput"] button {{
                            height: 1.5rem !important;
                            min-height: 1.5rem !important;
                            padding-top: 0 !important;
                            padding-bottom: 0 !important;
                        }}
                        .st-key-{control_row_key}
                        [data-testid="stNumberInput"] button {{
                            width: 1.25rem !important;
                        }}
                        .st-key-{control_row_key}
                        [data-testid="stCaptionContainer"] p {{
                            margin-bottom: 0 !important;
                        }}
                        </style>
                        """,
                        unsafe_allow_html=True,
                    )
                    st.caption(label)
                    color_column, style_column, width_column = st.columns(
                        [0.55, 1.6, 1],
                        gap="small",
                        vertical_alignment="center",
                    )
                    with color_column:
                        color = render_color_picker(style_key, label)
                    line_style_name = style_column.selectbox(
                        "Line type",
                        options=list(LINE_STYLE_OPTIONS),
                        key=line_style_key,
                        label_visibility="collapsed",
                    )
                    line_width = width_column.number_input(
                        "Line width",
                        min_value=0.2,
                        max_value=5.0,
                        step=0.1,
                        key=line_width_key,
                        label_visibility="collapsed",
                        format="%.1f",
                    )
                line_styles[label] = (
                    color,
                    LINE_STYLE_OPTIONS[line_style_name],
                    line_width,
                )

            st.session_state.setdefault("lipac_mode_color", lipac_style[0])
            st.session_state.setdefault("lipac_mode_style", "Dashed")
            st.session_state.setdefault("lipac_mode_width", 0.8)
            mode_row_key = dataset_widget_key("line_control_row", "LIPAc mode")
            with st.container(key=mode_row_key):
                st.markdown(
                    f"""
                    <style>
                    .st-key-{mode_row_key} > div[data-testid="stVerticalBlock"] {{
                        gap: 0.1rem !important;
                    }}
                    .st-key-{mode_row_key} {{
                        margin-bottom: -0.5rem !important;
                    }}
                    .st-key-{mode_row_key}
                    [data-testid="stSelectbox"] [data-baseweb="select"] {{
                        height: 1.5rem !important;
                        min-height: 1.5rem !important;
                    }}
                    .st-key-{mode_row_key}
                    [data-testid="stSelectbox"] [data-baseweb="select"] > div {{
                        height: 1.5rem !important;
                        min-height: 1.5rem !important;
                    }}
                    .st-key-{mode_row_key}
                    [data-testid="stNumberInput"] input,
                    .st-key-{mode_row_key}
                    [data-testid="stNumberInput"] button {{
                        height: 1.5rem !important;
                        min-height: 1.5rem !important;
                        padding-top: 0 !important;
                        padding-bottom: 0 !important;
                    }}
                    .st-key-{mode_row_key}
                    [data-testid="stNumberInput"] button {{
                        width: 1.25rem !important;
                    }}
                    .st-key-{mode_row_key}
                    [data-testid="stCaptionContainer"] p {{
                        margin-bottom: 0 !important;
                    }}
                    </style>
                    """,
                    unsafe_allow_html=True,
                )
                st.caption("LIPAc mode lines")
                mode_color_column, mode_style_column, mode_width_column = st.columns(
                    [0.55, 1.6, 1],
                    gap="small",
                    vertical_alignment="center",
                )
                with mode_color_column:
                    mode_color = render_color_picker(
                        "lipac_mode_color",
                        "LIPAc mode",
                    )
                mode_style_name = mode_style_column.selectbox(
                    "Line type",
                    options=list(LINE_STYLE_OPTIONS),
                    key="lipac_mode_style",
                    label_visibility="collapsed",
                )
                mode_width = mode_width_column.number_input(
                    "Line width",
                    min_value=0.2,
                    max_value=5.0,
                    step=0.1,
                    key="lipac_mode_width",
                    label_visibility="collapsed",
                    format="%.1f",
                )
            lipac_style = (
                mode_color,
                LINE_STYLE_OPTIONS[mode_style_name],
                mode_width,
            )

if merged is None:
    st.info("Select at least one dataset to display graphs.")
    st.stop()

frequency_min = float(merged[FREQUENCY_COLUMN].min())
frequency_max = float(merged[FREQUENCY_COLUMN].max())
default_frequency_max = min(frequency_max, max(frequency_min, 1000.0))
pending_frequency_range = st.session_state.pop(
    "pending_frequency_range",
    None,
)
if pending_frequency_range is not None:
    st.session_state["frequency_range"] = clamp_frequency_range(
        pending_frequency_range,
        frequency_min,
        frequency_max,
    )
    st.session_state["frequency_manual_range"] = st.session_state[
        "frequency_range"
    ]
    st.session_state["frequency_show_all"] = False
    st.session_state.pop("frequency_min_exact", None)
    st.session_state.pop("frequency_max_exact", None)
    st.session_state.pop("frequency_range_last_synced", None)
selected_graphs = []
selected_y_ranges: dict[str, tuple[float, float]] = {}
graph_range_input_errors: dict[str, str] = {}
frequency_show_all = bool(
    st.session_state.setdefault("frequency_show_all", False)
)
full_frequency_range = (frequency_min, frequency_max)
stored_manual_frequency_range = st.session_state.get(
    "frequency_manual_range",
    st.session_state.get(
        "frequency_range",
        (frequency_min, default_frequency_max),
    ),
)
stored_manual_frequency_range = clamp_frequency_range(
    stored_manual_frequency_range,
    frequency_min,
    frequency_max,
)
if not st.session_state.get("frequency_controls_manual", False):
    if frequency_show_all:
        st.session_state["frequency_range"] = stored_manual_frequency_range
        st.session_state["frequency_min_exact"] = (
            stored_manual_frequency_range[0]
        )
        st.session_state["frequency_max_exact"] = (
            stored_manual_frequency_range[1]
        )
        st.session_state["frequency_range_last_synced"] = (
            stored_manual_frequency_range
        )
    st.session_state["frequency_controls_manual"] = True

frequency_input_error = None
current_frequency_range = clamp_frequency_range(
    st.session_state.get(
        "frequency_range",
        stored_manual_frequency_range
        if frequency_show_all
        else (frequency_min, default_frequency_max),
    ),
    frequency_min,
    frequency_max,
)
last_synced_frequency_range = st.session_state.get(
    "frequency_range_last_synced",
    current_frequency_range,
)
exact_frequency_range = (
    float(
        st.session_state.get(
            "frequency_min_exact",
            last_synced_frequency_range[0],
        )
    ),
    float(
        st.session_state.get(
            "frequency_max_exact",
            last_synced_frequency_range[1],
        )
    ),
)
frequency_slider_changed = (
    current_frequency_range != last_synced_frequency_range
)
frequency_inputs_changed = (
    exact_frequency_range != last_synced_frequency_range
)
if frequency_inputs_changed and not frequency_slider_changed:
    if exact_frequency_range[0] < exact_frequency_range[1]:
        current_frequency_range = clamp_frequency_range(
            exact_frequency_range,
            frequency_min,
            frequency_max,
        )
    else:
        frequency_input_error = (
            "Frequency minimum must be less than the maximum."
        )

st.session_state["frequency_range"] = current_frequency_range
st.session_state["frequency_range_last_synced"] = current_frequency_range
if frequency_input_error is None:
    st.session_state["frequency_min_exact"] = current_frequency_range[0]
    st.session_state["frequency_max_exact"] = current_frequency_range[1]
if not frequency_show_all:
    st.session_state["frequency_manual_range"] = current_frequency_range

with st.sidebar:
    with st.expander("Axes"):
        frequency_control_key = "frequency_controls"
        with st.container(key=frequency_control_key):
            st.markdown(
                f"""
                <style>
                .st-key-{frequency_control_key} [data-testid="stVerticalBlock"] {{
                    gap: 0.05rem !important;
                }}
                .st-key-{frequency_control_key} .st-key-frequency_range {{
                    margin-bottom: -0.85rem !important;
                }}
                .st-key-{frequency_control_key} [data-testid="stNumberInput"] input,
                .st-key-{frequency_control_key} [data-testid="stNumberInput"] button {{
                    height: 1.5rem !important;
                    min-height: 1.5rem !important;
                    padding-top: 0 !important;
                    padding-bottom: 0 !important;
                    font-size: 0.7rem !important;
                }}
                .st-key-{frequency_control_key} [data-testid="stNumberInput"],
                .st-key-{frequency_control_key}
                [data-testid="stNumberInputContainer"],
                .st-key-{frequency_control_key}
                [data-testid="stNumberInput"] .react-aria-TextField {{
                    height: 1.5rem !important;
                    min-height: 1.5rem !important;
                }}
                .st-key-{frequency_control_key} [data-testid="stNumberInputField"] {{
                    padding-left: 0.3rem !important;
                    padding-right: 0.2rem !important;
                }}
                .st-key-{frequency_control_key} .st-key-frequency_range
                [data-testid="stSliderThumbValue"] {{
                    display: none !important;
                }}
                </style>
                """,
                unsafe_allow_html=True,
            )
            st.markdown("**Frequency range (MHz)**")
            show_all_column, frequency_column = st.columns(
                [2.5, 3.5],
                gap="small",
                vertical_alignment="center",
            )
            frequency_show_all = show_all_column.checkbox(
                "Show all",
                key="frequency_show_all",
            )
            with frequency_column:
                st.markdown(
                    f"""
                    <div style="display:flex;justify-content:space-between;
                                font-size:0.72rem;line-height:0.9rem;
                                margin-bottom:-0.25rem;">
                        <span>{frequency_min:g}</span>
                        <span title="Maximum available frequency in MHz.">
                            {frequency_max:g}
                        </span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                frequency_range = st.slider(
                    "Frequency range (MHz)",
                    min_value=frequency_min,
                    max_value=frequency_max,
                    step=0.1,
                    key="frequency_range",
                    label_visibility="collapsed",
                )
                frequency_min_column, frequency_max_column = st.columns(
                    2,
                    gap="small",
                )
                frequency_min_column.number_input(
                    "Minimum frequency",
                    min_value=frequency_min,
                    max_value=frequency_max,
                    step=0.1,
                    key="frequency_min_exact",
                    help="Minimum frequency in MHz.",
                    label_visibility="collapsed",
                    format="%.6f",
                )
                frequency_max_column.number_input(
                    "Maximum frequency",
                    min_value=frequency_min,
                    max_value=frequency_max,
                    step=0.1,
                    key="frequency_max_exact",
                    help="Maximum frequency in MHz.",
                    label_visibility="collapsed",
                    format="%.6f",
                )
            if frequency_input_error is not None:
                st.error(frequency_input_error)
        frequency_range = tuple(frequency_range)
        st.session_state["frequency_manual_range"] = frequency_range
        plot_frequency_range = (
            full_frequency_range if frequency_show_all else frequency_range
        )

        for index, config in enumerate(GRAPH_CONFIGS):
            title = config[0]
            graph_control_key = f"graph_controls_{index}"
            auto_scale_key = f"graph_auto_scale_{index}"
            st.session_state.setdefault(auto_scale_key, True)
            auto_scale = st.session_state[auto_scale_key]
            slider_bounds = GRAPH_Y_LIMITS[title]
            y_bounds = clamp_y_range(
                suggested_y_range(merged, plot_series[title]),
                slider_bounds,
            )
            y_range_key = f"graph_y_range_{index}"
            slider_key = f"graph_y_slider_{index}"
            number_min_key = f"graph_y_min_exact_{index}"
            number_max_key = f"graph_y_max_exact_{index}"
            current_y_range = clamp_y_range(
                st.session_state.get(y_range_key, y_bounds),
                slider_bounds,
            )
            if auto_scale:
                current_y_range = y_bounds
            else:
                slider_values_before_render = st.session_state.get(
                    slider_key,
                    y_range_to_slider_values(title, current_y_range),
                )
                slider_y_range = clamp_y_range(
                    slider_values_to_y_range(
                        title,
                        slider_values_before_render,
                    ),
                    slider_bounds,
                )
                exact_y_range = (
                    float(
                        st.session_state.get(
                            number_min_key,
                            current_y_range[0],
                        )
                    ),
                    float(
                        st.session_state.get(
                            number_max_key,
                            current_y_range[1],
                        )
                    ),
                )
                numeric_changed = exact_y_range != current_y_range
                slider_changed = slider_y_range != current_y_range
                if numeric_changed and not slider_changed:
                    if exact_y_range[0] < exact_y_range[1]:
                        current_y_range = clamp_y_range(
                            exact_y_range,
                            slider_bounds,
                        )
                    else:
                        graph_range_input_errors[title] = (
                            f"{title}: minimum must be less than maximum."
                        )
                elif slider_changed:
                    current_y_range = slider_y_range
            st.session_state[y_range_key] = current_y_range
            st.session_state[slider_key] = y_range_to_slider_values(
                title,
                current_y_range,
            )
            if title not in graph_range_input_errors:
                st.session_state[number_min_key] = current_y_range[0]
                st.session_state[number_max_key] = current_y_range[1]
            with st.container(key=graph_control_key):
                st.markdown(
                    f"""
                    <style>
                    .st-key-{graph_control_key}[data-testid="stVerticalBlock"],
                    .st-key-{graph_control_key} [data-testid="stVerticalBlock"] {{
                        gap: 0.05rem !important;
                    }}
                    .st-key-{graph_control_key} {{
                        margin-bottom: -0.5rem !important;
                    }}
                    .st-key-{graph_control_key} [data-testid="stMarkdownContainer"] p {{
                        margin-bottom: 0 !important;
                    }}
                    .st-key-{graph_control_key} .st-key-{slider_key} {{
                        margin-bottom: -0.85rem !important;
                    }}
                    .st-key-{graph_control_key} .st-key-{slider_key}
                    [data-testid="stSliderThumbValue"],
                    .st-key-{graph_control_key} .st-key-{slider_key}
                    [data-testid="stSliderTickBar"] {{
                        display: none !important;
                    }}
                    .st-key-{graph_control_key} [data-testid="stNumberInput"] input,
                    .st-key-{graph_control_key} [data-testid="stNumberInput"] button {{
                        height: 1.5rem !important;
                        min-height: 1.5rem !important;
                        padding-top: 0 !important;
                        padding-bottom: 0 !important;
                        font-size: 0.7rem !important;
                    }}
                    .st-key-{graph_control_key} [data-testid="stNumberInput"],
                    .st-key-{graph_control_key}
                    [data-testid="stNumberInputContainer"],
                    .st-key-{graph_control_key}
                    [data-testid="stNumberInput"] .react-aria-TextField {{
                        height: 1.5rem !important;
                        min-height: 1.5rem !important;
                    }}
                    .st-key-{graph_control_key} [data-testid="stNumberInputField"] {{
                        padding-left: 0.3rem !important;
                        padding-right: 0.2rem !important;
                    }}
                    .st-key-{graph_control_key} [data-testid="stNumberInput"] button {{
                        width: 0.9rem !important;
                    }}
                    </style>
                    """,
                    unsafe_allow_html=True,
                )
                title_column, title_checkbox_column = st.columns(
                    [5, 0.45],
                    gap="small",
                    vertical_alignment="center",
                )
                title_column.markdown(f"**{title}**")
                visible = title_checkbox_column.checkbox(
                    f"Show {title}",
                    value=True,
                    key=f"show_{index}",
                    label_visibility="collapsed",
                )

                auto_column, range_column = st.columns(
                    [2.5, 3.5],
                    gap="small",
                    vertical_alignment="center",
                )
                auto_scale = auto_column.checkbox(
                    "Auto scale",
                    key=auto_scale_key,
                )
                with range_column:
                    slider_span = slider_bounds[1] - slider_bounds[0]
                    st.markdown(
                        f"""
                        <div style="display:flex;justify-content:space-between;
                                    font-size:0.72rem;line-height:0.9rem;
                                    margin-bottom:-0.25rem;">
                            <span>{slider_bounds[1]:.0f}</span>
                            <span>{slider_bounds[0]:.0f}</span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    slider_values = st.slider(
                        "Y minimum and maximum",
                        min_value=0.0,
                        max_value=slider_span,
                        step=0.1,
                        key=slider_key,
                        disabled=auto_scale,
                        label_visibility="collapsed",
                        format="%.1f",
                    )
                    y_range = slider_values_to_y_range(title, slider_values)
                    if not auto_scale:
                        st.session_state[y_range_key] = y_range
                        if title not in graph_range_input_errors:
                            st.session_state[number_min_key] = y_range[0]
                            st.session_state[number_max_key] = y_range[1]
                    exact_max_column, exact_min_column = st.columns(
                        2,
                        gap="small",
                    )
                    exact_max_column.number_input(
                        "Maximum y-value",
                        min_value=slider_bounds[0],
                        max_value=slider_bounds[1],
                        step=0.1,
                        key=number_max_key,
                        disabled=auto_scale,
                        label_visibility="collapsed",
                        help=f"Maximum y-value for {title}.",
                        format="%.6f",
                    )
                    exact_min_column.number_input(
                        "Minimum y-value",
                        min_value=slider_bounds[0],
                        max_value=slider_bounds[1],
                        step=0.1,
                        key=number_min_key,
                        disabled=auto_scale,
                        label_visibility="collapsed",
                        help=f"Minimum y-value for {title}.",
                        format="%.6f",
                    )
                if title in graph_range_input_errors:
                    st.error(graph_range_input_errors[title])
                if visible:
                    selected_graphs.append(config)
                selected_y_ranges[title] = y_bounds if auto_scale else y_range
with st.sidebar:
    delete_labels = list(
        dict.fromkeys(record[0] for record in source_records.values() if record[0])
    )
    delete_version = st.session_state["delete_widget_version"]
    delete_widget_key = f"delete_data_{delete_version}"
    with st.expander("Delete data"):
        st.caption(
            "Permanently deletes selected CSV files from the shared datasets folder.\
            Reference files that were used to upload the datasets are not affected."
        )
        selected_to_delete = st.multiselect(
            "Datasets to delete",
            options=delete_labels,
            key=delete_widget_key,
        )
        if st.button(
            "Delete selected data",
            disabled=not selected_to_delete,
            key=f"delete_button_{delete_version}",
        ):
            uploaded_sources = dict(st.session_state["uploaded_sources"])
            uploaded_labels = dict(st.session_state["uploaded_labels"])
            label_required = set(st.session_state["uploaded_label_required"])
            persisted_uploads = set(st.session_state.get("persisted_uploads", set()))
            pending_widget_keys = set(
                st.session_state.get("pending_delete_widget_keys", set())
            )
            deleted_files = 0
            removed_uploads = 0
            delete_errors = []
            for label in selected_to_delete:
                errors_before_label = len(delete_errors)
                for source_id, (source_label, _, _, _) in source_records.items():
                    if source_label != label or not source_id.startswith("shared:"):
                        continue
                    shared_path = shared_dataset_paths[source_id]
                    try:
                        delete_shared_dataset(shared_path)
                    except (OSError, ValueError) as exc:
                        relative_path = shared_path.relative_to(
                            DATASETS_DIR
                        ).as_posix()
                        delete_errors.append(
                            f"Could not delete `datasets/{relative_path}`: {exc}"
                        )
                    else:
                        deleted_files += 1
                for upload_id, (filename, _) in list(uploaded_sources.items()):
                    label_key = f"uploaded_label_{upload_id}"
                    default_label = (
                        ""
                        if upload_id in label_required
                        else dataset_label(filename)
                    )
                    current_label = uploaded_labels.get(upload_id)
                    if not isinstance(current_label, str):
                        current_label = st.session_state.get(
                            label_key,
                            default_label,
                        )
                    current_label = current_label.strip() or default_label
                    if current_label != label:
                        continue
                    uploaded_sources.pop(upload_id, None)
                    uploaded_labels.pop(upload_id, None)
                    label_required.discard(upload_id)
                    removed_uploads += 1
                    pending_widget_keys.add(label_key)
                    source_id = f"uploaded:{upload_id}"
                    persisted_uploads = {
                        signature
                        for signature in persisted_uploads
                        if signature[0] != source_id
                    }
                if len(delete_errors) == errors_before_label:
                    pending_widget_keys.update(
                        {
                            dataset_widget_key("line_color", label),
                            dataset_widget_key("line_style", label),
                            dataset_widget_key("line_width", label),
                        }
                    )
            st.session_state["uploaded_sources"] = uploaded_sources
            st.session_state["uploaded_labels"] = uploaded_labels
            st.session_state["uploaded_label_required"] = label_required
            st.session_state["persisted_uploads"] = persisted_uploads
            st.session_state["pending_delete_widget_keys"] = pending_widget_keys
            st.session_state["delete_result"] = {
                "deleted_files": deleted_files,
                "removed_uploads": removed_uploads,
                "errors": delete_errors,
            }
            st.session_state["delete_widget_version"] += 1
            st.rerun()

if not selected_graphs:
    st.info("Select at least one graph type.")
    st.stop()

export_frame = build_export_dataframe(
    merged,
    plot_series,
    selected_graphs,
    plot_frequency_range,
)
export_bytes = xlsx_export_bytes(export_frame)
if xlsx_download_slot.button(
    "Download xlsx",
    icon=":material/download:",
    key="xlsx_export",
    width="stretch",
):
    try:
        saved_path = save_numbered_export(
            export_bytes,
            XLSX_DIR,
            "VNA_data",
            ".xlsx",
        )
    except OSError as exc:
        export_status_slot.error(f"Could not save XLSX: {exc}")
    else:
        export_status_slot.markdown(
            f"**Saved XLSX:** `./xlsx/{saved_path.name}`"
        )

for title, suffix, ylabel in selected_graphs:
    series = plot_series[title]
    fig = make_plot(
        merged,
        series,
        title,
        ylabel,
        plot_frequency_range,
        selected_y_ranges[title],
        line_styles,
        lipac_style,
    )
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

st.caption(
    f"Selected: {len(selected_datasets)} dataset(s), "
    f"{len(selected_graphs)} graph(s), {len(merged):,} exact frequency values "
    f"from {plot_frequency_range[0]:g} to {plot_frequency_range[1]:g} MHz."
)

pdf_buffer = io.BytesIO()
with PdfPages(pdf_buffer) as pdf:
    for title, suffix, ylabel in selected_graphs:
        fig = make_plot(
            merged,
            plot_series[title],
            title,
            ylabel,
            plot_frequency_range,
            selected_y_ranges[title],
            line_styles,
            lipac_style,
        )
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

if pdf_download_slot.button(
    "Download pdf",
    icon=":material/picture_as_pdf:",
    key="pdf_export",
    width="stretch",
):
    try:
        saved_path = save_numbered_export(
            pdf_buffer.getvalue(),
            PDF_DIR,
            "VNA_graphs",
            ".pdf",
        )
    except OSError as exc:
        export_status_slot.error(f"Could not save PDF: {exc}")
    else:
        export_status_slot.markdown(
            f"**Saved PDF:** `./pdf/{saved_path.name}`"
        )
