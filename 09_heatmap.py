"""Visualize a feature-by-sample matrix, with optional cluster ordering.

Input and assumptions
    Use one row per unique feature and a finite numeric column per
    sample. Row z-scores require variation within every selected row.
    They show each feature's relative profile across samples.
    Correlation distance requires variation within each vector being
    clustered. Cluster order is an exploratory display choice.

Configuration choices
    ROW_ZSCORE toggles row scaling. CLUSTER_ROWS and CLUSTER_COLUMNS
    control the ordering of each axis independently.
    LINKAGE: "single", "complete", "average", "weighted", or "ward".
    METRIC: "euclidean", "cityblock", or "correlation". Ward linkage
    requires "euclidean". Set CENTER to a meaningful reference for a
    diverging color scale, or use None for a sequential scale.
"""
from pathlib import Path


# ================= Editable configuration =================

INPUT = "example_data/heatmap.csv"
SEP = ","
ROW_ID_COL = "feature"
VALUE_COLS = None
ROW_ZSCORE = True
CLUSTER_ROWS = True
CLUSTER_COLUMNS = False
LINKAGE = "average"
METRIC = "euclidean"
CENTER = 0
DIVERGING_CMAP = "RdBu_r"
SEQUENTIAL_CMAP = "viridis"
COLOR_LIMITS = None
SHOW_ROW_LABELS = True
SHOW_COLUMN_LABELS = True

OUTPUT_STEM = "figures/heatmap"
FORMATS = ("png", "pdf", "svg")
DPI = 300
FIGSIZE = (7.0, 4.8)
FONT_SIZE = 10
FONT_FAMILIES = ("Arial", "DejaVu Sans")
TITLE = "Feature profiles"
COLOR_LABEL = "Value (a.u.)"


# ================= Plotting and analysis =================

import csv

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": FONT_FAMILIES,
    "font.size": FONT_SIZE,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "axes.titlelocation": "left",
    "axes.labelpad": 6,
    "legend.frameon": False,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "savefig.facecolor": "white",
})


def read_table(path, separator, columns):
    """Read a CSV or TSV as text to preserve leading zeros in sample IDs."""
    if len(set(columns)) != len(columns):
        raise ValueError("Use distinct input columns for distinct roles.")
    source = BASE_DIR / path
    with source.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle, delimiter=separator, strict=True)
        try:
            header = next(reader, [])
            if (not header or any(not name.strip() for name in header)
                    or len(set(header)) != len(header)):
                raise ValueError("The header must contain nonempty, unique column names.")
            for row in reader:
                if row and len(row) != len(header):
                    raise ValueError(f"Row ending on line {reader.line_num} has a different number of fields than the header.")
        except csv.Error as error:
            raise ValueError(f"Invalid field separator or quotes near line {reader.line_num}.") from error
    data = pd.read_csv(source, sep=separator, dtype=str,
                       keep_default_na=False, encoding="utf-8-sig")
    missing = [column for column in columns if column not in data]
    if missing or data.empty:
        raise ValueError(f"The input has no data rows or is missing required columns. Missing columns: {missing}.")
    return data


def numeric_columns(data, columns):
    """Convert columns to numbers and reject blanks, invalid values, and infinities."""
    for column in columns:
        values = pd.to_numeric(data[column], errors="coerce").astype(float)
        invalid = ~np.isfinite(values.to_numpy())
        if invalid.any():
            rows = (np.flatnonzero(invalid)[:5] + 2).tolist()
            raise ValueError(f"Column {column!r} contains missing or nonfinite numeric values. Example rows: {rows}.")
        data[column] = values


def text_columns(data, columns):
    for column in columns:
        data[column] = data[column].str.strip()
        if data[column].eq("").any():
            raise ValueError(f"Column {column!r} contains a blank ID or label.")


def ordered(labels, requested):
    observed = list(dict.fromkeys(labels))
    if requested is None:
        return observed
    if len(requested) != len(set(requested)) or set(requested) != set(observed):
        raise ValueError(f"The configured order must list every observed category exactly once. Observed categories: {observed}.")
    return list(requested)


def save_table(data, suffix):
    path = BASE_DIR / f"{OUTPUT_STEM}_{suffix}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(path, index=False, encoding="utf-8-sig")
    print(path)


def save_figure(fig):
    if not FORMATS or not set(FORMATS) <= {"png", "pdf", "svg", "tiff"}:
        raise ValueError("Choose one or more output formats from png, pdf, svg, and tiff.")
    stem = BASE_DIR / OUTPUT_STEM
    stem.parent.mkdir(parents=True, exist_ok=True)
    for extension in FORMATS:
        path = Path(f"{stem}.{extension}")
        fig.savefig(path, dpi=DPI, bbox_inches="tight")
        print(path)
    plt.close(fig)


from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import pdist


def cluster_order(matrix, enabled):
    if not enabled or len(matrix) < 2:
        return np.arange(len(matrix))
    distances = pdist(matrix, metric=METRIC)
    if not np.isfinite(distances).all():
        raise ValueError("Clustering returned a nonfinite distance. Correlation distance requires variation in every vector being clustered.")
    return leaves_list(linkage(distances, method=LINKAGE))


def main():
    if LINKAGE not in {"single", "complete", "average", "weighted", "ward"}:
        raise ValueError("Choose single, complete, average, weighted, or ward for LINKAGE.")
    if METRIC not in {"euclidean", "cityblock", "correlation"}:
        raise ValueError("Choose euclidean, cityblock, or correlation for METRIC.")
    if LINKAGE == "ward" and METRIC != "euclidean":
        raise ValueError("Ward linkage requires Euclidean distance.")
    data = read_table(INPUT, SEP, [ROW_ID_COL] + list(VALUE_COLS or []))
    text_columns(data, [ROW_ID_COL])
    if data[ROW_ID_COL].duplicated().any():
        raise ValueError("Row IDs must be unique.")
    columns = ([column for column in data if column != ROW_ID_COL]
               if VALUE_COLS is None else list(VALUE_COLS))
    if not columns or ROW_ID_COL in columns or len(set(columns)) != len(columns):
        raise ValueError("Choose at least one numeric column. All selected column names must be distinct.")
    numeric_columns(data, columns)
    row_labels = data[ROW_ID_COL].to_numpy()
    matrix = data[columns].to_numpy()
    if ROW_ZSCORE:
        sds = matrix.std(axis=1, ddof=0, keepdims=True)
        if (sds == 0).any():
            raise ValueError(f"Row z-scores are undefined for constant rows: {row_labels[(sds == 0).ravel()][:5].tolist()}.")
        matrix = (matrix - matrix.mean(axis=1, keepdims=True)) / sds
    rows = cluster_order(matrix, CLUSTER_ROWS)
    cols = cluster_order(matrix.T, CLUSTER_COLUMNS)
    display = matrix[np.ix_(rows, cols)]
    row_labels = row_labels[rows]
    column_labels = np.asarray(columns)[cols]
    if COLOR_LIMITS is not None:
        low, high = COLOR_LIMITS
        if not np.isfinite([low, high]).all() or low >= high:
            raise ValueError("COLOR_LIMITS must contain finite bounds with vmin < vmax.")
    elif CENTER is None:
        low, high = None, None
    else:
        radius = max(float(np.max(np.abs(display - CENTER))), np.spacing(max(1, abs(CENTER))))
        low, high = CENTER - radius, CENTER + radius
    if CENTER is None:
        cmap, norm = SEQUENTIAL_CMAP, mpl.colors.Normalize(vmin=low, vmax=high)
    else:
        if not low < CENTER < high:
            raise ValueError("A diverging color scale requires vmin < CENTER < vmax.")
        cmap = DIVERGING_CMAP
        norm = mpl.colors.TwoSlopeNorm(vmin=low, vcenter=CENTER, vmax=high)
    fig, ax = plt.subplots(figsize=FIGSIZE, layout="constrained")
    artist = ax.imshow(display, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")
    fig.colorbar(artist, ax=ax, label="Row z-score" if ROW_ZSCORE else COLOR_LABEL,
                 shrink=0.88)
    ax.set_xticks(np.arange(len(cols)) if SHOW_COLUMN_LABELS else [],
                  column_labels if SHOW_COLUMN_LABELS else [], rotation=60, ha="right")
    ax.set_yticks(np.arange(len(rows)) if SHOW_ROW_LABELS else [],
                  row_labels if SHOW_ROW_LABELS else [])
    ax.set_title(TITLE, fontweight="bold")
    for spine in ax.spines.values():
        spine.set_visible(False)
    save_figure(fig)
    shown = pd.DataFrame(display, columns=column_labels, index=row_labels)
    shown.index.name = ROW_ID_COL
    save_table(shown.reset_index(), "display_matrix")


if __name__ == "__main__":
    main()
