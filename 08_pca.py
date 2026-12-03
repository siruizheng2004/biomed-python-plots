"""Plot sample scores on the first two principal components.

Input and assumptions
    Use one row per sample and one column per numeric feature.
    Supply at least three uniquely identified samples, two
    nonconstant features, and a centered feature matrix of rank >= 2.
    Handle missing values, batch effects, and any assay-specific
    transformations before fitting. Group separation is exploratory.

Configuration choices
    STANDARDIZE = True gives each feature unit variance before PCA,
    useful for features on different scales. Set False to center only
    when the original scale and feature variance are meaningful.
    Set GROUP_COL = None for an ungrouped score plot.
"""
from pathlib import Path


# ================= Editable configuration =================

INPUT = "example_data/pca.csv"
SEP = ","
ID_COL = "sample_id"
GROUP_COL = "group"
FEATURE_COLS = ["marker_1", "marker_2", "marker_3", "marker_4", "marker_5"]
STANDARDIZE = True
LABEL_SAMPLES = False
PALETTE = ("#5B6473", "#007C83", "#B65331", "#914D75", "#6B8656")

POINT_SIZE = 43
LABEL_SIZE = 8

OUTPUT_STEM = "figures/pca"
FORMATS = ("png", "pdf", "svg")
DPI = 300
FIGSIZE = (6.3, 4.3)
FONT_SIZE = 10
FONT_FAMILIES = ("Arial", "DejaVu Sans")
TITLE = "Principal component analysis"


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


from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def main():
    meta = [ID_COL] if GROUP_COL is None else [ID_COL, GROUP_COL]
    columns = meta + list(FEATURE_COLS)
    if len(FEATURE_COLS) < 2 or len(set(columns)) != len(columns):
        raise ValueError("Choose at least two features and use distinct columns for IDs, groups, and features.")
    data = read_table(INPUT, SEP, columns)
    text_columns(data, meta)
    numeric_columns(data, FEATURE_COLS)
    if data[ID_COL].duplicated().any() or len(data) < 3:
        raise ValueError("At least three samples with unique IDs are required.")
    matrix = data[list(FEATURE_COLS)].to_numpy()
    constants = np.ptp(matrix, axis=0) == 0
    if constants.any():
        raise ValueError(f"Remove the constant features before PCA: {np.asarray(FEATURE_COLS)[constants].tolist()}.")
    fitted_data = StandardScaler().fit_transform(matrix) if STANDARDIZE else matrix
    centered = fitted_data - fitted_data.mean(axis=0)
    if np.linalg.matrix_rank(centered) < 2:
        raise ValueError("The centered feature matrix has rank below 2. Two principal components cannot be plotted.")
    model = PCA(n_components=2, svd_solver="full")
    scores = model.fit_transform(fitted_data)
    explained = model.explained_variance_ratio_
    group = data[GROUP_COL].to_numpy() if GROUP_COL is not None else np.repeat("Samples", len(data))
    fig, ax = plt.subplots(figsize=FIGSIZE, layout="constrained")
    ax.axhline(0, color="#CDD2D8", linewidth=0.7, zorder=0)
    ax.axvline(0, color="#CDD2D8", linewidth=0.7, zorder=0)
    for index, label in enumerate(dict.fromkeys(group)):
        mask = group == label
        ax.scatter(scores[mask, 0], scores[mask, 1], s=POINT_SIZE,
                   color=PALETTE[index % len(PALETTE)], edgecolor="white", linewidth=0.6,
                   label=f"{label} (n={mask.sum()})")
    if LABEL_SAMPLES:
        for label, point in zip(data[ID_COL], scores):
            ax.annotate(label, point, textcoords="offset points", xytext=(4, 3), fontsize=LABEL_SIZE)
    ax.set_xlabel(f"PC1 ({explained[0]:.1%})")
    ax.set_ylabel(f"PC2 ({explained[1]:.1%})")
    ax.set_title(TITLE, fontweight="bold")
    if GROUP_COL is not None:
        ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    save_figure(fig)
    save_table(pd.DataFrame({"sample_id": data[ID_COL], "group": group,
                             "PC1": scores[:, 0], "PC2": scores[:, 1]}), "scores")
    save_table(pd.DataFrame({"feature": FEATURE_COLS, "PC1_weight": model.components_[0],
                             "PC2_weight": model.components_[1]}), "component_weights")
    save_table(pd.DataFrame({"component": ["PC1", "PC2"], "fraction_explained": explained,
                             "standardized": STANDARDIZE}), "explained")


if __name__ == "__main__":
    main()
