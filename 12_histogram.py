"""Inspect the shape of a distribution using common bin edges.

Input and interpretation
    Use one finite numeric observation per row. Choose the diagnostic unit
    according to the analysis: group values for independent t-tests,
    within-pair differences for paired t-tests, or appropriate model
    residuals. Shapiro–Wilk is reported for nonconstant data with
    3 <= n <= 5000. p < DIAG_ALPHA (default 0.05) flags departure from
    normality. A larger p-value means no departure was detected. Review
    sample size, skewness, tail behavior, and influential observations.

Configuration choices
    Set GROUP_COL = None to pool observations. BINS accepts "auto",
    "fd", "sturges", "scott", or a positive integer. DENSITY = True
    rescales each histogram to unit area. Inspect how the apparent
    shape changes with bin width, especially for small samples.
"""
from pathlib import Path


# ================= Editable configuration =================

INPUT = "example_data/independent.csv"
SEP = ","
GROUP_COL = "group"
VALUE_COL = "value"
GROUP_ORDER = None
DIAG_ALPHA = 0.05
DOT_COLOR = "#007C83"

N_COLS = 3
BINS = "auto"
DENSITY = False

BAR_ALPHA = 0.85

OUTPUT_STEM = "figures/histogram"
FORMATS = ("png", "pdf", "svg")
DPI = 300
FIGSIZE = (3.2, 3.0)
FONT_SIZE = 10
FONT_FAMILIES = ("Arial", "DejaVu Sans")
TITLE = "Distribution check"
X_LABEL = "Response (a.u.)"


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


from scipy import stats


def prepare_distribution(values):
    if isinstance(BINS, str) and BINS not in {"auto", "fd", "sturges", "scott"}:
        raise ValueError("BINS must be auto, fd, sturges, scott, or a positive integer.")
    if not isinstance(BINS, str) and (type(BINS) is not int or BINS < 1):
        raise ValueError("BINS must be a supported string or a positive integer.")
    return np.histogram_bin_edges(values, bins=BINS)


def draw_distribution(ax, values, edges):
    ax.hist(values, bins=edges, density=DENSITY, color=DOT_COLOR,
            edgecolor="white", linewidth=0.75, alpha=BAR_ALPHA)
    ax.set_xlabel(X_LABEL)
    ax.set_ylabel("Density" if DENSITY else "Count")
    ax.set_xlim(edges[0], edges[-1])


def shapiro_row(values, label):
    n = len(values)
    row = {
        "label": label, "n": n, "diagnostic_alpha": DIAG_ALPHA,
        "shapiro_W": np.nan, "shapiro_p": np.nan, "status": "",
    }
    if n < 3:
        row["status"] = "n_lt_3"
    elif np.ptp(values) == 0:
        row["status"] = "constant"
    elif n > 5000:
        row["status"] = "n_gt_5000_use_qq"
    else:
        result = stats.shapiro(values)
        row.update(shapiro_W=result.statistic, shapiro_p=result.pvalue,
                   status="flag_departure" if result.pvalue < DIAG_ALPHA
                   else "no_departure_detected")
    return row


def main():
    if not 0 < DIAG_ALPHA < 1 or type(N_COLS) is not int or N_COLS < 1:
        raise ValueError("Set DIAG_ALPHA between 0 and 1, exclusive, and N_COLS to a positive integer.")
    groups = [] if GROUP_COL is None else [GROUP_COL]
    data = read_table(INPUT, SEP, [VALUE_COL] + groups)
    if GROUP_COL == VALUE_COL:
        raise ValueError("Use different columns for group labels and values.")
    text_columns(data, groups)
    numeric_columns(data, [VALUE_COL])
    if GROUP_COL is None:
        values = {"All observations": data[VALUE_COL].to_numpy()}
    else:
        labels = ordered(data[GROUP_COL], GROUP_ORDER)
        values = {label: data.loc[data[GROUP_COL] == label, VALUE_COL].to_numpy()
                  for label in labels}
    edges = prepare_distribution(data[VALUE_COL].to_numpy())
    ncols = min(N_COLS, len(values))
    nrows = (len(values) + ncols - 1) // ncols
    panel_width, panel_height = FIGSIZE
    fig, axes = plt.subplots(nrows, ncols, squeeze=False, sharey=True, layout="constrained",
                             figsize=(panel_width * ncols, panel_height * nrows))
    diagnostics = []
    for ax, (label, numbers) in zip(axes.flat, values.items()):
        diagnostics.append(shapiro_row(numbers, label))
        draw_distribution(ax, numbers, edges)
        p = diagnostics[-1]["shapiro_p"]
        p_text = f"Shapiro p={p:.3g}" if np.isfinite(p) else "Shapiro p unavailable"
        ax.set_title(f"{label}\nn={len(numbers)}  ·  {p_text}", fontsize=9, linespacing=1.35)
    for ax in list(axes.flat)[len(values):]:
        ax.set_visible(False)
    fig.suptitle(TITLE, fontweight="bold", x=0.02, ha="left")
    save_figure(fig)
    save_table(pd.DataFrame(diagnostics), "normality")


if __name__ == "__main__":
    main()
