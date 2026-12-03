"""Plot precomputed log2 fold changes and p-values as a volcano plot.

Input
    Use one row per feature with a unique ID, a finite log2 fold change
    in a defined contrast direction, and a p-value in [0, 1].

Analysis choices
    P_INPUT = "raw" applies RAW_ADJUST to the full upstream test family.
    Choose RAW_ADJUST = "bh" (Benjamini–Hochberg for independent or
    suitable positively dependent tests) or "by" (Benjamini–Yekutieli
    for arbitrary dependence).
    P_INPUT = "adjusted" plots the upstream adjusted values directly.
    For example, use P_COL = "padj" and UPSTREAM_ADJUST_LABEL = "BH".
    If the upstream values were adjusted by Holm, BY, or Bonferroni,
    use the corresponding column and set the label to "Holm", "BY",
    or "Bonferroni". The label records the method already applied.
    The default color rule uses adjusted p <= 0.05 and |log2FC| >= 1.
    P_FLOOR limits the log-scale display. The CSV retains the values
    before that display limit is applied.

Display choices
    SHOW_THRESHOLDS and SHOW_LEGEND control the guides and legend independently
    of classification. Use None for an automatic axis bound in X_LIMITS or
    Y_LIMITS. Set TOP_LABELS = 0 to omit feature names.
"""
from pathlib import Path


# ================= Editable configuration =================

INPUT = "example_data/volcano.csv"
SEP = ","
FEATURE_COL = "feature"
LOG2_FC_COL = "log2_fc"
P_COL = "p_raw"
P_INPUT = "raw"
RAW_ADJUST = "bh"
UPSTREAM_ADJUST_LABEL = "BH"
P_THRESHOLD = 0.05
ABS_LOG2_FC_THRESHOLD = 1.0
P_FLOOR = 1e-300
TOP_LABELS = 5
COLORS = ("#A8AEB7", "#007C83", "#B65331")

POINT_SIZE = 20
POINT_ALPHA = 0.78
SHOW_THRESHOLDS = True
THRESHOLD_LINE_STYLE = {"linestyle": ":", "color": "#7D8590", "linewidth": 0.8}
SHOW_LEGEND = True
X_LIMITS = (None, None)
Y_LIMITS = (0, None)

OUTPUT_STEM = "figures/volcano"
FORMATS = ("png", "pdf", "svg")
DPI = 300
FIGSIZE = (6, 4.6)
FONT_SIZE = 10
FONT_FAMILIES = ("Arial", "DejaVu Sans")
TITLE = "Differential results"
X_LABEL = "log2 fold change (treatment / control)"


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


def main():
    if not 0 < P_THRESHOLD < 1 or not 0 < P_FLOOR <= P_THRESHOLD:
        raise ValueError("Require 0 < P_FLOOR <= P_THRESHOLD < 1.")
    if not np.isfinite(ABS_LOG2_FC_THRESHOLD) or ABS_LOG2_FC_THRESHOLD <= 0:
        raise ValueError("ABS_LOG2_FC_THRESHOLD must be finite and positive.")
    if type(TOP_LABELS) is not int or TOP_LABELS < 0:
        raise ValueError("TOP_LABELS must be a nonnegative integer.")
    data = read_table(INPUT, SEP, [FEATURE_COL, LOG2_FC_COL, P_COL])
    text_columns(data, [FEATURE_COL])
    numeric_columns(data, [LOG2_FC_COL, P_COL])
    if data[FEATURE_COL].duplicated().any():
        raise ValueError("Feature IDs must be unique.")
    p = data[P_COL].to_numpy()
    if ((p < 0) | (p > 1)).any():
        raise ValueError("p-values must lie in [0, 1].")
    if P_INPUT == "adjusted" and UPSTREAM_ADJUST_LABEL.strip():
        adj = p.copy()
        method = UPSTREAM_ADJUST_LABEL
    elif P_INPUT == "raw" and RAW_ADJUST in {"bh", "by"}:
        adj = stats.false_discovery_control(p, method=RAW_ADJUST)
        method = RAW_ADJUST.upper()
    else:
        raise ValueError("Set P_INPUT to raw with RAW_ADJUST set to bh or by, or to adjusted with a nonempty UPSTREAM_ADJUST_LABEL.")
    fc = data[LOG2_FC_COL].to_numpy()
    y = -np.log10(np.maximum(adj, P_FLOOR))
    category = np.select(
        [(adj <= P_THRESHOLD) & (fc <= -ABS_LOG2_FC_THRESHOLD),
         (adj <= P_THRESHOLD) & (fc >= ABS_LOG2_FC_THRESHOLD)],
        ["Lower", "Higher"], default="Other",
    )
    plotted = pd.DataFrame({
        "feature": data[FEATURE_COL], "log2_fc": fc, "p_input": p, "p_input_type": P_INPUT,
        "p_adjusted": adj, "adjustment": method, "p_was_floored_for_display": adj < P_FLOOR,
        "negative_log10_p_display": y, "classification": category,
    })
    fig, ax = plt.subplots(figsize=FIGSIZE, layout="constrained")
    for key, color in zip(("Other", "Lower", "Higher"), COLORS):
        mask = category == key
        ax.scatter(fc[mask], y[mask], s=POINT_SIZE, color=color, linewidth=0, alpha=POINT_ALPHA,
                   label=f"{key} ({mask.sum()})")
    marked = (plotted.loc[category != "Other"]
              .assign(abs_fc=lambda table: table.log2_fc.abs())
              .sort_values(["p_adjusted", "abs_fc", "feature"],
                           ascending=[True, False, True]).head(TOP_LABELS))
    for index, row in enumerate(marked.itertuples(index=False)):
        offset = -4 if row.log2_fc > 0 else 4
        ax.annotate(row.feature, (row.log2_fc, row.negative_log10_p_display),
                    xytext=(offset, 5 + (index % 5) * 8), textcoords="offset points",
                    ha="left" if offset > 0 else "right", fontsize=8,
                    arrowprops={"arrowstyle": "-", "color": "#848C95", "linewidth": 0.55})
    if SHOW_THRESHOLDS:
        ax.axvline(-ABS_LOG2_FC_THRESHOLD, **THRESHOLD_LINE_STYLE)
        ax.axvline(ABS_LOG2_FC_THRESHOLD, **THRESHOLD_LINE_STYLE)
        ax.axhline(-np.log10(P_THRESHOLD), **THRESHOLD_LINE_STYLE)
    ax.margins(x=0.13, y=0.22)
    ax.set_xlim(*X_LIMITS)
    ax.set_ylim(*Y_LIMITS)
    ax.set_xlabel(X_LABEL)
    ax.set_ylabel(f"−log10 adjusted p ({method})")
    ax.set_title(TITLE, fontweight="bold")
    if SHOW_LEGEND:
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=3)
    save_figure(fig)
    save_table(plotted, "plotted")


if __name__ == "__main__":
    main()
