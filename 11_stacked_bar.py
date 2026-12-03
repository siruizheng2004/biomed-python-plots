"""Compare category counts or proportions across groups.

Input and assumptions
    Supply one nonnegative count or amount per group and category.
    Categories must be mutually exclusive and cover the denominator
    for each group. Each group needs a positive total. The figure
    describes composition. Inference needs a design-specific model.

Configuration choices
    MODE = "percent" divides each segment by its own group's total.
    MODE = "count" preserves absolute counts or amounts.
    MISSING_COMBINATIONS = "error" requires every group–category
    combination. Choose "zero" only for missing combinations known
    to have zero values.
"""
from pathlib import Path
import warnings


# ================= Editable configuration =================

INPUT = "example_data/stacked.csv"
SEP = ","
BAR_COL = "group"
SEGMENT_COL = "category"
VALUE_COL = "count"
BAR_ORDER = ["Control", "Treatment"]
SEGMENT_ORDER = ["Type A", "Type B", "Type C"]
MODE = "percent"
MISSING_COMBINATIONS = "error"
SHOW_TOTAL = True
PALETTE = ("#5B6473", "#007C83", "#B65331", "#914D75", "#6B8656")

BAR_WIDTH = 0.62

OUTPUT_STEM = "figures/stacked_bar"
FORMATS = ("png", "pdf", "svg")
DPI = 300
FIGSIZE = (6.3, 4.0)
FONT_SIZE = 10
FONT_FAMILIES = ("Arial", "DejaVu Sans")
TITLE = "Composition by group"
Y_LABEL = "Count"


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


from matplotlib.ticker import PercentFormatter


def main():
    if MODE not in {"percent", "count"} or MISSING_COMBINATIONS not in {"error", "zero"}:
        raise ValueError("Choose percent or count for MODE and error or zero for MISSING_COMBINATIONS.")
    data = read_table(INPUT, SEP, [BAR_COL, SEGMENT_COL, VALUE_COL])
    text_columns(data, [BAR_COL, SEGMENT_COL])
    numeric_columns(data, [VALUE_COL])
    if data.duplicated([BAR_COL, SEGMENT_COL]).any() or (data[VALUE_COL] < 0).any():
        raise ValueError("Provide at most one row per group and category, with a nonnegative value.")
    bars = ordered(data[BAR_COL], BAR_ORDER)
    segments = ordered(data[SEGMENT_COL], SEGMENT_ORDER)
    wide = data.pivot(index=BAR_COL, columns=SEGMENT_COL, values=VALUE_COL).loc[bars, segments]
    if wide.isna().to_numpy().any():
        if MISSING_COMBINATIONS == "error":
            raise ValueError("Some group–category combinations are missing. Supply their values or use zero only for known structural zeros.")
        warnings.warn("The configured policy filled missing group–category combinations with zero.")
        wide = wide.fillna(0)
    totals = wide.sum(axis=1)
    if (totals <= 0).any() or not np.isfinite(totals.to_numpy()).all():
        raise ValueError("Each bar must have a finite positive total.")
    fractions = wide.div(totals, axis=0)
    plotted = fractions if MODE == "percent" else wide
    fig, ax = plt.subplots(figsize=FIGSIZE, layout="constrained")
    positions = np.arange(len(bars))
    bottom = np.zeros(len(bars))
    for index, segment in enumerate(segments):
        height = plotted[segment].to_numpy()
        ax.bar(positions, height, bottom=bottom, width=BAR_WIDTH,
               color=PALETTE[index % len(PALETTE)], edgecolor="white", linewidth=0.6,
               label=segment)
        bottom += height
    ticks = [f"{label}\n(total={totals[label]:g})" if SHOW_TOTAL else label for label in bars]
    ax.set_xticks(positions, ticks)
    ax.set_ylabel("Composition (%)" if MODE == "percent" else Y_LABEL)
    if MODE == "percent":
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_ylim(0, 1)
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.set_title(TITLE, fontweight="bold")
    save_figure(fig)
    composition = pd.DataFrame([
        {"bar": bar, "segment": segment, "value": wide.loc[bar, segment],
         "total": totals[bar], "fraction": fractions.loc[bar, segment]}
        for bar in bars for segment in segments
    ])
    save_table(composition, "composition")


if __name__ == "__main__":
    main()
