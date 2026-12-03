"""Show the composition of a single population.

Input and assumptions
    Supply one nonnegative count or amount per category. Categories
    must be mutually exclusive, cover a common denominator, and sum to
    a positive total. Use this descriptive view for parts of one whole.

Configuration choices
    CATEGORY_ORDER can list the categories explicitly or use None to
    follow input order. LABEL_MIN_PERCENT controls which labels fit
    inside the pie. Every category is retained in the legend.
"""
from pathlib import Path


# ================= Editable configuration =================

INPUT = "example_data/pie.csv"
SEP = ","
CATEGORY_COL = "category"
VALUE_COL = "count"
CATEGORY_ORDER = None
START_ANGLE = 90
LABEL_MIN_PERCENT = 6
PALETTE = ("#5B6473", "#007C83", "#B65331", "#914D75", "#6B8656")

OUTPUT_STEM = "figures/pie"
FORMATS = ("png", "pdf", "svg")
DPI = 300
FIGSIZE = (6.6, 3.8)
FONT_SIZE = 10
FONT_FAMILIES = ("Arial", "DejaVu Sans")
TITLE = "Sample composition"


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


def main():
    if not 0 <= LABEL_MIN_PERCENT <= 100:
        raise ValueError("LABEL_MIN_PERCENT must be between 0 and 100.")
    data = read_table(INPUT, SEP, [CATEGORY_COL, VALUE_COL])
    text_columns(data, [CATEGORY_COL])
    numeric_columns(data, [VALUE_COL])
    if data[CATEGORY_COL].duplicated().any():
        raise ValueError("Provide exactly one row per category.")
    labels = ordered(data[CATEGORY_COL], CATEGORY_ORDER)
    values = data.set_index(CATEGORY_COL).loc[labels, VALUE_COL].to_numpy()
    total = values.sum()
    if (values < 0).any() or not np.isfinite(total) or total <= 0:
        raise ValueError("Category values must be nonnegative and sum to a finite positive total.")
    fractions = values / total
    fig, ax = plt.subplots(figsize=FIGSIZE, layout="constrained")
    wedges, _, _ = ax.pie(
        fractions, startangle=START_ANGLE, counterclock=False,
        colors=[PALETTE[i % len(PALETTE)] for i in range(len(labels))],
        wedgeprops={"edgecolor": "white", "linewidth": 1.0},
        textprops={"color": "white", "fontweight": "bold"},
        autopct=lambda percent: f"{percent:.1f}%" if percent > 0 and
        percent >= LABEL_MIN_PERCENT else "",
    )
    legend = [f"{label}  {value:g} ({share:.1%})"
              for label, value, share in zip(labels, values, fractions)]
    ax.legend(wedges, legend, loc="center left", bbox_to_anchor=(1.0, 0.5))
    ax.set_title(TITLE, fontweight="bold")
    save_figure(fig)
    save_table(pd.DataFrame({"category": labels, "value": values, "fraction": fractions}),
               "composition")


if __name__ == "__main__":
    main()
