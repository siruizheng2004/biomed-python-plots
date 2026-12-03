"""Show a descriptive time course with mean ± SEM at each time point.

Input and assumptions
    Use one finite numeric outcome per unit and numeric time point.
    Use one group per unit. SEM uses the number of independent observed
    units at that time, and is available when n >= 2. At n = 1 the
    mean is shown alone. For inference on trajectories or group-by-time
    effects, use a separate model that reflects the study design.

Configuration choices
    DESIGN: "longitudinal" allows an ID at multiple time points.
    "independent" requires unique IDs across the entire dataset.
    ERROR_STYLE: "bars" for discrete error bars or "ribbon" for
    a continuous-looking band across adjacent observed times.
"""
from pathlib import Path


# ================= Editable configuration =================

INPUT = "example_data/timecourse.csv"
SEP = ","
ID_COL = "subject_id"
TIME_COL = "time"
GROUP_COL = "group"
VALUE_COL = "value"
GROUP_ORDER = ["Control", "Treatment"]
DESIGN = "longitudinal"
ERROR_STYLE = "bars"
PALETTE = ("#5B6473", "#007C83", "#B65331")

MARKER_SIZE = 4.4
LINE_WIDTH = 1.35
RIBBON_ALPHA = 0.17

OUTPUT_STEM = "figures/line_sem"
FORMATS = ("png", "pdf", "svg")
DPI = 300
FIGSIZE = (5.8, 4.0)
FONT_SIZE = 10
FONT_FAMILIES = ("Arial", "DejaVu Sans")
TITLE = "Time course · mean ± SEM"
X_LABEL = "Time (h)"
Y_LABEL = "Response (a.u.)"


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
    if DESIGN not in {"longitudinal", "independent"} or ERROR_STYLE not in {"bars", "ribbon"}:
        raise ValueError("Choose longitudinal or independent for DESIGN and bars or ribbon for ERROR_STYLE.")
    data = read_table(INPUT, SEP, [ID_COL, GROUP_COL, TIME_COL, VALUE_COL])
    text_columns(data, [ID_COL, GROUP_COL])
    numeric_columns(data, [TIME_COL, VALUE_COL])
    if data.duplicated([ID_COL, TIME_COL]).any():
        raise ValueError("An experimental unit and time occur together more than once. Aggregate technical replicates first.")
    if DESIGN == "independent" and data[ID_COL].duplicated().any():
        raise ValueError("An independent time-course design requires unique unit IDs across the table.")
    if data.groupby(ID_COL)[GROUP_COL].nunique().gt(1).any():
        raise ValueError("Each experimental unit must remain in a single group across time.")
    labels = ordered(data[GROUP_COL], GROUP_ORDER)
    times = np.sort(data[TIME_COL].unique())
    summary = (data.groupby([GROUP_COL, TIME_COL], sort=True)[VALUE_COL]
               .agg(n="size", mean="mean", sd="std", sem="sem")
               .rename_axis(index=["group", "time"]).reset_index())
    fig, ax = plt.subplots(figsize=FIGSIZE, layout="constrained")
    for index, label in enumerate(labels):
        color = PALETTE[index % len(PALETTE)]
        points = summary.loc[summary["group"] == label].set_index("time").reindex(times)
        center, error = points["mean"].to_numpy(), points["sem"].to_numpy()
        ax.plot(times, center, color=color, marker="o", markersize=MARKER_SIZE,
                linewidth=LINE_WIDTH, label=label)
        valid = np.isfinite(error)
        if ERROR_STYLE == "bars":
            ax.errorbar(times[valid], center[valid], yerr=error[valid], color=color,
                        fmt="none", linewidth=1, capsize=3)
        else:
            ax.fill_between(times, center - error, center + error, color=color, alpha=RIBBON_ALPHA)
    ax.set_xlabel(X_LABEL)
    ax.set_ylabel(Y_LABEL)
    ax.set_title(TITLE, fontweight="bold")
    ax.legend()
    save_figure(fig)
    save_table(summary, "summary")


if __name__ == "__main__":
    main()
