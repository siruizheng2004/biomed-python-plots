"""Visualize and test the association between two measurements.

Input and assumptions
    Supply at least three uniquely identified independent units, with
    paired finite X and Y measurements and variation in both columns.
    Check scatter patterns, outliers, and any clustering. Separate
    X and Y normality checks cannot establish joint normality.

Analysis choices
    METHOD = "pearson" measures linear association. P_METHOD can be
    "analytical" for the bivariate normal null or "permutation" when
    pairings are exchangeable under the null of independence.
    METHOD = "spearman" measures monotonic association. P_METHOD can
    be "permutation" with exchangeable pairings or "asymptotic" for
    large samples. The latter warrants caution at n <= 500.
    One run reports one raw p-value. For several prespecified pairs
    in one family, combine their raw p-values before adjustment.
"""
from pathlib import Path
import warnings


# ================= Editable configuration =================

INPUT = "example_data/correlation.csv"
SEP = ","
ID_COL = "sample_id"
X_COL = "marker_a"
Y_COL = "marker_b"
METHOD = "spearman"
P_METHOD = "permutation"
N_RESAMPLES = 9999
RANDOM_SEED = 2026
DIAG_ALPHA = 0.05
DOT_COLOR = "#007C83"

POINT_SIZE = 34
POINT_ALPHA = 0.86

OUTPUT_STEM = "figures/scatter_correlation"
FORMATS = ("png", "pdf", "svg")
DPI = 300
FIGSIZE = (5.5, 4.5)
FONT_SIZE = 10
FONT_FAMILIES = ("Arial", "DejaVu Sans")
TITLE = "Marker association"
X_LABEL = "Marker A (a.u.)"
Y_LABEL = "Marker B (a.u.)"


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


def spearman_with_permutation(x, y):
    x_rank, y_rank = stats.rankdata(x), stats.rankdata(y)
    x_rank -= x_rank.mean()
    y_rank -= y_rank.mean()
    scale = np.linalg.norm(x_rank) * np.linalg.norm(y_rank)

    def statistic(shuffled, axis):
        return np.clip(np.sum(shuffled * y_rank, axis=axis) / scale, -1, 1)

    result = stats.permutation_test(
        (x_rank,), statistic, permutation_type="pairings", vectorized=True,
        n_resamples=N_RESAMPLES, batch=256, alternative="two-sided",
        rng=np.random.default_rng(RANDOM_SEED),
    )
    return result.statistic, result.pvalue


def main():
    valid = {("pearson", "analytical"), ("pearson", "permutation"),
             ("spearman", "asymptotic"), ("spearman", "permutation")}
    if (METHOD, P_METHOD) not in valid or not 0 < DIAG_ALPHA < 1:
        raise ValueError("Choose a supported METHOD and P_METHOD combination and set DIAG_ALPHA between 0 and 1, exclusive.")
    if P_METHOD == "permutation" and (type(N_RESAMPLES) is not int or N_RESAMPLES < 1):
        raise ValueError("N_RESAMPLES must be a positive integer.")
    if len({ID_COL, X_COL, Y_COL}) != 3:
        raise ValueError("Configure distinct columns for the sample ID, X, and Y.")
    data = read_table(INPUT, SEP, [ID_COL, X_COL, Y_COL])
    text_columns(data, [ID_COL])
    numeric_columns(data, [X_COL, Y_COL])
    x, y = data[X_COL].to_numpy(), data[Y_COL].to_numpy()
    if data[ID_COL].duplicated().any() or len(data) < 3 or min(np.ptp(x), np.ptp(y)) == 0:
        raise ValueError("At least three independent units with unique IDs are required, and both variables must vary.")
    if METHOD == "pearson":
        resampling = (stats.PermutationMethod(n_resamples=N_RESAMPLES, batch=256,
                                              rng=np.random.default_rng(RANDOM_SEED))
                      if P_METHOD == "permutation" else None)
        coefficient, p = stats.pearsonr(x, y, alternative="two-sided", method=resampling)
    elif P_METHOD == "permutation":
        coefficient, p = spearman_with_permutation(x, y)
    else:
        if len(data) <= 500:
            warnings.warn("Interpret the asymptotic Spearman p-value with caution when n <= 500.")
        coefficient, p = stats.spearmanr(x, y, alternative="two-sided")
    if not np.isfinite([coefficient, p]).all():
        raise ValueError("The correlation test returned a nonfinite coefficient or p-value. Check the inputs.")
    fig, ax = plt.subplots(figsize=FIGSIZE, layout="constrained")
    ax.scatter(x, y, s=POINT_SIZE, color=DOT_COLOR, edgecolor="white",
               linewidth=0.6, alpha=POINT_ALPHA)
    ax.set_xlabel(X_LABEL)
    ax.set_ylabel(Y_LABEL)
    symbol = "r" if METHOD == "pearson" else "ρ"
    ax.set_title(f"{TITLE}\n{METHOD.capitalize()} {symbol}={coefficient:.3f}, p={p:.3g}, n={len(x)}",
                 fontweight="bold", linespacing=1.5)
    save_figure(fig)
    save_table(pd.DataFrame([{
        "x": X_COL, "y": Y_COL, "n": len(x), "method": METHOD, "p_method": P_METHOD,
        "alternative": "two-sided", "coefficient": coefficient, "p_raw": p,
        "resamples_requested": N_RESAMPLES if P_METHOD == "permutation" else "",
        "random_seed": RANDOM_SEED if P_METHOD == "permutation" else "",
    }]), "correlation")
    save_table(pd.DataFrame([shapiro_row(x, X_COL), shapiro_row(y, Y_COL)]), "normality")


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


if __name__ == "__main__":
    main()
