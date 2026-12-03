"""Connect matched measurements and run prespecified paired comparisons.

Input and assumptions
    Use one finite measurement per subject and condition and at least
    two complete subjects or matched pairs. Pairs must be independent.
    A comparison tuple defines the first-minus-second direction.
    "paired_t" assumes
    approximately normal within-pair differences, especially with small
    samples. Inspect their Q–Q plot and outliers. Shapiro–Wilk
    p < DIAG_ALPHA flags a departure. "wilcoxon" assumes differences
    are approximately symmetric about their center.

Analysis choices
    TEST: "paired_t", "wilcoxon", or None for description only.
    WILCOXON_METHOD: "permutation" for tied or zero differences when
    signs are exchangeable under the null. Choose "exact" only without
    zeros or tied absolute differences, or "asymptotic" for many nonzero
    differences. The test requires some nonzero differences.
    WILCOXON_ZERO_METHOD: "wilcox" drops zeros, "pratt" ranks them and
    drops their ranks, or "zsplit" divides zero ranks between signs.
    MISSING_PAIRS: "error" flags incomplete subjects. "complete_cases"
    restricts the figure and tests to subjects with every condition.
    ADJUST: "holm", "bonferroni", "fdr_bh", "fdr_by", or "none" for a
    single comparison. Prespecify choices before reviewing results.
"""
from pathlib import Path
import warnings


# ================= Editable configuration =================

INPUT = "example_data/paired.csv"
SEP = ","
ID_COL = "subject_id"
CONDITION_COL = "condition"
VALUE_COL = "value"
CONDITION_ORDER = ["Before", "After"]
MISSING_PAIRS = "error"

TEST = "paired_t"
COMPARISONS = [("After", "Before")]
ADJUST = "holm"
ALPHA = 0.05
DIAG_ALPHA = 0.05
WILCOXON_METHOD = "permutation"
WILCOXON_ZERO_METHOD = "wilcox"
DIFF_DECIMALS = None
N_RESAMPLES = 9999
RANDOM_SEED = 2026
BRACKET_STEP = 0.14
DOT_COLOR = "#007C83"
CONNECT_COLOR = "#9BA7AD"

POINT_SIZE = 25
CONNECT_WIDTH = 0.8
CONNECT_ALPHA = 0.72

OUTPUT_STEM = "figures/paired"
FORMATS = ("png", "pdf", "svg")
DPI = 300
FIGSIZE = (5.2, 4.4)
FONT_SIZE = 10
FONT_FAMILIES = ("Arial", "DejaVu Sans")
TITLE = "Paired response"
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


from scipy import stats
from statsmodels.stats.multitest import multipletests


def validate_comparisons(labels):
    supported = {"holm", "bonferroni", "fdr_bh", "fdr_by", "none"}
    if ADJUST not in supported or not 0 < ALPHA < 1 or not 0 < DIAG_ALPHA < 1:
        raise ValueError("Choose a supported ADJUST method and set ALPHA and DIAG_ALPHA between 0 and 1, exclusive.")
    if TEST is None and COMPARISONS:
        raise ValueError("Set COMPARISONS to [] when TEST is None.")
    if TEST is not None and not COMPARISONS:
        raise ValueError("List the prespecified contrasts in COMPARISONS.")
    if len(COMPARISONS) > 1 and ADJUST == "none":
        raise ValueError("Multiple comparisons require an adjustment method in ADJUST.")
    seen = set()
    for first, second in COMPARISONS:
        if first == second or first not in labels or second not in labels:
            raise ValueError(f"Invalid comparison between {first!r} and {second!r}. Use two distinct observed labels.")
        key = frozenset((first, second))
        if key in seen:
            raise ValueError(f"Duplicate comparison: {first!r}, {second!r}.")
        seen.add(key)


def adjust_results(rows):
    if not rows:
        return
    pvalues = np.array([row["p_raw"] for row in rows])
    if not np.isfinite(pvalues).all() or ((pvalues < 0) | (pvalues > 1)).any():
        raise ValueError("A test returned an invalid p-value. Check the samples and the chosen method.")
    adjusted = pvalues if ADJUST == "none" else multipletests(
        pvalues, alpha=ALPHA, method=ADJUST
    )[1]
    for row, value in zip(rows, adjusted):
        row.update(p_adjusted=value, adjustment=ADJUST, family_size=len(rows),
                   alpha=ALPHA, reject=bool(value <= ALPHA))


def resampling_method():
    if type(N_RESAMPLES) is not int or N_RESAMPLES < 1:
        raise ValueError("N_RESAMPLES must be a positive integer.")
    return stats.PermutationMethod(n_resamples=N_RESAMPLES, batch=256,
                                   rng=np.random.default_rng(RANDOM_SEED))


def annotate_comparisons(ax, rows, positions):
    if not rows:
        return
    low, high = ax.get_ylim()
    step = (high - low) * BRACKET_STEP
    for index, row in enumerate(rows):
        left, right = sorted(positions[label] for label in (row["first"], row["second"]))
        base = high + index * step
        top = base + 0.22 * step
        ax.plot([left, left, right, right], [base, top, top, base],
                linewidth=0.85, color="#333333", clip_on=False)
        name = "p" if ADJUST == "none" else f"p ({ADJUST})"
        ax.text((left + right) / 2, top + 0.06 * step,
                f"{name}={row['p_adjusted']:.3g}", ha="center", va="bottom", fontsize=8)
    ax.set_ylim(low, high + (len(rows) + 0.2) * step)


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


def paired_comparison(x, y, first, second):
    if TEST not in {"paired_t", "wilcoxon"}:
        raise ValueError("Choose None, paired_t, or wilcoxon for TEST.")
    differences = x - y
    used = differences
    if TEST == "wilcoxon" and DIFF_DECIMALS is not None:
        used = np.round(differences, DIFF_DECIMALS)
    ties = len(np.unique(np.abs(used))) < len(used)
    n_zero = int(np.count_nonzero(used == 0))
    if TEST == "paired_t":
        if np.ptp(used) == 0:
            raise ValueError("The paired differences have zero variance, so the paired t-test is undefined.")
        result = stats.ttest_rel(x, y, alternative="two-sided")
        ci = result.confidence_interval(confidence_level=0.95)
        ci_low, ci_high = ci.low, ci.high
        effect, effect_name = differences.mean(), "mean_paired_difference"
        p_method = "t_distribution"
    else:
        if WILCOXON_METHOD not in {"permutation", "exact", "asymptotic"}:
            raise ValueError("Choose permutation, exact, or asymptotic for WILCOXON_METHOD.")
        if WILCOXON_ZERO_METHOD not in {"wilcox", "pratt", "zsplit"}:
            raise ValueError("Choose wilcox, pratt, or zsplit for WILCOXON_ZERO_METHOD.")
        if n_zero == len(used):
            raise ValueError("All differences used in the Wilcoxon test are zero.")
        if WILCOXON_METHOD == "exact" and (ties or n_zero):
            raise ValueError("Exact Wilcoxon requires no zeros and no ties among absolute differences.")
        if WILCOXON_METHOD == "asymptotic" and len(used) - n_zero < 20:
            warnings.warn("The asymptotic Wilcoxon p-value may be inaccurate with few nonzero differences.")
        p_method = WILCOXON_METHOD
        method = resampling_method() if p_method == "permutation" else p_method
        result = stats.wilcoxon(used, alternative="two-sided",
                                zero_method=WILCOXON_ZERO_METHOD, method=method)
        ci_low, ci_high = np.nan, np.nan
        effect, effect_name = np.median(differences), "descriptive_median_paired_difference"
    row = {
        "first": first, "second": second, "n_pairs": len(differences), "test": TEST,
        "alternative": "two-sided", "p_method": p_method,
        "resamples_requested": N_RESAMPLES if p_method == "permutation" else "",
        "random_seed": RANDOM_SEED if p_method == "permutation" else "",
        "zero_method": WILCOXON_ZERO_METHOD if TEST == "wilcoxon" else "",
        "difference_round_decimals": DIFF_DECIMALS if TEST == "wilcoxon" else "",
        "n_zero_differences_test_input": n_zero, "absolute_ties_test_input": ties,
        "statistic": result.statistic, "p_raw": result.pvalue,
        "effect_name": effect_name, "effect": effect,
        "ci95_low_unadjusted": ci_low, "ci95_high_unadjusted": ci_high,
    }
    return row, differences, used


def main():
    data = read_table(INPUT, SEP, [ID_COL, CONDITION_COL, VALUE_COL])
    text_columns(data, [ID_COL, CONDITION_COL])
    numeric_columns(data, [VALUE_COL])
    if data.duplicated([ID_COL, CONDITION_COL]).any():
        raise ValueError("A subject and condition occur together more than once. Resolve technical replicates first.")
    labels = ordered(data[CONDITION_COL], CONDITION_ORDER)
    if len(labels) < 2:
        raise ValueError("At least two conditions are required.")
    validate_comparisons(labels)
    if MISSING_PAIRS not in {"error", "complete_cases"}:
        raise ValueError("Choose error or complete_cases for MISSING_PAIRS.")
    wide = data.pivot(index=ID_COL, columns=CONDITION_COL, values=VALUE_COL)[labels]
    incomplete = wide.isna().any(axis=1)
    if incomplete.any() and MISSING_PAIRS == "error":
        raise ValueError(f"{incomplete.sum()} subjects have incomplete conditions. Check the input or prespecified missing-pair policy.")
    if incomplete.any():
        warnings.warn(f"The plot and tests excluded {incomplete.sum()} subjects with incomplete conditions.")
        excluded_ids = wide.index[incomplete]
    wide = wide.loc[~incomplete]
    if len(wide) < 2:
        raise ValueError("At least two complete, independent pairs are required.")
    rows, diagnostics, all_differences = [], [], []
    for first, second in COMPARISONS:
        row, differences, used = paired_comparison(
            wide[first].to_numpy(), wide[second].to_numpy(), first, second
        )
        rows.append(row)
        name = f"{first} minus {second}"
        diagnostics.append(shapiro_row(differences, name))
        all_differences.append(pd.DataFrame({
            "unit_id": wide.index, "comparison": name, "first": first, "second": second,
            "difference": differences, "test_input_difference": used,
        }))
    adjust_results(rows)
    fig, ax = plt.subplots(figsize=FIGSIZE, layout="constrained")
    positions = np.arange(len(labels))
    ax.plot(positions, wide.to_numpy().T, color=CONNECT_COLOR,
            linewidth=CONNECT_WIDTH, alpha=CONNECT_ALPHA)
    ax.scatter(np.tile(positions, len(wide)), wide.to_numpy().ravel(), s=POINT_SIZE,
               color=DOT_COLOR, edgecolor="white", linewidth=0.55, zorder=3)
    ax.set_xticks(positions, labels)
    ax.set_title(f"{TITLE} (n={len(wide)} paired units)", fontweight="bold")
    ax.set_ylabel(Y_LABEL)
    annotate_comparisons(ax, rows, dict(zip(labels, positions)))
    save_figure(fig)
    complete = (wide.rename_axis(index=None, columns=None).stack().rename("value")
                .rename_axis(["unit_id", "condition"]).reset_index())
    save_table(complete, "complete_pairs")
    if incomplete.any():
        save_table(pd.DataFrame({"excluded_id": excluded_ids}), "excluded")
    if rows:
        save_table(pd.DataFrame(rows), "comparisons")
        save_table(pd.DataFrame(diagnostics), "difference_normality")
        save_table(pd.concat(all_differences, ignore_index=True), "differences")


if __name__ == "__main__":
    main()
