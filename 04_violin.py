"""Show estimated group densities with medians and interquartile ranges.

Density estimation requires at least two observations and variation
within each group. A group below KDE_N_FLAG (default 10) is flagged
because the estimated shape may be unstable. BW_METHOD accepts
"scott", "silverman", or a positive bandwidth factor. Inspect the
individual points when judging apparent peaks.

Input
    One row per independent biological unit, with a unique ID, a group, and
    a finite numeric outcome. Use the paired script for matched measurements.

Analysis choices
    TEST: None for a descriptive figure, "welch" for a mean difference with
    unequal variances allowed, "student" when equal variances are justified,
    or "mannwhitney" for a comparison of ranks between independent groups.
    For Mann–Whitney, a location-only interpretation requires similar group
    distribution shapes and spreads. MW_METHOD: "permutation" for small or
    tied samples when group labels are exchangeable, "exact" for untied data,
    or "asymptotic" for sufficiently large samples. Prespecify TEST and
    COMPARISONS based on the study design.
    ADJUST: "holm" or "bonferroni" for family-wise error, "fdr_bh" or "fdr_by"
    for false discovery rate, or "none" for a single comparison.

Diagnostics
    For t-tests, assess approximate normality within each group, especially
    with small samples. Inspect groupwise Q–Q plots and influential points.
    Shapiro–Wilk p < DIAG_ALPHA (default 0.05) flags departure. A larger
    p-value means no departure was detected. For Student's t-test,
    Brown–Forsythe p < DIAG_ALPHA or a variance ratio above
    VARIANCE_RATIO_FLAG (default 2.0) calls for review.
    These screening thresholds do not establish an assumption or choose a test.
"""
from pathlib import Path
import warnings


# ================= Editable configuration =================

INPUT = "example_data/independent.csv"
SEP = ","
ID_COL = "sample_id"
GROUP_COL = "group"
VALUE_COL = "value"
GROUP_ORDER = ["Control", "Low dose", "High dose"]

TEST = None
COMPARISONS = []
ADJUST = "holm"
ALPHA = 0.05
DIAG_ALPHA = 0.05
VARIANCE_RATIO_FLAG = 2.0
MW_METHOD = "permutation"
N_RESAMPLES = 9999
RANDOM_SEED = 2026
SHOW_DOTS = True
JITTER = 0.12
BRACKET_STEP = 0.14
PALETTE = ("#5B6473", "#007C83", "#B65331")
BW_METHOD = "scott"
KDE_N_FLAG = 10

POINT_SIZE = 22
POINT_ALPHA = 0.9

VIOLIN_WIDTH = 0.72

OUTPUT_STEM = "figures/violin"
FORMATS = ("png", "pdf", "svg")
DPI = 300
FIGSIZE = (5.4, 4.6)
FONT_SIZE = 10
FONT_FAMILIES = ("Arial", "DejaVu Sans")
TITLE = "Group densities"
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


def draw_groups(ax, values, summary, positions, colors):
    for group, label in zip(values, summary["group"]):
        if len(group) < 2 or np.ptp(group) == 0:
            raise ValueError(f"Group {label} needs at least two observations with variation for KDE. A box plot can display this group.")
        if len(group) < KDE_N_FLAG:
            warnings.warn(f"Group {label} has fewer observations than KDE_N_FLAG. The estimated density may be unstable.")
    artists = ax.violinplot(values, positions=positions, widths=VIOLIN_WIDTH,
                            showextrema=False, bw_method=BW_METHOD)
    for artist, color in zip(artists["bodies"], colors):
        artist.set_facecolor(color)
        artist.set_edgecolor(color)
        artist.set_alpha(0.26)
    for pos, group in zip(positions, values):
        q1, median, q3 = np.quantile(group, [0.25, 0.50, 0.75])
        ax.vlines(pos, q1, q3, color="#22262B", linewidth=2.2, zorder=4)
        ax.scatter(pos, median, s=24, color="white", edgecolor="#22262B", zorder=5)


def compare_groups(groups):
    rows, variance_rows = [], []
    if TEST not in {None, "welch", "student", "mannwhitney"}:
        raise ValueError("Choose None, welch, student, or mannwhitney for TEST.")
    for first, second in COMPARISONS:
        x, y = groups[first], groups[second]
        if min(len(x), len(y)) < 2:
            raise ValueError(f"Each of {first} and {second} needs at least two independent units.")
        vx, vy = np.var(x, ddof=1), np.var(y, ddof=1)
        ratio = max(vx, vy) / min(vx, vy) if min(vx, vy) > 0 else np.nan
        levene = (stats.levene(x, y, center="median") if min(len(x), len(y)) >= 3
                  and min(vx, vy) > 0 else None)
        bf_w = levene.statistic if levene is not None else np.nan
        bf_p = levene.pvalue if levene is not None else np.nan
        variance_rows.append({
            "first": first, "second": second, "var_first": vx, "var_second": vy,
            "variance_ratio": ratio, "variance_ratio_flag_at": VARIANCE_RATIO_FLAG,
            "diagnostic_alpha": DIAG_ALPHA, "brown_forsythe_W": bf_w,
            "brown_forsythe_p": bf_p,
            "ratio_flag": ratio > VARIANCE_RATIO_FLAG if np.isfinite(ratio) else "",
            "brown_forsythe_flag": bf_p < DIAG_ALPHA if np.isfinite(bf_p) else "",
        })
        ties = len(np.unique(np.r_[x, y])) < len(x) + len(y)
        if TEST == "mannwhitney":
            if MW_METHOD not in {"permutation", "exact", "asymptotic"}:
                raise ValueError("Choose permutation, exact, or asymptotic for MW_METHOD.")
            if np.ptp(np.r_[x, y]) == 0:
                raise ValueError("All values are identical. The rank test has no variation to work with.")
            if MW_METHOD == "exact" and ties:
                raise ValueError("Exact Mann–Whitney requires no tied values. Check the prespecified method.")
            if MW_METHOD == "asymptotic" and min(len(x), len(y)) < 10:
                warnings.warn("The asymptotic Mann–Whitney p-value may be inaccurate with small samples.")
            method = resampling_method() if MW_METHOD == "permutation" else MW_METHOD
            result = stats.mannwhitneyu(x, y, alternative="two-sided", method=method)
            effect = 2 * result.statistic / (len(x) * len(y)) - 1
            effect_name = "rank_biserial_first_vs_second"
            ci_low, ci_high = np.nan, np.nan
            p_method = MW_METHOD
        else:
            if min(vx, vy) <= 0:
                raise ValueError("At least one group has zero sample variance. Check the measurements and prespecified analysis.")
            result = stats.ttest_ind(x, y, equal_var=(TEST == "student"),
                                     alternative="two-sided")
            effect, effect_name = x.mean() - y.mean(), "mean_first_minus_second"
            ci = result.confidence_interval(confidence_level=0.95)
            ci_low, ci_high = ci.low, ci.high
            p_method = "t_distribution"
        rows.append({
            "first": first, "second": second, "n_first": len(x), "n_second": len(y),
            "test": TEST, "alternative": "two-sided", "p_method": p_method,
            "resamples_requested": N_RESAMPLES if p_method == "permutation" else "",
            "random_seed": RANDOM_SEED if p_method == "permutation" else "",
            "ties_present": ties, "statistic": result.statistic, "p_raw": result.pvalue,
            "effect_name": effect_name, "effect": effect,
            "ci95_low_unadjusted": ci_low, "ci95_high_unadjusted": ci_high,
        })
    adjust_results(rows)
    return rows, variance_rows


def main():
    if not VARIANCE_RATIO_FLAG >= 1:
        raise ValueError("VARIANCE_RATIO_FLAG must be at least 1.")
    data = read_table(INPUT, SEP, [ID_COL, GROUP_COL, VALUE_COL])
    text_columns(data, [ID_COL, GROUP_COL])
    numeric_columns(data, [VALUE_COL])
    if data[ID_COL].duplicated().any():
        raise ValueError("Independent groups require one row per experimental unit. Check the ID column.")
    labels = ordered(data[GROUP_COL], GROUP_ORDER)
    validate_comparisons(labels)
    groups = {
        label: data.loc[data[GROUP_COL] == label, VALUE_COL].to_numpy()
        for label in labels
    }
    values = list(groups.values())
    rows, variance_rows = compare_groups(groups)
    summary = pd.DataFrame({
        "group": labels, "n": [len(v) for v in values],
        "mean": [np.mean(v) for v in values], "median": [np.median(v) for v in values],
        "sd": [np.std(v, ddof=1) if len(v) > 1 else np.nan for v in values],
        "sem": [stats.sem(v, ddof=1) if len(v) > 1 else np.nan for v in values],
    })
    fig, ax = plt.subplots(figsize=FIGSIZE, layout="constrained")
    positions = np.arange(len(labels))
    colors = [PALETTE[i % len(PALETTE)] for i in positions]
    draw_groups(ax, values, summary, positions, colors)
    if SHOW_DOTS:
        rng = np.random.default_rng(RANDOM_SEED)
        for pos, group, color in zip(positions, values, colors):
            offsets = rng.uniform(-JITTER, JITTER, len(group))
            ax.scatter(pos + offsets, group, s=POINT_SIZE, color=color, edgecolor="white",
                       linewidth=0.55, alpha=POINT_ALPHA, zorder=3)
    ax.set_xticks(positions, [f"{name}\n(n={len(groups[name])})" for name in labels])
    ax.set_title(TITLE, fontweight="bold", pad=11)
    ax.set_ylabel(Y_LABEL)
    annotate_comparisons(ax, rows, dict(zip(labels, positions)))
    save_figure(fig)
    save_table(summary, "summary")
    save_table(pd.DataFrame([shapiro_row(v, label) for label, v in groups.items()]),
               "normality")
    if rows:
        save_table(pd.DataFrame(rows), "comparisons")
        save_table(pd.DataFrame(variance_rows), "variance_diagnostics")


if __name__ == "__main__":
    main()
