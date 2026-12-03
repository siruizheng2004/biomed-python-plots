# Python Plotting Scripts for Biomedical Research

Thirteen standalone Python scripts, one plot per file. Each script starts with its input requirements, statistical assumptions, and available methods. The editable configuration follows. The nine CSV files in `example_data/` contain simulated data for practice.

## Quick start

Use Python 3.11 or later. Open a terminal in the extracted `biomed_python_plots` directory and run:

```bash
python -m pip install -r requirements.txt
python 02_bar_mean_sem.py
```

The example writes `figures/bar_mean_sem.png`, `.pdf`, and `.svg`, together with CSV files for the group summary, comparisons, normality diagnostics, and variance diagnostics. Each script can run independently after its Python dependencies are installed.

1. Open the desired script and edit its **Editable configuration** section. Set `INPUT` and the input column names. Use `SEP = ","` for CSV or `SEP = "\t"` for TSV.
2. Update group or condition order, axis labels and units, and `OUTPUT_STEM`. Paths can be absolute or relative to the script's directory. Use a new output stem for a new analysis so the files from each run stay together.
3. Prespecify the statistical test, comparison set, and correction method based on the study design. For example, use `COMPARISONS = [("Treatment", "Control")]`. In scripts with optional group tests, use `TEST = None` and `COMPARISONS = []` for a descriptive plot.

Input files use UTF-8 and a header row with distinct, nonempty column names. Use stable IDs. Leading zeros in IDs are preserved. Required numeric columns must contain finite values. Decide how to handle missing values and values below detection limits before preparing the input.

Default figure formats are PNG at 300 dpi, PDF, and SVG with editable text. Configure `FORMATS` to include any of `"png"`, `"pdf"`, `"svg"`, and `"tiff"`. `FIGSIZE` is width and height in inches. `DPI` controls the raster resolution. For labels that need different character coverage, put a suitable installed font first in `FONT_FAMILIES`.

## What you can change through configuration

For a supported analysis, edit **Editable configuration** and run the script. Input paths, column names, group order, supported statistical methods and thresholds, output formats, and common appearance settings are specified there. The lower **Plotting and analysis** section reads those settings and implements the analysis.

- **New data in the supported schema.** Set the path and column names. For group comparisons, use the labels from your data in `COMPARISONS`. Where available, set the order to `None` to follow the input order, or list all of the observed categories explicitly.
- **Different input layout.** Prepare a CSV or TSV in the schema listed below. For example, reshape a wide before/after sheet to one row per subject and condition for the paired plot.
- **A method beyond the listed choices.** Use the corresponding analysis workflow or extend the script. For example, the line script shows time-specific means and SEM. A group-by-time mixed-effects model is a separate analysis.
- **Appearance.** `FONT_SIZE`, `FIGSIZE`, colors, and common mark settings are configurable. Some design details, such as the exact placement of volcano annotations, are part of the plotting implementation.

## Script and input guide

| Script | Example file and required input | Figure and key options |
|---|---|---|
| `01_volcano.py` | `volcano.csv`. One row per feature with `feature,log2_fc,p_raw` or an adjusted p-value column. | Volcano plot. Apply BH or BY to raw p-values, or use values already adjusted upstream. |
| `02_bar_mean_sem.py` | `independent.csv`. One row per independent unit with `sample_id,group,value`. | Mean ± SEM with individual observations. The example uses two prespecified Welch comparisons and Holm correction. |
| `03_box.py` | `independent.csv`. Same schema as the group bar plot. | Median, quartiles, whiskers, and individual observations. Independent-group tests are optional. |
| `04_violin.py` | `independent.csv`. Same schema as the group bar plot. | Estimated densities with medians, IQRs, and individual observations. Set the KDE bandwidth and optionally enable independent-group tests. |
| `05_paired.py` | `paired.csv`. One row per subject and condition with `subject_id,condition,value`. | Subject-level connections. Choose paired t, Wilcoxon signed-rank, or description only. |
| `06_line_sem.py` | `timecourse.csv`. One row per unit and time with `subject_id,group,time,value`. | Descriptive mean ± SEM by time. Choose a longitudinal or independent design, with error bars or a ribbon. |
| `07_pie.py` | `pie.csv`. One row per category with `category,count`. | Shares of one common denominator, with counts and proportions. |
| `08_pca.py` | `pca.csv`. One row per sample with `sample_id`, optional `group`, and numeric feature columns. | PC1/PC2 with scores, explained variance, and feature weights. Choose feature standardization or centering only. |
| `09_heatmap.py` | `heatmap.csv`. One row per feature with `feature` and numeric sample columns. | Optional row z-scores, clustering on either axis, and the displayed matrix as CSV. |
| `10_scatter_correlation.py` | `correlation.csv`. One row per independent paired measurement with `sample_id,marker_a,marker_b`. | Pearson or Spearman correlation with a choice of p-value methods. The example uses Spearman with permutation. |
| `11_stacked_bar.py` | `stacked.csv`. One row per group and category with `group,category,count`. | Absolute values or within-group percentages. Group totals are displayed by default. |
| `12_histogram.py` | `independent.csv`. One numeric `value` per row, with optional `group`. | Histograms with shared bin edges and Shapiro–Wilk diagnostics. Choose binning and count or density. |
| `13_qq.py` | `independent.csv`. Same schema as the histogram. | Normal Q–Q panels and Shapiro–Wilk diagnostics. Use group values, paired differences, or appropriate model residuals. |

## Statistical assumptions and interpretation

### Experimental units, SEM, and normality

Independence comes from the sampling, randomization, and measurement design. Technical replicates, fields from the same animal, and cells from the same donor may require prespecified aggregation to the experimental unit or a hierarchical analysis.

SEM is the sample standard deviation, calculated with denominator `n−1`, divided by `sqrt(n)`. It describes the precision of the estimated mean. Individual points or SD show the spread of measurements. The group bar chart needs at least two units per group to calculate SEM. The time-course script displays the mean alone for cells with `n = 1`. A descriptive mean ± SEM can be plotted for nonnormal data. Distributional assumptions apply to any chosen test.

For independent t-tests, inspect the distribution in each group. For a paired t-test, inspect the within-pair differences. Use appropriate residuals when diagnosing a model. In a normal Q–Q plot, points following the line without sustained curvature, substantial tail departure, or isolated influential points support approximate normality when consistent with the measurement process. The scripts report Shapiro–Wilk for nonconstant data with `3 <= n <= 5000`. At the default `DIAG_ALPHA = 0.05`, `p < 0.05` flags a departure and `p >= 0.05` means none was detected. Small samples have limited power and large samples may flag slight deviations. The configured test stays fixed when diagnostics are reported. [SciPy Shapiro–Wilk](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.shapiro.html)

### Independent and paired comparisons

| Method | Conditions and interpretation |
|---|---|
| `welch` | Two independent groups and a mean-difference question. Allows unequal variances. With small samples, pay particular attention to groupwise normality and influential observations. |
| `student` | The same mean-difference question with equal population variances justified by the design and data. The median-centered Levene test (Brown–Forsythe) at `p < DIAG_ALPHA` or a sample variance ratio above `VARIANCE_RATIO_FLAG` (default 2.0) prompts review. Larger diagnostic p-values leave the equal-variance assumption unresolved. |
| `mannwhitney` | Independent groups with rankable outcomes. A location-only interpretation requires similar distribution shape and spread. Use `MW_METHOD = "permutation"` for small or tied samples when label exchangeability holds. Use `"exact"` only without ties, or `"asymptotic"` for sufficiently large samples. The script warns if either group has fewer than 10 observations in asymptotic mode. |
| `paired_t` | Genuine repeated or matched measurements with independent pairs. Within-pair differences should be approximately normal, particularly in small samples. The reported difference is the first condition minus the second in each comparison tuple. |
| `wilcoxon` | Independent pairs with differences approximately symmetric about their center. The null is symmetry about zero. Inspect the two sides of the difference distribution. Choose `"permutation"` when ties or zeros matter, `"exact"` only with no zero differences or tied absolute differences, or `"asymptotic"` for sufficiently many nonzero differences. The script warns below 20 nonzero differences in asymptotic mode. Set any rounding via `DIFF_DECIMALS` using actual measurement precision. The reported median difference is descriptive. |

See the [SciPy independent t-test](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_ind.html), [Levene test](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.levene.html), [Mann–Whitney U test](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.mannwhitneyu.html), [paired t-test](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_rel.html), and [Wilcoxon signed-rank test](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.wilcoxon.html).

The box plot shows Q1–Q3, with whiskers reaching the furthest observations within the default 1.5 × IQR limits. For a violin, use at least two observations per group with some variation. Values below `KDE_N_FLAG` (default 10) trigger a density-stability warning. Tune `BW_METHOD` using `"scott"`, `"silverman"`, or a positive bandwidth factor and check the individual observations.

The paired script defaults to `MISSING_PAIRS = "error"`. With prespecified `"complete_cases"`, the plot and tests share the same subjects who have all displayed conditions, and exclusions are exported. To make a Q–Q plot of paired differences, set `INPUT = "figures/paired_differences.csv"`, `GROUP_COL = "comparison"`, and `VALUE_COL = "difference"` in `13_qq.py`.

### Multiplicity and volcano plots

- **Group or paired tests.** All comparisons in `COMPARISONS` form one prespecified family. Choose `holm` (default) or `bonferroni` to control family-wise error, `fdr_bh` or `fdr_by` to control false discovery rate, or `none` for a single contrast. If comparisons across plots or outcomes belong to one family, combine their raw p-values before adjusting. The table flags adjusted p-values at or below `ALPHA` (default 0.05) and reports the raw p-values, effect sizes, and sample sizes. The t-test confidence intervals are unadjusted 95% intervals for individual comparisons. Brackets report adjusted p-values, or raw p-values with `none`. [statsmodels multiple-testing correction](https://www.statsmodels.org/stable/generated/statsmodels.stats.multitest.multipletests.html)
- **Permutation methods.** Prespecify the seed and requested resamples. The relevant units must be exchangeable under the null: group labels, paired difference signs, or the assignment of X/Y pairings. SciPy can enumerate the full permutation space when small enough.
- **Volcano plot with raw p-values.** Set `P_INPUT = "raw"` and point `P_COL` to the raw p-value column for the full upstream test family. Choose `RAW_ADJUST = "bh"` for independent or suitable positively dependent tests, or `"by"` to allow arbitrary dependence.
- **Volcano plot with adjusted p-values.** Set `P_INPUT = "adjusted"` and point `P_COL` to the adjusted column. For example, use `P_COL = "padj"` and `UPSTREAM_ADJUST_LABEL = "BH"` for BH-adjusted input. Set the label to the actual upstream method, such as `"BY"`, `"Holm"`, or `"Bonferroni"`, when applicable. The plot uses the supplied adjusted values directly. The example color rule combines adjusted `p <= 0.05` and `|log2FC| >= 1`. Values below `P_FLOOR`, including zeros from upstream rounding or underflow, are floored only for plotting and flagged in the CSV. [SciPy false discovery control](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.false_discovery_control.html)

### Correlation, longitudinal summaries, and multivariate plots

- **Correlation.** Pearson measures linear association. Its analytical p-value uses independent units and a bivariate normal null model. Separate marginal normality checks cannot establish joint normality. Inspect nonlinearity, clusters, and influential observations. Spearman measures monotonic association, and SciPy cautions about asymptotic p-values at `n <= 500`. For either coefficient, the permutation option requires exchangeable pairings under the null of independence. A run analyzes one variable pair. Adjust the raw p-values together when several pairs form a test family. [SciPy Pearson](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.pearsonr.html) · [SciPy Spearman](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.spearmanr.html)
- **Time course.** Longitudinal mode allows a unit to recur across time, within the same group. Independent mode requires a distinct unit ID per row. A missing group–time combination breaks that group's line where other groups have data at the same time. A partially observed time point uses the units measured at that time, so consider whether missingness affects the mean. Group-by-time inference requires a separate model suited to the design.
- **PCA.** Use at least three uniquely identified samples, two nonconstant features, and a centered matrix with rank at least two. Standardization is appropriate when features have different scales and should enter with unit variance. Centering alone preserves the relative feature variances for interpretation. Check batch effects and influential samples before fitting. PC signs can flip, and visible group separation is exploratory. [scikit-learn PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html)
- **Heatmap.** Heatmap examples put features in rows and samples in columns. Row z-scores need variable rows and show relative values within each feature. Correlation distance requires variability within each vector being clustered, and Ward linkage uses Euclidean distance. Clustering changes the display order. [SciPy linkage](https://docs.scipy.org/doc/scipy/reference/generated/scipy.cluster.hierarchy.linkage.html)
- **Composition.** Categories must be mutually exclusive and cover the relevant denominator. Pie charts describe one whole. Percentage stacks normalize within each bar and can show unequal denominators alongside the shares. Set `MISSING_COMBINATIONS = "zero"` only when the absent combinations represent real zeros. Formal composition comparisons should account for the experimental units, totals, and repeated measurements.

## Validation

All 13 scripts were run with the supplied examples and exported PNG, PDF, and SVG. The checks included SEM, Welch tests and Holm adjustment, pairing by subject ID, volcano p-value handling, Spearman coefficients, composition totals, and selected configuration and invalid-input cases.

Validated with Python 3.14.6, NumPy 2.4.6, pandas 3.0.3, SciPy 1.18.0, Matplotlib 3.11.0, statsmodels 0.14.6, and scikit-learn 1.9.0.
