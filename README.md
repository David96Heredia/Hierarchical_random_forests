# Hierarchical Random Forests

The Ranger R package source is in [`ranger/`](./ranger/). It adds
hierarchical predictor groups selected by a categorical activation variable.
The package README and help page describe the feature and its usage.

## Development

From this repository root, load the local package with:

```r
devtools::load_all("ranger")
```

Run the package tests with:

```r
devtools::test("ranger")
```

To install the local package into an R library:

```r
install.packages("ranger", repos = NULL, type = "source")
```

## GitHub Actions analyses

Run **Actions → Hierarchical analysis runs → Run workflow** to execute the
three-regime shared-X1 analysis, the g-Sobol analysis, or both. The quick
profile runs a small smoke-test configuration; choose the full profile for the
script's full simulation settings. The generated plots and `.RData` files are
available as the `hierarchical-analysis-results` workflow artifact.

The **Test ad-hoc model 1** workflow compares the classical and hierarchical
bootstrap-imputed fits, the projected hierarchical fit, and separate
regime-specific forests across all sample sizes (20 through 1280). The full
profile runs 10 repeats; use the quick profile for a one-repeat smoke test.
Each run uploads its plots and result tables plus the four method fits from the
last repeat at each EDsize as a separate artifact.

The **Test g-Sobol models** and **Test dependent Benard models** workflows run
the same four-method comparison across each script's sample sizes, with a
10-repeat full profile and one-repeat quick profile. Each workflow uploads its
plots, CSV results, and final-repeat fits per EDsize as an artifact.

The package declares GPL-3; the C++ core retains its upstream MIT notices.
