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
regime-specific forests. Run it by sample-size batch (`small`, `medium`,
`large`, or `largest`) and repeat batch (`1-10`, `11-20`, or `21-30`) so the
full experiment can be split into smaller workflow runs; each run uploads its
own results artifact. Use the quick profile to smoke-test the selected batch
before running it with the full repeat count.

The package declares GPL-3; the C++ core retains its upstream MIT notices.
