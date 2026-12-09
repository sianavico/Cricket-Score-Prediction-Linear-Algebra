# Validation

The full standalone workflow completed successfully using the included, unmodified innings.csv, with non-interactive plotting. All assertions in the original numerical workflow passed, including QR reconstruction, coefficient agreement, training scaling checks, and manual metric comparisons with scikit-learn.

- Dataset: 400 rows, 16 required columns, no missing values.
- Train/test split: 320/80; seed 672 preserved.
- Model test RMSE: 17.796807 runs; baseline RMSE: 30.216304 runs.
- Generated output files: 23, including saved model arrays and all charts/tables.
- No player-analysis source or combined report included.
- Original numerical methods retained. Portfolio edits change names/paths, add CLI plotting control and dataset checks, and remove assignment-specific group settings while retaining the derived seed.
- No automated dependency installation or Windows launcher execution was tested. Full analysis executed on Linux with the versions below; requirements allow compatible version ranges rather than freezing this environment.

Python: 3.12.16

- numpy: 2.3.5
- pandas: 2.2.3
- matplotlib: 3.10.8
- seaborn: 0.13.2
- sklearn: 1.8.0
