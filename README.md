# Cricket Score Prediction

Predicting a cricket innings' final total from its **10-over match state** using linear regression and comparing three ways to solve the same least-squares problem.

**Author:** Asad Ali · BS Computer Science, FAST–NUCES Islamabad  
**Stack:** Python, NumPy, pandas, Matplotlib, seaborn, scikit-learn

This standalone project presents the score-prediction work from a university linear algebra assignment. It keeps the original numerical methods and random seed, with clearer filenames, dataset validation, and non-interactive plotting for straightforward reruns.

## What it demonstrates

- Turning cricket records into a numerical feature matrix.
- Detecting exact column dependencies and avoiding the dummy-variable trap.
- Splitting data before scaling to keep test information out of preprocessing.
- Solving least squares with normal equations, manual modified Gram–Schmidt QR, and manual batch gradient descent.
- Comparing against scikit-learn and a simple run-rate projection.
- Measuring prediction error and examining residuals and model coefficients.

## Quick start

Use Python 3.11 or newer. Extract or clone the entire project, then open a terminal inside its folder.

```sh
python -m venv .venv
```

Activate the environment on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Or on Linux/macOS:

```sh
source .venv/bin/activate
```

Install dependencies and run:

```sh
python -m pip install -r requirements.txt
python score_prediction.py
```

If PowerShell blocks activation, use the environment's Python directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe score_prediction.py
```

The dataset is included. No API key or separate cricket-data download is required. Figures are saved automatically without opening windows. To also display plot windows:

```sh
python score_prediction.py --show-plots
```

Close each plot window to continue in interactive mode. A Windows launcher, `run-Windows.bat`, is provided for use after dependencies are installed; it uses the Python available in your current environment.

## Dataset

`data/innings.csv` contains **400 innings records and 16 columns**, supplied with the original course project. The original submission describes these as IPL 2008–2015 records from a supplied Cricsheet-based data pack; no additional data has been downloaded or substituted for this edition. The CSV does not itself provide a license or explain how the course subset was produced.

| Columns | Purpose |
| --- | --- |
| `runs_10`, `wkts_10` | Runs and wickets after 10 overs |
| `fours_10`, `sixes_10`, `dots_10`, `extras_10`, `runs_last3` | Additional 10-over batting-state features |
| `won_toss` | Toss indicator |
| `period` | Categorical period: early, middle, late |
| `crr_10` | Run rate; used for the baseline, excluded from fitted features because it duplicates `runs_10 / 10` |
| `final_total` | Prediction target |
| `match_id`, `date`, `batting_team`, `bowling_team`, `venue` | Metadata excluded from the fitted feature matrix |

**This model uses more than the 10-over score alone.** Its fitted input has eight numerical features and two period indicators, plus an intercept. It trains and evaluates on historical records; it is not a live scoring service or a one-number interactive predictor.

## Methods

1. Inspect missing values, correlations, and column dependencies.
2. Make a reproducible 80/20 random train/test split using seed **672**.
3. Standardize features using training means and standard deviations only.
4. Fit the same linear regression using:
   - **Normal equations:** solve the linear system without explicitly forming an inverse.
   - **QR:** implement modified Gram–Schmidt and triangular back substitution manually.
   - **Gradient descent:** implement batch updates, convergence checks, and a divergence threshold.
5. Compare coefficients and test MSE, RMSE, MAE, and R² against scikit-learn.
6. Compare with a simple projection: `20 × crr_10`, equivalent to doubling the 10-over score.
7. Check residual orthogonality, plot diagnostics, and convert slopes back to original units.

The gradient-descent experiment deliberately includes a learning rate above the stability boundary. A reported divergent run is expected. Raw-feature gradient descent may reach the iteration limit, illustrating why scaling matters.

## Results on the included dataset

The split contains 320 training innings and 80 test innings. Values below are from the packaged run, not a guarantee of performance on new matches.

| Method | Test RMSE (runs) | Test MAE (runs) | Test R² |
| --- | ---: | ---: | ---: |
| Normal equations | 17.80 | 14.41 | 0.593 |
| Manual QR | 17.80 | 14.41 | 0.593 |
| Manual gradient descent | 17.80 | 14.41 | 0.593 |
| scikit-learn | 17.80 | 14.41 | 0.593 |
| Simple run-rate projection | 30.22 | 25.08 | -0.173 |

![Predictions and residuals](results/diagnostics_diagnostics.png)

## Files and outputs

| Path | Contents |
| --- | --- |
| `score_prediction.py` | Complete training, comparison, and diagnostic workflow |
| `data/innings.csv` | Input dataset |
| `requirements.txt` | Runtime dependencies; Jupyter is not required |
| `results/` | Generated CSV tables, PNG/PDF figures, summary, and saved model arrays |
| `VALIDATION.md` | Checks performed for this standalone package |

Rerunning overwrites corresponding files under `results/`. `model_arrays.npz` stores QR coefficients, feature names, scaling statistics, and split indices. Outputs from a real run on the included dataset are provided for inspection.

## Interpretation and limits

The three solvers aim for the same least-squares fit; they are not three different model families. Better numerical agreement does not automatically mean a better cricket forecasting model. This evaluation uses a random split, not a chronological future-season test. Coefficients describe conditional associations rather than causal effects, and linear predictions are not constrained to cricket-valid totals. Timings vary by machine.

No results from the separate player-analysis work or combined assignment report are included. No new open-source license has been assigned to the project or supplied dataset. The original submission acknowledged ChatGPT assistance in code/report preparation; this packaging also used AI assistance.
