# CRICKET SCORE PREDICTION
# Standalone portfolio edition | Asad Ali | Reproducible seed: 672
# IPL 2008-2015. Multiple linear regression, ordinary least squares, three solvers.
# Run from this folder with data/innings.csv available.
# Each task prints its results and saves tables and figures under results/.


# IMPORT LIBRARIES
from pathlib import Path  # File locations only; numerical work uses allowed libraries.
from time import perf_counter
import argparse
import numpy as np
import pandas as pd
parser = argparse.ArgumentParser(description='Compare least-squares solvers for cricket innings prediction.')
parser.add_argument('--show-plots', action='store_true', help='Display plot windows as well as saving figures.')
args = parser.parse_args()
import matplotlib
if not args.show_plots:
    matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression  # Comparison only
from sklearn import metrics as sk_metrics  # Verification only


# REPRODUCIBLE RANDOM SEED
SEED = 672
np.random.seed(SEED)

# INPUT AND OUTPUT PATHS ARE RELATIVE TO THIS SCRIPT
BASE = Path(__file__).resolve().parent
DATA = BASE / 'data'
OUT = BASE / 'results'
OUT.mkdir(exist_ok=True)

# SET THE APPEARANCE OF ALL GRAPHS
sns.set_theme(style='whitegrid', palette=['#146b67', '#d79032', '#425b76', '#bb4b50'])
plt.rcParams.update({'figure.dpi': 110, 'savefig.dpi': 180, 'axes.spines.top': False,
                     'axes.spines.right': False, 'font.size': 10})
print(f'Cricket Score Prediction | SEED={SEED}')


# HELPER: SAVE AND DISPLAY A GRAPH
def show_save(name):
    plt.tight_layout()
    plt.savefig(OUT / f'{name}.png', bbox_inches='tight')
    plt.savefig(OUT / f'{name}.pdf', bbox_inches='tight')
    if args.show_plots:
        plt.show()
    plt.close()


# HELPER: SAVE AND PRINT A RESULTS TABLE
def show_table(table, name):
    table.to_csv(OUT / f'{name}.csv')
    print('\n' + name + '\n' + table.to_string())

# ========================================================================
# PREPARE THE INNINGS
# ========================================================================
# The target is the actual final score. Identifiers are never model inputs.
# Three period indicators sum to one, duplicating the intercept. Also,
# crr_10 = runs_10 / 10. Both traps are exact column dependencies.
# We demonstrate them on RAW data before splitting/standardizing.


# LOAD THE INNINGS DATA AND INSPECT ITS SIZE, STATISTICS AND MISSING VALUES
data_file = DATA / 'innings.csv'
if not data_file.is_file():
    raise SystemExit(f'Missing dataset: {data_file}. Restore data/innings.csv from the project ZIP.')
df = pd.read_csv(data_file)
required_columns = {'match_id', 'date', 'batting_team', 'bowling_team', 'venue',
                    'runs_10', 'wkts_10', 'fours_10', 'sixes_10', 'dots_10',
                    'extras_10', 'runs_last3', 'crr_10', 'won_toss', 'period', 'final_total'}
missing_columns = sorted(required_columns - set(df.columns))
if missing_columns:
    raise SystemExit('Dataset is missing columns: ' + ', '.join(missing_columns))
print('Original shape:', df.shape)
show_table(df.describe(include='all').T, 'data_summary_statistics')
show_table(df.isna().sum().to_frame('missing'), 'data_missing_values')

# REMOVE INNINGS WITHOUT A COMPLETE 10-OVER STATE
state_columns = ['runs_10', 'wkts_10', 'crr_10', 'fours_10', 'sixes_10',
                 'dots_10', 'extras_10', 'runs_last3']
clean = df.dropna(subset=state_columns).copy()
removed = len(df) - len(clean)
print('Removed rows:', removed,
      '| Missing 10-over states represent innings all out before 10 overs.')

# DROP IDENTIFIER COLUMNS THAT MUST NOT BE USED AS FEATURES
identifiers = ['match_id', 'date', 'batting_team', 'bowling_team', 'venue']
work = clean.drop(columns=identifiers)

# SELECT NUMERICAL FEATURES AND ENCODE THE PERIOD CATEGORIES
numeric_features = ['runs_10', 'wkts_10', 'fours_10', 'sixes_10',
                    'dots_10', 'extras_10', 'runs_last3', 'won_toss']
period = pd.Categorical(work['period'], categories=['early', 'middle', 'late'])
dummies = pd.get_dummies(period, prefix='period', dtype=float)
dummies.index = work.index

# DEMONSTRATE THE DUMMY-VARIABLE TRAP USING ALL THREE PERIOD INDICATORS
raw_numeric = work[numeric_features].to_numpy(float)
raw_all_dummies = np.column_stack([np.ones(len(work)), raw_numeric, dummies.to_numpy()])
sv_dummy = np.linalg.svd(raw_all_dummies, compute_uv=False)[-1]

# KEEP ONLY TWO PERIOD INDICATORS TO REMOVE THE FIRST DEPENDENCY
features = pd.concat([work[numeric_features], dummies[['period_middle', 'period_late']]], axis=1)
# Put crr next to runs, with only two indicators: the second independent trap.

# DEMONSTRATE THE SECOND DEPENDENCY: RUN RATE DUPLICATES RUNS SCORED
raw_with_crr = np.column_stack([np.ones(len(work)), work['runs_10'], work['crr_10'],
                               work[numeric_features[1:]], dummies[['period_middle', 'period_late']]])
sv_crr = np.linalg.svd(raw_with_crr, compute_uv=False)[-1]

# CHECK THAT THE CORRECTED DESIGN MATRIX HAS NO EXACT COLUMN DEPENDENCY
raw_good = np.column_stack([np.ones(len(work)), features.to_numpy(float)])
sv_good = np.linalg.svd(raw_good, compute_uv=False)[-1]
print('Smallest singular value: all 3 dummies:', sv_dummy)
print('Smallest singular value: runs and crr:', sv_crr)
print('Smallest singular value: corrected matrix:', sv_good)
# Correlations use all cleaned data as the requested descriptive audit, not to select features.

# SEPARATE THE ACTUAL FINAL SCORE AND CALCULATE FEATURE CORRELATIONS
target = work['final_total'].to_numpy(float)
corr_target = features.corrwith(work['final_total']).rename('correlation')
show_table(corr_target.to_frame(), 'data_target_correlations')
feature_corr = features.corr()
show_table(feature_corr, 'data_feature_correlations')

# DRAW THE FEATURE CORRELATION HEATMAP
plt.figure(figsize=(9, 7))
sns.heatmap(feature_corr, cmap='BrBG', center=0, vmin=-1, vmax=1,
            annot=True, fmt='.2f', annot_kws={'fontsize': 7})
plt.title('Features that move together')
plt.xlabel('Feature'); plt.ylabel('Feature')
show_save('data_heatmap')


# SPLIT THE DATA INTO TRAINING AND TEST SETS
# Split row indices ONCE so targets, raw features and TV rates remain aligned.
train_idx, test_idx = train_test_split(np.arange(len(work)), test_size=0.2, random_state=SEED)
F = features.to_numpy(float)
train_raw, test_raw = F[train_idx], F[test_idx]

# STANDARDIZE FEATURES USING ONLY THE TRAINING MEAN AND STANDARD DEVIATION
mean_train = train_raw.mean(axis=0)
std_train = train_raw.std(axis=0, ddof=0)
std_train = np.where(std_train == 0, 1.0, std_train)
train_z = (train_raw - mean_train) / std_train
test_z = (test_raw - mean_train) / std_train

# ADD A COLUMN OF ONES FOR THE INTERCEPT AND ALIGN TARGETS AND TV INPUTS
X = np.column_stack([np.ones(len(train_idx)), train_z])
X_test = np.column_stack([np.ones(len(test_idx)), test_z])
X_raw = np.column_stack([np.ones(len(train_idx)), train_raw])
y, y_test = target[train_idx], target[test_idx]
crr_test = work['crr_10'].to_numpy(float)[test_idx]
coef_names = ['intercept'] + features.columns.tolist()

# SAVE THE SCALING VALUES AND CHECK THE STANDARDIZED TRAINING FEATURES
show_table(pd.DataFrame({'train_mean': mean_train, 'train_std_ddof0': std_train},
                        index=features.columns), 'data_scaling')
print('Train/test shapes:', X.shape, X_test.shape)
assert np.allclose(train_z.mean(axis=0), 0, atol=1e-12)
assert np.allclose(train_z.std(axis=0), 1, atol=1e-12)

# ========================================================================
# NORMAL EQUATIONS
# ========================================================================
# E(theta)=(X theta-y)^T(X theta-y).
# Its gradient is 2 X^T(X theta-y). Set this to zero:
# X^T X theta = X^T y. Independent columns give a unique global minimum.
# Solve the system; do not explicitly invert its matrix.

# SOLVE THE NORMAL EQUATIONS AND MEASURE FITTING TIME
start = perf_counter()
theta_ne = np.linalg.solve(X.T @ X, X.T @ y)
time_ne = perf_counter() - start

# CHECK THE CONDITION NUMBERS OF X AND X TRANSPOSE TIMES X
singular = np.linalg.svd(X, compute_uv=False)
kappa_X = singular[0] / singular[-1]
singular_gram = np.linalg.svd(X.T @ X, compute_uv=False)
kappa_gram = singular_gram[0] / singular_gram[-1]
print('kappa(X):', kappa_X, '| kappa(X.T X):', kappa_gram)
print('kappa(X)^2:', kappa_X**2, '| ratio:', kappa_gram / kappa_X**2)

# ========================================================================
# QR: MAKE PERPENDICULAR DIRECTIONS, THEN SOLVE FROM THE BOTTOM
# ========================================================================
# Modified Gram-Schmidt removes each projection from the UPDATED remainder.
# Q has orthonormal columns. R records the amounts used to reconstruct X.
# X=QR turns the least-squares solution into R theta = Q^T y.


# IMPLEMENT MODIFIED GRAM-SCHMIDT TO BUILD Q AND R
def my_qr(A):
    A = np.asarray(A, dtype=float)
    n, p = A.shape
    if n < p:
        raise ValueError('This reduced QR solver needs at least as many rows as columns.')
    Q = np.zeros((n, p))
    R = np.zeros((p, p))
    tolerance = np.finfo(float).eps * max(n, p) * np.linalg.norm(A)
    for j in range(p):
        # Work on a separate copy of the current input column.
        remainder = A[:, j].copy()
        # Remove projections onto all previously constructed unit columns.
        for i in range(j):
            R[i, j] = Q[:, i] @ remainder
            remainder -= R[i, j] * Q[:, i]
        # Record the remaining length, then normalize to obtain the next Q column.
        R[j, j] = np.linalg.norm(remainder)
        if R[j, j] <= tolerance:
            raise ValueError('Dependent or numerically dependent columns.')
        Q[:, j] = remainder / R[j, j]
    return Q, R


# IMPLEMENT BACK SUBSTITUTION TO SOLVE AN UPPER-TRIANGULAR SYSTEM
def back_sub(U, rhs):
    rhs = np.asarray(rhs, dtype=float)
    solution = np.zeros_like(rhs)
    # Start at the last equation and work upward through known coefficients.
    for i in range(len(rhs) - 1, -1, -1):
        solution[i] = (rhs[i] - U[i, i + 1:] @ solution[i + 1:]) / U[i, i]
    return solution


# FACTOR THE TRAINING MATRIX AND SOLVE FOR THE QR COEFFICIENTS
start = perf_counter()
Q, R = my_qr(X)
theta_qr = back_sub(R, Q.T @ y)
time_qr = perf_counter() - start

# CHECK QR RECONSTRUCTION, ORTHONORMALITY AND COEFFICIENT AGREEMENT
orthogonality = Q.T @ Q - np.eye(X.shape[1])
show_table(pd.DataFrame(orthogonality), 'qr_QtQ_minus_I')
qr_orth_error = np.linalg.norm(orthogonality)
qr_reconstruction = np.linalg.norm(Q @ R - X)
print('||Q.T Q-I||:', qr_orth_error, '| ||QR-X||:', qr_reconstruction)
print('Max coefficient difference QR vs normal:', np.max(np.abs(theta_qr - theta_ne)))
assert np.allclose(Q @ R, X, atol=1e-10)
assert np.allclose(theta_qr, theta_ne, atol=1e-8)

# ========================================================================
# GRADIENT DESCENT: IMPROVE THE SAME COEFFICIENTS STEP BY STEP
# ========================================================================
# J=||X theta-y||^2/(2n), gradient=X^T(X theta-y)/n.
# Stop when gradient norm <= 1e-8, or after 100,000 updates.
# Overflow or loss > 10^12 times initial loss is marked as divergence.
# Learning rates are chosen from training curvature, never from test performance.


# IMPLEMENT BATCH GRADIENT DESCENT WITH CONVERGENCE AND DIVERGENCE CHECKS
def gradient_descent(A, target, rate, tolerance=1e-8, max_iter=100000):
    n = len(target)
    theta = np.zeros(A.shape[1])
    history = []
    initial_loss = (target @ target) / (2 * n)
    status = 'iteration limit'
    # Predict, measure the loss, check the gradient, and update coefficients.
    for step in range(max_iter + 1):
        error = A @ theta - target
        with np.errstate(over='ignore', invalid='ignore'):
            loss = (error @ error) / (2 * n)
        if not np.isfinite(loss) or loss > max(initial_loss, 1.0) * 1e12:
            status = 'diverged'; break
        history.append(loss)
        gradient = A.T @ error / n
        if np.linalg.norm(gradient) <= tolerance:
            status = 'converged'; break
        if step == max_iter:
            break
        # Move against the gradient to reduce squared prediction error.
        theta -= rate * gradient
    return theta, np.asarray(history), status, step


# CALCULATE TRAINING CURVATURE AND SELECT FOUR LEARNING RATES
n = len(y)
# Singular values are permitted here for curvature/conditioning, not eigenvectors.
lambda_max_H = singular[0]**2 / n
lambda_min_H = singular[-1]**2 / n
limit = 2 / lambda_max_H
safe_rate = 1 / lambda_max_H
learning_rates = np.array([0.05, 0.5, 1.0, 2.2]) / lambda_max_H

# RUN GRADIENT DESCENT AT EACH RATE AND PLOT ITS LOSS HISTORY
runs = []
plt.figure(figsize=(8, 4.3))
for rate in learning_rates:
    start = perf_counter()
    coeff, losses, status, steps = gradient_descent(X, y, rate)
    elapsed = perf_counter() - start
    runs.append({'rate': rate, 'eta_over_limit': rate / limit, 'updates': steps,
                 'status': status, 'final_J': losses[-1], 'fit_seconds': elapsed})
    plt.plot(np.arange(len(losses)), losses, label=f'eta={rate:.4g}: {status}')
    if np.isclose(rate, safe_rate):
        theta_gd, time_gd, gd_history, gd_steps = coeff, elapsed, losses, steps
plt.yscale('log'); plt.xlabel('Gradient updates'); plt.ylabel('J(theta), log scale')
plt.title('Same objective, different step sizes'); plt.legend(fontsize=8)
show_save('gradient_descent_learning_rates')
show_table(pd.DataFrame(runs), 'gradient_descent_learning_rates')

# REPEAT GRADIENT DESCENT WITHOUT STANDARDIZING THE FEATURES
raw_singular = np.linalg.svd(X_raw, compute_uv=False)
raw_lambda_max = raw_singular[0]**2 / n
raw_kappa_H = (raw_singular[0] / raw_singular[-1])**2
start = perf_counter()
theta_raw_gd, raw_history, raw_status, raw_steps = gradient_descent(X_raw, y, 1 / raw_lambda_max)
time_raw_gd = perf_counter() - start
# Same scaled rate 1/lambda_max and same initialization/stopping rule for a fair comparison.

# COMPARE RAW AND STANDARDIZED CONVERGENCE AGAINST THE SAME OPTIMUM
optimal_J = np.sum((X @ theta_qr - y)**2) / (2*n)
plt.figure(figsize=(8, 4.3))
plt.loglog(np.arange(len(gd_history)) + 1, np.maximum(gd_history-optimal_J, 1e-12), label='Standardized')
plt.loglog(np.arange(len(raw_history)) + 1, np.maximum(raw_history-optimal_J, 1e-12), label='Raw')
plt.xlabel('Gradient updates + 1'); plt.ylabel('J minus optimum (floor 1e-12)')
plt.title('Scaling changes the journey, not the target'); plt.legend()
show_save('gradient_descent_scaling_convergence')

# SAVE THE RAW-VERSUS-STANDARDIZED COMPARISON
scaling_comparison = pd.DataFrame([
    {'data': 'standardized', 'kappa_H': kappa_gram, 'rate': safe_rate, 'updates': gd_steps,
     'status': 'converged' if gd_steps < 100000 else 'iteration limit', 'J': gd_history[-1], 'seconds': time_gd},
    {'data': 'raw', 'kappa_H': raw_kappa_H, 'rate': 1/raw_lambda_max, 'updates': raw_steps,
     'status': raw_status, 'J': raw_history[-1], 'seconds': time_raw_gd}])
show_table(scaling_comparison, 'gradient_descent_scaling_comparison')
print('lambda_max(H):', lambda_max_H, '| divergence boundary eta:', limit)

# ========================================================================
# COMPARE AGAINST THE LIBRARY AND THE BROADCAST
# ========================================================================
# scikit-learn is used ONLY as an independent comparison.
# Test data stays untouched until prediction/evaluation.
# TV prediction = 20*crr_10; it learns no parameters.


# IMPLEMENT MSE, RMSE, MAE AND R-SQUARED MANUALLY
def manual_metrics(actual, predicted):
    residual = actual - predicted
    mse = np.mean(residual**2)
    return {'MSE': mse, 'RMSE': np.sqrt(mse), 'MAE': np.mean(np.abs(residual)),
            'R2': 1 - np.sum(residual**2) / np.sum((actual - actual.mean())**2)}


# FIT THE SCIKIT-LEARN MODEL FOR THE REQUIRED LIBRARY COMPARISON
start = perf_counter()
library = LinearRegression(fit_intercept=False).fit(X, y)
time_sk = perf_counter() - start
theta_sk = library.coef_

# PREDICT THE SAME TEST INNINGS WITH ALL FOUR FITTED MODELS
models = [('Normal Equations', theta_ne, time_ne), ('QR', theta_qr, time_qr),
          ('Gradient Descent', theta_gd, time_gd), ('scikit-learn', theta_sk, time_sk)]
rows = []
prediction_table = pd.DataFrame({'actual': y_test, 'TV Projection': 20 * crr_test}, index=clean.index[test_idx])

# CALCULATE MANUAL TEST METRICS AND VERIFY THEM AGAINST SCIKIT-LEARN
for name, coeff, elapsed in models:
    predicted = X_test @ coeff
    prediction_table[name] = predicted
    scores = manual_metrics(y_test, predicted)
    checked = [sk_metrics.mean_squared_error(y_test, predicted),
               np.sqrt(sk_metrics.mean_squared_error(y_test, predicted)),
               sk_metrics.mean_absolute_error(y_test, predicted), sk_metrics.r2_score(y_test, predicted)]
    assert np.allclose(list(scores.values()), checked)
    rows.append({'method': name, **dict(zip(coef_names, coeff)),
                 'max_coef_diff_vs_sklearn': np.max(np.abs(coeff-theta_sk)),
                 **scores, 'fit_seconds': elapsed})

# EVALUATE THE TV PROJECTION: TWENTY TIMES THE 10-OVER RUN RATE
tv_scores = manual_metrics(y_test, 20*crr_test)
assert np.allclose(list(tv_scores.values()), [sk_metrics.mean_squared_error(y_test,20*crr_test),
 np.sqrt(sk_metrics.mean_squared_error(y_test,20*crr_test)),sk_metrics.mean_absolute_error(y_test,20*crr_test),
 sk_metrics.r2_score(y_test,20*crr_test)])
rows.append({'method': 'TV Projection', **tv_scores, 'fit_seconds': np.nan})

# SAVE THE COMPLETE COMPARISON TABLE AND TEST PREDICTIONS
comparison = pd.DataFrame(rows).set_index('method')
show_table(comparison, 'model_comparison')
show_table(prediction_table, 'comparison_test_predictions')

# MEASURE THE RMSE IMPROVEMENT AND THE DIRECTION OF TV BIAS
rmse_gain = tv_scores['RMSE'] - comparison.loc['QR', 'RMSE']
tv_bias = np.mean(20*crr_test-y_test)  # positive = overprediction
print('RMSE improvement over TV, runs:', rmse_gain)
print('TV mean prediction minus actual:', tv_bias, '(negative means underprediction)')

# ========================================================================
# GEOMETRY AND INTERPRETATION
# ========================================================================
# Orthogonality is checked on TRAINING residuals: X^T r should be near zero.
# A fitted coefficient is a conditional association, not a causal wicket cost.
# Original-unit slopes are standardized slopes divided by training standard deviations.


# CHECK THAT TRAINING RESIDUALS ARE PERPENDICULAR TO THE INPUT COLUMNS
training_residual = y - X @ theta_qr
normal_residual = X.T @ training_residual
print('Training ||X.T r||_inf:', np.max(np.abs(normal_residual)))
print('Relative orthogonality error:', np.linalg.norm(normal_residual) / (np.linalg.norm(X)*np.linalg.norm(y)))
show_table(pd.DataFrame({'Xtr': normal_residual}, index=coef_names), 'diagnostics_residual_orthogonality')

# PLOT TEST PREDICTIONS AND RESIDUALS TO INSPECT REMAINING ERRORS
pred_test = X_test @ theta_qr
test_residual = y_test-pred_test
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].scatter(y_test, pred_test, color='#146b67', alpha=.75, label='Test innings')
bounds = [min(y_test.min(), pred_test.min()), max(y_test.max(), pred_test.max())]
axes[0].plot(bounds, bounds, '--', color='#d79032', label='Perfect prediction')
axes[0].set(xlabel='Actual total (runs)', ylabel='Predicted total (runs)', title='Predicted vs actual')
axes[0].legend(fontsize=8)
axes[1].scatter(pred_test, test_residual, color='#425b76', alpha=.75, label='Test residuals')
axes[1].axhline(0, color='#d79032', linestyle='--', label='Zero error')
axes[1].set(xlabel='Predicted total (runs)', ylabel='Actual - predicted (runs)', title='Residuals vs predictions')
axes[1].legend(fontsize=8)
show_save('diagnostics_diagnostics')

# CONVERT STANDARDIZED COEFFICIENTS BACK TO ORIGINAL FEATURE UNITS
original_slopes = theta_qr[1:] / std_train
original_intercept = theta_qr[0] - original_slopes @ mean_train
coefficient_table = pd.DataFrame({'standardized_coefficient': theta_qr[1:],
    'original_unit_coefficient': original_slopes, 'target_correlation': corr_target,
    'sign_flip': np.sign(theta_qr[1:]) != np.sign(corr_target.to_numpy())}, index=features.columns)
show_table(coefficient_table, 'diagnostics_coefficients')
print('Original-unit intercept:', original_intercept)
print('Largest 3 standardized slopes:\n', coefficient_table.loc[
      coefficient_table.standardized_coefficient.abs().nlargest(3).index].to_string())

# INTERPRET THE WICKET COEFFICIENT IN RUNS PER WICKET
wicket_slope = coefficient_table.loc['wkts_10', 'original_unit_coefficient']
print(f'In this slice, each wicket lost by the 10-over mark costs about {-wicket_slope:.2f} runs, holding other inputs fixed.')
# Descriptive residual bins help discussion, without fitting another prediction model.

# GROUP TEST RESIDUALS INTO QUARTILES FOR THE REPORT DISCUSSION
bins = pd.qcut(pred_test, 4, duplicates='drop')
residual_bins = pd.DataFrame({'prediction': pred_test, 'residual': test_residual, 'bin': bins}).groupby('bin', observed=True).agg(
    count=('residual', 'size'), mean_prediction=('prediction', 'mean'),
    mean_residual=('residual', 'mean'), residual_std=('residual', 'std'))
show_table(residual_bins, 'diagnostics_residual_bins')

# SAVE THE FINAL SUMMARY AND MODEL ARRAYS
summary = pd.Series({'rows_original': len(df), 'removed': removed, 'rows_clean': len(clean),
 'n_train': len(y), 'n_test': len(y_test), 'sv_dummy': sv_dummy, 'sv_crr': sv_crr, 'sv_good': sv_good,
 'kappa_X': kappa_X, 'kappa_gram': kappa_gram, 'qr_orth_error': qr_orth_error,
 'qr_reconstruction': qr_reconstruction, 'lambda_max_H': lambda_max_H, 'eta_limit': limit,
 'raw_kappa_H': raw_kappa_H, 'optimal_J': optimal_J, 'rmse_gain': rmse_gain,
 'tv_bias': tv_bias, 'wicket_slope': wicket_slope,
 'orthogonality_inf': np.max(np.abs(normal_residual)), 'original_intercept': original_intercept})
summary.to_csv(OUT / 'summary.csv', header=['value'])
np.savez(OUT / 'model_arrays.npz', theta=theta_qr, mean=mean_train, std=std_train,
         feature_names=np.array(features.columns), train_idx=train_idx, test_idx=test_idx)
print('\nAnalysis finished. Tables, figures, and model arrays:', OUT)
