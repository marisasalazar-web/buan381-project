#!/usr/bin/env python3
"""
BUAN/ECON 381 replication script (Python).

Reproduces every coefficient and every error value in the page's two benchmark tables and two tuning tables
(regression: time_in_hospital; classification: HighBP) at the default settings:
seed = 381, training share = 70% (1400 train / 600 holdout), K = 5 folds.

It reads
  hospital_clean.csv, cdc_clean.csv                      (the cleaned data)
  train_row_ids_reg_seed381.csv, train_row_ids_clf_seed381.csv   (training row_ids exported from the page)
and prints, for every value, this script's number, the page's number and the difference, flagging any
difference beyond three significant digits.

Needs: python 3, numpy, pandas, scipy.   Run:  python3 replication.py
"""
import os, sys
import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

HERE = os.path.dirname(os.path.abspath(__file__))
SEED, K, KNN_K, KNOTS = 381, 5, 15, 3

# ------------------------------------------------------------------------------------------------
# 1. The page's seeded random number generator (mulberry32) and its shuffle.
#    The page deals the folds from a shuffle, so the same generator is needed to get the same folds.
# ------------------------------------------------------------------------------------------------
M32 = 0xFFFFFFFF
def imul(a, b):                       # 32-bit integer multiplication, like Math.imul (unsigned here)
    return (a * b) & M32
def mulberry32(a):
    a &= M32
    def nxt():
        nonlocal a
        a = (a + 0x6D2B79F5) & M32
        t = imul(a ^ (a >> 15), 1 | a)
        t = ((t + imul(t ^ (t >> 7), 61 | t)) & M32) ^ t
        return ((t ^ (t >> 14)) & M32) / 4294967296
    return nxt
def shuffled(n, seed):                # Fisher-Yates from the end, exactly as on the page
    r = mulberry32(seed); a = list(range(n))
    for i in range(n - 1, 0, -1):
        j = int(r() * (i + 1)); a[i], a[j] = a[j], a[i]
    return a

# ------------------------------------------------------------------------------------------------
# 2. The page's printed values (default settings), and the comparison table machinery
# ------------------------------------------------------------------------------------------------
PAGE = {}
def page(label, v): PAGE[label] = v

# --- regression benchmark: In-sample | Cross-validated | Holdout (RMSE, days)
for name, v in {'Degree 1': (2.760, 2.763, 2.698), 'Degree 2': (2.746, 2.757, 2.681), 'Degree 3': (2.746, 2.757, 2.681),
                'Degree 4': (2.732, 2.746, 2.657), 'Spline (3 knots)': (2.741, 2.759, 2.669),
                'Multivariate linear': (2.620, 2.646, 2.566), 'Multivariate kNN (k=15)': (2.543, 2.739, 2.551)}.items():
    for part, x in zip(['in-sample', 'cross-validated', 'holdout'], v):
        page(f'[reg benchmark] {name} {part} RMSE', x)
# --- regression coefficients (original, unstandardized scale)
for name, v in {'Degree 1': [1.686, 0.1751], 'Degree 2': [0.9545, 0.2615, -0.001973],
                'Degree 3': [0.9202, 0.2675, -0.002247, 0.000003237], 'Degree 4': [2.267, -0.06665, 0.02169, -0.0006097, 0.000004891]}.items():
    for j, x in enumerate(v):
        page(f'[reg coef] {name} {"intercept" if j == 0 else "x^%d" % j}', x)
for lab, x in zip(['intercept', 'x', 'N1', 'N2', 'N3'], [1.658, 0.1438, 0.01585, -0.03806, 0.005894]):
    page(f'[reg coef] Spline (3 knots) {lab}', x)
LIN_NAMES = ['num_medications', 'num_lab_procedures', 'num_procedures', 'number_diagnoses', 'number_inpatient',
             'age_40_59', 'age_60_79', 'age_80_plus', 'gender_Male', 'admit_Emergency_Urgent']
for lab, x in zip(['intercept'] + LIN_NAMES, [-1.173, 0.1384, 0.03278, 0.06890, 0.2082, 0.01867, 0.06243, 0.2007, 0.4720, -0.08850, 0.3291]):
    page(f'[reg coef] Multivariate linear {lab}', x)
# --- regression tuning table (ridge)
for lab, lam, cv, b, a in [('Degree 4 polynomial', 0.000100, 2.7439, 2.6565, 2.6614), ('Multivariate linear', 0.0424, 2.6459, 2.5663, 2.5643)]:
    page(f'[reg tuning] {lab} tuned lambda', lam); page(f'[reg tuning] {lab} CV RMSE at tuned value', cv)
    page(f'[reg tuning] {lab} holdout RMSE before', b); page(f'[reg tuning] {lab} holdout RMSE after', a)
for lab, val, cv, b, a in [('Spline', 2, 2.7533, 2.6692, 2.6695), ('kNN', 25, 2.7155, 2.5514, 2.5374)]:
    page(f'[reg tuning] {lab} tuned value ({"interior knots" if lab == "Spline" else "k"})', val); page(f'[reg tuning] {lab} CV RMSE at tuned value', cv)
    page(f'[reg tuning] {lab} holdout RMSE before', b); page(f'[reg tuning] {lab} holdout RMSE after', a)
# --- classification benchmark: accuracy (proportion) and AUC, in-sample | cross-validated | holdout
for name, acc, auc in [('LPM', (.724, .714, .688), (.793, .785, .761)), ('Logit', (.727, .714, .693), (.793, .785, .762)),
                       ('Probit', (.729, .715, .692), (.793, .785, .762)), ('kNN (k=15)', (.740, .699, .687), (.811, .748, .735))]:
    for part, x, y in zip(['in-sample', 'cross-validated', 'holdout'], acc, auc):
        page(f'[clf benchmark] {name} {part} accuracy', x); page(f'[clf benchmark] {name} {part} AUC', y)
page('[clf benchmark] LPM training fitted values outside [0,1]', 64); page('[clf benchmark] LPM holdout scores outside [0,1]', 18)
page('[clf benchmark] Logit iterations', 4); page('[clf benchmark] Probit iterations', 4)
# --- classification coefficients (original input scales)
CL_NAMES = ['BMI', 'Age', 'GenHlth', 'PhysHlth', 'MentHlth', 'HighChol', 'PhysActivity', 'Smoker', 'Sex', 'Income', 'Education']
for name, v in {'LPM': [-0.39065, 0.011477, 0.038208, 0.094533, -0.00082120, 0.0014437, 0.15409, -0.045143, 0.018571, 0.064909, -0.00044721, -0.018435],
                'Logit': [-4.8399, 0.062143, 0.21059, 0.49094, -0.0046982, 0.0084491, 0.72204, -0.24017, 0.10394, 0.36363, 0.0082822, -0.098770],
                'Probit': [-2.8869, 0.037186, 0.12492, 0.29298, -0.0037225, 0.0054343, 0.43297, -0.14379, 0.060139, 0.21554, 0.0034272, -0.056725]}.items():
    for lab, x in zip(['intercept'] + CL_NAMES, v): page(f'[clf coef] {name} {lab}', x)
# --- classification tuning table (ridge, tuning metric = AUC)
for lab, lam, cv, ab, aa, ub, ua in [('LPM', 0.0791, 0.7860, .688, .687, .761, .762), ('Logit', 0.0245, 0.7861, .693, .685, .762, .763),
                                     ('Probit', 0.0651, 0.7861, .692, .687, .762, .763)]:
    page(f'[clf tuning] {lab} tuned lambda', lam); page(f'[clf tuning] {lab} CV AUC at tuned value', cv)
    page(f'[clf tuning] {lab} holdout accuracy before', ab); page(f'[clf tuning] {lab} holdout accuracy after', aa)
    page(f'[clf tuning] {lab} holdout AUC before', ub); page(f'[clf tuning] {lab} holdout AUC after', ua)
page('[clf tuning] kNN tuned value (k)', 150); page('[clf tuning] kNN CV AUC at tuned value', 0.7771)
page('[clf tuning] kNN holdout accuracy before', .687); page('[clf tuning] kNN holdout accuracy after', .673)
page('[clf tuning] kNN holdout AUC before', .735); page('[clf tuning] kNN holdout AUC after', .749)

MINE = {}
def rec(label, v): MINE[label] = float(v)

def three_sig_tol(p):
    """Half a unit in the third significant digit of the page's value: differences larger than this are beyond three significant digits."""
    return 0.5 * 10 ** (np.floor(np.log10(abs(p))) - 2) if p != 0 else 5e-4

# ------------------------------------------------------------------------------------------------
# 3. Data, training rows from the page's exported row ids, and the page's fold assignment
# ------------------------------------------------------------------------------------------------
def load(task, datafile):
    d = pd.read_csv(os.path.join(HERE, datafile))
    ids = pd.read_csv(os.path.join(HERE, f'train_row_ids_{task}_seed381.csv')).row_id.values
    is_tr = d.row_id.isin(ids).values
    tr, ho = np.where(is_tr)[0], np.where(~is_tr)[0]                  # positions, ascending (same order as the page)
    own = sorted(shuffled(len(d), SEED)[:round(len(d) * 0.7)])      # check: the page's partition rule gives the same rows
    print(f'[{task}] rows={len(d)} train={len(tr)} holdout={len(ho)}; exported ids match the seed-{SEED} partition rule: {list(tr) == own}')
    # folds: shuffle the training positions with seed + 1 and deal the shuffled order out in turn
    fold = np.zeros(len(tr), int)
    for k, pos in enumerate(shuffled(len(tr), SEED + 1)): fold[pos] = k % K
    return d, tr, ho, fold

def rmse(p, y): return float(np.sqrt(np.mean((p - y) ** 2)))
def std_fit(X): return X.mean(0), X.std(0, ddof=1)               # training mean and sd (n - 1)
def ols(D, y): return np.linalg.lstsq(D, y, rcond=None)[0]
def cv_oof(fit_predict, tr, fold):
    """Out-of-fold predictions for the training rows: fit on the other folds, predict the held-out fold."""
    oof = np.zeros(len(tr))
    for q in range(K):
        oof[fold == q] = fit_predict(tr[fold != q], tr[fold == q])
    return oof

# ================================================================================================
# 4. REGRESSION TASK
# ================================================================================================
print('\n=== REGRESSION ===')
h, tr, ho, fold = load('reg', 'hospital_clean.csv')
y = h.time_in_hospital.values.astype(float); x = h.num_medications.values.astype(float)
X10 = np.column_stack([h[['num_medications', 'num_lab_procedures', 'num_procedures', 'number_diagnoses', 'number_inpatient']].values,
                       h.age_group == '40-59', h.age_group == '60-79', h.age_group == '80+',
                       h.gender == 'Male', h.admission_type == 'Emergency/Urgent']).astype(float)

# --- model fitters; each takes training positions and returns a function that predicts for given positions
def poly_design(v, d): return np.column_stack([v ** j for j in range(d + 1)])
def fit_poly(idx, d):
    D = poly_design(x[idx], d); sc = np.sqrt((D ** 2).sum(0))            # column scaling for numerical stability
    b = ols(D / sc, y[idx]) / sc                                          # raw-x coefficients
    return b, lambda r: poly_design(x[r], d) @ b
def spline_knots(v, nk):
    """training minimum, nk interior knots at evenly spaced quantiles (type 7), training maximum; duplicates dropped"""
    allk = np.concatenate([[v.min()], np.quantile(v, [j / (nk + 1) for j in range(1, nk + 1)]), [v.max()]])
    return np.array([k for i, k in enumerate(allk) if i == 0 or k > allk[i - 1]])
def ns_basis(v, kn):
    """natural cubic spline basis, Hastie-Tibshirani-Friedman eq. 5.4: 1, x, and one term per interior knot"""
    M = len(kn); last = kn[-1]
    d = lambda k: (np.maximum(0, v - kn[k]) ** 3 - np.maximum(0, v - last) ** 3) / (last - kn[k])
    return np.column_stack([np.ones_like(v), v] + [d(k) - d(M - 2) for k in range(M - 2)])
def fit_spline(idx, nk):
    kn = spline_knots(x[idx], nk); b = ols(ns_basis(x[idx], kn), y[idx])
    return b, kn, lambda r: ns_basis(x[r], kn) @ b
def fit_lin(idx):
    b = ols(np.column_stack([np.ones(len(idx)), X10[idx]]), y[idx])
    return b, lambda r: np.column_stack([np.ones(len(r)), X10[r]]) @ b
def knn_reg_sweep(tr_idx, q_idx, kgrid):
    """kNN predictions for every k in kgrid at once. Inputs standardized with the training mean and sd; squared distances rounded to
    9 decimals; ties go to the earlier training row (a stable sort does that). Returns array [len(kgrid), len(q_idx)]."""
    m, s = std_fit(X10[tr_idx]); Z = (X10[tr_idx] - m) / s; Q = (X10[q_idx] - m) / s; yt = y[tr_idx]
    out = np.zeros((len(kgrid), len(q_idx)))
    for qi in range(len(q_idx)):
        d = np.floor(((Z - Q[qi]) ** 2).sum(1) * 1e9 + 0.5) / 1e9
        cum = np.cumsum(yt[np.argsort(d, kind='stable')[:max(kgrid)]])
        out[:, qi] = [cum[k - 1] / k for k in kgrid]
    return out

# --- benchmark table: in-sample, cross-validated (pooled out-of-fold RMSE) and holdout RMSE for the seven candidates
models = {}
for d in range(1, 5): models[f'Degree {d}'] = (lambda idx, d=d: fit_poly(idx, d)[1])
models['Spline (3 knots)'] = lambda idx: fit_spline(idx, KNOTS)[2]
models['Multivariate linear'] = lambda idx: fit_lin(idx)[1]
models['Multivariate kNN (k=15)'] = lambda idx: (lambda r: knn_reg_sweep(idx, r, [KNN_K])[0])
for name, fitter in models.items():
    rec(f'[reg benchmark] {name} in-sample RMSE', rmse(fitter(tr)(tr), y[tr]))
    oof = cv_oof(lambda a, b: fitter(a)(b), tr, fold)
    rec(f'[reg benchmark] {name} cross-validated RMSE', rmse(oof, y[tr]))
    rec(f'[reg benchmark] {name} holdout RMSE', rmse(fitter(tr)(ho), y[ho]))

# --- coefficients, original scale, fitted on all training rows
for d in range(1, 5):
    for j, b in enumerate(fit_poly(tr, d)[0]): rec(f'[reg coef] Degree {d} {"intercept" if j == 0 else "x^%d" % j}', b)
b_sp, kn, _ = fit_spline(tr, KNOTS)
print('spline knots (training min, interior, max):', kn)
for lab, b in zip(['intercept', 'x', 'N1', 'N2', 'N3'], b_sp): rec(f'[reg coef] Spline (3 knots) {lab}', b)
for lab, b in zip(['intercept'] + LIN_NAMES, fit_lin(tr)[0]): rec(f'[reg coef] Multivariate linear {lab}', b)

# --- tuning table. Ridge: inputs standardized with training statistics, intercept not penalized, minimize MSE + lambda * sum(beta^2)
LAMS = np.concatenate([[0], 10 ** (-4 + 5 * np.arange(60) / 59)])      # grid: 0, then 60 log-spaced values from 1e-4 to 10
def ridge_fit(F, idx, lam):
    """standardize the features with the rows in idx, center y, solve (G + lam I) beta = g with G = Z'Z/n, g = Z'yc/n"""
    m, s = std_fit(F[idx]); Z = (F[idx] - m) / s; yb = y[idx].mean(); n = len(idx)
    beta = np.linalg.solve(Z.T @ Z / n + lam * np.eye(Z.shape[1]), Z.T @ (y[idx] - yb) / n)
    return lambda r: yb + ((F[r] - m) / s) @ beta
def first_best(v, sign=1):               # index of the best value; a later value must beat it by more than 1e-12 (the page's rule)
    b = 0
    for i, t in enumerate(v):
        if sign * (t - v[b]) < -1e-12: b = i
    return b
def tune_ridge(F, label):
    cv = []
    for lam in LAMS:
        oof = cv_oof(lambda a, b: ridge_fit(F, a, lam)(b), tr, fold); cv.append(rmse(oof, y[tr]))
    best = first_best(cv)
    before, after = rmse(ridge_fit(F, tr, 0)(ho), y[ho]), rmse(ridge_fit(F, tr, LAMS[best])(ho), y[ho])
    rec(f'[reg tuning] {label} tuned lambda', LAMS[best]); rec(f'[reg tuning] {label} CV RMSE at tuned value', cv[best])
    rec(f'[reg tuning] {label} holdout RMSE before', before); rec(f'[reg tuning] {label} holdout RMSE after', after)
tune_ridge(np.column_stack([x, x ** 2, x ** 3, x ** 4]), 'Degree 4 polynomial')
tune_ridge(X10, 'Multivariate linear')
# spline: number of interior knots 1..5, chosen by the same cross-validation
cvs, hos = [], []
for nk in range(1, 6):
    oof = cv_oof(lambda a, b: fit_spline(a, nk)[2](b), tr, fold); cvs.append(rmse(oof, y[tr]))
    hos.append(rmse(fit_spline(tr, nk)[2](ho), y[ho]))
b = first_best(cvs)
rec('[reg tuning] Spline tuned value (interior knots)', b + 1); rec('[reg tuning] Spline CV RMSE at tuned value', cvs[b])
rec('[reg tuning] Spline holdout RMSE before', hos[KNOTS - 1]); rec('[reg tuning] Spline holdout RMSE after', hos[b])
# kNN: k over a grid (only values no larger than the smallest training part of a fold)
KG = [1, 3, 5, 7, 9, 11, 15, 20, 25, 30, 40, 50, 75, 100, 150, 200]
kg = [k for k in KG if k <= min(len(tr) - (fold == q).sum() for q in range(K))]
sse = np.zeros(len(kg))
for q in range(K):
    a, bq = tr[fold != q], tr[fold == q]
    sse += ((knn_reg_sweep(a, bq, kg) - y[bq]) ** 2).sum(1)
cvk = np.sqrt(sse / len(tr)); hok = [rmse(p, y[ho]) for p in knn_reg_sweep(tr, ho, kg)]; b = first_best(cvk)
rec('[reg tuning] kNN tuned value (k)', kg[b]); rec('[reg tuning] kNN CV RMSE at tuned value', cvk[b])
rec('[reg tuning] kNN holdout RMSE before', hok[kg.index(KNN_K)]); rec('[reg tuning] kNN holdout RMSE after', hok[b])

# ================================================================================================
# 5. CLASSIFICATION TASK
# ================================================================================================
print('\n=== CLASSIFICATION ===')
c, trc, hoc, foldc = load('clf', 'cdc_clean.csv')
yc = c.HighBP.values.astype(float); XC = c[CL_NAMES].values.astype(float)
EPS = np.finfo(float).eps
def auc(p, yy):
    """probability a random HighBP=1 row scores above a random HighBP=0 row (ties count 1/2), from average ranks"""
    r = rankdata(p); n1 = yy.sum(); return (r[yy == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(yy) - n1))
def acc(p, yy, thr=0.5): return float(np.mean((p >= thr) == (yy == 1)))

# --- links, as in R's binomial family
def logit_inv(e): e = np.clip(e, -30, 30); return 1 / (1 + np.exp(-e))
def logit_mu_eta(e): e = np.clip(e, -30, 30); t = np.exp(-np.abs(e)); return np.maximum(t / (1 + t) ** 2, EPS)
def probit_inv(e): return norm.cdf(np.clip(e, -8.125890664701906, 8.125890664701906))
def probit_mu_eta(e): return np.maximum(norm.pdf(e), EPS)
LINK = {'logit': (lambda m: np.log(m / (1 - m)), logit_inv, logit_mu_eta), 'probit': (norm.ppf, probit_inv, probit_mu_eta)}
def deviance(yy, mu): mu = np.clip(mu, EPS, 1 - EPS); return -2 * np.sum(np.where(yy == 1, np.log(mu), np.log(1 - mu)))

def fit_glm(A, yy, kind):
    """Fisher scoring (iteratively reweighted least squares) exactly as R's glm(): start at mu = (y + 0.5)/2,
    stop when |dev - devold| / (|dev| + 0.1) < 1e-8 (at most 25 iterations). Returns coefficients and the iteration count."""
    link, inv, mu_eta = LINK[kind]
    mu = (yy + 0.5) / 2; eta = link(mu); dev = deviance(yy, mu)
    for it in range(1, 26):
        me = mu_eta(eta); z = eta + (yy - mu) / me; w = me / np.sqrt(np.maximum(mu * (1 - mu), EPS))
        beta = np.linalg.lstsq(A * w[:, None], z * w, rcond=None)[0]
        eta = A @ beta; mu = inv(eta); devold, dev = dev, deviance(yy, mu)
        if abs(dev - devold) / (abs(dev) + 0.1) < 1e-8: break
    return beta, it
def design(idx): return np.column_stack([np.ones(len(idx)), XC[idx]])
def fit_clf(kind, idx):
    """returns (coefficients, iterations, predict-scores function)"""
    A = design(idx)
    if kind == 'LPM':
        b = ols(A, yc[idx]); return b, None, (lambda r: design(r) @ b)
    k = kind.lower(); b, it = fit_glm(A, yc[idx], k)
    return b, it, (lambda r: LINK[k][1](design(r) @ b))
def knn_clf(tr_idx, q_idx, kgrid):
    """share of HighBP = 1 among the k nearest training rows, for every k in kgrid (same standardization and tie rule as above)"""
    m, s = std_fit(XC[tr_idx]); Z = (XC[tr_idx] - m) / s; Q = (XC[q_idx] - m) / s; yt = yc[tr_idx]
    out = np.zeros((len(kgrid), len(q_idx)))
    for qi in range(len(q_idx)):
        d = np.floor(((Z - Q[qi]) ** 2).sum(1) * 1e9 + 0.5) / 1e9
        cum = np.cumsum(yt[np.argsort(d, kind='stable')[:max(kgrid)]]); out[:, qi] = [cum[k - 1] / k for k in kgrid]
    return out

# --- benchmark table: accuracy at 50% and AUC, in-sample / cross-validated (pooled out-of-fold predictions) / holdout
bench = {'LPM': lambda idx: fit_clf('LPM', idx)[2], 'Logit': lambda idx: fit_clf('Logit', idx)[2], 'Probit': lambda idx: fit_clf('Probit', idx)[2],
         'kNN (k=15)': lambda idx: (lambda r: knn_clf(idx, r, [KNN_K])[0])}
for name, fitter in bench.items():
    f = fitter(trc); p_in, p_ho = f(trc), f(hoc); oof = cv_oof(lambda a, b: fitter(a)(b), trc, foldc)
    for part, p, yy in [('in-sample', p_in, yc[trc]), ('cross-validated', oof, yc[trc]), ('holdout', p_ho, yc[hoc])]:
        rec(f'[clf benchmark] {name} {part} accuracy', acc(p, yy)); rec(f'[clf benchmark] {name} {part} AUC', auc(p, yy))
    if name == 'LPM':
        rec('[clf benchmark] LPM training fitted values outside [0,1]', np.sum((p_in < 0) | (p_in > 1)))
        rec('[clf benchmark] LPM holdout scores outside [0,1]', np.sum((p_ho < 0) | (p_ho > 1)))
for kind in ['LPM', 'Logit', 'Probit']:
    b, it, _ = fit_clf(kind, trc)
    for lab, v in zip(['intercept'] + CL_NAMES, b): rec(f'[clf coef] {kind} {lab}', v)
    if it: rec(f'[clf benchmark] {kind} iterations', it)
    if kind != 'LPM':
        yy = yc[hoc]; p = _ = fit_clf(kind, trc)[2](hoc); pr = (p >= .5)
        print(f'{kind} holdout confusion matrix (rows actual 0/1, columns predicted 0/1): TN={int(((~pr) & (yy == 0)).sum())} FP={int((pr & (yy == 0)).sum())} FN={int(((~pr) & (yy == 1)).sum())} TP={int((pr & (yy == 1)).sum())}')

# --- tuning table (ridge, metric = cross-validated AUC). Inputs standardized with training statistics; intercept not penalized.
# Objective: LPM  (1/2) MSE + lambda * sum(beta^2);  logit/probit  mean negative log-likelihood + lambda * sum(beta^2).
LAMC = np.concatenate([[0], 10 ** (-5 + 5 * np.arange(60) / 59)])      # grid: 0, then 60 log-spaced values from 1e-5 to 1
def ridge_clf(kind, idx, lam):
    """lambda = 0: the unpenalized fit. Otherwise penalized Fisher scoring on standardized inputs: each step solves
    (A + 2 lam D) beta = c with A = X'WX/n, c = X'Wz/n and D = diag(0, 1, ..., 1) (no penalty on the intercept)."""
    if lam == 0:
        b, _, f = fit_clf(kind, idx); return f
    m, s = std_fit(XC[idx]); Z = np.column_stack([np.ones(len(idx)), (XC[idx] - m) / s]); yy = yc[idx]; n = len(idx)
    D = np.diag([0.0] + [1.0] * XC.shape[1])
    if kind == 'LPM': b = np.linalg.solve(Z.T @ Z / n + 2 * lam * D, Z.T @ yy / n)
    else:
        link, inv, mu_eta = LINK[kind.lower()]; b = np.zeros(Z.shape[1]); b[0] = link(yy.mean())       # start at the null model
        for it in range(50):
            eta = Z @ b; mu = inv(eta); me = mu_eta(eta); z = eta + (yy - mu) / me; w = me ** 2 / np.maximum(mu * (1 - mu), EPS)
            nb = np.linalg.solve((Z * w[:, None]).T @ Z / n + 2 * lam * D, (Z * w[:, None]).T @ z / n)
            ch = np.abs(nb - b).max(); b = nb
            if ch < 1e-9: break
    link_inv = (lambda e: e) if kind == 'LPM' else LINK[kind.lower()][1]
    return lambda r: link_inv(b[0] + ((XC[r] - m) / s) @ b[1:])
for kind in ['LPM', 'Logit', 'Probit']:
    cv = []
    for lam in LAMC:
        oof = cv_oof(lambda a, b: ridge_clf(kind, a, lam)(b), trc, foldc); cv.append(auc(oof, yc[trc]))
    best = first_best(cv, -1)                                           # larger AUC is better
    f0, f1 = ridge_clf(kind, trc, 0)(hoc), ridge_clf(kind, trc, LAMC[best])(hoc)
    rec(f'[clf tuning] {kind} tuned lambda', LAMC[best]); rec(f'[clf tuning] {kind} CV AUC at tuned value', cv[best])
    rec(f'[clf tuning] {kind} holdout accuracy before', acc(f0, yc[hoc])); rec(f'[clf tuning] {kind} holdout accuracy after', acc(f1, yc[hoc]))
    rec(f'[clf tuning] {kind} holdout AUC before', auc(f0, yc[hoc])); rec(f'[clf tuning] {kind} holdout AUC after', auc(f1, yc[hoc]))
KGC = [k for k in KG if k <= min(len(trc) - (foldc == q).sum() for q in range(K))]
oofk = np.zeros((len(KGC), len(trc)))
for q in range(K): oofk[:, foldc == q] = knn_clf(trc[foldc != q], trc[foldc == q], KGC)
cvk = [auc(p, yc[trc]) for p in oofk]; b = first_best(cvk, -1); hk = knn_clf(trc, hoc, KGC)
rec('[clf tuning] kNN tuned value (k)', KGC[b]); rec('[clf tuning] kNN CV AUC at tuned value', cvk[b])
i15 = KGC.index(KNN_K)
rec('[clf tuning] kNN holdout accuracy before', acc(hk[i15], yc[hoc])); rec('[clf tuning] kNN holdout accuracy after', acc(hk[b], yc[hoc]))
rec('[clf tuning] kNN holdout AUC before', auc(hk[i15], yc[hoc])); rec('[clf tuning] kNN holdout AUC after', auc(hk[b], yc[hoc]))

# ------------------------------------------------------------------------------------------------
# 6. Comparison table: this script's value, the page's value, the difference, and a flag beyond three significant digits
# ------------------------------------------------------------------------------------------------
print('\n=== COMPARISON WITH THE PAGE (flag = difference beyond three significant digits of the page value) ===')
print(f'{"item":<68}{"this script":>14}{"page":>13}{"difference":>13}  flag')
nflag, missing = 0, []
for label, pv in PAGE.items():
    if label not in MINE: missing.append(label); continue
    mv = MINE[label]; diff = mv - pv; flag = abs(diff) > three_sig_tol(pv) * (1 + 1e-9)
    nflag += flag
    print(f'{label:<68}{mv:>14.6g}{pv:>13.6g}{diff:>13.3g}  {"<-- FLAG" if flag else "ok"}')
print(f'\n{len(PAGE) - len(missing)} values compared; {nflag} flagged; {len(missing)} page values not produced by this script', missing if missing else '')
