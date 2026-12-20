#!/usr/bin/env Rscript
# ==============================================================================================
# BUAN/ECON 381 replication script (R).
#
# Reproduces every coefficient and every error value in the page's two benchmark tables and two tuning
# tables (regression: time_in_hospital; classification: HighBP) at the default settings:
# seed = 381, training share = 70% (1400 train / 600 holdout), K = 5 folds.
#
# It reads (from the folder this script is in, or the working directory)
#   hospital_clean.csv, cdc_clean.csv                              (the cleaned data)
#   train_row_ids_reg_seed381.csv, train_row_ids_clf_seed381.csv   (training row_ids exported from the page)
# and prints, for every value, this script's number, the page's number and the difference, flagging any
# difference beyond three significant digits.
#
# Base R only (no packages needed).   Run:  Rscript replication.R
# ==============================================================================================
SEED <- 381; K <- 5; KNN_K <- 15; KNOTS <- 3

# Folder that holds the files: the script's own folder when run with Rscript, otherwise the working directory.
args <- commandArgs(trailingOnly = FALSE)
here <- sub("^--file=", "", args[grep("^--file=", args)])
HERE <- if (length(here) == 1) dirname(normalizePath(here)) else getwd()
if (!file.exists(file.path(HERE, "hospital_clean.csv"))) HERE <- getwd()

# ----------------------------------------------------------------------------------------------
# 1. The page's seeded random number generator (mulberry32) and its shuffle.
#    The page deals the folds from a shuffle, so the same generator is needed to get the same folds.
#    R has no 32-bit unsigned integer arithmetic, so multiplication and xor are done on 16-bit halves.
# ----------------------------------------------------------------------------------------------
TWO32 <- 4294967296
imul   <- function(a, b) { ah <- a %/% 65536; al <- a %% 65536               # (a * b) mod 2^32, like Math.imul
                           (al * b + ((ah * b) %% 65536) * 65536) %% TWO32 }
xor32  <- function(a, b) bitwXor(a %/% 65536, b %/% 65536) * 65536 + bitwXor(a %% 65536, b %% 65536)
or32   <- function(a, b) bitwOr(a %/% 65536, b %/% 65536) * 65536 + bitwOr(a %% 65536, b %% 65536)
mulberry32 <- function(seed) {
  a <- seed %% TWO32
  function() {
    a <<- (a + 1831565813) %% TWO32                                            # 0x6D2B79F5
    t <- imul(xor32(a, a %/% 2^15), or32(1, a))
    t <- xor32((t + imul(xor32(t, t %/% 2^7), or32(61, t))) %% TWO32, t)
    xor32(t, t %/% 2^14) / TWO32
  }
}
shuffled <- function(n, seed) {                                                # Fisher-Yates from the end; returns 0-based positions
  r <- mulberry32(seed); a <- 0:(n - 1)
  for (i in (n - 1):1) { j <- floor(r() * (i + 1)); tmp <- a[i + 1]; a[i + 1] <- a[j + 1]; a[j + 1] <- tmp }
  a
}

# ----------------------------------------------------------------------------------------------
# 2. The page's printed values (default settings), and the comparison machinery
# ----------------------------------------------------------------------------------------------
PAGE <- c(); MINE <- c()
page <- function(label, v) PAGE[label] <<- v
rec  <- function(label, v) MINE[label] <<- as.numeric(v)

# --- regression benchmark: In-sample | Cross-validated | Holdout (RMSE, days)
reg_bench <- list("Degree 1" = c(2.760, 2.763, 2.698), "Degree 2" = c(2.746, 2.757, 2.681), "Degree 3" = c(2.746, 2.757, 2.681),
                  "Degree 4" = c(2.732, 2.746, 2.657), "Spline (3 knots)" = c(2.741, 2.759, 2.669),
                  "Multivariate linear" = c(2.620, 2.646, 2.566), "Multivariate kNN (k=15)" = c(2.543, 2.739, 2.551))
parts <- c("in-sample", "cross-validated", "holdout")
for (nm in names(reg_bench)) for (i in 1:3) page(sprintf("[reg benchmark] %s %s RMSE", nm, parts[i]), reg_bench[[nm]][i])
# --- regression coefficients (original, unstandardized scale)
reg_coef <- list("Degree 1" = c(1.686, 0.1751), "Degree 2" = c(0.9545, 0.2615, -0.001973),
                 "Degree 3" = c(0.9202, 0.2675, -0.002247, 0.000003237), "Degree 4" = c(2.267, -0.06665, 0.02169, -0.0006097, 0.000004891))
for (nm in names(reg_coef)) for (j in seq_along(reg_coef[[nm]]))
  page(sprintf("[reg coef] %s %s", nm, if (j == 1) "intercept" else paste0("x^", j - 1)), reg_coef[[nm]][j])
for (p in list(c("intercept", 1.658), c("x", 0.1438), c("N1", 0.01585), c("N2", -0.03806), c("N3", 0.005894)))
  page(sprintf("[reg coef] Spline (3 knots) %s", p[1]), as.numeric(p[2]))
LIN_NAMES <- c("num_medications", "num_lab_procedures", "num_procedures", "number_diagnoses", "number_inpatient",
               "age_40_59", "age_60_79", "age_80_plus", "gender_Male", "admit_Emergency_Urgent")
lin_page <- c(-1.173, 0.1384, 0.03278, 0.06890, 0.2082, 0.01867, 0.06243, 0.2007, 0.4720, -0.08850, 0.3291)
for (j in 1:11) page(sprintf("[reg coef] Multivariate linear %s", c("intercept", LIN_NAMES)[j]), lin_page[j])
# --- regression tuning table (ridge)
for (r in list(list("Degree 4 polynomial", 0.000100, 2.7439, 2.6565, 2.6614), list("Multivariate linear", 0.0424, 2.6459, 2.5663, 2.5643))) {
  page(sprintf("[reg tuning] %s tuned lambda", r[[1]]), r[[2]]); page(sprintf("[reg tuning] %s CV RMSE at tuned value", r[[1]]), r[[3]])
  page(sprintf("[reg tuning] %s holdout RMSE before", r[[1]]), r[[4]]); page(sprintf("[reg tuning] %s holdout RMSE after", r[[1]]), r[[5]])
}
for (r in list(list("Spline", "interior knots", 2, 2.7533, 2.6692, 2.6695), list("kNN", "k", 25, 2.7155, 2.5514, 2.5374))) {
  page(sprintf("[reg tuning] %s tuned value (%s)", r[[1]], r[[2]]), r[[3]]); page(sprintf("[reg tuning] %s CV RMSE at tuned value", r[[1]]), r[[4]])
  page(sprintf("[reg tuning] %s holdout RMSE before", r[[1]]), r[[5]]); page(sprintf("[reg tuning] %s holdout RMSE after", r[[1]]), r[[6]])
}
# --- classification benchmark: accuracy (proportion) and AUC, in-sample | cross-validated | holdout
clf_bench <- list("LPM" = list(c(.724, .714, .688), c(.793, .785, .761)), "Logit" = list(c(.727, .714, .693), c(.793, .785, .762)),
                  "Probit" = list(c(.729, .715, .692), c(.793, .785, .762)), "kNN (k=15)" = list(c(.740, .699, .687), c(.811, .748, .735)))
for (nm in names(clf_bench)) for (i in 1:3) {
  page(sprintf("[clf benchmark] %s %s accuracy", nm, parts[i]), clf_bench[[nm]][[1]][i])
  page(sprintf("[clf benchmark] %s %s AUC", nm, parts[i]), clf_bench[[nm]][[2]][i])
}
page("[clf benchmark] LPM training fitted values outside [0,1]", 64); page("[clf benchmark] LPM holdout scores outside [0,1]", 18)
page("[clf benchmark] Logit iterations", 4); page("[clf benchmark] Probit iterations", 4)
# --- classification coefficients (original input scales)
CL_NAMES <- c("BMI", "Age", "GenHlth", "PhysHlth", "MentHlth", "HighChol", "PhysActivity", "Smoker", "Sex", "Income", "Education")
clf_coef <- list(
  "LPM"    = c(-0.39065, 0.011477, 0.038208, 0.094533, -0.00082120, 0.0014437, 0.15409, -0.045143, 0.018571, 0.064909, -0.00044721, -0.018435),
  "Logit"  = c(-4.8399, 0.062143, 0.21059, 0.49094, -0.0046982, 0.0084491, 0.72204, -0.24017, 0.10394, 0.36363, 0.0082822, -0.098770),
  "Probit" = c(-2.8869, 0.037186, 0.12492, 0.29298, -0.0037225, 0.0054343, 0.43297, -0.14379, 0.060139, 0.21554, 0.0034272, -0.056725))
for (nm in names(clf_coef)) for (j in 1:12) page(sprintf("[clf coef] %s %s", nm, c("intercept", CL_NAMES)[j]), clf_coef[[nm]][j])
# --- classification tuning table (ridge, tuning metric = AUC)
for (r in list(list("LPM", 0.0791, 0.7860, .688, .687, .761, .762), list("Logit", 0.0245, 0.7861, .693, .685, .762, .763),
               list("Probit", 0.0651, 0.7861, .692, .687, .762, .763))) {
  page(sprintf("[clf tuning] %s tuned lambda", r[[1]]), r[[2]]); page(sprintf("[clf tuning] %s CV AUC at tuned value", r[[1]]), r[[3]])
  page(sprintf("[clf tuning] %s holdout accuracy before", r[[1]]), r[[4]]); page(sprintf("[clf tuning] %s holdout accuracy after", r[[1]]), r[[5]])
  page(sprintf("[clf tuning] %s holdout AUC before", r[[1]]), r[[6]]); page(sprintf("[clf tuning] %s holdout AUC after", r[[1]]), r[[7]])
}
page("[clf tuning] kNN tuned value (k)", 150); page("[clf tuning] kNN CV AUC at tuned value", 0.7771)
page("[clf tuning] kNN holdout accuracy before", .687); page("[clf tuning] kNN holdout accuracy after", .673)
page("[clf tuning] kNN holdout AUC before", .735); page("[clf tuning] kNN holdout AUC after", .749)

# half a unit in the third significant digit of the page's value; larger differences are flagged
three_sig_tol <- function(p) if (p != 0) 0.5 * 10^(floor(log10(abs(p))) - 2) else 5e-4

# ----------------------------------------------------------------------------------------------
# 3. Data, training rows from the page's exported row ids, and the page's fold assignment
# ----------------------------------------------------------------------------------------------
load_task <- function(task, datafile) {
  d   <- read.csv(file.path(HERE, datafile), stringsAsFactors = FALSE)
  ids <- read.csv(file.path(HERE, sprintf("train_row_ids_%s_seed381.csv", task)))$row_id
  is_tr <- d$row_id %in% ids
  tr <- which(is_tr); ho <- which(!is_tr)                                      # row positions (1-based), ascending, as on the page
  own <- sort(shuffled(nrow(d), SEED)[1:round(nrow(d) * 0.7)]) + 1             # check: the page's partition rule gives the same rows
  cat(sprintf("[%s] rows=%d train=%d holdout=%d; exported ids match the seed-%d partition rule: %s\n", task, nrow(d), length(tr), length(ho), SEED, identical(as.integer(tr), as.integer(own))))
  # folds: shuffle the training positions with seed + 1 and deal the shuffled order out in turn
  fold <- integer(length(tr)); p <- shuffled(length(tr), SEED + 1)
  for (k in seq_along(p)) fold[p[k] + 1] <- (k - 1) %% K
  list(d = d, tr = tr, ho = ho, fold = fold)
}
rmse    <- function(p, y) sqrt(mean((p - y)^2))
ols     <- function(D, y) qr.coef(qr(D, tol = 1e-10), y)                       # least squares by QR
std_fit <- function(X) list(m = colMeans(X), s = apply(X, 2, sd))              # training mean and sd (n - 1)
cv_oof  <- function(fit_predict, tr, fold) {                                   # out-of-fold predictions: fit on the other folds, predict the held-out fold
  oof <- numeric(length(tr))
  for (q in 0:(K - 1)) oof[fold == q] <- fit_predict(tr[fold != q], tr[fold == q])
  oof
}
first_best <- function(v, sign = 1) { b <- 1; for (i in seq_along(v)) if (sign * (v[i] - v[b]) < -1e-12) b <- i; b }   # the page's tie rule

# ==============================================================================================
# 4. REGRESSION TASK
# ==============================================================================================
cat("\n=== REGRESSION ===\n")
R <- load_task("reg", "hospital_clean.csv"); h <- R$d; tr <- R$tr; ho <- R$ho; fold <- R$fold
y <- h$time_in_hospital; x <- h$num_medications
X10 <- cbind(h$num_medications, h$num_lab_procedures, h$num_procedures, h$number_diagnoses, h$number_inpatient,
             h$age_group == "40-59", h$age_group == "60-79", h$age_group == "80+", h$gender == "Male", h$admission_type == "Emergency/Urgent") * 1.0

# --- model fitters; each takes training positions and returns coefficients and a function that predicts for given positions
poly_design <- function(v, d) sapply(0:d, function(j) v^j)
fit_poly <- function(idx, d) {
  D <- poly_design(x[idx], d); sc <- sqrt(colSums(D^2))                         # column scaling for numerical stability
  b <- ols(sweep(D, 2, sc, "/"), y[idx]) / sc                                   # raw-x coefficients
  list(b = b, f = function(r) as.vector(poly_design(x[r], d) %*% b))
}
spline_knots <- function(v, nk) {
  # training minimum, nk interior knots at evenly spaced quantiles (type 7), training maximum; duplicates dropped
  allk <- c(min(v), quantile(v, (1:nk) / (nk + 1), type = 7, names = FALSE), max(v))
  allk[c(TRUE, diff(allk) > 0)]
}
ns_basis <- function(v, kn) {
  # natural cubic spline basis, Hastie-Tibshirani-Friedman eq. 5.4: 1, x, and one term per interior knot
  M <- length(kn); last <- kn[M]
  d <- function(k) (pmax(0, v - kn[k])^3 - pmax(0, v - last)^3) / (last - kn[k])
  cbind(1, v, sapply(seq_len(M - 2), function(k) d(k) - d(M - 1)))
}
fit_spline <- function(idx, nk) {
  kn <- spline_knots(x[idx], nk); b <- ols(ns_basis(x[idx], kn), y[idx])
  list(b = b, kn = kn, f = function(r) as.vector(ns_basis(x[r], kn) %*% b))
}
fit_lin <- function(idx) {
  b <- ols(cbind(1, X10[idx, ]), y[idx])
  list(b = b, f = function(r) as.vector(cbind(1, X10[r, , drop = FALSE]) %*% b))
}
knn_sweep <- function(Xall, yall, tr_idx, q_idx, kgrid) {
  # kNN scores for every k in kgrid at once. Inputs standardized with the training mean and sd; squared distances rounded to
  # 9 decimals; ties go to the earlier training row. Returns a matrix [length(kgrid), length(q_idx)].
  sf <- std_fit(Xall[tr_idx, , drop = FALSE]); Z <- sweep(sweep(Xall[tr_idx, , drop = FALSE], 2, sf$m), 2, sf$s, "/")
  Q <- sweep(sweep(Xall[q_idx, , drop = FALSE], 2, sf$m), 2, sf$s, "/"); yt <- yall[tr_idx]; n <- nrow(Z)
  out <- matrix(0, length(kgrid), length(q_idx))
  for (qi in seq_along(q_idx)) {
    d <- floor(rowSums((Z - rep(Q[qi, ], each = n))^2) * 1e9 + 0.5) / 1e9
    cum <- cumsum(yt[order(d, seq_len(n))[1:max(kgrid)]])
    out[, qi] <- cum[kgrid] / kgrid
  }
  out
}

# --- benchmark table: in-sample, cross-validated (pooled out-of-fold RMSE) and holdout RMSE for the seven candidates
models <- list()
for (d in 1:4) local({ dd <- d; models[[paste("Degree", dd)]] <<- function(idx) fit_poly(idx, dd)$f })
models[["Spline (3 knots)"]]         <- function(idx) fit_spline(idx, KNOTS)$f
models[["Multivariate linear"]]      <- function(idx) fit_lin(idx)$f
models[["Multivariate kNN (k=15)"]]  <- function(idx) function(r) knn_sweep(X10, y, idx, r, KNN_K)[1, ]
for (nm in names(models)) {
  fitter <- models[[nm]]
  rec(sprintf("[reg benchmark] %s in-sample RMSE", nm), rmse(fitter(tr)(tr), y[tr]))
  oof <- cv_oof(function(a, b) fitter(a)(b), tr, fold)
  rec(sprintf("[reg benchmark] %s cross-validated RMSE", nm), rmse(oof, y[tr]))
  rec(sprintf("[reg benchmark] %s holdout RMSE", nm), rmse(fitter(tr)(ho), y[ho]))
}
# --- coefficients, original scale, fitted on all training rows
for (d in 1:4) { b <- fit_poly(tr, d)$b; for (j in seq_along(b)) rec(sprintf("[reg coef] Degree %d %s", d, if (j == 1) "intercept" else paste0("x^", j - 1)), b[j]) }
sp <- fit_spline(tr, KNOTS); cat("spline knots (training min, interior, max):", sp$kn, "\n")
for (j in 1:5) rec(sprintf("[reg coef] Spline (3 knots) %s", c("intercept", "x", "N1", "N2", "N3")[j]), sp$b[j])
bl <- fit_lin(tr)$b; for (j in 1:11) rec(sprintf("[reg coef] Multivariate linear %s", c("intercept", LIN_NAMES)[j]), bl[j])

# --- tuning table. Ridge: inputs standardized with training statistics, intercept not penalized, minimize MSE + lambda * sum(beta^2)
LAMS <- c(0, 10^(-4 + 5 * (0:59) / 59))                                         # grid: 0, then 60 log-spaced values from 1e-4 to 10
ridge_fit <- function(F, idx, lam) {
  # standardize the features with the rows in idx, center y, solve (G + lam I) beta = g with G = Z'Z/n, g = Z'yc/n
  sf <- std_fit(F[idx, , drop = FALSE]); Z <- sweep(sweep(F[idx, , drop = FALSE], 2, sf$m), 2, sf$s, "/"); yb <- mean(y[idx]); n <- length(idx)
  beta <- solve(crossprod(Z) / n + lam * diag(ncol(Z)), crossprod(Z, y[idx] - yb) / n)
  function(r) as.vector(yb + sweep(sweep(F[r, , drop = FALSE], 2, sf$m), 2, sf$s, "/") %*% beta)
}
tune_ridge <- function(F, label) {
  cv <- sapply(LAMS, function(lam) rmse(cv_oof(function(a, b) ridge_fit(F, a, lam)(b), tr, fold), y[tr]))
  best <- first_best(cv)
  rec(sprintf("[reg tuning] %s tuned lambda", label), LAMS[best]); rec(sprintf("[reg tuning] %s CV RMSE at tuned value", label), cv[best])
  rec(sprintf("[reg tuning] %s holdout RMSE before", label), rmse(ridge_fit(F, tr, 0)(ho), y[ho]))
  rec(sprintf("[reg tuning] %s holdout RMSE after", label), rmse(ridge_fit(F, tr, LAMS[best])(ho), y[ho]))
}
tune_ridge(cbind(x, x^2, x^3, x^4), "Degree 4 polynomial")
tune_ridge(X10, "Multivariate linear")
# spline: number of interior knots 1..5, chosen by the same cross-validation
cvs <- hos <- numeric(5)
for (nk in 1:5) {
  cvs[nk] <- rmse(cv_oof(function(a, b) fit_spline(a, nk)$f(b), tr, fold), y[tr]); hos[nk] <- rmse(fit_spline(tr, nk)$f(ho), y[ho])
}
b <- first_best(cvs)
rec("[reg tuning] Spline tuned value (interior knots)", b); rec("[reg tuning] Spline CV RMSE at tuned value", cvs[b])
rec("[reg tuning] Spline holdout RMSE before", hos[KNOTS]); rec("[reg tuning] Spline holdout RMSE after", hos[b])
# kNN: k over a grid (only values no larger than the smallest training part of a fold)
KG <- c(1, 3, 5, 7, 9, 11, 15, 20, 25, 30, 40, 50, 75, 100, 150, 200)
kg <- KG[KG <= min(sapply(0:(K - 1), function(q) length(tr) - sum(fold == q)))]
sse <- numeric(length(kg))
for (q in 0:(K - 1)) { a <- tr[fold != q]; bq <- tr[fold == q]; sse <- sse + rowSums((knn_sweep(X10, y, a, bq, kg) - rep(y[bq], each = length(kg)))^2) }
cvk <- sqrt(sse / length(tr)); hok <- apply(knn_sweep(X10, y, tr, ho, kg), 1, function(p) rmse(p, y[ho])); b <- first_best(cvk)
rec("[reg tuning] kNN tuned value (k)", kg[b]); rec("[reg tuning] kNN CV RMSE at tuned value", cvk[b])
rec("[reg tuning] kNN holdout RMSE before", hok[which(kg == KNN_K)]); rec("[reg tuning] kNN holdout RMSE after", hok[b])

# ==============================================================================================
# 5. CLASSIFICATION TASK
# ==============================================================================================
cat("\n=== CLASSIFICATION ===\n")
C <- load_task("clf", "cdc_clean.csv"); cd <- C$d; trc <- C$tr; hoc <- C$ho; foldc <- C$fold
yc <- cd$HighBP; XC <- as.matrix(cd[, CL_NAMES]); storage.mode(XC) <- "double"
EPS <- .Machine$double.eps
auc <- function(p, yy) { r <- rank(p); n1 <- sum(yy); (sum(r[yy == 1]) - n1 * (n1 + 1) / 2) / (n1 * (length(yy) - n1)) }   # average ranks: ties count 1/2
acc <- function(p, yy, thr = 0.5) mean((p >= thr) == (yy == 1))

design <- function(idx) cbind(1, XC[idx, , drop = FALSE])
fit_clf <- function(kind, idx) {
  # returns coefficients, iteration count and a function that scores given positions
  A <- design(idx)
  if (kind == "LPM") { b <- ols(A, yc[idx]); return(list(b = b, it = NA, f = function(r) as.vector(design(r) %*% b))) }
  fam <- binomial(link = tolower(kind))                                        # glm.fit = R's own Fisher scoring; it stops when |dev - devold| / (|dev| + 0.1) < 1e-8
  g <- suppressWarnings(glm.fit(A, yc[idx], family = fam))
  b <- g$coefficients
  list(b = b, it = g$iter, f = function(r) as.vector(fam$linkinv(design(r) %*% b)))
}
knn_clf <- function(tr_idx, q_idx, kgrid) knn_sweep(XC, yc, tr_idx, q_idx, kgrid)    # share of HighBP = 1 among the k nearest training rows

# --- benchmark table: accuracy at 50% and AUC, in-sample / cross-validated (pooled out-of-fold predictions) / holdout
bench <- list("LPM" = function(idx) fit_clf("LPM", idx)$f, "Logit" = function(idx) fit_clf("Logit", idx)$f, "Probit" = function(idx) fit_clf("Probit", idx)$f,
              "kNN (k=15)" = function(idx) function(r) knn_clf(idx, r, KNN_K)[1, ])
for (nm in names(bench)) {
  fitter <- bench[[nm]]; f <- fitter(trc); p_in <- f(trc); p_ho <- f(hoc); oof <- cv_oof(function(a, b) fitter(a)(b), trc, foldc)
  sets <- list(list("in-sample", p_in, yc[trc]), list("cross-validated", oof, yc[trc]), list("holdout", p_ho, yc[hoc]))
  for (s in sets) { rec(sprintf("[clf benchmark] %s %s accuracy", nm, s[[1]]), acc(s[[2]], s[[3]])); rec(sprintf("[clf benchmark] %s %s AUC", nm, s[[1]]), auc(s[[2]], s[[3]])) }
  if (nm == "LPM") {
    rec("[clf benchmark] LPM training fitted values outside [0,1]", sum(p_in < 0 | p_in > 1))
    rec("[clf benchmark] LPM holdout scores outside [0,1]", sum(p_ho < 0 | p_ho > 1))
  }
}
for (kind in c("LPM", "Logit", "Probit")) {
  fit <- fit_clf(kind, trc)
  for (j in 1:12) rec(sprintf("[clf coef] %s %s", kind, c("intercept", CL_NAMES)[j]), fit$b[j])
  if (!is.na(fit$it)) {
    rec(sprintf("[clf benchmark] %s iterations", kind), fit$it)
    pr <- fit$f(hoc) >= .5; yy <- yc[hoc]
    cat(sprintf("%s holdout confusion matrix (rows actual 0/1, columns predicted 0/1): TN=%d FP=%d FN=%d TP=%d\n", kind, sum(!pr & yy == 0), sum(pr & yy == 0), sum(!pr & yy == 1), sum(pr & yy == 1)))
  }
}

# --- tuning table (ridge, metric = cross-validated AUC). Inputs standardized with training statistics; intercept not penalized.
# Objective: LPM  (1/2) MSE + lambda * sum(beta^2);  logit/probit  mean negative log-likelihood + lambda * sum(beta^2).
LAMC <- c(0, 10^(-5 + 5 * (0:59) / 59))                                         # grid: 0, then 60 log-spaced values from 1e-5 to 1
ridge_clf <- function(kind, idx, lam) {
  # lambda = 0: the unpenalized fit. Otherwise penalized Fisher scoring on standardized inputs: each step solves
  # (A + 2 lam D) beta = c with A = X'WX/n, c = X'Wz/n and D = diag(0, 1, ..., 1) (no penalty on the intercept).
  if (lam == 0) return(fit_clf(kind, idx)$f)
  sf <- std_fit(XC[idx, , drop = FALSE]); Z <- cbind(1, sweep(sweep(XC[idx, , drop = FALSE], 2, sf$m), 2, sf$s, "/")); yy <- yc[idx]; n <- length(idx)
  D <- diag(c(0, rep(1, ncol(XC))))
  if (kind == "LPM") { b <- solve(crossprod(Z) / n + 2 * lam * D, crossprod(Z, yy) / n); inv <- function(e) e }
  else {
    fam <- binomial(link = tolower(kind)); inv <- fam$linkinv
    b <- c(fam$linkfun(mean(yy)), rep(0, ncol(XC)))                              # start at the null model
    for (it in 1:50) {
      eta <- as.vector(Z %*% b); mu <- inv(eta); me <- fam$mu.eta(eta); z <- eta + (yy - mu) / me; w <- me^2 / pmax(mu * (1 - mu), EPS)
      nb <- solve(crossprod(Z, Z * w) / n + 2 * lam * D, crossprod(Z, w * z) / n)
      ch <- max(abs(nb - b)); b <- as.vector(nb); if (ch < 1e-9) break
    }
  }
  b <- as.vector(b)
  function(r) as.vector(inv(b[1] + sweep(sweep(XC[r, , drop = FALSE], 2, sf$m), 2, sf$s, "/") %*% b[-1]))
}
for (kind in c("LPM", "Logit", "Probit")) {
  cv <- sapply(LAMC, function(lam) auc(cv_oof(function(a, b) ridge_clf(kind, a, lam)(b), trc, foldc), yc[trc]))
  best <- first_best(cv, -1)                                                    # larger AUC is better
  f0 <- ridge_clf(kind, trc, 0)(hoc); f1 <- ridge_clf(kind, trc, LAMC[best])(hoc)
  rec(sprintf("[clf tuning] %s tuned lambda", kind), LAMC[best]); rec(sprintf("[clf tuning] %s CV AUC at tuned value", kind), cv[best])
  rec(sprintf("[clf tuning] %s holdout accuracy before", kind), acc(f0, yc[hoc])); rec(sprintf("[clf tuning] %s holdout accuracy after", kind), acc(f1, yc[hoc]))
  rec(sprintf("[clf tuning] %s holdout AUC before", kind), auc(f0, yc[hoc])); rec(sprintf("[clf tuning] %s holdout AUC after", kind), auc(f1, yc[hoc]))
}
KGC <- KG[KG <= min(sapply(0:(K - 1), function(q) length(trc) - sum(foldc == q)))]
oofk <- matrix(0, length(KGC), length(trc))
for (q in 0:(K - 1)) oofk[, foldc == q] <- knn_clf(trc[foldc != q], trc[foldc == q], KGC)
cvk <- apply(oofk, 1, function(p) auc(p, yc[trc])); b <- first_best(cvk, -1); hk <- knn_clf(trc, hoc, KGC); i15 <- which(KGC == KNN_K)
rec("[clf tuning] kNN tuned value (k)", KGC[b]); rec("[clf tuning] kNN CV AUC at tuned value", cvk[b])
rec("[clf tuning] kNN holdout accuracy before", acc(hk[i15, ], yc[hoc])); rec("[clf tuning] kNN holdout accuracy after", acc(hk[b, ], yc[hoc]))
rec("[clf tuning] kNN holdout AUC before", auc(hk[i15, ], yc[hoc])); rec("[clf tuning] kNN holdout AUC after", auc(hk[b, ], yc[hoc]))

# ----------------------------------------------------------------------------------------------
# 6. Comparison table: this script's value, the page's value, the difference, and a flag beyond three significant digits
# ----------------------------------------------------------------------------------------------
cat("\n=== COMPARISON WITH THE PAGE (flag = difference beyond three significant digits of the page value) ===\n")
cat(sprintf("%-68s%14s%13s%13s  %s\n", "item", "this script", "page", "difference", "flag"))
nflag <- 0; missing <- c()
for (label in names(PAGE)) {
  if (is.na(MINE[label])) { missing <- c(missing, label); next }
  mv <- MINE[[label]]; pv <- PAGE[[label]]; diff <- mv - pv; flag <- abs(diff) > three_sig_tol(pv) * (1 + 1e-9); nflag <- nflag + flag
  cat(sprintf("%-68s%14s%13s%13s  %s\n", label, formatC(mv, digits = 6, format = "g"), formatC(pv, digits = 6, format = "g"), formatC(diff, digits = 3, format = "g"), if (flag) "<-- FLAG" else "ok"))
}
cat(sprintf("\n%d values compared; %d flagged; %d page values not produced by this script %s\n", length(PAGE) - length(missing), nflag, length(missing), paste(missing, collapse = "; ")))
