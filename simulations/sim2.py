"""Simulation II: doubleton visit sets vs the whole trajectory (main text and
Supplementary Material).

eGFR at a baseline visit (observed by design) and four annual follow-ups,
Y_it = 90 - 5 Z_i + (t-1) x_i' theta + b_i + eps_it with contaminated-normal
errors. theta is estimated by smoothed median regression of the within-subject
pairwise slopes (bandwidth 0.75). Estimators: oracle, WCC / VA-PPI-F / VA-PPI-M
under the whole trajectory, WOV / VA-PPI-F / VA-PPI-M under doubleton visit sets
(with the extra rule r°, K = 4), MICE-PMM and correctly specified MI.
"""

from itertools import combinations, product

import numpy as np
import pandas as pd
from scipy.optimize import root
from scipy.special import expit
from scipy.stats import norm

from common import (ObservationModelFit, augment, completed_outcomes, covariance_from_if,
                    estimate_rows, filtered_reference_sample, filtered_reference_sensitivity,
                    fit_visit_logistic_mle, pattern_probability, pattern_weighted_if, rubin,
                    run_r_imputer)

THETA = np.array([-2.0, 0.8, -0.5])
PARAMS = ("control_slope", "treatment_effect", "risk_factor_effect")
T = 5
TIMES = np.arange(T, dtype=float)                  # years since baseline
PAIRS = np.array(list(combinations(range(T), 2)))
INTERVALS = TIMES[PAIRS[:, 1]] - TIMES[PAIRS[:, 0]]
BANDWIDTH = 0.75
LEVEL, RISK_LEVEL, TAU = 90.0, -5.0, 5.0
P_CONTAM, CONTAM_RATIO, RESID_VAR = 0.05, 4.0, 16.0
SIGMA0 = np.sqrt(RESID_VAR / (1 + P_CONTAM * (CONTAM_RATIO**2 - 1)))   # 3.024
SIGMA1 = CONTAM_RATIO * SIGMA0                                         # 12.095
# Follow-up observation model (Supplementary Material, Simulation II design): visit
# intercepts alpha_t^int and coefficients of the observed-history features
ALPHA_INT = (1.35, 0.40, -0.30, -1.00)
COEF = np.array([0.20, 0.20, 0.10, -0.15, 0.25, np.log(2.0)])  # A, Z, L, Ybar, D_prev, 1(Y_last<85)


# ---------------------------------------------------------------------------
# Data generation
# ---------------------------------------------------------------------------
def simulate(n, seed, sigma_pred):
    """Return X = (1, A, Z), full outcomes Y, response R and predictions Y_tilde.

    The follow-ups are drawn first; the random intercept is then redrawn from its
    conditional distribution given the follow-ups before the baseline is drawn.
    This gives exactly the joint law of the model above (b_i ~ N(0, 25))."""
    rng = np.random.default_rng(seed)
    A = rng.binomial(1, 0.5, size=n).astype(float)
    Z = rng.normal(size=n)
    X = np.column_stack([np.ones(n), A, Z])
    level = LEVEL + RISK_LEVEL * Z
    follow_times = TIMES[1:]
    mean = level[:, None] + (X @ THETA)[:, None] * follow_times[None, :]
    b = rng.normal(scale=TAU, size=n)
    contaminated = rng.binomial(1, P_CONTAM, size=(n, T - 1))
    sd = np.where(contaminated == 1, SIGMA1, SIGMA0)
    Y_follow = mean + b[:, None] + rng.normal(size=(n, T - 1)) * sd
    pred_follow = Y_follow + np.random.default_rng(seed + 1_000_003).normal(scale=sigma_pred, size=(n, T - 1))

    residual = Y_follow - level[:, None] - (X @ THETA)[:, None] * follow_times
    posterior_var = 1 / (1 / TAU**2 + (1 / sd**2).sum(axis=1))
    posterior_mean = posterior_var * (residual / sd**2).sum(axis=1)
    rng0 = np.random.default_rng(np.random.SeedSequence([seed, 81_507]))
    b = rng0.normal(posterior_mean, np.sqrt(posterior_var))
    baseline_sd = np.where(rng0.binomial(1, P_CONTAM, size=n), SIGMA1, SIGMA0)
    Y0 = level + b + rng0.normal(scale=baseline_sd)
    pred0 = Y0 + rng0.normal(scale=sigma_pred, size=n)

    Y = np.column_stack([Y0, Y_follow])
    Y_tilde = np.column_stack([pred0, pred_follow])
    R = np.ones((n, T), dtype=int)
    rng_r = np.random.default_rng(seed + 17_003)
    for t in range(1, T):
        R[:, t] = rng_r.random(n) < expit(ALPHA_INT[t - 1] + followup_features(X, R, Y, t) @ COEF)
    return X, Y, R, Y_tilde


def followup_features(X, R, Y, t):
    """Predictors of R_it (t >= 1) from the observed history."""
    seen = R[:, 1:t].astype(bool)
    count = seen.sum(axis=1)
    total = np.where(seen, Y[:, 1:t], 0).sum(axis=1)
    history_mean = np.where(count > 0, (total / np.maximum(count, 1) - 90) / 10, 0)
    last = np.where(R[:, :t], np.arange(t), 0).max(axis=1)      # baseline if no follow-up
    low = Y[np.arange(len(Y)), last] < 85.0
    previous = R[:, t - 1] if t > 1 else np.zeros(len(Y))
    return np.column_stack([X[:, 1], X[:, 2], count > 0, history_mean, previous, low])


def fit_observation_model(X, R, Y):
    Y_obs = np.where(R == 1, Y, np.nan)
    fit = fit_visit_logistic_mle([followup_features(X, R, Y_obs, t) for t in range(1, T)], R[:, 1:])
    n = len(R)       # prepend the baseline: p = 1, no coefficients
    return ObservationModelFit(np.column_stack([np.ones(n), fit.p_visit]),
                               (np.empty((n, 0)), *fit.design), fit.score, fit.information,
                               (slice(0, 0), *fit.blocks))


# ---------------------------------------------------------------------------
# Whole-trajectory estimating equation: sum over the 10 pairs, one weight per subject
# ---------------------------------------------------------------------------
def smoothed_median_score(theta, Y, X):
    """Subject-level smoothed median estimating function over the 10 pairwise
    slopes and its derivative in theta."""
    slopes = (Y[:, PAIRS[:, 1]] - Y[:, PAIRS[:, 0]]) / INTERVALS
    u = (slopes - (X @ theta)[:, None]) / BANDWIDTH
    psi = X * (2 * norm.cdf(u) - 1).sum(axis=1)[:, None]
    jac = -np.einsum("n,np,nq->npq", (2 * norm.pdf(u) / BANDWIDTH).sum(axis=1), X, X)
    return psi, jac


def solve_trajectory(Y, X, index, weights, n, start=None):
    if start is None:     # least squares on the pairwise slopes
        slopes = (Y[:, PAIRS[:, 1]] - Y[:, PAIRS[:, 0]]) / INTERVALS
        start = np.linalg.lstsq(np.repeat(X, len(PAIRS), axis=0), slopes.reshape(-1), rcond=None)[0]
    sol = root(lambda th: np.sum(weights[:, None] * smoothed_median_score(th, Y, X)[0], axis=0) / n, start,
               method="hybr")
    if not sol.success:
        raise RuntimeError(sol.message)
    psi, jac = smoothed_median_score(sol.x, Y, X)
    contribution = np.zeros((n, 3))
    contribution[index] = weights[:, None] * psi
    bread = np.sum(weights[:, None, None] * jac, axis=0) / n
    return {"theta": sol.x, "contribution": contribution, "bread": bread,
            "phi": -contribution @ np.linalg.inv(bread).T}


def fit_whole_trajectory(Y, R, prediction, X, obs_model):
    n = len(X)
    pattern_prob = pattern_probability(R, obs_model.p_visit)
    complete = np.flatnonzero(R.all(axis=1))
    wcc = solve_trajectory(Y[complete], X[complete], complete, 1 / pattern_prob[complete], n)
    phi_wcc = pattern_weighted_if(wcc, obs_model)
    out = {"WCC": (wcc["theta"], phi_wcc)}
    contrasts = {"F": [], "M": []}
    for pattern in product([0, 1], repeat=T):
        pattern = np.array(pattern)
        if not pattern[0] or pattern.all():      # 15 incomplete patterns keep the baseline
            continue
        unmasked = pattern.astype(bool)

        def solve(index, weights, filtered=False):
            fit = solve_trajectory(np.where(unmasked, Y[index], prediction[index]), X[index], index,
                                   weights, n, start=wcc["theta"])
            if filtered:
                B = filtered_reference_sensitivity(fit["contribution"], obs_model, pattern)
                return fit["theta"], -(fit["contribution"] + obs_model.alpha_if @ B.T) @ np.linalg.pinv(fit["bread"]).T
            return fit["theta"], pattern_weighted_if(fit, obs_model)

        g_obs, phi_obs = solve(complete, 1 / pattern_prob[complete])
        index, weights = filtered_reference_sample(R, obs_model.p_visit, pattern)
        g_filt, phi_filt = solve(index, weights, filtered=True)
        exact = np.flatnonzero((R == pattern).all(axis=1))
        g_mis, phi_mis = solve(exact, 1 / pattern_prob[exact])
        contrasts["F"].append((g_obs - g_filt, phi_obs - phi_filt))
        contrasts["M"].append((g_obs - g_mis, phi_obs - phi_mis))
    for ref, items in contrasts.items():
        out[f"VA-PPI-{ref} (whole trajectory)"] = augment(phi_wcc, wcc["theta"], items, rcond=1e-10)
    return out


# ---------------------------------------------------------------------------
# Doubleton visit sets: one weight per pair
# ---------------------------------------------------------------------------
def pair_weights(R, p, mask):
    """Weights of each pair and their derivatives d log(weight) / d logit(p_t).

    mask = None: observed weights (both outcomes observed);
    mask = ("F", r) or ("M", r): filtered / missing-exact weights under the
    masking pattern r. The baseline (p = 1) never carries a factor."""
    n = len(R)
    weights = np.ones((n, len(PAIRS)))
    dlogw = np.zeros((n, len(PAIRS), T))
    for k, pair in enumerate(PAIRS):
        for position, t in enumerate(pair):
            if t == 0:
                continue
            unmasked = 1 if mask is None else mask[1][position]
            if mask is not None and mask[0] == "F" and unmasked == 0:
                continue
            weights[:, k] *= R[:, t] / p[:, t] if unmasked else (1 - R[:, t]) / (1 - p[:, t])
            dlogw[:, k, t] = p[:, t] - unmasked
    return weights, dlogw


def pair_equation(theta, slopes, X, weights):
    u = (slopes - (X @ theta)[:, None]) / BANDWIDTH
    signed = weights * (2 * norm.cdf(u) - 1)
    score = X * signed.sum(axis=1)[:, None]
    bread = -(X.T * (weights * (2 / BANDWIDTH) * norm.pdf(u)).sum(axis=1)) @ X / len(X)
    return score, bread, signed


def solve_pairs(slopes, X, weights, dlogw, obs_model, start):
    slopes = np.where(weights != 0, slopes, 0.0)
    sol = root(lambda th: pair_equation(th, slopes, X, weights)[0].mean(axis=0), start,
               jac=lambda th: pair_equation(th, slopes, X, weights)[1])
    contribution, bread, signed = pair_equation(sol.x, slopes, X, weights)
    sensitivity = np.zeros((3, obs_model.score.shape[1]))
    for t, (design, block) in enumerate(zip(obs_model.design, obs_model.blocks)):
        sensitivity[:, block] = X.T @ ((signed * dlogw[:, :, t]).sum(axis=1)[:, None] * design) / len(X)
    inverse = np.linalg.inv(bread)
    return sol.x, -(contribution + obs_model.alpha_if @ sensitivity.T) @ inverse.T


def fit_pairwise(Y, R, prediction, X, obs_model):
    p = obs_model.p_visit
    slopes_obs = (Y[:, PAIRS[:, 1]] - Y[:, PAIRS[:, 0]]) / INTERVALS
    theta, phi = solve_pairs(slopes_obs, X, *pair_weights(R, p, None), obs_model, np.zeros(3))
    contrasts = {"F": [], "M": []}
    baseline_pair = PAIRS[:, 0] == 0
    for pattern in ((1, 0), (0, 1), (0, 0)):
        # rule of `pattern`: inadmissible on the pairs with the baseline unless it keeps
        # the baseline; there both outcomes are predicted and the weight is one
        admissible = ~baseline_pair | (pattern[0] == 1)
        earlier = np.where((admissible & bool(pattern[0]))[None, :], Y[:, PAIRS[:, 0]], prediction[:, PAIRS[:, 0]])
        later = np.where((admissible & bool(pattern[1]))[None, :], Y[:, PAIRS[:, 1]], prediction[:, PAIRS[:, 1]])
        slopes = (later - earlier) / INTERVALS
        w, dlogw = pair_weights(R, p, None)
        w[:, ~admissible], dlogw[:, ~admissible] = 1.0, 0.0
        g_obs, phi_obs = solve_pairs(slopes, X, w, dlogw, obs_model, theta)
        for ref in contrasts:
            w, dlogw = pair_weights(R, p, (ref, pattern))
            w[:, ~admissible], dlogw[:, ~admissible] = 1.0, 0.0
            g_ref, phi_ref = solve_pairs(slopes, X, w, dlogw, obs_model, theta)
            contrasts[ref].append((g_obs - g_ref, phi_obs - phi_ref))
    # rule r°: (1, 0) on the pairs with the baseline, (0, 0) on the others, that is,
    # keep the baseline and predict every follow-up
    r_circ_outcomes = prediction.copy()
    r_circ_outcomes[:, 0] = Y[:, 0]
    slopes = (r_circ_outcomes[:, PAIRS[:, 1]] - r_circ_outcomes[:, PAIRS[:, 0]]) / INTERVALS
    g_obs, phi_obs = solve_pairs(slopes, X, *pair_weights(R, p, None), obs_model, theta)
    w = np.ones((len(X), len(PAIRS)))
    g_filt, phi_filt = solve_pairs(slopes, X, w, np.zeros((*w.shape, T)), obs_model, theta)
    w, dlogw = pair_weights(R, p, ("M", (0, 0)))
    w10, dlogw10 = pair_weights(R, p, ("M", (1, 0)))
    w[:, baseline_pair], dlogw[:, baseline_pair] = w10[:, baseline_pair], dlogw10[:, baseline_pair]
    g_mis, phi_mis = solve_pairs(slopes, X, w, dlogw, obs_model, theta)
    contrasts["F"].append((g_obs - g_filt, phi_obs - phi_filt))
    contrasts["M"].append((g_obs - g_mis, phi_obs - phi_mis))
    out = {"WOV (pairwise)": (theta, phi)}
    for ref, items in contrasts.items():
        out[f"VA-PPI-{ref} (pairwise)"] = augment(phi, theta, items, rcond=1e-10)
    return out


# ---------------------------------------------------------------------------
# Multiple imputation
# ---------------------------------------------------------------------------
def contaminated_normal_mi(Y, X, m, seed, burnin=200, thin=10):
    """Correctly specified MI: data-augmentation Gibbs sampler for the
    contaminated-normal random-intercept model (g = contamination indicators);
    returns rows (imputation, row_index, Y_imp) in long (id, time) order."""
    rng = np.random.default_rng(seed)
    n = len(Y)
    design = np.stack([np.ones((n, T)), np.broadcast_to(X[:, 2, None], (n, T)),
                       np.broadcast_to(TIMES, (n, T)), X[:, 1, None] * TIMES,
                       X[:, 2, None] * TIMES], axis=2)
    observed = np.isfinite(Y)
    subject = np.broadcast_to(np.arange(n)[:, None], (n, T))[observed]
    y_obs, w_obs = Y[observed], design[observed]
    # starting values
    beta = np.linalg.lstsq(w_obs, y_obs, rcond=None)[0]
    raw = y_obs - w_obs @ beta
    count = np.bincount(subject, minlength=n)
    b = np.bincount(subject, weights=raw, minlength=n) / count
    residual = raw - b[subject]
    g = np.abs(residual) > 2.5 * np.median(np.abs(residual)) / norm.ppf(0.75)
    s0, s1 = float(np.mean(residual[~g] ** 2)), float(np.mean(residual[g] ** 2))
    tau2, rho = float(np.mean(b**2)), float(np.mean(g))

    def inv_gamma(shape, rate):
        return float(1.0 / rng.gamma(shape, 1.0 / rate))

    prior_precision = np.eye(design.shape[2]) / 10_000.0          # N(0, 100^2)
    missing = np.flatnonzero(~observed.ravel())
    missing_subject = np.repeat(np.arange(n), T)[missing]
    w_missing = design.reshape(n * T, -1)[missing]
    saved = []
    for iteration in range(burnin + m * thin):
        variance = np.where(g, s1, s0)
        cov = np.linalg.inv(prior_precision + (w_obs.T / variance) @ w_obs)
        beta = rng.multivariate_normal(cov @ (w_obs.T @ ((y_obs - b[subject]) / variance)), cov)
        resid_b = y_obs - w_obs @ beta
        weight = 1.0 / variance
        b_var = 1.0 / (1.0 / tau2 + np.bincount(subject, weights=weight, minlength=n))
        b_mean = b_var * np.bincount(subject, weights=weight * resid_b, minlength=n)
        b = rng.normal(b_mean, np.sqrt(b_var))
        residual = resid_b - b[subject]
        log_odds = (np.log(rho / (1 - rho)) + 0.5 * np.log(s0 / s1)
                    - 0.5 * residual**2 * (1 / s1 - 1 / s0))
        g = rng.uniform(size=len(y_obs)) < expit(log_odds)
        rho = rng.beta(1 + g.sum(), 1 + len(g) - g.sum())
        while rho >= 0.5:                                         # rho ~ U(0, 0.5) prior
            rho = rng.beta(1 + g.sum(), 1 + len(g) - g.sum())
        s0 = inv_gamma(2 + 0.5 * (~g).sum(), 2 + 0.5 * np.sum(residual[~g] ** 2))
        while s0 >= s1:                                           # sigma0^2 < sigma1^2
            s0 = inv_gamma(2 + 0.5 * (~g).sum(), 2 + 0.5 * np.sum(residual[~g] ** 2))
        s1 = inv_gamma(2 + 0.5 * g.sum(), 2 + 0.5 * np.sum(residual[g] ** 2))
        while s1 <= s0:
            s1 = inv_gamma(2 + 0.5 * g.sum(), 2 + 0.5 * np.sum(residual[g] ** 2))
        tau2 = inv_gamma(2 + 0.5 * n, 2 + 0.5 * np.sum(b**2))
        if iteration >= burnin and (iteration - burnin + 1) % thin == 0:
            g_mis = rng.uniform(size=len(missing)) < rho
            saved.append(w_missing @ beta + b[missing_subject]
                         + rng.normal(size=len(missing)) * np.sqrt(np.where(g_mis, s1, s0)))
    return pd.DataFrame({"row_index": np.tile(missing + 1, m),
                         "imputation": np.repeat(np.arange(1, m + 1), len(missing)),
                         "Y_imp": np.concatenate(saved)})


def fit_mi(Y, R, X, method, seed, m=20):
    """MI estimate with Rubin's rules (normal intervals); completed data are
    analysed by the full-data smoothed-median estimator."""
    n = len(Y)
    Y_obs = np.where(R == 1, Y, np.nan)
    if method == "MICE":
        frame = pd.DataFrame({"id": np.repeat(np.arange(n), T), "time": np.tile(np.arange(T), n),
                              "treatment": np.repeat(X[:, 1], T), "risk_factor": np.repeat(X[:, 2], T),
                              "Y": Y_obs.ravel(),
                              "pattern": np.repeat(R @ (2 ** np.arange(T - 1, -1, -1)), T)})
        draws = run_r_imputer(frame, "mice_sim2.R", [5], m, seed)
    else:
        draws = contaminated_normal_mi(Y_obs, X, m, seed)
    thetas, covs = [], []
    for y in completed_outcomes(Y_obs.ravel(), draws, m):
        fit = solve_trajectory(y.reshape(n, T), X, np.arange(n), np.ones(n), n)
        thetas.append(fit["theta"])
        covs.append(covariance_from_if(fit["phi"], df_correction=True))
    return rubin(thetas, covs)


def run_replication(r, n=50_000, sigma_pred=0.5, mi=False):
    X, Y, R, Y_tilde = simulate(n, r + 2026, sigma_pred)
    Y_obs = np.where(R == 1, Y, np.nan)
    oracle = solve_trajectory(Y, X, np.arange(n), np.ones(n), n)
    fits = {"Oracle": (oracle["theta"], oracle["phi"])}
    obs_model = fit_observation_model(X, R, Y)
    fits.update(fit_whole_trajectory(Y_obs, R, Y_tilde, X, obs_model))
    fits.update(fit_pairwise(Y_obs, R, Y_tilde, X, obs_model))
    rows = []
    for name, (theta, phi) in fits.items():
        rows += estimate_rows(name, theta, covariance_from_if(phi, df_correction=True), PARAMS)
    if mi:
        for name, method, seed in (("MI (MICE)", "MICE", r + 88_001), ("MI (correct)", "correct", r + 99_001)):
            theta, cov, critical = fit_mi(Y, R, X, method, seed)
            rows += estimate_rows(name, theta, cov, PARAMS, critical)
    return rows
