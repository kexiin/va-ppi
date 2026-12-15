"""DR extension under misspecified observation models (Supplementary Material).

Data as in Simulation I (n = 5000, sigma_pred = 0.5). Two observation
mechanisms: "X+Y" (Simulation I: depends on past observed outcomes) and
"X-only" (outcome-history terms removed). Each is fitted by the correct or an
intercept-only ("wrong") visit-specific logistic model, and combined with a
correctly specified or omitted (q = 0) conditional-mean correction and with
calibrated or uncalibrated predictions. With q = 0 the estimators are the
ordinary WOV / VA-PPI-F / VA-PPI-M."""

from functools import lru_cache

import numpy as np

import sim1
from common import augment, covariance_from_if, estimate_rows, fit_visit_logistic_mle

T = sim1.T
# (mechanism, observation model, q correctly specified, calibrated predictions)
DR_SETTINGS = [("X+Y", obs_model, q, calibrated) for obs_model in ("correct", "wrong")
               for calibrated in (True, False) for q in (True, False)] + \
              [("X-only", obs_model, False, calibrated) for obs_model in ("correct", "wrong")
               for calibrated in (True, False)]


def design(X):
    n = len(X)
    return np.stack([np.ones((n, T)), np.broadcast_to(np.arange(1, T + 1, dtype=float), (n, T)),
                     X[:, :, 0], X[:, :, 1]], axis=2)


@lru_cache(maxsize=None)
def external_fit(n_external=200_000, seed=20261025):
    """Mean coefficients and variance components from an independent fully
    observed cohort; held fixed across replications."""
    X, Y, _, _ = sim1.simulate(n_external, seed, 0.5)
    D = design(X)
    coef = np.linalg.lstsq(D.reshape(-1, 4), Y.ravel(), rcond=None)[0]
    resid = Y - D @ coef
    tau2 = max(float(np.mean(np.concatenate([resid[:, s] * resid[:, t] for s in range(T)
                                              for t in range(s + 1, T)]))), 1e-8)
    sigma2 = max(float(np.mean(resid**2)) - tau2, 1e-8)
    return coef, tau2, sigma2


def history_mean(D, Y, R):
    """mu_H,it = E(Y_it | X, past observed outcomes) under the externally fitted model."""
    coef, tau2, sigma2 = external_fit()
    mu = D @ coef
    mu_history = mu.copy()
    for t in range(1, T):
        count = R[:, :t].sum(axis=1)
        resid_sum = np.sum(np.where(R[:, :t] == 1, Y[:, :t] - mu[:, :t], 0.0), axis=1)
        mu_history[:, t] += tau2 / (sigma2 + count * tau2) * resid_sum
    return mu_history


def linear_component(outcome, D, mask, weights, n):
    """Weighted least squares over the visits in `mask` with Mancl--DeRouen scores."""
    subject, _ = np.nonzero(mask)
    x, y, w = D[mask], outcome[mask], weights[mask]
    bread_sum = (x.T * w) @ x
    bread = bread_sum / n
    theta = np.linalg.pinv(bread) @ ((x.T @ (w * y)) / n)
    residual = y - x @ theta
    contribution = np.zeros((n, x.shape[1]))
    bread_sum_inv = np.linalg.pinv(bread_sum)
    for i in np.unique(subject):
        sel = subject == i
        leverage = x[sel] @ bread_sum_inv @ (x[sel].T * w[sel][None, :])
        contribution[i] = x[sel].T @ (w[sel] * np.linalg.solve(np.eye(sel.sum()) - leverage, residual[sel]))
    return theta, contribution, bread


def weighted_component(outcome, D, R, obs_model, weight_type):
    """Observed-visit (weights 1/p) or missing-visit (weights 1/(1-p)) equation,
    with the influence function including observation-model estimation."""
    n = len(R)
    p = obs_model.p_visit
    mask, weights = (R == 1, 1 / p) if weight_type == "observed" else (R == 0, 1 / (1 - p))
    theta, contribution, bread = linear_component(outcome, D, mask, weights, n)
    sensitivity = np.zeros((D.shape[2], obs_model.score.shape[1]))
    for t, block in enumerate(obs_model.blocks):
        sel = np.flatnonzero(mask[:, t])
        x = D[sel, t, :]
        residual = outcome[sel, t] - x @ theta
        factor = -(1 - p[sel, t]) / p[sel, t] if weight_type == "observed" else p[sel, t] / (1 - p[sel, t])
        sensitivity[:, block] = (x * (residual * factor)[:, None]).T @ obs_model.design[t][sel] / n
    return theta, (contribution + obs_model.alpha_if @ sensitivity.T) @ np.linalg.pinv(bread).T


def unweighted_component(outcome, D):
    """Equation over all visits with unit weights (filtered reference; zeta_full)."""
    n = len(outcome)
    theta, contribution, bread = linear_component(outcome, D, np.ones(outcome.shape, bool),
                                                  np.ones(outcome.shape), n)
    return theta, contribution @ np.linalg.pinv(bread).T


def fit_setting(X, Y, R, S, mechanism, obs_model_spec, q_correct, calibrated):
    D = design(X)
    Y_obs = np.where(R == 1, Y, np.nan)
    if obs_model_spec == "wrong":
        features = [np.empty((len(R), 0))] * T
    else:
        features = [sim1.history_features(X, Y_obs, R, t)[:, :8 if mechanism == "X+Y" else 4]
                    for t in range(T)]
    obs_model = fit_visit_logistic_mle(features, R)
    h_quadratic = 0.5 * ((X[:, :, 0]**2 + X[:, :, 1]**2) / 4 - 2)     # uncalibrated error h_it
    if mechanism == "X+Y":
        mu_history = history_mean(D, Y, R)
        prediction = S - (mu_history - D @ external_fit()[0])          # calibrated prediction S - a_hat
    else:
        prediction = S
    if not calibrated:
        prediction = prediction + h_quadratic
    theta, phi = weighted_component(Y, D, R, obs_model, "observed")
    if q_correct:              # additional correction with q = d (mu_H - d' zeta)
        zeta_obs, phi_zeta_obs = weighted_component(mu_history, D, R, obs_model, "observed")
        zeta_full, phi_zeta_full = unweighted_component(mu_history, D)
        theta, phi = theta - (zeta_obs - zeta_full), phi - (phi_zeta_obs - phi_zeta_full)
    g_obs, phi_obs = weighted_component(prediction, D, R, obs_model, "observed")
    g_filt, phi_filt = unweighted_component(prediction, D)
    g_mis, phi_mis = weighted_component(prediction, D, R, obs_model, "missing")
    return {"WOV": (theta, phi),
            "VA-PPI-F": augment(phi, theta, [(g_obs - g_filt, phi_obs - phi_filt)], rcond=1e-15),
            "VA-PPI-M": augment(phi, theta, [(g_obs - g_mis, phi_obs - phi_mis)], rcond=1e-15)}


def run_replication(r, n=5000):
    rows = []
    data = {}
    for mechanism in ("X+Y", "X-only"):
        data[mechanism] = sim1.simulate(n, 71_000 + r, 0.5, observe_with_y=mechanism == "X+Y")
    X, Y, _, _ = data["X+Y"]
    theta, phi = unweighted_component(Y, design(X))
    for row in estimate_rows("Oracle", theta, covariance_from_if(phi), sim1.PARAMS):
        rows.append({"mechanism": "", "obs_model": "", "q": "", "prediction": "", **row})
    for mechanism, obs_model_spec, q_correct, calibrated in DR_SETTINGS:
        X, Y, R, S = data[mechanism]
        fits = fit_setting(X, Y, R, S, mechanism, obs_model_spec, q_correct, calibrated)
        setting = {"mechanism": mechanism, "obs_model": obs_model_spec, "q": "correct" if q_correct else "omitted",
                   "prediction": "calibrated" if calibrated else "uncalibrated"}
        for name, (est, phi) in fits.items():
            rows += [{**setting, **row} for row in estimate_rows(name, est, covariance_from_if(phi), sim1.PARAMS)]
    return rows
