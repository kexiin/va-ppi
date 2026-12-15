"""Simulation I: single-visit vs whole-trajectory GEE (main text and Supplementary Material).

Outcome: Y_it = 0.5 + 0.4 t + X1_it - 0.7 X2_it + b_i + eps_it, T = 5.
Sequential-MAR observation; predictions Y~_it = Y_it + lambda {2 1(X1_it > 0) - 1} + e_it.
Estimators: oracle full-data GEE, single-visit WOV / VA-PPI-F / VA-PPI-M, optional
whole-trajectory WCC / VA-PPI-F / VA-PPI-M (under IND and shared-correlation EX),
and MICE-PMM / correctly specified Gaussian MI. Inference includes estimation of
the observation model.
"""

from itertools import product

import numpy as np
import pandas as pd
from scipy.special import expit
from statsmodels.genmod.cov_struct import Exchangeable, Independence
from statsmodels.genmod.families import Gaussian
from statsmodels.genmod.generalized_estimating_equations import GEE

from common import (CODE_DIR, augment, completed_outcomes, covariance_from_if, estimate_rows,
                    filtered_reference_sample, filtered_reference_sensitivity,
                    fit_visit_logistic_mle, gee_scores, pattern_probability, rubin,
                    run_r_imputer)

THETA = np.array([0.5, 0.4, 1.0, -0.7])
PARAMS = ("Intercept", "Time", "x1", "x2")
X_COLS = ["intercept", "time", "x1", "x2"]
T = 5
SIGMA_B, SIGMA_EPS, RHO_EPS = 0.5, 1.0, 0.25
# Observation model (Supplementary Material, Simulation I design): visit intercepts
# alpha_t^int and coefficients of the observed-history features
ALPHA_INT = (1.30, 0.50, 0.10, -0.40, -0.80)
COEF = dict(x1=0.20, x2=0.15, x1_bar=0.05, x2_bar=0.05, has_y=-0.12, y_last=0.20,
            x1_has_y=0.06, x2_has_y=-0.04)


def history_features(X, Y_obs, R, t):
    """Covariates available before R_it: current X, running means of X, whether
    an earlier outcome was observed, the last observed outcome, interactions."""
    x1, x2 = X[:, t, 0], X[:, t, 1]
    x1_bar, x2_bar = X[:, :t + 1, 0].mean(axis=1), X[:, :t + 1, 1].mean(axis=1)
    seen = R[:, :t] == 1
    has_y = seen.any(axis=1).astype(float)
    last = np.where(seen, np.arange(t), -1).max(axis=1) if t else np.full(len(X), -1)
    y_last = np.where(last >= 0, Y_obs[np.arange(len(X)), np.maximum(last, 0)], 0.0)
    return np.column_stack([x1, x2, x1_bar, x2_bar, has_y, y_last, x1 * has_y, x2 * has_y])


def simulate(n, seed, sigma_pred, lam=0.0, observe_with_y=True):
    """Return wide arrays X (n,T,2), Y (n,T), R (n,T), Y_tilde (n,T)."""
    rng = np.random.default_rng(seed)
    X = rng.normal(scale=2.0, size=(n, T, 2))
    b = rng.normal(scale=SIGMA_B, size=n)
    times = np.arange(1, T + 1)
    mu = np.column_stack([THETA[0] + THETA[1] * times[t] + X[:, t, :] @ THETA[2:] + b
                          for t in range(T)])
    cov_eps = SIGMA_EPS**2 * ((1 - RHO_EPS) * np.eye(T) + RHO_EPS * np.ones((T, T)))
    Y = mu + rng.multivariate_normal(np.zeros(T), cov_eps, size=n)
    U = rng.uniform(size=(n, T))
    R, Y_obs = np.zeros((n, T), dtype=int), np.full((n, T), np.nan)
    coef = np.array(list(COEF.values()))
    if not observe_with_y:
        coef[4:] = 0.0
    for t in range(T):
        eta = ALPHA_INT[t] + 0.0
        for j, column in enumerate(history_features(X, Y_obs, R, t).T):
            eta = eta + coef[j] * column
        R[:, t] = U[:, t] < np.clip(expit(eta), 1e-6, 1 - 1e-6)
        Y_obs[R[:, t] == 1, t] = Y[R[:, t] == 1, t]
    pred_rng = np.random.default_rng(seed + 1_000_003)
    Y_tilde = Y + lam * np.where(X[:, :, 0] > 0, 1.0, -1.0) + pred_rng.normal(scale=sigma_pred, size=(n, T))
    return X, Y, R, Y_tilde


def long_frame(X, Y, R, Y_tilde):
    n = len(Y)
    labels = R @ (2 ** np.arange(T - 1, -1, -1))
    return pd.DataFrame({
        "id": np.repeat(np.arange(n), T), "time": np.tile(np.arange(1, T + 1), n),
        "intercept": 1.0, "x1": X[:, :, 0].ravel(), "x2": X[:, :, 1].ravel(),
        "pattern": np.repeat(labels, T), "R": R.ravel(), "Y_full": Y.ravel(),
        "Y": np.where(R == 1, Y, np.nan).ravel(), "Y_tilde": Y_tilde.ravel()})


def fit_observation_model(X, Y, R):
    Y_obs = np.where(R == 1, Y, np.nan)
    return fit_visit_logistic_mle([history_features(X, Y_obs, R, t) for t in range(T)], R)


def gee(frame, y_col, w_col, working):
    weights = None if w_col is None else frame[w_col].to_numpy(dtype=float)
    return GEE(frame[y_col].to_numpy(dtype=float), frame[X_COLS].to_numpy(dtype=float),
               groups=frame["id"].to_numpy(), weights=weights, family=Gaussian(),
               cov_struct=Exchangeable() if working == "EXCH" else Independence()).fit()


def fit_oracle(df):
    fit = gee(df, "Y_full", None, "EXCH")
    phi = gee_scores(fit, df, X_COLS, "Y_full")["phi"]
    return np.asarray(fit.params), covariance_from_if(phi)


def fit_vappi(df, obs_model):
    """WOV and VA-PPI-F/M under singleton visit sets and working independence.

    Each estimating equation is fitted to its own rows: the observed reference
    (and WOV) to the observed visits with weights 1/p, the filtered reference to
    all visits with unit weights, and the missing-exact reference to the missing
    visits with weights 1/(1-p)."""
    n = df["id"].nunique()
    ids_all = np.arange(n)
    p = obs_model.p_visit[df["id"].to_numpy(), df["time"].to_numpy() - 1]
    observed = df["R"].to_numpy() == 1
    df = df.assign(_t=df["time"] - 1, w_obs=np.where(observed, 1 / p, 0.0),
                   w_mis=np.where(~observed, 1 / (1 - p), 0.0))
    obs, mis = df[observed], df[~observed]

    def component(frame, y_col, w_col, weight_type):
        """Estimate and influence function; weight_type is "observed" (1/p),
        "missing" (1/(1-p)) or None (unit weights, no alpha term)."""
        fit = gee(frame, y_col, w_col, "IND")
        parts = gee_scores(fit, frame, X_COLS, y_col, w_col, ids_all)
        # derivative of the weights 1/p or 1/(1-p) in alpha
        sensitivity = np.zeros((len(X_COLS), obs_model.score.shape[1]))
        if weight_type is not None:
            beta = np.asarray(fit.params)
            for t, block in enumerate(obs_model.blocks):
                rows = frame[frame["_t"] == t]
                i = rows["id"].to_numpy()
                x = rows[X_COLS].to_numpy(dtype=float)
                residual = rows[y_col].to_numpy(dtype=float) - x @ beta
                p_t = obs_model.p_visit[i, t]
                factor = -(1 - p_t) / p_t if weight_type == "observed" else p_t / (1 - p_t)
                sensitivity[:, block] = ((x * (residual / float(fit.scale))[:, None] * factor[:, None]).T
                                         @ obs_model.design[t][i] / n)
        phi = (parts["contribution"] + obs_model.alpha_if @ sensitivity.T) @ np.linalg.pinv(parts["bread"]).T
        return np.asarray(fit.params), phi

    theta, phi = component(obs, "Y", "w_obs", "observed")
    g_obs, phi_obs = component(obs, "Y_tilde", "w_obs", "observed")
    g_filt, phi_filt = component(df, "Y_tilde", None, None)
    g_mis, phi_mis = component(mis, "Y_tilde", "w_mis", "missing")
    out = {"WOV": (theta, phi)}
    for name, g, phi_g in (("VA-PPI-F", g_filt, phi_filt), ("VA-PPI-M", g_mis, phi_mis)):
        out[name] = augment(phi, theta, [(g_obs - g, phi_obs - phi_g)], rcond=1e-15)
    return {name: (est, covariance_from_if(phi)) for name, (est, phi) in out.items()}


def linear_equation(values, X, index, weights, n, working, rho=None):
    """Weighted linear estimating equation for subjects `index` (Mancl--DeRouen
    corrected scores). Returns estimate, scores, bread and the EX correlation."""
    if working == "IND":
        p = X.shape[2]
        bread_sum, rhs = np.zeros((p, p)), np.zeros(p)
        for i in range(len(index)):
            bread_sum += weights[i] * X[i].T @ X[i]
            rhs += weights[i] * X[i].T @ values[i]
        beta = np.linalg.solve(bread_sum, rhs)
        raw, contribution = np.zeros((n, p)), np.zeros((n, p))
        bread_sum = np.zeros((p, p))
        residuals = []
        for i, s in enumerate(index):
            residuals.append(values[i] - X[i] @ beta)
            bread_sum += weights[i] * X[i].T @ X[i]
            raw[s] = weights[i] * X[i].T @ residuals[i]
        bread_inv = np.linalg.pinv(bread_sum)
        for i, s in enumerate(index):
            leverage = X[i] @ bread_inv @ (weights[i] * X[i].T)
            contribution[s] = weights[i] * X[i].T @ np.linalg.solve(np.eye(T) - leverage, residuals[i])
        return {"theta": beta, "contribution": contribution, "raw_contribution": raw,
                "bread": bread_sum / n, "rho": None}
    frame = pd.DataFrame(X.reshape(-1, 4), columns=X_COLS)
    frame["id"] = np.repeat(index, T)
    frame["outcome"] = values.ravel()
    frame["w"] = np.repeat(weights, T)
    correlation = Exchangeable()
    if rho is not None:
        correlation.dep_params = rho
    fit = GEE(frame["outcome"].to_numpy(), frame[X_COLS].to_numpy(), groups=frame["id"].to_numpy(),
              weights=frame["w"].to_numpy(), family=Gaussian(), cov_struct=correlation,
              update_dep=rho is None).fit()
    parts = gee_scores(fit, frame, X_COLS, "outcome", "w", np.arange(n))
    return {"theta": np.asarray(fit.params), **parts,
            "rho": float(np.asarray(fit.cov_struct.dep_params))}


def fit_whole_trajectory(df, obs_model, working):
    """WCC and whole-trajectory VA-PPI-F / VA-PPI-M (31 incomplete patterns;
    for EX the correlation is estimated once from WCC and shared across references)."""
    n = df["id"].nunique()
    X = df[X_COLS].to_numpy().reshape(n, T, 4)
    R = df["R"].to_numpy().reshape(n, T).astype(int)
    Y = df["Y"].to_numpy().reshape(n, T)
    prediction = df["Y_tilde"].to_numpy().reshape(n, T)
    patterns = np.asarray(list(product([0, 1], repeat=T)))
    labels = R @ (2 ** np.arange(T - 1, -1, -1))
    weights = 1 / pattern_probability(R, obs_model.p_visit)
    complete = np.flatnonzero(labels == 2**T - 1)

    def solve(values, index, w, rho=None, filtered_pattern=None):
        fit = linear_equation(values, X[index], index, w, n, working, rho)
        if filtered_pattern is None:
            sensitivity = -(fit["raw_contribution"].T @ obs_model.score) / n
        else:
            sensitivity = filtered_reference_sensitivity(fit["raw_contribution"], obs_model, filtered_pattern)
        fit["phi"] = (fit["contribution"] + obs_model.alpha_if @ sensitivity.T) @ np.linalg.pinv(fit["bread"]).T
        return fit

    wcc = solve(Y[complete], complete, weights[complete])
    out = {"WCC": (wcc["theta"], covariance_from_if(wcc["phi"]))}
    contrasts = {"F": [], "M": []}
    for label, pattern in enumerate(patterns[:-1]):
        unmasked = pattern.astype(bool)
        ref_obs = solve(np.where(unmasked, Y[complete], prediction[complete]), complete,
                        weights[complete], wcc["rho"])
        for reference in ("F", "M"):
            if reference == "F":
                index, w = filtered_reference_sample(R, obs_model.p_visit, pattern)
            else:
                index = np.flatnonzero(labels == label)
                w = weights[index]
            ref_cmp = solve(np.where(unmasked, Y[index], prediction[index]), index, w, wcc["rho"],
                            pattern if reference == "F" else None)
            contrasts[reference].append((ref_obs["theta"] - ref_cmp["theta"], ref_obs["phi"] - ref_cmp["phi"]))
    for reference, items in contrasts.items():
        theta, phi = augment(wcc["phi"], wcc["theta"], items, rcond=1e-15)
        out[f"VA-PPI-{reference}"] = (theta, covariance_from_if(phi))
    return out


def fit_mi(df, method, seed, m=20):
    """MICE with PMM or correctly specified Gaussian MI; completed data are
    analysed by exchangeable GEE with Mancl--DeRouen correction; Rubin t intervals."""
    if method == "MICE":
        draws = run_r_imputer(df[["id", "time", "x1", "x2", "Y", "pattern"]],
                              "mice_sim1.R", [5], m, seed)
    else:
        draws = run_r_imputer(df[["id", "time", "x1", "x2", "Y"]], "mi_gaussian_sim1.R",
                              [CODE_DIR / "r" / "mi_gaussian_sim1.stan", 4, 500, 500], m, seed)
    thetas, covs = [], []
    for y in completed_outcomes(df["Y"], draws, m):
        completed = df.assign(Y_imp=y)
        fit = gee(completed, "Y_imp", None, "EXCH")
        parts = gee_scores(fit, completed, X_COLS, "Y_imp")
        influence = parts["contribution"] @ np.linalg.pinv(parts["bread"] * len(parts["contribution"])).T
        thetas.append(np.asarray(fit.params))
        covs.append(influence.T @ influence)
    return rubin(thetas, covs, t_intervals=True)


def run_replication(r, n=5000, sigma_pred=0.5, lam=0.0, mi=False, whole=False):
    X, Y, R, Y_tilde = simulate(n, r + 2026, sigma_pred, lam)
    df = long_frame(X, Y, R, Y_tilde)
    rows = estimate_rows("Oracle", *fit_oracle(df), PARAMS)
    obs_model = fit_observation_model(X, Y, R)
    for name, (theta, cov) in fit_vappi(df, obs_model).items():
        rows += estimate_rows(name, theta, cov, PARAMS)
    if whole:
        for working in ("IND", "EX"):
            for name, (theta, cov) in fit_whole_trajectory(df, obs_model, working).items():
                rows += estimate_rows(f"{name} (whole trajectory, {working})", theta, cov, PARAMS)
    if mi:
        for name, method, seed in (("MI (MICE)", "MICE", r + 7526),
                                   ("MI (correct)", "Gaussian", r + 10126)):
            theta, cov, critical = fit_mi(df, method, seed)
            rows += estimate_rows(name, theta, cov, PARAMS, critical)
    return rows


def describe_missingness(reps, n=5000):
    """Observation rates quoted for Simulation I, averaged over replications:
    overall, by visit, and the share of complete trajectories."""
    overall, by_visit, complete = [], [], []
    for r in range(*reps):
        _, _, R, _ = simulate(n, r + 2026, 0.0)
        overall.append(R.mean())
        by_visit.append(R.mean(axis=0))
        complete.append(R.all(axis=1).mean())
    print(f"Simulation I (n = {n}, {len(overall)} replications): {100 * np.mean(overall):.1f}% of outcomes "
          f"observed; by visit " + ", ".join(f"{100 * v:.1f}%" for v in np.mean(by_visit, axis=0))
          + f"; {100 * np.mean(complete):.1f}% complete trajectories")
