"""Simulation I, whole-trajectory decomposition (Supplementary Material; numbers
quoted in the text, no figure).

The whole trajectory is the only visit set: the base estimator is WCC and the
references use the 31 incomplete response patterns. Fitted under working
independence (IND) and exchangeable correlation (EX); for EX the correlation is
estimated once from the weighted complete cases and shared by every reference
equation."""

from itertools import product

import numpy as np
import pandas as pd
from statsmodels.genmod.cov_struct import Exchangeable
from statsmodels.genmod.families import Gaussian
from statsmodels.genmod.generalized_estimating_equations import GEE

import sim1
from common import (augment, covariance_from_if, estimate_rows, filtered_reference_sample,
                    filtered_reference_sensitivity, gee_scores, pattern_probability)

T, COLUMNS = sim1.T, sim1.X_COLS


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
    frame = pd.DataFrame(X.reshape(-1, 4), columns=COLUMNS)
    frame["id"] = np.repeat(index, T)
    frame["outcome"] = values.ravel()
    frame["w"] = np.repeat(weights, T)
    correlation = Exchangeable()
    if rho is not None:
        correlation.dep_params = rho
    fit = GEE(frame["outcome"].to_numpy(), frame[COLUMNS].to_numpy(), groups=frame["id"].to_numpy(),
              weights=frame["w"].to_numpy(), family=Gaussian(), cov_struct=correlation,
              update_dep=rho is None).fit()
    parts = gee_scores(fit, frame, COLUMNS, "outcome", "w", np.arange(n))
    return {"theta": np.asarray(fit.params), **parts,
            "rho": float(np.asarray(fit.cov_struct.dep_params))}


def fit_whole_trajectory(df, obs_model, working):
    """WCC and whole-trajectory VA-PPI-F / VA-PPI-M (M equals PS-PPI)."""
    n = df["id"].nunique()
    X = df[COLUMNS].to_numpy().reshape(n, T, 4)
    R = df["R"].to_numpy().reshape(n, T).astype(int)
    Y = df["Y"].to_numpy().reshape(n, T)
    prediction = df["Y_tilde"].to_numpy().reshape(n, T)
    patterns = np.asarray(list(product([0, 1], repeat=T)))
    labels = R @ (2 ** np.arange(T - 1, -1, -1))
    weights = 1 / pattern_probability(R, obs_model.p_visit)
    complete = np.flatnonzero(labels == 2**T - 1)

    def solve(values, index, w, rho=None, filtered_pattern=None):
        fit = linear_equation(values, X[index], index, w, n, working, rho)
        if filtered_pattern is None:     # weights 1 / pi_i(r)
            sensitivity = -(fit["raw_contribution"].T @ obs_model.score) / n
        else:                            # weights only at the unmasked visits
            sensitivity = filtered_reference_sensitivity(fit["raw_contribution"], obs_model, filtered_pattern)
        fit["phi"] = (fit["contribution"] + obs_model.alpha_if @ sensitivity.T) @ np.linalg.pinv(fit["bread"]).T
        return fit

    wcc = solve(Y[complete], complete, weights[complete])
    out = {"WCC": (wcc["theta"], covariance_from_if(wcc["phi"]))}
    contrasts = {"F": [], "M": []}
    for label, pattern in enumerate(patterns[:-1]):
        unmasked = pattern.astype(bool)
        # observed reference: complete cases masked to the pattern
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


def run_replication(r, n=5000, sigma_pred=0.5, lam=0.0):
    X, Y, R, Y_tilde = sim1.simulate(n, r + 2026, sigma_pred, lam)
    df = sim1.long_frame(X, Y, R, Y_tilde)
    obs_model = sim1.fit_observation_model(X, Y, R)
    rows = []
    for working in ("IND", "EX"):
        for name, (theta, cov) in fit_whole_trajectory(df, obs_model, working).items():
            rows += estimate_rows(f"{name} (whole trajectory, {working})", theta, cov, sim1.PARAMS)
    return rows
