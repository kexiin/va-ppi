"""Shared tools: visit-specific observation models, influence functions,
Mancl--DeRouen-corrected GEE scores, multiple imputation, and summaries."""

from dataclasses import dataclass
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import pandas as pd
from scipy.linalg import block_diag
from scipy.stats import norm, t as student_t
from statsmodels.genmod.families import Binomial
from statsmodels.genmod.generalized_linear_model import GLM

CODE_DIR = Path(__file__).resolve().parent
Z975 = norm.ppf(0.975)


# ---------------------------------------------------------------------------
# Observation model: one unpenalized logistic regression per visit,
# logit p_t = h_t' alpha_t
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ObservationModelFit:
    p_visit: np.ndarray            # n x T fitted observation probabilities
    design: tuple                  # visit-specific design matrices h_t
    score: np.ndarray              # n x q stacked estimating functions h_t (R_t - p_t)
    information: np.ndarray        # block-diagonal information matrix / n
    blocks: tuple                  # coefficient slice of each visit within alpha

    @property
    def alpha_if(self):
        """Subject-level influence function of the stacked logistic MLE of alpha."""
        return self.score @ np.linalg.pinv(self.information).T


def fit_visit_logistic_mle(feature_matrices, response):
    """Fit logit p_t = h_t' alpha_t separately at each visit.

    Linearly redundant columns are dropped, which leaves the fitted
    probabilities unchanged."""
    response = np.asarray(response, dtype=int)
    n, T = response.shape
    design = []
    for features in feature_matrices:
        full = np.column_stack([np.ones(n), np.asarray(features, dtype=float)])
        selected, rank = [full[:, [0]]], 1
        for column in range(1, full.shape[1]):
            candidate_rank = np.linalg.matrix_rank(np.column_stack([*selected, full[:, column]]))
            if candidate_rank > rank:
                selected.append(full[:, [column]])
                rank = candidate_rank
        design.append(np.column_stack(selected))

    p_visit = np.empty((n, T))
    scores, information, blocks, start = [], [], [], 0
    for t, h_t in enumerate(design):
        p_t = np.asarray(GLM(response[:, t], h_t, family=Binomial()).fit().fittedvalues)
        p_visit[:, t] = p_t
        scores.append(h_t * (response[:, [t]] - p_t[:, None]))
        information.append((h_t.T * (p_t * (1 - p_t))) @ h_t / n)
        blocks.append(slice(start, start + h_t.shape[1]))
        start += h_t.shape[1]
    return ObservationModelFit(p_visit, tuple(design), np.column_stack(scores),
                               block_diag(*information), tuple(blocks))


def pattern_probability(response, p_visit):
    """Probability pi_i(r) of each subject's realized response pattern."""
    return np.prod(np.where(response == 1, p_visit, 1 - p_visit), axis=1)


def pattern_weighted_if(fit, obs_model):
    """Influence function of a Z-estimator weighted by 1 / pi_i(r) (observed and
    missing-exact references of a whole-trajectory rule, and WCC), including
    the estimation of the observation model."""
    contribution = fit["contribution"]
    sensitivity = -(contribution.T @ obs_model.score) / contribution.shape[0]
    corrected = contribution + obs_model.alpha_if @ sensitivity.T
    return -corrected @ np.linalg.pinv(fit["bread"]).T


def filtered_reference_sample(response, p_visit, pattern):
    """Filtered reference of a whole-trajectory rule: subjects observed at the
    visits unmasked under `pattern`, with weights 1 / prod_{t unmasked} p_t."""
    unmasked = np.asarray(pattern, dtype=bool)
    index = np.flatnonzero(np.all(response[:, unmasked] == 1, axis=1))
    return index, 1 / np.prod(p_visit[index][:, unmasked], axis=1)


def filtered_reference_sensitivity(contribution, obs_model, pattern):
    """Derivative of a filtered-reference equation in alpha; only the unmasked
    visits carry inverse-probability factors."""
    sensitivity = np.zeros((contribution.shape[1], obs_model.score.shape[1]))
    for unmasked, block in zip(pattern, obs_model.blocks):
        if unmasked:
            sensitivity[:, block] = -(contribution.T @ obs_model.score[:, block]) / len(contribution)
    return sensitivity


def covariance_from_if(influence, df_correction=False):
    """n^{-2} sum phi_i phi_i', optionally multiplied by n / (n - d)."""
    n, d = influence.shape
    covariance = influence.T @ influence / n**2
    if df_correction:
        covariance *= n / (n - d)
    return 0.5 * (covariance + covariance.T)


def augment(phi_base, theta_base, contrasts, rcond):
    """Optimal augmentation theta - W Delta with W = Cov(phi, phi_Delta) Var(phi_Delta)^+.

    `contrasts` is a list of (Delta, phi_Delta) pairs that are stacked; `rcond`
    is the cutoff of the Moore--Penrose inverse."""
    delta = np.concatenate([d for d, _ in contrasts])
    phi_delta = np.hstack([p for _, p in contrasts])
    W = (phi_base.T @ phi_delta) @ np.linalg.pinv(phi_delta.T @ phi_delta, rcond=rcond)
    return theta_base - W @ delta, phi_base - phi_delta @ W.T


# ---------------------------------------------------------------------------
# Gaussian GEE scores with the Mancl--DeRouen correction
# ---------------------------------------------------------------------------
def working_inverse(fit, size):
    scale = float(fit.scale)
    if "independ" in fit.cov_struct.__class__.__name__.lower():
        return np.eye(size) / scale
    rho = float(np.asarray(fit.cov_struct.dep_params))
    denom = (1 - rho) * (1 - rho + size * rho)
    return (((1 - rho + size * rho) / denom) * np.eye(size)
            - (rho / denom) * np.ones((size, size))) / scale


def gee_scores(fit, frame, x_cols, y_col, w_col=None, ids_all=None):
    """Subject-level scores (raw and Mancl--DeRouen corrected) and bread / n."""
    beta = np.asarray(fit.params)
    clusters, bread_sum = [], np.zeros((len(beta), len(beta)))
    for sid, subject in frame.sort_values(["id", "time"]).groupby("id", sort=True):
        x = subject[x_cols].to_numpy(dtype=float)
        residual = subject[y_col].to_numpy(dtype=float) - x @ beta
        weight = np.ones(len(x)) if w_col is None else subject[w_col].to_numpy(dtype=float)
        vinv = working_inverse(fit, len(x))
        bread_sum += x.T @ (vinv @ (weight[:, None] * x))
        clusters.append((sid, x, residual, weight, vinv))
    bread_inv = np.linalg.pinv(bread_sum)
    raw = np.zeros((len(clusters), len(beta)))
    corrected = np.zeros_like(raw)
    for row, (_, x, residual, weight, vinv) in enumerate(clusters):
        raw[row] = x.T @ (vinv @ (weight * residual))
        leverage = x @ bread_inv @ (x.T @ (vinv * weight[None, :]))
        adjusted = np.linalg.solve(np.eye(len(x)) - leverage, residual)
        corrected[row] = x.T @ (vinv @ (weight * adjusted))
    ids = np.asarray([c[0] for c in clusters])
    if ids_all is None:
        ids_all = ids
    position = {int(s): k for k, s in enumerate(ids_all)}
    rows = [position[int(s)] for s in ids]
    padded_raw = np.zeros((len(ids_all), len(beta)))
    padded = np.zeros_like(padded_raw)
    padded_raw[rows] = raw
    padded[rows] = corrected
    bread = bread_sum / len(ids_all)
    return {"contribution": padded, "raw_contribution": padded_raw, "bread": bread,
            "phi": padded @ np.linalg.pinv(bread).T}


# ---------------------------------------------------------------------------
# Multiple imputation (R helpers) and Rubin's rules
# ---------------------------------------------------------------------------
def run_r_imputer(frame, script, extra_args, m, seed):
    """Call an R imputation script; returns rows (imputation, row_index, Y_imp)."""
    with tempfile.TemporaryDirectory() as tmp:
        input_csv, output_csv = Path(tmp) / "input.csv", Path(tmp) / "imputed.csv"
        frame.to_csv(input_csv, index=False)
        subprocess.run(["Rscript", str(CODE_DIR / "r" / script), *map(str, extra_args),
                        str(input_csv), str(output_csv), str(m), str(seed)], check=True)
        return pd.read_csv(output_csv)


def completed_outcomes(y_long, draws, m):
    """Yield the m completed long-format outcome vectors."""
    for k in range(1, m + 1):
        draw = draws.loc[draws["imputation"] == k]
        y = np.asarray(y_long, dtype=float).copy()
        y[draw["row_index"].to_numpy(dtype=int) - 1] = draw["Y_imp"].to_numpy(dtype=float)
        yield y


def rubin(thetas, covariances, t_intervals=False):
    """Rubin's rules. Returns estimate, total covariance and critical values.

    With t_intervals=True, coefficient-specific Rubin (1987) degrees of
    freedom (complete-data df = infinity) are used; otherwise z_{0.975}."""
    thetas = np.vstack(thetas)
    m = len(thetas)
    within = np.mean(np.stack(covariances), axis=0)
    between = np.cov(thetas, rowvar=False, ddof=1)
    total = within + (1 + 1 / m) * between
    critical = np.full(thetas.shape[1], Z975)
    if t_intervals:
        fraction = (1 + 1 / m) * np.diag(between) / np.diag(total)
        df = np.full_like(fraction, np.inf)
        np.divide(m - 1, fraction**2, out=df, where=fraction > 0)
        critical = student_t.ppf(0.975, df)
    return thetas.mean(axis=0), total, critical


# ---------------------------------------------------------------------------
# Output: one row per replication x estimator x parameter
# ---------------------------------------------------------------------------
def estimate_rows(method, theta, covariance, param_names, critical=None):
    se = np.sqrt(np.diag(covariance))
    critical = np.full(len(theta), Z975) if critical is None else np.asarray(critical)
    return [{"method": method, "param": name, "estimate": float(theta[j]),
             "se": float(se[j]), "critical": float(critical[j])}
            for j, name in enumerate(param_names)]


def summarize(estimates, truth, by, variance_ratio=False):
    """Monte Carlo summaries per setting, estimator and parameter: relative bias (%),
    coverage and mean CI width; optionally mean analytic variance / MC variance."""
    frame = estimates.copy()
    true_value = frame["param"].map(truth)
    frame["relative_bias_pct"] = 100 * (frame["estimate"] - true_value) / true_value.abs()
    frame["covered"] = (frame["estimate"] - true_value).abs() <= frame["critical"] * frame["se"]
    frame["width"] = 2 * frame["critical"] * frame["se"]
    frame["variance"] = frame["se"] ** 2
    out = frame.groupby([*by, "method", "param"], sort=False).agg(
        relative_bias_pct=("relative_bias_pct", "mean"), coverage=("covered", "mean"),
        width=("width", "mean"), mc_var=("estimate", "var"), variance=("variance", "mean")).reset_index()
    if variance_ratio:
        out["var_ratio"] = out["variance"] / out["mc_var"]
    return out.drop(columns=["mc_var", "variance"])
