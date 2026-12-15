"""Intern Health Study analysis (main text and Supplementary Material).

Marginal linear mean model for PHQ-9 at BL and Q1--Q4 (2024 cohort, n = 910),
estimated by seven methods: WOV, VA-PPI-F and VA-PPI-M with singleton visit
sets; WCC, VA-PPI-F and VA-PPI-M with the whole trajectory; MICE with PMM.

  python analysis.py --survey "<IHS data folder>/IHSdata_survey2021to2024_05192026.csv" \
      --features data/ihs_2024_features.csv --predictions data/predictions_2024.csv --out ../results

Writes real_data_estimates.csv and real_data_subgroups.csv and prints the
descriptive numbers quoted in the Supplementary Material.
"""

import argparse
from pathlib import Path
import subprocess
import tempfile
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from statsmodels.genmod.cov_struct import Exchangeable
from statsmodels.genmod.families import Gaussian
from statsmodels.genmod.generalized_estimating_equations import GEE

CODE_DIR = Path(__file__).resolve().parent

QUARTERS = ["BL", "Q1", "Q2", "Q3", "Q4"]
T = 5
BASELINE_X = ["Neu0", "age", "depr0", "sex", "ethnicity", "Surgical_Final"]
TERMS = ["intercept", "post_intern", "post_intern_time", "depr0_Yes", "Neu0", "age", "sex_2.0",
         "ethnicity_asian", "ethnicity_other", "Surgical_Final_1", "post_intern_x_sex_2.0",
         "post_intern_x_Surgical_Final_1"]
PATTERNS = ("10000", "11000", "11110")      # incomplete patterns with >= 40 participants
PENALTY = 300.0                              # ridge penalty of the observation models
EPS = 1e-6
SUBGROUPS = [("Male, non-surgical", 0, 0), ("Female, non-surgical", 1, 0),
             ("Male, surgical", 0, 1), ("Female, surgical", 1, 1)]


# ---------------------------------------------------------------------------
# Cohort and design
# ---------------------------------------------------------------------------
def load_cohort(survey_path):
    """2024 cohort with complete baseline covariates (n = 910)."""
    survey = pd.read_csv(survey_path, usecols=["userid", "year", *BASELINE_X, *[f"PHQtot{q}" for q in range(T)]],
                         low_memory=False)
    survey = survey[survey.year.eq(2024)].copy()
    depr = pd.to_numeric(survey.depr0, errors="coerce")
    survey["depr0"] = depr.map({1: "Yes", 2: "No"}).where(depr.notna(), pd.NA)
    eth = pd.to_numeric(survey.ethnicity, errors="coerce")
    survey["ethnicity"] = eth.map({1: "white", 4: "asian"}).fillna("other").where(eth.notna(), pd.NA)
    return survey[survey[BASELINE_X].notna().all(axis=1)].copy()


def long_data(cohort, predictions):
    """One row per subject and visit, with the design of the mean model and predictions."""
    rows = []
    for q, quarter in enumerate(QUARTERS):
        d = cohort[["userid", *BASELINE_X, f"PHQtot{q}"]].rename(columns={f"PHQtot{q}": "Y"})
        rows.append(d.assign(quarter=quarter, time=q + 1, post_intern=int(q > 0), post_intern_time=q,
                             R=d.Y.notna().astype(int)))
    long = pd.concat(rows, ignore_index=True)
    pred = pd.read_csv(predictions).rename(columns=lambda c: c.replace("pred_phq", "Y_tilde"))
    long = long.merge(pred, on=["userid", "quarter"], how="left", validate="one_to_one")
    if long[["Y_tilde", *(f"Y_tilde_pattern_{p}" for p in PATTERNS)]].isna().any().any():
        raise ValueError("Missing predictions after merging.")
    long["id"] = long.userid.map({u: i for i, u in enumerate(sorted(cohort.userid.unique()))})
    female = (pd.to_numeric(long.sex, errors="coerce") == 2).astype(float)
    surgical = (pd.to_numeric(long.Surgical_Final, errors="coerce") == 1).astype(float)
    long = long.assign(
        intercept=1.0, depr0_Yes=long.depr0.eq("Yes").astype(float),
        Neu0=long.Neu0.astype(float), age=long.age.astype(float),
        **{"sex_2.0": female, "ethnicity_asian": long.ethnicity.eq("asian").astype(float),
           "ethnicity_other": long.ethnicity.eq("other").astype(float), "Surgical_Final_1": surgical,
           "post_intern_x_sex_2.0": long.post_intern * female,
           "post_intern_x_Surgical_Final_1": long.post_intern * surgical})
    long = long.drop(columns=[c for c in BASELINE_X if c not in TERMS])
    return long.sort_values(["id", "time"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Observation model: visit-specific ridge logistic regressions
# ---------------------------------------------------------------------------
def observation_features(long, features_path):
    """Inputs of the observation model at each visit: baseline covariates, PHQ-9
    response history, earlier survey / passive data (last value, recency, counts,
    availability, hinge terms), EFE0, previous-quarter SLE / cannabis and
    current-quarter passive mood / sleep summaries."""
    n = long.id.nunique()
    ids = long.drop_duplicates("id").sort_values("id").userid.to_numpy()
    Y = long.Y.to_numpy().reshape(n, T)
    R = long.R.to_numpy().reshape(n, T)
    baseline = long[long.time == 1][["Neu0", "age", "depr0_Yes", "sex_2.0", "ethnicity_asian",
                                     "ethnicity_other", "Surgical_Final_1"]].reset_index(drop=True)
    feats = pd.read_csv(features_path)
    grid = lambda col: feats.pivot(index="userid", columns="quarter", values=col).reindex(index=ids, columns=QUARTERS).to_numpy(float)
    sources = {"hours": grid("hours_current"), "error": grid("error_current"), "gad": grid("GAD_current"),
               "survey_sleep": grid("sleepAve_current"), "mood": grid("mood_current_mean"),
               "wearable_sleep": grid("sensor_sleep_current_mean") / 60.0}
    counts = {"mood": grid("mood_current_n_days"), "wearable_sleep": grid("sensor_sleep_current_n_nights")}
    first = feats.drop_duplicates("userid").set_index("userid").reindex(ids)
    frames = []
    for t in range(T):
        d = baseline.copy()
        if t > 0:
            past_y, past_r = Y[:, :t], R[:, :t]
            obs = past_r == 1
            d["obs_count"] = past_r.sum(axis=1).astype(float)
            d["last_r"] = past_r[:, -1].astype(float)
            d["has_yhist"] = obs.any(axis=1).astype(float)
            last = np.max(np.where(obs, np.arange(t), -1), axis=1)
            d["y_last"] = np.where(last >= 0, past_y[np.arange(n), np.maximum(last, 0)], 0.0)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                d["y_mean_obs"] = np.nan_to_num(np.nanmean(np.where(obs, past_y, np.nan), axis=1))
            d["response_gap"] = np.where(last >= 0, t - last, t + 1)
            for name, values in sources.items():
                avail = np.isfinite(values[:, :t])
                k = np.max(np.where(avail, np.arange(t), -1), axis=1)
                d[name + "_last"] = np.where(k >= 0, values[np.arange(n), np.maximum(k, 0)], np.nan)
                d[name + "_gap"] = np.where(k >= 0, t - k, t + 1)
                d[name + "_n_past"] = avail.sum(axis=1)
                if name in counts:
                    d[name + "_log_total_records"] = np.log1p(np.nansum(counts[name][:, :t], axis=1))
                d[name + "_available"] = avail.any(axis=1).astype(float)
            for name, knots in (("y_last", (5., 10., 15.)), ("hours_last", (40., 60., 80.)),
                                ("mood_last", (4., 7.)), ("wearable_sleep_last", (5., 7., 9.))):
                for knot in knots:
                    d[f"{name}_hinge_{knot:g}"] = np.maximum(d[name] - knot, 0.)
        d = d.loc[:, [c for c in d.columns if d[c].std() > 1e-12]]
        value = pd.to_numeric(first["EFE0"], errors="coerce").to_numpy()
        d["EFE0"], d["EFE0_available"] = value, np.isfinite(value).astype(float)
        if t > 0:
            fq = feats[feats.quarter.eq(QUARTERS[t])].set_index("userid").reindex(ids)
            for col in ("SLE_prev", "cannabis_prev", "mood_current_mean", "mood_current_n_days",
                        "sensor_sleep_current_mean", "sensor_sleep_current_n_nights"):
                value = pd.to_numeric(fq[col], errors="coerce").to_numpy()
                d[col], d[col + "_available"] = value, np.isfinite(value).astype(float)
        frames.append(d)
    return frames, R


def standardize(frame):
    """Standardize; missing values set to 0 (the mean) with an availability
    indicator for earlier survey / passive values; then drop constant, duplicated
    and linearly dependent columns."""
    columns = []
    for c in frame.columns:
        v = frame[c].to_numpy(float)
        ok = np.isfinite(v)
        mean, sd = (v[ok].mean(), v[ok].std()) if ok.any() else (0.0, 1.0)
        columns.append(np.where(ok, (v - mean) / (sd if sd > 1e-8 else 1.0), 0.0))
        if "_last" in c and not c.startswith("y_last"):
            columns.append(ok.astype(float))
    z = np.column_stack(columns)
    z = z[:, np.std(z, axis=0) > 1e-10]
    keep = []
    for j in range(z.shape[1]):
        if np.nanstd(z[:, j]) > 1e-12 and not any(np.allclose(z[:, j], z[:, k], atol=1e-12, rtol=0) for k in keep):
            keep.append(j)
    current, selected = np.ones((len(z), 1)), []
    for j in keep:
        candidate = np.column_stack([current, z[:, j]])
        if np.linalg.matrix_rank(candidate, tol=1e-12) > np.linalg.matrix_rank(current, tol=1e-12):
            selected.append(j)
            current = candidate
    return z[:, selected]


def fit_observation_model(frames, R):
    """Ridge logistic regression at each visit (penalty 300 ||alpha_{t,-0}||^2 / 2).
    Returns p (n x T), the stacked design h (n x T x q; row t of subject i holds
    h_it in the coefficient block of visit t) and the subject-level influence
    function alpha_if of the stacked coefficients alpha."""
    n = len(R)
    p, designs, penalties = np.zeros((n, T)), [], []
    for t in range(T):
        z = np.column_stack([np.ones(n), standardize(frames[t])])
        penalty = np.r_[0.0, np.full(z.shape[1] - 1, PENALTY)]

        def objective(alpha_t):
            eta = z @ alpha_t
            return (np.logaddexp(0.0, eta).sum() - R[:, t] @ eta + 0.5 * np.dot(penalty * alpha_t, alpha_t),
                    z.T @ (expit(eta) - R[:, t]) + penalty * alpha_t)

        fit = minimize(objective, np.zeros(z.shape[1]), method="L-BFGS-B", jac=True,
                       options={"maxiter": 2000, "ftol": 1e-13, "gtol": 1e-7, "maxls": 40})
        p[:, t] = expit(z @ fit.x)
        h_t = np.zeros((n, T, z.shape[1]))
        h_t[:, t] = z
        designs.append(h_t)
        penalties.append(penalty)
    h = np.concatenate(designs, axis=2)
    flat = h.reshape(n * T, -1)
    score = np.einsum("ntd,nt->nd", h, R - p)
    score -= score.mean(axis=0)
    information = (flat.T * (p * (1 - p)).ravel()) @ flat / n + np.diag(np.concatenate(penalties)) / n
    alpha_if = score @ np.linalg.pinv(information, rcond=1e-11).T
    h = h * ((p > EPS) & (p < 1 - EPS))[:, :, None]
    return np.clip(p, EPS, 1 - EPS), h, alpha_if


# ---------------------------------------------------------------------------
# Estimators
# ---------------------------------------------------------------------------
def covariance(phi):
    phi = phi - phi.mean(axis=0)
    return phi.T @ phi / len(phi) ** 2


def augment(theta, phi, delta, phi_delta):
    """theta - W delta with W from centered, standardized contrast influence functions."""
    centered = phi_delta - phi_delta.mean(axis=0)
    sd = np.sqrt(np.diag(centered.T @ centered)).clip(1e-12)
    z = centered / sd
    W = (phi.T @ z) @ np.linalg.pinv(z.T @ z, rcond=1e-10) / sd[None, :]
    return theta - W @ delta, phi - centered @ W.T


def linear_root(x, y, w, h=None, alpha_if=None, dw=None):
    """Weighted working-independence root and influence function; `dw` is
    d w / d logit p, which gives the observation-model estimation term."""
    n = len(x)
    y = np.where(w != 0, y, 0.0)
    inverse = np.linalg.pinv(np.einsum("nti,nt,ntj->ij", x, w, x) / n)
    beta = inverse @ (np.einsum("nti,nt,nt->i", x, w, y) / n)
    residual = y - np.einsum("nti,i->nt", x, beta)
    scores = np.einsum("nti,nt->ni", x, w * residual)
    if h is not None:
        scores = scores + alpha_if @ (np.einsum("nti,nt,ntd->id", x, dw * residual, h) / n).T
    return beta, scores @ inverse.T


def singleton_estimators(long, p, h, alpha_if):
    n = long.id.nunique()
    x = long[TERMS].to_numpy().reshape(n, T, -1)
    y = long.Y.to_numpy().reshape(n, T)
    pred = long.Y_tilde.to_numpy().reshape(n, T)
    R = long.R.to_numpy().reshape(n, T)
    w = R / p
    theta, phi = linear_root(x, y, w, h, alpha_if, -w * (1 - p))
    g_obs, phi_obs = linear_root(x, pred, w, h, alpha_if, -w * (1 - p))
    g_filt, phi_filt = linear_root(x, pred, np.ones_like(p))
    g_mis, phi_mis = linear_root(x, pred, (1 - R) / (1 - p), h, alpha_if, (1 - R) * p / (1 - p))
    return {"WOV (single visit)": (theta, phi),
            "VA-PPI-F (single visit)": augment(theta, phi, g_obs - g_filt, phi_obs - phi_filt),
            "VA-PPI-M (single visit)": augment(theta, phi, g_obs - g_mis, phi_obs - phi_mis)}


def exchangeable_scores(fit, frame, n):
    """Subject-level scores and bread / n of an exchangeable weighted GEE."""
    beta, scale = np.asarray(fit.params), float(fit.scale)
    rho = float(np.asarray(fit.cov_struct.dep_params))
    contribution, bread = np.zeros((n, len(beta))), np.zeros((len(beta), len(beta)))
    for sid, s in frame.groupby("id", sort=True):
        x, m = s[TERMS].to_numpy(float), len(s)
        vinv = (np.eye(m) - rho / (1 + (m - 1) * rho) * np.ones((m, m))) / (1 - rho) / scale
        w = s.w.to_numpy(float)
        contribution[sid] = x.T @ (vinv @ (w * (s.Y_masked.to_numpy(float) - x @ beta)))
        bread += x.T @ (vinv @ (w[:, None] * x))
    return contribution, bread / n


def whole_trajectory_estimators(long, p, h, alpha_if):
    """WCC and whole-trajectory VA-PPI-F / VA-PPI-M with exchangeable working
    correlation fixed at the WCC estimate; predictions recomputed per pattern."""
    n = long.id.nunique()
    R = long.R.to_numpy().reshape(n, T)
    pattern_prob = np.prod(np.where(R == 1, p, 1 - p), axis=1)
    pattern_dlog = np.einsum("ntd,nt->nd", h, R - p)          # d log pi_i(r) / d alpha
    complete = R.all(axis=1)

    def solve(select, weight, pattern, rho=None, dlog=pattern_dlog):
        """Weighted exchangeable GEE on the subjects `select`, with the outcomes
        masked under `pattern` replaced by the predictions computed for it;
        `dlog` is -d log(weight) / d alpha."""
        frame = long[np.repeat(select, T)].copy()
        unmasked = np.tile(np.array(list(pattern), dtype=int).astype(bool), select.sum())
        frame["Y_masked"] = (frame.Y if pattern == "11111"
                             else np.where(unmasked, frame.Y, frame[f"Y_tilde_pattern_{pattern}"]))
        frame["w"] = np.repeat(weight[select], T)
        corr = Exchangeable()
        if rho is not None:
            corr.dep_params = rho
        fit = GEE(frame.Y_masked.to_numpy(), frame[TERMS].to_numpy(), groups=frame.id.to_numpy(),
                  weights=frame.w.to_numpy(), family=Gaussian(), cov_struct=corr, update_dep=rho is None).fit()
        contribution, bread = exchangeable_scores(fit, frame, n)
        sensitivity = -contribution.T @ dlog / n
        phi = (contribution + alpha_if @ sensitivity.T) @ np.linalg.pinv(bread).T
        return np.asarray(fit.params), phi, float(np.asarray(fit.cov_struct.dep_params))

    theta, phi, rho = solve(complete, 1 / pattern_prob, "11111")
    print(f"WCC exchangeable correlation: {rho:.3f}")
    contrasts = {"F": [], "M": []}
    for pattern in PATTERNS:
        unmasked = np.array(list(pattern), dtype=int).astype(bool)
        ref_obs, phi_ref_obs, _ = solve(complete, 1 / pattern_prob, pattern, rho)
        filtered = R[:, unmasked].all(axis=1)                # filtered reference
        ref_cmp, phi_ref_cmp, _ = solve(filtered, 1 / np.prod(p[:, unmasked], axis=1), pattern, rho,
                                        np.einsum("ntd,nt->nd", h[:, unmasked, :], 1 - p[:, unmasked]))
        contrasts["F"].append((ref_obs - ref_cmp, phi_ref_obs - phi_ref_cmp))
        exact = (R == unmasked).all(axis=1)                  # missing-exact reference
        ref_cmp, phi_ref_cmp, _ = solve(exact, 1 / pattern_prob, pattern, rho)
        contrasts["M"].append((ref_obs - ref_cmp, phi_ref_obs - phi_ref_cmp))
    out = {"WCC": (theta, phi)}
    for ref, items in contrasts.items():
        out[f"VA-PPI-{ref} (whole trajectory)"] = augment(
            theta, phi, np.concatenate([d for d, _ in items]), np.hstack([f for _, f in items]))
    return out


def mice(cohort, m=100, maxit=20, seed=2024):
    """MICE with predictive mean matching (R package mice, mice_ihs.R): each PHQ-9
    is imputed from the other PHQ-9 values, the other response indicators and the
    baseline covariates, with m independent chains of maxit iterations; completed
    data analysed by exchangeable GEE with robust covariance; Rubin's rules."""
    y_cols = [f"PHQtot{q}" for q in range(T)]
    wide = cohort[y_cols].rename(columns={c: f"Y_{q + 1}" for q, c in enumerate(y_cols)}).reset_index(drop=True)
    for q in range(1, T + 1):
        wide[f"R_{q}"] = wide[f"Y_{q}"].notna().astype(int)
    base = cohort.reset_index(drop=True)
    wide["Neu0"] = pd.to_numeric(base.Neu0, errors="coerce")
    wide["age"] = pd.to_numeric(base.age, errors="coerce")
    wide["depr0_yes"] = base.depr0.eq("Yes").astype(int)
    wide["sex_2"] = (pd.to_numeric(base.sex, errors="coerce") == 2).astype(int)
    wide["ethnicity_asian"] = base.ethnicity.eq("asian").astype(int)
    wide["ethnicity_other"] = base.ethnicity.eq("other").astype(int)
    wide["surgical_1"] = (pd.to_numeric(base.Surgical_Final, errors="coerce") == 1).astype(int)
    with tempfile.TemporaryDirectory() as tmp:
        input_csv, output_csv = Path(tmp) / "input.csv", Path(tmp) / "imputed.csv"
        wide.to_csv(input_csv, index=False)
        subprocess.run(["Rscript", str(CODE_DIR / "mice_ihs.R"), str(maxit), str(input_csv), str(output_csv),
                        str(m), str(seed)], check=True)
        imputed = pd.read_csv(output_csv)
    exog = np.vstack([np.column_stack([
        np.ones(len(wide)), np.full(len(wide), float(q > 0)), np.full(len(wide), float(q)),
        wide.depr0_yes, wide.Neu0, wide.age, wide.sex_2, wide.ethnicity_asian, wide.ethnicity_other,
        wide.surgical_1, float(q > 0) * wide.sex_2, float(q > 0) * wide.surgical_1]) for q in range(T)])
    groups = np.tile(base.userid.to_numpy(), T)
    thetas, covs = [], []
    for _, completed_wide in imputed.groupby("imputation", sort=True):
        completed_wide = completed_wide.sort_values("row")
        endog = np.concatenate([completed_wide[f"Y_{q + 1}"].to_numpy(float) for q in range(T)])
        fit = GEE(endog, exog, groups=groups, family=Gaussian(), cov_struct=Exchangeable()).fit()
        thetas.append(np.asarray(fit.params))
        covs.append(np.asarray(fit.cov_params()))
    theta = np.vstack(thetas)
    total = np.mean(covs, axis=0) + (1 + 1 / m) * np.cov(theta, rowvar=False, ddof=1)
    return theta.mean(axis=0), total


def describe(long, p):
    """Numbers quoted in the paper (response, observation model, predictions)."""
    n = long.id.nunique()
    R = long.R.to_numpy().reshape(n, T)
    print("Observed PHQ-9 by visit:", dict(zip(QUARTERS, R.sum(axis=0).tolist())), "total", int(R.sum()),
          f"of {R.size}")
    patterns = pd.Series(["".join(map(str, r)) for r in R]).value_counts()
    print(f"{len(patterns)} response patterns:", patterns.to_dict())
    incomplete = patterns.drop("11111", errors="ignore")
    frequent = sorted(incomplete[incomplete >= 40].index)
    print(f"Incomplete patterns with >= 40 participants: {frequent} (PATTERNS = {sorted(PATTERNS)}); "
          f"they cover {incomplete[list(PATTERNS)].sum()} of {incomplete.sum()} participants with incomplete "
          f"trajectories ({100 * incomplete[list(PATTERNS)].sum() / incomplete.sum():.1f}%)")
    other = incomplete.drop([*PATTERNS, "00000"], errors="ignore")
    print(f"No outcome observed: {incomplete.get('00000', 0)}; other incomplete patterns: "
          f"{len(other)} patterns, {other.sum()} participants")
    print(f"Fitted observation probabilities: {p.min():.3f}-{p.max():.3f}; largest single-visit weights: "
          f"{(1 / p)[R == 1].max():.1f} (observed), {(1 / (1 - p))[R == 0].max():.1f} (missing)")
    pattern_prob = np.prod(np.where(R == 1, p, 1 - p), axis=1)
    exact = max((1 / pattern_prob)[(R == np.array(list(m), dtype=int)).all(axis=1)].max() for m in PATTERNS)
    filtered = max((1 / np.prod(p[:, u], axis=1))[R[:, u].all(axis=1)].max()
                   for u in (np.array(list(m), dtype=int).astype(bool) for m in PATTERNS))
    print(f"Largest whole-trajectory weights: {exact:.1f} (missing-exact), {filtered:.1f} (filtered)")
    obs = long[long.R == 1]
    r2 = lambda d: 1 - np.sum((d.Y - d.Y_tilde) ** 2) / np.sum((d.Y - d.Y.mean()) ** 2)
    print(f"Predictions on observed 2024 outcomes: RMSE {np.sqrt(np.mean((obs.Y - obs.Y_tilde) ** 2)):.2f}, "
          f"R2 {r2(obs):.2f}, by visit", {q: round(float(r2(d)), 2) for q, d in obs.groupby("quarter")})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--survey", required=True)
    parser.add_argument("--features", required=True, help="2024 quarter feature file (features.py)")
    parser.add_argument("--predictions", required=True, help="2024 predictions (predictions.py)")
    parser.add_argument("--out", default="../results")
    args = parser.parse_args()
    cohort = load_cohort(args.survey)
    long = long_data(cohort, args.predictions)
    p, h, alpha_if = fit_observation_model(*observation_features(long, args.features))
    describe(long, p)
    fits = {name: (theta, covariance(phi)) for name, (theta, phi) in
            {**singleton_estimators(long, p, h, alpha_if), **whole_trajectory_estimators(long, p, h, alpha_if)}.items()}
    fits["MI (MICE)"] = mice(cohort)
    estimates, subgroups = [], []
    for method, (theta, cov) in fits.items():
        se = np.sqrt(np.diag(cov))
        estimates += [{"method": method, "term": term, "estimate": theta[j],
                       "ci_lower": theta[j] - 1.96 * se[j], "ci_upper": theta[j] + 1.96 * se[j]}
                      for j, term in enumerate(TERMS)]
        for label, female, surgical in SUBGROUPS:
            a = np.zeros(len(TERMS))                        # post-internship-start level shift
            a[TERMS.index("post_intern")] = 1
            a[TERMS.index("post_intern_x_sex_2.0")] = female
            a[TERMS.index("post_intern_x_Surgical_Final_1")] = surgical
            est, s = a @ theta, np.sqrt(a @ cov @ a)
            subgroups.append({"method": method, "subgroup": label, "estimate": est,
                              "ci_lower": est - 1.96 * s, "ci_upper": est + 1.96 * s})
    out = Path(args.out)
    pd.DataFrame(estimates).to_csv(out / "real_data_estimates.csv", index=False)
    pd.DataFrame(subgroups).to_csv(out / "real_data_subgroups.csv", index=False)


if __name__ == "__main__":
    main()
