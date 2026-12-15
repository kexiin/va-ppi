"""PHQ-9 predictions for the 2024 cohort from models trained on 2021--2023
(Supplementary Material, Intern Health Study prediction model).

Baseline model: histogram gradient boosting (HGBR) on baseline covariates and
EFE0. Follow-up model (Q1--Q4): HGBR on the baseline anchor (observed BL PHQ-9
when available, otherwise the baseline prediction), baseline covariates,
previous-quarter PHQ-9 / survey / passive measures and current-quarter passive
mood and sleep summaries. Hyperparameters by 5-fold subject-grouped CV.
Predictions are also recomputed for each retained incomplete pattern from the
history masked to that pattern.

  python predictions.py --train data/ihs_2021_features.csv data/ihs_2022_features.csv \
      data/ihs_2023_features.csv --predict data/ihs_2024_features.csv --out data/predictions_2024.csv
"""

import argparse

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold, cross_val_predict, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

SEED = 2024
CATEGORICAL = ["depr0", "sex", "ethnicity", "Surgical_Final"]
BASELINE_FEATURES = ["depr0", "EFE0", "Neu0", "age", "sex", "ethnicity", "Surgical_Final"]
FOLLOWUP_FEATURES = [
    "anchor_bl", "anchor_bl_observed", "post_intern_time", "PHQtot0", "depr0", "EFE0", "Neu0", "age", "sex",
    "ethnicity", "Surgical_Final", "phq_prev", "phq_prev_observed", "hours_prev", "error_prev", "sleepAve_prev",
    "GAD_prev", "SLE_prev", "cannabis_prev", "mood_prev_mean", "sensor_sleep_prev_mean", "mood_current_mean",
    "mood_current_n_days", "sensor_sleep_current_mean", "sensor_sleep_current_n_nights"]
grid = lambda rows: [dict(zip(("learning_rate", "max_iter", "max_leaf_nodes", "min_samples_leaf",
                               "l2_regularization"), r)) for r in rows]
BASELINE_GRID = grid([(0.03, 250, 15, 25, 1.0), (0.05, 250, 15, 25, 1.0), (0.05, 350, 31, 15, 1.0)])
FOLLOWUP_GRID = grid([(0.02, 250, 7, 70, 5.0), (0.03, 250, 7, 60, 3.0), (0.03, 350, 15, 50, 3.0),
                      (0.05, 250, 15, 50, 2.0), (0.05, 350, 15, 40, 2.0)])
PATTERNS = ("10000", "11000", "11110")
SURVEY = ("hours", "error", "sleepAve", "GAD", "SLE", "cannabis")


def hgbr(features, params):
    numeric = [c for c in features if c not in CATEGORICAL]
    categorical = [c for c in features if c in CATEGORICAL]
    encode = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                       ("encoder", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False))])
    model = HistGradientBoostingRegressor(loss="squared_error", random_state=SEED, **params)
    return Pipeline([("preprocess", ColumnTransformer([("num", "passthrough", numeric),
                                                        ("cat", encode, categorical)])), ("model", model)])


def tuned(data, features, param_grid):
    """Grid point with the smallest subject-grouped CV RMSE (ties: smaller SD)."""
    scores = []
    for params in param_grid:
        rmse = -cross_val_score(hgbr(features, params), data[features], data.target_phq,
                                cv=GroupKFold(5), groups=data.userid, scoring="neg_root_mean_squared_error")
        scores.append((rmse.mean(), rmse.std(ddof=1)))
    return param_grid[min(range(len(scores)), key=lambda k: scores[k])]


def add_anchor(df, baseline_prediction):
    """anchor_bl = observed BL PHQ-9 at follow-ups when available, else the BL prediction."""
    observed = df.loc[df.quarter.eq("BL"), ["userid", "target_phq"]].rename(columns={"target_phq": "observed_bl"})
    out = df.merge(observed.drop_duplicates("userid"), on="userid", how="left")
    out = out.merge(baseline_prediction.rename("pred_bl").rename_axis("userid").reset_index(), on="userid", how="left")
    use = out.observed_bl.notna() & out.quarter.ne("BL")
    out["anchor_bl_observed"] = use.astype(int)
    out["anchor_bl"] = out.observed_bl.where(use, out.pred_bl)
    return out


def mask_history(df, pattern):
    """Features as if the PHQ-9 history followed `pattern` (BL..Q4): a masked
    outcome, and the survey items collected with it, are unavailable as
    previous-quarter inputs; passive summaries are kept."""
    out = df.copy()
    visit = out.quarter.map({"BL": 0, "Q1": 1, "Q2": 2, "Q3": 3, "Q4": 4})
    if pattern[0] == "0":
        out["PHQtot0"] = np.nan
        out.loc[out.quarter.eq("BL"), "target_phq"] = np.nan
    for q in range(1, 5):
        rows = visit.eq(q)
        if pattern[q - 1] == "0":
            out.loc[rows, ["phq_prev", *[f"{s}_prev" for s in SURVEY]]] = np.nan
            out.loc[rows, "phq_prev_observed"] = 0
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", nargs="+", required=True)
    parser.add_argument("--predict", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    train = pd.concat([pd.read_csv(f) for f in args.train], ignore_index=True)
    test = pd.read_csv(args.predict)

    # Baseline model; training anchors use out-of-fold baseline predictions
    bl_all = train[train.quarter.eq("BL")].copy()
    bl = bl_all[bl_all.target_phq.notna()].copy()
    baseline_params = tuned(bl, BASELINE_FEATURES, BASELINE_GRID)
    baseline_model = hgbr(BASELINE_FEATURES, baseline_params)
    bl["oof"] = cross_val_predict(baseline_model, bl[BASELINE_FEATURES], bl.target_phq, cv=GroupKFold(5),
                                  groups=bl.userid)
    baseline_model.fit(bl[BASELINE_FEATURES], bl.target_phq)
    bl_all["full"] = baseline_model.predict(bl_all[BASELINE_FEATURES])
    bl_all = bl_all.merge(bl[["userid", "oof"]], on="userid", how="left")
    train_anchor = bl_all.oof.where(bl_all.oof.notna(), bl_all.full).set_axis(bl_all.userid)
    train_anchor = train_anchor[~train_anchor.index.duplicated()]
    test_bl = test[test.quarter.eq("BL")]
    test_anchor = pd.Series(baseline_model.predict(test_bl[BASELINE_FEATURES]), index=test_bl.userid)
    test_anchor = test_anchor[~test_anchor.index.duplicated()]

    # Follow-up model
    follow = add_anchor(train, train_anchor)
    follow = follow[follow.target_phq.notna() & follow.anchor_bl.notna() & follow.quarter.isin(["Q1", "Q2", "Q3", "Q4"])]
    followup_params = tuned(follow, FOLLOWUP_FEATURES, FOLLOWUP_GRID)
    followup_model = hgbr(FOLLOWUP_FEATURES, followup_params)
    followup_model.fit(follow[FOLLOWUP_FEATURES], follow.target_phq)
    print(f"Training cohorts: {train.userid.nunique()} subjects, {len(follow)} observed follow-up assessments")
    print("Selected hyperparameters: baseline model", baseline_params, "; follow-up model", followup_params)

    def predict(data):
        data = add_anchor(data, test_anchor)
        pred = data.pred_bl.to_numpy(float).copy()
        post = data.quarter.ne("BL").to_numpy()
        pred[post] = np.clip(followup_model.predict(data.loc[post, FOLLOWUP_FEATURES]), 0, 27)
        return data[["userid", "quarter"]].assign(pred_phq=np.clip(pred, 0, 27))

    out = predict(test)
    for pattern in PATTERNS:
        masked = predict(mask_history(test, pattern)).rename(columns={"pred_phq": f"pred_phq_pattern_{pattern}"})
        out = out.merge(masked, on=["userid", "quarter"], how="left")
    out.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
