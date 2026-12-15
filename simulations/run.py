"""Run replications of one simulation setting, or summarize saved replications.

Examples
  python run.py sim1 --sigma 0.5 --reps 0 1000 --mi          # Simulation I, prediction-noise grid
  python run.py sim1 --sigma 0.5 --lam 2 --reps 0 1000       # Simulation I, conditional-bias grid
  python run.py sim1 --sigma 2 --n 500 --reps 0 1000 --mi    # Simulation I, sample-size grid
  python run.py sim1-whole --sigma 0.5 --reps 0 1000         # Simulation I, whole-trajectory estimators
  python run.py sim2 --sigma 0.5 --reps 0 1000 [--mi]        # Simulation II
  python run.py dr --reps 0 1000                             # DR extension
  python run.py summarize                                    # all Monte Carlo summaries -> ../results
  python run.py describe --reps 0 1000                       # Simulation I observation rates

Each simulation call writes <out>/<study>/<setting>_reps<a>-<b>.csv (one row per
replication, estimator and parameter). Replications are independent, so ranges
can be run in parallel and summarized together.

`summarize` reads the folders written by the commands in README.md (raw/,
raw_mi/, raw_n/, raw_n_mi/) and writes the files of results/ that
figures/make_figures.py reads."""

import argparse
from pathlib import Path
import warnings

import pandas as pd

import dr
import sim1
import sim1_whole_trajectory
import sim2
from common import summarize

STUDIES = {
    "sim1": (lambda a, r: sim1.run_replication(r, a.n, a.sigma, a.lam, a.mi), 5000),
    "sim1-whole": (lambda a, r: sim1_whole_trajectory.run_replication(r, a.n, a.sigma, a.lam), 5000),
    "sim2": (lambda a, r: sim2.run_replication(r, a.n, a.sigma, a.mi), 50_000),
    "dr": (lambda a, r: dr.run_replication(r, a.n), 5000),
}
SETTINGS = {"sim1": ("n", "sigma", "lambda"), "sim1-whole": ("n", "sigma", "lambda"),
            "sim2": ("n", "sigma"), "dr": ("n",)}
SETTING = ["n", "sigma", "lambda", "mechanism", "obs_model", "q", "prediction"]
MI_METHODS = ["MI (MICE)", "MI (correct)"]
# Methods that do not use the predictions, and so do not depend on sigma or lambda
PREDICTION_FREE = ["Oracle", "WOV", "WCC", "WOV (pairwise)", *MI_METHODS]
SIM1_FIGURE_PARAMS = ["Time", "x1", "x2"]       # coefficients shown in the Simulation I figures


def run(args):
    replicate, default_n = STUDIES[args.study]
    args.n = args.n or default_n
    setting = {"n": args.n, "sigma": args.sigma, "lambda": args.lam}
    setting = {k: setting[k] for k in SETTINGS[args.study]}
    rows = []
    for r in range(*args.reps):
        for row in replicate(args, r):
            rows.append({**setting, "rep": r, **row})
        print(f"{args.study}: replication {r} done", flush=True)
    out = Path(args.out) / args.study
    out.mkdir(parents=True, exist_ok=True)
    name = "_".join(f"{k}{v}" for k, v in setting.items())
    name += f"{'_mi' if args.mi else ''}_reps{args.reps[0]}-{args.reps[1]}.csv"
    pd.DataFrame(rows).to_csv(out / name, index=False)


# ---------------------------------------------------------------------------
# Monte Carlo summaries
# ---------------------------------------------------------------------------
def read_replications(folder, mi_only=False):
    """All replication files of one folder. MI rows are taken only from the
    `--mi` runs (mi_only=True); the other rows only from the runs without MI."""
    files = sorted(Path(folder).glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"no replication files in {folder}")
    raw = pd.concat([pd.read_csv(f, keep_default_na=False, na_values=[""]) for f in files], ignore_index=True)
    return raw[raw.method.isin(MI_METHODS) == mi_only]


def mc_summary(raw, module, pool=True, params=None, variance_ratio=False):
    """Relative bias, coverage and CI width per setting, estimator and parameter.

    With pool=True, prediction-free methods get empty sigma / lambda and are
    summarized once per sample size (they are identical across these settings)."""
    raw = raw.copy()
    if params is not None:
        raw = raw[raw.param.isin(params)]
    by = [c for c in SETTING if c in raw.columns]
    raw[by] = raw[by].astype(object).where(raw[by].notna(), "")
    if pool:
        free = raw.method.isin(PREDICTION_FREE)
        raw.loc[free, [c for c in ("sigma", "lambda") if c in raw.columns]] = ""
        raw = raw.drop_duplicates([*by, "rep", "method", "param"])
    truth = dict(zip(module.PARAMS, module.THETA))
    return summarize(raw, truth, by, variance_ratio)


def summarize_all(root, results):
    """Write the six simulation summaries in results/ from the replication folders."""
    root, results = Path(root), Path(results)
    results.mkdir(parents=True, exist_ok=True)

    def both(study, folder="raw", mi_folder="raw_mi"):
        return pd.concat([read_replications(root / folder / study),
                          read_replications(root / mi_folder / study, mi_only=True)], ignore_index=True)

    free = lambda d: d.method.isin(PREDICTION_FREE)
    s1 = both("sim1")
    out = {
        "sim1_noise.csv": mc_summary(s1[free(s1) | (s1["lambda"] == 0)], sim1, params=SIM1_FIGURE_PARAMS),
        "sim1_bias.csv": mc_summary(s1[free(s1) | (s1["sigma"] == 0.5)], sim1, params=SIM1_FIGURE_PARAMS),
        "sim1_n.csv": mc_summary(both("sim1", "raw_n", "raw_n_mi"), sim1, params=SIM1_FIGURE_PARAMS),
        "sim1_whole_trajectory.csv": mc_summary(read_replications(root / "raw" / "sim1-whole"), sim1,
                                                pool=False, variance_ratio=True),
        "sim2.csv": mc_summary(both("sim2"), sim2),
        "dr.csv": mc_summary(read_replications(root / "raw" / "dr"), sim1, pool=False),
    }
    for name, frame in out.items():
        frame.to_csv(results / name, index=False)
        print("wrote", results / name)


def main():
    warnings.simplefilter("ignore")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("study", choices=[*STUDIES, "summarize", "describe"])
    parser.add_argument("--sigma", type=float, default=0.5, help="prediction-noise SD")
    parser.add_argument("--lam", type=float, default=0.0, help="Sim I conditional prediction bias")
    parser.add_argument("--n", type=int, default=None)
    parser.add_argument("--reps", type=int, nargs=2, default=(0, 1000), metavar=("FIRST", "STOP"))
    parser.add_argument("--mi", action="store_true", help="also run the two MI comparators (needs R)")
    parser.add_argument("--out", default="raw", help="output folder of the replications")
    parser.add_argument("--root", default=".", help="summarize: folder containing raw/, raw_mi/, ...")
    parser.add_argument("--results", default="../results", help="summarize: output folder")
    args = parser.parse_args()
    if args.study == "summarize":
        return summarize_all(args.root, args.results)
    if args.study == "describe":
        return sim1.describe_missingness(args.reps, args.n or 5000)
    return run(args)


if __name__ == "__main__":
    main()
