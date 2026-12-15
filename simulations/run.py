"""Run replications of one simulation setting, or summarize saved replications.

Examples
  python run.py sim1 --sigma 0.5 --whole --reps 0 1000
  python run.py sim1 --sigma 0.5 --lam 2 --whole --reps 0 1000
  python run.py sim1 --sigma 0 --mi --reps 0 1000
  python run.py sim1 --n 500 --sigma 2 --reps 0 1000
  python run.py sim2 --sigma 0.5 --reps 0 1000 [--mi]
  python run.py dr --reps 0 1000
  python run.py summarize                                    # raw/{sim1,sim2,dr} -> ../results
  python run.py describe --reps 0 1000                       # Simulation I observation rates

Each simulation call writes <out>/<study>/<setting>_reps<a>-<b>.csv (one row per
replication, estimator and parameter). Replications are independent, so ranges
can be run in parallel and summarized together.
"""

import argparse
from pathlib import Path
import warnings

import pandas as pd

import dr
import sim1
import sim2
from common import summarize

STUDIES = {
    "sim1": (lambda a, r: sim1.run_replication(r, a.n, a.sigma, a.lam, a.mi, a.whole), 5000),
    "sim2": (lambda a, r: sim2.run_replication(r, a.n, a.sigma, a.mi), 50_000),
    "dr": (lambda a, r: dr.run_replication(r, a.n), 5000),
}
SETTINGS = {"sim1": ("n", "sigma", "lambda"), "sim2": ("n", "sigma"), "dr": ("n",)}
SETTING = ["n", "sigma", "lambda", "mechanism", "obs_model", "q", "prediction"]
MI_METHODS = ["MI (MICE)", "MI (correct)"]
PREDICTION_FREE = ["Oracle", "WOV", "WCC", "WOV (pairwise)",
                   "WCC (whole trajectory, IND)", "WCC (whole trajectory, EX)", *MI_METHODS]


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
    if args.whole:
        name += "_whole"
    if args.mi:
        name += "_mi"
    name += f"_reps{args.reps[0]}-{args.reps[1]}.csv"
    pd.DataFrame(rows).to_csv(out / name, index=False)


# ---------------------------------------------------------------------------
# Monte Carlo summaries
# ---------------------------------------------------------------------------
def read_replications(folder):
    """Read all replication CSVs in `folder`. When both `--mi` and non-`--mi`
    runs are present, `_mi_` files supply only the MI rows."""
    files = sorted(Path(folder).glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"no replication files in {folder}")
    has_non_mi = any("_mi_" not in f.name for f in files)
    parts = []
    for f in files:
        df = pd.read_csv(f, keep_default_na=False, na_values=[""])
        if has_non_mi:
            df = df[df.method.isin(MI_METHODS) == ("_mi_" in f.name)]
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


def mc_summary(raw, module, pool=True, variance_ratio=False):
    """Relative bias, coverage and CI width per setting, estimator and parameter.

    With pool=True, prediction-free methods get empty sigma / lambda and are
    summarized once per sample size."""
    raw = raw.copy()
    by = [c for c in SETTING if c in raw.columns]
    raw[by] = raw[by].astype(object).where(raw[by].notna(), "")
    if pool:
        free = raw.method.isin(PREDICTION_FREE)
        raw.loc[free, [c for c in ("sigma", "lambda") if c in raw.columns]] = ""
    raw = raw.drop_duplicates([*by, "rep", "method", "param"])
    truth = dict(zip(module.PARAMS, module.THETA))
    return summarize(raw, truth, by, variance_ratio)


def summarize_all(raw_root, results):
    """Write results/{sim1,sim2,dr}.csv from the replication folders in `raw_root`."""
    raw_root, results = Path(raw_root), Path(results)
    results.mkdir(parents=True, exist_ok=True)
    specs = (
        ("sim1.csv", "sim1", sim1, True, True),
        ("sim2.csv", "sim2", sim2, True, False),
        ("dr.csv", "dr", sim1, False, False),
    )
    for filename, folder, module, pool, var_ratio in specs:
        frame = mc_summary(read_replications(raw_root / folder), module, pool=pool, variance_ratio=var_ratio)
        frame.to_csv(results / filename, index=False)
        print("wrote", results / filename)


def main():
    warnings.simplefilter("ignore")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("study", choices=[*STUDIES, "summarize", "describe"])
    parser.add_argument("--sigma", type=float, default=0.5, help="prediction-noise SD")
    parser.add_argument("--lam", type=float, default=0.0, help="Sim I conditional prediction bias")
    parser.add_argument("--n", type=int, default=None)
    parser.add_argument("--reps", type=int, nargs=2, default=(0, 1000), metavar=("FIRST", "STOP"))
    parser.add_argument("--whole", action="store_true", help="Sim I: also run whole-trajectory estimators")
    parser.add_argument("--mi", action="store_true", help="also run the two MI comparators (needs R)")
    parser.add_argument("--out", default="raw", help="output folder of the replications (or input folder for summarize)")
    parser.add_argument("--results", default="../results", help="summarize: output folder")
    args = parser.parse_args()
    if args.study == "summarize":
        return summarize_all(args.out, args.results)
    if args.study == "describe":
        return sim1.describe_missingness(args.reps, args.n or 5000)
    return run(args)


if __name__ == "__main__":
    main()
