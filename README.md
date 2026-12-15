# Longitudinal Prediction-Powered Inference

Official repository for the paper **[Longitudinal Prediction-Powered Inference](https://arxiv.org/abs/2612.15781)** (Li, Chen, and Wu, 2026).

## Repository structure

* `simulations/` — Simulation studies:
  * `sim1.py`: Simulation I (single-visit vs whole-trajectory GEE under prediction noise, conditional prediction bias, and varying sample sizes)
  * `sim2.py`: Simulation II (pairwise vs whole-trajectory smoothed median regression for longitudinal eGFR slopes)
  * `dr.py`: Double-robustness simulation under misspecified observation models
  * `common.py`, `r/`: Shared estimation/inference routines and R/Stan multiple-imputation benchmarks
  * `run.py`: Command-line runner and Monte Carlo summary aggregator
* `real_data/` — Intern Health Study data application (`features.py`, `predictions.py`, `analysis.py`, `mice_ihs.R`)
* `results/` — Precomputed Monte Carlo summaries (`sim1.csv`, `sim2.csv`, `dr.csv`) and real-data estimates (`real_data_estimates.csv`, `real_data_subgroups.csv`)
* `figures/make_figures.py` — Script reproducing all simulation and real-data figures from `results/`

## Requirements

* Python 3.10+ (`pip install -r requirements.txt`)
* R (>= 4.4) with `mice` (3.17.0) for the MICE comparators, plus `cmdstanr` and CmdStan (2.39.0) for the parametric Gaussian MI benchmark in Simulation I

## Quick start

Reproduce all figures from the precomputed summaries in `results/`:

```bash
python figures/make_figures.py
```

Run a single replication of Simulation I as a smoke test (~2 s, without MI):

```bash
cd simulations
python run.py sim1 --sigma 0.5 --reps 0 1 --out raw_smoke
```

## Re-running the simulations

From `simulations/`, each setting can be run across replications (default `--reps 0 1000`; ranges such as `--reps 0 50` can be parallelized across cluster jobs) and aggregated into `results/`:

```bash
# Simulation I: prediction noise, conditional bias, and sample size
for s in 0 0.2 0.5 1 2 3 4 5;       do python run.py sim1 --sigma $s --whole; done
for l in 0.1 0.2 0.5 1 1.5 2 3 4 5; do python run.py sim1 --sigma 0.5 --lam $l --whole; done
python run.py sim1 --sigma 0 --mi
for n in 100 200 500 1000 2000 3000 4000; do
  for s in 0.5 2; do python run.py sim1 --n $n --sigma $s; done
  python run.py sim1 --n $n --sigma 0 --mi
done

# Simulation II and double-robustness study
for s in 0 0.2 0.5 1 2 3 4 5 6 7 8; do python run.py sim2 --sigma $s; done
python run.py sim2 --sigma 0 --mi
python run.py dr

# Aggregate replications into ../results/{sim1,sim2,dr}.csv
python run.py summarize
```

## Intern Health Study analysis

De-identified Intern Health Study data may be requested from the [Intern Health Study team](https://www.internhealthstudy.org/) (Sen et al., 2010; Fang et al., 2022) subject to a Data and Materials Distribution Agreement. Given the raw data directory `<IHS_DIR>` (containing `IHSdata_survey2021to2024_05192026.csv`, `2023 IHS/Survey/IHSdata_2023_07162024.csv`, and the 2021--2024 daily mood and wearable-sleep files), run from `real_data/`:

```bash
python features.py --raw "<IHS_DIR>" --out data
python predictions.py --train data/ihs_2021_features.csv data/ihs_2022_features.csv \
    data/ihs_2023_features.csv --predict data/ihs_2024_features.csv --out data/predictions_2024.csv
python analysis.py --survey "<IHS_DIR>/IHSdata_survey2021to2024_05192026.csv" \
    --features data/ihs_2024_features.csv --predictions data/predictions_2024.csv --out ../results
```

## Citation

```bibtex
@article{li2026longitudinal,
  title   = {Longitudinal Prediction-Powered Inference},
  author  = {Li, Kexin and Chen, Xingran and Wu, Zhenke},
  journal = {arXiv preprint arXiv:2612.15781},
  year    = {2026}
}
```
