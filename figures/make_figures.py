"""Draw the figures of the paper and supplement from results/*.csv
and print the Simulation I whole-trajectory numbers quoted in the Supplementary Material.

  python figures/make_figures.py            # writes figures/*.pdf
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS, OUT = ROOT / "results", ROOT / "figures"
METRICS = [("width", "95% CI Width"), ("coverage", "Coverage Rate"), ("relative_bias_pct", "Relative Bias (%)")]
ORACLE_DASH = (0, (7, 2, 1.5, 2))
COLORS = {"oracle": "#222222", "mice": "#4DAF4A", "mi": "#999999", "wov": "#CC79A7", "wcc": "#6B4F1A",
          "f": "#E41A1C", "m": "#FF7F00", "f2": "#8073AC", "m2": "#A6761D", "wf": "#40588A", "wm": "#2EA6BF"}
SIM1_STYLE = {
    "Oracle": ("Oracle full-data", dict(color=COLORS["oracle"], linestyle=ORACLE_DASH)),
    "MI (MICE)": ("MI (MICE; PMM)", dict(color=COLORS["mice"], linestyle="--")),
    "MI (correct)": ("MI (correctly specified)", dict(color=COLORS["mi"], linestyle="--")),
    "WOV": ("WOV", dict(color=COLORS["wov"], linestyle="--")),
    "VA-PPI-F": ("VA-PPI-F", dict(color=COLORS["f"], marker="o", linestyle="-")),
    "VA-PPI-M": ("VA-PPI-M", dict(color=COLORS["m"], marker="v", linestyle="-")),
}
SIM1_PARAMS = {"Time": "Time", "x1": r"$X_1$", "x2": r"$X_2$"}
SIM2_PARAMS = {"control_slope": "Control slope", "treatment_effect": "Treatment effect",
               "risk_factor_effect": "Risk-factor effect"}


def width_ticks(values, lower, step=None):
    low, high = lower, float(values.max())
    if step is None:
        span = high - low
        step = next((s for limit, s in ((0.035, 0.005), (0.08, 0.01), (0.2, 0.02), (0.6, 0.05))
                     if span <= limit), 0.1)
    start = np.ceil((low - step * 1e-6) / step) * step
    return [round(float(x), 3) for x in np.arange(start, np.ceil(high / step) * step + step / 2, step)]


def line_grid(data, x, params, styles, constants, grid, xlabel, xticks, output, figsize,
              coverage_min=0.5, bias_limit=6.0, legend_cols=3, width_from_zero=False,
              width_steps=None, legend_bottom=0.115, xlabel_y=0.085):
    """Rows: CI width, coverage, relative bias; columns: parameters.
    `constants` are methods that do not use predictions (horizontal lines)."""
    data = data[data.method.isin(styles) & data.param.isin(params)].copy()
    data["x"] = data[x]
    for method in constants:          # draw the prediction-free methods as constants
        rows = data[data.method == method].sort_values("x").drop_duplicates("param")
        data = pd.concat([data[data.method != method], *[rows.assign(x=v) for v in grid]])
    fig, axes = plt.subplots(len(METRICS), len(params), figsize=figsize, sharex=True, squeeze=False)
    handles = {}
    for i, (metric, ylabel) in enumerate(METRICS):
        for j, (param, title) in enumerate(params.items()):
            ax = axes[i, j]
            ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.35)
            ax.set_title(title, fontsize=15)
            for method, (_, style) in styles.items():
                sub = data[(data.method == method) & (data.param == param)].sort_values("x")
                if len(sub):
                    handles[method] = ax.plot(sub.x, sub[metric], linewidth=1.25, markersize=3.4,
                                              markeredgewidth=1.0, **style)[0]
            if metric == "coverage":
                ax.axhline(0.95, color="#666666", linestyle=":", linewidth=1.0)
                ax.set_ylim(coverage_min, 1.01)
                ax.set_yticks([k / 10 for k in range(int(round(coverage_min * 10)), 11)])
            elif metric == "width":
                values = data.loc[data.param == param, metric]
                oracle = data.loc[(data.param == param) & (data.method == "Oracle"), metric].min()
                ticks = width_ticks(values, 0.0 if width_from_zero else oracle, (width_steps or {}).get(param))
                upper = max(ax.get_ylim()[1], ticks[-1])
                lower = 0.0 if width_from_zero else max(0.0, oracle - 0.04 * max(upper - oracle, 0.0))
                ax.set_ylim(lower, upper)
                ax.set_yticks(ticks)
            else:
                ax.axhline(0.0, color="#666666", linestyle=":", linewidth=1.0)
                ax.set_ylim(-bias_limit, bias_limit)
            if j == 0:
                ax.set_ylabel(ylabel, fontsize=13.75)
            ax.tick_params(axis="y", labelsize=12.5)
            if i == len(METRICS) - 1:
                ax.set_xticks(xticks)
                ax.set_xticklabels([f"{t:g}" for t in xticks])
                ax.tick_params(axis="x", labelsize=10)
    fig.supxlabel(xlabel, y=xlabel_y, fontsize=15)
    shown = [m for m in styles if m in handles]
    fig.legend([handles[m] for m in shown], [styles[m][0] for m in shown], loc="lower center",
               ncol=legend_cols, frameon=True, bbox_to_anchor=(0.5, 0.005), fontsize=11.25)
    fig.tight_layout(rect=(0.02, legend_bottom, 1, 0.99), h_pad=2.0, w_pad=1.2)
    fig.savefig(OUT / output, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / output)


def simulation_1():
    s1 = pd.read_csv(RESULTS / "sim1.csv")
    s1_5000 = s1[s1.n == 5000]
    sigmas = [0, 0.2, 0.5, 1, 2, 3, 4, 5]
    constants = ["Oracle", "MI (MICE)", "MI (correct)", "WOV"]
    noise = s1_5000[s1_5000["lambda"].isna() | (s1_5000["lambda"] == 0)]
    line_grid(noise, "sigma", SIM1_PARAMS, SIM1_STYLE, constants, sigmas,
              r"Prediction noise $\sigma_{\mathrm{pred}}$", range(6), "sim1_prediction_noise.pdf", (12.48, 10.2))
    lambdas = [0, 0.1, 0.2, 0.5, 1, 1.5, 2, 3, 4, 5]
    bias = s1_5000[s1_5000["sigma"].isna() | (s1_5000["sigma"] == 0.5)]
    line_grid(bias, "lambda", SIM1_PARAMS, SIM1_STYLE, constants, lambdas,
              r"Prediction bias $\lambda$", range(6), "sim1_prediction_bias.pdf", (12.48, 10.2))

    data = s1[s1["sigma"].isna() | (s1["sigma"].isin([0.5, 2.0]) & (s1["lambda"] == 0))].copy()
    styles = {m: SIM1_STYLE[m] for m in constants}
    for method, key, marker in (("VA-PPI-F", "f", "o"), ("VA-PPI-M", "m", "v")):
        for sigma, suffix in ((0.5, ""), (2.0, "2")):
            name = f"{method} ({sigma:g})"
            data.loc[(data.method == method) & (data.sigma == sigma), "method"] = name
            styles[name] = (rf"{method} ($\sigma_{{\mathrm{{pred}}}}={sigma:g}$)",
                            dict(color=COLORS[key + suffix], marker=marker, linestyle="-"))
    line_grid(data, "n", SIM1_PARAMS, styles, [], None, "Sample size n", range(0, 5001, 1000),
              "sim1_n_sensitivity.pdf", (12.48, 11.0), coverage_min=0.4, bias_limit=12.0, legend_cols=4,
              width_from_zero=True, width_steps={"Time": 0.1, "x1": 0.05, "x2": 0.05})


def simulation_2():
    data = pd.read_csv(RESULTS / "sim2.csv")
    sigmas = [0, 0.2, 0.5, 1, 2, 3, 4, 5, 6, 7, 8]
    data = data[data.sigma.isin(sigmas) | data.sigma.isna()]
    solid = lambda color, marker: dict(color=color, marker=marker, linestyle="-", zorder=3)
    styles = {
        "Oracle": ("Oracle full-data", dict(color=COLORS["oracle"], linestyle=ORACLE_DASH, zorder=2)),
        "MI (MICE)": ("MI (MICE; PMM)", dict(color=COLORS["mice"], linestyle="--", zorder=2)),
        "MI (correct)": ("MI (correctly specified)", dict(color=COLORS["mi"], linestyle="--", zorder=2)),
        "WCC": ("WOV (whole trajectory; WCC)", dict(color=COLORS["wcc"], linestyle="--", zorder=2)),
        "VA-PPI-F (whole trajectory)": ("VA-PPI-F (whole trajectory)", solid(COLORS["wf"], "o")),
        "VA-PPI-M (whole trajectory)": ("VA-PPI-M (whole trajectory)", solid(COLORS["wm"], "v")),
        "WOV (pairwise)": ("WOV (pairwise)", dict(color=COLORS["wov"], linestyle="--", zorder=2)),
        "VA-PPI-F (pairwise)": ("VA-PPI-F (pairwise)", solid(COLORS["f"], "o")),
        "VA-PPI-M (pairwise)": ("VA-PPI-M (pairwise)", solid(COLORS["m"], "v")),
    }
    constants = ["Oracle", "WCC", "WOV (pairwise)", "MI (MICE)", "MI (correct)"]
    bias_limit = max(2.0, float(np.ceil(1.05 * data.relative_bias_pct.abs().max())))
    coverage_min = min(0.5, float(np.floor(10 * data.coverage.min()) / 10))
    line_grid(data, "sigma", SIM2_PARAMS, styles, constants, sigmas, r"Prediction noise $\sigma_{\mathrm{pred}}$",
              range(9), "sim2_pairwise_slopes.pdf", (13, 10), coverage_min=coverage_min,
              bias_limit=bias_limit, width_steps={"control_slope": 0.02}, legend_bottom=0.17, xlabel_y=0.145)


def dr_heatmaps():
    """Supplementary DR figures: one heatmap block per metric, parameter and estimator;
    rows are (q, prediction) settings, columns correct / wrong observation model.
    A dagger marks settings outside the guarantees of the double-robustness theorem."""
    data = pd.read_csv(RESULTS / "dr.csv", keep_default_na=False, na_values=[""])
    params = {"Intercept": "Intercept", "Time": "Time", "x1": r"$X_1$", "x2": r"$X_2$"}
    estimators = ["WOV", "VA-PPI-F", "VA-PPI-M"]
    cmaps = {"width": ("YlGnBu", ".3f"), "coverage": ("RdYlGn", ".3f"), "relative_bias_pct": ("RdBu_r", ".1f")}

    def protected(row):
        if row.obs_model == "correct":
            return True
        if row.mechanism == "X-only":
            return row.method == "WOV" or row.prediction == "calibrated"
        return row.q == "correct" and (row.method == "WOV" or row.prediction == "calibrated")

    for mechanism, output, height in (("X-only", "dr_x_only_simulation.pdf", 14.0),
                                      ("X+Y", "dr_x_y_simulation.pdf", 24.0)):
        sub = data[data.mechanism == mechanism].copy()
        sub["dagger"] = ~sub.apply(protected, axis=1)
        if mechanism == "X+Y":
            row_settings = [("correct", "calibrated"), ("omitted", "calibrated"),
                            ("correct", "uncalibrated"), ("omitted", "uncalibrated")]
            labels = ["q correct\ncalibrated", "q=0\ncalibrated", "q correct\nuncalibrated", "q=0\nuncalibrated"]
        else:
            row_settings = [("omitted", "calibrated"), ("omitted", "uncalibrated")]
            labels = ["calibrated", "uncalibrated"]
        width_max = float(sub.width.max())
        bias_abs = min(10.0, max(1.0, float(sub.relative_bias_pct.abs().max())))
        fig = plt.figure(figsize=(12.0, height))
        x_only = mechanism == "X-only"
        outer = fig.add_gridspec(3, 4, left=0.045, right=0.965, top=0.965, bottom=0.045 if x_only else 0.035,
                                 wspace=0.11, hspace=0.22 if x_only else 0.12)
        top_axes = {p: [] for p in params}
        for i, (metric, ylabel) in enumerate(METRICS):
            cmap, fmt = cmaps[metric]
            metric_axes = []
            for j, param in enumerate(params):
                inner = outer[i, j].subgridspec(3, 1, wspace=0.035, hspace=0.25 if x_only else 0.11)
                for k, method in enumerate(estimators):
                    ax = fig.add_subplot(inner[k, 0])
                    metric_axes.append(ax)
                    if i == 0:
                        top_axes[param].append(ax)
                    cell = sub[(sub.method == method) & (sub.param == param)].set_index(["q", "prediction", "obs_model"])
                    values = np.array([[cell.loc[(q, pr, om), metric] for om in ("correct", "wrong")] for q, pr in row_settings])
                    dagger = np.array([[cell.loc[(q, pr, om), "dagger"] for om in ("correct", "wrong")] for q, pr in row_settings])
                    if metric == "coverage":
                        shown, limits, threshold = values, (0.0, 1.0), None
                    elif metric == "width":
                        shown, limits, threshold = values, (0.0, width_max), 0.72 * width_max
                    else:
                        shown, limits, threshold = np.clip(values, -bias_abs, bias_abs), (-bias_abs, bias_abs), 0.67 * bias_abs
                    image = ax.imshow(shown, cmap=cmap, vmin=limits[0], vmax=limits[1])
                    ax.set_title(method, fontsize=10.25, pad=2)
                    for r in range(values.shape[0]):
                        for c in range(2):
                            text = format(values[r, c], fmt)
                            if float(text) == 0.0:
                                text = format(0.0, fmt)
                            text += r"$^{\dagger}$" if dagger[r, c] else ""
                            white = threshold is not None and abs(shown[r, c]) >= threshold
                            ax.text(c, r, text, ha="center", va="center", fontsize=9.0,
                                    color="white" if white else "black")
                    ax.set_xticks([0, 1])
                    ax.set_xticklabels(["Correct", "Wrong"] if k == 2 else [], fontsize=8.125)
                    ax.set_yticks(range(len(labels)))
                    ax.set_yticklabels(labels, fontsize=7.875)
                    if k == 2:
                        ax.set_xlabel("Observation probabilities", fontsize=8.75)
                    ax.tick_params(length=0)
                    for spine in ax.spines.values():
                        spine.set_visible(False)
            box = Bbox.union([ax.get_position() for ax in metric_axes])
            fig.text(0.025, 0.5 * (box.y0 + box.y1), ylabel, rotation=90, ha="center", va="center", fontsize=16.25)
            extend = "both" if metric == "relative_bias_pct" and sub[metric].abs().max() > bias_abs else "neither"
            bar = fig.colorbar(image, cax=fig.add_axes([0.968, box.y0, 0.008, box.height]), extend=extend)
            if metric == "coverage":
                bar.set_ticks(np.arange(0.0, 1.01, 0.1))
            bar.ax.tick_params(labelsize=10)
        for param, label in params.items():
            box = Bbox.union([ax.get_position() for ax in top_axes[param]])
            fig.text(0.5 * (box.x0 + box.x1), box.y1 + 0.025, label, ha="center", va="bottom", fontsize=17.5)
        fig.savefig(OUT / output, bbox_inches="tight")
        plt.close(fig)
        print("wrote", OUT / output)


def whole_trajectory_numbers():
    """Numbers quoted in the Supplementary Material (whole-trajectory estimators, Simulation I)."""
    data = pd.read_csv(RESULTS / "sim1.csv")
    data = data[data.n == 5000]
    noise_grid = data["lambda"] == 0
    bias_grid = data["sigma"] == 0.5
    common = noise_grid & bias_grid
    for ref in ("F", "M"):
        sub = data.method.str.startswith(f"VA-PPI-{ref} (whole trajectory")
        print(f"VA-PPI-{ref} (whole trajectory): max |relative bias| = "
              f"{data.loc[sub, 'relative_bias_pct'].abs().max():.2f}%")
        for name, grid in (("noise grid", noise_grid), ("bias grid", bias_grid), ("sigma=0.5, lambda=0", common)):
            cov = data.loc[sub & grid, "coverage"]
            print(f"  coverage on {name}: {100 * cov.min():.1f}-{100 * cov.max():.1f}%")
        ratio = data.loc[sub & common, "var_ratio"]
        print(f"  mean analytic / MC variance at sigma=0.5, lambda=0: {100 * ratio.min():.1f}-{100 * ratio.max():.1f}%")


def real_data_figures():
    """Main-text figure (subgroup post-internship-start shifts) and the Supplementary
    coefficient figure, from results/real_data_*.csv."""
    from matplotlib.lines import Line2D
    styles = {"MI (MICE)": ("MI (MICE; PMM)", COLORS["mice"], "D"),
              "WCC": ("WCC (whole trajectory WOV)", COLORS["wcc"], "s"),
              "VA-PPI-F (whole trajectory)": ("VA-PPI-F (whole trajectory)", COLORS["wf"], "o"),
              "VA-PPI-M (whole trajectory)": ("VA-PPI-M (whole trajectory)", COLORS["wm"], "v"),
              "WOV (single visit)": ("WOV (single visit)", COLORS["wov"], "s"),
              "VA-PPI-F (single visit)": ("VA-PPI-F (single visit)", COLORS["f"], "o"),
              "VA-PPI-M (single visit)": ("VA-PPI-M (single visit)", COLORS["m"], "v")}
    terms = {"post_intern": "Post-internship-start indicator", "post_intern_time": "Quarter index",
             "depr0_Yes": "History of depression (yes vs no)", "Neu0": "Neuroticism score", "age": "Age",
             "sex_2.0": "Sex (female vs male)", "ethnicity_asian": "Ethnicity (Asian vs White)",
             "ethnicity_other": "Ethnicity (other vs White)",
             "Surgical_Final_1": "Specialty (surgical vs nonsurgical)",
             "post_intern_x_sex_2.0": r"Post-internship-start $\times$ female",
             "post_intern_x_Surgical_Final_1": r"Post-internship-start $\times$ surgical specialty"}
    groups = ["Male, non-surgical", "Female, non-surgical", "Male, surgical", "Female, surgical"]
    for file, column, rows, output in (
            ("real_data_estimates.csv", "term", terms, "real_data_coefficient.pdf"),
            ("real_data_subgroups.csv", "subgroup", {g: g.replace("non-surgical", "nonsurgical") for g in groups},
             "real_data_indicator_component.pdf")):
        frame = pd.read_csv(RESULTS / file)
        frame = frame[frame[column].isin(rows)]
        is_coef = column == "term"
        fig, ax = plt.subplots(figsize=(14.8, 13 if is_coef else 6.5))
        pos = np.arange(len(rows))[::-1] * 1.4
        handles = {}
        for (method, (label, color, marker)), offset in zip(styles.items(), [.49, .30, .15, 0, -.19, -.34, -.49]):
            data = frame[frame.method == method].set_index(column).loc[list(rows)]
            ax.errorbar(data.estimate, pos + offset, fmt=marker, color=color, markersize=4.7, capsize=2.4,
                        elinewidth=1.25, xerr=np.vstack([data.estimate - data.ci_lower, data.ci_upper - data.estimate]))
            handles[method] = Line2D([], [], color=color, marker=marker, markersize=4.7, label=label)
        ax.set_yticks(pos, list(rows.values()), fontsize=15)
        lo, hi = min(0, frame.ci_lower.min()), max(0, frame.ci_upper.max())
        ax.set_xlim(lo - 0.035 * (hi - lo), hi + 0.035 * (hi - lo))
        ax.axvline(0, color=".5", ls="--", lw=.8)
        ax.grid(axis="x", alpha=.25)
        ax.tick_params(axis="x", labelsize=15)
        ax.set_xlabel("Estimate (95% analytic CI)", fontsize=16)
        blank = [Line2D([], [], visible=False, label=" "), Line2D([], [], visible=False, label="  ")]
        legend = [handles["MI (MICE)"], *blank, *[handles[m] for m in list(styles)[1:]]]
        ax.legend(handles=legend, loc="upper center", bbox_to_anchor=(.5, -.07 if is_coef else -.14),
                  ncol=3, frameon=False, fontsize=12, columnspacing=1.5)
        fig.subplots_adjust(left=.42 if is_coef else .25, right=.97, top=.98, bottom=.19 if is_coef else .32)
        fig.savefig(OUT / output, bbox_inches="tight", pad_inches=.15)
        plt.close(fig)
        print("wrote", OUT / output)


if __name__ == "__main__":
    simulation_1()
    simulation_2()
    dr_heatmaps()
    real_data_figures()
    whole_trajectory_numbers()
