"""Generate analysis tables, report, and figures from completed runs."""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except Exception:  # pragma: no cover - optional plotting dependency
    plt = None
    HAS_MPL = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from dbdr.aggregate import collect_results
from dbdr.data import build_splits
from dbdr.metrics import persistence_metrics
from dbdr.train import load_config

METHODS = ["proposed_beta0", "proposed_beta05"]
ADAPTIVE_METHODS = ["proposed_beta0", "proposed_beta05"]
COLORS = {
    "proposed_beta0": "tab:blue", "proposed_beta05": "tab:green",
}
LOSS_SUBSET_TERMS = {
    "all": ["nll", "mae", "spectral"],
    "nll_mae": ["nll", "mae"],
    "nll_spectral": ["nll", "spectral"],
    "mae_spectral": ["mae", "spectral"],
}


def md_table(df: pd.DataFrame, floatfmt=".4f") -> str:
    d = df.copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].map(lambda x: f"{x:{floatfmt}}")
    cols = list(d.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |",
             "| " + " | ".join("---" for _ in cols) + " |"]
    for _, row in d.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join(lines)


def format_ci(mean, lo, hi, fmt=".4f") -> str:
    if not (np.isfinite(mean) and np.isfinite(lo) and np.isfinite(hi)):
        return "nan"
    return f"{mean:{fmt}} [{lo:{fmt}}, {hi:{fmt}}]"


def active_terms_for_run(run_dir: str) -> list[str]:
    cfg_path = os.path.join(run_dir, "config.json")
    if not os.path.exists(cfg_path):
        return ["nll", "mae"]
    with open(cfg_path) as f:
        cfg = json.load(f)
    terms = cfg.get("active_terms")
    if terms:
        return list(terms)
    return list(LOSS_SUBSET_TERMS.get(cfg.get("loss_subset", "all"), ["nll", "mae"]))


def plot_main_bars(summary: pd.DataFrame, out_dir: str):
    if not HAS_MPL:
        return
    main = summary[summary["experiment"] == "main"]
    if len(main) == 0:
        return
    modes = sorted(main["input_mode"].dropna().unique())
    for metric in ("crps", "nse", "kge"):
        fig, axes = plt.subplots(
            1, len(modes), figsize=(6.5 * len(modes), 4), sharey=False, squeeze=False
        )
        catchments = sorted(main["catchment"].dropna().unique())
        x = np.arange(len(METHODS))
        width = 0.8 / max(len(catchments), 1)
        for ax, mode in zip(axes[0], modes):
            sub = main[main["input_mode"] == mode]
            for j, cat in enumerate(catchments):
                vals, errs = [], []
                for m in METHODS:
                    row = sub[(sub["catchment"] == cat) & (sub["method"] == m)]
                    if len(row):
                        vals.append(row[f"{metric}_mean"].iloc[0])
                        errs.append(row[f"{metric}_std"].iloc[0])
                    else:
                        vals.append(np.nan)
                        errs.append(0.0)
                ax.bar(x + j * width - 0.4 + width / 2, vals, width,
                       yerr=errs, label=cat, capsize=2, alpha=0.85)
            ax.set_xticks(x)
            ax.set_xticklabels(METHODS, rotation=25, ha="right")
            ax.set_title(mode)
            ax.set_ylabel(metric)
            ax.grid(axis="y", alpha=0.3)
            ax.legend(fontsize=8)
        fig.suptitle(f"Main comparison: {metric.upper()} (mean +/- std over seeds)")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"main_{metric}.png"), dpi=140)
        plt.close(fig)


def plot_loss_evolution(results_dir: str, summary: pd.DataFrame, out_dir: str):
    if not HAS_MPL:
        return
    main = summary[summary["experiment"] == "main"]
    if len(main) == 0:
        return
    combos = sorted(set(zip(main["catchment"], main["input_mode"])))
    for catchment, mode in combos:
        terms = None
        for method in METHODS:
            d = os.path.join(
                results_dir, f"main_{catchment}_{mode}_{method}_seed0"
            )
            if os.path.exists(os.path.join(d, "windows.npz")):
                terms = active_terms_for_run(d)
                break
        if not terms:
            continue
        ncols = len(terms)
        fig, axes = plt.subplots(
            2, ncols, figsize=(7 * ncols, 6), sharex=False, squeeze=False
        )
        for col, term in enumerate(terms):
            ax_loss = axes[0, col]
            ax_scale = axes[1, col]
            for method in METHODS:
                curves_loss, curves_scale, steps_list = [], [], []
                for seed in range(5):
                    d = os.path.join(
                        results_dir,
                        f"main_{catchment}_{mode}_{method}_seed{seed}",
                    )
                    wpath = os.path.join(d, "windows.npz")
                    if not os.path.exists(wpath):
                        continue
                    run_terms = active_terms_for_run(d)
                    if term not in run_terms:
                        continue
                    term_idx = run_terms.index(term)
                    w = np.load(wpath)
                    wm = w["window_means"]
                    sc = w["scales"]
                    st = w["steps"]
                    if term_idx >= wm.shape[1] or len(wm) == 0:
                        continue
                    curves_loss.append(wm[:, term_idx])
                    curves_scale.append(sc[:, term_idx])
                    steps_list.append(st)
                if not curves_loss:
                    continue
                min_len = min(len(c) for c in curves_loss)
                cl = np.stack([c[:min_len] for c in curves_loss])
                cs = np.stack([c[:min_len] for c in curves_scale])
                x = np.mean([s[:min_len] for s in steps_list], axis=0)
                ax_loss.plot(x, cl.mean(axis=0), label=method, color=COLORS[method])
                ax_loss.fill_between(x, cl.mean(0) - cl.std(0), cl.mean(0) + cl.std(0),
                                     alpha=0.15, color=COLORS[method])
                ax_scale.plot(x, cs.mean(axis=0), label=method, color=COLORS[method])
                ax_scale.fill_between(x, cs.mean(0) - cs.std(0), cs.mean(0) + cs.std(0),
                                      alpha=0.15, color=COLORS[method])
            ax_loss.set_title(f"{term} window loss")
            ax_loss.set_ylabel("loss")
            ax_scale.set_title(f"{term} scale s_i")
            ax_scale.set_ylabel("s_i")
            ax_scale.set_xlabel("step")
            ax_loss.grid(alpha=0.3)
            ax_scale.grid(alpha=0.3)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        if handles:
            axes[0, 0].legend(fontsize=7)
        fig.suptitle(f"Loss/scale evolution: {catchment} / {mode}")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"evolution_{catchment}_{mode}.png"), dpi=140)
        plt.close(fig)


def build_balance_summary(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    main = runs[runs["experiment"] == "main"]
    for _, r in main.iterrows():
        d = r["output_dir"]
        wpath = os.path.join(d, "windows.npz")
        if not os.path.exists(wpath):
            continue
        w = np.load(wpath)
        wm = w["window_means"]
        sc = w["scales"]
        if len(wm) < 2:
            continue
        prev, cur = wm[:-1], wm[1:]
        rel = (prev - cur) / (np.abs(prev) + 1e-8)
        rows.append({
            "catchment": r["catchment"],
            "input_mode": r["input_mode"],
            "method": r["method"],
            "seed": r["seed"],
            "n_windows": len(wm),
            "median_descent_spread": float(np.median(np.std(rel, axis=1))),
            "final_scale_deviation": float(np.mean(np.abs(sc[-1] - 1.0))),
        })
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    out = (
        df.groupby(["catchment", "input_mode", "method"])[
            ["n_windows", "median_descent_spread", "final_scale_deviation"]
        ]
        .median()
        .reset_index()
    )
    return out


def build_wrong_direction(runs: pd.DataFrame):
    """Count window-level wrong-direction weight updates on negative NLL.

    A negative NLL transition is called wrong-direction when the scale moves
    the wrong way around the neutral value 1: improving NLL (cur < prev < 0)
    receives s_NLL > 1, or worsening NLL (prev < cur < 0) receives s_NLL < 1.
    """
    run_rows = []
    main = runs[runs["experiment"] == "main"]
    tol = 1e-9
    for _, r in main.iterrows():
        if r["method"] not in ADAPTIVE_METHODS:
            continue
        d = r["output_dir"]
        wpath = os.path.join(d, "windows.npz")
        if not os.path.exists(wpath):
            continue
        terms = active_terms_for_run(d)
        if "nll" not in terms:
            continue
        nll_idx = terms.index("nll")
        w = np.load(wpath)
        wm = w["window_means"]
        sc = w["scales"]
        if len(wm) < 2 or nll_idx >= wm.shape[1]:
            continue
        prev = wm[:-1, nll_idx]
        cur = wm[1:, nll_idx]
        s_after = sc[1:, nll_idx]
        neg = (prev < 0.0) & (cur < 0.0) & (np.abs(cur - prev) > tol)
        improving = neg & (cur < prev)
        worsening = neg & (cur > prev)
        up = s_after > 1.0 + tol
        down = s_after < 1.0 - tol
        wrong = (improving & up) | (worsening & down)
        run_rows.append({
            "catchment": r["catchment"],
            "input_mode": r["input_mode"],
            "method": r["method"],
            "seed": r["seed"],
            "n_negative_transitions": int(neg.sum()),
            "n_improving_negative": int(improving.sum()),
            "improving_downweighted": int((improving & down).sum()),
            "improving_upweighted_wrong": int((improving & up).sum()),
            "n_worsening_negative": int(worsening.sum()),
            "worsening_upweighted": int((worsening & up).sum()),
            "worsening_downweighted_wrong": int((worsening & down).sum()),
            "wrong_direction_count": int(wrong.sum()),
        })
    run_df = pd.DataFrame(run_rows)
    if len(run_df) == 0:
        return run_df, pd.DataFrame()

    def _agg(df):
        neg = int(df["n_negative_transitions"].sum())
        imp = int(df["n_improving_negative"].sum())
        imp_down = int(df["improving_downweighted"].sum())
        wrong = int(df["wrong_direction_count"].sum())
        return pd.Series({
            "n_negative_transitions": neg,
            "n_improving_negative": imp,
            "improving_downweighted": imp_down,
            "improving_downweighted_fraction": imp_down / max(imp, 1),
            "wrong_direction_count": wrong,
            "wrong_direction_fraction": wrong / max(neg, 1),
        })

    by_catchment_rows = []
    for (cat, mode, method), g in run_df.groupby(["catchment", "input_mode", "method"]):
        row = {"catchment": cat, "input_mode": mode, "method": method}
        row.update(_agg(g).to_dict())
        by_catchment_rows.append(row)
    by_catchment = pd.DataFrame(by_catchment_rows)
    overall_rows = []
    for (mode, method), g in run_df.groupby(["input_mode", "method"]):
        a = _agg(g)
        row = {"catchment": "ALL", "input_mode": mode, "method": method}
        row.update(a.to_dict())
        overall_rows.append(row)
    pooled = pd.concat(
        [by_catchment, pd.DataFrame(overall_rows)], ignore_index=True, sort=False
    )
    return run_df, pooled


def build_persistence_table(config_path: str, results_dir: str) -> pd.DataFrame:
    cfg = load_config(config_path)
    data_dir = cfg.get("data_dir")
    catchments = cfg.get("catchments", [])
    modes = cfg.get("input_modes", ["past_runoff"])
    rows = []
    if not data_dir or not os.path.exists(os.path.join(data_dir, f"{catchments[0]}_tsdaily.csv")):
        return pd.DataFrame()
    for catchment in catchments:
        for mode in modes:
            if mode != "past_runoff":
                rows.append({
                    "catchment": catchment, "input_mode": mode,
                    "n_windows": 0, "nse": np.nan, "kge": np.nan,
                    "high_flow_bias": np.nan,
                    "note": "persistence needs past runoff context",
                })
                continue
            splits, stats = build_splits(
                data_dir=data_dir,
                catchment=catchment,
                input_mode=mode,
                c=float(cfg.get("c", 0.01)),
                seq_len=int(cfg.get("seq_len", 365)),
                horizon=int(cfg.get("horizon", 1)),
                train_end=cfg.get("train_end", "2007-12-31"),
                val_end=cfg.get("val_end", "2009-12-31"),
                test_end=cfg.get("test_end", "2012-12-31"),
            )
            ds = splits["test"]
            z_today = ds.context[:, -1, -1].astype(np.float64)
            q_today = np.clip(
                np.exp(z_today * stats["sigma_z"] + stats["mu_z"]) - stats["c"],
                0.0, None,
            )
            m = persistence_metrics(q_today, ds.target_q)
            rows.append({
                "catchment": catchment, "input_mode": mode,
                "n_windows": len(ds), "nse": m["nse"], "kge": m["kge"],
                "high_flow_bias": m["high_flow_bias"],
                "note": "deterministic; CRPS/coverage N/A",
            })
    return pd.DataFrame(rows)


def build_paired_by_catchment(paired: pd.DataFrame) -> pd.DataFrame:
    pm = paired[paired["experiment"] == "main"].copy()
    rows = []
    for _, r in pm.iterrows():
        for metric in ("nse", "kge", "crps"):
            mean = r.get(f"{metric}_diff_mean", np.nan)
            lo = r.get(f"{metric}_diff_ci95_low", np.nan)
            hi = r.get(f"{metric}_diff_ci95_high", np.nan)
            rows.append({
                "catchment": r["catchment"],
                "input_mode": r["input_mode"],
                "method": r["method"],
                "metric": metric,
                "diff_mean": mean,
                "ci95_low": lo,
                "ci95_high": hi,
                "n_pairs": r.get("n_pairs"),
                "formatted": format_ci(mean, lo, hi),
            })
    return pd.DataFrame(rows)


def stress_regime_label(setting: str, pos: float, neg: float) -> str:
    if setting == "positive":
        if pos >= 0.95:
            return "positive"
        return f"mostly positive ({pos:.0%})"
    if setting == "negative":
        if neg >= 0.95:
            return "negative"
        return f"mostly negative ({neg:.0%})"
    if setting == "zero":
        if pos >= 0.2 and neg >= 0.2:
            return "mixed / crossing zero"
        return "mostly negative" if neg > pos else "mostly positive"
    return setting


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--out-dir", default="results/aggregate")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args(argv)
    results_dir = args.results_dir
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    summary = pd.read_csv(os.path.join(out_dir, "summary.csv"))
    paired = pd.read_csv(os.path.join(out_dir, "paired_differences.csv"))
    per_lead = pd.read_csv(os.path.join(out_dir, "per_lead_summary.csv"))
    runs = collect_results(results_dir)
    if len(runs) and len(summary) and "catchment" in summary.columns:
        runs = runs[runs["catchment"].isin(summary["catchment"].dropna().unique())]

    main = summary[summary["experiment"] == "main"].copy()
    metric_cols = ["nse_mean", "kge_mean", "crps_mean",
                   "coverage90_mean", "high_flow_bias_mean"]
    main_median = (
        main.groupby(["input_mode", "method"])[metric_cols].median().reset_index()
    ) if len(main) else pd.DataFrame()
    main_median.to_csv(os.path.join(out_dir, "main_median.csv"), index=False)

    pm = paired[paired["experiment"] == "main"].copy()
    paired_mean_cols = [c for c in pm.columns if c.endswith("_diff_mean")]
    paired_median_path = os.path.join(out_dir, "main_paired_median.csv")
    if len(pm):
        pm_median = pm.groupby(["input_mode", "method"])[paired_mean_cols].median().reset_index()
        pm_median.to_csv(paired_median_path, index=False)
    else:
        pm_median = pd.DataFrame()
        if os.path.exists(paired_median_path):
            os.remove(paired_median_path)

    paired_by_catchment = build_paired_by_catchment(paired)
    paired_by_catchment.to_csv(
        os.path.join(out_dir, "main_paired_by_catchment.csv"), index=False
    )

    plot_main_bars(summary, fig_dir)
    plot_loss_evolution(results_dir, summary, fig_dir)

    balance_df = build_balance_summary(runs)
    if len(balance_df):
        balance_df.to_csv(os.path.join(out_dir, "balance_summary.csv"), index=False)

    gradient_summary = pd.DataFrame()
    gradient_path = os.path.join(out_dir, "gradient_conflict.csv")
    gradient_summary_path = os.path.join(out_dir, "gradient_conflict_summary.csv")
    if os.path.exists(gradient_path):
        gradient_df = pd.read_csv(gradient_path)
        if len(gradient_df) and "method" in gradient_df.columns:
            gradient_df = gradient_df[gradient_df["method"].isin(METHODS)]
        if len(gradient_df):
            gradient_summary = (
                gradient_df.groupby(["catchment", "input_mode", "method", "active_term"])
                ["cosine"]
                .agg(["mean", "min", "max", "count"])
                .reset_index()
                .rename(columns={
                    "mean": "mean_cosine", "min": "min_cosine",
                    "max": "max_cosine", "count": "n_runs",
                })
            )
            gradient_summary.to_csv(gradient_summary_path, index=False)
        elif os.path.exists(gradient_summary_path):
            os.remove(gradient_summary_path)

    wrong_runs, wrong_summary = build_wrong_direction(runs)
    if len(wrong_runs):
        wrong_runs.to_csv(os.path.join(out_dir, "wrong_direction_by_run.csv"), index=False)
        wrong_summary.to_csv(os.path.join(out_dir, "wrong_direction_summary.csv"), index=False)

    persistence = build_persistence_table(args.config, results_dir)
    if len(persistence):
        persistence.to_csv(os.path.join(out_dir, "persistence_baseline.csv"), index=False)

    # climatology vs model per catchment/mode
    clim = summary[summary["experiment"] == "climatology"]
    clim_rows = []
    for (mode, cat), g in clim.groupby(["input_mode", "catchment"]):
        m = g.iloc[0]
        sub = main[(main["input_mode"] == mode) & (main["catchment"] == cat)]
        prop0 = sub[sub["method"] == "proposed_beta0"].iloc[0] if len(sub[sub["method"] == "proposed_beta0"]) else None
        prop = sub[sub["method"] == "proposed_beta05"].iloc[0] if len(sub[sub["method"] == "proposed_beta05"]) else None
        row = {
            "input_mode": mode, "catchment": cat,
            "clim_nse": m["nse_mean"], "clim_crps": m["crps_mean"],
        }
        if prop0 is not None:
            row["prop00_nse"] = prop0["nse_mean"]
            row["prop00_crps"] = prop0["crps_mean"]
        if prop is not None:
            row["prop05_nse"] = prop["nse_mean"]
            row["prop05_crps"] = prop["crps_mean"]
        clim_rows.append(row)
    clim_df = pd.DataFrame(clim_rows)
    if len(clim_df):
        clim_df.to_csv(os.path.join(out_dir, "climatology_vs_models.csv"), index=False)

    # stress summary table with realized sign fractions and honest labels
    stress_path = os.path.join(results_dir, "stress", "summary.json")
    stress_lines = []
    if os.path.exists(stress_path):
        st = json.load(open(stress_path))
        for key in sorted(st):
            entry = st[key]
            for setting in ["positive", "zero", "negative"]:
                for method in ["proposed_beta0", "proposed_beta05"]:
                    runs = entry.get("runs", {}).get(setting, {}).get(method, [])
                    if not runs:
                        continue
                    pos = float(np.mean([r["realized_sign_fractions"]["positive"] for r in runs]))
                    neg = float(np.mean([r["realized_sign_fractions"]["negative"] for r in runs]))
                    zero = float(np.mean([r["realized_sign_fractions"].get("zero", 0.0) for r in runs]))
                    crps = float(np.nanmean([
                        r.get("metrics_test", {}).get("crps", np.nan) for r in runs
                    ]))
                    stress_lines.append({
                        "catchment_mode": key,
                        "stress_setting": setting,
                        "realized_regime": stress_regime_label(setting, pos, neg),
                        "method": method,
                        "pos_frac": pos, "neg_frac": neg, "zero_frac": zero,
                        "test_crps": crps,
                    })
        stress_df = pd.DataFrame(stress_lines)
        stress_df.to_csv(os.path.join(out_dir, "stress_sign_fractions.csv"), index=False)
    else:
        stress_df = pd.DataFrame()

    # Format paired-difference table per catchment for the report.
    paired_report_rows = []
    if len(paired_by_catchment):
        for _, r in paired_by_catchment[paired_by_catchment["metric"].isin(["nse", "crps"])].iterrows():
            paired_report_rows.append({
                "catchment": r["catchment"],
                "input_mode": r["input_mode"],
                "method": r["method"],
                "metric": r["metric"],
                "difference [95% CI over seeds]": r["formatted"],
            })
    paired_report = pd.DataFrame(paired_report_rows)

    wrong_report = pd.DataFrame()
    if len(wrong_summary):
        w = wrong_summary[wrong_summary["method"].isin(ADAPTIVE_METHODS)].copy()
        wrong_report = w[[
            "catchment", "method", "n_negative_transitions",
            "n_improving_negative", "improving_downweighted_fraction",
            "wrong_direction_count", "wrong_direction_fraction",
        ]].rename(columns={
            "n_negative_transitions": "negative_transitions",
            "n_improving_negative": "improving_negative",
            "improving_downweighted_fraction": "improving_downweighted_frac",
            "wrong_direction_count": "wrong_direction",
            "wrong_direction_fraction": "wrong_direction_frac",
        })
        for c in ("negative_transitions", "improving_negative", "wrong_direction"):
            wrong_report[c] = wrong_report[c].astype(int)

    report = []
    report.append("# Results report\n")
    report.append(f"Generated from `{results_dir}/` by `scripts/analyze_results.py`.\n")
    report.append("## Main comparison (median across catchments, mean over seeds)\n")
    report.append(md_table(main_median))
    if len(paired_report):
        report.append("\n## Paired differences, per catchment "
                      "(mean [95% bootstrap CI over seeds])\n")
        report.append(md_table(paired_report))
    report.append("\n## Persistence baseline (tomorrow equals today)\n")
    report.append("Persistence is deterministic, so CRPS and coverage are not defined.\n")
    if len(persistence):
        report.append(md_table(persistence))
    else:
        report.append("Persistence baseline unavailable (data files not found).\n")
    report.append("\n## Climatology vs proposed beta=0 / beta=1/2\n")
    if len(clim_df):
        report.append(md_table(clim_df))
    else:
        report.append("No climatology rows available.\n")
    report.append("\n## Wrong-direction weight updates on negative NLL windows\n")
    report.append(
        "Counts are over consecutive calibration-window transitions where both "
        "window NLL means are negative. For an improving negative NLL "
        "(`cur < prev < 0`), downweighting (`s_NLL < 1`) is the proposed-rule "
        "direction and upweighting (`s_NLL > 1`) is wrong; for a worsening "
        "negative NLL the directions are reversed.\n"
    )
    if len(wrong_report):
        report.append(md_table(wrong_report))
    else:
        report.append("No adaptive main runs found.\n")
    report.append("\n## Gradient conflict vs NLL\n")
    if len(gradient_summary):
        report.append(
            "Cosine similarity between parameter gradients of NLL and the "
            "other active loss term on unweighted training batches; negative "
            "means the two terms pull in opposing directions.\n"
        )
        report.append(md_table(gradient_summary))
    else:
        report.append("No gradient-conflict diagnostics found.\n")
    report.append("\n## Stress realized sign fractions\n")
    if len(stress_df):
        report.append(md_table(stress_df))
    else:
        report.append("No stress summary available.\n")
    if len(balance_df):
        report.append("\n## Loss balance diagnostics (median over seeds)\n")
        report.append(md_table(balance_df))
    report.append("\n## Figures\n")
    for f in sorted(os.listdir(fig_dir)):
        report.append(f"- `figures/{f}`")
    report.append("")
    with open(os.path.join(out_dir, "report.md"), "w") as f:
        f.write("\n".join(report))
    print(f"Wrote analysis outputs to {out_dir}")


if __name__ == "__main__":
    main()
