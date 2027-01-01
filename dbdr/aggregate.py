"""Aggregate per-run result folders into summaries and paired differences."""

import argparse
import json
import os

import numpy as np
import pandas as pd

METRIC_COLS = ["nse", "kge", "crps", "coverage90", "high_flow_bias"]
GROUP_COLS = ["catchment", "input_mode", "experiment", "method", "loss_subset", "stress_setting"]


def _classify(run_id: str):
    if run_id.startswith("sens_"):
        return "sensitivity", None
    if run_id.startswith("tuned_"):
        return "tuned", None
    if run_id.startswith("subset_"):
        return "subsets", None
    if run_id.startswith("main_"):
        return "main", None
    if run_id.startswith("stress_pilot_"):
        return "stress_pilot", None
    if run_id.startswith("stress_"):
        parts = run_id.split("_")
        return "stress", parts[1] if len(parts) > 1 else None
    if run_id.startswith("climatology"):
        return "climatology", None
    return "other", None


def _iter_run_dirs(results_dir: str):
    for root, dirs, files in os.walk(results_dir):
        dirs[:] = [d for d in dirs if "smoke" not in d.lower()]
        if "config.json" in files and "metrics.json" in files:
            yield root


def collect_results(results_dir: str) -> pd.DataFrame:
    rows = []
    for d in _iter_run_dirs(results_dir):
        try:
            with open(os.path.join(d, "config.json")) as f:
                cfg = json.load(f)
            with open(os.path.join(d, "metrics.json")) as f:
                metrics = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(metrics, dict) or not metrics.get("test"):
            continue
        m = metrics["test"]
        if not all(k in m for k in METRIC_COLS):
            continue
        run_id = cfg.get("run_id") or os.path.basename(d)
        experiment, stress_setting = _classify(run_id)
        rw = cfg.get("reweighting", {})
        row = {
            "run_id": run_id,
            "output_dir": d,
            "catchment": cfg.get("catchment"),
            "input_mode": cfg.get("input_mode"),
            "experiment": experiment,
            "method": cfg.get("method"),
            "loss_subset": cfg.get("loss_subset", "all"),
            "stress_setting": stress_setting,
            "seed": cfg.get("seed"),
            "temperature": rw.get("temperature"),
            "window_length": rw.get("window_length"),
        }
        for k in METRIC_COLS:
            row[k] = float(m[k])
        rows.append(row)
    if not rows:
        return pd.DataFrame(
            columns=["run_id", "output_dir", "catchment", "input_mode", "experiment",
                     "method", "loss_subset", "stress_setting", "seed",
                     "temperature", "window_length"] + METRIC_COLS
        )
    return pd.DataFrame(rows)


def _bootstrap_mean_ci(values, n_boot: int = 5000, seed: int = 0):
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), float("nan")
    if arr.size == 1 or np.allclose(arr, arr[0]):
        return float(arr.mean()), float(arr.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def aggregate_results(df: pd.DataFrame):
    metric_cols = [c for c in METRIC_COLS if c in df.columns]
    summary_rows = []
    if len(df) > 0:
        for keys, g in df.groupby(GROUP_COLS, dropna=False):
            row = dict(zip(GROUP_COLS, keys))
            row["n_runs"] = len(g)
            for m in metric_cols:
                row[f"{m}_mean"] = float(g[m].mean())
                row[f"{m}_std"] = float(g[m].std(ddof=0)) if len(g) > 1 else 0.0
            summary_rows.append(row)
    summary_cols = GROUP_COLS + ["n_runs"] + [
        f"{m}_{stat}" for m in metric_cols for stat in ("mean", "std")
    ]
    summary = pd.DataFrame(summary_rows, columns=summary_cols)

    paired_rows = []
    if len(df) > 0 and "fixed" in set(df["method"]):
        pair_keys = ["catchment", "input_mode", "experiment", "loss_subset", "stress_setting", "seed"]
        base = df[df["method"] == "fixed"][pair_keys + metric_cols].rename(
            columns={m: f"{m}_fixed" for m in metric_cols}
        )
        others = df[df["method"] != "fixed"]
        merged = others.merge(base, on=pair_keys, how="inner")
        if len(merged) > 0:
            for m in metric_cols:
                merged[f"{m}_diff"] = merged[m] - merged[f"{m}_fixed"]
            diff_cols = [f"{m}_diff" for m in metric_cols]
            pair_group = ["catchment", "input_mode", "experiment", "method",
                          "loss_subset", "stress_setting"]
            for keys, g in merged.groupby(pair_group, dropna=False):
                row = dict(zip(pair_group, keys))
                row["n_pairs"] = len(g)
                for c in diff_cols:
                    row[f"{c}_mean"] = float(g[c].mean())
                    row[f"{c}_std"] = float(g[c].std(ddof=0)) if len(g) > 1 else 0.0
                    lo, hi = _bootstrap_mean_ci(g[c].to_numpy())
                    row[f"{c}_ci95_low"] = lo
                    row[f"{c}_ci95_high"] = hi
                paired_rows.append(row)
    paired_cols = ["catchment", "input_mode", "experiment", "method", "loss_subset",
                   "stress_setting", "n_pairs"] + [
        f"{m}_diff_{stat}"
        for m in metric_cols
        for stat in ("mean", "std", "ci95_low", "ci95_high")
    ]
    paired = pd.DataFrame(paired_rows, columns=paired_cols)
    return summary, paired


def median_across_catchments(summary: pd.DataFrame) -> pd.DataFrame:
    if len(summary) == 0:
        return pd.DataFrame()
    mean_cols = [c for c in summary.columns if c.endswith("_mean")]
    keys = ["input_mode", "experiment", "method", "loss_subset", "stress_setting"]
    return (
        summary.groupby(keys, dropna=False)[mean_cols]
        .median()
        .reset_index()
    )


def collect_per_lead(results_dir: str) -> pd.DataFrame:
    rows = []
    for root, dirs, files in os.walk(results_dir):
        dirs[:] = [d for d in dirs if "smoke" not in d.lower()]
        if "per_lead.json" not in files or "config.json" not in files:
            continue
        try:
            with open(os.path.join(root, "config.json")) as f:
                cfg = json.load(f)
            with open(os.path.join(root, "per_lead.json")) as f:
                pl = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        test_pl = pl.get("test") if isinstance(pl, dict) else None
        if not test_pl:
            continue
        run_id = cfg.get("run_id") or os.path.basename(root)
        experiment, stress_setting = _classify(run_id)
        n_leads = max((len(v) for v in test_pl.values() if isinstance(v, list)), default=0)
        for i in range(n_leads):
            row = {
                "run_id": run_id,
                "catchment": cfg.get("catchment"),
                "input_mode": cfg.get("input_mode"),
                "experiment": experiment,
                "method": cfg.get("method"),
                "loss_subset": cfg.get("loss_subset", "all"),
                "stress_setting": stress_setting,
                "seed": cfg.get("seed"),
                "lead": i + 1,
            }
            for m in METRIC_COLS:
                vals = test_pl.get(m, [])
                row[m] = float(vals[i]) if i < len(vals) else float("nan")
            rows.append(row)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)


def aggregate_per_lead(pl_df: pd.DataFrame) -> pd.DataFrame:
    if len(pl_df) == 0:
        return pd.DataFrame()
    keys = GROUP_COLS + ["lead"]
    rows = []
    for key_vals, g in pl_df.groupby(keys, dropna=False):
        row = dict(zip(keys, key_vals))
        for m in METRIC_COLS:
            row[f"{m}_mean"] = float(g[m].mean())
            row[f"{m}_std"] = float(g[m].std(ddof=0)) if len(g) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--catchments", nargs="+", default=None)
    args = parser.parse_args(argv)
    out_dir = args.out_dir or os.path.join(args.results_dir, "aggregate")
    os.makedirs(out_dir, exist_ok=True)
    df = collect_results(args.results_dir)
    if args.catchments:
        df = df[df["catchment"].isin(args.catchments)]
    pl_filter = args.catchments
    summary, paired = aggregate_results(df)
    median = median_across_catchments(summary)
    summary.to_csv(os.path.join(out_dir, "summary.csv"), index=False)
    paired.to_csv(os.path.join(out_dir, "paired_differences.csv"), index=False)
    median.to_csv(os.path.join(out_dir, "median_summary.csv"), index=False)
    pl = collect_per_lead(args.results_dir)
    if pl_filter and len(pl):
        pl = pl[pl["catchment"].isin(pl_filter)]
    pl_summary = aggregate_per_lead(pl)
    pl_summary.to_csv(os.path.join(out_dir, "per_lead_summary.csv"), index=False)
    print(f"Wrote aggregate outputs to {out_dir}")


if __name__ == "__main__":
    main()
