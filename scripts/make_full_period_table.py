"""Compute 5-seed full test-period metrics for all 30-day comparison runs."""

import json
import os

import numpy as np
import pandas as pd

CATCHMENTS = ["A3301010", "A6731220"]
SEEDS = [0, 1, 2, 3, 4]
RUNS = {
    "NLL-only baseline": {
        "root": "results_30d_future_forcing_nll_only_multiseed",
        "method": "fixed",
    },
    "Fixed weights (NLL+spread)": {
        "root": "results_30d_future_forcing_multiseed",
        "method": "fixed",
    },
    "DWA": {
        "root": "results_30d_future_forcing_multiseed",
        "method": "dwa",
    },
    "Corrected DWA, beta=0": {
        "root": "results_30d_future_forcing_multiseed",
        "method": "proposed_beta0",
    },
    "Corrected DWA, beta=1/2": {
        "root": "results_30d_future_forcing_multiseed",
        "method": "proposed_beta05",
    },
}
METRICS = ["nse", "kge", "crps", "coverage90", "mean_width", "high_flow_bias"]


def main():
    by_seed = []
    for catchment in CATCHMENTS:
        for name, spec in RUNS.items():
            for seed in SEEDS:
                run_dir = os.path.join(
                    spec["root"],
                    f"main_{catchment}_past_runoff_{spec['method']}_seed{seed}",
                )
                with open(os.path.join(run_dir, "metrics.json")) as f:
                    metrics = json.load(f)["test"]
                pred = np.load(os.path.join(run_dir, "predictions.npz"))
                q_true = pred["test_q_true"]
                q05 = pred["test_q05"]
                q95 = pred["test_q95"]
                by_seed.append({
                    "catchment": catchment,
                    "method": name,
                    "seed": seed,
                    "nse": float(metrics["nse"]),
                    "kge": float(metrics["kge"]),
                    "crps": float(metrics["crps"]),
                    "coverage90": float(np.mean((q_true >= q05) & (q_true <= q95))),
                    "mean_width": float(np.mean(q95 - q05)),
                    "high_flow_bias": float(metrics["high_flow_bias"]),
                })
    by_seed = pd.DataFrame(by_seed)
    os.makedirs("paper/figures", exist_ok=True)
    by_seed.to_csv("paper/figures/full_period_metrics_by_seed.csv", index=False)

    summary = (
        by_seed.groupby(["catchment", "method"], sort=False)[METRICS]
        .agg(["mean", "std"])
    )
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary = summary.reset_index()
    summary.to_csv("paper/figures/full_period_metrics.csv", index=False)

    mean_cols = [f"{m}_mean" for m in METRICS]
    median = summary.groupby("method", sort=False)[mean_cols].median().reset_index()
    median.to_csv("paper/figures/full_period_metrics_median.csv", index=False)

    print(summary.round(4).to_string(index=False))
    print("\nMedian across catchments (mean over seeds):\n",
          median.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
