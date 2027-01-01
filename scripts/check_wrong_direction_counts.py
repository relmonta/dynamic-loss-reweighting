"""Verify NLL-only wrong-direction counts using the level rule (5 seeds)."""

import os

import numpy as np
import pandas as pd

ROOT = "results_30d_future_forcing_multiseed"
CATCHMENTS = ["A3301010", "A6731220"]
SEEDS = [0, 1, 2, 3, 4]
METHOD_DIRS = {
    "DWA": "dwa",
    "Corrected DWA, beta=0": "proposed_beta0",
    "Corrected DWA, beta=1/2": "proposed_beta05",
}
TOL = 1e-9


def count_level(run_dir):
    """Level rule: s_NLL > 1 if improving, s_NLL < 1 if worsening."""
    data = np.load(os.path.join(run_dir, "windows.npz"))
    window_means = data["window_means"]
    scales = data["scales"]
    prev = window_means[:-1, 0]
    cur = window_means[1:, 0]
    s_after = scales[1:, 0]
    negative = (prev < 0.0) & (cur < 0.0) & (np.abs(cur - prev) > TOL)
    improving = negative & (cur < prev)
    worsening = negative & (cur > prev)
    wrong = (improving & (s_after > 1.0 + TOL)) | (
        worsening & (s_after < 1.0 - TOL)
    )
    return int(negative.sum()), int(improving.sum()), int(wrong.sum())


def main():
    rows = []
    for method, method_dir in METHOD_DIRS.items():
        tot_neg = tot_imp = tot_wrong = 0
        for catchment in CATCHMENTS:
            for seed in SEEDS:
                run_dir = os.path.join(
                    ROOT, f"main_{catchment}_past_runoff_{method_dir}_seed{seed}"
                )
                neg, imp, wrong = count_level(run_dir)
                rows.append({
                    "method": method, "catchment": catchment, "seed": seed,
                    "negative_transitions": neg,
                    "improving_negative": imp,
                    "wrong_direction_level": wrong,
                })
                tot_neg += neg
                tot_imp += imp
                tot_wrong += wrong
        rows.append({
            "method": method, "catchment": "ALL", "seed": "ALL",
            "negative_transitions": tot_neg,
            "improving_negative": tot_imp,
            "wrong_direction_level": tot_wrong,
        })
    df = pd.DataFrame(rows)
    os.makedirs("paper/figures", exist_ok=True)
    df.to_csv("paper/figures/wrong_direction_counts.csv", index=False)
    print(df[df["seed"].astype(str) == "ALL"].to_string(index=False))


if __name__ == "__main__":
    main()
