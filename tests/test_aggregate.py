import json
import os

import numpy as np
import pandas as pd
import pytest

from dbdr.aggregate import (
    aggregate_per_lead,
    aggregate_results,
    collect_per_lead,
    collect_results,
    median_across_catchments,
)


def write_run(results_dir, run_id, catchment, method, seed, crps, mode="runoff_free",
              experiment="main", stress_setting=None):
    d = os.path.join(results_dir, run_id)
    os.makedirs(d, exist_ok=True)
    cfg = {
        "catchment": catchment,
        "input_mode": mode,
        "method": method,
        "loss_subset": "all",
        "seed": seed,
        "run_id": run_id,
        "reweighting": {"temperature": 2.0, "window_length": 100},
    }
    metrics = {
        "test": {
            "nse": 0.5, "kge": 0.4, "crps": crps,
            "coverage90": 0.8, "high_flow_bias": 0.1,
        },
        "val": {
            "nse": 0.6, "kge": 0.5, "crps": crps + 0.01,
            "coverage90": 0.8, "high_flow_bias": 0.1,
        },
    }
    per_lead = {
        "test": {
            "nse": [0.5, 0.5], "kge": [0.4, 0.4], "crps": [crps, crps],
            "coverage90": [0.8, 0.8], "high_flow_bias": [0.1, 0.1],
        }
    }
    with open(os.path.join(d, "config.json"), "w") as f:
        json.dump(cfg, f)
    with open(os.path.join(d, "metrics.json"), "w") as f:
        json.dump(metrics, f)
    with open(os.path.join(d, "per_lead.json"), "w") as f:
        json.dump(per_lead, f)


def test_collect_aggregate_and_paired(tmp_path):
    results_dir = str(tmp_path / "results")
    for catchment in ("A3301010", "A6731220"):
        for seed, (base, prop) in enumerate([(0.20, 0.15), (0.30, 0.22)]):
            write_run(results_dir, f"main_{catchment}_runoff_free_fixed_seed{seed}",
                      catchment, "fixed", seed, base)
            write_run(results_dir, f"main_{catchment}_runoff_free_proposed_beta0_seed{seed}",
                      catchment, "proposed_beta0", seed, prop)
    df = collect_results(results_dir)
    assert len(df) == 8
    assert set(["catchment", "input_mode", "experiment", "method", "loss_subset",
                "stress_setting", "seed", "crps"]).issubset(df.columns)
    summary, paired = aggregate_results(df)
    assert "crps_mean" in summary.columns
    assert "crps_std" in summary.columns
    row = summary[(summary["catchment"] == "A3301010")
                  & (summary["method"] == "proposed_beta0")].iloc[0]
    assert row["crps_mean"] == pytest.approx((0.15 + 0.22) / 2)
    prow = paired[(paired["catchment"] == "A3301010")
                  & (paired["method"] == "proposed_beta0")].iloc[0]
    assert prow["crps_diff_mean"] == pytest.approx(((0.15 - 0.20) + (0.22 - 0.30)) / 2)
    assert prow["crps_diff_ci95_low"] <= prow["crps_diff_mean"]
    assert prow["crps_diff_mean"] <= prow["crps_diff_ci95_high"]
    med = median_across_catchments(summary)
    assert len(med) == 2  # two methods x one condition, median over 2 catchments

    pl = collect_per_lead(results_dir)
    assert len(pl) > 0 and "lead" in pl.columns
    pl_summary = aggregate_per_lead(pl)
    assert "crps_mean" in pl_summary.columns
    assert pl_summary["lead"].max() == 2


def test_stress_setting_parsed(tmp_path):
    results_dir = str(tmp_path / "results")
    write_run(results_dir, "stress_positive_A3301010_runoff_free_fixed_seed0",
              "A3301010", "fixed", 0, 0.2)
    df = collect_results(results_dir)
    assert df["stress_setting"].iloc[0] == "positive"
    assert df["experiment"].iloc[0] == "stress"


def test_collect_results_skips_smoke_directories(tmp_path):
    results_dir = str(tmp_path / "results")
    write_run(results_dir, "main_A3301010_runoff_free_fixed_seed0",
              "A3301010", "fixed", 0, 0.20)
    write_run(os.path.join(results_dir, "grace_smoke"),
              "main_A3301010_runoff_free_fixed_seed0",
              "A3301010", "fixed", 0, 0.99)
    write_run(os.path.join(results_dir, "smoke"),
              "smoke_local", "A3301010", "fixed", 0, 0.88)
    df = collect_results(results_dir)
    assert len(df) == 1
    assert df["crps"].iloc[0] == pytest.approx(0.20)
