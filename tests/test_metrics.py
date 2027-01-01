import os

import numpy as np
import pytest
import torch

DATA_DIR = os.environ.get("DBDR_DATA_DIR", "data/data_hydro")

from dbdr.metrics import (
    climatology_baseline,
    compute_metrics,
    coverage,
    empirical_crps,
    evaluate_climatology,
    evaluate_model_outputs,
    high_flow_bias,
    kge,
    nse,
    per_lead_metrics,
    persistence_metrics,
)


def test_perfect_point_metrics():
    q_true = np.array([[1.0, 2.0], [3.0, 4.0]])
    q_pred = q_true.copy()
    assert nse(q_pred, q_true) == pytest.approx(1.0)
    assert kge(q_pred, q_true) == pytest.approx(1.0, abs=1e-6)
    assert high_flow_bias(q_pred, q_true) == pytest.approx(0.0)


def test_persistence_metrics_tomorrow_equals_today():
    q_today = np.array([1.0, 2.0, 3.0, 4.0])
    q_true = np.array([[1.2], [1.8], [3.5], [3.6]])
    m = persistence_metrics(q_today, q_true)
    assert set(m) == {"nse", "kge", "high_flow_bias"}
    assert all(np.isfinite(v) for v in m.values())
    # One-day persistence repeats today's value as the forecast.
    q_true_h2 = np.stack([q_true[:, 0], q_true[:, 0]], axis=1)
    m2 = persistence_metrics(q_today, q_true_h2)
    assert m2["nse"] == pytest.approx(m["nse"])


def test_crps_and_coverage_deterministic():
    q_true = np.array([[1.0, 2.0], [3.0, 4.0]])
    samples = np.repeat(q_true[..., None], 5, axis=-1)
    assert empirical_crps(samples, q_true) == pytest.approx(0.0, abs=1e-10)
    assert coverage(samples, q_true) == pytest.approx(1.0)
    wrong = np.repeat((q_true + 1.0)[..., None], 5, axis=-1)
    assert empirical_crps(wrong, q_true) == pytest.approx(1.0)
    assert coverage(wrong, q_true) == pytest.approx(0.0)


def test_compute_and_per_lead_metrics_shapes():
    rng = np.random.default_rng(0)
    q_true = rng.uniform(0, 5, size=(10, 4))
    q_pred = q_true + rng.normal(0, 0.1, size=q_true.shape)
    q_samples = q_pred[..., None] + rng.normal(0, 0.2, size=(10, 4, 50))
    m = compute_metrics(q_pred, q_samples, q_true)
    assert set(m) == {"nse", "kge", "crps", "coverage90", "high_flow_bias"}
    assert all(np.isfinite(v) for v in m.values())
    pl = per_lead_metrics(q_pred, q_samples, q_true)
    assert set(pl) == set(m)
    assert all(len(v) == 4 for v in pl.values())


def test_evaluate_model_outputs_gaussian():
    stats = {"mu_z": 0.0, "sigma_z": 1.0, "c": 0.01}
    mu = np.zeros((3, 2), dtype=np.float32)
    sigma = np.ones((3, 2), dtype=np.float32) * 0.1
    q_true = np.ones((3, 2), dtype=np.float32)
    overall, per_lead = evaluate_model_outputs(
        {"mu": mu, "sigma": sigma}, q_true, stats, zero_inflated=False,
        n_samples=20, seed=0,
    )
    assert set(overall) == {"nse", "kge", "crps", "coverage90", "high_flow_bias"}
    assert all(len(v) == 2 for v in per_lead.values())


@pytest.mark.skipif(
    not os.path.exists(os.path.join(DATA_DIR, "A3301010_tsdaily.csv")),
    reason="example runoff dataset not available",
)
def test_climatology_baseline_and_evaluator():
    train_by_doy = {1: np.array([0.5, 1.0, 1.5]), 2: np.array([2.0, 2.5])}
    target_q = np.array([[0.7, 2.2], [1.2, 2.7]])
    target_doy = np.array([[1, 2], [1, 2]])
    overall, per_lead = climatology_baseline(train_by_doy, target_q, target_doy, n_samples=10, seed=0)
    assert set(overall) == {"nse", "kge", "crps", "coverage90", "high_flow_bias"}
    assert all(len(v) == 2 for v in per_lead.values())

    res = evaluate_climatology(
        DATA_DIR,
        "A3301010", n_samples=10, seed=0,
    )
    assert "metrics" in res and "per_lead" in res
    assert set(res["metrics"]) == {"nse", "kge", "crps", "coverage90", "high_flow_bias"}


@pytest.mark.skipif(
    not all(
        os.path.exists(os.path.join(DATA_DIR, f"{c}_tsdaily.csv"))
        for c in ("A3301010", "Y0325010")
    ),
    reason="example runoff dataset not available",
)
def test_evaluate_climatology_respects_input_mode_seq_len_and_horizon():
    from dbdr.data import build_splits
    data_dir = DATA_DIR
    res_free = evaluate_climatology(
        data_dir, "Y0325010", n_samples=5, seed=0, input_mode="runoff_free"
    )
    res_past = evaluate_climatology(
        data_dir, "Y0325010", n_samples=5, seed=0, input_mode="past_runoff"
    )
    splits_past, _ = build_splits(data_dir, "Y0325010", "past_runoff", seq_len=365, horizon=30)
    splits_free, _ = build_splits(data_dir, "Y0325010", "runoff_free", seq_len=365, horizon=30)
    assert res_free["n_windows"] == len(splits_free["test"])
    assert res_past["n_windows"] == len(splits_past["test"])
    assert res_free["n_windows"] != res_past["n_windows"]

    res_small = evaluate_climatology(
        data_dir, "A3301010", n_samples=5, seed=0, input_mode="runoff_free",
        seq_len=100, horizon=10,
    )
    splits_small, _ = build_splits(
        data_dir, "A3301010", "runoff_free", seq_len=100, horizon=10
    )
    assert res_small["n_windows"] == len(splits_small["test"])
    assert len(res_small["per_lead"]["crps"]) == 10
