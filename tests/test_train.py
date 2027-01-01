import json
import os

import numpy as np
import pandas as pd
import pytest
import torch

from dbdr.train import active_terms, load_config, train_one_run


def make_tmp_data(tmp_path, code="A3301010", zeros=False):
    rng = np.random.default_rng(0)
    days = pd.date_range("2010-01-01", "2012-12-31", freq="D")
    n = len(days)
    p = rng.gamma(1.5, 1.0, size=n)
    pet = 1.0 + np.sin(np.arange(n) * 2 * np.pi / 365.0)
    q = rng.gamma(1.2, 0.5, size=n)
    if zeros:
        q[::3] = 0.0
    df = pd.DataFrame({"day": days.strftime("%Y-%m-%d"), "p_mm": p, "pet_ou_mm": pet, "q_mm": q})
    df.to_csv(tmp_path / f"{code}_tsdaily.csv", sep=";", index=False)
    return str(tmp_path)


def base_cfg(tmp_path, code="A3301010", method="fixed", seed=0):
    cfg = load_config("configs/default.yaml")
    cfg["data_dir"] = make_tmp_data(tmp_path, code=code, zeros=(code == "Y0325010"))
    cfg["catchment"] = code
    cfg["input_mode"] = "runoff_free"
    cfg["seq_len"] = 10
    cfg["horizon"] = 3
    cfg["train_end"] = "2010-12-31"
    cfg["val_end"] = "2011-12-31"
    cfg["test_end"] = "2012-12-31"
    cfg["method"] = method
    cfg["loss_subset"] = "all"
    cfg["seed"] = seed
    cfg["results_dir"] = str(tmp_path / "results")
    cfg["training"]["max_epochs"] = 2
    cfg["training"]["patience"] = 5
    cfg["training"]["batch_size"] = 64
    cfg["training"]["num_workers"] = 0
    cfg["reweighting"]["window_length"] = 2
    cfg["reweighting"]["temperature"] = 2.0
    cfg["eval_splits"] = ["val", "test"]
    cfg["max_eval_windows"] = 20
    cfg["model"]["hidden_size"] = 16
    cfg["model"]["hidden_layers_output"] = 16
    cfg["device"] = "cpu"
    return cfg


def test_train_one_run_outputs_and_finite(tmp_path):
    cfg = base_cfg(tmp_path, method="proposed_beta05")
    cfg["run_id"] = "run_a"
    res = train_one_run(cfg)
    out = os.path.join(str(tmp_path / "results"), "run_a")
    for fname in ("config.json", "metrics.json", "per_lead.json", "history.json",
                  "windows.npz", "predictions.npz"):
        assert os.path.exists(os.path.join(out, fname)), fname
    assert set(res["metrics_test"]) == {"nse", "kge", "crps", "coverage90", "high_flow_bias"}
    assert all(np.isfinite(v) for v in res["metrics_test"].values())
    assert all(len(v) == 3 for v in res["per_lead_test"].values())
    assert len(res["windows"]["window_means"]) >= 1
    preds = np.load(os.path.join(out, "predictions.npz"))
    assert "test_q05" in preds and "test_q95" in preds
    assert np.all(preds["test_q05"] <= preds["test_q95"] + 1e-6)
    with open(os.path.join(out, "metrics.json")) as f:
        m = json.load(f)
    assert "test" in m and "val" in m


def test_train_reproducible_same_seed(tmp_path):
    cfg1 = base_cfg(tmp_path, method="dwa", seed=3)
    cfg1["run_id"] = "rep1"
    r1 = train_one_run(cfg1)
    cfg2 = base_cfg(tmp_path, method="dwa", seed=3)
    cfg2["run_id"] = "rep2"
    r2 = train_one_run(cfg2)
    for k in r1["metrics_test"]:
        assert r1["metrics_test"][k] == pytest.approx(r2["metrics_test"][k], rel=1e-5, abs=1e-6)


def test_zero_inflated_catchment_runs(tmp_path):
    cfg = base_cfg(tmp_path, code="Y0325010", method="fixed")
    cfg["run_id"] = "zi"
    res = train_one_run(cfg)
    assert all(np.isfinite(v) for v in res["metrics_test"].values())


def test_stress_constant_shifts_nll_window_means(tmp_path):
    cfg0 = base_cfg(tmp_path, method="fixed", seed=1)
    cfg0["run_id"] = "s0"
    r0 = train_one_run(cfg0)
    cfg5 = base_cfg(tmp_path, method="fixed", seed=1)
    cfg5["run_id"] = "s5"
    cfg5["stress_C"] = 5.0
    r5 = train_one_run(cfg5)
    m0 = r0["windows"]["window_means"][:, 0]
    m5 = r5["windows"]["window_means"][:, 0]
    assert np.allclose(m5 - m0, 5.0, atol=1e-4)


def test_train_saves_best_and_last_checkpoints(tmp_path):
    cfg = base_cfg(tmp_path, method="dwa", seed=2)
    cfg["run_id"] = "ckpt"
    res = train_one_run(cfg)
    out = os.path.join(str(tmp_path / "results"), "ckpt")
    best_path = os.path.join(out, "best.ckpt")
    last_path = os.path.join(out, "last.ckpt")
    assert os.path.exists(best_path)
    assert os.path.exists(last_path)
    best = torch.load(best_path, map_location="cpu", weights_only=False)
    last = torch.load(last_path, map_location="cpu", weights_only=False)
    assert "model_state_dict" in best and "optimizer_state_dict" in best
    assert "model_state_dict" in last and "optimizer_state_dict" in last
    assert best["epoch"] == res["best_epoch"]
    hist = res["history"]
    assert last["epoch"] == hist[-1]["epoch"]
    assert best["val_loss"] == pytest.approx(
        min(h["val_unweighted_sum"] for h in hist), rel=1e-6, abs=1e-6
    )
    assert last["val_loss"] == pytest.approx(hist[-1]["val_unweighted_sum"], rel=1e-6, abs=1e-6)
    assert res["checkpoint_best"] == best_path
    assert res["checkpoint_last"] == last_path


def test_train_trace_logs_per_step_and_val_terms(tmp_path):
    cfg = base_cfg(tmp_path, method="proposed_beta05", seed=0)
    cfg["run_id"] = "trace_run"
    res = train_one_run(cfg)
    out = os.path.join(str(tmp_path / "results"), "trace_run")
    trace_path = os.path.join(out, "trace.csv")
    assert os.path.exists(trace_path)
    assert res["trace_path"] == trace_path
    tr = pd.read_csv(trace_path)
    assert len(tr) == res["history"][-1]["step"]
    for col in ("step", "epoch", "lr", "objective",
                "loss_nll", "loss_mae",
                "weighted_nll", "weighted_mae",
                "scale_nll", "scale_mae",
                "lambda_nll", "lambda_mae"):
        assert col in tr.columns
    assert "loss_spectral" not in tr.columns
    assert np.isfinite(tr["objective"]).all()
    assert np.isfinite(tr[["loss_nll", "loss_mae"]].to_numpy()).all()
    assert tr["step"].is_monotonic_increasing
    assert tr["step"].iloc[-1] == res["history"][-1]["step"]
    assert res["windows"]["window_means"].shape[1] == 2

    h = res["history"][-1]
    for term in ("nll", "mae"):
        assert f"train_{term}" in h and np.isfinite(h[f"train_{term}"])
        assert f"val_{term}" in h and np.isfinite(h[f"val_{term}"])
    assert h["val_unweighted_sum"] == pytest.approx(
        h["val_nll"] + h["val_mae"], rel=1e-5, abs=1e-5
    )


def test_active_terms_respects_configured_two_loss_setup():
    assert active_terms("all", ["nll", "mae"]) == ["nll", "mae"]
    assert active_terms("all") == ["nll", "mae", "spectral"]


def test_train_future_forcing_with_spread_loss(tmp_path):
    cfg = base_cfg(tmp_path, method="fixed", seed=0)
    cfg["horizon"] = 3
    cfg["model"]["use_future_forcing"] = True
    cfg["active_terms"] = ["nll", "spread"]
    cfg["run_id"] = "future_run"
    res = train_one_run(cfg)
    tr = pd.read_csv(res["trace_path"])
    assert "loss_nll" in tr.columns and "loss_spread" in tr.columns
    assert all(np.isfinite(v) for v in res["metrics_test"].values())


def test_train_active_terms_supports_pinball99(tmp_path):
    cfg = base_cfg(tmp_path, method="fixed", seed=0)
    cfg["active_terms"] = ["nll", "pinball99"]
    cfg["run_id"] = "pinball_run"
    res = train_one_run(cfg)
    tr = pd.read_csv(res["trace_path"])
    assert "loss_nll" in tr.columns and "loss_pinball99" in tr.columns
    assert "loss_mae" not in tr.columns
    assert res["windows"]["window_means"].shape[1] == 2


def test_train_writes_tensorboard_events(tmp_path):
    cfg = base_cfg(tmp_path, method="proposed_beta05", seed=0)
    cfg["run_id"] = "tb_run"
    res = train_one_run(cfg)
    out = os.path.join(str(tmp_path / "results"), "tb_run")
    tb_dir = os.path.join(out, "tensorboard")
    assert os.path.isdir(tb_dir)
    event_files = [
        f for f in os.listdir(tb_dir) if f.startswith("events.out.tfevents")
    ]
    assert len(event_files) >= 1
    assert os.path.getsize(os.path.join(tb_dir, event_files[0])) > 0
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    ea = EventAccumulator(tb_dir)
    ea.Reload()
    tags = set(ea.Tags()["scalars"])
    assert "train/objective" in tags
    assert "train/loss_nll" in tags
    assert "train/scale_nll" in tags
    assert "val/unweighted_sum" in tags
    assert "val/loss_nll" in tags
    assert res["tensorboard_dir"] == tb_dir


def test_rerun_same_run_id_cleans_old_tensorboard_events(tmp_path):
    cfg = base_cfg(tmp_path, method="fixed", seed=0)
    cfg["run_id"] = "rerun"
    train_one_run(cfg)
    tb_dir = os.path.join(str(tmp_path / "results"), "rerun", "tensorboard")
    old = os.path.join(tb_dir, "events.out.tfevents.old")
    with open(old, "w") as f:
        f.write("stale")
    train_one_run(cfg)
    assert not os.path.exists(old)
