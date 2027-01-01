import json
import os

import numpy as np
import pytest

import dbdr.experiments as exp
from dbdr.train import load_config


def base_cfg(tmp_path):
    cfg = load_config("configs/default.yaml")
    cfg["results_dir"] = str(tmp_path / "results")
    cfg["experiments"]["results_dir"] = cfg["results_dir"]
    cfg["training"]["max_epochs"] = 1
    return cfg


def test_excluded_methods_removed_from_comparison():
    assert exp.METHODS_FULL == ["proposed_beta0", "proposed_beta05"]
    assert "tuned_fixed" not in exp.METHODS_FULL
    assert "fixed" not in exp.METHODS_FULL
    assert "dwa" not in exp.METHODS_FULL
    assert not hasattr(exp, "run_tuned_search")


def test_sign_stress_constants_and_realized_fractions():
    means = np.array([-2.0, 1.0])
    c = exp.sign_stress_constants(means, margin_fraction=0.5)
    assert c["C_pos"] == pytest.approx(2.0 + 1.5)
    assert c["C_neg"] == pytest.approx(-1.0 - 1.5)
    assert c["C_zero"] == pytest.approx(0.5)
    assert (means + c["C_pos"]).min() > 0
    assert (means + c["C_neg"]).max() < 0
    assert (means + c["C_zero"]).min() < 0 < (means + c["C_zero"]).max()
    fr = exp.sign_fractions(np.array([-1.0, 0.0, 2.0, 3.0]))
    assert fr["positive"] == pytest.approx(0.5)
    assert fr["negative"] == pytest.approx(0.25)
    assert fr["zero"] == pytest.approx(0.25)


def fake_train_factory(calls, sensitivity=True):
    def fake_train(cfg):
        calls.append(cfg)
        method = cfg.get("method")
        rw = cfg.get("reweighting", {})
        if method in ("proposed_beta0", "proposed_beta05"):
            crps = float(rw.get("temperature", 2.0)) + float(rw.get("window_length", 100)) / 1000.0
        else:
            crps = 5.0
        stress_c = float(cfg.get("stress_C", 0.0))
        wm = np.array([[-2.0 + stress_c, 1.0], [1.0 + stress_c, 1.0]])
        return {
            "run_id": cfg.get("run_id", "x"),
            "output_dir": cfg.get("out_dir", ""),
            "metrics_val": {"crps": crps, "nse": 0.0, "kge": 0.0,
                            "coverage90": 0.5, "high_flow_bias": 0.0},
            "metrics_test": {"crps": crps, "nse": 0.0, "kge": 0.0,
                             "coverage90": 0.5, "high_flow_bias": 0.0},
            "per_lead_val": {"crps": [crps]},
            "per_lead_test": {"crps": [crps]},
            "history": [],
            "windows": {"window_means": wm, "scales": np.ones_like(wm),
                        "steps": np.array([1, 2]), "epochs": np.array([1, 1]),
                        "d": np.zeros_like(wm), "r": np.zeros_like(wm)},
            "best_epoch": 1,
            "best_val": 0.0,
        }
    return fake_train


def test_run_sensitivity_selects_min_val_crps(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(exp, "train_one_run", fake_train_factory(calls))
    cfg = base_cfg(tmp_path)
    selected = exp.run_sensitivity(cfg, ["A3301010"], ["runoff_free"], seed=0)
    assert len(selected) == 2
    for method in ("proposed_beta0", "proposed_beta05"):
        key = f"A3301010|runoff_free|{method}"
        assert key in selected
# min T=0.1, window=50 -> 0.1 + 0.05 = 0.15
        assert selected[key]["T"] == pytest.approx(0.1)
        assert selected[key]["window_length"] == 50
    assert len(calls) == 2 * 3 * 3
    sel_path = os.path.join(cfg["results_dir"], "sensitivity", "selected.json")
    assert os.path.exists(sel_path)
    with open(sel_path) as f:
        data = json.load(f)
    assert len(data) == 2


def test_run_sign_stress_constants_and_summary(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(exp, "train_one_run", fake_train_factory(calls))
    cfg = base_cfg(tmp_path)
    summary = exp.run_sign_stress(cfg, ["A3301010"], ["runoff_free"], {}, n_seeds=1)
    assert "A3301010|runoff_free" in summary
    entry = summary["A3301010|runoff_free"]
    assert entry["constants"]["C_pos"] == pytest.approx(3.5)
    assert entry["constants"]["C_neg"] == pytest.approx(-2.5)
    assert entry["constants"]["C_zero"] == pytest.approx(0.5)
    for stress in ("positive", "zero", "negative"):
        assert stress in entry["runs"]
        for m in ("proposed_beta0", "proposed_beta05"):
            r = entry["runs"][stress][m][0]
            fr = r["realized_sign_fractions"]
            if stress == "positive":
                assert fr["positive"] == pytest.approx(1.0)
            elif stress == "negative":
                assert fr["negative"] == pytest.approx(1.0)
            else:
                assert fr["positive"] == pytest.approx(0.5)
                assert fr["negative"] == pytest.approx(0.5)


def test_run_main_missing_sensitivity_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(exp, "train_one_run", fake_train_factory([]))
    cfg = base_cfg(tmp_path)
    with pytest.raises(FileNotFoundError):
        exp.run_main(cfg, ["A3301010"], ["runoff_free"], n_seeds=1)


def test_run_main_uses_selected_settings(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(exp, "train_one_run", fake_train_factory(calls))
    cfg = base_cfg(tmp_path)
    sel_dir = os.path.join(cfg["results_dir"], "sensitivity")
    os.makedirs(sel_dir, exist_ok=True)
    selected = {}
    for method in ("proposed_beta0", "proposed_beta05"):
        selected[f"A3301010|runoff_free|{method}"] = {
            "T": 0.5, "window_length": 200, "val_crps": 0.2
        }
    with open(os.path.join(sel_dir, "selected.json"), "w") as f:
        json.dump(selected, f)
    res = exp.run_main(cfg, ["A3301010"], ["runoff_free"], n_seeds=1)
    assert len(res) == 2
    assert len(calls) == 2
    by_method = {c["method"]: c for c in calls}
    assert "tuned_fixed" not in by_method and "fixed" not in by_method
    assert "dwa" not in by_method
    assert by_method["proposed_beta0"]["reweighting"]["temperature"] == 0.5
    assert by_method["proposed_beta0"]["reweighting"]["window_length"] == 200


def test_run_pilot_seed0_runs_all_methods(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(exp, "train_one_run", fake_train_factory(calls))
    cfg = base_cfg(tmp_path)
    cfg["active_terms"] = ["nll", "spread"]
    res = exp.run_pilot_seed0(cfg, ["A3301010"], ["past_runoff"], seed=0)
    assert len(res) == 2
    methods = {c["method"] for c in calls}
    assert methods == set(exp.METHODS_FULL)
    assert "tuned_fixed" not in methods and "fixed" not in methods and "dwa" not in methods
    for c in calls:
        if c["method"] in exp.ADAPTIVE_METHODS:
            assert c["reweighting"]["temperature"] == 2.0
            assert c["reweighting"]["window_length"] == 100


def test_run_subsets_disabled_by_default(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(exp, "train_one_run", fake_train_factory(calls))
    cfg = base_cfg(tmp_path)
    assert cfg["loss_subsets"] == ["all"]
    res = exp.run_subsets(cfg, ["A3301010"], ["runoff_free"], n_seeds=1)
    assert res == []
    assert calls == []


def test_run_climatology_stage_writes_aggregatable_schema(tmp_path, monkeypatch):
    from dbdr.aggregate import collect_results

    captured = []

    def fake_eval(data_dir, catchment, c=0.01, n_samples=200, seed=0,
                  train_end="2007-12-31", val_end="2009-12-31",
                  test_end="2012-12-31", input_mode="runoff_free",
                  seq_len=365, horizon=30):
        captured.append((catchment, input_mode, seq_len, horizon))
        return {
            "metrics": {"nse": 0.1, "kge": 0.2, "crps": 0.3,
                        "coverage90": 0.9, "high_flow_bias": 0.0},
            "per_lead": {"nse": [0.1, 0.1], "kge": [0.2, 0.2],
                         "crps": [0.3, 0.3], "coverage90": [0.9, 0.9],
                         "high_flow_bias": [0.0, 0.0]},
            "n_windows": 2,
        }

    monkeypatch.setattr(exp, "evaluate_climatology", fake_eval)
    cfg = base_cfg(tmp_path)
    cfg["input_modes"] = ["runoff_free", "past_runoff"]
    cfg["seq_len"] = 12
    cfg["horizon"] = 4
    out = exp.run_climatology_stage(
        cfg, ["A3301010"], modes=["runoff_free", "past_runoff"]
    )
    assert len(out) == 2
    assert len(captured) == 2
    assert {c[1] for c in captured} == {"runoff_free", "past_runoff"}
    assert all(c[2] == 12 and c[3] == 4 for c in captured)
    df = collect_results(cfg["results_dir"])
    assert len(df) == 2
    assert set(df["experiment"]) == {"climatology"}
    assert set(df["method"]) == {"climatology"}
    assert set(df["input_mode"]) == {"runoff_free", "past_runoff"}


def test_run_sensitivity_merges_existing_selected(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(exp, "train_one_run", fake_train_factory(calls))
    cfg = base_cfg(tmp_path)
    sel_dir = os.path.join(cfg["results_dir"], "sensitivity")
    os.makedirs(sel_dir, exist_ok=True)
    with open(os.path.join(sel_dir, "selected.json"), "w") as f:
        json.dump({"existing|key": {"T": 3.0, "window_length": 50, "val_crps": 0.1}}, f)
    exp.run_sensitivity(cfg, ["A3301010"], ["runoff_free"], seed=0)
    with open(os.path.join(sel_dir, "selected.json")) as f:
        data = json.load(f)
    assert "existing|key" in data
    assert len(data) == 3


def test_run_sign_stress_merges_existing_summary(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(exp, "train_one_run", fake_train_factory(calls))
    cfg = base_cfg(tmp_path)
    st_dir = os.path.join(cfg["results_dir"], "stress")
    os.makedirs(st_dir, exist_ok=True)
    with open(os.path.join(st_dir, "summary.json"), "w") as f:
        json.dump({"existing|mode": {"constants": {}, "runs": {}}}, f)
    exp.run_sign_stress(cfg, ["A3301010"], ["runoff_free"], {}, n_seeds=1)
    with open(os.path.join(st_dir, "summary.json")) as f:
        data = json.load(f)
    assert "existing|mode" in data
    assert "A3301010|runoff_free" in data
