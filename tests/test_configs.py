import pytest

from dbdr.train import load_config


@pytest.mark.parametrize(
    "path,terms,root",
    [
        ("configs/pinball99.yaml", ["nll", "pinball99"], "results_oneday_pinball99"),
    ],
)
def test_competing_loss_configs(path, terms, root):
    cfg = load_config(path)
    assert cfg["active_terms"] == terms
    assert cfg["loss_subsets"] == ["all"]
    assert cfg["results_dir"] == root
    assert cfg["experiments"]["results_dir"] == root
    assert "tuned_fixed" not in cfg["methods"]
    assert "fixed" not in cfg["methods"]
    assert "dwa" not in cfg["methods"]
    assert "dwa" not in cfg["sensitivity"]["methods"]


def test_future_forcing_30d_config():
    cfg = load_config("configs/future_forcing_30d.yaml")
    assert cfg["horizon"] == 30
    assert cfg["active_terms"] == ["nll", "spread"]
    assert cfg["model"]["use_future_forcing"] is True
    assert cfg["seeds"] == [0]
    assert cfg["results_dir"] == "results_30d_future_forcing_seed0"
    assert "tuned_fixed" not in cfg["methods"]
    assert "fixed" not in cfg["methods"]
    assert "dwa" not in cfg["methods"]
    assert "dwa" not in cfg["sensitivity"]["methods"]
    assert "dwa" not in cfg["methods"]
    assert "dwa" not in cfg["sensitivity"]["methods"]


def test_future_forcing_30d_nll_only_config():
    cfg = load_config("configs/future_forcing_30d_nll_only.yaml")
    assert cfg["horizon"] == 30
    assert cfg["active_terms"] == ["nll"]
    assert cfg["model"]["use_future_forcing"] is True
    assert cfg["seeds"] == [0]
    assert cfg["results_dir"] == "results_30d_future_forcing_nll_only_seed0"
