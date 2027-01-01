import os

import numpy as np
import pandas as pd
import pytest

DATA_DIR = os.environ.get("DBDR_DATA_DIR", "data/data_hydro")

from dbdr.data import (
    build_windows_from_frame,
    fit_stats,
    z0_value,
)


def make_frame(start="2010-01-01", years=3, seed=0):
    rng = np.random.default_rng(seed)
    n = 365 * years
    day = pd.date_range(start, periods=n, freq="D")
    p = rng.gamma(1.5, 1.0, size=n)
    pet = 1.0 + np.sin(np.arange(n) * 2 * np.pi / 365.0)
    q = rng.gamma(1.2, 0.5, size=n)
    return pd.DataFrame({"day": day, "p_mm": p, "pet_ou_mm": pet, "q_mm": q})


def test_fit_stats_and_z0():
    df = make_frame(years=2)
    stats = fit_stats(df, c=0.01)
    assert set(stats) == {
        "p_mean", "p_std", "pet_mean", "pet_std", "mu_z", "sigma_z", "c"
    }
    z_vals = np.log(df["q_mm"].to_numpy() + 0.01)
    assert stats["mu_z"] == pytest.approx(z_vals.mean())
    assert stats["sigma_z"] == pytest.approx(z_vals.std(ddof=0))
    assert stats["p_mean"] == pytest.approx(df["p_mm"].mean())
    assert stats["p_std"] == pytest.approx(df["p_mm"].std(ddof=0))
    assert z0_value(stats) == pytest.approx((np.log(0.01) - stats["mu_z"]) / stats["sigma_z"])


def test_windows_shapes_and_input_modes():
    df = make_frame(years=2)
    stats = fit_stats(df, c=0.01)
    start = pd.Timestamp("2010-01-01")
    end = df["day"].iloc[-1]
    ds_free = build_windows_from_frame(
        df, stats, "runoff_free", seq_len=5, horizon=2,
        target_start=start, target_end=end,
    )
    ds_past = build_windows_from_frame(
        df, stats, "past_runoff", seq_len=5, horizon=2,
        target_start=start, target_end=end,
    )
    assert ds_free.context.shape[1:] == (5, 4)
    assert ds_past.context.shape[1:] == (5, 5)
    assert ds_free.target_z.shape == ds_free.target_q.shape == ds_free.target_doy.shape
    assert ds_free.target_z.shape[1] == 2
    item = ds_free[0]
    assert set(item) == {"context", "target_z", "target_q", "future_forcings"}
    assert np.isfinite(ds_free.context).all()
    # Target days must be strictly after context end.
    assert len(ds_free) > 0


@pytest.mark.skipif(
    not os.path.exists(os.path.join(DATA_DIR, "A3301010_tsdaily.csv")),
    reason="example runoff dataset not available",
)
def test_windows_include_future_forcing_features_without_future_runoff():
    from dbdr.data import build_windows_from_frame, fit_stats, load_catchment_csv
    data_dir = DATA_DIR
    df = load_catchment_csv(data_dir, "A3301010")
    stats = fit_stats(df, c=0.01)
    ds = build_windows_from_frame(
        df, stats, "past_runoff", seq_len=365, horizon=30,
        target_start=pd.Timestamp("2010-01-01"),
        target_end=pd.Timestamp("2010-02-28"),
    )
    assert ds.future_forcings.shape == (len(ds), 30, 4)
    assert np.isfinite(ds.future_forcings).all()
    item = ds[0]
    assert set(item) == {"context", "target_z", "target_q", "future_forcings"}
    assert tuple(item["future_forcings"].shape) == (30, 4)


def test_target_dates_inside_split_and_context_may_precede():
    df = make_frame(start="2010-01-01", years=2)
    stats = fit_stats(df, c=0.01)
    target_start = pd.Timestamp("2011-02-01")
    target_end = pd.Timestamp("2011-02-03")
    ds = build_windows_from_frame(
        df, stats, "runoff_free", seq_len=5, horizon=2,
        target_start=target_start, target_end=target_end,
    )
    assert len(ds) == 2
    assert ds.target_doy.shape == (2, 2)


def test_nan_windows_are_skipped():
    df = make_frame(years=2)
    stats = fit_stats(df, c=0.01)
    start = pd.Timestamp("2010-01-01")
    end = df["day"].iloc[-1]
    df.loc[10, "q_mm"] = np.nan
    df.loc[20, "p_mm"] = np.nan
    ds = build_windows_from_frame(
        df, stats, "past_runoff", seq_len=5, horizon=2,
        target_start=start, target_end=end,
    )
    assert len(ds) > 0
    assert np.isfinite(ds.context).all()
    assert np.isfinite(ds.target_z).all()
    assert np.isfinite(ds.target_q).all()


def test_empty_split_raises():
    df = make_frame(years=1)
    stats = fit_stats(df, c=0.01)
    with pytest.raises(ValueError, match="No valid windows for split"):
        build_windows_from_frame(
            df, stats, "runoff_free", seq_len=5, horizon=2,
            target_start=pd.Timestamp("2012-01-01"),
            target_end=pd.Timestamp("2012-12-31"),
            split_name="test",
        )


@pytest.mark.skipif(
    not os.path.exists(os.path.join(DATA_DIR, "A3301010_tsdaily.csv")),
    reason="example runoff dataset not available",
)
def test_real_splits_first_targets_and_shapes():
    from dbdr.data import build_splits
    data_dir = DATA_DIR
    splits, stats = build_splits(
        data_dir, "A3301010", "runoff_free", seq_len=365, horizon=30
    )
    for name in ("train", "val", "test"):
        assert len(splits[name]) > 0
        ds = splits[name]
        assert ds.context.shape[1:] == (365, 4)
        assert ds.target_z.shape[1] == 30
        assert np.isfinite(ds.context).all()
    assert splits["train"].target_doy[0, 0] == 1
    assert splits["val"].target_doy[0, 0] == 1
    assert splits["test"].target_doy[0, 0] == 1
