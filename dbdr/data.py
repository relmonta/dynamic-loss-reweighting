"""Data loading, split construction, and window datasets."""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


@dataclass
class DataConfig:
    data_dir: str = "data/data_hydro"
    catchment: str = "A3301010"
    input_mode: str = "runoff_free"
    seq_len: int = 365
    horizon: int = 30
    c: float = 0.01
    train_end: str = "2007-12-31"
    val_end: str = "2009-12-31"
    test_end: str = "2012-12-31"


class WindowDataset(Dataset):
    def __init__(
        self,
        context: np.ndarray,
        target_z: np.ndarray,
        target_q: np.ndarray,
        target_doy: np.ndarray,
        split_name: str = "split",
        future_forcings: Optional[np.ndarray] = None,
    ):
        self.context = np.asarray(context, dtype=np.float32)
        self.target_z = np.asarray(target_z, dtype=np.float32)
        self.target_q = np.asarray(target_q, dtype=np.float32)
        self.target_doy = np.asarray(target_doy, dtype=np.int64)
        self.split_name = split_name
        if future_forcings is None:
            horizon = self.target_z.shape[1]
            future_forcings = np.zeros(
                (self.context.shape[0], horizon, 4), dtype=np.float32
            )
        self.future_forcings = np.asarray(future_forcings, dtype=np.float32)

    def __len__(self) -> int:
        return int(self.context.shape[0])

    def __getitem__(self, idx: int):
        return {
            "context": torch.from_numpy(self.context[idx]),
            "target_z": torch.from_numpy(self.target_z[idx]),
            "target_q": torch.from_numpy(self.target_q[idx]),
            "future_forcings": torch.from_numpy(self.future_forcings[idx]),
        }


def load_catchment_csv(data_dir: str, catchment: str) -> pd.DataFrame:
    path = Path(data_dir) / f"{catchment}_tsdaily.csv"
    df = pd.read_csv(path, sep=";")
    df["day"] = pd.to_datetime(df["day"])
    for col in ("p_mm", "pet_ou_mm", "q_mm"):
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    df = df.dropna(subset=["day"]).sort_values("day").reset_index(drop=True)
    return df


def fit_stats(df: pd.DataFrame, c: float) -> dict:
    p = df["p_mm"].to_numpy(dtype=np.float64)
    pet = df["pet_ou_mm"].to_numpy(dtype=np.float64)
    q = df["q_mm"].to_numpy(dtype=np.float64)
    p_mean = float(np.nanmean(p)) if np.isfinite(p).any() else 0.0
    pet_mean = float(np.nanmean(pet)) if np.isfinite(pet).any() else 0.0
    p_std = float(np.nanstd(p, ddof=0)) if np.isfinite(p).any() else 1.0
    pet_std = float(np.nanstd(pet, ddof=0)) if np.isfinite(pet).any() else 1.0
    p_std = p_std if p_std > 1e-8 else 1.0
    pet_std = pet_std if pet_std > 1e-8 else 1.0
    z_vals = np.log(q + c)
    z_vals = z_vals[np.isfinite(z_vals)]
    mu_z = float(z_vals.mean()) if z_vals.size else 0.0
    sigma_z = float(z_vals.std(ddof=0)) if z_vals.size else 1.0
    sigma_z = sigma_z if sigma_z > 1e-8 else 1.0
    return {
        "p_mean": p_mean,
        "p_std": p_std,
        "pet_mean": pet_mean,
        "pet_std": pet_std,
        "mu_z": mu_z,
        "sigma_z": sigma_z,
        "c": float(c),
    }


def z0_value(stats: dict) -> float:
    return float((np.log(stats["c"]) - stats["mu_z"]) / stats["sigma_z"])


def _standardize_q(q: np.ndarray, stats: dict) -> np.ndarray:
    return (np.log(np.asarray(q, dtype=np.float64) + stats["c"]) - stats["mu_z"]) / stats["sigma_z"]


def build_windows_from_frame(
    df: pd.DataFrame,
    stats: dict,
    input_mode: str,
    seq_len: int = 365,
    horizon: int = 30,
    target_start: Optional[pd.Timestamp] = None,
    target_end: Optional[pd.Timestamp] = None,
    split_name: str = "split",
):
    if input_mode not in ("runoff_free", "past_runoff"):
        raise ValueError(f"Unknown input_mode: {input_mode}")
    df = df.sort_values("day").reset_index(drop=True)
    days = pd.to_datetime(df["day"]).to_numpy(dtype="datetime64[ns]")
    n = len(df)
    if n < seq_len + horizon + 1:
        raise ValueError(f"No valid windows for split {split_name}")

    p = df["p_mm"].to_numpy(dtype=np.float64)
    pet = df["pet_ou_mm"].to_numpy(dtype=np.float64)
    q = df["q_mm"].to_numpy(dtype=np.float64)

    p_std = (p - stats["p_mean"]) / stats["p_std"]
    pet_std = (pet - stats["pet_mean"]) / stats["pet_std"]
    doy = pd.DatetimeIndex(days).dayofyear.to_numpy(dtype=np.float64)
    sin_doy = np.sin(2.0 * np.pi * doy / 365.25)
    cos_doy = np.cos(2.0 * np.pi * doy / 365.25)
    z_q = _standardize_q(q, stats)
    if input_mode == "runoff_free":
        feats = np.stack([p_std, pet_std, sin_doy, cos_doy], axis=-1)
    else:
        feats = np.stack([p_std, pet_std, sin_doy, cos_doy, z_q], axis=-1)

    target_z_all = _standardize_q(q, stats)
    future_feats = np.stack([p_std, pet_std, sin_doy, cos_doy], axis=-1)
    target_start = pd.Timestamp(target_start) if target_start is not None else pd.Timestamp(days[0])
    target_end = pd.Timestamp(target_end) if target_end is not None else pd.Timestamp(days[-1])

    contexts, targets_z, targets_q, targets_doy, future_forcings = [], [], [], [], []
    for t in range(seq_len - 1, n - horizon):
        tgt_start_idx = t + 1
        tgt_end_idx = t + horizon
        tgt_start_day = pd.Timestamp(days[tgt_start_idx])
        tgt_end_day = pd.Timestamp(days[tgt_end_idx])
        if tgt_start_day < target_start or tgt_end_day > target_end:
            continue
        ctx = feats[t - seq_len + 1: t + 1]
        tgt_z = target_z_all[tgt_start_idx: tgt_end_idx + 1]
        tgt_q = q[tgt_start_idx: tgt_end_idx + 1]
        tgt_fut = future_feats[tgt_start_idx: tgt_end_idx + 1]
        if not (
            np.isfinite(ctx).all()
            and np.isfinite(tgt_z).all()
            and np.isfinite(tgt_q).all()
            and np.isfinite(tgt_fut).all()
        ):
            continue
        contexts.append(ctx.astype(np.float32))
        targets_z.append(tgt_z.astype(np.float32))
        targets_q.append(tgt_q.astype(np.float32))
        targets_doy.append(
            pd.DatetimeIndex(days[tgt_start_idx: tgt_end_idx + 1]).dayofyear.to_numpy(dtype=np.int64)
        )
        future_forcings.append(tgt_fut.astype(np.float32))

    if not contexts:
        raise ValueError(f"No valid windows for split {split_name}")

    return WindowDataset(
        np.stack(contexts, axis=0),
        np.stack(targets_z, axis=0),
        np.stack(targets_q, axis=0),
        np.stack(targets_doy, axis=0),
        split_name=split_name,
        future_forcings=np.stack(future_forcings, axis=0),
    )


def build_splits(
    data_dir: str,
    catchment: str,
    input_mode: str,
    c: float = 0.01,
    seq_len: int = 365,
    horizon: int = 30,
    train_end: str = "2007-12-31",
    val_end: str = "2009-12-31",
    test_end: str = "2012-12-31",
):
    df = load_catchment_csv(data_dir, catchment)
    train_end_ts = pd.Timestamp(train_end)
    val_end_ts = pd.Timestamp(val_end)
    test_end_ts = pd.Timestamp(test_end)
    df_train = df[df["day"] <= train_end_ts]
    stats = fit_stats(df_train, c=c)

    max_day = df["day"].max()
    splits = {
        "train": build_windows_from_frame(
            df, stats, input_mode, seq_len, horizon,
            target_start=df["day"].min(), target_end=min(train_end_ts, max_day),
            split_name="train",
        ),
        "val": build_windows_from_frame(
            df, stats, input_mode, seq_len, horizon,
            target_start=train_end_ts + pd.Timedelta(days=1),
            target_end=min(val_end_ts, max_day),
            split_name="val",
        ),
        "test": build_windows_from_frame(
            df, stats, input_mode, seq_len, horizon,
            target_start=val_end_ts + pd.Timedelta(days=1),
            target_end=min(test_end_ts, max_day),
            split_name="test",
        ),
    }
    return splits, stats
