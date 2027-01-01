"""Evaluation metrics and climatology baseline."""

from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch

from dbdr.data import build_splits, load_catchment_csv
from dbdr.losses import predictive_median_q, sample_predictive_q


def nse(q_pred: np.ndarray, q_true: np.ndarray) -> float:
    pred = np.asarray(q_pred, dtype=np.float64).ravel()
    true = np.asarray(q_true, dtype=np.float64).ravel()
    denom = np.sum((true - true.mean()) ** 2)
    if denom < 1e-12:
        return float("nan")
    return float(1.0 - np.sum((true - pred) ** 2) / denom)


def kge(q_pred: np.ndarray, q_true: np.ndarray) -> float:
    pred = np.asarray(q_pred, dtype=np.float64).ravel()
    true = np.asarray(q_true, dtype=np.float64).ravel()
    eps = 1e-8
    pm, tm = pred.mean(), true.mean()
    ps, ts = pred.std(), true.std()
    cov = np.mean((pred - pm) * (true - tm))
    corr = cov / (ps * ts + eps)
    alpha = ps / (ts + eps)
    beta = pm / (tm + eps) if abs(tm) > eps else float("nan")
    if not np.isfinite(beta):
        return float("nan")
    return float(1.0 - np.sqrt((corr - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2))


def empirical_crps(samples: np.ndarray, q_true: np.ndarray) -> float:
    arr = np.asarray(samples, dtype=np.float64)
    true = np.asarray(q_true, dtype=np.float64)
    s = arr.shape[-1]
    xs = np.sort(arr.reshape(-1, s), axis=-1)
    y = true.reshape(-1)
    term1 = np.mean(np.abs(xs - y[:, None]), axis=-1)
    idx = np.arange(s, dtype=np.float64)
    weights = 2.0 * idx - s + 1.0
    term2 = 2.0 * np.sum(xs * weights[None, :], axis=-1) / (s * s)
    return float(np.mean(term1 - 0.5 * term2))


def coverage(samples: np.ndarray, q_true: np.ndarray, level: float = 0.9) -> float:
    arr = np.asarray(samples, dtype=np.float64)
    true = np.asarray(q_true, dtype=np.float64)
    s = arr.shape[-1]
    xs = arr.reshape(-1, s)
    y = true.reshape(-1)
    lo_q = (1.0 - level) / 2.0
    hi_q = 1.0 - lo_q
    lo = np.quantile(xs, lo_q, axis=-1)
    hi = np.quantile(xs, hi_q, axis=-1)
    inside = (y >= lo) & (y <= hi)
    return float(np.mean(inside))


def high_flow_bias(
    q_pred: np.ndarray, q_true: np.ndarray, quantile: float = 0.98
) -> float:
    pred = np.asarray(q_pred, dtype=np.float64).ravel()
    true = np.asarray(q_true, dtype=np.float64).ravel()
    thresh = np.quantile(true, quantile)
    mask = true >= thresh
    if not mask.any():
        return float("nan")
    return float(np.mean(pred[mask] - true[mask]))


def persistence_metrics(q_today: np.ndarray, q_true: np.ndarray) -> Dict[str, float]:
    """Deterministic persistence baseline (tomorrow equals today).

    Only point metrics are defined; CRPS and predictive-interval coverage are
    intentionally omitted because persistence has no predictive distribution.
    """
    today = np.asarray(q_today, dtype=np.float64)
    true = np.asarray(q_true, dtype=np.float64)
    if today.ndim == 1:
        today = today[:, None]
    pred = np.repeat(today, true.shape[1], axis=1)
    return {
        "nse": nse(pred, true),
        "kge": kge(pred, true),
        "high_flow_bias": high_flow_bias(pred, true),
    }


def compute_metrics(
    q_pred: np.ndarray, q_samples: np.ndarray, q_true: np.ndarray
) -> Dict[str, float]:
    pred = np.asarray(q_pred, dtype=np.float64)
    samples = np.asarray(q_samples, dtype=np.float64)
    true = np.asarray(q_true, dtype=np.float64)
    # Accept either 1-D point arrays with (N,S) samples or (N,H)/(N,H,S) arrays.
    if samples.ndim == pred.ndim + 1:
        samples_flat = samples.reshape(-1, samples.shape[-1])
    else:
        samples_flat = samples
    pred_flat = pred.reshape(-1)
    true_flat = true.reshape(-1)
    return {
        "nse": nse(pred_flat, true_flat),
        "kge": kge(pred_flat, true_flat),
        "crps": empirical_crps(samples_flat, true_flat),
        "coverage90": coverage(samples_flat, true_flat, level=0.9),
        "high_flow_bias": high_flow_bias(pred_flat, true_flat),
    }


def per_lead_metrics(
    q_pred: np.ndarray, q_samples: np.ndarray, q_true: np.ndarray
) -> Dict[str, list]:
    pred = np.asarray(q_pred, dtype=np.float64)
    samples = np.asarray(q_samples, dtype=np.float64)
    true = np.asarray(q_true, dtype=np.float64)
    if pred.ndim == 1:
        pred = pred[:, None]
        true = true[:, None]
        samples = samples[:, None, :]
    horizon = pred.shape[1]
    out = {k: [] for k in ("nse", "kge", "crps", "coverage90", "high_flow_bias")}
    for h in range(horizon):
        m = compute_metrics(
            pred[:, h:h + 1], samples[:, h:h + 1, :], true[:, h:h + 1]
        )
        for k in out:
            out[k].append(m[k])
    return out


def _to_torch_params(params: dict) -> dict[str, torch.Tensor]:
    out = {}
    for k, v in params.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.detach().cpu()
        else:
            out[k] = torch.as_tensor(v, dtype=torch.float32)
    return out


def evaluate_model_outputs(
    params: dict,
    target_q: np.ndarray,
    stats: dict,
    zero_inflated: bool,
    n_samples: int = 200,
    seed: int = 0,
) -> Tuple[Dict[str, float], Dict[str, list]]:
    p = _to_torch_params(params)
    with torch.no_grad():
        q_pred = predictive_median_q(p, stats, zero_inflated).numpy()
        gen = torch.Generator(device="cpu").manual_seed(seed)
        q_samples = sample_predictive_q(
            p, stats, zero_inflated, n_samples=n_samples, generator=gen
        ).numpy()
    q_true = np.asarray(target_q, dtype=np.float64)
    overall = compute_metrics(q_pred, q_samples, q_true)
    per_lead = per_lead_metrics(q_pred, q_samples, q_true)
    return overall, per_lead


def climatology_baseline(
    train_q_by_doy: dict,
    target_q: np.ndarray,
    target_doy: np.ndarray,
    n_samples: int = 200,
    seed: int = 0,
) -> Tuple[Dict[str, float], Dict[str, list]]:
    target_q = np.asarray(target_q, dtype=np.float64)
    target_doy = np.asarray(target_doy)
    all_train = np.concatenate(
        [np.asarray(v, dtype=np.float64) for v in train_q_by_doy.values()
         if len(v) > 0]
    )
    rng = np.random.default_rng(seed)
    n, h = target_q.shape
    q_pred = np.zeros((n, h), dtype=np.float64)
    q_samples = np.zeros((n, h, n_samples), dtype=np.float64)
    for i in range(n):
        for j in range(h):
            vals = train_q_by_doy.get(int(target_doy[i, j]))
            if vals is None or len(vals) == 0:
                vals = all_train
            vals = np.asarray(vals, dtype=np.float64)
            q_pred[i, j] = np.median(vals)
            q_samples[i, j, :] = rng.choice(vals, size=n_samples, replace=True)
    overall = compute_metrics(q_pred, q_samples, target_q)
    per_lead = per_lead_metrics(q_pred, q_samples, target_q)
    return overall, per_lead


def evaluate_climatology(
    data_dir: str,
    catchment: str,
    c: float = 0.01,
    n_samples: int = 200,
    seed: int = 0,
    train_end: str = "2007-12-31",
    val_end: str = "2009-12-31",
    test_end: str = "2012-12-31",
    input_mode: str = "runoff_free",
    seq_len: int = 365,
    horizon: int = 30,
) -> dict:
    df = load_catchment_csv(data_dir, catchment)
    train_end_ts = pd.Timestamp(train_end)
    df_train = df[df["day"] <= train_end_ts]
    train_q_by_doy: dict[int, np.ndarray] = {}
    for doy, group in df_train.groupby(df_train["day"].dt.dayofyear):
        vals = group["q_mm"].to_numpy(dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        train_q_by_doy[int(doy)] = vals
    splits, _ = build_splits(
        data_dir, catchment, input_mode, c=c,
        seq_len=seq_len, horizon=horizon,
        train_end=train_end, val_end=val_end, test_end=test_end,
    )
    test_ds = splits["test"]
    overall, per_lead = climatology_baseline(
        train_q_by_doy, test_ds.target_q, test_ds.target_doy,
        n_samples=n_samples, seed=seed,
    )
    return {
        "metrics": overall,
        "per_lead": per_lead,
        "n_windows": int(len(test_ds)),
        "input_mode": input_mode,
    }
