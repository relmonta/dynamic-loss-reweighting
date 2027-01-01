"""Training engine, evaluation prediction collection, and single-run CLI."""

import argparse
import copy
import csv
import json
import os
import random
import shutil
from typing import Optional

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from dbdr.data import build_splits, z0_value
from dbdr.losses import (
    compute_loss_terms,
    predictive_median_q,
    predictive_quantile_q,
    sample_predictive_q,
)
from dbdr.metrics import compute_metrics, per_lead_metrics
from dbdr.model import RunoffLSTM
from dbdr.reweighting import make_weighting


ACTIVE_TERMS = ["nll", "mae", "spectral"]
SUPPORTED_TERMS = set(ACTIVE_TERMS) | {"pinball99", "spread"}
LOSS_SUBSETS = {
    "all": ["nll", "mae", "spectral"],
    "nll_mae": ["nll", "mae"],
    "nll_spectral": ["nll", "spectral"],
    "mae_spectral": ["mae", "spectral"],
}


def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def active_terms(loss_subset: str, configured_terms: list[str] | None = None) -> list[str]:
    if loss_subset not in LOSS_SUBSETS:
        raise ValueError(f"Unknown loss_subset: {loss_subset}")
    if configured_terms is not None:
        unknown = [t for t in configured_terms if t not in SUPPORTED_TERMS]
        if unknown:
            raise ValueError(f"Unknown configured terms: {unknown}")
    if loss_subset == "all" and configured_terms is not None:
        terms = list(configured_terms)
        if not terms:
            raise ValueError("configured_terms must be non-empty")
        return terms
    base = list(LOSS_SUBSETS[loss_subset])
    if configured_terms is not None:
        allowed = set(configured_terms)
        base = [t for t in base if t in allowed]
        if not base:
            raise ValueError(
                f"loss_subset {loss_subset} has no terms in configured_terms {configured_terms}"
            )
    return base


def _resolve_lambdas(cfg: dict, terms: list[str]) -> list[float]:
    lambdas = cfg.get("lambdas", None)
    if lambdas is None:
        return [1.0] * len(terms)
    if isinstance(lambdas, dict):
        return [float(lambdas.get(t, 1.0)) for t in terms]
    lambdas = [float(x) for x in lambdas]
    if len(lambdas) != len(terms):
        raise ValueError(
            f"lambdas length {len(lambdas)} does not match active terms {terms}"
        )
    return lambdas


def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    return str(obj)


def collect_predictions(
    model: torch.nn.Module,
    dataset,
    cfg: dict,
    stats: dict,
    zero_inflated: bool,
    device: torch.device,
    seed: int = 0,
    n_samples: int = 200,
    max_windows: Optional[int] = None,
) -> dict[str, np.ndarray]:
    model.eval()
    batch_size = int(cfg.get("training", {}).get("batch_size", 64))
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False,
        num_workers=int(cfg.get("training", {}).get("num_workers", 0)),
    )
    gen = torch.Generator(device="cpu").manual_seed(seed)
    z0 = z0_value(stats)
    use_future_forcing = bool(cfg.get("model", {}).get("use_future_forcing", False))
    q_preds, q_samps, q_trues, doys, q05s, q95s = [], [], [], [], [], []
    offset = 0
    with torch.no_grad():
        for batch in loader:
            context = batch["context"].to(device)
            if use_future_forcing:
                params_gpu = model(context, batch["future_forcings"].to(device))
            else:
                params_gpu = model(context)
            params = {k: v.detach().cpu() for k, v in params_gpu.items()}
            q_pred = predictive_median_q(params, stats, zero_inflated).numpy()
            q05 = predictive_quantile_q(
                params, stats, zero_inflated, 0.05, z0=z0
            ).numpy()
            q95 = predictive_quantile_q(
                params, stats, zero_inflated, 0.95, z0=z0
            ).numpy()
            q_samp = sample_predictive_q(
                params, stats, zero_inflated, n_samples=n_samples, generator=gen
            ).numpy()
            q_preds.append(q_pred)
            q_samps.append(q_samp)
            q_trues.append(batch["target_q"].numpy())
            q05s.append(q05)
            q95s.append(q95)
            b = context.shape[0]
            doys.append(dataset.target_doy[offset: offset + b])
            offset += b
            if max_windows is not None and offset >= max_windows:
                break
    q_pred = np.concatenate(q_preds, axis=0)
    q_samples = np.concatenate(q_samps, axis=0)
    q_true = np.concatenate(q_trues, axis=0)
    target_doy = np.concatenate(doys, axis=0)
    q05 = np.concatenate(q05s, axis=0)
    q95 = np.concatenate(q95s, axis=0)
    if max_windows is not None:
        q_pred = q_pred[:max_windows]
        q_samples = q_samples[:max_windows]
        q_true = q_true[:max_windows]
        target_doy = target_doy[:max_windows]
        q05 = q05[:max_windows]
        q95 = q95[:max_windows]
    return {
        "q_pred": q_pred,
        "q05": q05,
        "q95": q95,
        "q_samples": q_samples,
        "q_true": q_true,
        "target_doy": target_doy,
    }


def _validation_losses(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    terms: list[str],
    zero_inflated: bool,
    z0: float,
    use_future_forcing: bool = False,
) -> dict:
    model.eval()
    sums = {t: 0.0 for t in terms}
    count = 0
    with torch.no_grad():
        for batch in loader:
            context = batch["context"].to(device)
            target_z = batch["target_z"].to(device)
            target_q = batch["target_q"].to(device)
            if use_future_forcing:
                params = model(context, batch["future_forcings"].to(device))
            else:
                params = model(context)
            raw = compute_loss_terms(
                params,
                {"target_z": target_z, "target_q": target_q},
                zero_inflated,
                z0,
            )
            b = context.shape[0]
            for t in terms:
                sums[t] += float(raw[t].item()) * b
            count += b
    model.train()
    out = {t: sums[t] / max(count, 1) for t in terms}
    out["unweighted_sum"] = sum(out[t] for t in terms)
    return out


def train_one_run(cfg: dict) -> dict:
    seed = int(cfg.get("seed", 0))
    set_seed(seed)
    num_threads = cfg.get("torch_num_threads", cfg.get("training", {}).get("torch_num_threads", 1))
    if num_threads:
        torch.set_num_threads(int(num_threads))
    device = torch.device(
        cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    )
    catchment = cfg["catchment"]
    input_mode = cfg["input_mode"]
    method = cfg.get("method", "fixed")
    loss_subset = cfg.get("loss_subset", "all")
    terms = active_terms(loss_subset, cfg.get("active_terms"))
    lambdas = _resolve_lambdas(cfg, terms)
    zero_inflated = bool(cfg.get("zero_inflated", catchment == "Y0325010"))
    stress_C = float(cfg.get("stress_C", 0.0))

    data_kwargs = dict(
        data_dir=cfg["data_dir"],
        catchment=catchment,
        input_mode=input_mode,
        c=float(cfg.get("c", 0.01)),
        seq_len=int(cfg.get("seq_len", 365)),
        horizon=int(cfg.get("horizon", 30)),
        train_end=cfg.get("train_end", "2007-12-31"),
        val_end=cfg.get("val_end", "2009-12-31"),
        test_end=cfg.get("test_end", "2012-12-31"),
    )
    splits, stats = build_splits(**data_kwargs)
    z0 = z0_value(stats)
    in_features = splits["train"].context.shape[-1]

    model_cfg = cfg.get("model", {})
    use_future_forcing = bool(model_cfg.get("use_future_forcing", False))
    model = RunoffLSTM(
        in_features=in_features,
        horizon=data_kwargs["horizon"],
        hidden_size=int(model_cfg.get("hidden_size", 128)),
        zero_inflated=zero_inflated,
        hidden_layers_output=int(model_cfg.get("hidden_layers_output", 128)),
        sigma_floor=float(model_cfg.get("sigma_floor", 1e-3)),
        use_future_forcing=use_future_forcing,
    ).to(device)

    tr = cfg.get("training", {})
    batch_size = int(tr.get("batch_size", 64))
    num_workers = int(tr.get("num_workers", 0))
    max_epochs = int(tr.get("max_epochs", 100))
    patience = int(tr.get("patience", 15))
    lr = float(tr.get("lr", 1e-3))
    min_lr = float(tr.get("min_lr", 1e-5))
    weight_decay = float(tr.get("weight_decay", 0.0))
    grad_clip = float(tr.get("grad_clip", 1.0))
    num_eval_samples = int(tr.get("num_eval_samples", 200))
    eval_seed = int(tr.get("eval_seed", 0))
    trace_every = max(1, int(tr.get("trace_every_n_steps", 1)))
    tb_enabled = bool(tr.get("tensorboard", True))
    tb_every = max(1, int(tr.get("tensorboard_every_n_steps", 1)))

    rw = cfg.get("reweighting", {})
    weighting = make_weighting(
        method,
        len(terms),
        temperature=float(rw.get("temperature", 2.0)),
        window_length=int(rw.get("window_length", 100)),
        warmup_windows=int(rw.get("warmup_windows", 1)),
        eps=float(rw.get("eps", 1e-8)),
    )
    window_length = int(rw.get("window_length", 100))

    train_loader = DataLoader(
        splits["train"], batch_size=batch_size, shuffle=True,
        num_workers=num_workers,
        generator=torch.Generator().manual_seed(seed),
    )
    val_loader = DataLoader(
        splits["val"], batch_size=batch_size, shuffle=False,
        num_workers=num_workers,
    )

    optimizer = torch.optim.Adam(
        model.parameters(), lr=lr, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(max_epochs, 1), eta_min=min_lr
    )

    results_root = cfg.get("results_dir")
    if results_root is None:
        results_root = cfg.get("experiments", {}).get("results_dir", "results")
    run_id = cfg.get("run_id") or (
        f"{catchment}_{input_mode}_{method}_{loss_subset}_seed{seed}"
    )
    out_dir = cfg.get("out_dir") or os.path.join(results_root, run_id)
    os.makedirs(out_dir, exist_ok=True)
    best_ckpt_path = os.path.join(out_dir, "best.ckpt")
    last_ckpt_path = os.path.join(out_dir, "last.ckpt")
    tb_dir = os.path.join(out_dir, "tensorboard")
    tb_writer = None
    if tb_enabled:
        if os.path.isdir(tb_dir):
            shutil.rmtree(tb_dir)
        os.makedirs(tb_dir, exist_ok=True)
        from torch.utils.tensorboard import SummaryWriter
        tb_writer = SummaryWriter(log_dir=tb_dir)
    ckpt_meta = {
        "run_id": run_id,
        "catchment": catchment,
        "input_mode": input_mode,
        "method": method,
        "loss_subset": loss_subset,
        "seed": seed,
        "zero_inflated": zero_inflated,
        "terms": terms,
        "stats": stats,
    }

    def save_checkpoint(path, epoch, step, val_loss, best_val, best_epoch):
        payload = {
            "epoch": int(epoch),
            "global_step": int(step),
            "val_loss": float(val_loss),
            "best_val": float(best_val),
            "best_epoch": int(best_epoch),
            "model_state_dict": {
                k: v.detach().cpu() for k, v in model.state_dict().items()
            },
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "meta": ckpt_meta,
        }
        torch.save(payload, path)

    trace_fields = ["step", "epoch", "lr", "objective"]
    for t in terms:
        trace_fields += [f"loss_{t}", f"weighted_{t}", f"scale_{t}", f"lambda_{t}"]
    trace_rows = []
    history = []
    window_records = []
    global_step = 0
    best_val = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    patience_counter = 0
    window_step = 0
    window_sums = {t: 0.0 for t in terms}
    window_count = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        train_obj_total = 0.0
        train_raw_total = 0.0
        train_term_totals = {t: 0.0 for t in terms}
        train_batches = 0

        for batch in train_loader:
            context = batch["context"].to(device)
            target_z = batch["target_z"].to(device)
            target_q = batch["target_q"].to(device)
            if use_future_forcing:
                params = model(context, batch["future_forcings"].to(device))
            else:
                params = model(context)
            raw = compute_loss_terms(
                params,
                {"target_z": target_z, "target_q": target_q},
                zero_inflated,
                z0,
            )
            effective = dict(raw)
            if "nll" in terms and stress_C != 0.0:
                effective["nll"] = raw["nll"] + stress_C

            scales = torch.as_tensor(
                weighting.current_scales, dtype=torch.float32, device=device
            )
            lam_t = torch.as_tensor(lambdas, dtype=torch.float32, device=device)
            contributions = [
                scales[i] * lam_t[i] * effective[t]
                for i, t in enumerate(terms)
            ]
            loss = sum(contributions)
            optimizer.zero_grad()
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            b = context.shape[0]
            global_step += 1
            window_step += 1
            window_count += b
            for t in terms:
                window_sums[t] += float(effective[t].detach().item()) * b
            train_obj_total += float(loss.detach().item())
            train_raw_total += float(sum(raw[t].detach().item() for t in terms))
            for t in terms:
                train_term_totals[t] += float(raw[t].detach().item())
            train_batches += 1

            log_trace = (global_step - 1) % trace_every == 0
            log_tb = tb_writer is not None and (global_step - 1) % tb_every == 0
            if log_trace or log_tb:
                row = {
                    "step": int(global_step),
                    "epoch": int(epoch),
                    "lr": float(optimizer.param_groups[0]["lr"]),
                    "objective": float(loss.detach().item()),
                }
                for i, t in enumerate(terms):
                    row[f"loss_{t}"] = float(effective[t].detach().item())
                    row[f"weighted_{t}"] = float(contributions[i].detach().item())
                    row[f"scale_{t}"] = float(weighting.current_scales[i])
                    row[f"lambda_{t}"] = float(lambdas[i])
                if log_trace:
                    trace_rows.append(row)
                if log_tb:
                    tb_writer.add_scalar("train/objective", row["objective"], global_step)
                    tb_writer.add_scalar("train/lr", row["lr"], global_step)
                    for t in terms:
                        tb_writer.add_scalar(f"train/loss_{t}", row[f"loss_{t}"], global_step)
                        tb_writer.add_scalar(f"train/weighted_{t}", row[f"weighted_{t}"], global_step)
                        tb_writer.add_scalar(f"train/scale_{t}", row[f"scale_{t}"], global_step)
                        tb_writer.add_scalar(f"train/lambda_{t}", row[f"lambda_{t}"], global_step)

            if window_step >= window_length:
                means = np.array(
                    [window_sums[t] / max(window_count, 1) for t in terms],
                    dtype=np.float64,
                )
                weighting.close_window(means)
                hist = weighting.history[-1]
                window_records.append(
                    {
                        "step": global_step,
                        "epoch": epoch,
                        "window_means": means,
                        "scales": weighting.current_scales.copy(),
                        "d": hist.get("d"),
                        "r": hist.get("r"),
                    }
                )
                window_step = 0
                window_sums = {t: 0.0 for t in terms}
                window_count = 0

        scheduler.step()
        val_terms = _validation_losses(
            model, val_loader, device, terms, zero_inflated, z0,
            use_future_forcing=use_future_forcing,
        )
        val_loss = val_terms["unweighted_sum"]
        epoch_entry = {
            "epoch": epoch,
            "step": global_step,
            "train_objective": train_obj_total / max(train_batches, 1),
            "train_raw_sum": train_raw_total / max(train_batches, 1),
            "val_unweighted_sum": val_loss,
            "lr": float(optimizer.param_groups[0]["lr"]),
        }
        for t in terms:
            epoch_entry[f"train_{t}"] = train_term_totals[t] / max(train_batches, 1)
            epoch_entry[f"val_{t}"] = val_terms[t]
        history.append(epoch_entry)
        if tb_writer is not None:
            tb_writer.add_scalar("train/epoch_objective", epoch_entry["train_objective"], global_step)
            tb_writer.add_scalar("train/epoch_raw_sum", epoch_entry["train_raw_sum"], global_step)
            tb_writer.add_scalar("train/epoch_lr", epoch_entry["lr"], global_step)
            tb_writer.add_scalar("val/unweighted_sum", val_loss, global_step)
            for t in terms:
                tb_writer.add_scalar(f"train/epoch_{t}", epoch_entry[f"train_{t}"], global_step)
                tb_writer.add_scalar(f"val/loss_{t}", epoch_entry[f"val_{t}"], global_step)
        if np.isfinite(val_loss) and val_loss < best_val - 1e-12:
            best_val = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
            save_checkpoint(best_ckpt_path, epoch, global_step, val_loss, best_val, best_epoch)
        else:
            patience_counter += 1
        save_checkpoint(last_ckpt_path, epoch, global_step, val_loss, best_val, best_epoch)
        if patience_counter >= patience:
            break

    model.load_state_dict(best_state)
    model.to(device)

    eval_splits = cfg.get("eval_splits", ["val", "test"])
    if isinstance(eval_splits, str):
        eval_splits = [eval_splits]
    max_eval_windows = cfg.get("max_eval_windows", None)
    metrics_by_split = {}
    per_lead_by_split = {}
    predictions = {}
    for split_name in eval_splits:
        if split_name not in splits:
            raise ValueError(f"Unknown eval split: {split_name}")
        preds = collect_predictions(
            model, splits[split_name], cfg, stats, zero_inflated, device,
            seed=eval_seed, n_samples=num_eval_samples,
            max_windows=max_eval_windows,
        )
        metrics_by_split[split_name] = compute_metrics(
            preds["q_pred"], preds["q_samples"], preds["q_true"]
        )
        per_lead_by_split[split_name] = per_lead_metrics(
            preds["q_pred"], preds["q_samples"], preds["q_true"]
        )
        predictions[split_name] = preds

    n_terms = len(terms)
    if window_records:
        win_means = np.stack([r["window_means"] for r in window_records])
        win_scales = np.stack([r["scales"] for r in window_records])
        win_steps = np.array([r["step"] for r in window_records], dtype=np.int64)
        win_epochs = np.array([r["epoch"] for r in window_records], dtype=np.int64)
        d_arr = np.full((len(window_records), n_terms), np.nan)
        r_arr = np.full((len(window_records), n_terms), np.nan)
        for i, rec in enumerate(window_records):
            if rec["d"] is not None:
                d_arr[i] = rec["d"]
            if rec["r"] is not None:
                r_arr[i] = rec["r"]
    else:
        win_means = np.zeros((0, n_terms))
        win_scales = np.zeros((0, n_terms))
        win_steps = np.zeros((0,), dtype=np.int64)
        win_epochs = np.zeros((0,), dtype=np.int64)
        d_arr = np.zeros((0, n_terms))
        r_arr = np.zeros((0, n_terms))
    windows = {
        "window_means": win_means,
        "scales": win_scales,
        "steps": win_steps,
        "epochs": win_epochs,
        "d": d_arr,
        "r": r_arr,
    }
    if "nll" in terms and len(win_means) > 0:
        nll_idx = terms.index("nll")
        nll_means = win_means[:, nll_idx]
        windows["realized_nll_positive_fraction"] = float(np.mean(nll_means > 0))
        windows["realized_nll_negative_fraction"] = float(np.mean(nll_means < 0))
        windows["realized_nll_zero_fraction"] = float(np.mean(nll_means == 0))
    else:
        windows["realized_nll_positive_fraction"] = float("nan")
        windows["realized_nll_negative_fraction"] = float("nan")
        windows["realized_nll_zero_fraction"] = float("nan")

    cfg_to_save = dict(cfg)
    cfg_to_save["run_id"] = run_id
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(cfg_to_save, f, indent=2, default=_json_default)
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(metrics_by_split, f, indent=2, default=_json_default)
    with open(os.path.join(out_dir, "per_lead.json"), "w") as f:
        json.dump(per_lead_by_split, f, indent=2, default=_json_default)
    with open(os.path.join(out_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=2, default=_json_default)
    if tb_writer is not None:
        for split_name, split_metrics in metrics_by_split.items():
            for metric_name, metric_val in split_metrics.items():
                if np.isfinite(metric_val):
                    tb_writer.add_scalar(
                        f"{split_name}/{metric_name}", float(metric_val), global_step
                    )
        tb_writer.flush()
        tb_writer.close()

    trace_path = os.path.join(out_dir, "trace.csv")
    with open(trace_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=trace_fields)
        writer.writeheader()
        writer.writerows(trace_rows)
    np.savez(os.path.join(out_dir, "windows.npz"), **windows)
    pred_save = {}
    for split_name, preds in predictions.items():
        for key, arr in preds.items():
            pred_save[f"{split_name}_{key}"] = arr
    np.savez(os.path.join(out_dir, "predictions.npz"), **pred_save)

    return {
        "run_id": run_id,
        "output_dir": out_dir,
        "metrics_test": metrics_by_split.get("test", {}),
        "per_lead_test": per_lead_by_split.get("test", {}),
        "metrics_val": metrics_by_split.get("val", {}),
        "per_lead_val": per_lead_by_split.get("val", {}),
        "metrics": metrics_by_split,
        "per_lead": per_lead_by_split,
        "history": history,
        "windows": windows,
        "best_epoch": best_epoch,
        "best_val": best_val,
        "checkpoint_best": best_ckpt_path,
        "checkpoint_last": last_ckpt_path,
        "trace_path": trace_path,
        "tensorboard_dir": tb_dir if tb_enabled else None,
    }


def _apply_cli_overrides(cfg: dict, args) -> dict:
    for key in ("catchment", "input_mode", "method", "loss_subset", "run_id", "out_dir", "device"):
        val = getattr(args, key, None)
        if val is not None:
            cfg[key] = val
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.T is not None:
        cfg.setdefault("reweighting", {})["temperature"] = args.T
    if args.window_length is not None:
        cfg.setdefault("reweighting", {})["window_length"] = args.window_length
    if args.warmup_windows is not None:
        cfg.setdefault("reweighting", {})["warmup_windows"] = args.warmup_windows
    if args.stress_C is not None:
        cfg["stress_C"] = args.stress_C
    if args.lambdas is not None:
        cfg["lambdas"] = args.lambdas
    if args.max_epochs is not None:
        cfg.setdefault("training", {})["max_epochs"] = args.max_epochs
    if args.patience is not None:
        cfg.setdefault("training", {})["patience"] = args.patience
    if args.eval_splits is not None:
        cfg["eval_splits"] = args.eval_splits
    if args.max_eval_windows is not None:
        cfg["max_eval_windows"] = args.max_eval_windows
    return cfg


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--catchment", default=None)
    parser.add_argument("--input_mode", default=None)
    parser.add_argument("--method", default=None)
    parser.add_argument("--loss_subset", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--T", type=float, default=None)
    parser.add_argument("--window_length", type=int, default=None)
    parser.add_argument("--warmup_windows", type=int, default=None)
    parser.add_argument("--stress_C", type=float, default=None)
    parser.add_argument("--lambdas", type=float, nargs="+", default=None)
    parser.add_argument("--max_epochs", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--eval_splits", nargs="+", default=None)
    parser.add_argument("--max_eval_windows", type=int, default=None)
    parser.add_argument("--run_id", default=None)
    parser.add_argument("--out_dir", default=None)
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    cfg = _apply_cli_overrides(cfg, args)
    res = train_one_run(cfg)
    print(json.dumps({k: res[k] for k in ("run_id", "output_dir", "best_epoch")}, indent=2))


if __name__ == "__main__":
    main()
