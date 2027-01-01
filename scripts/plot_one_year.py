"""Plot a one-year sequence of predictions vs reference using analytic sigma intervals."""

import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from dbdr.data import build_splits, z0_value
from dbdr.losses import predictive_median_q, predictive_quantile_q
from dbdr.metrics import kge, nse, high_flow_bias
from dbdr.model import RunoffLSTM
from dbdr.train import load_config


def predict_analytic(model, dataset, cfg, stats, device="cpu"):
    model.eval()
    loader = DataLoader(
        dataset,
        batch_size=int(cfg.get("training", {}).get("batch_size", 64)),
        shuffle=False,
        num_workers=0,
    )
    zero_inflated = bool(cfg.get("zero_inflated", cfg["catchment"] == "Y0325010"))
    use_future_forcing = bool(cfg.get("model", {}).get("use_future_forcing", False))
    z0 = z0_value(stats)
    preds, q05s, q95s, trues = [], [], [], []
    with torch.no_grad():
        for batch in loader:
            if use_future_forcing:
                out = model(
                    batch["context"].to(device),
                    batch["future_forcings"].to(device),
                )
            else:
                out = model(batch["context"].to(device))
            params = {k: v.detach().cpu() for k, v in out.items()}
            preds.append(predictive_median_q(params, stats, zero_inflated).numpy())
            q05s.append(
                predictive_quantile_q(params, stats, zero_inflated, 0.05, z0=z0).numpy()
            )
            q95s.append(
                predictive_quantile_q(params, stats, zero_inflated, 0.95, z0=z0).numpy()
            )
            trues.append(batch["target_q"].numpy())
    return (
        np.concatenate(preds, axis=0)[:, 0],
        np.concatenate(q05s, axis=0)[:, 0],
        np.concatenate(q95s, axis=0)[:, 0],
        np.concatenate(trues, axis=0)[:, 0],
    )


def plot_one_year(
    results_dir,
    catchments,
    mode,
    method,
    seed,
    start_date,
    days,
    out_path,
    csv_path,
    title=None,
):
    rows = []
    fig, axes = plt.subplots(
        len(catchments), 1, figsize=(13, 3.6 * len(catchments)), squeeze=False
    )
    for ax, catchment in zip(axes[:, 0], catchments):
        run_dir = os.path.join(
            results_dir,
            f"main_{catchment}_{mode}_{method}_seed{seed}",
        )
        with open(os.path.join(run_dir, "config.json")) as f:
            cfg = json.load(f)
        ckpt = torch.load(
            os.path.join(run_dir, "best.ckpt"),
            map_location="cpu",
            weights_only=False,
        )
        splits, stats = build_splits(
            data_dir=cfg["data_dir"],
            catchment=cfg["catchment"],
            input_mode=cfg["input_mode"],
            c=float(cfg.get("c", 0.01)),
            seq_len=int(cfg.get("seq_len", 365)),
            horizon=int(cfg.get("horizon", 1)),
            train_end=cfg.get("train_end", "2007-12-31"),
            val_end=cfg.get("val_end", "2009-12-31"),
            test_end=cfg.get("test_end", "2012-12-31"),
        )
        model_cfg = cfg.get("model", {})
        model = RunoffLSTM(
            in_features=splits["test"].context.shape[-1],
            horizon=splits["test"].target_z.shape[1],
            hidden_size=int(model_cfg.get("hidden_size", 128)),
            hidden_layers_output=int(model_cfg.get("hidden_layers_output", 128)),
            sigma_floor=float(model_cfg.get("sigma_floor", 1e-3)),
            zero_inflated=bool(cfg.get("zero_inflated", catchment == "Y0325010")),
            use_future_forcing=bool(model_cfg.get("use_future_forcing", False)),
        )
        model.load_state_dict(ckpt["model_state_dict"])
        qpred, q05, q95, qtrue = predict_analytic(model, splits["test"], cfg, stats)
        test_start = pd.Timestamp(cfg.get("val_end", "2009-12-31")) + pd.Timedelta(days=1)
        offset = (pd.Timestamp(start_date) - test_start).days
        sl = slice(max(offset, 0), max(offset, 0) + int(days))
        qpred, q05, q95, qtrue = qpred[sl], q05[sl], q95[sl], qtrue[sl]
        dates = pd.date_range(start_date, periods=len(qtrue), freq="D")
        print(
            f"{catchment}: NSE={nse(qpred, qtrue):.4f} "
            f"KGE={kge(qpred, qtrue):.4f} "
            f"high_flow_bias={high_flow_bias(qpred, qtrue):.4f} "
            f"coverage90={np.mean((qtrue >= q05) & (qtrue <= q95)):.4f}"
        )
        for dt, ref, pred, lo, hi in zip(dates, qtrue, qpred, q05, q95):
            rows.append({
                "catchment": catchment,
                "date": dt.strftime("%Y-%m-%d"),
                "q_reference_mm": float(ref),
                "q_pred_mm": float(pred),
                "q05_mm": float(lo),
                "q95_mm": float(hi),
            })
        ax.fill_between(
            dates, q05, q95, color="tab:blue", alpha=0.18,
            label="90% predictive interval (analytic sigma)",
        )
        ax.plot(dates, qtrue, color="black", linewidth=1.2, label="Reference")
        ax.plot(dates, qpred, color="tab:blue", linewidth=1.1, label="Prediction (median)")
        ax.set_title(f"{catchment} / {mode} / {method} / seed {seed} / {start_date[:4]}")
        ax.set_ylabel("Runoff (mm/day)")
        ax.grid(alpha=0.25)
        ax.legend(loc="upper right", fontsize=8)
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    axes[-1, 0].set_xlabel(start_date[:4])
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    if csv_path:
        os.makedirs(os.path.dirname(csv_path), exist_ok=True)
        pd.DataFrame(rows).to_csv(csv_path, index=False)
    print(f"wrote {out_path}")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results_oneday_pinball99")
    parser.add_argument("--catchments", nargs="+", default=["A3301010", "A6731220"])
    parser.add_argument("--mode", default="past_runoff")
    parser.add_argument("--method", default="proposed_beta0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--start-date", default="2010-01-01")
    parser.add_argument("--days", type=int, default=365)
    parser.add_argument("--out", default=None)
    parser.add_argument("--csv", default=None)
    parser.add_argument("--title", default="One-year prediction sequence vs reference")
    args = parser.parse_args(argv)
    out = args.out or os.path.join(
        args.results_dir, "aggregate", "figures",
        f"prediction_{args.days}d_{args.method}_seed{args.seed}.png",
    )
    csv = args.csv or os.path.join(
        args.results_dir, "aggregate",
        f"prediction_{args.days}d_{args.method}_seed{args.seed}.csv",
    )
    plot_one_year(
        args.results_dir, args.catchments, args.mode, args.method, args.seed,
        args.start_date, args.days, out, csv, title=args.title,
    )


if __name__ == "__main__":
    main()
