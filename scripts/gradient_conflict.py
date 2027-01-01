"""Measure gradient conflict between NLL and the other active loss terms."""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from dbdr.aggregate import collect_results
from dbdr.data import build_splits, z0_value
from dbdr.diagnostics import gradient_cosine
from dbdr.losses import compute_loss_terms
from dbdr.model import RunoffLSTM
from dbdr.train import active_terms


def _load_model(run_dir: str, splits: dict, cfg: dict):
    checkpoint = torch.load(
        os.path.join(run_dir, "best.ckpt"),
        map_location="cpu",
        weights_only=False,
    )
    model_cfg = cfg.get("model", {})
    catchment = cfg["catchment"]
    model = RunoffLSTM(
        in_features=splits["train"].context.shape[-1],
        horizon=splits["train"].target_z.shape[1],
        hidden_size=int(model_cfg.get("hidden_size", 128)),
        hidden_layers_output=int(model_cfg.get("hidden_layers_output", 128)),
        sigma_floor=float(model_cfg.get("sigma_floor", 1e-3)),
        zero_inflated=bool(cfg.get("zero_inflated", catchment == "Y0325010")),
        use_future_forcing=bool(model_cfg.get("use_future_forcing", False)),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results_oneday_2loss")
    parser.add_argument("--out", default=None)
    parser.add_argument("--methods", nargs="+", default=["proposed_beta0", "proposed_beta05"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--batches", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args(argv)

    out_path = args.out or os.path.join(
        args.results_dir, "aggregate", "gradient_conflict.csv"
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    rows = []
    runs = collect_results(args.results_dir)
    if len(runs):
        runs = runs[
            (runs["experiment"] == "main")
            & (runs["method"].isin(args.methods))
            & (runs["seed"].isin(args.seeds))
        ]
    split_cache = {}
    for _, run in runs.iterrows():
        run_dir = run["output_dir"]
        cfg_path = os.path.join(run_dir, "config.json")
        ckpt_path = os.path.join(run_dir, "best.ckpt")
        if not (os.path.exists(cfg_path) and os.path.exists(ckpt_path)):
            continue
        with open(cfg_path) as f:
            cfg = json.load(f)
        terms = active_terms(cfg.get("loss_subset", "all"), cfg.get("active_terms"))
        if "nll" not in terms or len(terms) < 2:
            continue
        cache_key = (
            cfg["data_dir"], cfg["catchment"], cfg["input_mode"],
            cfg.get("c", 0.01), cfg.get("seq_len", 365),
            cfg.get("horizon", 1), cfg.get("train_end", "2007-12-31"),
            cfg.get("val_end", "2009-12-31"), cfg.get("test_end", "2012-12-31"),
        )
        if cache_key not in split_cache:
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
            split_cache[cache_key] = (splits, stats)
        splits, stats = split_cache[cache_key]
        ds = splits["train"]
        z0 = z0_value(stats)
        model = _load_model(run_dir, splits, cfg)
        zero_inflated = bool(cfg.get("zero_inflated", cfg["catchment"] == "Y0325010"))
        use_future_forcing = bool(cfg.get("model", {}).get("use_future_forcing", False))
        params = [p for p in model.parameters() if p.requires_grad]
        cosines = {t: [] for t in terms if t != "nll"}
        for batch_idx in range(int(args.batches)):
            rng = np.random.default_rng(
                int(run["seed"]) * 1000 + batch_idx
            )
            n = min(int(args.batch_size), len(ds))
            idx = rng.choice(len(ds), size=n, replace=False)
            context = torch.tensor(ds.context[idx], dtype=torch.float32)
            target_z = torch.tensor(ds.target_z[idx], dtype=torch.float32)
            target_q = torch.tensor(ds.target_q[idx], dtype=torch.float32)
            model.zero_grad()
            if use_future_forcing:
                future = torch.tensor(ds.future_forcings[idx], dtype=torch.float32)
                out = model(context, future)
            else:
                out = model(context)
            raw = compute_loss_terms(
                out,
                {"target_z": target_z, "target_q": target_q},
                zero_inflated,
                z0,
            )
            for term in cosines:
                cosines[term].append(
                    gradient_cosine(raw["nll"], raw[term], params)
                )
        for term, vals in cosines.items():
            if not vals:
                continue
            rows.append({
                "catchment": cfg["catchment"],
                "input_mode": cfg["input_mode"],
                "method": cfg["method"],
                "seed": int(cfg["seed"]),
                "active_term": term,
                "cosine": float(np.mean(vals)),
            })
    out_df = pd.DataFrame(
        rows,
        columns=[
            "catchment", "input_mode", "method", "seed",
            "active_term", "cosine",
        ],
    )
    out_df.to_csv(out_path, index=False)
    print(f"Wrote gradient conflict diagnostics to {out_path}")


if __name__ == "__main__":
    main()
