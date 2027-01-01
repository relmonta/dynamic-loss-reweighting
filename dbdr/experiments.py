"""Experiment drivers: sensitivity, sign stress, subsets, main, pilot, climatology."""

import argparse
import copy
import fcntl
import json
import os

import numpy as np

from dbdr.metrics import evaluate_climatology
from dbdr.train import active_terms, load_config, train_one_run


METHODS_FULL = ["proposed_beta0", "proposed_beta05"]
ADAPTIVE_METHODS = ["proposed_beta0", "proposed_beta05"]
SUBSET_PAIRS = ["nll_mae", "nll_spectral", "mae_spectral"]



def _locked_update_json(path: str, updates: dict) -> dict:
    """Merge updates into a JSON object file under an exclusive file lock."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    lock_path = path + ".lock"
    with open(lock_path, "w") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        existing = {}
        if os.path.exists(path):
            try:
                with open(path) as f:
                    existing = json.load(f)
            except (OSError, json.JSONDecodeError):
                existing = {}
        if not isinstance(existing, dict):
            existing = {}
        existing.update(updates)
        tmp_path = f"{path}.tmp.{os.getpid()}"
        with open(tmp_path, "w") as f:
            json.dump(existing, f, indent=2)
        os.replace(tmp_path, path)
        fcntl.flock(lock_file, fcntl.LOCK_UN)
    return existing


def _results_dir(cfg: dict) -> str:
    return cfg.get("results_dir") or cfg.get("experiments", {}).get("results_dir", "results")


def _selected_key(catchment: str, input_mode: str, method: str) -> str:
    return f"{catchment}|{input_mode}|{method}"


def _stress_key(catchment: str, input_mode: str) -> str:
    return f"{catchment}|{input_mode}"


def sign_stress_constants(nll_means: np.ndarray, margin_fraction: float = 0.5) -> dict:
    means = np.asarray(nll_means, dtype=np.float64)
    lo = float(np.min(means))
    hi = float(np.max(means))
    rng = hi - lo + 1e-8
    margin = margin_fraction * rng
    return {
        "C_pos": float(-lo + margin),
        "C_neg": float(-hi - margin),
        "C_zero": float(-np.median(means)),
    }


def sign_fractions(values: np.ndarray) -> dict:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"positive": float("nan"), "negative": float("nan"), "zero": float("nan")}
    return {
        "positive": float(np.mean(arr > 0.0)),
        "negative": float(np.mean(arr < 0.0)),
        "zero": float(np.mean(arr == 0.0)),
    }


def run_sensitivity(cfg_base: dict, catchments: list[str], modes: list[str], seed: int = 0) -> dict:
    results_dir = _results_dir(cfg_base)
    sens = cfg_base.get("sensitivity", {})
    temperatures = sens.get("temperatures", [0.1, 0.5, 2.0])
    windows = sens.get("window_lengths", [50, 100, 200])
    methods = sens.get("methods", ADAPTIVE_METHODS)
    selected = {}
    for catchment in catchments:
        for mode in modes:
            for method in methods:
                best = None
                for temperature in temperatures:
                    for wl in windows:
                        cfg = copy.deepcopy(cfg_base)
                        cfg.update(
                            catchment=catchment,
                            input_mode=mode,
                            method=method,
                            loss_subset="all",
                            seed=int(seed),
                        )
                        cfg.setdefault("reweighting", {})
                        cfg["reweighting"]["temperature"] = float(temperature)
                        cfg["reweighting"]["window_length"] = int(wl)
                        cfg["eval_splits"] = ["val"]
                        cfg["run_id"] = (
                            f"sens_{catchment}_{mode}_{method}"
                            f"_T{temperature}_w{wl}_seed{seed}"
                        )
                        res = train_one_run(cfg)
                        val_crps = float(
                            res.get("metrics_val", {}).get("crps", float("nan"))
                        )
                        cand = {
                            "T": float(temperature),
                            "window_length": int(wl),
                            "val_crps": val_crps,
                            "run_id": cfg["run_id"],
                        }
                        if best is None or (
                            np.isfinite(val_crps)
                            and (
                                not np.isfinite(best["val_crps"])
                                or val_crps < best["val_crps"]
                            )
                        ):
                            best = cand
                selected[_selected_key(catchment, mode, method)] = best
    out_dir = os.path.join(results_dir, "sensitivity")
    os.makedirs(out_dir, exist_ok=True)
    _locked_update_json(os.path.join(out_dir, "selected.json"), selected)
    return selected


def run_sign_stress(
    cfg_base: dict,
    catchments: list[str],
    modes: list[str],
    main_selected: dict,
    n_seeds: int = 5,
) -> dict:
    results_dir = _results_dir(cfg_base)
    exp_cfg = cfg_base.get("experiments", {}).get("sign_stress", {})
    pilot_seed = int(exp_cfg.get("pilot_seed", 0))
    pilot_wl = int(exp_cfg.get("pilot_window_length", 100))
    margin_fraction = float(exp_cfg.get("margin_fraction", 0.5))
    terms = active_terms("all", cfg_base.get("active_terms"))
    nll_idx = terms.index("nll")
    summary = {}
    for catchment in catchments:
        for mode in modes:
            pilot_cfg = copy.deepcopy(cfg_base)
            pilot_cfg.update(
                catchment=catchment,
                input_mode=mode,
                method="fixed",
                loss_subset="all",
                seed=pilot_seed,
            )
            pilot_cfg.setdefault("reweighting", {})
            pilot_cfg["reweighting"]["window_length"] = pilot_wl
            pilot_cfg["eval_splits"] = ["val"]
            pilot_cfg["run_id"] = f"stress_pilot_{catchment}_{mode}_seed{pilot_seed}"
            pilot_res = train_one_run(pilot_cfg)
            wm = np.asarray(pilot_res["windows"]["window_means"], dtype=np.float64)
            nll_means = wm[:, nll_idx] if wm.size else np.array([])
            constants = sign_stress_constants(nll_means, margin_fraction)
            entry = {
                "constants": constants,
                "pilot_nll_means": nll_means.tolist(),
                "pilot_run_id": pilot_cfg["run_id"],
                "runs": {},
            }
            for stress_name in ("positive", "zero", "negative"):
                c_key = {"positive": "C_pos", "zero": "C_zero", "negative": "C_neg"}[stress_name]
                C = constants[c_key]
                entry["runs"][stress_name] = {}
                for method in ["proposed_beta0", "proposed_beta05"]:
                    entry["runs"][stress_name][method] = []
                    if method in ADAPTIVE_METHODS:
                        sel = main_selected.get(
                            _selected_key(catchment, mode, method), {}
                        )
                        temperature = float(sel.get("T", 2.0))
                        window_length = int(sel.get("window_length", 100))
                    else:
                        temperature = 2.0
                        window_length = 100
                    for seed in range(int(n_seeds)):
                        cfg = copy.deepcopy(cfg_base)
                        cfg.update(
                            catchment=catchment,
                            input_mode=mode,
                            method=method,
                            loss_subset="all",
                            seed=int(seed),
                            stress_C=float(C),
                        )
                        cfg.setdefault("reweighting", {})
                        cfg["reweighting"]["temperature"] = temperature
                        cfg["reweighting"]["window_length"] = window_length
                        cfg["eval_splits"] = ["val", "test"]
                        cfg["run_id"] = (
                            f"stress_{stress_name}_{catchment}_{mode}"
                            f"_{method}_seed{seed}"
                        )
                        res = train_one_run(cfg)
                        rwm = np.asarray(
                            res.get("windows", {}).get(
                                "window_means", np.zeros((0, len(terms)))
                            ),
                            dtype=np.float64,
                        )
                        rnll = (
                            rwm[:, nll_idx]
                            if rwm.size
                            else np.array([])
                        )
                        entry["runs"][stress_name][method].append(
                            {
                                "seed": int(seed),
                                "C": float(C),
                                "run_id": cfg["run_id"],
                                "output_dir": res.get("output_dir", ""),
                                "realized_sign_fractions": sign_fractions(rnll),
                                "metrics_val": res.get("metrics_val", {}),
                                "metrics_test": res.get("metrics_test", {}),
                            }
                        )
            summary[_stress_key(catchment, mode)] = entry
    out_dir = os.path.join(results_dir, "stress")
    os.makedirs(out_dir, exist_ok=True)
    _locked_update_json(os.path.join(out_dir, "summary.json"), summary)
    return summary


def _adaptive_sel(main_selected: dict, catchment: str, mode: str, method: str) -> tuple:
    sel = main_selected.get(_selected_key(catchment, mode, method), {})
    return float(sel.get("T", 2.0)), int(sel.get("window_length", 100))


def run_main(
    cfg_base: dict,
    catchments: list[str],
    modes: list[str],
    n_seeds: int = 5,
) -> list[dict]:
    results_dir = _results_dir(cfg_base)
    selected_path = os.path.join(results_dir, "sensitivity", "selected.json")
    if not os.path.exists(selected_path):
        raise FileNotFoundError(
            f"Sensitivity selection not found: {selected_path}. Run sensitivity first."
        )
    with open(selected_path) as f:
        main_selected = json.load(f)
    runs = []
    for catchment in catchments:
        for mode in modes:
            for method in METHODS_FULL:
                if method in ADAPTIVE_METHODS:
                    temperature, window_length = _adaptive_sel(
                        main_selected, catchment, mode, method
                    )
                else:
                    temperature, window_length = 2.0, 100
                for seed in range(int(n_seeds)):
                    cfg = copy.deepcopy(cfg_base)
                    cfg.update(
                        catchment=catchment,
                        input_mode=mode,
                        method=method,
                        loss_subset="all",
                        seed=int(seed),
                    )
                    cfg.pop("lambdas", None)
                    cfg.setdefault("reweighting", {})
                    cfg["reweighting"]["temperature"] = temperature
                    cfg["reweighting"]["window_length"] = window_length
                    cfg["eval_splits"] = ["val", "test"]
                    cfg["run_id"] = (
                        f"main_{catchment}_{mode}_{method}_seed{seed}"
                    )
                    res = train_one_run(cfg)
                    runs.append(res)
    return runs


def run_subsets(
    cfg_base: dict,
    catchments: list[str],
    modes: list[str],
    n_seeds: int = 5,
) -> list[dict]:
    results_dir = _results_dir(cfg_base)
    selected_path = os.path.join(results_dir, "sensitivity", "selected.json")
    main_selected = {}
    if os.path.exists(selected_path):
        with open(selected_path) as f:
            main_selected = json.load(f)
    subsets = cfg_base.get("loss_subsets", SUBSET_PAIRS)
    subsets = [s for s in subsets if s != "all"]
    runs = []
    for catchment in catchments:
        for mode in modes:
            for subset in subsets:
                for method in METHODS_FULL:
                    if method in ADAPTIVE_METHODS:
                        temperature, window_length = _adaptive_sel(
                            main_selected, catchment, mode, method
                        )
                    else:
                        temperature, window_length = 2.0, 100
                    for seed in range(int(n_seeds)):
                        cfg = copy.deepcopy(cfg_base)
                        cfg.update(
                            catchment=catchment,
                            input_mode=mode,
                            method=method,
                            loss_subset=subset,
                            seed=int(seed),
                        )
                        cfg.pop("lambdas", None)
                        cfg.setdefault("reweighting", {})
                        cfg["reweighting"]["temperature"] = temperature
                        cfg["reweighting"]["window_length"] = window_length
                        cfg["eval_splits"] = ["val", "test"]
                        cfg["run_id"] = (
                            f"subset_{subset}_{catchment}_{mode}"
                            f"_{method}_seed{seed}"
                        )
                        res = train_one_run(cfg)
                        runs.append(res)
    return runs


def run_pilot_seed0(
    cfg_base: dict,
    catchments: list[str],
    modes: list[str],
    seed: int = 0,
) -> list[dict]:
    runs = []
    for catchment in catchments:
        for mode in modes:
            for method in METHODS_FULL:
                cfg = copy.deepcopy(cfg_base)
                cfg.update(
                    catchment=catchment,
                    input_mode=mode,
                    method=method,
                    loss_subset="all",
                    seed=int(seed),
                )
                cfg.pop("lambdas", None)
                cfg.setdefault("reweighting", {})
                if method in ADAPTIVE_METHODS:
                    cfg["reweighting"]["temperature"] = 2.0
                    cfg["reweighting"]["window_length"] = 100
                cfg["eval_splits"] = ["val", "test"]
                cfg["run_id"] = f"main_{catchment}_{mode}_{method}_seed{seed}"
                res = train_one_run(cfg)
                runs.append(res)
    return runs


def run_climatology_stage(
    cfg_base: dict,
    catchments: list[str],
    modes: list[str] | None = None,
) -> dict:
    results_dir = _results_dir(cfg_base)
    cl_cfg = cfg_base.get("experiments", {}).get("climatology", {})
    n_samples = int(cl_cfg.get("n_samples", 200))
    seed = int(cl_cfg.get("seed", 0))
    if modes is None:
        modes = cfg_base.get("input_modes", ["runoff_free"])
    out = {}
    for catchment in catchments:
        for mode in modes:
            res = evaluate_climatology(
                cfg_base.get("data_dir"),
                catchment,
                c=float(cfg_base.get("c", 0.01)),
                n_samples=n_samples,
                seed=seed,
                train_end=cfg_base.get("train_end", "2007-12-31"),
                val_end=cfg_base.get("val_end", "2009-12-31"),
                test_end=cfg_base.get("test_end", "2012-12-31"),
                input_mode=mode,
                seq_len=int(cfg_base.get("seq_len", 365)),
                horizon=int(cfg_base.get("horizon", 30)),
            )
            out[_stress_key(catchment, mode)] = res
            d = os.path.join(results_dir, "climatology", catchment, mode)
            os.makedirs(d, exist_ok=True)
            run_id = f"climatology_{catchment}_{mode}"
            config = {
                "run_id": run_id,
                "catchment": catchment,
                "input_mode": mode,
                "method": "climatology",
                "loss_subset": "all",
                "seed": seed,
                "reweighting": {"temperature": None, "window_length": None},
            }
            with open(os.path.join(d, "config.json"), "w") as f:
                json.dump(config, f, indent=2)
            with open(os.path.join(d, "metrics.json"), "w") as f:
                json.dump({"test": res["metrics"]}, f, indent=2)
            with open(os.path.join(d, "per_lead.json"), "w") as f:
                json.dump({"test": res["per_lead"]}, f, indent=2)
    return out


def _apply_args_overrides(cfg: dict, args):
    if args.catchments is not None:
        cfg["catchments"] = args.catchments
    if args.modes is not None:
        cfg["input_modes"] = args.modes
    if args.n_seeds is not None:
        cfg["seeds"] = list(range(int(args.n_seeds)))
    return cfg


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--stage",
        required=True,
        choices=["sensitivity", "stress", "main", "pilot", "subsets", "climatology", "all"],
    )
    parser.add_argument("--catchments", nargs="+", default=None)
    parser.add_argument("--modes", nargs="+", default=None)
    parser.add_argument("--n_seeds", type=int, default=None)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    cfg = _apply_args_overrides(cfg, args)
    catchments = cfg.get("catchments", ["A3301010", "A6731220", "Y0325010"])
    modes = cfg.get("input_modes", ["runoff_free", "past_runoff"])
    n_seeds = len(cfg.get("seeds", [0, 1, 2, 3, 4]))
    stage = args.stage

    if stage in ("sensitivity", "all"):
        run_sensitivity(cfg, catchments, modes, seed=int(cfg.get("sensitivity", {}).get("seed", 0)))
    if stage in ("main", "all"):
        run_main(cfg, catchments, modes, n_seeds=n_seeds)
    if stage == "pilot":
        seed_values = cfg.get("seeds", [0])
        pilot_seed = int(seed_values[0]) if seed_values else 0
        run_pilot_seed0(cfg, catchments, modes, seed=pilot_seed)
    if stage in ("subsets", "all"):
        run_subsets(cfg, catchments, modes, n_seeds=n_seeds)
    if stage in ("stress", "all"):
        sel_path = os.path.join(_results_dir(cfg), "sensitivity", "selected.json")
        main_selected = {}
        if os.path.exists(sel_path):
            with open(sel_path) as f:
                main_selected = json.load(f)
        run_sign_stress(cfg, catchments, modes, main_selected, n_seeds=n_seeds)
    if stage in ("climatology", "all"):
        run_climatology_stage(cfg, catchments, modes=modes)

    print(json.dumps({"stage": stage, "catchments": catchments, "modes": modes}, indent=2))


if __name__ == "__main__":
    main()
