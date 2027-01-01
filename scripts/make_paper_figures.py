"""Generate polished paper figures and CSVs for the 30-day runoff example."""

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from dbdr.metrics import empirical_crps, high_flow_bias, nse

COLORS = {
    "baseline": "#7A5195",
    "dwa": "#E69F00",
    "beta0": "#0072B2",
    "beta05": "#009E73",
    "nll": "#0072B2",
    "spread": "#D55E00",
    "reference": "#111111",
    "grid": "#D8D8D8",
}


def set_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 10,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "grid.color": COLORS["grid"],
        "grid.linewidth": 0.5,
        "grid.alpha": 0.55,
        "lines.linewidth": 1.6,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def smoothed(series, window=100):
    return series.rolling(window, min_periods=20).mean()


def normalized(series):
    valid = series.dropna()
    start, end = float(valid.iloc[0]), float(valid.iloc[-1])
    if abs(start - end) < 1e-12:
        return series * 0.0, start, end
    return (series - end) / (start - end), start, end


def wrong_direction_windows(run_dir):
    """Return 1-based window indices where DWA updates opposite to NLL trend."""
    data = np.load(os.path.join(run_dir, "windows.npz"))
    window_means = data["window_means"][:, 0]
    scales = data["scales"][:, 0]
    prev = window_means[:-1]
    cur = window_means[1:]
    s_after = scales[1:]
    tol = 1e-9
    negative = (prev < 0.0) & (cur < 0.0) & (np.abs(cur - prev) > tol)
    improving = negative & (cur < prev)
    worsening = negative & (cur > prev)
    wrong = (improving & (s_after > 1.0 + tol)) | (
        worsening & (s_after < 1.0 - tol)
    )
    # Transition k -> k+1 (0-based) is applied at target window k+1 (1-based k+2).
    return [int(k) + 2 for k in np.where(wrong)[0]]


def make_loss_diagnostics_figure(catchment, spread_root, dwa_root, out_dir):
    specs = [
        ("DWA", os.path.join(dwa_root, f"main_{catchment}_past_runoff_dwa_seed0"),
         COLORS["dwa"]),
        ("Corrected DWA, $\\beta=0$",
         os.path.join(spread_root, f"main_{catchment}_past_runoff_proposed_beta0_seed0"),
         COLORS["beta0"]),
        ("Corrected DWA, $\\beta=1/2$",
         os.path.join(spread_root, f"main_{catchment}_past_runoff_proposed_beta05_seed0"),
         COLORS["beta05"]),
    ]
    fig, axes = plt.subplots(3, 1, figsize=(6.3, 7.0), sharex=True)
    wrong_x = wrong_direction_windows(specs[0][1])
    for x in wrong_x:
        for ax in axes:
            ax.axvspan(x - 0.5, x + 0.5, color="#C44E52", alpha=0.16, lw=0, zorder=0)
    max_windows = 0
    for name, run_dir, color in specs:
        data = np.load(os.path.join(run_dir, "windows.npz"))
        window_means = data["window_means"]
        scales = data["scales"]
        n_windows = window_means.shape[0]
        max_windows = max(max_windows, n_windows)
        x = np.arange(1, n_windows + 1)
        axes[0].plot(x, window_means[:, 0], marker="o", ms=2.8, lw=1.4,
                     color=color, label=name)
        axes[1].plot(x, scales[:, 0], marker="o", ms=2.8, lw=1.4,
                     color=color, label=name)
        axes[2].plot(x, window_means[:, 1], marker="o", ms=2.8, lw=1.4,
                     color=color, label=name)
    axes[0].axhline(0.0, color="#333333", lw=0.8, ls=":")
    axes[1].axhline(1.0, color="#333333", lw=0.8, ls=":")
    axes[0].set_ylabel("NLL window mean")
    axes[1].set_ylabel("$s_{\\mathrm{NLL}}$")
    axes[2].set_ylabel("Spread window mean")
    axes[2].set_xlabel("Calibration window")
    axes[2].set_xlim(0.5, max_windows + 0.5)
    axes[2].set_xticks(np.arange(1, max_windows + 1, 2))
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(mpatches.Patch(facecolor="#C44E52", alpha=0.35, edgecolor="none"))
    labels.append("DWA wrong-direction window")
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 1.015), fontsize=7.4,
               handlelength=1.8, columnspacing=1.4)
    fig.tight_layout(h_pad=0.9, rect=(0, 0, 1, 0.92))
    for suffix in ("pdf", "png"):
        fig.savefig(
            os.path.join(out_dir, f"fig_loss_diagnostics_{catchment}.{suffix}"),
            dpi=300,
        )
    plt.close(fig)


def make_example_figure(out_dir="paper/figures", spread_root="results_30d_future_forcing_seed0", baseline_root="results_30d_future_forcing_nll_only_seed0", dwa_root="results/30d_dwa_plot", seed=0, idx=313, catchment="A3301010", mode="past_runoff"):
    specs = [
        ("NLL-only baseline", f"{baseline_root}/main_{catchment}_{mode}_fixed_seed{seed}",
         COLORS["baseline"]),
        ("DWA",
         f"{dwa_root}/main_{catchment}_{mode}_dwa_seed{seed}",
         COLORS["dwa"]),
        ("Corrected DWA, $\\beta=0$",
         f"{spread_root}/main_{catchment}_{mode}_proposed_beta0_seed{seed}",
         COLORS["beta0"]),
        ("Corrected DWA, $\\beta=1/2$",
         f"{spread_root}/main_{catchment}_{mode}_proposed_beta05_seed{seed}",
         COLORS["beta05"]),
    ]
    ref = np.load(specs[1][1] + "/predictions.npz")
    start = pd.Timestamp("2010-01-01") + pd.Timedelta(days=idx)
    issue = start - pd.Timedelta(days=1)
    dates = pd.date_range(start, periods=30, freq="D")
    q_true = ref["test_q_true"][idx].astype(float)

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.9), sharex=True, sharey=True)
    axes = axes.ravel()
    summary_rows, daily_rows = [], []
    for j, (ax, (name, run_dir, color)) in enumerate(zip(axes, specs)):
        pred_npz = np.load(os.path.join(run_dir, "predictions.npz"))
        pred = pred_npz["test_q_pred"][idx].astype(float)
        q05 = pred_npz["test_q05"][idx].astype(float)
        q95 = pred_npz["test_q95"][idx].astype(float)
        samples = pred_npz["test_q_samples"][idx].astype(float)

        metrics = {
            "nse": nse(pred, q_true),
            "crps": empirical_crps(samples[:, None, :], q_true[:, None]),
            "coverage90": float(np.mean((q_true >= q05) & (q_true <= q95))),
            "width": float(np.mean(q95 - q05)),
            "high_flow_bias": high_flow_bias(pred, q_true),
        }
        summary_rows.append({"model": name, **metrics})
        for day, (dt, y, yp, lo, hi) in enumerate(
            zip(dates, q_true, pred, q05, q95), start=1
        ):
            daily_rows.append({
                "model": name, "day": day, "date": dt.strftime("%Y-%m-%d"),
                "q_reference_mm": y, "q_pred_mm": yp, "q05_mm": lo, "q95_mm": hi,
            })

        ax.fill_between(dates, q05, q95, color=color, alpha=0.20, lw=0,
                        label="90% predictive interval")
        ax.plot(dates, q_true, color=COLORS["reference"], lw=1.25,
                label="Reference")
        ax.plot(dates, pred, color=color, lw=1.35, label="Median prediction")
        ax.set_title(name, pad=8)
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=7))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        for label in ax.get_xticklabels():
            label.set_rotation(30)
            label.set_horizontalalignment("right")
        metrics_text = (
            f"NSE {metrics['nse']:.3f}\n"
            f"CRPS {metrics['crps']:.3f}\n"
            f"Cov$_{{90}}$ {metrics['coverage90']:.2f}\n"
            f"Width {metrics['width']:.2f}"
        )
        ax.text(
            0.03, 0.96, metrics_text, transform=ax.transAxes, ha="left", va="top",
            fontsize=7.2, linespacing=1.22,
            bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#CCCCCC", lw=0.5, alpha=0.9),
        )
        if j == 0:
            ax.set_ylabel("Runoff (mm/day)")
        ax.set_xlabel("Target date (2010)")

    handles = [
        mpatches.Patch(facecolor="#BBBBBB", alpha=0.35, edgecolor="none",
                       label="90% predictive interval"),
        mlines.Line2D([], [], color=COLORS["reference"], lw=1.25,
                      label="Reference"),
        mlines.Line2D([], [], color=COLORS["baseline"], lw=1.35,
                      label="Baseline median"),
        mlines.Line2D([], [], color=COLORS["dwa"], lw=1.35,
                      label="DWA median"),
        mlines.Line2D([], [], color=COLORS["beta0"], lw=1.35,
                      label="Corrected DWA $\\beta=0$"),
        mlines.Line2D([], [], color=COLORS["beta05"], lw=1.35,
                      label="Corrected DWA $\\beta=1/2$"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.045), fontsize=7.2,
               handlelength=1.5, columnspacing=1.2)
    fig.tight_layout(w_pad=1.2, h_pad=1.2, rect=(0, 0, 1, 0.92))
    for suffix in ("pdf", "png"):
        fig.savefig(
            os.path.join(out_dir, f"fig_runoff_example.{suffix}"),
            dpi=300,
        )
    plt.close(fig)

    os.makedirs(out_dir, exist_ok=True)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(os.path.join(out_dir, "fig_runoff_example_metrics.csv"), index=False)
    pd.DataFrame(daily_rows).to_csv(
        os.path.join(out_dir, "fig_runoff_example_daily.csv"), index=False
    )
    meta = {
        "catchment": catchment, "mode": mode, "seed": seed,
        "issue_date": issue.strftime("%Y-%m-%d"),
        "target_start": start.strftime("%Y-%m-%d"),
        "target_end": dates[-1].strftime("%Y-%m-%d"),
    }
    pd.Series(meta).to_json(os.path.join(out_dir, "fig_runoff_example_meta.json"), indent=2)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--spread-root", default="results_30d_future_forcing_seed0")
    parser.add_argument("--dwa-root", default="results/30d_dwa_plot")
    parser.add_argument("--out-dir", default="paper/figures")
    parser.add_argument("--idx", type=int, default=313)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)
    set_style()
    for catchment in ("A3301010", "A6731220"):
        make_loss_diagnostics_figure(
            catchment, args.spread_root, args.dwa_root, args.out_dir
        )
    summary = make_example_figure(
        out_dir=args.out_dir, spread_root=args.spread_root,
        dwa_root=args.dwa_root, seed=args.seed, idx=args.idx,
    )
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
