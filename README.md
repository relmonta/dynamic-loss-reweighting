# Correcting Dynamic Weight Averaging for Signed Loss Terms

Code accompanying the manuscript **Correcting Dynamic Weight Averaging for
Signed Loss Terms**.

Dynamic Weight Averaging (DWA) reweights loss terms from consecutive
calibration-window means using the ratio `r_i = mean_i(t) / mean_i(t-1)`.
That ratio assumes positive loss values and gives the wrong update direction
for signed terms such as a Gaussian negative log-likelihood (NLL) that can
become negative. This repository implements the corrected rule, which replaces
the ratio with a signed descent difference normalized by an exponential moving
average of the loss magnitude:

```text
sigma_i(t) = beta * sigma_i(t-1) + (1 - beta) * |mean_i(t)|
d_i(t)     = (mean_i(t-1) - mean_i(t)) / (sigma_i(t-1) + epsilon)
s_i(t)     = n * softmax_i(-d_i(t) / T)
```

With `beta = 0` and `epsilon = 0`, the corrected rule reduces exactly to DWA
when the window means are positive. The code also includes the DWA and
fixed-weight controls, the 30-day probabilistic runoff forecasting experiment,
and the diagnostic and aggregation utilities used in the paper.

## Repository layout

- `dbdr/` — implementation of the model, losses, reweighting rules, training
  loop, evaluation metrics, aggregation, and experiment stages.
- `configs/` — YAML configurations for the paper experiments and earlier
  one-day diagnostic experiments.
- `scripts/` — result analysis, plotting, gradient-conflict diagnostics, and
  cluster job examples.
- `tests/` — unit and integration tests.

Model checkpoints, numerical results, figures, and the private runoff/forcing
data are not included in this repository.

## Installation

The code requires Python 3.10+ and PyTorch.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run the test suite:

```bash
pytest -q
```

Tests that require the example runoff dataset are skipped automatically when
the dataset is not present.

## Data

Each catchment is read from a semicolon-separated CSV file:

```text
data/data_hydro/<catchment>_tsdaily.csv
```

with columns:

```text
day;p_mm;pet_ou_mm;q_mm
```

The configurations use `data_dir: data/data_hydro`; edit the `data_dir` field
in the relevant YAML file if your data live elsewhere. The paper's data
availability statement gives the source and access conditions for the runoff
and forcing data.

The train/validation/test periods are 1997–2007, 2008–2009, and 2010–2012.

## Reproducing the paper experiment

The main paper configuration is
`configs/future_forcing_30d_multiseed.yaml` (fixed weights, DWA, corrected
`beta=0`, corrected `beta=1/2`; 5 seeds; 30-day horizon; NLL + spread objective).
The NLL-only baseline is in
`configs/future_forcing_30d_nll_only_multiseed.yaml`.

Run one training job:

```bash
python -m dbdr.train \
  --config configs/future_forcing_30d_multiseed.yaml \
  --catchment A3301010 \
  --input_mode past_runoff \
  --method proposed_beta0 \
  --seed 0 \
  --T 2.0 \
  --window_length 100 \
  --run_id demo
```

Run all main runs for a configuration:

```bash
python -m dbdr.experiments \
  --config configs/future_forcing_30d_multiseed.yaml \
  --stage main
python -m dbdr.experiments \
  --config configs/future_forcing_30d_nll_only_multiseed.yaml \
  --stage main
```

Aggregate the outputs into summaries:

```bash
python -m dbdr.aggregate \
  --results-dir results_30d_future_forcing_multiseed
python -m dbdr.aggregate \
  --results-dir results_30d_future_forcing_nll_only_multiseed
```

The scripts in `scripts/` can be used to compute the paper's full-period
metrics, wrong-direction transition counts, and figures once the runs exist:

```bash
python scripts/make_full_period_table.py
python scripts/check_wrong_direction_counts.py
python scripts/make_paper_figures.py
```

These scripts write their outputs under `paper/figures/`.

## Cluster scripts

The `scripts/grace_*.sh` and `scripts/hybrid_*.sh` files are examples of the
Slurm arrays used for the experiments. They are cluster-specific: adjust the
partition, module/environment setup, Python executable, and paths for your
system before submitting them.
