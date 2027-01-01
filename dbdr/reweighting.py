"""Dynamic loss reweighting strategies."""

import numpy as np


def _softmax_scaled(logits: np.ndarray, n: int) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64)
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return n * exps / np.sum(exps)


class FixedWeighting:
    def __init__(self, n_terms: int):
        self.n_terms = int(n_terms)
        self.current_scales = np.ones(self.n_terms, dtype=np.float64)
        self.history: list[dict] = []

    def close_window(self, window_means: np.ndarray) -> None:
        means = np.asarray(window_means, dtype=np.float64).copy()
        self.current_scales = np.ones(self.n_terms, dtype=np.float64)
        self.history.append(
            {"window_means": means, "scales": self.current_scales.copy(), "d": None}
        )


class DWAWeighting:
    def __init__(
        self,
        n_terms: int,
        temperature: float = 2.0,
        warmup_windows: int = 1,
        eps: float = 1e-8,
    ):
        self.n_terms = int(n_terms)
        self.temperature = float(temperature)
        self.warmup_windows = int(warmup_windows)
        self.eps = float(eps)
        self.current_scales = np.ones(self.n_terms, dtype=np.float64)
        self.prev_means = None
        self.n_closed = 0
        self.history: list[dict] = []

    def close_window(self, window_means: np.ndarray) -> None:
        means = np.asarray(window_means, dtype=np.float64).copy()
        if self.n_closed < self.warmup_windows:
            self.prev_means = means
            self.n_closed += 1
            self.current_scales = np.ones(self.n_terms, dtype=np.float64)
            self.history.append(
                {"window_means": means, "scales": self.current_scales.copy(), "r": None}
            )
            return
        prev = np.asarray(self.prev_means, dtype=np.float64)
        signs = np.where(prev >= 0.0, 1.0, -1.0)
        denom = np.where(np.abs(prev) >= self.eps, prev, self.eps * signs)
        ratios = means / denom
        self.current_scales = _softmax_scaled(ratios / self.temperature, self.n_terms)
        self.prev_means = means
        self.n_closed += 1
        self.history.append(
            {
                "window_means": means,
                "scales": self.current_scales.copy(),
                "r": ratios,
            }
        )


class ProposedWeighting:
    def __init__(
        self,
        n_terms: int,
        beta: float,
        temperature: float = 2.0,
        warmup_windows: int = 1,
        eps: float = 1e-8,
    ):
        self.n_terms = int(n_terms)
        self.beta = float(beta)
        self.temperature = float(temperature)
        self.warmup_windows = int(warmup_windows)
        self.eps = float(eps)
        self.current_scales = np.ones(self.n_terms, dtype=np.float64)
        self.prev_means = None
        self.sigma = None
        self.n_closed = 0
        self.history: list[dict] = []

    def close_window(self, window_means: np.ndarray) -> None:
        means = np.asarray(window_means, dtype=np.float64).copy()
        if self.n_closed < self.warmup_windows:
            self.prev_means = means
            self.sigma = np.abs(means).astype(np.float64)
            self.n_closed += 1
            self.current_scales = np.ones(self.n_terms, dtype=np.float64)
            self.history.append(
                {"window_means": means, "scales": self.current_scales.copy(), "d": None}
            )
            return
        prev = np.asarray(self.prev_means, dtype=np.float64)
        old_sigma = np.asarray(self.sigma, dtype=np.float64)
        d = (prev - means) / (old_sigma + self.eps)
        self.current_scales = _softmax_scaled(-d / self.temperature, self.n_terms)
        # Update sigma only after d was computed with the old sigma.
        self.sigma = self.beta * old_sigma + (1.0 - self.beta) * np.abs(means)
        self.prev_means = means
        self.n_closed += 1
        self.history.append(
            {"window_means": means, "scales": self.current_scales.copy(), "d": d}
        )


def make_weighting(
    method: str,
    n_terms: int,
    temperature: float = 2.0,
    window_length: int = 100,
    warmup_windows: int = 1,
    eps: float = 1e-8,
):
    if method == "fixed":
        return FixedWeighting(n_terms)
    if method == "dwa":
        return DWAWeighting(
            n_terms, temperature=temperature,
            warmup_windows=warmup_windows, eps=eps,
        )
    if method == "proposed_beta0":
        return ProposedWeighting(
            n_terms, beta=0.0, temperature=temperature,
            warmup_windows=warmup_windows, eps=eps,
        )
    if method == "proposed_beta05":
        return ProposedWeighting(
            n_terms, beta=0.5, temperature=temperature,
            warmup_windows=warmup_windows, eps=eps,
        )
    raise ValueError(f"Unknown weighting method: {method}")
