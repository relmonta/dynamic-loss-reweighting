"""Loss terms and predictive distribution utilities."""

import math

import torch


PINBALL_QUANTILE = 0.99


def gaussian_nll(z: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    return (
        0.5 * math.log(2.0 * math.pi)
        + torch.log(sigma)
        + 0.5 * ((z - mu) / sigma) ** 2
    ).mean()


def zero_inflated_nll(
    target_q: torch.Tensor,
    z: torch.Tensor,
    p0: torch.Tensor,
    mu: torch.Tensor,
    sigma: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    zero_loss = -torch.log(p0 + eps)
    pos_loss = (
        -torch.log(1.0 - p0 + eps)
        + 0.5 * math.log(2.0 * math.pi)
        + torch.log(sigma)
        + 0.5 * ((z - mu) / sigma) ** 2
    )
    is_zero = target_q <= 0.0
    return torch.where(is_zero, zero_loss, pos_loss).mean()


def spectral_l1(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    mag_pred = torch.fft.rfft(pred, dim=-1).abs()
    mag_tgt = torch.fft.rfft(target, dim=-1).abs()
    return torch.abs(mag_pred - mag_tgt).mean()


def predictive_quantile_z(
    params: dict[str, torch.Tensor],
    zero_inflated: bool,
    z0: float,
    tau: float,
) -> torch.Tensor:
    mu = params["mu"]
    sigma = params["sigma"]
    tau_t = torch.as_tensor(tau, dtype=mu.dtype, device=mu.device)
    if not zero_inflated:
        return mu + sigma * torch.special.ndtri(tau_t)
    p0 = params["p0"]
    denom = torch.clamp(1.0 - p0, min=1e-12)
    u = ((tau_t - p0) / denom).clamp(min=1e-7, max=1.0 - 1e-6)
    z_pos = mu + sigma * torch.special.ndtri(u)
    return torch.where(p0 >= tau_t, torch.full_like(z_pos, float(z0)), z_pos)


def predictive_quantile_q(
    params: dict[str, torch.Tensor],
    stats: dict,
    zero_inflated: bool,
    tau: float,
    z0: float | None = None,
) -> torch.Tensor:
    if z0 is None:
        z0 = float(
            (math.log(stats["c"]) - stats["mu_z"]) / stats["sigma_z"]
        )
    z_q = predictive_quantile_z(params, zero_inflated, z0, tau)
    q = torch.exp(z_q * stats["sigma_z"] + stats["mu_z"]) - stats["c"]
    return torch.clamp(q, min=0.0)


def pinball_loss(
    pred_q: torch.Tensor,
    target_z: torch.Tensor,
    tau: float = PINBALL_QUANTILE,
) -> torch.Tensor:
    diff = target_z - pred_q
    return torch.maximum(tau * diff, (tau - 1.0) * diff).mean()



def training_point_prediction(
    params: dict[str, torch.Tensor], zero_inflated: bool, z0: float
) -> torch.Tensor:
    mu = params["mu"]
    if not zero_inflated:
        return mu
    p0 = params["p0"]
    return p0 * z0 + (1.0 - p0) * mu


def compute_loss_terms(
    params: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    zero_inflated: bool,
    z0: float,
) -> dict[str, torch.Tensor]:
    z = batch["target_z"]
    q = batch["target_q"]
    mu = params["mu"]
    sigma = params["sigma"]
    if zero_inflated:
        nll = zero_inflated_nll(q, z, params["p0"], mu, sigma)
    else:
        nll = gaussian_nll(z, mu, sigma)
    z_hat = training_point_prediction(params, zero_inflated, z0)
    mae = torch.abs(z_hat - z).mean()
    spectral = spectral_l1(z_hat, z)
    q99 = predictive_quantile_z(params, zero_inflated, z0, PINBALL_QUANTILE)
    pinball99 = pinball_loss(q99, z, PINBALL_QUANTILE)
    spread = sigma.mean()
    return {
        "nll": nll,
        "mae": mae,
        "spectral": spectral,
        "pinball99": pinball99,
        "spread": spread,
    }


def predictive_median_q(
    params: dict[str, torch.Tensor], stats: dict, zero_inflated: bool
) -> torch.Tensor:
    mu = params["mu"]
    sigma = params["sigma"]
    mu_z = stats["mu_z"]
    sigma_z = stats["sigma_z"]
    c = stats["c"]
    if not zero_inflated:
        q = torch.exp(mu * sigma_z + mu_z) - c
        return torch.clamp(q, min=0.0)
    p0 = params["p0"]
    denom = torch.clamp(1.0 - p0, min=1e-12)
    u = ((0.5 - p0) / denom).clamp(min=1e-7, max=1.0 - 1e-6)
    z_med = mu + sigma * torch.special.ndtri(u)
    q_pos = torch.clamp(torch.exp(z_med * sigma_z + mu_z) - c, min=0.0)
    return torch.where(p0 >= 0.5, torch.zeros_like(q_pos), q_pos)


def _randn(
    shape,
    generator: torch.Generator | None,
    device: torch.device,
    dtype: torch.dtype,
):
    if generator is not None and torch.device(generator.device) != device:
        return torch.randn(shape, generator=generator).to(device=device, dtype=dtype)
    return torch.randn(shape, generator=generator, device=device, dtype=dtype)


def _rand(
    shape,
    generator: torch.Generator | None,
    device: torch.device,
    dtype: torch.dtype,
):
    if generator is not None and torch.device(generator.device) != device:
        return torch.rand(shape, generator=generator).to(device=device, dtype=dtype)
    return torch.rand(shape, generator=generator, device=device, dtype=dtype)


def sample_predictive_q(
    params: dict[str, torch.Tensor],
    stats: dict,
    zero_inflated: bool,
    n_samples: int,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    mu = params["mu"]
    sigma = params["sigma"]
    mu_z = stats["mu_z"]
    sigma_z = stats["sigma_z"]
    c = stats["c"]
    device = mu.device
    dtype = mu.dtype
    b, h = mu.shape
    shape = (b, h, n_samples)
    eps = _randn(shape, generator, device, dtype)
    z = mu.unsqueeze(-1) + sigma.unsqueeze(-1) * eps
    q = torch.clamp(torch.exp(z * sigma_z + mu_z) - c, min=0.0)
    if zero_inflated:
        p0 = params["p0"].unsqueeze(-1)
        u = _rand(shape, generator, device, dtype)
        q = torch.where(u < p0, torch.zeros_like(q), q)
    return q
