import math
import pytest
import torch

from dbdr.losses import (
    compute_loss_terms,
    gaussian_nll,
    predictive_median_q,
    sample_predictive_q,
    spectral_l1,
    training_point_prediction,
    zero_inflated_nll,
)


def test_gaussian_nll_manual():
    z = torch.tensor([[0.0, 1.0]])
    mu = torch.tensor([[0.2, 0.5]])
    sigma = torch.tensor([[0.5, 1.5]])
    expected = (0.5 * math.log(2 * math.pi) + torch.log(sigma)
                + 0.5 * ((z - mu) / sigma) ** 2).mean()
    assert torch.allclose(gaussian_nll(z, mu, sigma), expected)


def test_zero_inflated_nll_manual():
    q = torch.tensor([[0.0, 2.0]])
    z = torch.tensor([[-1.0, 0.5]])
    p0 = torch.tensor([[0.3, 0.4]])
    mu = torch.tensor([[0.0, 0.2]])
    sigma = torch.tensor([[1.0, 0.8]])
    eps = 1e-8
    zero_term = -torch.log(p0[0, 0] + eps)
    pos_term = (-torch.log(1 - p0[0, 1] + eps)
                + 0.5 * math.log(2 * math.pi) + torch.log(sigma[0, 1])
                + 0.5 * ((z[0, 1] - mu[0, 1]) / sigma[0, 1]) ** 2)
    expected = (zero_term + pos_term) / 2
    assert torch.allclose(zero_inflated_nll(q, z, p0, mu, sigma, eps=eps), expected)


def test_training_point_prediction_and_gradient():
    mu = torch.tensor([[0.2, -0.3]], requires_grad=True)
    sigma = torch.ones(1, 2)
    params = {"mu": mu, "sigma": sigma, "p0": torch.tensor([[0.4, 0.7]], requires_grad=True)}
    z_hat_g = training_point_prediction({"mu": mu, "sigma": sigma}, False, -2.0)
    assert torch.equal(z_hat_g, mu)
    z_hat_zi = training_point_prediction(params, True, -2.0)
    expected = params["p0"] * (-2.0) + (1 - params["p0"]) * mu
    assert torch.allclose(z_hat_zi, expected)
    z_hat_zi.sum().backward()
    assert params["p0"].grad is not None
    assert (params["p0"].grad.abs() > 0).any()


def test_spectral_l1_manual():
    pred = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    target = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    assert spectral_l1(pred, target).item() == 0.0
    other = torch.tensor([[1.0, -2.0, 3.0, -4.0]])
    expected = (torch.fft.rfft(pred, dim=-1).abs()
                - torch.fft.rfft(other, dim=-1).abs()).abs().mean()
    assert torch.allclose(spectral_l1(pred, other), expected)


def test_pinball_loss_manual_and_q99():
    from dbdr.losses import PINBALL_QUANTILE, pinball_loss, predictive_quantile_z
    tau = PINBALL_QUANTILE
    assert tau == pytest.approx(0.99)
    q = torch.tensor([[0.0, 1.0]])
    z = torch.tensor([[1.0, -1.0]])
    diff = z - q
    expected = torch.maximum(tau * diff, (tau - 1.0) * diff).mean()
    assert torch.allclose(pinball_loss(q, z, tau), expected)

    params = {"mu": torch.zeros(1, 2), "sigma": torch.ones(1, 2)}
    q99 = predictive_quantile_z(params, False, -2.0, tau)
    z99 = torch.special.ndtri(torch.tensor(tau))
    assert torch.allclose(q99, torch.full_like(q99, z99), atol=1e-5)

    params_zi = {
        "mu": torch.zeros(1, 2),
        "sigma": torch.ones(1, 2),
        "p0": torch.tensor([[0.5, 0.995]]),
    }
    q_zi = predictive_quantile_z(params_zi, True, -2.0, tau)
    assert q_zi[0, 1].item() == pytest.approx(-2.0)
    assert torch.isfinite(q_zi).all()


def test_predictive_quantile_q_matches_sigma_formula():
    from dbdr.losses import predictive_quantile_q
    stats = {"mu_z": 1.0, "sigma_z": 2.0, "c": 0.01}
    params = {"mu": torch.zeros(1, 2), "sigma": torch.ones(1, 2) * 0.5}
    q05 = predictive_quantile_q(params, stats, False, 0.05)
    q95 = predictive_quantile_q(params, stats, False, 0.95)
    z05 = torch.tensor(-1.6448536 * 0.5)
    z95 = torch.tensor(1.6448536 * 0.5)
    expected05 = torch.clamp(torch.exp(z05 * 2.0 + 1.0) - 0.01, min=0.0)
    expected95 = torch.clamp(torch.exp(z95 * 2.0 + 1.0) - 0.01, min=0.0)
    assert torch.allclose(q05, expected05.expand_as(q05), atol=1e-6)
    assert torch.allclose(q95, expected95.expand_as(q95), atol=1e-6)


def test_spread_loss_is_mean_sigma():
    from dbdr.losses import compute_loss_terms
    params = {"mu": torch.zeros(1, 2), "sigma": torch.tensor([[0.2, 0.4]])}
    batch = {"target_z": torch.zeros(1, 2), "target_q": torch.ones(1, 2)}
    terms = compute_loss_terms(params, batch, False, -2.0)
    assert terms["spread"].item() == pytest.approx(0.3)


def test_compute_loss_terms_keys_and_finite():
    batch = {
        "target_z": torch.zeros(2, 4),
        "target_q": torch.ones(2, 4),
    }
    params = {
        "mu": torch.zeros(2, 4),
        "sigma": torch.ones(2, 4),
        "p0": torch.full((2, 4), 0.2),
    }
    terms = compute_loss_terms(params, batch, True, -1.0)
    assert set(terms) == {"nll", "mae", "spectral", "pinball99", "spread"}
    assert all(torch.isfinite(v).all() for v in terms.values())


def test_predictive_median_q_gaussian_and_zi():
    stats = {"mu_z": 1.0, "sigma_z": 2.0, "c": 0.01}
    mu = torch.tensor([[0.5, 1.0]])
    sigma = torch.tensor([[0.2, 0.5]])
    p0 = torch.tensor([[0.6, 0.2]])
    params = {"mu": mu, "sigma": sigma, "p0": p0}
    qg = predictive_median_q({"mu": mu, "sigma": sigma}, stats, False)
    expected_g = torch.clamp(torch.exp(mu * 2.0 + 1.0) - 0.01, min=0.0)
    assert torch.allclose(qg, expected_g)
    qzi = predictive_median_q(params, stats, True)
    assert qzi[0, 0].item() == 0.0
    u = (0.5 - p0[0, 1]) / (1 - p0[0, 1])
    z_med = mu[0, 1] + sigma[0, 1] * torch.special.ndtri(u)
    expected_zi = torch.clamp(torch.exp(z_med * 2.0 + 1.0) - 0.01, min=0.0)
    assert torch.allclose(qzi[0, 1], expected_zi, atol=1e-5)


def test_sample_predictive_q_shapes_and_mass():
    stats = {"mu_z": 0.0, "sigma_z": 1.0, "c": 0.01}
    params = {
        "mu": torch.zeros(2, 3),
        "sigma": torch.ones(2, 3) * 0.5,
        "p0": torch.ones(2, 3),
    }
    gen = torch.Generator().manual_seed(0)
    samples = sample_predictive_q(params, stats, True, 10, gen)
    assert samples.shape == (2, 3, 10)
    assert (samples == 0).all()
    g = torch.Generator().manual_seed(0)
    samples_g = sample_predictive_q({"mu": torch.zeros(2, 3), "sigma": torch.ones(2, 3)},
                                    stats, False, 10, g)
    assert samples_g.shape == (2, 3, 10)
    assert (samples_g >= 0).all()
