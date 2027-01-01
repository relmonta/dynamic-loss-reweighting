import torch

from dbdr.model import RunoffLSTM


def test_gaussian_model_shapes_and_bounds():
    model = RunoffLSTM(in_features=4, horizon=30, hidden_size=16, zero_inflated=False)
    x = torch.randn(5, 20, 4)
    out = model(x)
    assert set(out) == {"mu", "sigma"}
    assert out["mu"].shape == (5, 30)
    assert out["sigma"].shape == (5, 30)
    assert (out["sigma"] >= 1e-3 - 1e-7).all()


def test_future_forcing_encoder_decoder_shapes():
    model = RunoffLSTM(
        in_features=5, horizon=30, hidden_size=16, use_future_forcing=True,
    )
    x = torch.randn(2, 20, 5)
    future = torch.randn(2, 30, 4)
    out = model(x, future)
    assert set(out) == {"mu", "sigma"}
    assert out["mu"].shape == out["sigma"].shape == (2, 30)
    assert (out["sigma"] >= 1e-3 - 1e-7).all()


def test_zero_inflated_model_shapes_bounds_and_gradients():
    model = RunoffLSTM(in_features=5, horizon=12, hidden_size=16, zero_inflated=True)
    x = torch.randn(3, 10, 5, requires_grad=True)
    out = model(x)
    assert set(out) == {"mu", "sigma", "p0"}
    assert out["mu"].shape == out["sigma"].shape == out["p0"].shape == (3, 12)
    assert ((out["p0"] > 0) & (out["p0"] < 1)).all()
    loss = out["p0"].sum() + out["mu"].sum() + out["sigma"].sum()
    loss.backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
