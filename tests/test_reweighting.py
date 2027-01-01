import numpy as np
import pytest

from dbdr.reweighting import (
    DWAWeighting,
    FixedWeighting,
    ProposedWeighting,
    make_weighting,
)


def test_fixed_and_warmup_behavior():
    w = FixedWeighting(3)
    assert np.allclose(w.current_scales, [1, 1, 1])
    w.close_window(np.array([2.0, 3.0, 4.0]))
    assert np.allclose(w.current_scales, [1, 1, 1])
    assert len(w.history) == 1

    p = ProposedWeighting(2, beta=0.5)
    p.close_window(np.array([2.0, 4.0]))
    assert np.allclose(p.current_scales, [1.0, 1.0])
    p.close_window(np.array([1.0, 4.0]))
    assert not np.allclose(p.current_scales, [1.0, 1.0])
    assert np.isclose(p.current_scales.sum(), 2.0)


@pytest.mark.parametrize(
    "prev,cur,sigma_prev,expected",
    [
        (1.0, 0.8, 1.0, 0.95),
        (-1.0, -1.2, 1.0, 0.95),
        (0.01, -0.2, 0.5, 0.90),
        (-0.01, 0.2, 0.5, 1.10),
    ],
)
def test_proposed_matches_paper_table(prev, cur, sigma_prev, expected):
    w = ProposedWeighting(2, beta=0.0, temperature=2.0)
    w.prev_means = np.array([prev, 1.0])
    w.sigma = np.array([sigma_prev, 1.0])
    w.n_closed = 1
    w.close_window(np.array([cur, 1.0]))
    assert w.current_scales[0] == pytest.approx(expected, abs=0.01)


@pytest.mark.parametrize(
    "prev,cur,expected",
    [
        (1.0, 0.8, 0.95),
        (-1.0, -1.2, 1.05),
        (0.01, -0.2, 0.00),
        (-0.01, 0.2, 0.00),
    ],
)
def test_dwa_matches_paper_table(prev, cur, expected):
    w = DWAWeighting(2, temperature=2.0)
    w.prev_means = np.array([prev, 1.0])
    w.n_closed = 1
    w.close_window(np.array([cur, 1.0]))
    assert w.current_scales[0] == pytest.approx(expected, abs=0.01)


def test_beta0_equals_dwa_for_positive_means():
    rng = np.random.default_rng(0)
    means = rng.uniform(0.2, 5.0, size=(8, 3))
    dwa = DWAWeighting(3, temperature=2.0)
    prop = ProposedWeighting(3, beta=0.0, temperature=2.0)
    for m in means:
        dwa.close_window(m)
        prop.close_window(m)
        assert np.allclose(dwa.current_scales, prop.current_scales, atol=1e-10)


def test_sigma_update_order_uses_old_sigma():
    w = ProposedWeighting(2, beta=0.0)
    w.prev_means = np.array([2.0, 2.0])
    w.sigma = np.array([2.0, 2.0])
    w.n_closed = 1
    w.close_window(np.array([1.0, 1.0]))
    assert np.isclose(w.history[-1]["d"][0], 0.5)
    assert np.allclose(w.sigma, [1.0, 1.0])

    w2 = ProposedWeighting(2, beta=0.5)
    w2.prev_means = np.array([2.0, 2.0])
    w2.sigma = np.array([2.0, 2.0])
    w2.n_closed = 1
    w2.close_window(np.array([1.0, 1.0]))
    assert np.isclose(w2.history[-1]["d"][0], 0.5)
    assert np.allclose(w2.sigma, [1.5, 1.5])


def test_dwa_sign_preserving_eps_finite():
    for prev in (0.0, -1e-12, 1e-12):
        w = DWAWeighting(2, temperature=2.0, eps=1e-6)
        w.prev_means = np.array([prev, 1.0])
        w.n_closed = 1
        w.close_window(np.array([1.0, 1.0]))
        assert np.isfinite(w.current_scales).all()
        assert np.isclose(w.current_scales.sum(), 2.0)
    w = DWAWeighting(2, temperature=2.0, eps=1e-6)
    w.prev_means = np.array([-1e-12, 1.0])
    w.n_closed = 1
    w.close_window(np.array([1.0, 1.0]))
    assert w.current_scales[0] < 0.01


def test_make_weighting():
    assert isinstance(make_weighting("fixed", 3), FixedWeighting)
    assert isinstance(make_weighting("dwa", 2), DWAWeighting)
    p0 = make_weighting("proposed_beta0", 2)
    assert isinstance(p0, ProposedWeighting) and p0.beta == 0.0
    p5 = make_weighting("proposed_beta05", 2)
    assert isinstance(p5, ProposedWeighting) and p5.beta == 0.5
    with pytest.raises(ValueError):
        make_weighting("unknown", 2)
