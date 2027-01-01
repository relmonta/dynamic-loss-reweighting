import pytest
import torch

from dbdr.diagnostics import gradient_cosine


def test_gradient_cosine_opposite_and_same():
    w = torch.tensor([1.0, 2.0], requires_grad=True)
    a = w.sum()
    b = -w.sum()
    c = (2.0 * w).sum()
    assert gradient_cosine(a, b, [w]) == pytest.approx(-1.0)
    assert gradient_cosine(a, c, [w]) == pytest.approx(1.0)
