"""Quantile loss (UQNO): направление минимума — квантиль Q_{1-alpha}, не Q_alpha."""
from __future__ import annotations

import torch

from uqno.loss import quantile_loss


def test_quantile_loss_minimizes_at_q_1_minus_alpha():
    """Минимум по постоянному радиусу E — эмпирический Q_{1-alpha}.

    arXiv v1 печатает веса alpha / 1-alpha в обратном порядке, поэтому важно,
    что обученный радиус стремится к (1-alpha)-квантилю остатков, а не к
    alpha-квантилю.
    """
    g = torch.Generator().manual_seed(0)
    r = torch.exp(torch.randn(20000, generator=g, dtype=torch.float64))  # (N,)
    alpha = 0.1
    tau = 1.0 - alpha

    pred = torch.zeros(1, 1, r.numel(), dtype=torch.float64)
    target = r.reshape(1, 1, -1)

    lo, hi = r.min().item(), r.max().item()
    best = lo
    best_loss = float("inf")
    for e in torch.linspace(lo, hi, 2001, dtype=torch.float64):
        E = torch.full((1, 1, r.numel()), e.item(), dtype=torch.float64)
        loss = quantile_loss(pred, E, target, alpha=alpha).item()
        if loss < best_loss:
            best_loss, best = loss, e.item()

    q_target = torch.quantile(r, tau).item()
    q_alpha = torch.quantile(r, alpha).item()

    # Ближе к Q_{1-alpha}, чем к Q_alpha.
    assert abs(best - q_target) < abs(best - q_alpha)
    # В пределах ~1 % от истинного квантиля.
    assert abs(best - q_target) / q_target < 0.02


def test_quantile_loss_shapes_and_positivity():
    g = torch.Generator().manual_seed(1)
    pred = torch.randn(1, 3, 4, 5, generator=g, dtype=torch.float64)
    target = torch.randn(1, 3, 4, 5, generator=g, dtype=torch.float64)
    E = torch.full((1, 1, 4, 5), 0.5, dtype=torch.float64)
    loss = quantile_loss(pred, E, target, alpha=0.1)
    assert loss.ndim == 0 and torch.isfinite(loss)
    # E как (B, ...) тоже допустим.
    loss2 = quantile_loss(pred, E.squeeze(1), target, alpha=0.1)
    assert torch.allclose(loss, loss2)


def test_quantile_loss_pinball_weights():
    """Явная проверка весов: при r > E вес tau, при r <= E вес 1 - tau."""
    alpha = 0.2
    tau = 1.0 - alpha
    # Одна точка: pred=0, target=2 -> r=2; E=1 -> r > E.
    pred = torch.zeros(1, 1, 1, dtype=torch.float64)
    target = torch.tensor([[[2.0]]], dtype=torch.float64)
    E = torch.tensor([[[1.0]]], dtype=torch.float64)
    loss = quantile_loss(pred, E, target, alpha=alpha)
    assert torch.allclose(loss, torch.tensor(tau * (2.0 - 1.0), dtype=torch.float64))
    # Обратный случай: target=0.5 -> r=0.5 <= E=1 -> вес 1-tau на (E-r).
    target2 = torch.tensor([[[0.5]]], dtype=torch.float64)
    loss2 = quantile_loss(pred, E, target2, alpha=alpha)
    assert torch.allclose(loss2, torch.tensor((1.0 - tau) * (1.0 - 0.5), dtype=torch.float64))
