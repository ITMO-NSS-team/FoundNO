"""Потери NPPC: направления (L_dir) и дисперсии (L_var), stop-gradient."""
from __future__ import annotations

import torch

from nppc.gram_schmidt import gram_schmidt
from nppc.loss import nppc_loss, projections


def test_projections_match_inner_products():
    g = torch.Generator().manual_seed(0)
    B, K, C = 3, 3, 2
    grid = (4, 4)
    w, _ = gram_schmidt(torch.randn(B, K, C, *grid, generator=g, dtype=torch.float64))
    e = torch.randn(B, C, *grid, generator=g, dtype=torch.float64)
    c = projections(w, e)  # (B, K)
    # Ручная проекция для первого направления.
    n_points = w.reshape(B, K, -1).shape[-1] // C
    manual = (w[:, 0].reshape(B, -1) * e.reshape(B, -1)).sum(dim=1) / n_points
    assert torch.allclose(c[:, 0], manual, atol=1e-8)


def test_nppc_loss_finite_and_components():
    g = torch.Generator().manual_seed(1)
    B, K, C = 4, 4, 3
    grid = (5, 5)
    d = torch.randn(B, K, C, *grid, generator=g, dtype=torch.float64)
    w, nu = gram_schmidt(d)
    e = torch.randn(B, C, *grid, generator=g, dtype=torch.float64)
    loss, loss_dir, loss_var, c = nppc_loss(w, nu, e, 1.0, 1.0)
    assert loss.ndim == 0 and torch.isfinite(loss)
    assert loss_dir.ndim == 0 and loss_var.ndim == 0
    assert c.shape == (B, K)
    # L_dir отрицательна (максимизация объяснённой энергии), L_var >= 0.
    assert float(loss_dir) <= 0
    assert float(loss_var) >= 0


def test_nppc_loss_stop_gradient_on_var_target():
    """target |c|^2 в L_var оторван от графа (не влияет на градиенты c)."""
    g = torch.Generator().manual_seed(2)
    B, K, C = 2, 3, 2
    grid = (3, 3)

    def make():
        w = torch.randn(B, K, C, *grid, generator=g, dtype=torch.float64,
                        requires_grad=True)
        nu = torch.randn(B, K, generator=g, dtype=torch.float64, requires_grad=True)
        return w, nu

    e = torch.randn(B, C, *grid, generator=g, dtype=torch.float64)

    # L_var зависит только от nu: |c|^2 в target detached.
    w, nu = make()
    _, _, loss_var, _ = nppc_loss(w, nu, e, 1.0, 1.0)
    loss_var.backward()
    assert nu.grad is not None and torch.isfinite(nu.grad).all()
    assert w.grad is None, "L_var не должен давать градиент к направлениям"

    # Полная потеря даёт градиент к направлениям через L_dir.
    w2, nu2 = make()
    loss, _, _, _ = nppc_loss(w2, nu2, e, 1.0, 1.0)
    loss.backward()
    assert w2.grad is not None and torch.isfinite(w2.grad).all()
    assert nu2.grad is not None and torch.isfinite(nu2.grad).all()
