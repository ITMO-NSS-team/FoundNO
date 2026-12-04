"""Gram--Schmidt направлений (NPPC): ортогональность, дисперсии, радиус."""
from __future__ import annotations

import torch

from nppc.gram_schmidt import (
    explained_variance,
    gram_schmidt,
    inner,
    local_trace_radius,
)


def _gram(w):
    B, K = w.shape[0], w.shape[1]
    w_flat = w.reshape(B, K, -1)
    n_points = w_flat.shape[-1] // w.shape[2]
    return torch.einsum("bkn,bmn->bkm", w_flat, w_flat) / n_points


def test_gram_schmidt_orthonormal():
    g = torch.Generator().manual_seed(0)
    B, K, C = 4, 4, 3
    grid = (5, 6)
    d = torch.randn(B, K, C, *grid, generator=g, dtype=torch.float64)
    w, nu = gram_schmidt(d, eps=1e-8)
    assert w.shape == d.shape
    assert nu.shape == (B, K)
    G = _gram(w)
    eye = torch.eye(K, dtype=torch.float64).unsqueeze(0).expand(B, -1, -1)
    assert torch.allclose(G, eye, atol=1e-8)
    # Дисперсия — квадрат нормы ненормированного ортогонализованного направления.
    assert bool((nu >= 0).all())


def test_gram_schmidt_variance_equals_q_norm_sq():
    g = torch.Generator().manual_seed(1)
    d = torch.randn(2, 3, 2, 4, 4, generator=g, dtype=torch.float64)
    w, nu = gram_schmidt(d, eps=1e-8)
    # Нормированные w имеют единичную норму; nu — норма исходного q. Проверим
    # связь через масштаб: если нулевой эпсилон-эффект, nu = ||q||^2 = (scale)^2.
    # Здесь просто проверяем согласованность: nu совпадает с нормой исходных d
    # при K=1 (нет ортогонализации).
    d1 = d[:, :1]
    w1, nu1 = gram_schmidt(d1, eps=1e-8)
    n_points = d1[0, 0].numel() // d1.shape[2]
    q_norm_sq = (d1.reshape(d1.shape[0], -1) ** 2).sum(dim=1) / n_points
    assert torch.allclose(nu1.squeeze(1), q_norm_sq, atol=1e-8)


def test_local_trace_radius_positive():
    g = torch.Generator().manual_seed(2)
    w = torch.randn(3, 4, 2, 5, 5, generator=g, dtype=torch.float64)
    nu = torch.rand(3, 4, generator=g, dtype=torch.float64) + 0.1
    E = local_trace_radius(w, nu, eps=1e-8)
    assert E.shape == (3, 5, 5)
    assert bool((E > 0).all())


def test_explained_variance_bounds():
    g = torch.Generator().manual_seed(3)
    B, K, C = 3, 3, 2
    grid = (4, 4)
    w, _ = gram_schmidt(torch.randn(B, K, C, *grid, generator=g, dtype=torch.float64))
    e = torch.randn(B, C, *grid, generator=g, dtype=torch.float64)
    ev = explained_variance(w, e)
    assert ev.shape == (B,)
    # Доля объяснённой энергии <= 1 (не больше полной энергии остатка).
    assert bool((ev <= 1.0 + 1e-6).all()) and bool((ev >= 0).all())


def test_inner_normalization():
    a = torch.ones(2, 3, 4, dtype=torch.float64)
    b = torch.ones(2, 3, 4, dtype=torch.float64)
    assert torch.allclose(inner(a, b, n_points=4),
                          torch.tensor([3.0, 3.0], dtype=torch.float64))
