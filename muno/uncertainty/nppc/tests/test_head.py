"""Голова NPPC: форма выхода (w, nu), радиус, заморозка ядра."""
from __future__ import annotations

import torch

from posthoc_common.head import build_head
from nppc.head import NPPCHead


def test_nppc_head_shape(tiny, model_config):
    K, C = 3, tiny.out_channels
    base = build_head(tiny.core, head_in_channels=tiny.in_channels,
                      head_out_channels=K * C, model_config=model_config)
    head = NPPCHead(base, K=K, C=C).to(device=tiny.device)
    x = torch.randn(2, tiny.in_channels, *tiny.grid, dtype=tiny.dtype,
                    device=tiny.device)
    w, nu = head(x)
    assert w.shape == (2, K, C, *tiny.grid)
    assert nu.shape == (2, K)
    E = head.radius(w, nu)
    assert E.shape == (2, 1, *tiny.grid)
    assert bool((E > 0).all())


def test_nppc_head_freezes_core(tiny, model_config):
    K = 2
    head = build_head(tiny.core, head_in_channels=tiny.in_channels,
                      head_out_channels=K * tiny.out_channels,
                      model_config=model_config)
    before = {k: p.detach().clone() for k, p in tiny.core.named_parameters()}
    x = torch.randn(2, tiny.in_channels, *tiny.grid, dtype=tiny.dtype,
                    device=tiny.device)
    # Сырой выход P_2 (без Gram--Schmidt) — проверяем только заморозку ядра.
    z = head.lifting(x)
    z = head.core(z)
    z = head.projection_1(z)
    out = head.projection_2(z)
    out.sum().backward()
    for k, p in tiny.core.named_parameters():
        assert p.grad is None, f"core параметр {k} получил градиент"
        assert torch.equal(p.detach(), before[k]), f"core параметр {k} изменился"


def test_nppc_head_orthogonal_output(tiny, model_config):
    K, C = 4, tiny.out_channels
    head = NPPCHead(
        build_head(tiny.core, head_in_channels=tiny.in_channels,
                   head_out_channels=K * C, model_config=model_config),
        K=K, C=C,
    ).to(device=tiny.device)
    x = torch.randn(3, tiny.in_channels, *tiny.grid, dtype=tiny.dtype,
                    device=tiny.device)
    w, _ = head(x)
    w_flat = w.reshape(3, K, -1)
    n_points = w_flat.shape[-1] // C
    G = torch.einsum("bkn,bmn->bkm", w_flat, w_flat) / n_points
    eye = torch.eye(K, dtype=tiny.dtype, device=tiny.device).unsqueeze(0).expand(3, -1, -1)
    assert torch.allclose(G, eye, atol=1e-6)
