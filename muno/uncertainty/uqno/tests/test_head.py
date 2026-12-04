"""Голова UQNO: форма выхода ``(B, 1, ...)``, положительность, заморозка ядра."""
from __future__ import annotations

import torch

from posthoc_common.head import build_head
from uqno.head import UQNOHead


def test_uqno_head_shape_and_positivity(tiny, model_config):
    head = UQNOHead(build_head(tiny.core, head_in_channels=tiny.in_channels,
                                head_out_channels=1, model_config=model_config))
    head = head.to(device=tiny.device)
    x = torch.randn(2, tiny.in_channels, *tiny.grid, dtype=tiny.dtype,
                    device=tiny.device)
    E = head(x)
    assert E.shape == (2, 1, *tiny.grid)
    assert bool((E > 0).all()) and bool(torch.isfinite(E).all())


def test_uqno_head_freezes_core(tiny, model_config):
    head = build_head(tiny.core, head_in_channels=tiny.in_channels,
                      head_out_channels=1, model_config=model_config)
    before = {k: p.detach().clone() for k, p in tiny.core.named_parameters()}
    x = torch.randn(2, tiny.in_channels, *tiny.grid, dtype=tiny.dtype,
                    device=tiny.device)
    out = head(x)
    out.sum().backward()
    for k, p in tiny.core.named_parameters():
        assert p.grad is None, f"core параметр {k} получил градиент"
        assert torch.equal(p.detach(), before[k]), f"core параметр {k} изменился"
    # Обучаемые параметры головы (lifting/proj1/proj2) получили градиенты.
    grads = [p.grad for p in head.parameters() if p.requires_grad]
    assert grads and any(g is not None and torch.isfinite(g).all() for g in grads)


def test_uqno_head_trainable_params_exclude_core(tiny, model_config):
    head = build_head(tiny.core, head_in_channels=tiny.in_channels,
                      head_out_channels=1, model_config=model_config)
    core_ids = {id(p) for p in tiny.core.parameters()}
    trainable = [p for p in head.parameters() if p.requires_grad]
    assert trainable, "нет обучаемых параметров головы"
    assert all(id(p) not in core_ids for p in trainable)
