"""Голова UQNO: скалярный радиус ``E(a, x) = softplus(H(a)) + eps > 0``.

По техзаданию (метод B) голова ``H_ϑ`` выдаёт один канал на точку, после чего
``softplus`` и малый ``eps`` гарантируют положительность радиуса. Центр
предсказания — замороженный базовый прогноз ``û``.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from posthoc_common.head import PosthocUncertaintyHead


class UQNOHead(nn.Module):
    """Скалярный радиус ``E`` поверх ``PosthocUncertaintyHead`` с одним выходом."""

    def __init__(self, base: PosthocUncertaintyHead, eps: float = 1e-8):
        super().__init__()
        self.base = base
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raw = self.base(x)  # (B, 1, ...)
        return F.softplus(raw) + self.eps
