"""Голова NPPC: ``K`` коррелированных направлений ошибки.

Выход ``P_2`` — ``K·C`` каналов, reshape в ``K`` полей ``(C, *grid)``, которые
приводятся к ортонормированным направлениям ``w`` с дисперсиями ``nu``
(:func:`nppc.gram_schmidt.gram_schmidt`). Локальный радиус для конформной
калибровки — ``E_PC`` (:func:`nppc.gram_schmidt.local_trace_radius`).
"""
from __future__ import annotations

import torch
from torch import nn

from posthoc_common.head import PosthocUncertaintyHead
from nppc.gram_schmidt import gram_schmidt, local_trace_radius


class NPPCHead(nn.Module):
    """``K`` направлений ``w`` и дисперсии ``nu`` поверх ``PosthocUncertaintyHead``."""

    def __init__(self, base: PosthocUncertaintyHead, K: int, C: int,
                 eps_gs: float = 1e-8):
        super().__init__()
        self.base = base
        self.K = K
        self.C = C
        self.eps_gs = eps_gs

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raw = self.base(x)  # (B, K*C, *grid)
        B = raw.shape[0]
        d = raw.reshape(B, self.K, self.C, *raw.shape[2:])
        w, nu = gram_schmidt(d, self.eps_gs)
        return w, nu

    def radius(self, w: torch.Tensor, nu: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        """Локальный маргинальный радиус ``E_PC`` по ``(w, nu)``, форма ``(B, 1, ...)``."""
        return local_trace_radius(w, nu, eps).unsqueeze(1)
