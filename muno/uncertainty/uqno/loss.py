"""Generalized quantile loss для радиуса (метод UQNO, arXiv:2402.01960).

Квантильная (pinball) потеря для уровня ``tau = 1 - alpha``::

    rho_tau(r - E) = tau (r - E)        при r > E,
                     (1 - tau) (E - r)  при r <= E.

где ``r(x) = || S^{-1}(u(x) - û(x)) ||_2`` — норма остатка по нормализованным
каналам. Минимизатор ``E`` — квантиль ``Q_{1-alpha}`` распределения остатков
(НЕ ``Q_alpha``): в arXiv v1 печатная формула (5) даёт веса ``alpha`` и
``1 - alpha`` в обратном порядке относительно текста, поэтому реализован
вариант с ``tau = 1 - alpha`` и добавлен unit-тест направления.
"""
from __future__ import annotations

import torch

from posthoc_common.calibrate import channel_norm_residual


def quantile_loss(
    pred_norm: torch.Tensor,
    E: torch.Tensor,
    target_norm: torch.Tensor,
    alpha: float = 0.1,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Дискретный functional quantile loss по точкам (среднее).

    ``pred_norm``/``target_norm`` — ``(B, C, ...)``; ``E`` — ``(B, ...)`` или
    ``(B, 1, ...)`` радиус. Возвращает скаляр.
    """
    r = channel_norm_residual(pred_norm, target_norm)  # (B, ...)
    E = E.double()
    if E.dim() == r.dim() + 1 and E.shape[1] == 1:
        E = E.squeeze(1)
    if E.shape != r.shape:
        raise ValueError(
            f"quantile_loss: E {tuple(E.shape)} не совпадает с r {tuple(r.shape)}."
        )
    tau = 1.0 - alpha
    diff = r - E
    per_point = torch.where(diff > 0, tau * diff, (1.0 - tau) * (-diff))
    return per_point.mean()
