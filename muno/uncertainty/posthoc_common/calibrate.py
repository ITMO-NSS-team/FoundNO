"""Конформная калибровка скалярного радиуса ошибки (UQNO, arXiv:2402.01960).

Радиус ``E(a, x)`` — один скаляр на точку (норма по нормализованным каналам
остатка). В отличие от LUNO, где ``lambda`` подбирается поканально, здесь
калибруется ОДИН скаляр ``lambda`` по точечным отношениям::

    q_ij = || S^{-1}(u_ij - û_ij) ||_2 / (E(a_i, x_ij) + eps)

Калибровка переиспользует ``luno_torch.conformal.calibrate_lambda``, передавая
каждый калибровочный сэмпл как один «канал» формы ``(1, m_i)``.
"""
from __future__ import annotations

import math

import torch

from luno_torch.conformal import calibrate_lambda, functional_coverage


def channel_norm_residual(pred_norm: torch.Tensor, target_norm: torch.Tensor) -> torch.Tensor:
    """Норма остатка по нормализованным каналам ``||ũ - ũ_hat||_2``.

    ``pred_norm``/``target_norm`` — ``(B, C, ...)``; возвращает ``(B, ...)`` —
    по одной величине на точку (норма по оси канала 1).
    """
    if pred_norm.shape != target_norm.shape:
        raise ValueError(
            f"channel_norm_residual: формы {tuple(pred_norm.shape)} и "
            f"{tuple(target_norm.shape)} не совпадают."
        )
    diff = pred_norm.double() - target_norm.double()
    return torch.sqrt((diff ** 2).sum(dim=1))


def radius_ratios(pred_norm: torch.Tensor, E: torch.Tensor,
                  target_norm: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Точечные отношения ``r / (E + eps)`` формы ``(1, m)``.

    ``E`` — скалярный радиус ``(B, ...)`` (или ``(B, 1, ...)``); ``pred_norm``/
    ``target_norm`` — ``(B, C, ...)``. Внутри используется норма по каналам.
    """
    r = channel_norm_residual(pred_norm, target_norm)  # (B, ...)
    E = E.double()
    if E.dim() == r.dim() + 1 and E.shape[1] == 1:
        E = E.squeeze(1)
    if E.shape != r.shape:
        raise ValueError(
            f"radius_ratios: E {tuple(E.shape)} не совпадает с r {tuple(r.shape)}."
        )
    ratio = r / (E + eps)
    ratio = torch.where(torch.isnan(ratio), torch.zeros_like(ratio), ratio)
    return ratio.reshape(1, -1)


def calibrate_radius(ratios: list, alpha: float, delta: float,
                     hoeffding_share: float = 0.5) -> dict:
    """Один скаляр ``lambda`` по списку точечных отношений ``(1, m_i)``.

    Возвращает словарь как у :func:`luno_torch.conformal.calibrate_lambda`, но
    ``lambda`` приводится к скаляру ``float``.
    """
    out = calibrate_lambda(ratios, alpha, delta, hoeffding_share)
    out["lambda"] = float(out["lambda"][0])
    return out


def radius_coverage(pred_norm: torch.Tensor, E: torch.Tensor,
                    target_norm: torch.Tensor, lam: float,
                    eps: float = 1e-8) -> torch.Tensor:
    """Доля точек, покрытых шаром радиуса ``lam * E`` (норма по каналам).

    Возвращает скаляр ``float`` (доля точек одной функции).
    """
    ratio = radius_ratios(pred_norm, E, target_norm, eps)
    return float(functional_coverage(ratio, torch.tensor([lam], dtype=ratio.dtype)).item())
