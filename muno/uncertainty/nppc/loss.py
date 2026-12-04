"""Функции потерь NPPC: направления (``L_dir``) и дисперсии (``L_var``).

``e_i = sg(ũ_i - ũ_hat_i)`` — нормализованный остаток базового predictor-а
(цель, а не параметр). Проекция остатка на ``k``-е направление::

    c_ik = <w_ik, e_i>

Потери (по техзаданию, метод A)::

    L_dir = -(1/B) sum_ik |c_ik|^2                (максимизация объяснённой энергии)
    L_var =  (1/B) sum_ik (nu_ik - sg(|c_ik|^2))^2 (подгонка дисперсии)
    L_NPPC = lambda_dir * L_dir + lambda_var * L_var

Stop-gradient на target ``|c_ik|^2`` в ``L_var`` обязателен — он не должен менять
оптимизацию направлений.
"""
from __future__ import annotations

import torch


def projections(w: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
    """Проекции остатка на направления ``c_ik = <w_ik, e_i>``.

    ``w`` — ``(B, K, C, *grid)``, ``e`` — ``(B, C, *grid)``; возвращает ``(B, K)``.
    """
    B, K, C = w.shape[0], w.shape[1], w.shape[2]
    w_flat = w.reshape(B, K, -1)
    e_flat = e.reshape(B, 1, -1)
    n_points = w_flat.shape[-1] // C
    return (w_flat * e_flat).sum(dim=-1) / n_points


def nppc_loss(
    w: torch.Tensor,
    nu: torch.Tensor,
    e: torch.Tensor,
    lambda_dir: float = 1.0,
    lambda_var: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Полная потеря NPPC.

    Возвращает ``(loss, loss_dir, loss_var, c)``; ``c`` — ``(B, K)`` проекции
    (для логирования/диагностики).
    """
    c = projections(w, e)  # (B, K)
    c2 = c ** 2
    B = c.shape[0]
    loss_dir = -c2.sum() / B
    loss_var = ((nu - c2.detach()) ** 2).sum() / B
    loss = lambda_dir * loss_dir + lambda_var * loss_var
    return loss, loss_dir, loss_var, c
