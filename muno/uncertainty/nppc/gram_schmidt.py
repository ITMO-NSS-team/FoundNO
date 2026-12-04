"""Последовательная ортогонализация направлений (Gram--Schmidt) со stop-gradient.

По техзаданию (метод A / NPPC) голова выдаёт ``K`` ненормированных направлений
``d_k`` формы ``(C, *grid)``, которые приводятся к ортонормированным ``w_k``
последовательной ортогонализацией::

    q_1 = d_1
    q_k = d_k - sum_{l<k} <d_k, sg(w_l)> sg(w_l)
    w_k = q_k / max(||q_k||_H, eps_GS)

Скалярное произведение — нормированное дискретное: ``<v,z> = (1/N) sum_j v(x_j)^T
z(x_j)`` по всем ``C`` каналам и ``N`` точкам (пространство + время).
Stop-gradient на предыдущих ``w_l`` обязателен для совместного обучения
нескольких направлений. Дисперсия вдоль направления кодируется нормой
ненормированного ортогонализованного направления: ``nu_k = ||q_k||_H^2``.
"""
from __future__ import annotations

import torch


def inner(a: torch.Tensor, b: torch.Tensor, n_points: int) -> torch.Tensor:
    """Нормированное дискретное скалярное произведение ``(1/N) sum a*b``.

    ``a``/``b`` — одной формы ``(B, ...)``; суммирование по всем осям, кроме
    батчевой. ``n_points`` — число точек ``N`` (произведение пространственно-
    временной сетки), НЕ включая каналы.
    """
    return (a * b).sum(dim=tuple(range(1, a.dim()))) / n_points


def gram_schmidt(d: torch.Tensor, eps: float = 1e-8) -> tuple[torch.Tensor, torch.Tensor]:
    """Ортонормированные направления ``w`` и дисперсии ``nu`` по ``d``.

    ``d`` — ``(B, K, C, *grid)``. Возвращает ``(w, nu)``: ``w`` той же формы
    (единичная норма в ``H``), ``nu`` — ``(B, K)`` = ``||q_k||_H^2``.
    """
    B, K, C = d.shape[0], d.shape[1], d.shape[2]
    n_elems = d[0, 0].numel()  # C * N
    n_points = n_elems // C
    flat = d.reshape(B, K, n_elems)  # (B, K, C*N)

    q_list: list[torch.Tensor] = []
    w_list: list[torch.Tensor] = []
    nu_list: list[torch.Tensor] = []
    for k in range(K):
        dk = flat[:, k]  # (B, C*N)
        qk = dk
        for l in range(k):
            wl = w_list[l].detach()  # stop-gradient на предыдущих направлениях
            coeff = inner(dk, wl, n_points).unsqueeze(1)  # <d_k, sg(w_l)>
            qk = qk - coeff * wl
        q_norm = inner(qk, qk, n_points)  # (B,)
        norm = torch.sqrt(q_norm.clamp_min(0.0))
        wk = qk / torch.clamp(norm, min=eps).unsqueeze(1)
        q_list.append(qk)
        w_list.append(wk)
        nu_list.append(q_norm)

    w = torch.stack(w_list, dim=1).reshape(B, K, C, *d.shape[3:])
    nu = torch.stack(nu_list, dim=1)  # (B, K)
    return w, nu


def local_trace_radius(w: torch.Tensor, nu: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Локальный маргинальный радиус ``E_PC`` из диагонали ковариации.

    ``E_PC(a, x) = sqrt(sum_k nu_k * ||w_k(x)||_2^2 + eps)``, где
    ``||w_k(x)||_2`` — норма по каналам ``C`` в точке ``x``. ``w`` — ``(B, K, C,
    *grid)``, ``nu`` — ``(B, K)``; возвращает ``(B, *grid)``.
    """
    w_sq = (w ** 2).sum(dim=2)  # (B, K, *grid)
    nu_sh = nu.reshape(w.shape[0], w.shape[1], *([1] * (w_sq.dim() - 2)))
    return torch.sqrt((nu_sh * w_sq).sum(dim=1) + eps)


def explained_variance(w: torch.Tensor, e: torch.Tensor, n_points: int | None = None) -> torch.Tensor:
    """Доля энергии остатка ``e``, объяснённая подпространством ``w``.

    ``EV_K(i) = sum_k |<w_ik, e_i>|^2 / (||e_i||^2 + eps)``. ``w`` — ``(B, K, C,
    *grid)``, ``e`` — ``(B, C, *grid)``; возвращает ``(B,)``.
    """
    B, K, C = w.shape[0], w.shape[1], w.shape[2]
    w_flat = w.reshape(B, K, -1)  # (B, K, C*N)
    e_flat = e.reshape(B, 1, -1)  # (B, 1, C*N)
    if n_points is None:
        n_points = w_flat.shape[-1] // C
    c = (w_flat * e_flat).sum(dim=-1) / n_points  # (B, K)
    c2 = c ** 2
    e_norm2 = (e_flat[:, 0] ** 2).sum(dim=-1) / n_points  # (B,)
    return c2.sum(dim=1) / (e_norm2 + 1e-12)
