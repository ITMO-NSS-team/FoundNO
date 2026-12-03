"""Конформная калибровка с функциональным покрытием (UQNO, Ma et al. 2024).

arXiv:2402.01960, "Calibrated Uncertainty Quantification for Operator Learning
via Conformal Prediction". Гарантия -- риск-контролирующая полоса:

    P_{(a,u)} [ E_x 1{ u(x) in C_lambda(a)(x) } < 1 - alpha ] <= delta,

то есть с вероятностью ``>= 1 - delta`` по функциям покрыто не меньше
``1 - alpha`` точек области. Полоса -- шар радиуса ``lambda * E(a)(x)``
вокруг предсказания. У UQNO ``E`` -- отдельный квантильный оператор; у нас
это уже имеющийся std LUNO, а ``lambda`` подбирается конформно на отложенной
калибровочной выборке (сплит, не пересекающийся с подбором ``prior_prec``).

Алгоритм (Algorithm 1 статьи):

1. На каждом калибровочном сэмпле -- нормированные остатки
   ``r_j = |u(x_j) - mean(x_j)| / std(x_j)``, ``j = 1..m``.
2. Скор сэмпла -- ``k``-я порядковая статистика, ``k = ceil(m (1 - alpha + t))``:
   при ``lambda >= score`` на сэмпле покрыто ``>= m (1 - alpha + t)`` точек.
3. ``t`` -- поправка Хёфдинга за конечное число точек:
   ``exp(-2 m t^2) = delta_pts``. Она нужна, когда покрытие понимается как
   доля непрерывной области, а не сетки. Остаток ``delta_cal = delta - delta_pts``
   уходит на конформный квантиль по функциям.
4. ``lambda = ceil((n + 1)(1 - delta_cal))``-я порядковая статистика скоров
   (при индексе > n -- ``inf``: калибровочных функций слишком мало).

Каналы калибруются независимо (свой ``lambda`` на канал, область -- все
точки канала по пространству и времени): у каналов разный масштаб и разное
качество std, а гарантия выполняется для каждого канала отдельно.
"""
from __future__ import annotations

import math

import torch


def hoeffding_slack(m: int, delta: float, hoeffding_share: float = 0.5):
    """``(t, delta_cal)`` для ``m`` точек на функцию.

    ``hoeffding_share`` -- доля ``delta``, отдаваемая на неравенство Хёфдинга
    (``exp(-2 m t^2) = share * delta``); остаток -- на конформный квантиль.
    ``share = 0`` -- без поправки (``t = 0``): покрытие понимается как доля
    точек той же сетки, на которой считается метрика.
    """
    if not 0.0 < delta < 1.0:
        raise ValueError(f"delta должен быть в (0, 1), получено {delta}")
    if not 0.0 <= hoeffding_share < 1.0:
        raise ValueError(f"hoeffding_share должен быть в [0, 1), получено {hoeffding_share}")
    if m < 1:
        raise ValueError(f"m должно быть >= 1, получено {m}")
    if hoeffding_share == 0.0:
        return 0.0, float(delta)
    delta_pts = hoeffding_share * delta
    t = math.sqrt(math.log(1.0 / delta_pts) / (2.0 * m))
    return t, float(delta - delta_pts)


def normalized_residuals(pred, std, target, n_channels: int) -> torch.Tensor:
    """``|pred - target| / std`` формы ``(C, m)`` в float64.

    ``0/0`` (нулевые и остаток, и std) -- точка покрыта при любом ``lambda``,
    поэтому ``0``. ``std == 0`` при ненулевом остатке -- ``+inf``: такую точку
    никакой ``lambda`` не покроет.
    """
    # Формы могут различаться (плоский выход модели против (B, C, ...) у target),
    # поэтому к (C, m) приводится каждый тензор до вычитания.
    r = (pred.double().reshape(n_channels, -1)
         - target.double().reshape(n_channels, -1)).abs()
    s = std.double().reshape(n_channels, -1)
    ratio = r / s
    return torch.where(torch.isnan(ratio), torch.zeros_like(ratio), ratio)


def sample_scores(ratio: torch.Tensor, alpha: float, t: float) -> torch.Tensor:
    """Скор сэмпла по каналам: ``k``-я наименьшая из ``ratio[c]``, ``(C,)``.

    ``k = ceil(m (1 - alpha + t))``, обрезанный в ``[1, m]`` (``t > alpha`` --
    берётся максимум, это консервативно и гарантию не ломает).
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha должен быть в (0, 1), получено {alpha}")
    m = ratio.shape[-1]
    # Защита от 0.9*m = 58981.000000001 -> лишний индекс.
    k = math.ceil(m * (1.0 - alpha + t) - 1e-9)
    k = min(max(k, 1), m)
    return torch.kthvalue(ratio, k, dim=-1).values


def conformal_lambda(scores: torch.Tensor, delta_cal: float) -> torch.Tensor:
    """``lambda`` по каналам из скоров ``(n, C)``: конформный квантиль.

    ``k = ceil((n + 1)(1 - delta_cal))``-я порядковая статистика; при
    ``k > n`` -- ``inf`` (для конечной полосы нужно
    ``n >= (1 - delta_cal) / delta_cal``).
    """
    if not 0.0 < delta_cal < 1.0:
        raise ValueError(f"delta_cal должен быть в (0, 1), получено {delta_cal}")
    n = scores.shape[0]
    if n == 0:
        raise ValueError("conformal_lambda: нет ни одного калибровочного скора.")
    k = math.ceil((n + 1) * (1.0 - delta_cal) - 1e-9)
    if k > n:
        return torch.full(scores.shape[1:], float("inf"), dtype=scores.dtype,
                          device=scores.device)
    return torch.kthvalue(scores, max(k, 1), dim=0).values


def min_calibration_size(delta_cal: float) -> int:
    """Минимальное ``n``, при котором ``conformal_lambda`` конечен."""
    n = 1
    while math.ceil((n + 1) * (1.0 - delta_cal) - 1e-9) > n:
        n += 1
    return n


def calibrate_lambda(ratios: list, alpha: float, delta: float,
                     hoeffding_share: float = 0.5) -> dict:
    """Полный шаг калибровки по списку ``ratio`` сэмплов (каждый ``(C, m_i)``).

    При разном ``m_i`` (разные сетки) ``t`` берётся по ``min m_i`` -- как
    консервативный вариант в приложении A статьи.
    """
    if not ratios:
        raise ValueError("calibrate_lambda: пустая калибровочная выборка.")
    m_min = min(int(r.shape[-1]) for r in ratios)
    t, delta_cal = hoeffding_slack(m_min, delta, hoeffding_share)
    scores = torch.stack([sample_scores(r, alpha, t) for r in ratios])  # (n, C)
    lam = conformal_lambda(scores, delta_cal)
    return {
        "lambda": lam.cpu().tolist(),
        "alpha": float(alpha),
        "delta": float(delta),
        "hoeffding_share": float(hoeffding_share),
        "t": float(t),
        "delta_cal": float(delta_cal),
        "m_min": m_min,
        "n": len(ratios),
        "n_min": min_calibration_size(delta_cal),
        "scores": scores.cpu(),
    }


def functional_coverage(ratio: torch.Tensor, lam) -> torch.Tensor:
    """Доля покрытых точек по каналам, ``(C,)``: ``mean_j 1{ratio[c, j] <= lambda_c}``."""
    lam = torch.as_tensor(lam, dtype=ratio.dtype, device=ratio.device).reshape(-1, 1)
    return (ratio <= lam).double().mean(dim=-1)
