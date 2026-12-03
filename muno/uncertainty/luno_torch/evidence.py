"""Выбор prior precision ``delta`` по evidence линеаризованной модели.

Критерий не смотрит на покрытие: ``delta`` (и шум правдоподобия ``sigma^2``)
максимизируют маргинальное правдоподобие линеаризованного Лапласа
(MacKay 1992; Immer et al. 2021, "Scalable marginal likelihood estimation for
model selection in deep learning"; Antorán et al. 2022, "Adapting the
linearised Laplace model evidence for modern deep learning")::

    log Z(delta, sigma^2) = -R / (2 sigma^2) - (n_obs / 2) log(2 pi sigma^2)
                            - delta / 2 ||theta*||^2 + (d / 2) log delta
                            - 1/2 log det(a G + delta I),

    a = n_scale / (2 sigma^2).

Здесь ``G`` -- кривизна в соглашении кода, ``2 sum_s J_s^T J_s`` по ``N_s``
сэмплам GGN (гессиан суммы квадратов, см. ``GGNMatvec``), а ``n_scale = N / N_s``
переносит её на ``N`` функций датасета. Prior -- ``N(0, delta^{-1} I)`` на
линеаризуемых весах, ``theta*`` -- их обученные значения. ``R`` и ``n_obs`` --
сумма квадратов остатков и число наблюдений на тех же ``N`` функциях.

Условия стационарности (неподвижная точка MacKay)::

    delta  = gamma / ||theta*||^2,
    sigma^2 = R / (n_obs - gamma),
    gamma  = sum_i a g_i / (a g_i + delta)   (эффективное число параметров),

``g_i`` -- собственные значения ``G``. При фиксированном ``sigma^2``
``gamma(delta)/delta`` строго убывает, поэтому ``delta`` -- единственный корень
(ищется бисекцией по ``log delta``), а ``sigma^2`` обновляется по очереди до
сходимости.

Перевод в параметризацию ``create_luno_cov`` (``Sigma = T (p I + G)^{-1}``)::

    (a G + delta I)^{-1} = (1/a) (G + (delta/a) I)^{-1}
    =>  prior_prec = delta / a,  temperature = 1 / a.

Низкоранговая GGN: вне ``span(U)`` кривизна считается нулевой -- так же, как
в предиктиве, поэтому evidence и предиктив согласованы. Но ``gamma <= rank``,
и при малом ранге ``delta`` смещён вниз (см. ``gamma_saturation`` в отчёте).
"""
from __future__ import annotations

import math

import torch

from .ggn import LowRankTerms
from .kfac import KFACTerms


def curvature_spectrum(terms, d: int):
    """Собственные значения кривизны ``G`` (соглашение кода) с кратностями.

    ``LowRankTerms``: ``S`` с кратностью 1, остальные ``d - k`` направлений --
    нулевые. ``KFACTerms``: блок ``R`` моды ``k`` -- ``a_i b_j / (2N)`` с
    кратностью 2 (Re/Im, см. ``tests/test_kfac._dense_kfac_precision``),
    ``W`` -- ``bW_o aW_i / (N X)``, bias -- ``bb``.

    Возвращает ``(values, mults)`` -- float64 на CPU.
    """
    if isinstance(terms, KFACTerms):
        N, X = terms.n_samples, terms.n_points
        ab = (terms.a.unsqueeze(-1) * terms.b.unsqueeze(-2)).reshape(-1) / (2.0 * N)
        abW = (terms.bW.unsqueeze(-1) * terms.aW.unsqueeze(-2)).reshape(-1) / float(N * X)
        vals = [ab.double().cpu(), abW.double().cpu()]
        mults = [torch.full_like(vals[0], 2.0), torch.ones_like(vals[1])]
        if terms.bb is not None:
            vals.append(terms.bb.double().cpu())
            mults.append(torch.ones_like(vals[-1]))
        values, mults = torch.cat(vals), torch.cat(mults)
        if int(mults.sum()) != d:
            raise ValueError(
                f"KFAC-спектр покрывает {int(mults.sum())} параметров, а d={d}: "
                "раскладка весов последнего блока не совпала с факторами."
            )
        return values.clamp_min(0.0), mults
    if isinstance(terms, LowRankTerms):
        S = terms.S.double().cpu().clamp_min(0.0)
        return S, torch.ones_like(S)
    raise TypeError(f"curvature_spectrum: неизвестный тип кривизны {type(terms).__name__}")


def _gamma(values, mults, a, delta):
    av = a * values
    return float((mults * av / (av + delta)).sum())


def _solve_delta(values, mults, a, theta_sq, lo=-80.0, hi=80.0, iters=200):
    """Корень ``gamma(delta) / delta = ||theta||^2`` бисекцией по ``ln delta``."""
    def f(u):
        g = _gamma(values, mults, a, math.exp(u))
        return (math.log(g) if g > 0 else -math.inf) - u - math.log(theta_sq)

    if f(lo) < 0:
        raise ValueError(
            "evidence: gamma/delta < ||theta||^2 даже при delta = e^-80 -- "
            "кривизна практически нулевая."
        )
    if f(hi) > 0:
        return math.exp(hi)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0:
            lo = mid
        else:
            hi = mid
    return math.exp(0.5 * (lo + hi))


def log_evidence(values, mults, d, theta_sq, delta, sigma2, n_scale, resid_sq, n_obs):
    """``log Z`` (см. модульный docstring) на ``N`` функциях."""
    a = n_scale / (2.0 * sigma2)
    k = float(mults.sum())
    logdet = float((mults * torch.log(a * values + delta)).sum()) + (d - k) * math.log(delta)
    R, n = n_scale * resid_sq, n_scale * n_obs
    return (-R / (2.0 * sigma2) - 0.5 * n * math.log(2.0 * math.pi * sigma2)
            - 0.5 * delta * theta_sq + 0.5 * d * math.log(delta) - 0.5 * logdet)


def optimize_evidence(terms, theta: torch.Tensor, resid_sq: float, n_obs: int,
                      n_scale: float = 1.0, max_iter: int = 100,
                      tol: float = 1e-10) -> dict:
    """Максимизирует evidence по ``(delta, sigma^2)``; см. модульный docstring.

    ``theta`` -- обученные линеаризуемые веса (prior центрирован в нуле),
    ``resid_sq``/``n_obs`` -- сумма квадратов остатков и число наблюдений на
    ``N_s`` сэмплах GGN (нормированное пространство выхода), ``n_scale = N/N_s``.

    Без кривизны (метод Iso) evidence по ``delta`` вырождается (максимум при
    ``delta -> 0``); тогда берётся ML-оценка prior по самим весам,
    ``delta = d / ||theta||^2``, и ``method = "weights-ml"``.
    """
    d = int(theta.numel())
    theta_sq = float(theta.double().pow(2).sum())
    if theta_sq <= 0:
        raise ValueError("evidence: ||theta*||^2 = 0 -- prior N(0, 1/delta) не определён.")
    if n_obs <= 0 or resid_sq <= 0:
        raise ValueError(f"evidence: остатки на train пусты (R={resid_sq}, n_obs={n_obs}).")
    sigma2 = resid_sq / n_obs
    values, mults = curvature_spectrum(terms, d)
    k = float(mults[values > 0].sum())

    if k == 0:
        delta = d / theta_sq
        return {
            "method": "weights-ml", "delta": delta, "sigma2": sigma2,
            "gamma": 0.0, "rank": 0, "d": d, "theta_sq": theta_sq,
            "n_scale": n_scale, "prior_prec": delta, "temperature": 1.0,
            "log_evidence": None, "iterations": 0, "gamma_saturation": None,
        }

    delta = None
    for it in range(1, max_iter + 1):
        a = n_scale / (2.0 * sigma2)
        delta = _solve_delta(values, mults, a, theta_sq)
        gamma = _gamma(values, mults, a, delta)
        new_sigma2 = n_scale * resid_sq / (n_scale * n_obs - gamma)
        done = abs(new_sigma2 - sigma2) <= tol * sigma2
        sigma2 = new_sigma2
        if done:
            break
    a = n_scale / (2.0 * sigma2)
    delta = _solve_delta(values, mults, a, theta_sq)
    gamma = _gamma(values, mults, a, delta)
    return {
        "method": "evidence", "delta": delta, "sigma2": sigma2, "gamma": gamma,
        "rank": int(k), "d": d, "theta_sq": theta_sq, "n_scale": n_scale,
        "prior_prec": delta / a, "temperature": 1.0 / a,
        "log_evidence": log_evidence(values, mults, d, theta_sq, delta, sigma2,
                                     n_scale, resid_sq, n_obs),
        "iterations": it,
        # gamma / (число направлений с кривизной): ~1 -- все направления
        # определены данными, и delta упирается в ранг аппроксимации.
        "gamma_saturation": gamma / k,
    }
