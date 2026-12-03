from __future__ import annotations

import math

import torch

# Порог "std близкий к нулю" ОТНОСИТЕЛЬНО масштаба сигнала: пиксель считается
# валидным, если std >= STD_REL_FLOOR * scale (scale -- RMS сигнала этого поля).
# std_raw = std_norm*(norm.std+eps), а std_norm ~ sqrt(prior_prec), поэтому
# абсолютный порог "плыл" бы вместе с калибровкой; относительный -- нет.
STD_REL_FLOOR = 1e-4


def std_valid_mask(std, scale, rel=STD_REL_FLOOR):
    """Маска валидных по std элементов: конечный std и std >= rel*scale.

    ``scale`` -- характерный масштаб сигнала (обычно RMS(|target|)) того же
    сэмпла. Отбрасывает std==0/nan и near-zero std, которые иначе дают
    гигантские chi2/nll.
    """
    return torch.isfinite(std) & (std > 0) & (std >= rel * scale)


def standardized_residual(pred_mean, pred_std, target):
    """Поэлементный |mean - target| / std (для фильтрации и chi2/nll по элементам).

    На нулевом std даёт inf/nan -- вызывающий обязан сначала применить
    ``std_valid_mask``.
    """
    return (pred_mean.reshape(-1) - target.reshape(-1)).abs() / pred_std.reshape(-1)


def nll_gaussian(mean: torch.Tensor, std: torch.Tensor, target: torch.Tensor, scaled: bool = True) -> torch.Tensor:
    """Negative log-likelihood under a diagonal Gaussian predictive.

    Per-element:
        nll = 0.5 * ((target - mean) / std)^2 + log(std * sqrt(2 pi))
    ``scaled=True`` returns the mean over elements (laplax ``nll_gaussian`` default).
    """
    std_ext = std.reshape(-1)
    mean_ext = mean.reshape(-1)
    target_ext = target.reshape(-1)
    eps = torch.finfo(std_ext.dtype).eps
    std_safe = std_ext.clamp_min(eps)
    nll = (
        0.5 * ((target_ext - mean_ext) / std_safe) ** 2
        + std_safe.log()
        + 0.5 * torch.log(torch.tensor(2.0 * torch.pi, dtype=std_ext.dtype, device=std_ext.device))
    )
    if scaled:
        return nll.mean()
    return nll.sum()


def chi_squared(pred_mean, pred_std, target, *, averaged=True):
    """Эквивалент laplax ``chi_squared``: (y - mean)^2 / std^2.

    ``averaged=True`` -- среднее по элементам, иначе сумма.
    """
    pm = pred_mean.reshape(-1)
    ps = pred_std.reshape(-1)
    tg = target.reshape(-1)
    val = (pm - tg) ** 2 / ps**2
    return val.mean() if averaged else val.sum()


def chi_squared_zero(pred_mean, pred_std, target, *, averaged=True):
    """Калибровочный критерий ``|chi_squared - 1|`` (laplax ``chi_squared_zero``)."""
    return torch.abs(chi_squared(pred_mean, pred_std, target, averaged=averaged) - 1)


# ----------------------------------------------------------------------------
# Шумовой пол sigma_n^2 (после delta по evidence, до конформного lambda)
# ----------------------------------------------------------------------------

# Сетка sigma_n^2 по каналу: scale_c^2 * 10^g, плюс кандидат 0 (без пола).
# scale_c -- std нормализатора канала (raw-единицы), поэтому сетка не зависит
# от масштаба поля.
NOISE_GRID_LOG10 = (-10.0, 1.0, 111)


class NoiseFloorAccumulator:
    """Подбор поканального шумового пола по гауссову NLL на калибровочной части.

    Предиктивная дисперсия ``var = std_epi^2 + sigma_n,c^2``; ``sigma_n,c^2``
    минимизирует средний по элементам канала NLL
    ``0.5 r^2 / var + 0.5 log var`` при фиксированном ``delta``. Суммы копятся
    по сетке на лету (без хранения полей). Кандидат 0 при ``std_epi = 0``
    даёт ``inf`` и проигрывает сам.
    """

    def __init__(self, scale_c: torch.Tensor, grid_log10=NOISE_GRID_LOG10):
        lo, hi, n = grid_log10
        rel = torch.cat([torch.zeros(1, dtype=torch.float64),
                         torch.logspace(lo, hi, int(n), dtype=torch.float64)])
        # (C, G): кандидаты по каналу.
        self.grid = scale_c.double().cpu().reshape(-1, 1) ** 2 * rel.reshape(1, -1)
        self.nll = torch.zeros_like(self.grid)
        self.count = torch.zeros(self.grid.shape[0], dtype=torch.float64)

    def add(self, mean_raw, std_raw, target_raw, n_channels: int) -> None:
        r2 = (mean_raw.double().reshape(n_channels, -1)
              - target_raw.double().reshape(n_channels, -1)) ** 2
        v = std_raw.double().reshape(n_channels, -1) ** 2
        grid = self.grid.to(r2.device)
        for j in range(grid.shape[1]):
            var = v + grid[:, j:j + 1]
            el = 0.5 * r2 / var + 0.5 * torch.log(var)
            el = torch.where(torch.isnan(el), torch.full_like(el, float("inf")), el)
            self.nll[:, j] += el.sum(dim=1).cpu()
        self.count += r2.shape[1]

    def result(self) -> dict:
        if not bool((self.count > 0).all()):
            raise ValueError("NoiseFloorAccumulator: нет ни одного сэмпла.")
        nll = self.nll / self.count.reshape(-1, 1) + 0.5 * math.log(2.0 * math.pi)
        best = nll.argmin(dim=1)
        rows = torch.arange(nll.shape[0])
        n_grid = nll.shape[1]
        return {
            "noise_var": self.grid[rows, best].tolist(),
            "nll": nll[rows, best].tolist(),
            "nll_without_floor": nll[:, 0].tolist(),
            # Оптимум на верхнем крае сетки -- пол доминирует над std (или сетку
            # пора расширить).
            "at_upper_edge": [int(b) == n_grid - 1 for b in best],
        }
