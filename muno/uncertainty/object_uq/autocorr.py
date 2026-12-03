"""Пространственная автокорреляция поля (ошибки) по теореме Винера -- Хинчина.

Для каждой пары (канал ``c``, момент ``t``) и каждого сэмпла:

1. ``e' = e - <e>`` -- поле без среднего по пространству (``demean=True``);
2. спектр мощности ``S(k) = |F[e'](k)|²`` (``torch.fft.fftn`` по пространству);
3. автоковариация -- обратное преобразование спектра (Винер -- Хинчин):
   ``C(Δ) = F⁻¹[S](Δ) / N``; ``C(0) = Var(e')``;
4. радиальное усреднение по кольцам ``|Δ| ∈ [r - ½, r + ½)`` (в пикселях),
   ``r = 0 .. min(размеров) // 2``;
5. нормировка ``ρ(r) = C(r) / C(0)``, т.е. ``ρ(0) = 1``.

Длина корреляции ``L = ∫₀^{r_max} ρ(r) dr`` (трапеции, в пикселях) -- одно
число на (канал, t). Дополнительно ``L_zc`` -- тот же интеграл до первого
перехода ``ρ`` через ноль (хвост ``ρ`` на больших ``r`` шумный и знакопеременный,
``L_zc`` к нему не чувствителен).

По сэмплам усредняются уже нормированные ``ρ(r)`` (каждый сэмпл с весом 1,
независимо от величины ошибки), ``L`` -- среднее по сэмплам ``L`` (то же, что
``L`` от средней ``ρ``, пока нет nan).

Граница (``padding``):

* ``periodic`` -- круговая корреляция FFT как есть; верно для периодических
  доменов (CFD, турбулентность), на непериодических край "склеивается";
* ``zero`` -- поле дополняется нулями до ``2n`` по каждой оси (корреляция без
  заворота), ``C(Δ)`` делится на число перекрывающихся пар при сдвиге ``Δ``
  (несмещённая оценка).

Раскладка полей -- как в ``run_heuristic_ause``: ``(1, C, T, *space)`` при
``ndim >= 5``, иначе ``(1, C, *space)`` (одна "точка времени").
"""

from __future__ import annotations

import math

import torch

PADDING_MODES = ("periodic", "zero")


# ----------------------------------------------------------------------------
# Математика
# ----------------------------------------------------------------------------

def layout(field: torch.Tensor) -> tuple[int, int, int]:
    """``(C, T, n_space)`` для ``(1, C, T, *space)`` (ndim >= 5) или ``(1, C, *space)``."""
    if field.shape[0] != 1:
        raise ValueError(f"ожидался батч из одного сэмпла, получено {field.shape[0]}")
    if field.dim() < 3:
        raise ValueError(f"нет пространственных осей: форма {tuple(field.shape)}")
    has_time = field.dim() >= 5
    n_t = field.shape[2] if has_time else 1
    first = 3 if has_time else 2
    return field.shape[1], n_t, field.dim() - first


def to_groups(field: torch.Tensor) -> torch.Tensor:
    """``(1, C, [T,] *space)`` -> ``(C, T, *space)``."""
    n_ch, n_t, n_sp = layout(field)
    return field.reshape(n_ch, n_t, *field.shape[field.dim() - n_sp:])


def _fft_grid(sizes, padding):
    if padding not in PADDING_MODES:
        raise ValueError(f"padding={padding!r}, допустимо {PADDING_MODES}")
    return [n if padding == "periodic" else 2 * n for n in sizes]


def autocovariance(e: torch.Tensor, n_space: int, padding: str = "periodic",
                   demean: bool = True) -> torch.Tensor:
    """``C(Δ)`` по последним ``n_space`` осям ``e`` через спектр мощности.

    Возвращает тензор на решётке сдвигов FFT: ``(..., *m)``, ``m = n``
    (periodic) или ``2n`` (zero); сдвиг ``Δ = 0`` -- индекс 0, отрицательные
    сдвиги -- в конце оси (порядок ``fftfreq``).
    """
    dims = tuple(range(-n_space, 0))
    sizes = list(e.shape[-n_space:])
    grid = _fft_grid(sizes, padding)
    e = e.double()
    if demean:
        e = e - e.mean(dim=dims, keepdim=True)
    spec = torch.fft.fftn(e, s=grid, dim=dims)
    power = spec.real ** 2 + spec.imag ** 2                  # S(k)
    cov = torch.fft.ifftn(power, dim=dims).real             # sum_x e(x) e(x+Δ)
    if padding == "periodic":
        return cov / math.prod(sizes)
    ones = torch.ones(sizes, dtype=e.dtype, device=e.device)
    w = torch.fft.fftn(ones, s=grid, dim=tuple(range(-n_space, 0)))
    pairs = torch.fft.ifftn(w.real ** 2 + w.imag ** 2,
                            dim=tuple(range(-n_space, 0))).real.round()
    return cov / pairs.clamp_min(1.0)


class RadialBinner:
    """Радиальное усреднение по кольцам ``round(|Δ|) = r``, ``r = 0..r_max``."""

    def __init__(self, sizes, padding="periodic", device=None):
        grid = _fft_grid(list(sizes), padding)
        lags = [torch.fft.fftfreq(m, d=1.0 / m, dtype=torch.float64, device=device)
                for m in grid]                               # целые сдвиги со знаком
        mesh = torch.meshgrid(*lags, indexing="ij")
        dist = torch.sqrt(sum(l ** 2 for l in mesh)).reshape(-1)
        self.r_max = min(sizes) // 2
        idx = torch.round(dist).long()
        self.keep = idx <= self.r_max
        self.idx = idx[self.keep]
        self.n_space = len(grid)
        self.r = torch.arange(self.r_max + 1, dtype=torch.float64, device=device)
        counts = torch.zeros(self.r_max + 1, dtype=torch.float64, device=device)
        counts.index_add_(0, self.idx, torch.ones_like(self.idx, dtype=torch.float64))
        self.counts = counts

    def __call__(self, cov: torch.Tensor) -> torch.Tensor:
        lead = cov.shape[:-self.n_space]
        flat = cov.reshape(*lead, -1)[..., self.keep]
        out = torch.zeros(*lead, self.r_max + 1, dtype=cov.dtype, device=cov.device)
        out.index_add_(out.dim() - 1, self.idx, flat)
        return out / self.counts


def radial_autocorrelation(field: torch.Tensor, padding: str = "periodic",
                           demean: bool = True, binner: RadialBinner | None = None):
    """Нормированная ``ρ(r)`` формы ``(C, T, R)`` и дисперсия ``C(0)`` формы ``(C, T)``.

    Если дисперсия нулевая (поле константа), ``ρ`` -- nan.
    """
    groups = to_groups(field)                                # (C, T, *space)
    n_space = groups.dim() - 2
    if binner is None:
        binner = RadialBinner(groups.shape[2:], padding, device=groups.device)
    radial = binner(autocovariance(groups, n_space, padding, demean))
    var = radial[..., 0]
    rho = radial / var.unsqueeze(-1)
    rho = torch.where((var > 0).unsqueeze(-1), rho, torch.full_like(rho, float("nan")))
    return rho, var


def correlation_length(rho: torch.Tensor, r: torch.Tensor):
    """``L = ∫ρ dr`` по всем ``r`` и ``L_zc`` -- до первого ``ρ <= 0``.

    В ``L_zc`` точка первого перехода берётся с ``ρ = 0`` (дальше -- нули),
    т.е. последний отрезок -- треугольник до нуля.
    """
    r = r.to(rho)
    L = torch.trapezoid(rho, r, dim=-1)
    after = torch.cumsum((rho <= 0).to(torch.int64), dim=-1) > 0
    rho_zc = torch.where(after, torch.zeros_like(rho), rho)
    L_zc = torch.trapezoid(rho_zc, r, dim=-1)
    nan = torch.isnan(rho).any(dim=-1)
    L_zc = torch.where(nan, torch.full_like(L_zc, float("nan")), L_zc)
    return L, L_zc


class AutocorrAccumulator:
    """Потоковое среднее / std по сэмплам для ``ρ(r)``, ``L``, ``L_zc``, ``Var``.

    nan (константное поле на сэмпле) пропускаются поэлементно.
    """

    STATS = ("rho", "L", "L_zc", "var")

    def __init__(self, padding: str = "periodic", demean: bool = True):
        self.padding = padding
        self.demean = demean
        self.binner = None
        self.space = None
        self.sums = {}
        self.n_samples = 0

    def _acc(self, name, value):
        value = value.detach().double()
        ok = torch.isfinite(value)
        v = torch.where(ok, value, torch.zeros_like(value))
        if name not in self.sums:
            self.sums[name] = [torch.zeros_like(v), torch.zeros_like(v), torch.zeros_like(v)]
        s = self.sums[name]
        s[0] += v
        s[1] += v ** 2
        s[2] += ok.to(v.dtype)

    def add(self, field: torch.Tensor):
        groups_shape = to_groups(field).shape
        space = tuple(groups_shape[2:])
        if self.binner is None:
            self.space = space
            self.binner = RadialBinner(space, self.padding, device=field.device)
        elif space != self.space:
            raise ValueError(f"пространственная форма сменилась: {self.space} -> {space}")
        rho, var = radial_autocorrelation(field, self.padding, self.demean, self.binner)
        L, L_zc = correlation_length(rho, self.binner.r)
        for name, value in zip(self.STATS, (rho, L, L_zc, var)):
            self._acc(name, value)
        self.n_samples += 1

    def result(self) -> dict:
        """numpy-массивы: ``r (R,)``, ``{stat}_mean/_std`` -- ``(C, T[, R])``."""
        if self.n_samples == 0:
            raise ValueError("ни одного сэмпла")
        out = {"r": self.binner.r.cpu().numpy(), "n_samples": self.n_samples,
               "space": self.space, "padding": self.padding, "demean": self.demean}
        for name in self.STATS:
            s, s2, n = self.sums[name]
            mean = s / n
            var = (s2 / n - mean ** 2).clamp_min(0.0)
            mean = torch.where(n > 0, mean, torch.full_like(mean, float("nan")))
            out[f"{name}_mean"] = mean.cpu().numpy()
            out[f"{name}_std"] = var.sqrt().cpu().numpy()
        return out
