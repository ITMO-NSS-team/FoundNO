"""Графики и таблицы object_uq: ``C(r)`` по (канал, t) и ``L = ∫C(r)dr``.

Только numpy + matplotlib: работает на сохранённых ``object_uq_results.pkl``
без torch и модели (см. ``plot_object_uq.py``).
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np


# ----------------------------------------------------------------------------
# Графики
# ----------------------------------------------------------------------------

def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _style(ax):
    ax.axhline(0.0, color="0.6", lw=0.8, zorder=0)
    ax.grid(True, color="0.92", lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def plot_channel_grid(res: dict, c: int, channel: str, path, title: str):
    """Сетка ``C(r)`` по моментам времени канала ``c``: среднее ± std, ``L`` и ``N_eff`` в подписи."""
    plt = _plt()
    r = res["r"]
    _, n_eff = effective_patches(res)
    n_t = res["rho_mean"].shape[1]
    ncol = min(n_t, 5)
    nrow = math.ceil(n_t / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.0 * ncol, 2.4 * nrow),
                             sharex=True, sharey=True, squeeze=False)
    for t in range(n_t):
        ax = axes[t // ncol][t % ncol]
        m, s = res["rho_mean"][c, t], res["rho_std"][c, t]
        ax.fill_between(r, m - s, m + s, color="#2a6fdb", alpha=0.18, lw=0)
        ax.plot(r, m, color="#2a6fdb", lw=1.6)
        _style(ax)
        ax.set_title(f"t={t:02d}  L={res['L_mean'][c, t]:.2f}  "
                     f"N_eff={n_eff[c, t]:.0f}", fontsize=8)
    for k in range(n_t, nrow * ncol):
        axes[k // ncol][k % ncol].set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("r, пикс.")
    for row in axes:
        row[0].set_ylabel("C(r) / C(0)")
    fig.suptitle(f"{title}: {channel}  (n={res['n_samples']}, среднее ± std по сэмплам)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_channel_overlay(res: dict, c: int, channel: str, path, title: str):
    """Все ``C(r)`` канала на одной оси, цвет -- время (последовательная шкала)."""
    plt = _plt()
    from matplotlib import cm, colors

    r = res["r"]
    n_t = res["rho_mean"].shape[1]
    cmap = colors.LinearSegmentedColormap.from_list(
        "t", cm.Blues(np.linspace(0.35, 1.0, 256)))
    norm = colors.Normalize(vmin=0, vmax=max(n_t - 1, 1))
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for t in range(n_t):
        ax.plot(r, res["rho_mean"][c, t], color=cmap(norm(t)), lw=1.4)
    _style(ax)
    ax.set_xlabel("r, пикс.")
    ax.set_ylabel("C(r) / C(0)")
    ax.set_title(f"{title}: {channel}", fontsize=10)
    if n_t > 1:
        fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, label="t")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def ring_counts(space, padding: str = "periodic", r_max: int | None = None) -> np.ndarray:
    """Число сдвигов решётки ``Δ`` с ``round(|Δ|) = r`` (как в ``autocorr.RadialBinner``)."""
    grid = [n if padding == "periodic" else 2 * n for n in space]
    lags = np.meshgrid(*[np.fft.fftfreq(m, d=1.0 / m) for m in grid], indexing="ij")
    idx = np.rint(np.sqrt(sum(l ** 2 for l in lags))).astype(int).ravel()
    r_max = min(space) // 2 if r_max is None else r_max
    return np.bincount(idx[idx <= r_max], minlength=r_max + 1).astype(float)


def effective_patches(res: dict):
    """Площадь корреляции ``A_c`` (пикс.²) и число независимых пятен ``N_eff``, ``(C, T)``.

    ``A_c = Σ_Δ ρ(Δ)`` -- сумма по сдвигам решётки (кольцо ``r`` с весом числа
    своих сдвигов) по средней по сэмплам ``ρ`` до её первого нуля (как
    ``L_zc``: после вычитания среднего на периодическом домене полная сумма
    ``ρ`` равна нулю). ``N_eff = H·W / A_c`` -- эффективное число
    некоррелированных значений в поле: белый шум -> ``A_c = 1``, ``N_eff = H·W``.
    """
    rho = np.asarray(res["rho_mean"], dtype=float)
    counts = ring_counts(res["space"], res.get("padding", "periodic"), rho.shape[-1] - 1)
    rho_zc = np.where(np.cumsum(rho <= 0, axis=-1) > 0, 0.0, rho)
    area = (rho_zc * counts).sum(axis=-1)
    area = np.where(np.isnan(rho).any(axis=-1), np.nan, area)
    with np.errstate(divide="ignore", invalid="ignore"):
        n_eff = float(np.prod(res["space"])) / area
    return area, n_eff


def plot_lengths(res: dict, channels: list, path, title: str):
    """``L(t)`` (± std по сэмплам) и ``N_eff(t)`` по каналам, общая ось времени."""
    plt = _plt()
    n_t = res["L_mean"].shape[1]
    t = list(range(n_t))
    _, n_eff = effective_patches(res)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4), sharex=True)
    colors = plt.get_cmap("tab10").colors
    for c, name in enumerate(channels):
        col = colors[c % len(colors)]
        m, s = res["L_mean"][c], res["L_std"][c]
        axes[0].plot(t, m, color=col, lw=1.6, marker="o", ms=4, label=name)
        axes[0].fill_between(t, m - s, m + s, color=col, alpha=0.12, lw=0)
        axes[1].plot(t, n_eff[c], color=col, lw=1.6, marker="o", ms=4, label=name)
    for ax in axes:
        _style(ax)
        ax.set_xlabel("t")
    axes[0].set_ylabel("L = ∫C(r)dr, пикс.")
    axes[1].set_ylabel("N_eff = H·W / A_c")
    axes[1].set_ylim(bottom=0)
    axes[1].set_title(f"независимые пятна ошибки (поле {'×'.join(map(str, res['space']))})",
                      fontsize=9)
    axes[0].legend(fontsize=8, frameon=False)
    fig.suptitle(f"{title}: L (среднее ± std по сэмплам) и N_eff (по средней C)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def lengths_rows(res: dict, channels: list, **extra) -> list[dict]:
    """Строки таблицы: по одной на (канал, t)."""
    rows = []
    n_t = res["L_mean"].shape[1]
    area, n_eff = effective_patches(res)
    for c, name in enumerate(channels):
        for t in range(n_t):
            rows.append({**extra, "channel": name, "t": t,
                         "L": float(res["L_mean"][c, t]),
                         "L_std": float(res["L_std"][c, t]),
                         "L_zc": float(res["L_zc_mean"][c, t]),
                         "L_zc_std": float(res["L_zc_std"][c, t]),
                         "A_c": float(area[c, t]),
                         "N_eff": float(n_eff[c, t]),
                         "var": float(res["var_mean"][c, t]),
                         "n_samples": res["n_samples"]})
    return rows


def save_task_outputs(result: dict, task_dir: Path, plots: bool = True) -> list[dict]:
    """CSV длин корреляции (+ графики) задачи; возвращает строки CSV."""
    name = result["task_name"]
    channels = result["channels"]
    rows = []
    for field, res in result["autocorr"].items():
        field_rows = lengths_rows(res, channels, task=name, field=field)
        for row in field_rows:
            row["nrmse"] = float(result["nrmse"][channels.index(row["channel"]), row["t"]])
        rows += field_rows
        if not plots:
            continue
        plot_dir = task_dir / "plots"
        plot_dir.mkdir(parents=True, exist_ok=True)
        title = f"{name} · {field}"
        for c, ch in enumerate(channels):
            plot_channel_grid(res, c, ch, plot_dir / f"{field}_{ch}_C_r_grid.png", title)
            plot_channel_overlay(res, c, ch, plot_dir / f"{field}_{ch}_C_r_overlay.png", title)
        plot_lengths(res, channels, plot_dir / f"{field}_L_t.png", title)
    write_csv(rows, task_dir / "autocorr_L.csv")
    return rows


def write_csv(rows: list[dict], path: Path):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
