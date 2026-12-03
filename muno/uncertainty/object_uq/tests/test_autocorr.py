"""Автокорреляция по Винеру -- Хинчину: сверка с прямым расчётом и известные случаи."""
from __future__ import annotations

import math
import pickle

import numpy as np
import pytest
import torch

import autocorr as ac
import report


def _direct_periodic(e):
    """sum_x e(x) e(x+Δ) / N перебором циклических сдвигов (2D)."""
    e = e - e.mean()
    H, W = e.shape
    out = torch.empty(H, W, dtype=torch.float64)
    for i in range(H):
        for j in range(W):
            out[i, j] = (e * torch.roll(e, shifts=(-i, -j), dims=(0, 1))).mean()
    return out


def _direct_zero(e, dx, dy):
    """Несмещённая некруговая ковариация на сдвиге (dx, dy)."""
    e = e - e.mean()
    H, W = e.shape
    a = e[max(0, -dx):H - max(0, dx), max(0, -dy):W - max(0, dy)]
    b = e[max(0, dx):max(0, dx) + a.shape[0], max(0, dy):max(0, dy) + a.shape[1]]
    return (a * b).mean()


def test_periodic_matches_direct_roll():
    g = torch.Generator().manual_seed(0)
    e = torch.randn(7, 9, dtype=torch.float64, generator=g)
    cov = ac.autocovariance(e, 2, "periodic")
    assert torch.allclose(cov, _direct_periodic(e), atol=1e-12)
    assert torch.isclose(cov[0, 0], (e - e.mean()).pow(2).mean())


@pytest.mark.parametrize("dx,dy", [(0, 0), (1, 0), (0, 3), (2, -1), (-3, 2), (5, 6)])
def test_zero_padding_matches_direct(dx, dy):
    g = torch.Generator().manual_seed(1)
    e = torch.randn(7, 9, dtype=torch.float64, generator=g)
    cov = ac.autocovariance(e, 2, "zero")                    # (14, 18), отрицательные -- в конце
    assert torch.isclose(cov[dx % 14, dy % 18], _direct_zero(e, dx, dy), atol=1e-12)


def test_radial_binner_rings():
    b = ac.RadialBinner((8, 8), "periodic")
    assert b.r_max == 4
    # r=0 -- ровно один сдвиг; r=1 -- 4 соседа (±1, 0), (0, ±1) и 4 диагонали
    # (|Δ| = √2 ≈ 1.41 округляется к 1).
    assert b.counts[0] == 1 and b.counts[1] == 8
    cov = torch.zeros(8, 8, dtype=torch.float64)
    cov[0, 0] = 2.0
    cov[1, 0] = cov[-1, 0] = cov[0, 1] = cov[0, -1] = 1.0
    radial = b(cov)
    assert radial[0] == 2.0 and radial[1] == 0.5 and radial[2:].abs().max() == 0


def test_white_noise_length_is_half_pixel():
    g = torch.Generator().manual_seed(2)
    field = torch.randn(1, 2, 3, 128, 128, dtype=torch.float64, generator=g)
    rho, var = ac.radial_autocorrelation(field)
    assert rho.shape == (2, 3, 65) and var.shape == (2, 3)
    assert torch.allclose(rho[..., 0], torch.ones(2, 3, dtype=torch.float64))
    assert rho[..., 1:].abs().max() < 0.03
    L, L_zc = ac.correlation_length(rho, torch.arange(65.0))
    # ∫ треугольника 1 -> 0 на [0, 1] = 0.5 плюс шум хвоста.
    assert torch.allclose(L_zc, torch.full_like(L_zc, 0.5), atol=0.03)
    assert (L - 0.5).abs().max() < 0.5


@pytest.mark.parametrize("padding", ac.PADDING_MODES)
def test_smoothed_noise_gaussian_correlation(padding):
    # Шум, свёрнутый (периодически) с гауссом σ: ρ(r) = exp(-r² / 4σ²),
    # L = ∫₀^∞ ρ dr = σ √π.
    s, n = 3.0, 256
    g = torch.Generator().manual_seed(3)
    noise = torch.randn(16, n, n, dtype=torch.float64, generator=g)
    k = torch.fft.fftfreq(n, dtype=torch.float64) * 2 * math.pi
    kx, ky = torch.meshgrid(k, k, indexing="ij")
    filt = torch.exp(-0.5 * s ** 2 * (kx ** 2 + ky ** 2))
    field = torch.fft.ifft2(torch.fft.fft2(noise) * filt).real
    acc = ac.AutocorrAccumulator(padding)
    for i in range(field.shape[0]):
        acc.add(field[i].reshape(1, 1, n, n))
    res = acc.result()
    r = res["r"]
    rho = res["rho_mean"][0, 0]
    assert np.allclose(rho[:12], np.exp(-r[:12] ** 2 / (4 * s ** 2)), atol=0.03)
    assert res["L_zc_mean"][0, 0] == pytest.approx(s * math.sqrt(math.pi), rel=0.05)


def test_layout_without_time_and_constant_field():
    field = torch.zeros(1, 2, 16, 16, dtype=torch.float64)
    field[0, 0] = torch.randn(16, 16, dtype=torch.float64)
    rho, var = ac.radial_autocorrelation(field)             # (1, C, H, W): T = 1
    assert rho.shape == (2, 1, 9)
    assert torch.isfinite(rho[0]).all() and torch.isnan(rho[1]).all()
    assert var[1, 0] == 0
    L, L_zc = ac.correlation_length(rho, torch.arange(9.0))
    assert torch.isnan(L[1]).all() and torch.isnan(L_zc[1]).all()


def test_demean_removes_offset():
    g = torch.Generator().manual_seed(4)
    e = torch.randn(1, 1, 32, 32, dtype=torch.float64, generator=g)
    a, _ = ac.radial_autocorrelation(e)
    b, _ = ac.radial_autocorrelation(e + 5.0)
    assert torch.allclose(a, b, atol=1e-10)
    c, _ = ac.radial_autocorrelation(e + 5.0, demean=False)
    assert c[0, 0, -1] > 0.9                                # смещение -> ρ ≈ 1 везде


def test_accumulator_mean_std_and_shape_check():
    acc = ac.AutocorrAccumulator()
    g = torch.Generator().manual_seed(5)
    fields = [torch.randn(1, 2, 4, 16, 16, dtype=torch.float64, generator=g) for _ in range(3)]
    for f in fields:
        acc.add(f)
    res = acc.result()
    Ls = []
    for f in fields:
        rho, _ = ac.radial_autocorrelation(f)
        Ls.append(ac.correlation_length(rho, torch.arange(9.0))[0])
    Ls = torch.stack(Ls)
    assert np.allclose(res["L_mean"], Ls.mean(0).numpy())
    assert np.allclose(res["L_std"], Ls.std(0, unbiased=False).numpy(), atol=1e-7)
    assert res["rho_mean"].shape == (2, 4, 9) and res["n_samples"] == 3
    with pytest.raises(ValueError):
        acc.add(torch.randn(1, 2, 4, 8, 8))


def test_report_writes_csv_and_plots(tmp_path):
    acc = ac.AutocorrAccumulator()
    for _ in range(2):
        acc.add(torch.randn(1, 2, 3, 16, 16))
    result = {"task_name": "toy", "channels": ["u", "v"], "status": "ok",
              "nrmse": np.full((2, 3), 0.1), "autocorr": {"error": acc.result()}}
    rows = report.save_task_outputs(result, tmp_path)
    assert len(rows) == 6 and {"L", "L_zc", "nrmse", "channel", "t"} <= set(rows[0])
    assert (tmp_path / "autocorr_L.csv").exists()
    names = {p.name for p in (tmp_path / "plots").iterdir()}
    assert {"error_u_C_r_grid.png", "error_v_C_r_overlay.png", "error_L_t.png"} <= names
    # pkl перерисовывается без torch-объектов внутри.
    pickle.dumps(result)


def test_ring_counts_match_binner():
    for padding in ac.PADDING_MODES:
        b = ac.RadialBinner((16, 24), padding)
        assert np.array_equal(report.ring_counts((16, 24), padding), b.counts.numpy())


def test_effective_patches_white_noise_and_gaussian():
    # Белый шум: ρ = δ -> A_c = 1 пикс., N_eff = H·W.
    rho = np.zeros((1, 1, 33)); rho[..., 0] = 1.0
    res = {"rho_mean": rho, "space": (64, 64), "padding": "periodic"}
    area, n_eff = report.effective_patches(res)
    assert area[0, 0] == 1.0 and n_eff[0, 0] == 64 * 64
    # Гаусс exp(-r²/4σ²): Σ_Δ ≈ 4πσ²; константное поле (nan) -> nan.
    r, s = np.arange(33.0), 3.0
    rho = np.stack([np.exp(-r ** 2 / (4 * s * s)), np.full(33, np.nan)])[:, None]
    area, n_eff = report.effective_patches({**res, "rho_mean": rho})
    assert area[0, 0] == pytest.approx(4 * math.pi * s * s, rel=0.03)
    assert np.isnan(n_eff[1, 0])
