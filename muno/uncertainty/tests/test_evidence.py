"""Evidence линеаризованного Лапласа (luno_torch.evidence) и шумовой пол."""
from __future__ import annotations

import math

import torch

from luno_torch.calibrate import NoiseFloorAccumulator
from luno_torch.evidence import (
    curvature_spectrum,
    log_evidence,
    optimize_evidence,
)
from luno_torch.ggn import LowRankTerms
from luno_torch.kfac import KFACLastBlock


def _terms(S):
    S = torch.as_tensor(S, dtype=torch.float64)
    return LowRankTerms(U=torch.zeros(10, S.numel(), dtype=torch.float64), S=S)


def test_optimum_is_stationary_point_of_evidence():
    g = torch.Generator().manual_seed(0)
    theta = torch.randn(10, generator=g, dtype=torch.float64)
    terms = _terms([50.0, 20.0, 5.0, 1.0, 0.1])
    R, n_obs, n_scale = 3.0, 600, 4.0
    ev = optimize_evidence(terms, theta, R, n_obs, n_scale=n_scale)
    vals, mults = curvature_spectrum(terms, 10)
    f = lambda dl, s2: log_evidence(vals, mults, 10, ev["theta_sq"], dl, s2,
                                    n_scale, R, n_obs)
    best = f(ev["delta"], ev["sigma2"])
    for fd in (0.8, 1.25):
        assert f(ev["delta"] * fd, ev["sigma2"]) < best
        assert f(ev["delta"], ev["sigma2"] * fd) < best
    # Неподвижная точка MacKay и перевод в (prior_prec, temperature).
    a = n_scale / (2 * ev["sigma2"])
    assert math.isclose(ev["delta"], ev["gamma"] / ev["theta_sq"], rel_tol=1e-8)
    assert math.isclose(ev["prior_prec"], ev["delta"] / a, rel_tol=1e-12)
    assert math.isclose(ev["temperature"], 1 / a, rel_tol=1e-12)


def test_iso_falls_back_to_weight_ml():
    theta = torch.full((8,), 0.5, dtype=torch.float64)
    ev = optimize_evidence(_terms([]), theta, 1.0, 100)
    assert ev["method"] == "weights-ml" and math.isclose(ev["delta"], 8 / 2.0)


def test_kfac_spectrum_matches_dense_precision(tiny):
    """Собственные значения KFAC-спектра == спектр плотной KFAC-кривизны."""
    from .test_kfac import _dense_kfac_precision

    ctx = KFACLastBlock(tiny.affine, tiny.model_fn, tiny.w0)
    terms = ctx.fit(tiny.xs(2), n_mc=4, seed=0)
    d = tiny.w0.numel()
    vals, mults = curvature_spectrum(terms, d)
    assert int(mults.sum()) == d
    dense = torch.linalg.eigvalsh(_dense_kfac_precision(tiny, terms, 0.0))
    ours = torch.repeat_interleave(vals, mults.long()).sort().values
    scale = float(dense.abs().max())
    assert float((dense.sort().values - ours).abs().max()) < 1e-6 * scale


def test_noise_floor_recovers_known_noise():
    g = torch.Generator().manual_seed(3)
    C, m = 2, 20000
    std_epi = torch.full((1, C, m), 0.1, dtype=torch.float64)
    true_noise = torch.tensor([0.25, 0.0], dtype=torch.float64)
    y = torch.randn(1, C, m, generator=g, dtype=torch.float64) * torch.sqrt(
        0.01 + true_noise).reshape(1, C, 1)
    acc = NoiseFloorAccumulator(torch.ones(C, dtype=torch.float64))
    acc.add(torch.zeros_like(y), std_epi, y, C)
    out = acc.result()
    assert abs(out["noise_var"][0] - 0.25) < 0.02
    assert out["noise_var"][1] < 2e-3
    assert out["nll"][0] < out["nll_without_floor"][0]
