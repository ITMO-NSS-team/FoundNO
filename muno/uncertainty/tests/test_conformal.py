"""Конформная калибровка UQNO (luno_torch.conformal) и её проводка в скрипте."""
from __future__ import annotations

import argparse
import math

import pytest
import torch

from luno_torch.conformal import (
    calibrate_lambda,
    conformal_lambda,
    functional_coverage,
    hoeffding_slack,
    min_calibration_size,
    normalized_residuals,
    sample_scores,
)


def test_hoeffding_slack():
    t, dcal = hoeffding_slack(1000, 0.1, 0.5)
    assert math.isclose(math.exp(-2 * 1000 * t * t), 0.05, rel_tol=1e-9)
    assert math.isclose(dcal, 0.05)
    assert hoeffding_slack(1000, 0.1, 0.0) == (0.0, 0.1)


def test_sample_score_gives_required_coverage():
    g = torch.Generator().manual_seed(0)
    ratio = torch.rand(3, 997, generator=g, dtype=torch.float64)
    alpha, t = 0.1, 0.02
    s = sample_scores(ratio, alpha, t)
    cov = functional_coverage(ratio, s)
    assert bool((cov >= 1 - alpha + t).all())
    # Минимальность: чуть меньший lambda уже не даёт нужного покрытия.
    assert bool((functional_coverage(ratio, s - 1e-12) < 1 - alpha + t).all())


def test_conformal_lambda_quantile_and_inf():
    scores = torch.arange(1, 20, dtype=torch.float64).reshape(-1, 1)  # n=19
    # k = ceil(20 * 0.95) = 19 -> максимум.
    assert conformal_lambda(scores, 0.05).item() == 19.0
    # n=19 < 20, нужных при delta=0.04 (k = ceil(20*0.96) = 20 > 19).
    assert math.isinf(conformal_lambda(scores, 0.04).item())
    assert min_calibration_size(0.05) == 19


def test_normalized_residuals_zero_std():
    pred = torch.tensor([[1.0, 2.0, 3.0]])
    target = torch.tensor([[1.0, 2.5, 3.0]])
    std = torch.tensor([[0.0, 0.0, 1.0]])
    r = normalized_residuals(pred, std, target, 1)
    assert r[0, 0] == 0.0 and math.isinf(r[0, 1]) and r[0, 2] == 0.0


def test_guarantee_monte_carlo():
    """P[покрытие < 1 - alpha] <= delta на новых функциях из того же распределения.

    std нарочно занижен в 3 раза и гетероскедастичен -- конформный lambda
    должен это исправить.
    """
    g = torch.Generator().manual_seed(1)
    alpha, delta, m, n_cal, n_rep = 0.1, 0.1, 400, 60, 300

    def draw(n):
        out = []
        for _ in range(n):
            # Масштаб ошибки меняется между функциями -- риск по функциям.
            scale = torch.exp(0.3 * torch.randn(1, generator=g, dtype=torch.float64))
            std_true = 0.5 + torch.rand(2, m, generator=g, dtype=torch.float64)
            err = scale * std_true * torch.randn(2, m, generator=g, dtype=torch.float64)
            out.append(normalized_residuals(err, std_true / 3, torch.zeros_like(err), 2))
        return out

    fails = 0
    for _ in range(40):
        res = calibrate_lambda(draw(n_cal), alpha, delta, hoeffding_share=0.0)
        lam = res["lambda"]
        test = draw(n_rep // 40 * 4)
        fails_rep = sum(
            int((functional_coverage(r, lam) < 1 - alpha).any()) for r in test
        )
        fails += fails_rep / len(test)
    # Гарантия по каждому каналу <= delta; по "any из 2" -- <= 2 delta. Среднее
    # по 40 калибровкам должно быть заметно ниже.
    assert fails / 40 <= 2 * delta


run = pytest.importorskip("run_luno_ggn_calibrate")


def test_conformal_through_pipeline(tiny, monkeypatch):
    """calibrate_conformal + evaluate_luno на синтетической модели."""
    import types

    from .test_pipeline_smoke import _fake_pipeline

    monkeypatch.setattr(run, "DTYPE", torch.float64)
    norm = types.SimpleNamespace(
        mean=torch.zeros(1, 2, 1, 1, 1, dtype=torch.float64),
        std=torch.full((1, 2, 1, 1, 1), 2.0, dtype=torch.float64), eps=1e-6,
    )
    out_normalizer = types.SimpleNamespace(normalizers=[norm])
    dp = types.SimpleNamespace(
        preprocess=lambda sample, training=False, batched=True: sample,
        device=torch.device("cpu"), out_normalizer=out_normalizer,
    )
    args = argparse.Namespace(
        ggn_target="last-block", jv_mode="forward", prefix_cache=True,
        ggn_method="randomized", ggn_oversample=4, ggn_power_iter=2, max_rank=4,
        max_num_samples=3, ggn_sample_batch=1, vjp_chunk=8, kfac_mc=4,
        diag_hutchinson=32, evidence_data="train", fwd_batch=16,
        conformal=True, conformal_alpha=0.2, conformal_delta=0.5,
        conformal_frac=0.5, conformal_hoeffding_share=0.0,
    )
    setup = run.build_ggn_setup(
        args, tiny.core, tiny.wrapper, tiny.w0, tiny.lifting, tiny.projection
    )
    train = _fake_pipeline(tiny, 3, seed=1)
    calib, conf, test = (_fake_pipeline(tiny, 2, seed=5),
                         _fake_pipeline(tiny, 4, seed=7),
                         _fake_pipeline(tiny, 2, seed=9))
    terms = run.compute_low_rank_ggn(
        args, setup.model_fn, setup.w0, train, dp, setup.affine,
        fwd_batch=args.fwd_batch, matvec_cls=setup.matvec_cls, bind=setup.bind,
    )
    # Порядок калибровки: delta (evidence) -> sigma_n^2 -> lambda.
    prior = run.calibrate_prior_evidence(
        args, setup.model_fn, setup.w0, terms, train, dp, out_normalizer,
    )
    noise = run.calibrate_noise_floor(
        args, setup.model_fn, setup.w0, terms, prior, setup.wrapper, dp,
        out_normalizer, calib, setup.affine, fwd_batch=args.fwd_batch,
        jacobian_cls=setup.jacobian_cls, bind=setup.bind,
    )
    assert len(noise["noise_var"]) == 2 and all(v >= 0 for v in noise["noise_var"])
    prior["noise_floor"], prior["noise_var"] = noise, noise["noise_var"]
    prior["conformal"] = run.calibrate_conformal(
        args, setup.model_fn, setup.w0, terms, prior, setup.wrapper, dp,
        out_normalizer, conf, setup.affine, fwd_batch=args.fwd_batch,
        jacobian_cls=setup.jacobian_cls, bind=setup.bind,
    )
    lam = prior["conformal"]["lambda"]
    assert len(lam) == 2 and all(math.isfinite(v) and v > 0 for v in lam)

    metrics = run.evaluate_luno(
        args, test, setup.model_fn, setup.w0, terms, prior, setup.wrapper, dp,
        out_normalizer, "test", len(test.dataset), affine=setup.affine,
        fwd_batch=args.fwd_batch, save_images=False,
        diag_probes=args.diag_hutchinson, jacobian_cls=setup.jacobian_cls,
        bind=setup.bind,
    )
    for key in ("ch0", "ch1"):
        assert 0.0 <= metrics[f"luno_conf_coverage_{key}"] <= 1.0
        assert metrics[f"luno_conf_bandwidth_{key}"] > 0
        assert f"luno_conf_calib_pct_{key}" in metrics
