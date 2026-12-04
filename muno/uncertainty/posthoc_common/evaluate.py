"""Метрики post-hoc UQ-методов — те же, что у LUNO (``evaluate_luno``).

Радиус ``E`` (после конформного ``lambda``) трактуется как «band» и подаётся в
те же поканальные метрики, что и std LUNO: гауссов NLL, перцентили
``sqrt(chi2) = |остаток|/band``, конформное покрытие/ширина, ENCE/AUSE и кривые
надёжности. Дополнительно считается нормо-поканальное покрытие (первичная
метрика техзадания) как диагностика.

Ключи метрик совпадают с ``run_luno_ggn_calibrate.evaluate_luno`` (префикс
``luno_``), чтобы методы сравнивались напрямую.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch

from metrics_uq import log_rmse_over_rmv
from luno_torch.calibrate import std_valid_mask
from luno_torch.conformal import functional_coverage, normalized_residuals

import run_luno_ggn_calibrate as run


def evaluate_radius(
    loader,
    max_samples,
    sample_fn,
    data_processor,
    task_name="test",
    conformal=None,
    channel_names=None,
    metrics_config=None,
    output_dir=None,
    save_images=True,
):
    """Метрики неопределённости и точности для radius-based метода.

    ``sample_fn(sample) -> (pred_raw, band_raw, norm_info)`` — на один сэмпл
    возвращает предсказание, полосу (raw-пространство, форма ``(1, C, ...)``)
    и ``norm_info`` (см. ниже). ``band`` УЖЕ включает ``lambda`` (для NLL/chi2
    используется ``band``; конформное покрытие считается по ``band``).

    ``norm_info`` — кортеж ``(cov, passed)`` нормо-поканального покрытия этого
    сэмпла (доля точек, покрытых шаром ``lam*E`` по норме каналов, и индикатор
    ``cov >= 1 - alpha``), либо ``None``. ``conformal`` — словарь с ``lambda``
    (скаляр), ``alpha``, ``delta``; если ``None`` — конформные и нормо-покрытие
    пропускаются.

    Возвращает плоский словарь метрик, как :func:`evaluate_luno`.
    """
    ch = None
    n_samples = 0
    ch_p_samples = []
    ause_samples = []
    ch_t_pct_samples = []
    rel_std2 = rel_err2 = rel_count = None
    cfg_sums = {}

    conf_cov = conf_pass = conf_bw = None
    norm_cov = norm_pass = 0.0
    norm_n = 0

    output_prefix = None
    if output_dir is not None and save_images:
        output_prefix = Path(output_dir) / f"inspections_uq_{task_name}"
        output_prefix.mkdir(parents=True, exist_ok=True)
        output_prefix = Path.joinpath(output_prefix, "uq_")

    with torch.no_grad():
        for sample in run.iter_samples(loader, max_samples):
            sample = run.preprocess_sample(data_processor, sample)
            target_raw = sample[0]["y"]
            pred_raw, band_raw, norm_info = sample_fn(sample)

            out_shape = target_raw.shape
            pred_raw = pred_raw.reshape(out_shape)
            band_raw = band_raw.reshape(out_shape)

            n_ch = out_shape[1]
            m_c = pred_raw.reshape(n_ch, -1).double()
            s_c = band_raw.reshape(n_ch, -1).double()
            y_c = target_raw.reshape(n_ch, -1).double()

            if ch is None:
                zeros = lambda: torch.zeros(n_ch, dtype=torch.float64)
                ch = {k: zeros() for k in
                      ("nll", "n_valid", "n_elem", "rmse", "std_mean")}

            scale = torch.sqrt(torch.mean(y_c ** 2, dim=1, keepdim=True))
            sr = (m_c - y_c).abs() / s_c
            valid = std_valid_mask(s_c, scale) & torch.isfinite(sr)
            nll_el = 0.5 * sr ** 2 + torch.log(s_c) + 0.5 * math.log(2.0 * math.pi)
            ch["nll"] += torch.where(valid, nll_el, torch.zeros_like(nll_el)).sum(dim=1).cpu()
            ch["n_valid"] += valid.sum(dim=1).double().cpu()
            ch["n_elem"] += y_c.shape[1]
            ch["rmse"] += torch.sqrt(torch.mean((m_c - y_c) ** 2, dim=1)).cpu()
            ch["std_mean"] += torch.nanmean(s_c, dim=1).cpu()
            n_samples += 1

            if conformal is not None:
                lam = torch.tensor([float(conformal["lambda"])] * n_ch,
                                   dtype=torch.float64, device=s_c.device)
                cov_c = functional_coverage(
                    normalized_residuals(m_c, s_c, y_c, n_ch), lam
                ).cpu()
                bw_c = torch.nanmean(lam[:, None] * s_c, dim=1).cpu()
                passed = (cov_c >= 1.0 - float(conformal["alpha"])).double()
                if conf_cov is None:
                    conf_cov, conf_pass, conf_bw = cov_c, passed, bw_c
                else:
                    conf_cov += cov_c
                    conf_pass += passed
                    conf_bw += bw_c
                if norm_info is not None:
                    ncov, npassed = norm_info
                    norm_cov += float(ncov)
                    norm_pass += float(npassed)
                    norm_n += 1

            pred = {0: pred_raw}
            band = {0: band_raw}
            target_dict = {0: target_raw}

            ch_p_samples.append(run.per_channel_p99(pred[0], band[0], target_dict[0]))
            ause_samples.append(run.ause_by_channel_time(pred[0], band[0], target_dict[0]))
            ch_t_pct_samples.append(
                run.per_channel_time_sqrt_chi2(pred[0], band[0], target_dict[0])
            )
            s2, e2, cnt = run.reliability_by_channel_time(
                pred[0], band[0], target_dict[0]
            )
            bad = torch.isnan(s2) | torch.isnan(e2)
            s2[bad], e2[bad], cnt[bad] = 0.0, 0.0, 0.0
            if rel_std2 is None:
                rel_std2, rel_err2, rel_count = s2, e2, cnt
            else:
                rel_std2 += s2
                rel_err2 += e2
                rel_count += cnt

            if output_prefix is not None:
                run.save_luno_images(pred, band, target_dict, output_prefix, n_samples - 1)

            if metrics_config:
                for c in range(n_ch):
                    sl = slice(c, c + 1)
                    batch_metrics = run.rmi.compute_batch_metrics(
                        {0: pred[0][:, sl]},
                        {0: band[0][:, sl]},
                        {0: target_dict[0][:, sl]},
                        metrics_config=metrics_config,
                        task_name=task_name,
                    )
                    for name, value in batch_metrics[0].items():
                        cfg_sums[(name, c)] = cfg_sums.get((name, c), 0.0) + float(value)

    if ch is None:
        raise SystemExit(f"[eval:{task_name}] в loader нет ни одного сэмпла.")
    n_ch = ch["nll"].numel()
    keys = run.channel_key_names(channel_names, n_ch)

    base = {}
    for c, key in enumerate(keys):
        n_valid = float(ch["n_valid"][c])
        n_elem = float(ch["n_elem"][c])
        base[f"luno_nll_{key}"] = (float(ch["nll"][c]) / n_valid
                                   if n_valid else float("nan"))
        base[f"luno_rmse_{key}"] = float(ch["rmse"][c]) / n_samples
        base[f"luno_std_mean_{key}"] = float(ch["std_mean"][c]) / n_samples
        base[f"luno_valid_percent_{key}"] = 100.0 * n_valid / n_elem
        base[f"luno_dropped_elements_{key}"] = int(n_elem - n_valid)

    conf_metrics = {}
    norm_metrics = {}
    if conformal is not None and conf_cov is not None:
        for c, key in enumerate(keys):
            conf_metrics[f"luno_conf_lambda_{key}"] = float(conformal["lambda"])
            conf_metrics[f"luno_conf_coverage_{key}"] = float(conf_cov[c]) / n_samples
            conf_metrics[f"luno_conf_calib_pct_{key}"] = 100.0 * float(conf_pass[c]) / n_samples
            conf_metrics[f"luno_conf_bandwidth_{key}"] = float(conf_bw[c]) / n_samples
        if norm_n:
            norm_metrics["coverage_norm"] = norm_cov / norm_n
            norm_metrics["calib_pct_norm"] = 100.0 * norm_pass / norm_n

    ch_pct = {}
    for li, q in enumerate(run.PER_CHANNEL_PCT):
        for c, key in enumerate(keys):
            ch_pct[f"luno_sqrt_chi2_{key}_p{q}"] = run.mean_non_nan(
                smp[li][c] for smp in ch_p_samples
            )

    ause = {}
    if ause_samples:
        n_t = len(ause_samples[0][0])
        for c, key in enumerate(keys):
            per_t = [run.mean_finite(smp[c][t] for smp in ause_samples) for t in range(n_t)]
            for t, v in enumerate(per_t):
                ause[f"luno_ause_{key}_t{t:02d}"] = v
            ause[f"luno_ause_{key}"] = run.mean_finite(per_t)

    ch_t_pct = {}
    if ch_t_pct_samples:
        n_t = len(ch_t_pct_samples[0][0][0])
        for li, q in enumerate(run.PER_CHANNEL_PCT):
            for c, key in enumerate(keys):
                for t in range(n_t):
                    ch_t_pct[f"luno_sqrt_chi2_{key}_t{t:02d}_p{q}"] = run.mean_non_nan(
                        smp[li][c][t] for smp in ch_t_pct_samples
                    )

    ence = {}
    if rel_std2 is not None:
        _, n_t, n_bins = rel_std2.shape
        lr = log_rmse_over_rmv(rel_err2, rel_std2)
        for c, key in enumerate(keys):
            per_t = [run.mean_non_nan(lr[c, t].abs().tolist()) for t in range(n_t)]
            for t, v in enumerate(per_t):
                ence[f"luno_ence_{key}_t{t:02d}"] = v
            ence[f"luno_ence_{key}"] = run.mean_non_nan(per_t)
            curves = lr[c].tolist()
            rmv = torch.sqrt(rel_std2[c] / rel_count[c]).tolist()
            rmse_b = torch.sqrt(rel_err2[c] / rel_count[c]).tolist()
            for t in range(n_t):
                for b in range(n_bins):
                    pre = f"luno_reliability_{key}_t{t:02d}_b{b:02d}"
                    ence[f"{pre}_logratio"] = curves[t][b]
                    ence[f"{pre}_rmv"] = rmv[t][b]
                    ence[f"{pre}_rmse"] = rmse_b[t][b]

    cfg_metrics = {
        f"{name}_{keys[c]}": value / n_samples
        for (name, c), value in cfg_sums.items()
    }
    metrics = {
        **cfg_metrics,
        **base,
        **conf_metrics,
        **norm_metrics,
        **ch_pct,
        **ch_t_pct,
        **ause,
        **ence,
        "samples": n_samples,
    }

    refs = " ".join(f"p{q}={run.GAUSS_ABS_QUANTILES[q]}" for q in run.PER_CHANNEL_PCT
                    if q in run.GAUSS_ABS_QUANTILES)
    print(f"[eval:{task_name}] {n_samples} сэмплов; по каналам (sqrt_chi2 -- "
          f"квантили |остаток|/band, гаусс: {refs}):")
    for key in keys:
        pct = " ".join(f"p{q}={ch_pct[f'luno_sqrt_chi2_{key}_p{q}']:.3f}"
                       for q in run.PER_CHANNEL_PCT)
        print(f"[eval:{task_name}]   {key}: nll={base[f'luno_nll_{key}']:.4e} "
              f"rmse={base[f'luno_rmse_{key}']:.4e} "
              f"band_mean={base[f'luno_std_mean_{key}']:.4e} | sqrt_chi2 {pct}")
    if conf_metrics:
        print(f"[eval:{task_name}] конформная полоса (lambda={conformal['lambda']:.4g}, "
              f"alpha={conformal['alpha']}, delta={conformal['delta']}):")
        for key in keys:
            print(f"[eval:{task_name}]   {key}: coverage="
                  f"{conf_metrics[f'luno_conf_coverage_{key}']:.4f} "
                  f"calib_pct={conf_metrics[f'luno_conf_calib_pct_{key}']:.1f}% "
                  f"bandwidth={conf_metrics[f'luno_conf_bandwidth_{key}']:.4e}")
    if norm_metrics:
        print(f"[eval:{task_name}] покрытие шара (норма по каналам): "
              f"coverage={norm_metrics['coverage_norm']:.4f} "
              f"calib_pct={norm_metrics['calib_pct_norm']:.1f}%")
    return metrics
