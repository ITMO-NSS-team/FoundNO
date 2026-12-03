"""Эксперименты object_uq: все задачи конфига, без LUNO.

Те же конфиги и чекпойнты, что у ``run_luno_ggn_calibrate.py`` (блоки ``luno:``
задач игнорируются, ``task_type`` не важен). Для каждой задачи на выбранном
сплите (по умолчанию test) считается предсказание ``ŷ`` в raw-пространстве и
поле ошибки ``e = ŷ - y``, по нему -- автокорреляция по теореме Винера --
Хинчина (``autocorr.py``) для каждого канала и момента времени:

* графики ``C(r) / C(0)`` -- сетка по времени и наложение всех t на канал;
* ``L = ∫C(r)dr`` (и ``L_zc`` -- до первого нуля ``C``) -- одно число на
  (канал, t), таблица ``autocorr_L.csv`` и график ``L(t)``;
* ``nrmse`` по (канал, t) -- для контекста.

Флаг ``--fields error,target,pred`` добавляет ту же автокорреляцию для самого
поля / предсказания: сравнение длины корреляции ошибки с масштабом поля.

Выход::

    <output-root>/<prefix>_<timestamp>_object_uq/
        autocorr_L_all.csv            # все задачи
        <task>/object_uq_results.pkl  # numpy-массивы, см. autocorr.AutocorrAccumulator.result
        <task>/autocorr_L.csv
        <task>/plots/{field}_{channel}_C_r_grid.png
        <task>/plots/{field}_{channel}_C_r_overlay.png
        <task>/plots/{field}_L_t.png

Пример::

    python muno/uncertainty/object_uq/run_object_uq.py \\
        --config experiments/scripts/configs/luno_turbo_inf.yaml \\
        --core-checkpoint ... --lift-checkpoint-dir ... --proj-checkpoint-dir ... \\
        --in-normalizers ... --out-normalizers ...

Перерисовать графики без модели: ``plot_object_uq.py <папка прогона>``.
"""

from __future__ import annotations

import argparse
import gc
import pickle
import sys
import traceback
from datetime import datetime
from pathlib import Path

OBJECT_UQ_DIR = Path(__file__).resolve().parent
UNCERTAINTY_DIR = OBJECT_UQ_DIR.parent
for _p in (str(UNCERTAINTY_DIR), str(OBJECT_UQ_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch  # noqa: E402

import run_luno_ggn_calibrate as run  # noqa: E402
from luno_torch.progress import set_enabled, tqdm  # noqa: E402

from autocorr import PADDING_MODES, AutocorrAccumulator, to_groups  # noqa: E402
from report import save_task_outputs, write_csv  # noqa: E402

FIELDS = ("error", "target", "pred")
SPLITS = {"test": "test_loader", "val": "val_eval_loader"}


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="object_uq: автокорреляция поля ошибки (Винер -- Хинчин) "
                    "по всем задачам конфига, без LUNO."
    )
    p.add_argument("--config", required=True)
    p.add_argument("--tasks", default="all",
                   help="'all' или имена задач через запятую.")
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--core-checkpoint", required=True)
    p.add_argument("--lift-checkpoint-dir", required=True)
    p.add_argument("--proj-checkpoint-dir", required=True)
    p.add_argument("--in-normalizers", required=True)
    p.add_argument("--out-normalizers", required=True)
    p.add_argument("--run-name", default=None)
    p.add_argument("--output-root", default=None)
    p.add_argument("--dtype", choices=["float32", "float64"], default="float32")
    p.add_argument("--split", choices=sorted(SPLITS), default="test")
    p.add_argument("--max-samples", type=int, default=0,
                   help="Сколько сэмплов на задачу; 0 -- все.")
    p.add_argument("--fields", default="error",
                   help=f"Поля для автокорреляции через запятую из {FIELDS}.")
    p.add_argument("--padding", choices=PADDING_MODES, default="periodic",
                   help="periodic -- круговая корреляция FFT (периодический "
                        "домен); zero -- дополнение нулями до 2n без заворота.")
    p.add_argument("--no-demean", action="store_true",
                   help="Не вычитать пространственное среднее поля перед FFT.")
    p.add_argument("--no-plots", action="store_true")
    p.add_argument("--no-progress", action="store_true")
    args = p.parse_args(argv)
    args.fields = [f.strip() for f in args.fields.split(",") if f.strip()]
    bad = [f for f in args.fields if f not in FIELDS]
    if bad or not args.fields:
        p.error(f"--fields: неизвестные {bad}; допустимо {FIELDS}")
    return args


# ----------------------------------------------------------------------------
# Модель
# ----------------------------------------------------------------------------

def load_core(args):
    run._install_pickle_compat()
    core = run.rmi.load_from_dir(args.core_checkpoint, {"map_location": "cpu"})[0]
    device = f"cuda:{args.device}" if torch.cuda.is_available() else "cpu"
    core = core.to(device=device)
    # Как в run_luno_ggn_calibrate.main: точность поэлементно, чтобы не потерять
    # мнимую часть спектральных весов.
    for t in list(core.parameters()) + list(core.buffers()):
        t.data = t.data.to(dtype=run.CDTYPE if t.is_complex() else run.DTYPE)
    return core.eval()


def predict_raw(lifting, core, projection, x, out_normalizer, out_shape):
    """projection(core(lifting(x))) + денормализация выхода."""
    y_norm = projection(core(lifting(x.to(run.DTYPE))))
    zeros = torch.zeros_like(y_norm.reshape(-1))
    mean_raw, _ = run.raw_from_normalized(y_norm.reshape(-1), zeros, out_normalizer, out_shape)
    return mean_raw.reshape(out_shape)


def nrmse_ct(pred, target):
    """``RMSE / RMS(target)`` по (канал, t) -> ``(C, T)``."""
    groups_p = to_groups(pred.double()).flatten(2)
    groups_y = to_groups(target.double()).flatten(2)
    err = ((groups_p - groups_y) ** 2).mean(-1).sqrt()
    return err / (groups_y ** 2).mean(-1).sqrt().clamp_min(1e-7)


# ----------------------------------------------------------------------------
# Задача
# ----------------------------------------------------------------------------

def evaluate_task(args, cfg, task_idx, model_config, core, asset_cache, name):
    pipeline = run.build_task_pipeline(args, cfg, task_idx, model_config, core,
                                       asset_cache, in_distr=False)
    device = f"cuda:{args.device}" if torch.cuda.is_available() else "cpu"
    lifting = pipeline["lifting"].to(device=device).to(dtype=run.DTYPE).eval()
    projection = pipeline["projection"].to(device=device).to(dtype=run.DTYPE).eval()
    data_processor, _ = run.build_data_processor(args, pipeline, task_idx)
    out_normalizer = data_processor.out_normalizer

    loader = pipeline[SPLITS[args.split]]
    n_total = len(loader.dataset)
    n = n_total if args.max_samples <= 0 else min(args.max_samples, n_total)
    accs = {f: AutocorrAccumulator(args.padding, not args.no_demean) for f in args.fields}
    nrmse_sum, n_seen, n_ch = None, 0, None
    with torch.no_grad():
        for sample in tqdm(run.iter_samples(loader, n), total=n,
                           desc=f"[object_uq:{name}] {args.split}", unit="smp", leave=False):
            sample = run.preprocess_sample(data_processor, sample)
            target = sample[0]["y"]
            pred = predict_raw(lifting, core, projection, sample[0]["x"],
                               out_normalizer, target.shape)
            fields = {"error": pred - target, "target": target, "pred": pred}
            for f, acc in accs.items():
                acc.add(fields[f])
            nr = nrmse_ct(pred, target)
            nrmse_sum = nr if nrmse_sum is None else nrmse_sum + nr
            n_seen += 1
            n_ch = target.shape[1]
    if n_seen == 0:
        raise SystemExit(f"[object_uq:{name}] в {args.split} нет ни одного сэмпла.")

    channel_names = (cfg.get("adapter") or {}).get("variable_names")
    channels = run.channel_key_names(channel_names, n_ch)
    return {
        "channels": channels,
        "samples": n_seen,
        "samples_total": n_total,
        "nrmse": (nrmse_sum / n_seen).cpu().numpy(),
        "autocorr": {f: acc.result() for f, acc in accs.items()},
    }


def print_summary(result: dict):
    name = result["task_name"]
    res = result["autocorr"].get("error") or next(iter(result["autocorr"].values()))
    print(f"[object_uq:{name}] {result['samples']}/{result['samples_total']} сэмплов; "
          f"L = ∫C(r)dr в пикселях (среднее по t, мин..макс по t):")
    for c, ch in enumerate(result["channels"]):
        L, Lzc = res["L_mean"][c], res["L_zc_mean"][c]
        print(f"[object_uq:{name}]   {ch}: L={L.mean():.2f} ({L.min():.2f}..{L.max():.2f}) "
              f"| L_zc={Lzc.mean():.2f} | nrmse={result['nrmse'][c].mean():.4f}")


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------

def main(argv=None):
    args = parse_args(argv)
    set_enabled(not args.no_progress)
    if args.dtype == "float64":
        run.DTYPE, run.CDTYPE = torch.float64, torch.complex128

    config_path = run.rmi.resolve_path(args.config)
    config = run.rmi.load_yaml_config(config_path)
    model_config = config.get("model", {})
    selected = run.select_tasks(config.get("tasks", []), args.tasks)
    print(f"[config] {config_path}")
    print(f"[tasks] {[run.task_name(cfg, i) for i, cfg in selected]}")

    core = load_core(args)

    output_root = (args.output_root if args.output_root is not None
                   else config.get("output", {}).get("root", "runs"))
    prefix = args.run_name if args.run_name is not None else config_path.stem
    output_dir = (run.rmi.resolve_path(output_root)
                  / f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_object_uq")
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"output_dir: {output_dir}")

    asset_cache = {}
    done, failed, all_rows = [], [], []
    for position, cfg in selected:
        name = run.task_name(cfg, position)
        task_idx = run.resolve_task_idx(cfg, position)
        task_dir = output_dir / name
        task_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n{'=' * 70}\n[task:{name}] task_idx={task_idx}, "
              f"{cfg.get('task_type')}\n{'=' * 70}")
        result = {"config": config_path.stem, "task_name": name, "task_idx": task_idx,
                  "task_type": cfg.get("task_type"), "split": args.split,
                  "padding": args.padding, "demean": not args.no_demean}
        try:
            result.update(evaluate_task(args, cfg, task_idx, model_config, core,
                                        asset_cache, name))
            result["status"] = "ok"
            print_summary(result)
            all_rows += save_task_outputs(result, task_dir, plots=not args.no_plots)
            done.append(name)
        except Exception as exc:
            print(f"[task:{name}] ОШИБКА: {type(exc).__name__}: {exc}")
            traceback.print_exc()
            result.update(status="failed", error=f"{type(exc).__name__}: {exc}",
                          traceback=traceback.format_exc())
            failed.append(name)
        finally:
            with open(task_dir / "object_uq_results.pkl", "wb") as f:
                pickle.dump(result, f)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    write_csv(all_rows, output_dir / "autocorr_L_all.csv")
    print(f"\nГотово: {len(done)} задач посчитано, упали {failed}. "
          f"Результаты: {output_dir}")


if __name__ == "__main__":
    main()
