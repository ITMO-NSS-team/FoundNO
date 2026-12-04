"""Post-hoc UQ на замороженном MUNO: UQNO baseline и NPPC-like голова.

Реализует два post-hoc метода оценки неопределённости (``plans/MUNO_correlated_
UQ_coding_spec.tex``) с общим пайплайном:

* ``in_distr`` («задача файнтюна») — обучает вспомогательную голову на ``D_uq``
  (подвыборка train), калибрует конформный ``lambda`` на отложенной части val и
  оценивает val/test. Сохраняет веса головы и калибровку.
* ``out_distr`` (OOD) — ничего не обучает: берёт обученную голову и ``lambda`` у
  ``in_distr``-задачи того же ``task_idx`` (этого прогона или из файлов) и только
  оценивает.

Метрики — те же, что у LUNO (``evaluate_radius`` → ``evaluate_luno``): NLL,
перцентили ``sqrt(chi2)``, конформное покрытие/ширина, ENCE/AUSE.

Запуск из корня репозитория (или контейнера ``/workspace``)::

    python muno/uncertainty/run_posthoc_uq.py \
        --config experiments/scripts/configs/uqno_turbo_inf.yaml \
        --method uqno \
        --core-checkpoint weights/.../core --lift-checkpoint-dir ... \
        --proj-checkpoint-dir ... --in-normalizers ... --out-normalizers ...
"""
from __future__ import annotations

import argparse
import gc
import os
import pickle
import sys
import traceback
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS_SCRIPTS = PROJECT_ROOT / "experiments" / "scripts"
UNCERTAINTY_DIR = Path(__file__).resolve().parent

for _p in (str(PROJECT_ROOT), str(EXPERIMENTS_SCRIPTS), str(UNCERTAINTY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch  # noqa: E402

import dill  # noqa: E402

import run_luno_ggn_calibrate as run  # noqa: E402
from luno_torch.progress import set_enabled  # noqa: E402

from posthoc_common.head import (  # noqa: E402
    base_predict,
    build_head,
    freeze_module,
    head_state_dict,
    infer_hidden_channels,
)
from posthoc_common.calibrate import (  # noqa: E402
    calibrate_radius,
    channel_norm_residual,
    radius_coverage,
    radius_ratios,
)
from posthoc_common.evaluate import evaluate_radius  # noqa: E402
from uqno.head import UQNOHead  # noqa: E402
from uqno.loss import quantile_loss  # noqa: E402
from nppc.head import NPPCHead  # noqa: E402
from nppc.loss import nppc_loss  # noqa: E402

METHODS = ("uqno", "nppc")
DTYPE = torch.float32


# ----------------------------------------------------------------------------
# Аргументы
# ----------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="Post-hoc UQ (UQNO / NPPC) для multi-adapter Muno."
    )
    p.add_argument("--config", default="experiments/scripts/configs/luno_turbo_inf.yaml")
    p.add_argument("--tasks", default="all")
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--core-checkpoint", default=None)
    p.add_argument("--lift-checkpoint-dir", default=None)
    p.add_argument("--proj-checkpoint-dir", default=None)
    p.add_argument("--in-normalizers", default=None)
    p.add_argument("--out-normalizers", default=None)
    p.add_argument("--run-name", default=None)
    p.add_argument("--output-root", default=None)
    p.add_argument("--dtype", choices=["float32", "float64"], default="float32")
    # --- метод (глобальное значение по умолчанию; переопределяется uq.method) ---
    p.add_argument("--method", choices=METHODS, default=None,
                   help="Метод UQ по умолчанию (uqno|nppc). Задача может "
                        "переопределить ключом uq.method.")
    # --- обучение головы ---
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--max-train-samples", type=int, default=0,
                   help="Макс. число train-сэмплов на эпоху; 0 -- все.")
    # --- NPPC ---
    p.add_argument("--K", type=int, default=4)
    p.add_argument("--lambda-dir", type=float, default=1.0)
    p.add_argument("--lambda-var", type=float, default=1.0)
    p.add_argument("--head-input", choices=["input", "input_pred"], default="input",
                   help="Вход головы: 'input' -- только a (UQNO по умолчанию), "
                        "'input_pred' -- [a, sg(û)] (вариант NPPC).")
    # --- конформная калибровка ---
    p.add_argument("--alpha", type=float, default=0.1)
    p.add_argument("--delta", type=float, default=0.1)
    p.add_argument("--hoeffding-share", type=float, default=0.5)
    p.add_argument("--val-calib-frac", type=float, default=0.8,
                   help="Доля val, отдаваемая конформной калибровке.")
    p.add_argument("--max-eval-samples", type=int, default=0,
                   help="Макс. число val/test-сэмплов на задачу; 0 -- все.")
    p.add_argument("--no-progress", action="store_true")
    return p.parse_args()


# Ключи, переопределяемые блоком ``uq:`` задачи (валидация типов).
PER_TASK_UQ_KEYS = {
    "method": str,
    "K": int,
    "lambda_dir": float,
    "lambda_var": float,
    "head_input": str,
    "epochs": int,
    "lr": float,
    "weight_decay": float,
    "max_train_samples": int,
    "max_eval_samples": int,
    "alpha": float,
    "delta": float,
    "hoeffding_share": float,
    "val_calib_frac": float,
    "head_checkpoint": str,
    "prior_source": str,
}

_UQ_KEY_CHOICES = {
    "method": METHODS,
    "head_input": ("input", "input_pred"),
}


def apply_task_overrides(args, cfg):
    """Копия ``args`` с применённым блоком ``uq:`` задачи."""
    task_args = argparse.Namespace(**vars(args))
    overrides = cfg.get("uq") or {}
    if not isinstance(overrides, dict):
        raise ValueError(
            f"задача '{run.task_name(cfg, '?')}': блок uq должен быть словарём."
        )
    for key, value in overrides.items():
        if key not in PER_TASK_UQ_KEYS:
            raise ValueError(
                f"задача '{run.task_name(cfg, '?')}': неизвестный ключ uq.{key}; "
                f"допустимые: {sorted(PER_TASK_UQ_KEYS)}"
            )
        caster = PER_TASK_UQ_KEYS[key]
        try:
            value = caster(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"задача '{run.task_name(cfg, '?')}': uq.{key}={value!r} не "
                f"приводится к {caster.__name__}: {exc}"
            )
        choices = _UQ_KEY_CHOICES.get(key)
        if choices is not None and value not in choices:
            raise ValueError(
                f"задача '{run.task_name(cfg, '?')}': uq.{key}={value!r} вне "
                f"допустимых {choices}"
            )
        setattr(task_args, key, value)
    if task_args.method is None:
        raise ValueError(
            f"задача '{run.task_name(cfg, '?')}': не задан метод (--method или "
            f"uq.method). Допустимые: {METHODS}."
        )
    return task_args


# ----------------------------------------------------------------------------
# Голова
# ----------------------------------------------------------------------------

def head_channels(task_args, pipeline):
    """``(head_in, head_out)`` по каналам задачи и методу."""
    in_ch, out_ch = pipeline["loader_channels"][0]
    if task_args.method == "uqno":
        return in_ch, 1
    return (in_ch + out_ch) if task_args.head_input == "input_pred" else in_ch, \
        task_args.K * out_ch


def build_method_head(task_args, core, head_in, head_out, C_out, base_lifting,
                      model_config):
    """Собирает ``UQNOHead`` или ``NPPCHead`` под задачу."""
    base = build_head(core, head_in, head_out, model_config, base_lifting)
    if task_args.method == "uqno":
        return UQNOHead(base)
    return NPPCHead(base, K=task_args.K, C=C_out)


def head_input_tensor(task_args, x, pred_norm):
    """Вход головы: ``x`` или ``[x, sg(pred_norm)]``."""
    if task_args.head_input == "input_pred":
        return torch.cat([x, pred_norm.detach()], dim=1)
    return x


# ----------------------------------------------------------------------------
# Обучение и калибровка
# ----------------------------------------------------------------------------

def train_head(task_args, head, optimizer, train_loader, data_processor,
               base_lifting, core, base_projection, out_normalizer, device):
    """Обучает голову на ``D_uq`` (первые ``max_train_samples`` train-сэмплов)."""
    method = task_args.method
    alpha = task_args.alpha
    total_n = min(task_args.max_train_samples, len(train_loader.dataset)) \
        if task_args.max_train_samples > 0 else len(train_loader.dataset)
    for epoch in range(task_args.epochs):
        head.train()
        running = 0.0
        n = 0
        for sample in run.iter_samples(train_loader, total_n):
            sample = run.preprocess_sample(data_processor, sample)
            x = sample[0]["x"]
            y_raw = sample[0]["y"]
            y_norm = run.normalized_target(y_raw, out_normalizer)
            with torch.no_grad():
                pred_norm = base_predict(base_lifting, core, base_projection, x)
            if method == "uqno":
                E = head(head_input_tensor(task_args, x, pred_norm))
                loss = quantile_loss(pred_norm, E, y_norm, alpha)
            else:
                w, nu = head(head_input_tensor(task_args, x, pred_norm))
                e = (y_norm - pred_norm).detach()
                loss, _, _, _ = nppc_loss(
                    w, nu, e, task_args.lambda_dir, task_args.lambda_var
                )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running += float(loss.detach())
            n += 1
        head.eval()
        print(f"[train] epoch {epoch + 1}/{task_args.epochs}: "
              f"loss={running / max(n, 1):.6e} ({n} сэмплов)")
    return head


def calibrate_head(task_args, head, conformal_loader, data_processor,
                   base_lifting, core, base_projection, out_normalizer):
    """Конформный ``lambda`` (скаляр) по калибровочной части val."""
    ratios = []
    with torch.no_grad():
        for sample in run.iter_samples(conformal_loader, len(conformal_loader.dataset)):
            sample = run.preprocess_sample(data_processor, sample)
            x = sample[0]["x"]
            y_raw = sample[0]["y"]
            y_norm = run.normalized_target(y_raw, out_normalizer)
            pred_norm = base_predict(base_lifting, core, base_projection, x)
            if task_args.method == "uqno":
                E = head(head_input_tensor(task_args, x, pred_norm))
            else:
                w, nu = head(head_input_tensor(task_args, x, pred_norm))
                E = head.radius(w, nu)
            ratios.append(radius_ratios(pred_norm, E, y_norm))
    return calibrate_radius(ratios, task_args.alpha, task_args.delta,
                            task_args.hoeffding_share)


# ----------------------------------------------------------------------------
# Оценка
# ----------------------------------------------------------------------------

def make_sample_fn(head, base_lifting, core, base_projection, out_normalizer,
                   task_args, lam):
    """Фабрика ``sample_fn(sample) -> (pred_raw, band_raw, norm_info)``.

    ``band_raw`` — радиус ``E`` в raw-пространстве (без ``lambda``: конформный
    множитель применяется в ``evaluate_radius``). ``norm_info`` — нормо-
    поканальное покрытие ``(cov, passed)`` с применённым ``lambda``.
    """

    def sample_fn(sample):
        x = sample[0]["x"]
        y_raw = sample[0]["y"]
        with torch.no_grad():
            pred_norm = base_predict(base_lifting, core, base_projection, x)
            if task_args.method == "uqno":
                E = head(head_input_tensor(task_args, x, pred_norm))
            else:
                w, nu = head(head_input_tensor(task_args, x, pred_norm))
                E = head.radius(w, nu)
        C = pred_norm.shape[1]
        out_shape = y_raw.shape
        E_b = E.expand(E.shape[0], C, *E.shape[2:])  # (1, C, ...)
        pred_raw, band_raw = run.raw_from_normalized(
            pred_norm.reshape(-1), E_b.reshape(-1), out_normalizer, out_shape
        )
        norm_info = None
        if lam is not None:
            y_norm = run.normalized_target(y_raw, out_normalizer)
            cov = radius_coverage(pred_norm, E, y_norm, lam)
            norm_info = (cov, float(cov >= 1.0 - task_args.alpha))
        return pred_raw.reshape(out_shape), band_raw.reshape(out_shape), norm_info

    return sample_fn


# ----------------------------------------------------------------------------
# Прогон одной задачи
# ----------------------------------------------------------------------------

def run_one_task(task_args, cfg, task_idx, model_config, core, output_dir,
                 run_prefix, config_name, metrics_config, asset_cache, shared,
                 name=None):
    in_distr = cfg.get("task_type") == "in_distr"
    if name is None:
        name = run.task_name(cfg, 0)
    device = f"cuda:{task_args.device}" if torch.cuda.is_available() else "cpu"

    pipeline = run.build_task_pipeline(
        task_args, cfg, task_idx, model_config, core, asset_cache, in_distr=in_distr
    )
    data_processor, _ = run.build_data_processor(task_args, pipeline, task_idx)
    out_normalizer = data_processor.out_normalizer

    lifting = pipeline["lifting"].to(device=device).to(dtype=DTYPE)
    projection = pipeline["projection"].to(device=device).to(dtype=DTYPE)
    freeze_module(lifting)
    freeze_module(projection)

    C_out = pipeline["loader_channels"][0][1]

    # --- источник головы/калибровки для out_distr ---
    calib = None
    head_sd = None
    if not in_distr:
        if task_idx in shared:
            head_sd, calib = shared[task_idx]
            print(f"[head] out_distr: головa и калибровка in_distr-задачи "
                  f"task_idx={task_idx} этого прогона.")
        elif task_args.prior_source or task_args.head_checkpoint:
            head_sd, calib = load_head_from_files(task_args, task_idx)
        else:
            raise SystemExit(
                f"[plan] out_distr '{name}' (task_idx={task_idx}): нет in_distr-"
                f"задачи в прогоне и не заданы uq.prior_source/uq.head_checkpoint."
            )
        # Синхронизируем метод/K/вход головы с источником ДО построения головы,
        # чтобы архитектура (выходные каналы) совпала с обученной.
        if calib is not None:
            task_args.method = calib["method"]
            if task_args.method == "nppc":
                task_args.K = calib["K"]
            task_args.head_input = calib.get("head_input", task_args.head_input)

    head_in, head_out = head_channels(task_args, pipeline)
    head = build_method_head(task_args, core, head_in, head_out, C_out, lifting,
                             model_config).to(device=device)

    if not in_distr:
        head.load_state_dict(head_sd, strict=False)

    optimizer = None
    if in_distr:
        optimizer = torch.optim.AdamW(
            (p for p in head.parameters() if p.requires_grad),
            lr=task_args.lr, weight_decay=task_args.weight_decay,
        )
        print(f"\n[train] метод {task_args.method}, head_in={head_in}, "
              f"head_out={head_out}, C_out={C_out}, device={device}")
        train_head(task_args, head, optimizer, pipeline["train_loader"],
                   data_processor, lifting, core, projection, out_normalizer, device)

        # --- конформная калибровка ---
        calib = calibrate_head(
            task_args, head, pipeline["conformal_loader"], data_processor,
            lifting, core, projection, out_normalizer
        )
        calib.update({
            "method": task_args.method,
            "K": task_args.K if task_args.method == "nppc" else None,
            "head_input": task_args.head_input,
            "head_in_channels": head_in,
            "head_out_channels": head_out,
            "C_out": C_out,
            "val_calib_frac": task_args.val_calib_frac,
        })
        # Сохраняем веса головы (только обучаемая часть, без замороженного ядра).
        head_path = output_dir / f"{run_prefix}_head_{task_idx}.pt"
        torch.save(head_state_dict(head), head_path)
        calib["head_checkpoint"] = str(head_path)
        shared[task_idx] = (head_state_dict(head), calib)
        print(f"[save] голова -> {head_path}; lambda={calib['lambda']:.4g}")

    lam = calib["lambda"] if calib is not None else None
    conf = calib if calib is not None else None
    channel_names = (cfg.get("adapter") or {}).get("variable_names")
    sample_fn = make_sample_fn(head, lifting, core, projection, out_normalizer,
                               task_args, lam)

    max_eval = task_args.max_eval_samples
    val_metrics = evaluate_radius(
        pipeline["val_eval_loader"],
        len(pipeline["val_eval_loader"].dataset) if max_eval <= 0
        else min(max_eval, len(pipeline["val_eval_loader"].dataset)),
        sample_fn, data_processor, "val", conformal=conf,
        channel_names=channel_names, metrics_config=metrics_config,
        output_dir=output_dir, save_images=True,
    )
    test_metrics = evaluate_radius(
        pipeline["test_loader"],
        len(pipeline["test_loader"].dataset) if max_eval <= 0
        else min(max_eval, len(pipeline["test_loader"].dataset)),
        sample_fn, data_processor, "test", conformal=conf,
        channel_names=channel_names, metrics_config=metrics_config,
        output_dir=output_dir, save_images=False,
    )

    results = {
        "config": config_name,
        "task_name": name,
        "task_idx": task_idx,
        "task_type": cfg.get("task_type"),
        "in_distr": in_distr,
        "method": task_args.method,
        "head_in_channels": head_in,
        "head_out_channels": head_out,
        "C_out": C_out,
        "epochs": task_args.epochs if in_distr else None,
        "lr": task_args.lr if in_distr else None,
        "max_train_samples": task_args.max_train_samples if in_distr else None,
        "K": task_args.K if task_args.method == "nppc" else None,
        "lambda_dir": task_args.lambda_dir if task_args.method == "nppc" else None,
        "lambda_var": task_args.lambda_var if task_args.method == "nppc" else None,
        "head_input": task_args.head_input,
        "calibration": calib,
        "val": val_metrics,
        "test": test_metrics,
    }
    with open(output_dir / "metrics" / "val_metrics.pkl", "wb") as f:
        pickle.dump({"val": val_metrics}, f)
    with open(output_dir / "metrics" / "test_metrics.pkl", "wb") as f:
        pickle.dump({"test": test_metrics}, f)
    with open(output_dir / "uq_results.pkl", "wb") as f:
        pickle.dump(results, f)
    return results


def load_head_from_files(task_args, task_idx):
    """Загружает ``(head_state_dict, calib)`` из ``uq.head_checkpoint`` +
    ``uq.prior_source`` для out_distr-задачи без in_distr-соседа в прогоне."""
    if not (task_args.head_checkpoint and task_args.prior_source):
        raise SystemExit(
            "out_distr без in_distr-соседа требует и uq.head_checkpoint, и "
            "uq.prior_source."
        )
    head_path = run.rmi.resolve_path(task_args.head_checkpoint)
    src = run.rmi.resolve_path(task_args.prior_source)
    if src.is_file():
        pkl_path = src
    else:
        pkl_path = src / "uq_results.pkl"
    if not head_path.is_file():
        raise SystemExit(f"head_checkpoint {head_path} не существует.")
    if not pkl_path.is_file():
        raise SystemExit(f"prior_source: нет uq_results.pkl в {src}.")
    with open(pkl_path, "rb") as f:
        results = pickle.load(f)
    calib = results.get("calibration")
    if calib is None:
        raise SystemExit(f"prior_source {pkl_path}: нет поля calibration.")
    head_sd = torch.load(head_path, pickle_module=dill, map_location="cpu")
    return head_sd, calib


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------

def plan_tasks(args, selected):
    """Проверяет конфиг: in_distr/out_distr, метод, источники out_distr."""
    errors = []
    plans = []
    for position, cfg in selected:
        name = run.task_name(cfg, position)
        try:
            task_args = apply_task_overrides(args, cfg)
        except ValueError as exc:
            errors.append(str(exc))
            continue
        task_idx = run.resolve_task_idx(cfg, position)
        tt = cfg.get("task_type")
        if tt not in ("in_distr", "out_distr"):
            errors.append(f"задача '{name}': task_type={tt!r}; укажите "
                          f"in_distr или out_distr.")
            continue
        plans.append({"cfg": cfg, "name": name, "task_idx": task_idx,
                      "args": task_args, "in_distr": tt == "in_distr"})

    peers = {}
    for plan in plans:
        if plan["in_distr"]:
            if plan["task_idx"] in peers:
                errors.append(
                    f"task_idx={plan['task_idx']}: несколько in_distr-задач "
                    f"('{peers[plan['task_idx']]['name']}', '{plan['name']}')."
                )
            peers[plan["task_idx"]] = plan
    for plan in plans:
        if not plan["in_distr"]:
            a = plan["args"]
            if plan["task_idx"] not in peers and not (a.prior_source and a.head_checkpoint):
                errors.append(
                    f"out_distr '{plan['name']}' (task_idx={plan['task_idx']}): "
                    f"нет in_distr-задачи в прогоне и не заданы uq.prior_source + "
                    f"uq.head_checkpoint."
                )
    if errors:
        raise SystemExit("Конфиг задач некорректен:\n  - " + "\n  - ".join(errors))
    for plan in plans:
        print(f"[plan] {plan['name']} ({'in_distr' if plan['in_distr'] else 'out_distr'}, "
              f"task_idx={plan['task_idx']}, method={plan['args'].method})")
    return plans


def main():
    args = parse_args()
    set_enabled(not args.no_progress)
    global DTYPE
    if args.dtype == "float64":
        DTYPE = torch.float64
        run.DTYPE, run.CDTYPE = torch.float64, torch.complex128

    # Согласование с run.split_val_loaders: нужен только конформный сплит
    # (шумового пола нет — радиус уже обучается под остатки).
    args.conformal = True
    args.noise_floor = "none"
    args.conformal_frac = 0.5

    if not args.core_checkpoint:
        raise SystemExit("--core-checkpoint обязателен.")

    config_path = run.rmi.resolve_path(args.config)
    config = run.rmi.load_yaml_config(config_path)
    model_config = config.get("model", {})
    selected = run.select_tasks(config.get("tasks", []), args.tasks)
    print(f"[config] {config_path}")
    print(f"[tasks] {[run.task_name(cfg, i) for i, cfg in selected]}")

    plans = plan_tasks(args, selected)

    # --- core: загрузка и перенос на device (один раз на прогон) ---
    run._install_pickle_compat()
    print("Загрузка core (torch.load + dill):")
    core = run.rmi.load_from_dir(args.core_checkpoint, {"map_location": "cpu"})[0]
    device = f"cuda:{args.device}" if torch.cuda.is_available() else "cpu"
    core = core.to(device=device)
    for t in list(core.parameters()) + list(core.buffers()):
        t.data = t.data.to(dtype=run.CDTYPE if t.is_complex() else DTYPE, device=device)
    core.eval()
    for p in core.parameters():
        p.requires_grad_(False)
    print(f"[core] {type(core).__module__}.{type(core).__qualname__}, "
          f"параметров={sum(p.numel() for p in core.parameters()):,}")

    output_config = config.get("output", {})
    output_root = (args.output_root if args.output_root is not None
                   else output_config.get("root", "runs"))
    run_prefix = args.run_name if args.run_name is not None else config_path.stem
    in_distr_methods = [p["args"].method for p in plans if p["in_distr"]]
    method_label = "+".join(dict.fromkeys(
        in_distr_methods or [p["args"].method for p in plans]
    ))
    run_name = (f"{run_prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                f"_{method_label}")
    output_dir = run.rmi.resolve_path(output_root) / run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"output_dir: {output_dir}")

    asset_cache = {}
    shared = {}
    plans = sorted(plans, key=lambda p: 0 if p["in_distr"] else 1)
    computed, failed = [], []
    for plan in plans:
        name = plan["name"]
        task_idx = plan["task_idx"]
        kind = "in_distr" if plan["in_distr"] else "out_distr"
        task_dir = output_dir / name
        for d in (task_dir / "checkpoints", task_dir / "logs", task_dir / "metrics"):
            d.mkdir(parents=True, exist_ok=True)
        print(f"\n{'=' * 70}\n[task:{name}] старт ({kind}, task_idx={task_idx}, "
              f"method={plan['args'].method})\n{'=' * 70}")
        try:
            run_one_task(
                plan["args"], plan["cfg"], task_idx, model_config, core, task_dir,
                run_prefix, config_path.stem, config.get("metrics", {}),
                asset_cache, shared, name=name,
            )
            computed.append(name)
            print(f"[task:{name}] ГОТОВО -> {task_dir}")
        except Exception as exc:
            failed.append(name)
            print(f"[task:{name}] ОШИБКА, задача пропущена: "
                  f"{type(exc).__name__}: {exc}")
            traceback.print_exc()
            with open(task_dir / "uq_results.pkl", "wb") as f:
                pickle.dump({
                    "config": config_path.stem, "task_name": name,
                    "task_idx": task_idx, "task_type": kind,
                    "in_distr": plan["in_distr"],
                    "status": "failed", "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                }, f)
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    print(f"\nГотово. Посчитаны задачи ({len(computed)}): {computed}. "
          f"Упали ({len(failed)}): {failed}. Результаты: {output_dir}")


if __name__ == "__main__":
    main()
