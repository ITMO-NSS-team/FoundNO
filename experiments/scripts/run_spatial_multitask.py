import argparse
import copy
import hashlib
import re
from datetime import datetime, timezone
from pathlib import Path

import torch
import yaml

from experiments.scripts.run_spatial_agents import (
    environment_info, make_figures, make_training_figure,
    result_tables, write_csv, write_json,
)
from muno.agents.spatial_agents.spatial_checkpoint import (
    BASELINE_MODES, TRAINING_MODES, load_multitask_run,
    predict_multitask_batch, read_multitask_checkpoint,
    save_multitask_checkpoint, validate_checkpoint_data,
)
from muno.agents.spatial_agents.spatial_experiment import _snapshot, seed_experiment
from muno.agents.spatial_agents.spatial_inference import resolve_mode
from muno.agents.spatial_agents.spatial_multitask_data import MultiTaskSpatialData
from muno.agents.spatial_agents.spatial_multitask_system import MultiTaskSpatialSystem
from muno.agents.spatial_agents.spatial_multitask_experiment import (
    evaluate_multitask, fit_multitask,
)


def evaluation_options(experiment):
    return {
        key: experiment[key]
        for key in (
            "rounds", "time_start", "interface_width",
            "relaxation", "task_weights",
        )
        if key in experiment
    }


def empty_report(experiment, data):
    return {
        "settings": copy.deepcopy(experiment),
        "data_manifest": data.manifest,
        "aggregate": {},
        "results": {},
        "examples": {},
        "training": {},
    }


def record_result(report, name, evaluated):
    report["aggregate"][name] = evaluated["aggregate"]
    report["results"][name] = evaluated["results"]
    report["examples"][name] = evaluated["examples"]
    report["task_weights"] = evaluated["task_weights"]
    report["split"] = evaluated["split"]


def run_training(config, directory):
    experiment = config["experiment"]
    allowed = {
        "device", "variants", "system_options", "train_operator", "rounds",
        "time_start", "interface_width", "relaxation", "task_weights",
        "training_options", "initialization",
    }
    if set(experiment) - allowed:
        raise ValueError("Unknown experiment option")

    variants = experiment.get(
        "variants", ["learned_communication", "learned_messages_disabled"]
    )
    ablation = "learned_messages_disabled"
    known = set(BASELINE_MODES) | set(TRAINING_MODES) | {ablation}
    if not isinstance(variants, list) or not variants:
        raise ValueError("variants must be a non-empty list")
    if any(not isinstance(name, str) for name in variants):
        raise ValueError("Variant names must be strings")
    if len(set(variants)) != len(variants) or set(variants) - known:
        raise ValueError("Unknown or repeated variant")
    if ablation in variants and "learned_communication" not in variants:
        raise ValueError("Message ablation requires learned_communication")
    if "global_finetune" in variants and not experiment.get("train_operator", False):
        raise ValueError("global_finetune requires train_operator: true")

    with MultiTaskSpatialData(**config["data"]) as data:
        seed_experiment(data.seed)
        model = MultiTaskSpatialSystem.from_data_agents(
            data.agents,
            experiment["system_options"],
            train_operator=experiment.get("train_operator", False),
            device=experiment.get("device", "cpu"),
        )
        data.to(experiment.get("device", "cpu"))
        initialization = experiment.get("initialization")

        if initialization is not None:
            if set(initialization) != {"run_dir", "variant"}:
                raise ValueError("initialization requires run_dir and variant")
            if set(variants) & set(BASELINE_MODES):
                raise ValueError("Run original baselines separately from warm-start")
            payload = read_multitask_checkpoint(**initialization)
            validate_checkpoint_data(payload, data, exact_selection=False)
            old_options = payload["config"]["experiment"]["system_options"]
            if old_options != experiment["system_options"]:
                raise ValueError("Warm-start system_options must match")
            model.load_state_dict(payload["state_dict"], strict=True)
            del payload

        initial_state = _snapshot(model)
        report = empty_report(experiment, data)
        options = evaluation_options(experiment)

        def evaluate(name, mode):
            record_result(report, name, evaluate_multitask(
                model, data, mode=mode, **options
            ))

        for name, mode in BASELINE_MODES.items():
            if name in variants:
                evaluate(name, mode)

        for name, mode in TRAINING_MODES.items():
            if name not in variants:
                continue
            model.load_state_dict(initial_state, strict=True)
            training_options = dict(experiment.get("training_options", {}))
            if set(training_options) - {
                "epochs", "learning_rate", "weight_decay", "gradient_clip"
            }:
                raise ValueError("Unknown training option")

            fitted = fit_multitask(
                model,
                data,
                mode=mode,
                rounds=experiment.get("rounds", 1),
                time_start=experiment.get("time_start", 0),
                task_weights=experiment.get("task_weights"),
                **training_options,
            )
            fitted.pop("state_dict")
            fitted["initialization"] = copy.deepcopy(initialization)
            fitted["optimizer"] = "new"
            report["training"][name] = fitted

            save_multitask_checkpoint(
                directory / f"{name}.pt",
                model, data, config, name, fitted,
            )
            evaluate(name, mode)
            if name == "learned_communication" and ablation in variants:
                evaluate(ablation, "local")

        for key in ("results", "examples", "aggregate"):
            report[key] = {name: report[key][name] for name in variants}
        return report


def run_evaluation(config):
    evaluation = dict(config["evaluation"])
    if set(evaluation) - {"device", "split", "cases", "limits", "task_weights"}:
        raise ValueError("Unknown evaluation option")

    cases = evaluation["cases"]
    if not isinstance(cases, list) or not cases:
        raise ValueError("cases must be a non-empty list")
    names = set()
    for case in cases:
        if set(case) - {"name", "mode", "rounds", "relaxation"}:
            raise ValueError("Unknown case option")
        name = case.get("name")
        if not isinstance(name, str) or not name or name in names:
            raise ValueError("Each case requires a unique name")
        names.add(name)

    with load_multitask_run(
        **config["checkpoint"],
        device=evaluation.get("device", "cpu"),
        limits=evaluation.get("limits"),
    ) as restored:
        settings = copy.deepcopy(restored.config["experiment"])
        settings["evaluation_cases"] = cases
        settings["source_checkpoint"] = config["checkpoint"]
        settings["device"] = evaluation.get("device", "cpu")
        options = evaluation_options(settings)
        if "task_weights" in evaluation:
            options["task_weights"] = evaluation["task_weights"]
        report = empty_report(settings, restored.data)

        for case in cases:
            selected = {
                key: value for key, value in case.items() if key != "name"
            }
            selected["mode"] = resolve_mode(selected.get(
                "mode", TRAINING_MODES[restored.variant]
            ))
            evaluated = evaluate_multitask(
                restored.system,
                restored.data,
                split=evaluation.get("split", "test"),
                **{**options, **selected},
            )
            record_result(report, case["name"], evaluated)
            print(
                f"[{case['name']}] {evaluated['split']}_loss="
                f"{evaluated['aggregate']['normalized_mse']:.6f}",
                flush=True,
            )
        return report


def write_reports(report, directory, plots):
    write_json(directory / "results.json", {
        key: value for key, value in report.items() if key != "examples"
    })
    write_csv(directory / "comparison.csv", [
        {"variant": name, **metrics}
        for name, metrics in report["aggregate"].items()
    ])
    write_csv(directory / "training.csv", [
        {"variant": name, **{
            key: value for key, value in row.items()
            if key not in {"train_by_task", "validation_by_task"}
        }}
        for name, fitted in report["training"].items()
        for row in fitted["history"]
    ])
    torch.save(report["examples"], directory / "examples.pt")

    for index, task in enumerate(report["data_manifest"]["task_names"]):
        target = directory / f"task_{index}"
        target.mkdir()
        task_training = {}

        for variant, fitted in report["training"].items():
            history = [{
                "epoch": row["epoch"],
                "train_mse": (
                    None if row["train_by_task"] is None
                    else row["train_by_task"][task]
                ),
                "validation_mse": row["validation_by_task"][task],
                "train_seconds": row["train_seconds"],
            } for row in fitted["history"]]
            task_training[variant] = {
                "best_epoch": fitted["best_epoch"],
                "history": history,
            }

        task_report = {
            "task_name": task,
            "settings": {
                "system": report["settings"]["system_options"][task],
                "evaluation_split": report["split"],
            },
            "results": {
                name: values[task]
                for name, values in report["results"].items()
            },
            "examples": {
                name: values[task]
                for name, values in report["examples"].items()
            },
            "training": task_training,
        }
        write_json(target / "results.json", {
            key: value for key, value in task_report.items()
            if key != "examples"
        })
        summary, errors, history = result_tables(task_report)
        write_csv(target / "comparison.csv", summary)
        write_csv(target / "time_errors.csv", errors)
        write_csv(target / "training.csv", history)

        if plots is not False:
            figures = make_figures(
                task_report, **(plots or {}).get(task, {})
            )
            for name, figure in figures.items():
                try:
                    figure.savefig(target / f"{name}.png", dpi=140)
                finally:
                    figure.clear()

    if plots is not False and report["training"]:
        figure = make_training_figure(report["training"])
        try:
            figure.savefig(directory / "training.png", dpi=140)
        finally:
            figure.clear()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-name", default="spatial_multitask")
    parser.add_argument("--device")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.run_name):
        raise ValueError("Invalid run name")
    with args.config.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError("Config must be a mapping")

    evaluating = "checkpoint" in config
    required = (
        {"output_dir", "checkpoint", "evaluation"}
        if evaluating
        else {"output_dir", "data", "experiment"}
    )
    if not required <= set(config) or set(config) - required - {"plots"}:
        raise ValueError(
            f"Expected sections: {sorted(required)} and optional plots"
        )

    section = config["evaluation" if evaluating else "experiment"]
    if args.device is not None:
        section["device"] = args.device
    if args.epochs is not None:
        if evaluating or args.epochs < 0:
            raise ValueError("--epochs requires training and a non-negative value")
        section.setdefault("training_options", {})["epochs"] = args.epochs

    if args.smoke:
        limits = {"train": 1, "val": 1, "test": 1}
        if evaluating:
            section["limits"] = limits
        else:
            config["data"]["batch_size"] = 1
            config["data"]["limits"] = limits
            for task in config["data"]["tasks"].values():
                task["limits"] = limits.copy()
            section.setdefault("training_options", {})["epochs"] = 1
        config["plots"] = False

    device = section.get("device", "cpu")
    if torch.device(device).type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; use --device cpu")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    directory = Path(config["output_dir"]).expanduser().resolve()
    directory = directory / f"{args.run_name}_{stamp}"
    directory.mkdir(parents=True, exist_ok=False)
    write_json(directory / "status.json", {"status": "running"})

    try:
        with (directory / "config.yaml").open("w", encoding="utf-8") as handle:
            yaml.safe_dump(config, handle, allow_unicode=True, sort_keys=False)

        environment = environment_info(device)
        environment["code_sha256"][str(Path(__file__).resolve())] = hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest()
        write_json(directory / "environment.json", environment)

        report = (
            run_evaluation(config)
            if evaluating else run_training(config, directory)
        )
        write_reports(report, directory, config.get("plots", {}))

        if args.smoke and not evaluating:
            for variant in report["training"]:
                with load_multitask_run(directory, variant=variant, device=device) as restored:
                    for task, example in report["examples"][variant].items():
                        prediction = predict_multitask_batch(
                            restored, task, example["input"]
                        )
                        torch.testing.assert_close(
                            prediction.cpu(),
                            example["prediction"],
                            rtol=1e-4,
                            atol=1e-5,
                        )
            print("Checkpoint reload check passed.", flush=True)

        write_json(directory / "status.json", {"status": "complete"})
    except Exception as error:
        write_json(directory / "status.json", {
            "status": "failed",
            "error": f"{type(error).__name__}: {error}",
        })
        raise

    print(f"Results: {directory}")


if __name__ == "__main__":
    main()
