import argparse
import copy
import json
from datetime import datetime, timezone
from pathlib import Path

import torch
import yaml

from muno.agents.temporal_agents.temporal_checkpoint import (
    read_temporal_checkpoint,
    restore_temporal_weights,
    save_temporal_checkpoint,
)
from muno.agents.temporal_agents.temporal_factory import prepare_temporal_system
from muno.agents.temporal_agents.temporal_multitask_experiment import (
    evaluate_temporal_multitask,
    fit_temporal_multitask,
)


def _merge(base, update):
    result = copy.deepcopy(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _apply_evaluation_data_overrides(setup, overrides):
    if not isinstance(overrides, dict):
        raise TypeError("data_overrides must be a dictionary")

    if set(overrides) - set(setup["tasks"]):
        raise ValueError("Unknown task in data_overrides")

    for name, options in overrides.items():
        if not isinstance(options, dict):
            raise TypeError(
                f"{name}: data overrides must be a dictionary"
            )

        if set(options) - {
            "time_selection", "chains", "trajectory_limits"
        }:
            raise ValueError(
                f"{name}: unsupported evaluation data override"
            )

        for key in ("chains", "trajectory_limits"):
            if key in options:
                if not isinstance(options[key], dict):
                    raise TypeError(
                        f"{name}: {key} must be a dictionary"
                    )
                if set(options[key]) - {"val", "test"}:
                    raise ValueError(
                        "Evaluation overrides may change val/test only"
                    )

        updated = _merge(setup["tasks"][name]["data"], options)

        # A new selector replaces the previous selector completely.
        if "time_selection" in options:
            updated["time_selection"] = copy.deepcopy(
                options["time_selection"]
            )

        setup["tasks"][name]["data"] = updated


def _load_config(path, seen=()):
    path = Path(path).expanduser().resolve()
    if path in seen:
        raise ValueError("Cyclic config inheritance")

    with path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    if not isinstance(config, dict):
        raise ValueError("Config must be a dictionary")

    parent = config.pop("extends", None)
    if parent is not None:
        config = _merge(
            _load_config(path.parent / parent, (*seen, path)), config
        )
    return config


def _coordinate_values(value):
    if not isinstance(value, dict):
        return value

    if set(value) != {"start", "step", "count"}:
        raise ValueError("Coordinate generator requires start, step and count")

    count = value["count"]
    if type(count) is not int or count < 2:
        raise ValueError("Coordinate count must be an integer >= 2")

    return [
        value["start"] + index * value["step"]
        for index in range(count)
    ]


def _expand_coordinates(setup):
    for task in setup["tasks"].values():
        data = task["data"]
        time_options = data.get("time_options", {})

        if "time_values" in time_options:
            time_options["time_values"] = _coordinate_values(
                time_options["time_values"]
            )

        spatial_options = data.get("spatial_options", {})
        for axis, values in spatial_options.get(
            "coordinate_values", {}
        ).items():
            spatial_options["coordinate_values"][axis] = (
                _coordinate_values(values)
            )


def _write_json(path, value):
    with path.open("w", encoding="utf-8") as handle:
        json.dump(
            value, handle, ensure_ascii=False, indent=2, allow_nan=False
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-name", default="temporal")
    parser.add_argument("--device", default=None)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--checkpoint")
    parser.add_argument("--tasks", nargs="+")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    config = _load_config(args.config)
    action = config.get("action", "train")
    if action not in ("train", "evaluate"):
        raise ValueError("action must be train or evaluate")

    checkpoint_path = args.checkpoint or config.get(
        "checkpoint" if action == "evaluate" else "init_checkpoint"
    )
    payload = (
        read_temporal_checkpoint(checkpoint_path)
        if checkpoint_path else None
    )
    if action == "evaluate" and payload is None:
        raise ValueError(
            "Evaluation requires --checkpoint or checkpoint in config"
        )

    setup = copy.deepcopy(
        payload["setup"] if action == "evaluate" else config["setup"]
    )

    if action == "evaluate":
        overrides = config.get("setup_overrides", {})
        if set(overrides) - {
            "run_dir", "file_paths", "netcdf_engine"
        }:
            raise ValueError(
                "Evaluation overrides may change storage paths only"
            )

        setup.update(copy.deepcopy(overrides))
        setup["train_operator"] = False

        _apply_evaluation_data_overrides(
            setup, config.get("data_overrides", {})
        )

    elif config.get("data_overrides"):
        raise ValueError(
            "data_overrides is supported only for evaluation"
        )

    if args.tasks:
        if action == "evaluate":
            raise ValueError("Evaluate all tasks stored in the checkpoint")

        unknown = set(args.tasks) - set(setup["tasks"])
        if unknown:
            raise ValueError(f"Unknown tasks: {sorted(unknown)}")

        setup["tasks"] = {
            name: item for name, item in setup["tasks"].items()
            if name in args.tasks
        }

    device = args.device or config.get("device", "auto")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    setup["device"] = device
    _expand_coordinates(setup)

    training = copy.deepcopy(config.get("training", {}))
    if args.epochs is not None:
        training["epochs"] = args.epochs

    if args.smoke:
        if action != "train":
            raise ValueError("--smoke is intended for training")

        training["epochs"] = 1
        for task in setup["tasks"].values():
            task["data"]["trajectory_limits"] = {
                "train": 1, "val": 1, "test": 1
            }
            for chain in task["data"]["chains"].values():
                chain["start_indices"] = [0]

    names = set(setup["tasks"])
    if args.tasks and training.get("task_weights") is not None:
        training["task_weights"] = {
            key: value
            for key, value in training["task_weights"].items()
            if key in names
        }

    evaluations = copy.deepcopy(config.get("evaluation", {}))
    if args.tasks:
        for key in ("task_weights", "metrics_options_by_task"):
            if evaluations.get(key) is not None:
                evaluations[key] = {
                    name: value
                    for name, value in evaluations[key].items()
                    if name in names
                }

    if not args.run_name or Path(args.run_name).name != args.run_name:
        raise ValueError("run-name must be a directory name")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = Path(config.get(
        "output_dir", "runs/temporal_agents"
    )).expanduser() / f"{args.run_name}_{stamp}"
    output.mkdir(parents=True, exist_ok=False)

    with prepare_temporal_system(**setup) as (model, data, manifest):
        if payload is not None:
            restore_temporal_weights(model, payload, manifest)

        batch_size = evaluations.get(
            "batch_size", training.get("batch_size", 1)
        )
        loaders = {
            name: agent.make_eval_loaders(batch_size)
            for name, agent in data.items()
        }

        _write_json(output / "run_metadata.json", {
            "config": config,
            "setup": setup,
            "manifest": manifest,
            "initial_checkpoint": (
                str(checkpoint_path) if checkpoint_path else None
            ),
            "training_options": training,
            "smoke": args.smoke,
        })

        fit = None
        if action == "train":
            if training.get("phase", "rollout") == "blocks":
                for name in model.task_names:
                    if (
                        data[name].datasets["train"].num_steps
                        != model.task_system(name).operator.block_steps
                    ):
                        raise ValueError(
                            f"{name}: block training requires "
                            "num_steps=block_steps"
                        )

            fit = fit_temporal_multitask(
                model,
                {
                    name: agent.datasets["train"]
                    for name, agent in data.items()
                },
                {name: items["val"] for name, items in loaders.items()},
                **training,
            )
            fit.pop("state_dict")

            destination = output / "checkpoint.pt"
            save_temporal_checkpoint(
                destination,
                model,
                setup=setup,
                manifest=manifest,
                training=fit,
            )

            restored = read_temporal_checkpoint(destination)
            current = model.state_dict()
            for name, value in restored["state_dict"].items():
                if (
                    torch.is_tensor(value)
                    and not torch.equal(value, current[name].cpu())
                ):
                    raise RuntimeError(
                        f"Checkpoint round-trip failed: {name}"
                    )

            restore_temporal_weights(model, restored, manifest)
            print("Checkpoint reload check passed.", flush=True)
            del restored, current

        split = evaluations.get("split", "test")
        if split not in ("val", "test"):
            raise ValueError("Evaluation split must be val or test")

        variants = evaluations.get("variants")
        if variants is None:
            variants = {
                "trained": {
                    "mode": training.get("mode", "overlap_messages"),
                    "rounds": training.get("rounds", 1),
                    "apply_correction": training.get(
                        "apply_correction", True
                    ),
                }
            }

        reports = {}
        for label, options in variants.items():
            if not label or Path(label).name != label:
                raise ValueError(
                    "Evaluation labels must be valid file names"
                )

            report = evaluate_temporal_multitask(
                model,
                {name: items[split] for name, items in loaders.items()},
                task_weights=evaluations.get("task_weights"),
                metrics_options_by_task=evaluations.get(
                    "metrics_options_by_task"
                ),
                **options,
            )

            examples = report.pop("examples")
            torch.save(examples, output / f"examples_{label}.pt")
            reports[label] = report

            print(
                f"[{label}] {split}_loss="
                f"{report['aggregate']['normalized_mse']:.6f}",
                flush=True,
            )

        _write_json(output / "results.json", {
            "training": fit,
            "evaluation_split": split,
            "evaluation": reports,
        })

    print(f"Results: {output}", flush=True)


if __name__ == "__main__":
    main()
