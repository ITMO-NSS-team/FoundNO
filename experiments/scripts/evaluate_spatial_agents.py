import argparse
import copy
import re
from datetime import datetime, timezone
from pathlib import Path

import torch
import yaml

from experiments.scripts.run_spatial_agents import (
    environment_info,
    save_report,
    write_json,
)
from muno.agents.spatial_agents.spatial_inference import (
    evaluate_saved_run,
    load_spatial_run,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-name", default="spatial_evaluation")
    parser.add_argument("--device")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.run_name):
        raise ValueError("Invalid run name")

    with args.config.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    required = {"output_dir", "checkpoint", "evaluation"}
    if not isinstance(config, dict) or not required <= set(config):
        raise ValueError("Required sections: output_dir, checkpoint, evaluation")
    if set(config) - required - {"plots"}:
        raise ValueError("Unknown config section")

    evaluation = copy.deepcopy(config["evaluation"])
    configured_device = evaluation.pop("device", "cpu")
    device = args.device or configured_device
    cases = evaluation.pop("cases")

    if set(evaluation) - {"split", "loader_options", "seed"}:
        raise ValueError("Unknown evaluation option")
    if not isinstance(cases, list) or not cases:
        raise ValueError("evaluation.cases must be a non-empty list")

    names = []
    for case in cases:
        if (
            not isinstance(case, dict)
            or set(case) - {"name", "mode", "rounds", "relaxation"}
        ):
            raise ValueError("Case accepts name, mode, rounds, relaxation")
        name = case.get("name")
        if not isinstance(name, str) or not name or name in names:
            raise ValueError("Each case requires a unique non-empty name")
        names.append(name)

    if torch.device(device).type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; use --device cpu")

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    directory = Path(config["output_dir"]).expanduser().resolve()
    directory = directory / f"{args.run_name}_{timestamp}"

    with load_spatial_run(device=device, **config["checkpoint"]) as restored:
        if args.smoke:
            options = copy.deepcopy(
                restored.settings["loaders"]
                if evaluation.get("loader_options") is None
                else evaluation["loader_options"]
            )
            options["limits"] = {"train": 1, "val": 1, "test": 1}
            evaluation["loader_options"] = options

        config["evaluation"] = {
            "device": str(device),
            **evaluation,
            "cases": cases,
        }
        directory.mkdir(parents=True, exist_ok=False)
        write_json(directory / "status.json", {"status": "running"})

        try:
            with (directory / "config.yaml").open("w", encoding="utf-8") as handle:
                yaml.safe_dump(config, handle, allow_unicode=True, sort_keys=False)

            write_json(directory / "environment.json", environment_info(device))

            settings = copy.deepcopy(restored.settings)
            settings.update({
                "device": str(device),
                "evaluation_split": evaluation.get("split", "test"),
                "evaluation_cases": cases,
                "source_checkpoint": {
                    "run_dir": str(restored.run_dir),
                    "variant": restored.variant,
                },
            })
            report = {
                "settings": settings,
                "results": {},
                "examples": {},
                "training": {},
                "checkpoints": {},
            }

            for case in cases:
                options = {
                    key: value
                    for key, value in case.items()
                    if key != "name"
                }
                result = evaluate_saved_run(restored, **evaluation, **options)
                name = case["name"]
                report["results"][name] = result["metrics"]
                report["examples"][name] = result["example"]
                report["data_manifest"] = result["data_manifest"]

                print(
                    f"[{name}] {result['split']}_loss="
                    f"{result['metrics']['normalized_mse']:.6f}",
                    flush=True,
                )

            report["settings"]["loaders"] = copy.deepcopy(
                restored.settings["loaders"]
                if evaluation.get("loader_options") is None
                else evaluation["loader_options"]
            )
            report["settings"]["seed"] = report["data_manifest"]["loader_seed"]

            save_report(report, directory, config.get("plots", {}))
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
