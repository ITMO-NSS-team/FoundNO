import copy
import json
import re
from dataclasses import dataclass
from pathlib import Path

import torch
import yaml

from muno.agents.spatial_agents.spatial_data import SpatialDataAgent
from muno.agents.spatial_agents.spatial_experiment import evaluate_system
from muno.agents.spatial_agents.spatial_system import SpatialAgentSystem


MODE_ALIASES = {
    "full_field": "global",
    "without_messages": "local",
    "with_messages": "learned",
}


def resolve_mode(mode):
    mode = MODE_ALIASES.get(mode, mode)
    if mode not in SpatialAgentSystem.MODES | {"global"}:
        raise ValueError(f"Unknown prediction mode: {mode}")
    return mode


@dataclass
class RestoredSpatialRun:
    system: SpatialAgentSystem
    data: SpatialDataAgent
    settings: dict
    manifest: dict
    variant: str
    mode: str
    run_dir: Path

    def close(self):
        self.data.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


def load_spatial_run(
    run_dir,
    *,
    variant="learned_communication",
    device="cpu",
    data_overrides=None,
):
    run_dir = Path(run_dir).expanduser().resolve()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", variant):
        raise ValueError("Invalid checkpoint variant name")

    with (run_dir / "results.json").open(encoding="utf-8") as handle:
        report = json.load(handle)
    with (run_dir / "config.yaml").open(encoding="utf-8") as handle:
        saved_config = yaml.safe_load(handle)

    if variant not in report["training"]:
        raise ValueError(
            f"No trained variant {variant!r}; "
            f"available: {list(report['training'])}"
        )

    checkpoint = run_dir / f"{variant}.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)

    settings = copy.deepcopy(report["settings"])
    manifest = copy.deepcopy(report["data_manifest"])
    mode = resolve_mode(report["results"][variant]["mode"])

    data_options = copy.deepcopy(saved_config["data"])
    data_options.update({
        "run_dir": manifest["checkpoint_run"],
        "task_name": manifest["task_name"],
        "normalization_eps": manifest["normalization_eps"],
        "netcdf_engine": manifest["netcdf_engine"],
    })

    overrides = dict(data_overrides or {})
    allowed = {"run_dir", "file_paths", "netcdf_engine"}
    if set(overrides) - allowed:
        raise ValueError(
            f"Only these data overrides are supported: {sorted(allowed)}"
        )

    if "file_paths" in overrides:
        paths = dict(data_options.get("file_paths") or {})
        paths.update(overrides.pop("file_paths") or {})
        data_options["file_paths"] = paths
    data_options.update(overrides)

    device = torch.device(device)
    data = SpatialDataAgent(**data_options)

    try:
        for key in (
            "task_name",
            "task_index",
            "task_config",
            "source_length",
            "full_dataset_lengths",
            "trajectory_indices",
        ):
            if data.manifest[key] != manifest[key]:
                raise ValueError(
                    f"Restored data differs from the saved run: {key}"
                )

        data.to(device)
        system = SpatialAgentSystem(
            data.load_operator(device),
            data.in_channels,
            data.out_channels,
            **settings["system"],
        ).to(device)

        state = torch.load(
            checkpoint,
            map_location="cpu",
            weights_only=True,
        )
        system.load_state_dict(state, strict=True)
        system.eval()

    except Exception:
        data.close()
        raise

    return RestoredSpatialRun(
        system=system,
        data=data,
        settings=settings,
        manifest=manifest,
        variant=variant,
        mode=mode,
        run_dir=run_dir,
    )


@torch.no_grad()
def predict_batch(
    restored,
    inputs,
    *,
    mode=None,
    rounds=None,
    relaxation=None,
):
    """Accept unnormalized model inputs and return physical predictions."""
    mode = resolve_mode(restored.mode if mode is None else mode)
    rounds = restored.settings["rounds"] if rounds is None else rounds
    relaxation = (
        restored.settings["relaxation"]
        if relaxation is None else relaxation
    )

    if type(rounds) is not int or rounds < 0:
        raise ValueError("rounds must be a non-negative integer")
    if not 0.0 <= relaxation <= 1.0:
        raise ValueError("relaxation must be between 0 and 1")

    # Prediction requires inputs only; targets are not passed to the model.
    prepared = restored.data.prepare({"x": inputs})
    previous_mode = restored.system.training
    restored.system.eval()

    try:
        if mode == "global":
            prediction = restored.system.operator(prepared.inputs)
        else:
            prediction = restored.system(
                prepared.inputs,
                mode=mode,
                rounds=rounds,
                relaxation=relaxation,
            ).prediction

        expected = (
            prepared.inputs.shape[0],
            restored.data.out_channels,
            *prepared.inputs.shape[2:],
        )
        if tuple(prediction.shape) != expected:
            raise ValueError("Prediction shape does not match the saved task")

        physical = restored.data.decode(prediction)
        if not bool(torch.isfinite(physical).all()):
            raise FloatingPointError("Non-finite prediction")

        return physical
    finally:
        restored.system.train(previous_mode)


def evaluate_saved_run(
    restored,
    *,
    split="test",
    mode=None,
    rounds=None,
    relaxation=None,
    loader_options=None,
    seed=None,
):
    if split not in {"val", "test"}:
        raise ValueError("Evaluation split must be val or test")

    mode = resolve_mode(restored.mode if mode is None else mode)
    rounds = restored.settings["rounds"] if rounds is None else rounds
    relaxation = (
        restored.settings["relaxation"]
        if relaxation is None else relaxation
    )

    if type(rounds) is not int or rounds < 0:
        raise ValueError("rounds must be a non-negative integer")
    if not 0.0 <= relaxation <= 1.0:
        raise ValueError("relaxation must be between 0 and 1")

    options = copy.deepcopy(
        restored.settings["loaders"]
        if loader_options is None else loader_options
    )
    effective_seed = restored.settings["seed"] if seed is None else seed
    loaders = restored.data.make_loaders(
        seed=effective_seed,
        **options,
    )

    if loader_options is None and seed is None:
        if (
            restored.data.manifest["demo_selection"]
            != restored.manifest["demo_selection"]
        ):
            raise ValueError("Evaluation samples differ from the saved run")

    result = evaluate_system(
        restored.system,
        restored.data,
        loaders[split],
        mode=mode,
        rounds=rounds,
        time_start=restored.settings["time_start"],
        interface_width=restored.settings["interface_width"],
        relaxation=relaxation,
    )
    result["split"] = split
    result["data_manifest"] = copy.deepcopy(restored.data.manifest)
    return result
