import copy
from dataclasses import dataclass
from pathlib import Path

import torch

from muno.agents.spatial_agents.spatial_experiment import _snapshot
from muno.agents.spatial_agents.spatial_inference import resolve_mode
from muno.agents.spatial_agents.spatial_multitask_data import MultiTaskSpatialData
from muno.agents.spatial_agents.spatial_multitask_system import MultiTaskSpatialSystem


TRAINING_MODES = {
    "global_finetune": "global",
    "local_correction": "local",
    "learned_communication": "learned",
}
BASELINE_MODES = {
    "global_pretrained": "global",
    "independent_pretrained": "independent",
    "consensus_pretrained": "consensus",
}


def read_multitask_checkpoint(run_dir, variant):
    if variant not in TRAINING_MODES:
        raise ValueError(f"Unknown trained variant: {variant}")
    path = Path(run_dir).expanduser().resolve() / f"{variant}.pt"
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("format") != "spatial_multitask_v1":
        raise ValueError("Expected a multitask spatial checkpoint")
    if payload["variant"] != variant:
        raise ValueError("Checkpoint variant mismatch")
    return payload


def validate_checkpoint_data(payload, data, *, exact_selection):
    previous = payload["data_manifest"]
    if list(data.task_names) != previous["task_names"]:
        raise ValueError("Checkpoint task names/order differ from current data")
    first = next(iter(data.agents.values()))
    if first.metadata["config"] != payload["muno_config"]:
        raise ValueError("Original MUNO configuration differs from the checkpoint")
    keys = [
        "task_name", "task_index", "task_config", "source_length",
        "full_dataset_lengths", "trajectory_indices", "normalization_eps",
    ]
    if exact_selection:
        keys.append("demo_selection")
    for name, agent in data.agents.items():
        for key in keys:
            if agent.manifest[key] != previous["tasks"][name][key]:
                raise ValueError(f"{name}: checkpoint data mismatch: {key}")


def save_multitask_checkpoint(path, system, data, config, variant, training):
    first = next(iter(data.agents.values()))
    payload = {
        "format": "spatial_multitask_v1",
        "variant": variant,
        "config": copy.deepcopy(config),
        "muno_config": copy.deepcopy(first.metadata["config"]),
        "data_manifest": data.manifest,
        "training": copy.deepcopy(training),
        "state_dict": _snapshot(system),
    }
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


@dataclass
class RestoredMultiTaskRun:
    system: MultiTaskSpatialSystem
    data: MultiTaskSpatialData
    config: dict
    variant: str

    def close(self):
        self.data.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


def load_multitask_run(
    run_dir, *, variant="learned_communication", device="cpu",
    data_overrides=None, limits=None,
):
    payload = read_multitask_checkpoint(run_dir, variant)
    config = copy.deepcopy(payload["config"])
    overrides = dict(data_overrides or {})
    if set(overrides) - {"run_dir", "file_paths", "netcdf_engine"}:
        raise ValueError("Data overrides accept run_dir, file_paths, netcdf_engine")
    if "file_paths" in overrides:
        paths = dict(config["data"].get("file_paths") or {})
        paths.update(overrides.pop("file_paths"))
        config["data"]["file_paths"] = paths
    config["data"].update(overrides)

    if limits is not None:
        config["data"]["limits"] = dict(limits)
        for options in config["data"]["tasks"].values():
            options["limits"] = dict(limits)

    data = MultiTaskSpatialData(**config["data"])
    try:
        validate_checkpoint_data(payload, data, exact_selection=limits is None)
        experiment = config["experiment"]
        system = MultiTaskSpatialSystem.from_data_agents(
            data.agents,
            experiment["system_options"],
            train_operator=experiment.get("train_operator", False),
            device=device,
        )
        system.load_state_dict(payload["state_dict"], strict=True)
        system.eval()
        data.to(device)
    except Exception:
        data.close()
        raise
    return RestoredMultiTaskRun(system, data, config, variant)


@torch.no_grad()
def predict_multitask_batch(restored, task_name, inputs, *, mode=None, rounds=None):
    settings = restored.config["experiment"]
    mode = resolve_mode(TRAINING_MODES[restored.variant] if mode is None else mode)
    rounds = settings.get("rounds", 1) if rounds is None else rounds
    if type(rounds) is not int or rounds < 0:
        raise ValueError("rounds must be a non-negative integer")

    prepared = restored.data.prepare(task_name, {"x": inputs})
    previous = restored.system.training
    restored.system.eval()
    try:
        prediction, _ = restored.system(
            task_name, prepared.inputs, mode=mode, rounds=rounds,
            relaxation=settings.get("relaxation", 1.0),
        )
        physical = restored.data.decode(task_name, prediction)
        if not bool(torch.isfinite(physical).all()):
            raise FloatingPointError("Non-finite prediction")
        return physical
    finally:
        restored.system.train(previous)
