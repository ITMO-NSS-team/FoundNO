import json
import math
import torch

from muno.agents.spatial_agents.spatial_experiment import _snapshot


def _plain(value):
    return json.loads(json.dumps(value, allow_nan=False))


def _contract(manifest):
    return _plain({
        "task_names": manifest["task_names"],
        "system_options": manifest["system_options"],
        "tasks": {
            name: {
                "spatial_coordinates": data["spatial_coordinates"],
                "adapter": data["checkpoint"]["task_config"]["adapter"],
                "task_index": data["checkpoint"]["task_index"],
                "normalization_eps": data["checkpoint"]["normalization_eps"],
            }
            for name, data in manifest["data"].items()
        },
    })


def save_temporal_checkpoint(
    destination, model, *, setup, manifest, training=None
):
    if list(model.task_names) != manifest["task_names"]:
        raise ValueError("Model tasks disagree with the manifest")

    torch.save({
        "format": "muno_temporal_agents",
        "version": 1,
        "setup": _plain(setup),
        "manifest": _plain(manifest),
        "training": _plain(training),
        "state_dict": _snapshot(model),
    }, destination)


def read_temporal_checkpoint(source):
    payload = torch.load(source, map_location="cpu", weights_only=True)

    if (
        not isinstance(payload, dict)
        or payload.get("format") != "muno_temporal_agents"
        or payload.get("version") != 1
    ):
        raise ValueError("Unsupported temporal checkpoint")

    required = {"setup", "manifest", "training", "state_dict"}
    if not required.issubset(payload):
        raise ValueError("Incomplete temporal checkpoint")

    return payload


def restore_temporal_weights(model, payload, manifest):
    if list(model.task_names) != manifest["task_names"]:
        raise ValueError("Model tasks disagree with the manifest")

    if _contract(payload["manifest"]) != _contract(manifest):
        raise ValueError(
            "Checkpoint differs in tasks, temporal setup, coordinates or adapters"
        )

    for name in model.task_names:
        saved_step = payload["manifest"]["data"][name]["time_step"]
        current_step = manifest["data"][name]["time_step"]

        if not math.isclose(
            saved_step, current_step, rel_tol=1e-4, abs_tol=0.0
        ):
            raise ValueError(
                f"{name}: checkpoint uses a different physical time step"
            )

    model.load_state_dict(payload["state_dict"], strict=True)
    model.zero_grad(set_to_none=True)
    model.eval()
