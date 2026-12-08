import copy
import math
import random
import time
import warnings

import numpy as np
import torch

from muno.agents.spatial_agents.spatial_metrics import SpatialMetrics, select_forecast
from muno.agents.spatial_agents.spatial_system import SpatialAgentSystem


def seed_experiment(seed):
    if type(seed) is not int or not 0 <= seed < 2 ** 32:
        raise ValueError("seed must be an integer in [0, 2**32)")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _snapshot(system):
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Attempting to update metadata for a module with metadata already",
            category=UserWarning,
            module=r"neuralop[.]models[.]base_model",
        )
        state = system.state_dict()

    # This neuralop version inserts constructor metadata as an unprefixed key.
    state.pop("_metadata", None)

    for name, value in state.items():
        state[name] = (
            value.detach().cpu().clone()
            if torch.is_tensor(value)
            else copy.deepcopy(value)
        )

    return state


def _forward(system, inputs, mode, rounds, relaxation):
    if mode == "global":
        return system.operator(inputs), None

    output = system(
        inputs,
        mode=mode,
        rounds=rounds,
        relaxation=relaxation,
    )

    return output.prediction, output


def _forecast_error(prediction, target, time_start):
    if target is None or prediction.shape != target.shape:
        raise ValueError("Training and evaluation require matching targets")

    prediction = select_forecast(prediction, time_start)
    target = select_forecast(target, time_start)

    return prediction - target


@torch.no_grad()
def validation_mse(
        system,
        data,
        loader,
        *,
        mode,
        rounds,
        time_start,
):
    previous_mode = system.training
    system.eval()

    total = 0.0
    count = 0

    try:
        for batch in loader:
            prepared = data.prepare(batch)

            prediction, _ = _forward(
                system,
                prepared.inputs,
                mode,
                rounds,
                relaxation=1.0,
            )

            error = _forecast_error(
                prediction,
                prepared.targets,
                time_start,
            )

            value = error.double().square().sum().item()

            if not math.isfinite(value):
                raise FloatingPointError("Non-finite validation error")

            total += value
            count += error.numel()

    finally:
        system.train(previous_mode)

    if count == 0:
        raise ValueError("Validation loader is empty")

    return total / count


def fit_system(
        system,
        data,
        train_loader,
        val_loader,
        *,
        mode,
        epochs,
        rounds=1,
        time_start=0,
        learning_rate=1e-3,
        weight_decay=0.0,
        gradient_clip=1.0,
):
    if mode not in {"learned", "local", "global"}:
        raise ValueError("Only learned, local and global modes can be trained")

    if type(epochs) is not int or epochs < 0:
        raise ValueError("epochs must be a non-negative integer")

    if type(rounds) is not int or rounds < 0:
        raise ValueError("rounds must be a non-negative integer")

    if mode != "global" and rounds < 1:
        raise ValueError("Correction training requires at least one round")

    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")

    if not math.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("weight_decay must be finite and non-negative")

    if gradient_clip is not None and (not math.isfinite(gradient_clip) or gradient_clip <= 0):
        raise ValueError("gradient_clip must be positive or None")

    trainable_module = system.operator if mode == "global" else system
    parameters = [
        parameter
        for parameter in trainable_module.parameters()
        if parameter.requires_grad
    ]

    if not parameters:
        raise ValueError("The system has no trainable parameters")

    device = parameters[0].device

    optimizer = torch.optim.AdamW(
        parameters,
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    best_loss = validation_mse(
        system,
        data,
        val_loader,
        mode=mode,
        rounds=rounds,
        time_start=time_start,
    )

    initial_loss = best_loss
    best_epoch = 0
    best_state = _snapshot(system)

    history = [{
        "epoch": 0,
        "train_mse": None,
        "validation_mse": best_loss,
        "train_seconds": 0.0,
    }]

    mode_label = {
        "local": "without_messages",
        "learned": "with_messages",
        "global": "full_field",
    }[mode]

    print(
        f"[{mode_label}] initial_val_loss={initial_loss:.6f}",
        flush=True,
    )

    for epoch in range(1, epochs + 1):
        system.train()

        total = 0.0
        count = 0

        _synchronize(device)
        started = time.perf_counter()

        for batch in train_loader:
            prepared = data.prepare(batch)
            optimizer.zero_grad(set_to_none=True)

            prediction, _ = _forward(
                system,
                prepared.inputs,
                mode,
                rounds,
                relaxation=1.0,
            )

            error = _forecast_error(
                prediction,
                prepared.targets,
                time_start,
            )

            loss = error.square().mean()

            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("Non-finite training loss")

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                parameters,
                gradient_clip
                if gradient_clip is not None
                else math.inf,
                error_if_nonfinite=True,
            )

            optimizer.step()

            total += error.detach().double().square().sum().item()
            count += error.numel()

            del prediction, error, loss, prepared

        _synchronize(device)
        train_seconds = time.perf_counter() - started

        if count == 0:
            raise ValueError("Training loader is empty")

        val_loss = validation_mse(
            system,
            data,
            val_loader,
            mode=mode,
            rounds=rounds,
            time_start=time_start,
        )

        history.append({
            "epoch": epoch,
            "train_mse": total / count,
            "validation_mse": val_loss,
            "train_seconds": train_seconds,
        })

        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            best_state = _snapshot(system)

        print(
            f"[{mode_label}] epoch={epoch}/{epochs} "
            f"train_loss={total / count:.6f} "
            f"val_loss={val_loss:.6f} "
            f"best_epoch={best_epoch} "
            f"train_seconds={train_seconds:.2f}",
            flush=True,
        )

    system.load_state_dict(best_state)
    system.zero_grad(set_to_none=True)
    system.eval()

    return {
        "initial_validation_mse": initial_loss,
        "best_validation_mse": best_loss,
        "best_epoch": best_epoch,
        "history": history,
        "state_dict": best_state,
    }


@torch.no_grad()
def evaluate_system(
        system,
        data,
        loader,
        *,
        mode,
        rounds=1,
        time_start=0,
        interface_width=1,
        relaxation=1.0,
        warmup_steps=1,
):
    if mode not in SpatialAgentSystem.MODES | {"global"}:
        raise ValueError(f"Unknown evaluation mode: {mode}")

    if type(warmup_steps) is not int or warmup_steps < 0:
        raise ValueError("warmup_steps must be a non-negative integer")

    previous_mode = system.training
    system.eval()

    metrics = None
    example = None
    forward_seconds = 0.0
    messages = 0
    payload_bytes = 0
    batches = 0

    device = next(system.parameters()).device

    _synchronize(device)
    started = time.perf_counter()

    try:
        for batch in loader:
            prepared = data.prepare(batch)

            if (prepared.targets is None or prepared.physical_targets is None):
                raise ValueError("Evaluation requires target fields")

            layout = system.partitioner.build_layout(*prepared.inputs.shape[-2:])

            if metrics is None:
                metrics = SpatialMetrics(
                    layout,
                    time_start=time_start,
                    interface_width=interface_width,
                )

                for _ in range(warmup_steps):
                    _forward(
                        system,
                        prepared.inputs,
                        mode,
                        rounds,
                        relaxation,
                    )

                _synchronize(device)

            elif layout != metrics.layout:
                raise ValueError("Evaluation requires a fixed spatial layout")

            _synchronize(device)
            forward_started = time.perf_counter()

            prediction, output = _forward(
                system,
                prepared.inputs,
                mode,
                rounds,
                relaxation,
            )

            _synchronize(device)

            forward_seconds += (
                    time.perf_counter() - forward_started
            )

            physical = data.decode(prediction)

            local = (
                tuple(
                    data.decode(prediction)
                    for prediction in output.local_predictions
                )
                if output is not None
                else None
            )

            metrics.update(
                physical,
                prepared.physical_targets,
                normalized_prediction=prediction,
                normalized_target=prepared.targets,
                local_predictions=local,
            )

            if output is not None:
                messages += sum(
                    row.message_count
                    for row in output.rounds
                )

                payload_bytes += sum(
                    row.payload_bytes
                    for row in output.rounds
                )

            if example is None:
                example = {
                    "input": (
                        batch["x"][:1].detach().cpu().clone()
                    ),
                    "target": (
                        prepared.physical_targets[:1]
                        .detach().cpu().clone()
                    ),
                    "prediction": (
                        physical[:1].detach().cpu().clone()
                    ),
                }

                for key in (
                        "sample_index",
                        "source_index",
                        "window_start",
                ):
                    if key in batch:
                        example[key] = int(batch[key][0])

            batches += 1

            del prediction, output, physical, local, prepared

        _synchronize(device)
        elapsed = time.perf_counter() - started

    finally:
        system.train(previous_mode)

    if metrics is None:
        raise ValueError("Evaluation loader is empty")

    result = metrics.compute()

    result.update({
        "mode": mode,
        "rounds": (
            0
            if mode in {"global", "independent"}
            else rounds
        ),
        "batches": batches,
        "forward_seconds": forward_seconds,
        "forward_seconds_per_sample": (
                forward_seconds / result["samples"]
        ),
        "evaluation_seconds": elapsed,
        "warmup_steps": warmup_steps,
        "logical_messages": messages,
        "logical_payload_bytes": payload_bytes,
        "logical_payload_bytes_per_sample": (
                payload_bytes / result["samples"]
        ),
    })

    return {
        "metrics": result,
        "example": example,
    }


def run_comparison(
    data,
    *,
    system_options,
    loader_options,
    training_options,
    device="cpu",
    seed=42,
    rounds=1,
    time_start=0,
    interface_width=1,
    relaxation=1.0,
    variants=None,
    initialization=None,
):
    baseline_modes = {
        "global_pretrained": "global",
        "independent_pretrained": "independent",
        "consensus_pretrained": "consensus",
    }
    training_modes = {
        "global_finetune": "global",
        "local_correction": "local",
        "learned_communication": "learned",
    }
    ablation = "learned_messages_disabled"
    default_variants = [
        *baseline_modes,
        "local_correction",
        "learned_communication",
        ablation,
    ]
    selected = default_variants if variants is None else variants
    allowed = set(baseline_modes) | set(training_modes) | {ablation}

    if (
        not isinstance(selected, list)
        or not selected
        or any(not isinstance(name, str) for name in selected)
    ):
        raise ValueError("variants must be a non-empty list of names")
    if len(set(selected)) != len(selected) or set(selected) - allowed:
        raise ValueError(f"Use unique variant names from {sorted(allowed)}")
    selected = list(selected)

    if ablation in selected and "learned_communication" not in selected:
        raise ValueError(
            "learned_messages_disabled requires learned_communication "
            "in the same run; use saved-run evaluation for existing weights"
        )
    if type(rounds) is not int or rounds < 0:
        raise ValueError("rounds must be a non-negative integer")
    if rounds == 0 and set(selected) & {"local_correction", "learned_communication"}:
        raise ValueError("Correction training requires at least one round")
    if type(time_start) is not int or time_start < 0:
        raise ValueError("time_start must be a non-negative integer")
    if not 0.0 <= relaxation <= 1.0:
        raise ValueError("relaxation must be between 0 and 1")

    system_options = copy.deepcopy(system_options)
    loader_options = copy.deepcopy(loader_options)
    training_options = copy.deepcopy(training_options)

    for reserved in ("operator", "in_channels", "out_channels"):
        if reserved in system_options:
            raise ValueError(f"{reserved} is supplied by the data agent")
    for reserved in ("mode", "rounds", "time_start"):
        if reserved in training_options:
            raise ValueError(f"Pass {reserved} through run_comparison")
    if "seed" in loader_options:
        raise ValueError("Loader seed is supplied by run_comparison")
    if set(selected) & set(training_modes) and "epochs" not in training_options:
        raise ValueError("training_options must specify epochs")
    if "global_finetune" in selected and system_options.get("train_operator") is not True:
        raise ValueError("global_finetune requires train_operator: true")

    device = torch.device(device)
    data.to(device)
    seed_experiment(seed)

    def make_system():
        return SpatialAgentSystem(
            data.load_operator(device),
            data.in_channels,
            data.out_channels,
            **system_options,
        ).to(device)

    def make_loaders():
        return data.make_loaders(seed=seed, **loader_options)

    initial_state = None
    initialization_info = None

    if initialization is not None:
        from pathlib import Path
        from muno.agents.spatial_agents.spatial_inference import load_spatial_run

        if not isinstance(initialization, dict):
            raise TypeError("initialization must be a mapping")
        if (
            "run_dir" not in initialization
            or set(initialization) - {"run_dir", "variant", "data_overrides"}
        ):
            raise ValueError(
                "initialization accepts run_dir, variant and data_overrides"
            )
        if set(selected) & set(baseline_modes):
            raise ValueError(
                "Pretrained baselines must start from the original operator; "
                "run them separately from agent-checkpoint initialization"
            )

        with load_spatial_run(
            device="cpu",
            **initialization,
        ) as restored:
            for key in (
                "task_name",
                "task_index",
                "task_config",
                "source_length",
                "full_dataset_lengths",
                "trajectory_indices",
                "normalization_eps",
            ):
                if data.manifest[key] != restored.data.manifest[key]:
                    raise ValueError(f"Initialization data mismatch: {key}")

            current_run = Path(data.manifest["checkpoint_run"]).resolve()
            previous_run = Path(
                restored.data.manifest["checkpoint_run"]
            ).resolve()
            if current_run != previous_run:
                raise ValueError(
                    "Initialization must use the same original MUNO run; "
                    "use data_overrides.run_dir when relocating it"
                )

            defaults = {
                "grid": (2, 2),
                "halo": 4,
                "hidden_channels": 16,
                "correction_scale": 1.0,
            }
            for key in (*defaults, "periodic"):
                current = system_options.get(key, defaults.get(key))
                previous = restored.settings["system"].get(key, defaults.get(key))
                if key in {"grid", "periodic"}:
                    current = tuple(current) if current is not None else None
                    previous = tuple(previous) if previous is not None else None
                if current != previous:
                    raise ValueError(f"Initialization system mismatch: {key}")

            initial_state = _snapshot(restored.system)
            initialization_info = {
                **copy.deepcopy(initialization),
                "run_dir": str(restored.run_dir),
                "variant": restored.variant,
                "optimizer": "new",
            }

    # Every trained variant starts from the same weights and data order.
    seed_experiment(seed)
    system = make_system()
    if initial_state is None:
        initial_state = _snapshot(system)
    else:
        system.load_state_dict(initial_state, strict=True)

    loaders = make_loaders()
    manifest = copy.deepcopy(data.manifest)
    results = {}
    examples = {}
    training = {}
    checkpoints = {}

    def evaluate(name, current_system, loader, mode):
        evaluated = evaluate_system(
            current_system,
            data,
            loader,
            mode=mode,
            rounds=rounds,
            time_start=time_start,
            interface_width=interface_width,
            relaxation=relaxation,
        )
        results[name] = evaluated["metrics"]
        examples[name] = evaluated["example"]

    for name, mode in baseline_modes.items():
        if name in selected:
            evaluate(name, system, loaders["test"], mode)

    del system, loaders

    for name, mode in training_modes.items():
        if name not in selected:
            continue

        seed_experiment(seed)
        system = make_system()
        system.load_state_dict(initial_state, strict=True)
        loaders = make_loaders()

        if data.manifest["demo_selection"] != manifest["demo_selection"]:
            raise RuntimeError("Experimental variants received different samples")

        seed_experiment(seed)
        fitted = fit_system(
            system,
            data,
            loaders["train"],
            loaders["val"],
            mode=mode,
            rounds=rounds,
            time_start=time_start,
            **training_options,
        )
        checkpoints[name] = fitted.pop("state_dict")
        fitted["initialization"] = copy.deepcopy(initialization_info)
        training[name] = fitted

        evaluate(name, system, loaders["test"], mode)
        if name == "learned_communication" and ablation in selected:
            evaluate(ablation, system, loaders["test"], "local")

        del system, loaders

    return {
        "settings": {
            "seed": seed,
            "device": str(device),
            "rounds": rounds,
            "time_start": time_start,
            "interface_width": interface_width,
            "relaxation": relaxation,
            "system": system_options,
            "loaders": loader_options,
            "training": training_options,
            "variants": selected,
            "initialization": initialization_info,
        },
        "data_manifest": manifest,
        "results": {name: results[name] for name in selected},
        "training": training,
        "checkpoints": checkpoints,
        "examples": {name: examples[name] for name in selected},
    }
