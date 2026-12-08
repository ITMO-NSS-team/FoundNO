import math
import time

import torch

from muno.agents.spatial_agents.spatial_experiment import (
    _snapshot,
    _synchronize,
    seed_experiment,
)
from muno.agents.temporal_agents.temporal_metrics import TemporalMetrics


def _move(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {key: _move(item, device) for key, item in value.items()}
    return value


def _prepare_batch(system, batch):
    device = next(system.parameters()).device
    inputs = _move(batch["inputs"], device)
    target = batch["targets"].to(device=device, dtype=torch.float32)
    if target.ndim != 5 or target.shape[2] < 2:
        raise ValueError("Expected targets [B, C, T>=2, H, W]")
    return inputs, target


def _normalized_error(system, prediction, target):
    if prediction.shape != target.shape:
        raise ValueError("Prediction and target shapes differ")

    predicted = system.operator.normalize_states(prediction)
    expected = system.operator.normalize_states(target)
    difference = predicted[:, :, 1:].float() - expected[:, :, 1:].float()
    if not torch.isfinite(difference).all():
        raise FloatingPointError("Nonfinite forecast error")

    return predicted, expected, difference


def temporal_training_loss(
    system,
    batch,
    *,
    phase="rollout",
    mode="overlap_messages",
    rounds=1,
    apply_correction=True,
    detach_every=None,
    overlap_weight=0.0,
    core=None,
):
    if phase not in ("blocks", "rollout"):
        raise ValueError("phase must be blocks or rollout")
    if not math.isfinite(overlap_weight) or overlap_weight < 0:
        raise ValueError("overlap_weight must be nonnegative and finite")
    if phase == "blocks" and overlap_weight != 0:
        raise ValueError("Independent block training has no inter-agent overlap loss")

    inputs, target = _prepare_batch(system, batch)
    if phase == "blocks" and target.shape[2] != system.operator.block_steps + 1:
        raise ValueError("Block training requires exactly block_steps + 1 states")

    output = system(
        **inputs,
        mode=mode,
        rounds=rounds,
        apply_correction=apply_correction,
        detach_every=detach_every if phase == "rollout" else None,
        core=core,
    )
    _, _, difference = _normalized_error(system, output.prediction, target)
    data_loss = difference.square().mean()
    loss = data_loss + overlap_weight * output.overlap_mse
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite training loss")

    statistics = {
        "squared_error": difference.detach().square().sum(
            dtype=torch.float64
        ).item(),
        "element_count": difference.numel(),
        "overlap_squared_error": output.overlap_squared_error.detach().item(),
        "overlap_element_count": output.overlap_element_count,
    }
    return loss, statistics


def _check_eval_loader(loader):
    if getattr(loader, "drop_last", False):
        raise ValueError("Evaluation must not drop the last batch")
    if not isinstance(loader.sampler, torch.utils.data.SequentialSampler):
        raise ValueError("Use a sequential evaluation loader without oversampling")


def _restore_modes(system, core, system_mode, core_mode):
    system.train(system_mode)
    if core is not None:
        core.train(core_mode)


@torch.no_grad()
def validate_temporal_system(
    system,
    loader,
    *,
    mode="overlap_messages",
    rounds=1,
    apply_correction=True,
    core=None,
):
    _check_eval_loader(loader)
    system_mode = system.training
    core_mode = None if core is None else core.training
    total = overlap_total = 0.0
    count = overlap_count = 0

    system.eval()
    if core is not None:
        core.eval()

    try:
        for batch in loader:
            inputs, target = _prepare_batch(system, batch)
            output = system(
                **inputs,
                mode=mode,
                rounds=rounds,
                apply_correction=apply_correction,
                core=core,
            )
            predicted, expected, difference = _normalized_error(
                system, output.prediction, target
            )
            total += difference.square().sum(dtype=torch.float64).item()
            count += difference.numel()
            overlap_total += output.overlap_squared_error.item()
            overlap_count += output.overlap_element_count
            del output, predicted, expected, difference, inputs, target

        if count == 0:
            raise ValueError("Empty validation loader")
        if not math.isfinite(total) or not math.isfinite(overlap_total):
            raise FloatingPointError("Nonfinite validation result")

        return {
            "data_loss": total / count,
            "overlap_loss": (
                overlap_total / overlap_count if overlap_count else None
            ),
        }
    finally:
        _restore_modes(system, core, system_mode, core_mode)


def fit_temporal_system(
    system,
    train_loader,
    val_loader,
    *,
    epochs,
    phase="rollout",
    mode="overlap_messages",
    rounds=1,
    apply_correction=True,
    detach_every=None,
    overlap_weight=0.0,
    learning_rate=1e-3,
    weight_decay=0.0,
    gradient_clip=1.0,
    seed=42,
    core=None,
):
    if type(epochs) is not int or epochs < 0:
        raise ValueError("epochs must be a nonnegative integer")
    if phase not in ("blocks", "rollout"):
        raise ValueError("phase must be blocks or rollout")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be positive and finite")
    if not math.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("weight_decay must be nonnegative and finite")
    if not math.isfinite(overlap_weight) or overlap_weight < 0:
        raise ValueError("overlap_weight must be nonnegative and finite")
    if phase == "blocks" and overlap_weight != 0:
        raise ValueError("Block training requires overlap_weight=0")
    if overlap_weight > 0 and system.partitioner.overlap_steps == 0:
        raise ValueError("Overlap loss requires overlap_steps > 0")
    if gradient_clip is not None and (
        not math.isfinite(gradient_clip) or gradient_clip <= 0
    ):
        raise ValueError("gradient_clip must be positive and finite or None")

    device = next(system.parameters()).device
    seed_experiment(seed)
    if core is not None:
        core.requires_grad_(system.operator.train_operator)

    modules = [system.operator]
    if apply_correction:
        modules.append(system.corrector)
    if core is not None:
        modules.append(core)

    parameters = list({
        id(parameter): parameter
        for module in modules
        for parameter in module.parameters()
        if parameter.requires_grad
    }.values())

    if epochs > 0 and not parameters:
        raise ValueError("No trainable parameters for the selected experiment")

    optimizer = (
        torch.optim.AdamW(
            parameters, lr=learning_rate, weight_decay=weight_decay
        )
        if epochs > 0 else None
    )

    def validate():
        return validate_temporal_system(
            system,
            val_loader,
            mode=mode,
            rounds=rounds,
            apply_correction=apply_correction,
            core=core,
        )

    def snapshot():
        return {
            "system": _snapshot(system),
            "core": None if core is None else _snapshot(core),
        }

    initial = validate()
    best_loss = initial["data_loss"]
    best_epoch = 0
    best_state = snapshot()
    history = []

    label = f"temporal:{phase}:{mode}"
    print(f"[{label}] initial_val_loss={best_loss:.6f}", flush=True)

    for epoch in range(1, epochs + 1):
        system.train()
        if core is not None:
            core.train(system.operator.train_operator)

        sampler = getattr(train_loader, "sampler", None)
        if hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch - 1)

        total = overlap_total = 0.0
        count = overlap_count = 0
        _synchronize(device)
        started = time.perf_counter()

        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss, statistics = temporal_training_loss(
                system,
                batch,
                phase=phase,
                mode=mode,
                rounds=rounds,
                apply_correction=apply_correction,
                detach_every=detach_every,
                overlap_weight=overlap_weight,
                core=core,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                parameters,
                gradient_clip if gradient_clip is not None else float("inf"),
                error_if_nonfinite=True,
            )
            optimizer.step()

            total += statistics["squared_error"]
            count += statistics["element_count"]
            overlap_total += statistics["overlap_squared_error"]
            overlap_count += statistics["overlap_element_count"]
            del loss

        _synchronize(device)
        train_seconds = time.perf_counter() - started
        if count == 0:
            raise ValueError("Empty training loader")

        validation = validate()
        if validation["data_loss"] < best_loss:
            best_loss = validation["data_loss"]
            best_epoch = epoch
            best_state = snapshot()

        train_data_loss = total / count
        train_overlap_loss = (
            overlap_total / overlap_count if overlap_count else 0.0
        )
        train_loss = train_data_loss + overlap_weight * train_overlap_loss

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_data_loss": train_data_loss,
            "train_overlap_loss": (
                train_overlap_loss if overlap_count else None
            ),
            "val_loss": validation["data_loss"],
            "val_overlap_loss": validation["overlap_loss"],
            "train_seconds": train_seconds,
        })
        print(
            f"[{label}] epoch={epoch}/{epochs} "
            f"train_loss={train_loss:.6f} "
            f"val_loss={validation['data_loss']:.6f} "
            f"best_epoch={best_epoch} train_seconds={train_seconds:.2f}",
            flush=True,
        )

    system.load_state_dict(best_state["system"], strict=True)
    system.zero_grad(set_to_none=True)
    system.eval()

    if core is not None:
        core.load_state_dict(best_state["core"], strict=True)
        core.zero_grad(set_to_none=True)
        core.eval()

    return {
        "phase": phase,
        "initial_val_loss": initial["data_loss"],
        "best_val_loss": best_loss,
        "best_epoch": best_epoch,
        "history": history,
        "state_dict": best_state,
    }


@torch.no_grad()
def evaluate_temporal_system(
    system,
    loader,
    *,
    mode="overlap_messages",
    rounds=1,
    apply_correction=True,
    metrics_options=None,
    core=None,
):
    _check_eval_loader(loader)
    metrics = TemporalMetrics(**(metrics_options or {}))
    device = next(system.parameters()).device
    system_mode = system.training
    core_mode = None if core is None else core.training

    seconds = 0.0
    operator_calls = correction_calls = message_count = message_bytes = 0
    example = None

    system.eval()
    if core is not None:
        core.eval()

    try:
        for batch in loader:
            inputs, target = _prepare_batch(system, batch)

            _synchronize(device)
            started = time.perf_counter()
            output = system(
                **inputs,
                mode=mode,
                rounds=rounds,
                apply_correction=apply_correction,
                core=core,
            )
            _synchronize(device)
            seconds += time.perf_counter() - started

            predicted, expected, difference = _normalized_error(
                system, output.prediction, target
            )
            metrics.update(
                output.prediction,
                target,
                output.times,
                normalized_prediction=predicted,
                normalized_target=expected,
            )
            metrics.update_overlap(
                output.overlap_squared_error,
                output.overlap_element_count,
            )

            operator_calls += output.operator_calls
            correction_calls += output.correction_calls
            message_count += output.message_count
            message_bytes += output.message_bytes

            if example is None:
                example = {
                    "initial_state": (
                        inputs["initial_state"][0].detach().cpu().clone()
                    ),
                    "times": output.times[0].detach().cpu().clone(),
                    "target": target[0].detach().cpu().clone(),
                    "prediction": output.prediction[0].detach().cpu().clone(),
                }
                for key in ("source_index", "start_index"):
                    if key in batch:
                        example[key] = int(batch[key][0])

            del output, predicted, expected, difference, inputs, target

        result = metrics.compute()
        return {
            "metrics": result,
            "execution": {
                "forward_seconds": seconds,
                "samples_per_forward_second": (
                    result["sample_count"] / seconds if seconds > 0 else None
                ),
                "operator_batch_calls": operator_calls,
                "correction_batch_calls": correction_calls,
                "message_count": message_count,
                "logical_message_bytes": message_bytes,
            },
            "example": example,
        }
    finally:
        _restore_modes(system, core, system_mode, core_mode)
