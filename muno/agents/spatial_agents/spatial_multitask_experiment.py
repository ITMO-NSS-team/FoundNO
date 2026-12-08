import math
import time
from collections.abc import Mapping

import torch
from torch import nn

from muno.agents.spatial_agents.spatial_experiment import (
    _forecast_error,
    _snapshot,
    _synchronize,
    evaluate_system,
    seed_experiment,
    validation_mse,
)


class _TaskView(nn.Module):
    """Expose one task to evaluation functions without copying weights."""

    def __init__(self, system, task_name):
        super().__init__()
        self.system = system
        self.task_name = task_name
        self.train(system.training)

    @property
    def partitioner(self):
        return self.system.task_system(self.task_name).partitioner

    def operator(self, x):
        return self.system(self.task_name, x, mode="global")[0]

    def forward(self, x, **options):
        return self.system(self.task_name, x, **options)[1]


def normalized_task_weights(task_names, task_weights=None):
    if task_weights is None:
        task_weights = {name: 1.0 for name in task_names}
    if not isinstance(task_weights, Mapping) or set(task_weights) != set(task_names):
        raise ValueError("Provide exactly one weight per selected task")
    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
        for value in task_weights.values()
    ):
        raise ValueError("Task weights must be finite and positive")
    total = sum(task_weights.values())
    if not math.isfinite(total):
        raise ValueError("Sum of task weights must be finite")
    return {name: task_weights[name] / total for name in task_names}


def validation_multitask(
    system, data, *, mode, rounds=1, time_start=0, task_weights=None
):
    weights = normalized_task_weights(data.task_names, task_weights)
    losses = {}
    for name in data.task_names:
        losses[name] = validation_mse(
            _TaskView(system, name),
            data.agents[name],
            data.evaluation_loader(name, "val"),
            mode=mode,
            rounds=rounds,
            time_start=time_start,
        )
    return {
        "normalized_mse": sum(weights[name] * losses[name] for name in losses),
        "per_task": losses,
        "task_weights": weights,
    }


def evaluate_multitask(
    system,
    data,
    *,
    mode,
    split="test",
    rounds=1,
    time_start=0,
    interface_width=1,
    relaxation=1.0,
    task_weights=None,
    warmup_steps=1,
):
    if split not in {"val", "test"}:
        raise ValueError("Evaluation split must be val or test")
    if set(data.task_names) - set(system.task_names):
        raise ValueError("Data contains tasks absent from the model")
    weights = normalized_task_weights(data.task_names, task_weights)
    results = {}
    examples = {}

    for name in data.task_names:
        evaluated = evaluate_system(
            _TaskView(system, name),
            data.agents[name],
            data.evaluation_loader(name, split),
            mode=mode,
            rounds=rounds,
            time_start=time_start,
            interface_width=interface_width,
            relaxation=relaxation,
            warmup_steps=warmup_steps,
        )
        results[name] = evaluated["metrics"]
        examples[name] = evaluated["example"]

    return {
        "split": split,
        "task_weights": weights,
        "aggregate": {
            "normalized_mse": sum(
                weights[name] * results[name]["normalized_mse"]
                for name in data.task_names
            ),
        },
        "results": results,
        "examples": examples,
    }


def fit_multitask(
    system,
    data,
    *,
    mode,
    epochs,
    rounds=1,
    time_start=0,
    learning_rate=1e-3,
    weight_decay=0.0,
    gradient_clip=1.0,
    task_weights=None,
):
    if set(system.task_names) != set(data.task_names):
        raise ValueError("Training data and model must contain the same tasks")
    if mode not in {"global", "local", "learned"}:
        raise ValueError("Training mode must be global, local or learned")
    if type(epochs) is not int or epochs < 0:
        raise ValueError("epochs must be a non-negative integer")
    if type(rounds) is not int or rounds < 0:
        raise ValueError("rounds must be a non-negative integer")
    if mode != "global" and rounds < 1:
        raise ValueError("Correction training requires at least one round")
    if type(time_start) is not int or time_start < 0:
        raise ValueError("time_start must be a non-negative integer")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    if not math.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("weight_decay must be finite and non-negative")
    if gradient_clip is not None and (
        not math.isfinite(gradient_clip) or gradient_clip <= 0
    ):
        raise ValueError("gradient_clip must be positive or None")

    weights = normalized_task_weights(data.task_names, task_weights)
    parameters = system.trainable_parameters(mode)
    device = next(system.parameters()).device
    data.to(device)
    seed_experiment(data.seed)
    optimizer = torch.optim.AdamW(
        parameters, lr=learning_rate, weight_decay=weight_decay
    )

    def validate():
        return validation_multitask(
            system,
            data,
            mode=mode,
            rounds=rounds,
            time_start=time_start,
            task_weights=weights,
        )

    initial = validate()
    best_loss = initial["normalized_mse"]
    best_epoch = 0
    best_state = _snapshot(system)
    history = [{
        "epoch": 0,
        "train_mse": None,
        "validation_mse": best_loss,
        "train_by_task": None,
        "validation_by_task": initial["per_task"],
        "train_seconds": 0.0,
    }]
    label = {
        "global": "full_field",
        "local": "without_messages",
        "learned": "with_messages",
    }[mode]
    print(f"[{label}] initial_val_loss={best_loss:.6f}", flush=True)

    for epoch in range(1, epochs + 1):
        system.train()
        totals = {name: 0.0 for name in data.task_names}
        counts = {name: 0 for name in data.task_names}
        _synchronize(device)
        started = time.perf_counter()

        for request in data.iter_train_requests(epoch - 1):
            optimizer.zero_grad(set_to_none=True)
            for name in data.task_names:
                batch = data.fetch_train_batch(name, request[name])
                prepared = data.prepare(name, batch)
                prediction, details = system(
                    name, prepared.inputs, mode=mode, rounds=rounds
                )
                error = _forecast_error(
                    prediction, prepared.targets, time_start
                )
                loss = error.square().mean()
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError(f"{name}: non-finite training loss")

                (weights[name] * loss).backward()
                totals[name] += error.detach().double().square().sum().item()
                counts[name] += error.numel()
                del batch, prepared, prediction, details, error, loss

            torch.nn.utils.clip_grad_norm_(
                parameters,
                gradient_clip if gradient_clip is not None else math.inf,
                error_if_nonfinite=True,
            )
            optimizer.step()

        _synchronize(device)
        train_seconds = time.perf_counter() - started
        if any(count == 0 for count in counts.values()):
            raise ValueError("Training epoch contains an empty task")

        train_losses = {
            name: totals[name] / counts[name] for name in data.task_names
        }
        train_loss = sum(
            weights[name] * train_losses[name] for name in data.task_names
        )
        validation = validate()
        val_loss = validation["normalized_mse"]
        history.append({
            "epoch": epoch,
            "train_mse": train_loss,
            "validation_mse": val_loss,
            "train_by_task": train_losses,
            "validation_by_task": validation["per_task"],
            "train_seconds": train_seconds,
        })

        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            best_state = _snapshot(system)

        print(
            f"[{label}] epoch={epoch}/{epochs} "
            f"train_loss={train_loss:.6f} val_loss={val_loss:.6f} "
            f"best_epoch={best_epoch} train_seconds={train_seconds:.2f}",
            flush=True,
        )
        for name in data.task_names:
            print(
                f"  {name}: train_loss={train_losses[name]:.6f} "
                f"val_loss={validation['per_task'][name]:.6f}",
                flush=True,
            )

    system.load_state_dict(best_state, strict=True)
    system.zero_grad(set_to_none=True)
    system.eval()
    return {
        "initial_validation_mse": initial["normalized_mse"],
        "best_validation_mse": best_loss,
        "best_epoch": best_epoch,
        "task_weights": weights,
        "history": history,
        "state_dict": best_state,
    }
