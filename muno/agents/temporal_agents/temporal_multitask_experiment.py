import math
import time
from collections.abc import Mapping

import torch
from torch.utils.data import BatchSampler, default_collate

from muno.data.benchmarks.sampler import MultiPhysicsSampler
from muno.agents.spatial_agents.spatial_experiment import (
    _snapshot,
    _synchronize,
    seed_experiment,
)
from muno.agents.spatial_agents.spatial_multitask_experiment import (
    normalized_task_weights,
)
from muno.agents.temporal_agents.temporal_experiment import (
    temporal_training_loss,
    validate_temporal_system,
    evaluate_temporal_system,
)


def _check_tasks(model, values, name):
    if not isinstance(values, Mapping) or set(values) != set(model.task_names):
        raise ValueError(f"{name} must contain exactly the model task names")


class TemporalTrainingBatches:
    def __init__(
        self,
        task_names,
        datasets,
        *,
        batch_size=1,
        seed=42,
        sampling="without_replacement",
    ):
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")

        self.task_names = tuple(task_names)
        if (
            not isinstance(datasets, Mapping)
            or set(datasets) != set(self.task_names)
        ):
            raise ValueError("Provide a training dataset for each task")

        self.datasets = dict(datasets)
        self.task_indices = {
            name: index for index, name in enumerate(self.task_names)
        }
        self.batch_size = batch_size
        self.lengths = {
            name: len(self.datasets[name]) for name in self.task_names
        }
        self.sampler = MultiPhysicsSampler(
            list(self.lengths.values()),
            mode="train",
            seed=seed,
            sampling=sampling,
            task_ids=self.task_names,
        )

    def __len__(self):
        return (len(self.sampler) + self.batch_size - 1) // self.batch_size

    def requests(self, epoch):
        self.sampler.set_epoch(epoch)
        return iter(
            BatchSampler(self.sampler, self.batch_size, drop_last=False)
        )

    def fetch(self, task_name, requests):
        task_index = self.task_indices[task_name]
        dataset = self.datasets[task_name]
        return default_collate([
            dataset[request[task_index]] for request in requests
        ])


@torch.no_grad()
def validate_temporal_multitask(
    model,
    loaders,
    *,
    task_weights=None,
    mode="overlap_messages",
    rounds=1,
    apply_correction=True,
):
    _check_tasks(model, loaders, "Validation loaders")
    weights = normalized_task_weights(model.task_names, task_weights)

    per_task = {
        name: validate_temporal_system(
            model.task_system(name),
            loaders[name],
            mode=mode,
            rounds=rounds,
            apply_correction=apply_correction,
            core=model.core,
        )
        for name in model.task_names
    }

    return {
        "data_loss": sum(
            weights[name] * per_task[name]["data_loss"]
            for name in weights
        ),
        "per_task": per_task,
        "task_weights": weights,
    }


def fit_temporal_multitask(
    model,
    train_datasets,
    val_loaders,
    *,
    epochs,
    batch_size=1,
    sampling="without_replacement",
    task_weights=None,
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
):
    _check_tasks(model, train_datasets, "Training datasets")
    _check_tasks(model, val_loaders, "Validation loaders")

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
    if gradient_clip is not None and (
        not math.isfinite(gradient_clip) or gradient_clip <= 0
    ):
        raise ValueError("gradient_clip must be positive and finite or None")
    if overlap_weight > 0 and any(
        model.task_system(name).partitioner.overlap_steps == 0
        for name in model.task_names
    ):
        raise ValueError(
            "Overlap loss requires overlap_steps > 0 for every task"
        )

    seed_experiment(seed)
    device = next(model.parameters()).device
    weights = normalized_task_weights(model.task_names, task_weights)
    batches = TemporalTrainingBatches(
        model.task_names,
        train_datasets,
        batch_size=batch_size,
        seed=seed,
        sampling=sampling,
    )

    parameters = (
        model.trainable_parameters(apply_correction=apply_correction)
        if epochs > 0 else []
    )
    optimizer = (
        torch.optim.AdamW(
            parameters, lr=learning_rate, weight_decay=weight_decay
        )
        if epochs > 0 else None
    )

    def validate():
        return validate_temporal_multitask(
            model,
            val_loaders,
            task_weights=weights,
            mode=mode,
            rounds=rounds,
            apply_correction=apply_correction,
        )

    initial = validate()
    best_loss = initial["data_loss"]
    best_epoch = 0
    best_state = _snapshot(model)
    history = []

    label = f"temporal_multi:{phase}:{mode}"
    print(f"[{label}] initial_val_loss={best_loss:.6f}", flush=True)

    for epoch in range(1, epochs + 1):
        model.train()
        totals = {
            name: {
                "squared_error": 0.0,
                "element_count": 0,
                "overlap_squared_error": 0.0,
                "overlap_element_count": 0,
            }
            for name in model.task_names
        }

        _synchronize(device)
        started = time.perf_counter()

        for requests in batches.requests(epoch - 1):
            optimizer.zero_grad(set_to_none=True)

            for name in model.task_names:
                batch = batches.fetch(name, requests)
                loss, statistics = temporal_training_loss(
                    model.task_system(name),
                    batch,
                    phase=phase,
                    mode=mode,
                    rounds=rounds,
                    apply_correction=apply_correction,
                    detach_every=detach_every,
                    overlap_weight=overlap_weight,
                    core=model.core,
                )
                (weights[name] * loss).backward()

                for key, value in statistics.items():
                    totals[name][key] += value

                del batch, loss

            torch.nn.utils.clip_grad_norm_(
                parameters,
                gradient_clip if gradient_clip is not None else float("inf"),
                error_if_nonfinite=True,
            )
            optimizer.step()

        _synchronize(device)
        train_seconds = time.perf_counter() - started
        train_by_task = {}

        for name, statistics in totals.items():
            count = statistics["element_count"]
            if count == 0:
                raise ValueError(f"Empty training epoch for {name}")

            data_loss = statistics["squared_error"] / count
            overlap_count = statistics["overlap_element_count"]
            overlap_loss = (
                statistics["overlap_squared_error"] / overlap_count
                if overlap_count else 0.0
            )
            train_by_task[name] = {
                "loss": data_loss + overlap_weight * overlap_loss,
                "data_loss": data_loss,
                "overlap_loss": overlap_loss if overlap_count else None,
                "element_count": count,
            }

        validation = validate()
        if validation["data_loss"] < best_loss:
            best_loss = validation["data_loss"]
            best_epoch = epoch
            best_state = _snapshot(model)

        train_loss = sum(
            weights[name] * train_by_task[name]["loss"]
            for name in weights
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": validation["data_loss"],
            "train_by_task": train_by_task,
            "val_by_task": validation["per_task"],
            "train_seconds": train_seconds,
        })

        print(
            f"[{label}] epoch={epoch}/{epochs} "
            f"train_loss={train_loss:.6f} "
            f"val_loss={validation['data_loss']:.6f} "
            f"best_epoch={best_epoch} train_seconds={train_seconds:.2f}",
            flush=True,
        )
        for name in model.task_names:
            print(
                f"  {name}: train_loss={train_by_task[name]['loss']:.6f} "
                f"val_loss={validation['per_task'][name]['data_loss']:.6f}",
                flush=True,
            )

    model.load_state_dict(best_state, strict=True)
    model.zero_grad(set_to_none=True)
    model.eval()

    return {
        "phase": phase,
        "task_weights": weights,
        "sampling": sampling,
        "seed": seed,
        "batch_size": batch_size,
        "train_dataset_lengths": batches.lengths,
        "train_examples_per_task": len(batches.sampler),
        "steps_per_epoch": len(batches),
        "initial_val_loss": initial["data_loss"],
        "initial_val_by_task": initial["per_task"],
        "best_val_loss": best_loss,
        "best_epoch": best_epoch,
        "history": history,
        "state_dict": best_state,
    }


@torch.no_grad()
def evaluate_temporal_multitask(
    model,
    loaders,
    *,
    task_weights=None,
    mode="overlap_messages",
    rounds=1,
    apply_correction=True,
    metrics_options_by_task=None,
):
    _check_tasks(model, loaders, "Evaluation loaders")
    weights = normalized_task_weights(model.task_names, task_weights)

    options = (
        {} if metrics_options_by_task is None
        else metrics_options_by_task
    )
    if not isinstance(options, Mapping) or set(options) - set(model.task_names):
        raise ValueError("Unknown task in metrics_options_by_task")

    metrics, execution, examples = {}, {}, {}
    for name in model.task_names:
        result = evaluate_temporal_system(
            model.task_system(name),
            loaders[name],
            mode=mode,
            rounds=rounds,
            apply_correction=apply_correction,
            metrics_options=options.get(name),
            core=model.core,
        )
        metrics[name] = result["metrics"]
        execution[name] = result["execution"]
        examples[name] = result["example"]

    return {
        "task_weights": weights,
        "aggregate": {
            "normalized_mse": sum(
                weights[name] * metrics[name]["normalized_mse"]
                for name in model.task_names
            ),
        },
        "tasks": metrics,
        "execution": execution,
        "examples": examples,
    }
