import copy
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path

import dill
import torch
import xarray as xr
from huggingface_hub import try_to_load_from_cache
from torch import nn
from torch.utils.data import DataLoader, Dataset

from muno.agents.spatial_agents.spatial_system import TaskOperator
from muno.data.benchmarks.pipeline import (
    build_adapter,
    build_indexed_datasets,
    build_source,
)
from muno.data.benchmarks.pipeline_utils import (
    resolve_index_split,
    resolve_split,
    resolve_trajectory_indices,
    select_files,
)
from muno.data.data.transforms.normalizers import (
    UnitGaussianNormalizer,
)


def _local_path(config, file_paths):
    repo_id = config.get("repo_id")
    filename = config.get("filename")

    key = (
        f"{repo_id}/{filename}"
        if repo_id and filename
        else config.get("path") or filename
    )

    path = file_paths.get(key) or config.get("path")

    if path is None and config.get("location") == "huggingface":
        path = try_to_load_from_cache(
            repo_id=repo_id,
            filename=filename,
            repo_type="dataset",
            cache_dir=config.get("cache_dir"),
            revision=config.get("revision", "main"),
        )

        if not isinstance(path, str):
            raise FileNotFoundError(
                f"Dataset is not cached locally: {key}"
            )

    if path is None and config.get("cache_dir") and filename:
        path = str(Path(config["cache_dir"]) / filename)

    if path is None:
        raise FileNotFoundError(
            f"No local file for: {key}"
        )

    path = Path(
        os.path.expandvars(str(path))
    ).expanduser().resolve()

    if not path.is_file():
        raise FileNotFoundError(path)

    return str(path)


def _local_source(node, file_paths, inherited=None):
    effective = dict(inherited or {})
    effective.update(node)

    result = copy.deepcopy(node)
    result["location"] = "local"

    if "files" in node:
        files = node["files"]

        if node.get("format", "").startswith("concat_"):
            files = select_files(
                files,
                node.get("file_selection"),
            )
            result.pop("file_selection", None)

        result["files"] = [
            _local_source(item, file_paths, effective)
            for item in files
        ]

    elif "components" in node:
        result["components"] = {
            name: _local_source(
                item,
                file_paths,
                effective,
            )
            for name, item in node["components"].items()
        }

    else:
        result["path"] = _local_path(
            effective,
            file_paths,
        )

    return result


def _close_source(source):
    for child in getattr(source, "sources", ()):
        _close_source(child)

    for child in getattr(source, "components", {}).values():
        _close_source(child)

    close = getattr(source, "close", None)

    if callable(close):
        close()
    elif getattr(source, "_ds", None) is not None:
        source._ds.close()
        source._ds = None
        source._array = None


class _DemoDataset(Dataset):
    def __init__(self, dataset, example_indices):
        self.dataset = dataset
        self.example_indices = tuple(example_indices)

    def __len__(self):
        return len(self.example_indices)

    def provenance(self, example_index):
        starts = getattr(
            self.dataset,
            "window_start_indices",
            None,
        )

        trajectory_offset = (
            example_index
            if starts is None
            else example_index // len(starts)
        )

        window_start = (
            -1
            if starts is None
            else starts[example_index % len(starts)]
        )

        return {
            "sample_index": example_index,
            "source_index": int(
                self.dataset.indices[trajectory_offset]
            ),
            "window_start": int(window_start),
        }

    def __getitem__(self, index):
        example_index = self.example_indices[index]
        sample = self.dataset[example_index]

        return {
            "x": sample["x"],
            "y": sample["y"],
            **self.provenance(example_index),
        }


@dataclass(frozen=True)
class PreparedBatch:
    inputs: torch.Tensor
    targets: torch.Tensor | None
    physical_targets: torch.Tensor | None


class SpatialDataAgent(nn.Module):
    SPLITS = ("train", "val", "test")

    def __init__(
        self,
        run_dir,
        task_name,
        *,
        file_paths=None,
        normalization_eps=1e-7,
        netcdf_engine="h5netcdf",
    ):
        super().__init__()

        if not 0.0 < normalization_eps < float("inf"):
            raise ValueError(
                "normalization_eps must be positive and finite"
            )

        if netcdf_engine not in {
            "h5netcdf",
            "netcdf4",
            "scipy",
        }:
            raise ValueError("Unknown NetCDF engine")

        self.run_dir = Path(
            run_dir
        ).expanduser().resolve()

        with (
            self.run_dir / "run_metadata.json"
        ).open(encoding="utf-8") as handle:
            self.metadata = json.load(handle)

        tasks = self.metadata["config"]["tasks"]

        matches = [
            i
            for i, task in enumerate(tasks)
            if task["name"] == task_name
        ]

        if len(matches) != 1:
            raise ValueError(
                f"Expected one task named {task_name}, "
                f"found {len(matches)}"
            )

        self.task_index = matches[0]
        self.task_config = copy.deepcopy(
            tasks[self.task_index]
        )

        saved = next(
            item
            for item in self.metadata["task_metadata"]
            if item["eq_idx"] == self.task_index
        )

        (
            self.in_channels,
            self.out_channels,
        ) = self.metadata["loader_channels"][self.task_index]

        self.register_buffer(
            "_anchor",
            torch.empty(0),
            persistent=False,
        )

        normalization = self.metadata["config"].get(
            "normalization",
            {},
        )
        enabled = normalization.get("enabled", True)

        self.input_normalizer = self._load_normalizer(
            "input",
            enabled
            and normalization.get("normalize_x", True),
            normalization_eps,
        )

        self.output_normalizer = self._load_normalizer(
            "output",
            enabled
            and normalization.get("normalize_y", True),
            normalization_eps,
        )

        resolved_source = _local_source(
            self.task_config["source"],
            file_paths or {},
        )

        self.source = build_source(resolved_source)

        try:
            with xr.set_options(
                netcdf_engine_order=[netcdf_engine]
            ):
                source_length = len(self.source)

            if source_length != saved["source_length"]:
                raise ValueError(
                    "Source length differs from the checkpoint run"
                )

            adapter = build_adapter(
                self.task_config["adapter"]
            )
            max_samples = self.task_config.get(
                "max_samples_per_split"
            )

            if "trajectory_selection" in self.task_config:
                selected = resolve_trajectory_indices(
                    self.source,
                    self.task_config["trajectory_selection"],
                )

                split = resolve_index_split(
                    selected,
                    self.task_config["split"],
                    max_samples,
                )

            else:
                selected = range(source_length)

                ranges = resolve_split(
                    self.source,
                    self.task_config["split"],
                    max_samples,
                )

                split = {
                    name: list(range(*bounds))
                    for name, bounds in ranges.items()
                }

            if (
                len(selected)
                != saved["selected_trajectory_count"]
            ):
                raise ValueError(
                    "Trajectory selection differs "
                    "from the checkpoint run"
                )

            split_sets = [
                set(split[name])
                for name in self.SPLITS
            ]

            if any(
                split_sets[i] & split_sets[j]
                for i in range(3)
                for j in range(i + 1, 3)
            ):
                raise ValueError(
                    "Train, validation and test trajectories overlap"
                )

            seed = self.metadata["config"].get(
                "seed",
                {},
            ).get("value")

            datasets = build_indexed_datasets(
                self.source,
                adapter,
                split,
                seed=seed,
                eq_idx=self.task_index,
            )

            self.datasets = dict(
                zip(self.SPLITS, datasets)
            )

            lengths = {
                name: len(dataset)
                for name, dataset in self.datasets.items()
            }

            if lengths != saved["dataset_lengths"]:
                raise ValueError(
                    "Dataset lengths differ from the checkpoint run"
                )

        except Exception:
            _close_source(self.source)
            raise

        self.manifest = {
            "checkpoint_run": str(self.run_dir),
            "task_name": task_name,
            "task_index": self.task_index,
            "task_config": self.task_config,
            "resolved_source": resolved_source,
            "source_length": source_length,
            "full_dataset_lengths": lengths,
            "normalization_eps": normalization_eps,
            "netcdf_engine": netcdf_engine,
            "trajectory_indices": {
                name: list(split[name])
                for name in self.SPLITS
            },
        }

    def _load_normalizer(self, kind, enabled, eps):
        if not enabled:
            return None

        path = (
            self.run_dir
            / "normalizers"
            / f"{kind}_normalizer_{self.task_index}.pkl"
        )

        normalizer = UnitGaussianNormalizer(eps=eps)
        normalizer.from_file(str(path))

        if (
            not torch.isfinite(normalizer.mean).all()
            or not torch.isfinite(normalizer.std).all()
            or (normalizer.std < 0).any()
        ):
            raise ValueError(
                f"Invalid saved normalization statistics: {path}"
            )

        return normalizer

    def make_loaders(
        self,
        *,
        batch_size=1,
        limits=None,
        seed=42,
    ):
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError(
                "batch_size must be a positive integer"
            )

        if type(seed) is not int or seed < 0:
            raise ValueError(
                "seed must be a non-negative integer"
            )

        limits = {} if limits is None else dict(limits)

        if set(limits) - set(self.SPLITS):
            raise ValueError("Unknown split in limits")

        loaders = {}
        records = {}

        for offset, name in enumerate(self.SPLITS):
            dataset = self.datasets[name]
            limit = limits.get(name)

            if limit is not None and (
                type(limit) is not int or limit < 1
            ):
                raise ValueError(
                    "Each limit must be a positive integer or None"
                )

            indices = list(range(len(dataset)))

            if limit is not None and limit < len(indices):
                indices = sorted(
                    random.Random(
                        f"{seed}:{name}"
                    ).sample(indices, limit)
                )

            if not indices:
                raise ValueError(
                    f"Empty {name} dataset"
                )

            wrapped = _DemoDataset(dataset, indices)

            generator = torch.Generator().manual_seed(
                seed + offset
            )

            loaders[name] = DataLoader(
                wrapped,
                batch_size=batch_size,
                shuffle=name == "train",
                drop_last=False,
                num_workers=0,
                generator=generator,
            )

            records[name] = [
                wrapped.provenance(index)
                for index in indices
            ]

        self.manifest["demo_selection"] = records
        self.manifest["loader_seed"] = seed
        self.manifest["batch_size"] = batch_size

        return loaders

    def prepare(self, batch):
        x = batch["x"].to(
            device=self._anchor.device,
            dtype=torch.float32,
        )

        y = batch.get("y")

        if y is not None:
            y = y.to(
                device=self._anchor.device,
                dtype=torch.float32,
            )

        if (
            x.ndim not in (4, 5)
            or x.shape[1] != self.in_channels
        ):
            raise ValueError(
                "Input shape does not match the checkpoint task"
            )

        if y is not None and (
            y.ndim != x.ndim
            or y.shape[0] != x.shape[0]
            or y.shape[1] != self.out_channels
            or y.shape[2:] != x.shape[2:]
        ):
            raise ValueError(
                "Target shape is incompatible "
                "with the spatial system"
            )

        inputs = (
            self.input_normalizer.transform(x)
            if self.input_normalizer is not None
            else x
        )

        targets = (
            self.output_normalizer.transform(y)
            if y is not None
            and self.output_normalizer is not None
            else y
        )

        return PreparedBatch(
            inputs=inputs,
            targets=targets,
            physical_targets=y,
        )

    def decode(self, prediction):
        if self.output_normalizer is None:
            return prediction

        return self.output_normalizer.inverse_transform(
            prediction
        )

    def _load_checkpoint_component(self, filename):
        path = self.run_dir / "checkpoints" / filename
        component = torch.load(
            path,
            map_location="cpu",
            pickle_module=dill,
            weights_only=False,
        )
        if not isinstance(component, nn.Module):
            raise TypeError(f"Checkpoint component must be nn.Module: {path}")
        return component

    def load_core(self):
        """Load the shared MUNO core on CPU."""
        return self._load_checkpoint_component("core.pt")

    def load_task_transforms(self):
        """Load this task's lifting and projection on CPU."""
        lifting = self._load_checkpoint_component(
            f"lift_{self.task_index}.pt"
        )
        projection = self._load_checkpoint_component(
            f"proj_{self.task_index}.pt"
        )
        return lifting, projection

    def load_operator(self, device="cpu"):
        lifting, projection = self.load_task_transforms()
        core = self.load_core()
        return TaskOperator(lifting, core, projection).to(device).eval()

    def close(self):
        _close_source(self.source)
