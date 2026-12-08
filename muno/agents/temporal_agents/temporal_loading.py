import copy
import math
import random

import numpy as np
import xarray as xr
from torch.utils.data import DataLoader

from muno.agents.spatial_agents.spatial_data import SpatialDataAgent, _close_source
from muno.agents.temporal_agents.spatial_coordinates import read_spatial_coordinates
from muno.agents.temporal_agents.temporal_data import TemporalChainDataset
from muno.data.benchmarks.pipeline import build_source
from muno.data.benchmarks.sources import (
    ConcatSource,
    MultiNetCDFSource,
    TheWellHDF5Source,
    _selector_from_config,
)


def _replace_time_selection(source, selector, time_axis, components, records):
    if isinstance(source, ConcatSource):
        for child in source.sources:
            _replace_time_selection(
                child, selector, time_axis, components, records
            )
        return

    if isinstance(source, MultiNetCDFSource):
        if not components or any(name not in source.components for name in components):
            raise ValueError("Physical field components must be specified")

        for name in components:
            _replace_time_selection(
                source.components[name], selector, time_axis, None, records
            )
        return

    if isinstance(source, TheWellHDF5Source) and time_axis != 0:
        raise ValueError("The Well temporal axis must be zero")

    if not hasattr(source, "axis_selection"):
        raise TypeError(f"Unsupported temporal source: {type(source).__name__}")

    source.axis_selection = dict(source.axis_selection)
    source.axis_selection[time_axis] = copy.deepcopy(selector)

    selection = {}
    for axis, value in source.axis_selection.items():
        selection[str(axis)] = (
            {"slice": [value.start, value.stop, value.step]}
            if isinstance(value, slice) else {"indices": list(value)}
        )

    records.append({
        "path": str(source.path),
        "variable_name": getattr(source, "variable_name", None),
        "axis_selection": selection,
    })


class TemporalDataAgent:
    """Prepare temporal chains using the checkpoint's trajectory splits."""

    SPLITS = ("train", "val", "test")

    def __init__(
        self,
        run_dir,
        task_name,
        *,
        chains,
        time_selection,
        time_options=None,
        spatial_options=None,
        trajectory_limits=None,
        seed=42,
        file_paths=None,
        normalization_eps=1e-7,
        netcdf_engine="h5netcdf",
    ):
        if set(chains) != set(self.SPLITS):
            raise ValueError("chains must contain train, val and test")

        if type(seed) is not int or seed < 0:
            raise ValueError("seed must be a nonnegative integer")

        limits = dict(trajectory_limits or {})
        if set(limits) - set(self.SPLITS):
            raise ValueError("Unknown split in trajectory_limits")

        for limit in limits.values():
            if limit is not None and (type(limit) is not int or limit < 1):
                raise ValueError(
                    "Trajectory limits must be positive integers or None"
                )

        chain_configs = copy.deepcopy(chains)
        for split, options in chain_configs.items():
            if set(options) - {"num_steps", "start_indices"}:
                raise ValueError(f"Unknown chain option for {split}")
            if "num_steps" not in options:
                raise ValueError(f"num_steps is required for {split}")

        self.source = None
        self.checkpoint = SpatialDataAgent(
            run_dir,
            task_name,
            file_paths=file_paths,
            normalization_eps=normalization_eps,
            netcdf_engine=netcdf_engine,
        )

        # Only metadata, normalizers and weight-loading methods are reused.
        self.checkpoint.close()

        try:
            self.adapter_config = copy.deepcopy(
                self.checkpoint.task_config["adapter"]
            )
            order = self.adapter_config.get("data_order", "TCHW").upper()

            if order.count("T") != 1:
                raise ValueError(
                    "data_order must contain exactly one temporal axis"
                )
            time_axis = order.index("T")

            components = self.adapter_config.get("variable_names")
            if components is None:
                name = self.adapter_config.get("variable_name")
                components = None if name is None else [name]
            elif not components:
                raise ValueError("variable_names must not be empty")

            temporal_options = copy.deepcopy(time_options or {})
            if temporal_options.get("time_axis", time_axis) != time_axis:
                raise ValueError("time_axis disagrees with data_order")
            if "component" in temporal_options:
                raise ValueError(
                    "Physical components are taken from the adapter"
                )

            temporal_options["time_axis"] = time_axis
            if len(components or []) == 1:
                temporal_options["component"] = components[0]

            spatial_options = copy.deepcopy(spatial_options or {})
            if set(spatial_options) - {
                "coordinate_paths", "coordinate_values"
            }:
                raise ValueError("Unknown spatial coordinate option")

            self.source = build_source(
                copy.deepcopy(self.checkpoint.manifest["resolved_source"])
            )
            selections = []
            _replace_time_selection(
                self.source,
                _selector_from_config(time_selection),
                time_axis,
                components,
                selections,
            )

            self.datasets = {}
            selected = {}
            self.spatial_coordinates = None
            self.time_step = None

            with xr.set_options(netcdf_engine_order=[netcdf_engine]):
                for split in self.SPLITS:
                    indices = list(
                        self.checkpoint.manifest["trajectory_indices"][split]
                    )
                    limit = limits.get(split)

                    if limit is not None and limit < len(indices):
                        indices = sorted(
                            random.Random(
                                f"{seed}:{task_name}:{split}"
                            ).sample(indices, limit)
                        )

                    if not indices:
                        raise ValueError(f"Empty {split} trajectory split")

                    selected[split] = indices

                    dataset = TemporalChainDataset(
                        self.source,
                        indices,
                        self.adapter_config,
                        time_options=temporal_options,
                        **chain_configs[split],
                    )
                    self.datasets[split] = dataset

                    if self.time_step is None:
                        self.time_step = dataset.time_step
                    elif not math.isclose(
                        dataset.time_step,
                        self.time_step,
                        rel_tol=1e-4,
                        abs_tol=0.0,
                    ):
                        raise ValueError(
                            "Splits have different physical time steps"
                        )

                    for times, _ in dataset._times.values():
                        if not np.allclose(
                            np.diff(times.numpy()),
                            self.time_step,
                            rtol=1e-4,
                            atol=0.0,
                        ):
                            raise ValueError(
                                "A uniform physical time grid is required"
                            )

                    for source_index in indices:
                        for component in components or [None]:
                            coordinates = read_spatial_coordinates(
                                self.source,
                                source_index,
                                data_order=order,
                                component=component,
                                **spatial_options,
                            )

                            if set(coordinates) != {"x", "y"}:
                                raise ValueError(
                                    "Temporal agents currently require 2D fields"
                                )

                            if self.spatial_coordinates is None:
                                self.spatial_coordinates = coordinates
                            else:
                                for axis in ("x", "y"):
                                    reference = self.spatial_coordinates[axis]
                                    current = coordinates[axis]

                                    if (
                                        reference.shape != current.shape
                                        or not np.allclose(
                                            reference,
                                            current,
                                            rtol=1e-7,
                                            atol=1e-10,
                                        )
                                    ):
                                        raise ValueError(
                                            "One task must use a common spatial grid"
                                        )

            self.manifest = {
                "checkpoint": copy.deepcopy(self.checkpoint.manifest),
                "time_selection": copy.deepcopy(time_selection),
                "effective_source_selections": selections,
                "time_options": temporal_options,
                "spatial_options": spatial_options,
                "chains": chain_configs,
                "trajectory_limits": limits,
                "selection_seed": seed,
                "trajectory_indices": selected,
                "dataset_lengths": {
                    split: len(dataset)
                    for split, dataset in self.datasets.items()
                },
                "time_step": self.time_step,
                "spatial_coordinates": {
                    axis: values.tolist()
                    for axis, values in self.spatial_coordinates.items()
                },
            }
        except Exception:
            self.close()
            raise

    def make_eval_loaders(self, batch_size=1):
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")

        return {
            split: DataLoader(
                self.datasets[split],
                batch_size=batch_size,
                shuffle=False,
                drop_last=False,
                num_workers=0,
            )
            for split in ("val", "test")
        }

    def close(self):
        if self.source is not None:
            _close_source(self.source)
            self.source = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        return False
