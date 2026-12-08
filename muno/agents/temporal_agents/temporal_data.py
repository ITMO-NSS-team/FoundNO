import copy
import math

import numpy as np
import torch
from torch.utils.data import Dataset

from muno.data.benchmarks.adapters import TemporalAdapter, _to_c_spatial
from muno.agents.temporal_agents.time_coordinates import (
    read_source_times,
    uniform_time_step,
    validate_times,
)


def _index_tuple(values, name):
    indices = tuple(values)
    if not indices or any(type(i) is not int or i < 0 for i in indices):
        raise ValueError(f"{name} must contain nonnegative integer indices")
    if len(set(indices)) != len(indices):
        raise ValueError(f"{name} must not contain duplicates")
    return indices


class TemporalChainDataset(Dataset):
    """Physical states and times; normalization belongs to the model bridge."""

    def __init__(
        self,
        source,
        trajectory_indices,
        adapter_config,
        *,
        num_steps,
        start_indices=(0,),
        time_options=None,
        time_indices=None,
    ):
        if type(num_steps) is not int or num_steps < 1:
            raise ValueError("num_steps must be a positive integer")

        self.source = source
        self.trajectory_indices = _index_tuple(
            trajectory_indices, "trajectory_indices"
        )
        if max(self.trajectory_indices) >= len(source):
            raise IndexError("Trajectory index exceeds the source length")

        self.num_steps = num_steps
        self.start_indices = _index_tuple(start_indices, "start_indices")
        self.time_indices = (
            None if time_indices is None
            else _index_tuple(time_indices, "time_indices")
        )
        if (
            self.time_indices is not None
            and tuple(sorted(self.time_indices)) != self.time_indices
        ):
            raise ValueError("time_indices must be strictly increasing")

        self.adapter_config = copy.deepcopy(adapter_config)
        if self.adapter_config.get("type", "temporal") != "temporal":
            raise ValueError("A temporal field adapter is required")

        order = self.adapter_config.get("data_order", "TCHW").upper()
        if (
            order.count("T") != 1
            or len(set(order)) != len(order)
            or any(axis not in "TCXYZHW" for axis in order)
        ):
            raise ValueError("Invalid temporal data_order")

        self.reader = TemporalAdapter(
            variable_name=self.adapter_config.get("variable_name"),
            variable_names=self.adapter_config.get("variable_names"),
            data_order=order,
        )
        self.time_options = copy.deepcopy(time_options or {})
        if self.time_options.get("time_axis", order.index("T")) != order.index("T"):
            raise ValueError("time_axis disagrees with data_order")
        self.time_options["time_axis"] = order.index("T")

        self.static_configs = self.adapter_config.get("static_inputs") or []
        self.extra_configs = self.adapter_config.get("extra_channels") or []

        static_names = []
        for config in self.static_configs:
            if config.get("target", "x") != "x":
                raise ValueError("Temporal static fields must target inputs only")
            static_names.append(config["variable_name"])
        if len(set(static_names)) != len(static_names):
            raise ValueError("Duplicate static input fields")

        extra_names = []
        for config in self.extra_configs:
            if config.get("target", "x") != "x":
                raise ValueError("Temporal extra channels must target inputs only")
            if config["type"] not in ("constant", "coordinates"):
                raise ValueError("Unsupported temporal extra channel type")
            extra_names.append(config["name"])
        if len(set(extra_names)) != len(extra_names):
            raise ValueError("Duplicate extra channel names")

        self._times = {}
        self.records = []
        self.time_step = None

        for source_index in self.trajectory_indices:
            times = self._read_times(source_index)
            source_time_count = len(times)
            if self.time_indices is not None:
                if self.time_indices[-1] >= source_time_count:
                    raise IndexError("time_indices exceed the selected source times")
                times = validate_times(times[list(self.time_indices)])

            step = uniform_time_step(times)
            if self.time_step is None:
                self.time_step = step
            elif not math.isclose(step, self.time_step, rel_tol=1e-4, abs_tol=1e-8):
                raise ValueError("Trajectories of one task must use the same time step")

            self._times[source_index] = (
                torch.from_numpy(times),
                source_time_count,
            )
            for start in self.start_indices:
                if start + self.num_steps >= len(times):
                    raise ValueError(
                        f"Trajectory {source_index}: start={start}, "
                        f"num_steps={self.num_steps}, available_states={len(times)}"
                    )
                self.records.append((source_index, start))

        self.records = tuple(self.records)

    def _read_times(self, source_index):
        names = self.reader.variable_names
        if names is None:
            return read_source_times(
                self.source, source_index, **self.time_options
            )
        if not names:
            raise ValueError("variable_names must not be empty")

        reference = None
        for name in names:
            options = dict(self.time_options, component=name)
            times = read_source_times(self.source, source_index, **options)
            if reference is None:
                reference = times
            elif (
                times.shape != reference.shape
                or not np.allclose(times, reference, rtol=1e-7, atol=1e-9)
            ):
                raise ValueError("Physical field components have different times")
        return reference

    def __len__(self):
        return len(self.records)

    def _known_conditions(self, raw_sample):
        static_fields = {}
        for config in self.static_configs:
            name = config["variable_name"]
            if not isinstance(raw_sample, dict):
                raise TypeError("Static inputs require a dictionary source sample")
            field = _to_c_spatial(
                raw_sample[name], config.get("data_order", "CHW")
            ).float()
            static_fields[name] = field.clone()

        constants = {}
        metadata = (
            raw_sample.get("metadata", {})
            if isinstance(raw_sample, dict) else {}
        )
        for config in self.extra_configs:
            if config["type"] != "constant":
                continue
            origin = config.get("source", "custom")
            if origin == "custom":
                value = config["value"]
            elif origin == "metadata":
                value = metadata[config["key"]]
            else:
                raise ValueError(f"Unsupported constant source: {origin}")

            value = float(value)
            if not math.isfinite(value):
                raise ValueError("Physical constants must be finite")
            constants[config["name"]] = torch.tensor(value, dtype=torch.float32)

        return static_fields, constants

    def __getitem__(self, index):
        if type(index) is not int or not 0 <= index < len(self):
            raise IndexError("Expected a valid nonnegative chain index")

        source_index, start = self.records[index]
        raw_sample = self.source.get_sample(source_index)
        states = self.reader._read_temporal_data(raw_sample).float()
        times, source_time_count = self._times[source_index]
        if states.shape[0] != source_time_count:
            raise ValueError("Physical fields and time coordinates have different lengths")

        if self.time_indices is not None:
            states = states[list(self.time_indices)]

        stop = start + self.num_steps + 1
        targets = states[start:stop].movedim(0, 1).contiguous()
        static_fields, constants = self._known_conditions(raw_sample)

        return {
            "inputs": {
                "initial_state": targets[:, 0].clone(),
                "times": times[start:stop].clone(),
                "static_fields": static_fields,
                "constants": constants,
            },
            "targets": targets,
            "source_index": source_index,
            "start_index": start,
        }
