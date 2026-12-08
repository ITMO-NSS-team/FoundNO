import copy
import math

import torch
from torch import nn


def _channel_order(indices, channels, name):
    order = list(range(channels)) if indices is None else list(indices)
    if (
        any(type(index) is not int for index in order)
        or sorted(order) != list(range(channels))
    ):
        raise ValueError(f"{name} must include every physical state channel once")
    return torch.tensor(order, dtype=torch.long)


def _copy_normalizer(normalizer, channels):
    if normalizer is None:
        return None
    if not isinstance(normalizer, nn.Module):
        raise TypeError("Normalizer must be nn.Module or None")

    result = copy.deepcopy(normalizer)
    for name in ("mean", "std"):
        value = getattr(result, name, None)
        if not isinstance(value, torch.Tensor) or not torch.isfinite(value).all():
            raise ValueError(f"Invalid normalizer {name}")

        shape = (1, channels, 1, 1, 1)
        if tuple(torch.broadcast_shapes(value.shape, shape)) != shape:
            raise ValueError("Normalizer statistics must be scalar or per-channel")

    if (result.std < 0).any() or not math.isfinite(result.eps) or result.eps <= 0:
        raise ValueError("Invalid normalization scale")

    result.requires_grad_(False)
    return result


class TemporalOperator(nn.Module):
    """Map a physical 2D state to a fixed-horizon physical trajectory."""

    def __init__(
        self,
        operator,
        adapter_config,
        *,
        state_channels,
        in_channels,
        out_channels,
        block_steps,
        time_step,
        input_normalizer=None,
        output_normalizer=None,
        spatial_coordinates=None,
        coordinate_bounds=None,
        time_reference="absolute",
        train_operator=False,
    ):
        super().__init__()

        for name, value in (
            ("state_channels", state_channels),
            ("in_channels", in_channels),
            ("out_channels", out_channels),
            ("block_steps", block_steps),
        ):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")

        if out_channels != state_channels:
            raise ValueError("Rollout requires prediction of the complete physical state")
        if not isinstance(operator, nn.Module):
            raise TypeError("operator must be nn.Module")
        if not math.isfinite(time_step) or time_step <= 0:
            raise ValueError("time_step must be positive and finite")
        if time_reference not in ("absolute", "relative"):
            raise ValueError("time_reference must be absolute or relative")

        config = copy.deepcopy(adapter_config)
        if config.get("type", "temporal") != "temporal":
            raise ValueError("A temporal adapter configuration is required")
        if config.get("temporal_mode", "window") != "initial_to_trajectory":
            raise ValueError("This bridge requires an initial_to_trajectory operator")
        if config.get("flatten_time_to_channels", True):
            raise ValueError("TemporalOperator requires flatten_time_to_channels=False")

        self.operator = operator
        self.adapter_config = config
        self.state_channels = state_channels
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.block_steps = block_steps
        self.time_step = float(time_step)
        self.time_reference = time_reference
        self.static_configs = config.get("static_inputs") or []
        self.extra_configs = config.get("extra_channels") or []
        self.coordinate_bounds = dict(coordinate_bounds or {})

        self.register_buffer(
            "input_order",
            _channel_order(config.get("input_channel_indices"), state_channels, "Input"),
        )
        output_order = _channel_order(
            config.get("output_channel_indices"), state_channels, "Output"
        )
        self.register_buffer("output_order", output_order)
        self.register_buffer("inverse_output_order", torch.argsort(output_order))

        self.input_normalizer = _copy_normalizer(input_normalizer, in_channels)
        self.output_normalizer = _copy_normalizer(output_normalizer, out_channels)

        self.coordinate_axes = set()
        for item in self.static_configs:
            if item.get("target", "x") != "x":
                raise ValueError("Static fields must target inputs only")

        for item in self.extra_configs:
            if item.get("target", "x") != "x":
                raise ValueError("Extra channels must target inputs only")

            if item["type"] == "coordinates":
                axes = item["axes"]
                if any(axis not in ("t", "x", "y") for axis in axes):
                    raise ValueError("Supported coordinate axes are t, x, y")

                self.coordinate_axes.update(axis for axis in axes if axis != "t")
                for axis in axes:
                    if (
                        axis not in (item.get("ranges") or {})
                        and item.get("normalize", True)
                    ):
                        if axis not in self.coordinate_bounds:
                            raise ValueError(
                                f"Fixed normalization bounds required for {axis}"
                            )
            elif item["type"] != "constant":
                raise ValueError("Unsupported extra channel type")

        for axis, bounds in self.coordinate_bounds.items():
            if len(bounds) != 2 or not all(math.isfinite(v) for v in bounds):
                raise ValueError(f"Invalid coordinate bounds for {axis}")
            if bounds[1] <= bounds[0]:
                raise ValueError("Coordinate upper bound must exceed the lower bound")

        coordinates = spatial_coordinates or {}
        for axis in sorted(self.coordinate_axes):
            if axis not in coordinates:
                raise ValueError(f"Actual spatial coordinates required for {axis}")

            values = torch.as_tensor(
                coordinates[axis], dtype=torch.float64
            ).detach().clone()
            if (
                values.ndim != 1
                or values.numel() < 1
                or not torch.isfinite(values).all()
            ):
                raise ValueError(f"Invalid spatial coordinates for {axis}")

            self.register_buffer(f"coordinate_{axis}", values)

        self.set_operator_trainable(train_operator)

    def set_operator_trainable(self, enabled):
        if type(enabled) is not bool:
            raise TypeError("train_operator must be bool")

        self.train_operator = enabled
        self.operator.requires_grad_(enabled)
        self.operator.train(self.training if enabled else False)

    def train(self, mode=True):
        super().train(mode)
        if not self.train_operator:
            self.operator.eval()

        for normalizer in (self.input_normalizer, self.output_normalizer):
            if normalizer is not None:
                normalizer.eval()

        return self

    def _block_times(self, times, state):
        times = torch.as_tensor(times, device=state.device, dtype=torch.float64)
        if times.ndim == 1:
            times = times.unsqueeze(0).expand(state.shape[0], -1)

        if times.shape != (state.shape[0], self.block_steps + 1):
            raise ValueError("Times must describe one complete operator block")
        if not torch.isfinite(times).all():
            raise ValueError("Times must be finite")

        steps = times[:, 1:] - times[:, :-1]
        expected = torch.full_like(steps, self.time_step)
        if not torch.all(steps > 0) or not torch.allclose(
                steps, expected, rtol=1e-4, atol=0.0
        ):
            raise ValueError("Requested times disagree with the operator time_step")

        return times

    def _coordinate_channel(self, axis, config, state, times):
        batch, _, height, width = state.shape
        count = self.block_steps + 1

        if axis == "t":
            values = times
            if self.time_reference == "relative":
                values = values - values[:, :1]
        else:
            values = getattr(self, f"coordinate_{axis}")
            expected = height if axis == "x" else width
            if values.numel() != expected:
                raise ValueError(f"Coordinate {axis} does not match the spatial grid")

        if (
            axis not in (config.get("ranges") or {})
            and config.get("normalize", True)
        ):
            low, high = self.coordinate_bounds[axis]
            values = (values - low) / (high - low)

        values = values.to(device=state.device, dtype=state.dtype)

        if axis == "t":
            values = values.reshape(batch, 1, count, 1, 1)
        elif axis == "x":
            values = values.reshape(1, 1, 1, height, 1)
        else:
            values = values.reshape(1, 1, 1, 1, width)

        return values.expand(batch, 1, count, height, width)

    def build_input(self, initial_state, times, *, static_fields=None, constants=None):
        if (
            initial_state.ndim != 4
            or initial_state.shape[1] != self.state_channels
            or not initial_state.is_floating_point()
        ):
            raise ValueError("Expected floating physical state [B, C, H, W]")

        state = initial_state
        times = self._block_times(times, state)
        batch, _, height, width = state.shape
        count = self.block_steps + 1

        parts = [
            state.index_select(1, self.input_order)
            .unsqueeze(2).expand(-1, -1, count, -1, -1)
        ]

        static_fields = {} if static_fields is None else static_fields
        constants = {} if constants is None else constants

        for config in self.static_configs:
            field = static_fields[config["variable_name"]].to(
                device=state.device, dtype=state.dtype
            )
            if (
                field.ndim != 4
                or field.shape[0] != batch
                or field.shape[2:] != (height, width)
            ):
                raise ValueError("Static field must have shape [B, C_static, H, W]")

            parts.append(field.unsqueeze(2).expand(-1, -1, count, -1, -1))

        for config in self.extra_configs:
            if config["type"] == "constant":
                value = torch.as_tensor(
                    constants[config["name"]],
                    device=state.device,
                    dtype=state.dtype,
                )
                if value.ndim == 0:
                    value = value.expand(batch)
                if value.shape != (batch,):
                    raise ValueError(
                        "Each constant must contain one value per batch sample"
                    )

                parts.append(
                    value.reshape(batch, 1, 1, 1, 1)
                    .expand(batch, 1, count, height, width)
                )
            else:
                parts.extend(
                    self._coordinate_channel(axis, config, state, times)
                    for axis in config["axes"]
                )

        inputs = torch.cat(parts, dim=1)
        if inputs.shape[1] != self.in_channels:
            raise ValueError("Constructed input channels disagree with the checkpoint")

        if self.input_normalizer is not None:
            inputs = self.input_normalizer.transform(inputs)

        return inputs

    def normalize_states(self, states):
        if states.ndim != 5 or states.shape[1] != self.state_channels:
            raise ValueError("Expected physical states [B, C, T, H, W]")

        result = states.index_select(1, self.output_order)
        if self.output_normalizer is not None:
            result = self.output_normalizer.transform(result)

        return result

    def denormalize_states(self, states):
        if states.ndim != 5 or states.shape[1] != self.out_channels:
            raise ValueError("Expected normalized predictions [B, C_out, T, H, W]")

        if self.output_normalizer is not None:
            states = self.output_normalizer.inverse_transform(states)

        return states.index_select(1, self.inverse_output_order)

    def forward(
            self, initial_state, times, *, static_fields=None, constants=None, core=None,
            return_inputs=False,
    ):
        inputs = self.build_input(
            initial_state,
            times,
            static_fields=static_fields,
            constants=constants,
        )
        prediction = (
            self.operator(inputs)
            if core is None
            else self.operator(inputs, core=core)
        )

        expected = (
            initial_state.shape[0],
            self.out_channels,
            self.block_steps + 1,
            *initial_state.shape[2:],
        )
        if (
            not isinstance(prediction, torch.Tensor)
            or tuple(prediction.shape) != expected
        ):
            raise ValueError(
                "Operator output must preserve the block time and spatial grid"
            )

        physical = self.denormalize_states(prediction)
        result = torch.cat(
            (initial_state.unsqueeze(2), physical[:, :, 1:]),
            dim=2,
        )
        return (result, inputs) if return_inputs else result
