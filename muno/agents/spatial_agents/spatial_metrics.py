import math

import torch

from muno.agents.spatial_agents.spatial_partition import build_overlap_connections


def select_forecast(tensor, time_start=0):
    """Select evaluated target times; preserve the tensor rank."""
    if type(time_start) is not int or time_start < 0:
        raise ValueError("time_start must be a non-negative integer")

    if tensor.ndim == 4:
        if time_start != 0:
            raise ValueError(
                "A tensor without a time axis requires time_start=0"
            )
        return tensor

    if tensor.ndim != 5 or time_start >= tensor.shape[2]:
        raise ValueError(
            "Expected [B,C,H,W] or [B,C,T,H,W] with valid time_start"
        )

    return tensor[:, :, time_start:]


def build_interface_mask(layout, width=1):
    """Mark cells on both sides of internal and periodic patch interfaces."""
    if type(width) is not int or width < 1:
        raise ValueError("width must be a positive integer")

    height, width_total = layout.shape
    mask = torch.zeros(layout.shape, dtype=torch.bool)

    for axis, size in enumerate((height, width_total)):
        boundaries = {
            patch.core_bounds[2 * axis]
            for patch in layout.patches
            if patch.core_bounds[2 * axis] > 0
        }

        if layout.periodic[axis] and layout.grid[axis] > 1:
            boundaries.add(0)

        for boundary in boundaries:
            for offset in range(-width, width):
                position = boundary + offset

                if layout.periodic[axis]:
                    position %= size
                elif not 0 <= position < size:
                    continue

                if axis == 0:
                    mask[position, :] = True
                else:
                    mask[:, position] = True

    return mask


class SpatialMetrics:
    """Streaming field errors and agreement of overlapping local predictions."""

    def __init__(
        self,
        layout,
        *,
        time_start=0,
        interface_width=1,
        eps=1e-12,
    ):
        if type(time_start) is not int or time_start < 0:
            raise ValueError("time_start must be a non-negative integer")
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("eps must be finite and positive")

        self.layout = layout
        self.time_start = time_start
        self.eps = eps

        self.interface_mask = build_interface_mask(
            layout,
            interface_width,
        )

        self.connections = tuple(
            connection
            for connection in build_overlap_connections(layout)
            if connection.sender_id < connection.receiver_id
        )

        self.reset()

    def reset(self):
        self.samples = 0
        self.elements = 0
        self.interface_elements = 0
        self.overlap_elements = 0

        self.normalized_squared_error = 0.0
        self.squared_error = 0.0
        self.absolute_error = 0.0
        self.maximum_error = 0.0
        self.interface_squared_error = 0.0
        self.overlap_squared_error = 0.0

        self.channel_squared_error = None
        self.channel_relative_error = None
        self.time_channel_squared_error = None

        self.channel_elements = 0
        self.time_channel_elements = 0

    def _select(self, tensor):
        selected = select_forecast(
            tensor.detach(),
            self.time_start,
        )

        if selected.ndim == 4:
            selected = selected.unsqueeze(2)

        return selected.to(dtype=torch.float64)

    @torch.no_grad()
    def update(
        self,
        prediction,
        target,
        *,
        normalized_prediction,
        normalized_target,
        local_predictions=None,
    ):
        tensors = (
            prediction,
            target,
            normalized_prediction,
            normalized_target,
        )

        if any(
            tensor.shape != prediction.shape
            or tensor.device != prediction.device
            or not tensor.is_floating_point()
            for tensor in tensors
        ):
            raise ValueError(
                "All fields must have matching shapes and devices"
            )

        if tuple(prediction.shape[-2:]) != self.layout.shape:
            raise ValueError(
                "Field shape does not match the spatial layout"
            )

        if any(size == 0 for size in prediction.shape):
            raise ValueError("Empty fields cannot be evaluated")

        if not all(
            bool(torch.isfinite(tensor).all())
            for tensor in tensors
        ):
            raise ValueError("Non-finite prediction or target")

        prediction, target, normalized_prediction, normalized_target = (
            self._select(tensor) for tensor in tensors
        )

        batch, channels, times, height, width = prediction.shape

        if (
            self.time_channel_squared_error is not None
            and self.time_channel_squared_error.shape != (channels, times)
        ):
            raise ValueError(
                "Channel count and evaluated time count must be fixed"
            )

        overlap_sum = 0.0
        overlap_count = 0

        if local_predictions is not None:
            if len(local_predictions) != len(self.layout.patches):
                raise ValueError(
                    "Expected one local prediction per patch"
                )

            local_fields = []

            for field, patch in zip(
                local_predictions,
                self.layout.patches,
            ):
                field = self._select(field)

                if (
                    field.shape[:3] != (batch, channels, times)
                    or tuple(field.shape[-2:]) != patch.input_shape
                    or field.device != prediction.device
                ):
                    raise ValueError(
                        "Local prediction shape or device is invalid"
                    )

                if not bool(torch.isfinite(field).all()):
                    raise ValueError("Non-finite local prediction")

                local_fields.append(field)

            for connection in self.connections:
                sender = local_fields[connection.sender_id]
                receiver = local_fields[connection.receiver_id]

                sender = sender[
                    ..., list(connection.sender_y), :
                ][..., list(connection.sender_x)]

                receiver = receiver[
                    ..., list(connection.receiver_y), :
                ][..., list(connection.receiver_x)]

                difference = sender - receiver

                overlap_sum += difference.square().sum().item()
                overlap_count += difference.numel()

        difference = prediction - target
        squared = difference.square()

        channel_sum = squared.sum(dim=(0, 2, 3, 4)).cpu()
        time_channel_sum = squared.sum(dim=(0, 3, 4)).cpu()

        # Average a separate relative trajectory error for each sample/channel.
        error_norm = squared.sum(dim=(2, 3, 4)).sqrt()
        target_norm = target.square().sum(dim=(2, 3, 4)).sqrt()

        relative_sum = (
            error_norm / target_norm.clamp_min(self.eps)
        ).sum(dim=0).cpu()

        mask = self.interface_mask.to(prediction.device)
        interface_errors = squared[..., mask]

        if self.channel_squared_error is None:
            self.channel_squared_error = torch.zeros_like(channel_sum)
            self.channel_relative_error = torch.zeros_like(relative_sum)
            self.time_channel_squared_error = torch.zeros_like(
                time_channel_sum
            )

        self.samples += batch
        self.elements += difference.numel()

        self.channel_elements += batch * times * height * width
        self.time_channel_elements += batch * height * width

        self.channel_squared_error += channel_sum
        self.channel_relative_error += relative_sum
        self.time_channel_squared_error += time_channel_sum

        self.normalized_squared_error += (
            normalized_prediction - normalized_target
        ).square().sum().item()

        self.squared_error += squared.sum().item()
        self.absolute_error += difference.abs().sum().item()

        self.maximum_error = max(
            self.maximum_error,
            difference.abs().max().item(),
        )

        self.interface_squared_error += interface_errors.sum().item()
        self.interface_elements += interface_errors.numel()

        self.overlap_squared_error += overlap_sum
        self.overlap_elements += overlap_count

    def compute(self):
        if self.samples == 0:
            raise ValueError("No samples have been evaluated")

        return {
            "samples": self.samples,
            "time_start": self.time_start,
            "normalized_mse": (
                self.normalized_squared_error / self.elements
            ),
            "rmse": math.sqrt(
                self.squared_error / self.elements
            ),
            "mae": self.absolute_error / self.elements,
            "max_abs_error": self.maximum_error,
            "rmse_per_channel": (
                self.channel_squared_error / self.channel_elements
            ).sqrt().tolist(),
            "relative_l2_per_channel": (
                self.channel_relative_error / self.samples
            ).tolist(),
            "rmse_per_channel_time": (
                self.time_channel_squared_error
                / self.time_channel_elements
            ).sqrt().tolist(),
            "interface_rmse": (
                math.sqrt(
                    self.interface_squared_error
                    / self.interface_elements
                )
                if self.interface_elements else None
            ),
            "overlap_pair_rmse": (
                math.sqrt(
                    self.overlap_squared_error
                    / self.overlap_elements
                )
                if self.overlap_elements else None
            ),
        }
