import math

import torch


class TemporalMetrics:
    """Streaming metrics for one task, grid and forecast horizon."""

    def __init__(
        self,
        *,
        channel_names=None,
        relative_floor=1e-8,
        threshold=0.5,
        threshold_reduction="max",
    ):
        if not math.isfinite(threshold) or threshold <= 0:
            raise ValueError("threshold must be positive and finite")
        if threshold_reduction not in ("max", "mean"):
            raise ValueError("threshold_reduction must be max or mean")

        floor = torch.as_tensor(relative_floor, dtype=torch.float64).flatten()
        if (
            floor.numel() == 0
            or not torch.isfinite(floor).all()
            or (floor <= 0).any()
        ):
            raise ValueError("relative_floor must contain positive finite values")

        self.channel_names = None if channel_names is None else tuple(channel_names)
        self.relative_floor = floor.cpu()
        self.threshold = float(threshold)
        self.threshold_reduction = threshold_reduction
        self.reset()

    def reset(self):
        self.shape = None
        self.lead_times = None
        self.samples = 0
        self.squared_sum = None
        self.absolute_sum = None
        self.maximum = None
        self.relative_sum = None
        self.floor_count = None
        self.first_exceedance_counts = None
        self.normalized_enabled = None
        self.normalized_squared_sum = 0.0
        self.normalized_element_count = 0
        self.overlap_squared_sum = 0.0
        self.overlap_element_count = 0

    @torch.no_grad()
    def update(
        self,
        prediction,
        target,
        times,
        *,
        normalized_prediction=None,
        normalized_target=None,
    ):
        if (
            prediction.ndim != 5
            or prediction.shape != target.shape
            or any(size < 1 for size in prediction.shape)
            or prediction.shape[2] < 2
        ):
            raise ValueError("Expected matching nonempty tensors [B, C, T>=2, H, W]")
        if prediction.device != target.device:
            raise ValueError("Prediction and target must be on the same device")
        if not prediction.is_floating_point() or not target.is_floating_point():
            raise TypeError("Physical fields must be floating tensors")

        batch, channels, count, height, width = prediction.shape
        shape = (channels, count, height, width)
        if self.shape is not None and shape != self.shape:
            raise ValueError("Use separate metric instances for different grids or horizons")
        if self.channel_names is not None and len(self.channel_names) != channels:
            raise ValueError("channel_names must match the physical channel count")
        if self.relative_floor.numel() not in (1, channels):
            raise ValueError("relative_floor must be scalar or contain one value per channel")

        times = torch.as_tensor(times).detach().to(device="cpu", dtype=torch.float64)
        if times.ndim == 1:
            times = times.unsqueeze(0).expand(batch, -1)
        if times.shape != (batch, count) or not torch.isfinite(times).all():
            raise ValueError("Invalid physical times")
        if not torch.all(times[:, 1:] > times[:, :-1]):
            raise ValueError("Times must be strictly increasing")

        leads = times[:, 1:] - times[:, :1]
        reference = leads[0] if self.lead_times is None else self.lead_times
        if not torch.allclose(
            leads, reference.unsqueeze(0).expand_as(leads),
            rtol=1e-4, atol=0.0,
        ):
            raise ValueError("Samples must have matching physical forecast lead times")

        normalized = normalized_prediction is not None
        if normalized != (normalized_target is not None):
            raise ValueError("Provide both normalized prediction and normalized target")
        if (
            self.normalized_enabled is not None
            and normalized != self.normalized_enabled
        ):
            raise ValueError("Normalized metrics must be supplied consistently")

        normalized_sum = 0.0
        normalized_count = 0
        if normalized:
            if (
                normalized_prediction.shape != prediction.shape
                or normalized_target.shape != prediction.shape
                or normalized_prediction.device != normalized_target.device
            ):
                raise ValueError("Invalid normalized prediction or target")

            difference = (
                normalized_prediction[:, :, 1:].detach().float()
                - normalized_target[:, :, 1:].detach().float()
            )
            normalized_sum = difference.square().sum(dtype=torch.float64).item()
            normalized_count = difference.numel()
            if not math.isfinite(normalized_sum):
                raise FloatingPointError("Nonfinite normalized error")

        predicted = prediction[:, :, 1:].detach().float()
        actual = target[:, :, 1:].detach().float()
        error = predicted - actual
        spatial = (-2, -1)

        squared = error.square().sum(dim=spatial, dtype=torch.float64).cpu()
        absolute = error.abs().sum(dim=spatial, dtype=torch.float64).cpu()
        maximum = error.abs().amax(dim=spatial).cpu().double()
        target_squared = actual.square().sum(
            dim=spatial, dtype=torch.float64
        ).cpu()

        if not all(
            torch.isfinite(value).all()
            for value in (squared, absolute, maximum, target_squared)
        ):
            raise FloatingPointError("Nonfinite physical fields or metric overflow")

        pixels = height * width
        floor = self.relative_floor.expand(channels).reshape(1, channels, 1)
        target_rms = torch.sqrt(target_squared / pixels)
        relative = (
            torch.sqrt(squared / pixels)
            / torch.maximum(target_rms, floor)
        )
        if not torch.isfinite(relative).all():
            raise FloatingPointError("Relative error overflow")

        score = (
            relative.amax(dim=1)
            if self.threshold_reduction == "max"
            else relative.mean(dim=1)
        )
        exceeded = score > self.threshold
        has_exceeded = exceeded.any(dim=1)
        first = exceeded.to(torch.int64).argmax(dim=1)
        histogram = torch.bincount(
            first[has_exceeded], minlength=count - 1
        )

        if self.shape is None:
            self.shape = shape
            self.lead_times = reference.clone()
            self.squared_sum = torch.zeros(
                channels, count - 1, dtype=torch.float64
            )
            self.absolute_sum = torch.zeros_like(self.squared_sum)
            self.maximum = torch.zeros_like(self.squared_sum)
            self.relative_sum = torch.zeros_like(self.squared_sum)
            self.floor_count = torch.zeros(
                channels, count - 1, dtype=torch.int64
            )
            self.first_exceedance_counts = torch.zeros(
                count - 1, dtype=torch.int64
            )

        self.samples += batch
        self.squared_sum += squared.sum(dim=0)
        self.absolute_sum += absolute.sum(dim=0)
        self.maximum = torch.maximum(self.maximum, maximum.amax(dim=0))
        self.relative_sum += relative.sum(dim=0)
        self.floor_count += (target_rms < floor).sum(dim=0)
        self.first_exceedance_counts += histogram
        self.normalized_enabled = normalized
        self.normalized_squared_sum += normalized_sum
        self.normalized_element_count += normalized_count

    def update_overlap(self, squared_error, element_count):
        if type(element_count) is not int or element_count < 0:
            raise ValueError("element_count must be a nonnegative integer")

        value = (
            squared_error.detach().item()
            if isinstance(squared_error, torch.Tensor)
            else float(squared_error)
        )
        if not math.isfinite(value) or value < 0:
            raise ValueError("Overlap squared error must be nonnegative and finite")
        if element_count == 0 and value != 0:
            raise ValueError("Nonzero overlap error requires evaluated elements")

        self.overlap_squared_sum += value
        self.overlap_element_count += element_count

    def compute(self):
        if self.samples == 0:
            raise ValueError("No samples have been evaluated")

        channels, count, height, width = self.shape
        denominator = self.samples * height * width
        rmse = torch.sqrt(self.squared_sum / denominator)
        mae = self.absolute_sum / denominator
        relative = self.relative_sum / self.samples

        channel_results = []
        for index in range(channels):
            name = (
                self.channel_names[index]
                if self.channel_names is not None
                else f"channel_{index}"
            )
            channel_results.append({
                "name": name,
                "rmse": math.sqrt(
                    self.squared_sum[index].sum().item()
                    / (denominator * (count - 1))
                ),
                "mae": mae[index].mean().item(),
                "max_absolute_error": self.maximum[index].max().item(),
                "relative_l2_mean": relative[index].mean().item(),
                "final_rmse": rmse[index, -1].item(),
                "final_relative_l2_mean": relative[index, -1].item(),
                "by_time": {
                    "rmse": rmse[index].tolist(),
                    "mae": mae[index].tolist(),
                    "max_absolute_error": self.maximum[index].tolist(),
                    "relative_l2_mean": relative[index].tolist(),
                    "denominator_floored_count": self.floor_count[index].tolist(),
                },
            })

        histogram = self.first_exceedance_counts
        failed = histogram.sum().item()
        first_time_mean = (
            (histogram * self.lead_times).sum().item() / failed
            if failed else None
        )

        return {
            "sample_count": self.samples,
            "initial_state_excluded": True,
            "lead_times": self.lead_times.tolist(),
            "relative_floor": self.relative_floor.expand(channels).tolist(),
            "normalized_mse": (
                self.normalized_squared_sum / self.normalized_element_count
                if self.normalized_element_count else None
            ),
            "overlap_normalized_mse": (
                self.overlap_squared_sum / self.overlap_element_count
                if self.overlap_element_count else None
            ),
            "channels": channel_results,
            "threshold": {
                "value": self.threshold,
                "channel_reduction": self.threshold_reduction,
                "first_exceedance_counts": histogram.tolist(),
                "first_exceedance_lead_time_mean_among_exceeded": first_time_mean,
                "not_exceeded_count": self.samples - failed,
                "fraction_exceeded_by_end": failed / self.samples,
                "fraction_without_prior_exceedance_by_time": (
                    1.0 - histogram.cumsum(0).double() / self.samples
                ).tolist(),
                "evaluated_horizon": self.lead_times[-1].item(),
            },
        }
