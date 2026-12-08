import math
from dataclasses import dataclass

import torch
from torch import nn

from muno.agents.temporal_agents.temporal_communication import TemporalCommunication
from muno.agents.temporal_agents.temporal_operator import TemporalOperator
from muno.agents.temporal_agents.temporal_partition import (
    TemporalLayout,
    TemporalPartitionAgent,
)


class TemporalCorrector(nn.Module):
    def __init__(self, in_channels, state_channels, hidden_channels):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv3d(
                in_channels + 2 * state_channels + 3,
                hidden_channels, 3, padding=1, padding_mode="replicate",
            ),
            nn.GELU(),
            nn.Conv3d(
                hidden_channels, hidden_channels, 3,
                padding=1, padding_mode="replicate",
            ),
            nn.GELU(),
            nn.Conv3d(hidden_channels, state_channels, 1),
        )
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(
        self, inputs, prediction, difference, message_mask, lead_time, valid_mask
    ):
        shape = (
            prediction.shape[0], 1, prediction.shape[2],
            *prediction.shape[3:],
        )
        features = torch.cat(
            (
                inputs,
                prediction,
                difference,
                message_mask.expand(shape),
                lead_time.expand(shape),
                valid_mask.expand(shape),
            ),
            dim=1,
        )
        return self.network(features)


@dataclass(frozen=True)
class TemporalSystemOutput:
    prediction: torch.Tensor
    times: torch.Tensor
    layout: TemporalLayout
    block_predictions: tuple[torch.Tensor, ...]
    overlap_squared_error: torch.Tensor
    overlap_element_count: int
    message_count: int
    message_bytes: int
    operator_calls: int
    correction_calls: int

    @property
    def overlap_mse(self):
        if self.overlap_element_count == 0:
            return self.overlap_squared_error
        return self.overlap_squared_error / self.overlap_element_count


class TemporalAgentSystem(nn.Module):
    def __init__(
        self,
        operator: TemporalOperator,
        *,
        overlap_steps=0,
        hidden_channels=16,
        correction_scale=1.0,
    ):
        super().__init__()
        if not isinstance(operator, TemporalOperator):
            raise TypeError("operator must be TemporalOperator")
        if type(hidden_channels) is not int or hidden_channels < 1:
            raise ValueError("hidden_channels must be a positive integer")
        if not math.isfinite(correction_scale) or correction_scale < 0:
            raise ValueError("correction_scale must be nonnegative and finite")

        self.operator = operator
        self.partitioner = TemporalPartitionAgent(
            operator.block_steps, overlap_steps
        )
        self.corrector = TemporalCorrector(
            operator.in_channels, operator.state_channels, hidden_channels
        )
        self.correction_scale = float(correction_scale)

    def _prepare_times(self, initial_state, times):
        if (
            initial_state.ndim != 4
            or initial_state.shape[1] != self.operator.state_channels
            or not initial_state.is_floating_point()
        ):
            raise ValueError("Expected physical initial state [B, C, H, W]")

        times = torch.as_tensor(
            times, device=initial_state.device, dtype=torch.float64
        )
        if times.ndim == 1:
            times = times.unsqueeze(0).expand(initial_state.shape[0], -1)
        if (
            times.ndim != 2
            or times.shape[0] != initial_state.shape[0]
            or times.shape[1] < 2
        ):
            raise ValueError("Expected at least two times for each batch sample")
        if not torch.isfinite(times).all():
            raise ValueError("Times must be finite")

        steps = times[:, 1:] - times[:, :-1]
        if not torch.all(steps > 0) or not torch.allclose(
            steps, torch.full_like(steps, self.operator.time_step),
            rtol=1e-4, atol=0.0,
        ):
            raise ValueError("Trajectory times disagree with the operator time_step")

        layout = self.partitioner.build(times.shape[1] - 1)
        missing = layout.blocks[-1].model_stop - times.shape[1]
        if missing:
            offsets = torch.arange(
                1, missing + 1, device=times.device, dtype=times.dtype
            )
            extension = times[:, -1:] + offsets * self.operator.time_step
            model_times = torch.cat((times, extension), dim=1)
        else:
            model_times = times

        return times, model_times, layout

    def forward(
        self,
        initial_state,
        times,
        *,
        static_fields=None,
        constants=None,
        mode="overlap_messages",
        rounds=1,
        apply_correction=True,
        detach_every=None,
        core=None,
    ):
        if type(rounds) is not int or rounds < 0:
            raise ValueError("rounds must be a nonnegative integer")
        if type(apply_correction) is not bool:
            raise TypeError("apply_correction must be bool")
        if apply_correction and rounds == 0:
            raise ValueError("Correction requires at least one round")
        if detach_every is not None and (
            type(detach_every) is not int or detach_every < 1
        ):
            raise ValueError("detach_every must be a positive integer or None")

        communication = TemporalCommunication(mode)
        times, model_times, layout = self._prepare_times(initial_state, times)
        predictions = []
        owned_parts = []
        message = None
        message_bytes = 0
        correction_calls = 0
        overlap_sum = initial_state.new_zeros((), dtype=torch.float32)
        overlap_count = 0

        for block in layout.blocks:
            block_times = model_times[:, block.model_slice]
            state = initial_state if message is None else message.initial_state

            prediction, operator_input = self.operator(
                state,
                block_times,
                static_fields=static_fields,
                constants=constants,
                core=core,
                return_inputs=True,
            )

            if apply_correction:
                count = prediction.shape[2]
                valid_mask = prediction.new_zeros(1, 1, count, 1, 1)
                valid_mask[:, :, block.valid_local_slice] = 1
                lead_time = (
                    (block_times - block_times[:, :1])
                    / (self.operator.block_steps * self.operator.time_step)
                ).to(prediction.dtype).reshape(
                    prediction.shape[0], 1, count, 1, 1
                )

                for _ in range(rounds):
                    context = communication.receive(
                        prediction,
                        block_times,
                        receiver_id=block.agent_id,
                        message=message,
                    )
                    normalized = self.operator.normalize_states(prediction)
                    difference = (
                        self.operator.normalize_states(context.values) - normalized
                    ) * context.mask

                    correction = self.corrector(
                        operator_input,
                        normalized,
                        difference,
                        context.mask,
                        lead_time,
                        valid_mask,
                    )
                    updated = self.operator.denormalize_states(
                        normalized + self.correction_scale * correction
                    )
                    prediction = torch.cat(
                        (state.unsqueeze(2), updated[:, :, 1:]),
                        dim=2,
                    )
                    correction_calls += 1

            if block.agent_id > 0:
                connection = layout.connections[block.agent_id - 1]
                previous = predictions[-1]
                if (
                    detach_every is not None
                    and block.agent_id % detach_every == 0
                ):
                    previous = previous.detach()

                previous = previous[:, :, connection.sender_slice][:, :, 1:]
                current = prediction[:, :, connection.receiver_slice][:, :, 1:]
                if current.shape[2] > 0:
                    difference = (
                        self.operator.normalize_states(current)
                        - self.operator.normalize_states(previous)
                    ).float()
                    overlap_sum = overlap_sum + difference.square().sum()
                    overlap_count += difference.numel()

            predictions.append(prediction)
            owned_parts.append(prediction[:, :, block.owned_local_slice])

            if block.agent_id < len(layout.connections):
                detach = (
                    detach_every is not None
                    and (block.agent_id + 1) % detach_every == 0
                )
                message = communication.send(
                    prediction,
                    block_times,
                    layout.connections[block.agent_id],
                    detach=detach,
                )
                message_bytes += message.payload_bytes

        return TemporalSystemOutput(
            prediction=torch.cat(owned_parts, dim=2),
            times=times,
            layout=layout,
            block_predictions=tuple(predictions),
            overlap_squared_error=overlap_sum,
            overlap_element_count=overlap_count,
            message_count=len(layout.connections),
            message_bytes=message_bytes,
            operator_calls=len(layout.blocks),
            correction_calls=correction_calls,
        )
