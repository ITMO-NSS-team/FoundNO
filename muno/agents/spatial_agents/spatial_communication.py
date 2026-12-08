from dataclasses import dataclass
from typing import Sequence

import torch
from torch import nn

from muno.agents.spatial_agents.spatial_partition import (
    SpatialConnection,
    SpatialLayout,
    build_overlap_connections,
)


@dataclass(frozen=True)
class PredictionMessage:
    connection: SpatialConnection
    round_index: int
    values: torch.Tensor


@dataclass(frozen=True)
class NeighborContext:
    mean: torch.Tensor
    count: torch.Tensor

    @property
    def mask(self):
        return self.count > 0


@dataclass(frozen=True)
class ExchangeResult:
    contexts: tuple[NeighborContext, ...]
    message_count: int
    payload_bytes: int


class _SpatialRoute(nn.Module):
    def __init__(self, connection, layout):
        super().__init__()

        self.connection = connection

        sender_width = (
            layout.patches[connection.sender_id].input_shape[1]
        )
        receiver_width = (
            layout.patches[connection.receiver_id].input_shape[1]
        )

        self.register_buffer(
            "sender_positions",
            self._positions(
                connection.sender_y,
                connection.sender_x,
                sender_width,
            ),
            persistent=False,
        )
        self.register_buffer(
            "receiver_positions",
            self._positions(
                connection.receiver_y,
                connection.receiver_x,
                receiver_width,
            ),
            persistent=False,
        )

    @staticmethod
    def _positions(ys, xs, width):
        ys = torch.tensor(ys, dtype=torch.long)
        xs = torch.tensor(xs, dtype=torch.long)

        return (
            ys[:, None] * width + xs[None, :]
        ).reshape(-1)

    def make_message(self, predictions, round_index):
        prediction = predictions[self.connection.sender_id]

        values = prediction.flatten(-2).index_select(
            -1,
            self.sender_positions,
        )

        return PredictionMessage(
            connection=self.connection,
            round_index=round_index,
            values=values,
        )


class SpatialCommunication(nn.Module):
    """Exchange predictions at matching points in one synchronous round."""

    def __init__(self, layout: SpatialLayout):
        super().__init__()

        self.layout = layout

        self.routes = nn.ModuleList(
            [
                _SpatialRoute(connection, layout)
                for connection in build_overlap_connections(layout)
            ]
        )

        counts = [
            torch.zeros(
                patch.input_shape[0] * patch.input_shape[1],
                dtype=torch.long,
            )
            for patch in layout.patches
        ]

        for route in self.routes:
            counts[route.connection.receiver_id].index_add_(
                0,
                route.receiver_positions,
                torch.ones_like(route.receiver_positions),
            )

        for agent_id, count in enumerate(counts):
            self.register_buffer(
                f"count_{agent_id}",
                count,
                persistent=False,
            )

    def _validate(self, predictions, round_index):
        if type(round_index) is not int or round_index < 0:
            raise ValueError(
                "round_index must be a non-negative integer"
            )

        if len(predictions) != len(self.layout.patches):
            raise ValueError("Expected one prediction per agent")

        reference = predictions[0]

        if (
            reference.ndim not in (4, 5)
            or not reference.is_floating_point()
        ):
            raise ValueError(
                "Predictions must be floating tensors "
                "[B,C,H,W] or [B,C,T,H,W]"
            )

        if self.count_0.device != reference.device:
            raise ValueError(
                "Move SpatialCommunication to the prediction device"
            )

        for patch, prediction in zip(
            self.layout.patches,
            predictions,
        ):
            if (
                prediction.shape[:-2] != reference.shape[:-2]
                or tuple(prediction.shape[-2:]) != patch.input_shape
                or prediction.device != reference.device
                or prediction.dtype != reference.dtype
            ):
                raise ValueError(
                    "Incompatible prediction shapes, devices or dtypes"
                )

    def forward(
        self,
        predictions: Sequence[torch.Tensor],
        round_index=0,
    ):
        self._validate(predictions, round_index)

        # Accumulate in float32 for reduced-precision predictions.
        accumulation_dtype = (
            torch.float32
            if predictions[0].dtype in (
                torch.float16,
                torch.bfloat16,
            )
            else predictions[0].dtype
        )

        sums = [
            torch.zeros(
                prediction.flatten(-2).shape,
                dtype=accumulation_dtype,
                device=prediction.device,
            )
            for prediction in predictions
        ]

        message_count = 0
        payload_bytes = 0

        for route in self.routes:
            message = route.make_message(
                predictions,
                round_index,
            )
            receiver_id = message.connection.receiver_id

            sums[receiver_id] = sums[receiver_id].index_add(
                -1,
                route.receiver_positions,
                message.values.to(accumulation_dtype),
            )

            message_count += 1
            payload_bytes += (
                message.values.numel()
                * message.values.element_size()
            )

        contexts = []

        for agent_id, prediction in enumerate(predictions):
            height, width = prediction.shape[-2:]

            count = getattr(
                self,
                f"count_{agent_id}",
            ).reshape(
                (1,) * (prediction.ndim - 2)
                + (height, width)
            )

            mean = (
                sums[agent_id].reshape(prediction.shape)
                / count.clamp_min(1)
            )

            mean = torch.where(
                count > 0,
                mean,
                prediction.to(accumulation_dtype),
            )

            contexts.append(
                NeighborContext(
                    mean=mean.to(prediction.dtype),
                    count=count,
                )
            )

        return ExchangeResult(
            contexts=tuple(contexts),
            message_count=message_count,
            payload_bytes=payload_bytes,
        )


def fixed_consensus(
    predictions,
    contexts,
    relaxation=1.0,
):
    """Average own and neighboring predictions, with optional relaxation."""
    if not 0.0 <= relaxation <= 1.0:
        raise ValueError(
            "relaxation must be between 0 and 1"
        )

    if len(predictions) != len(contexts):
        raise ValueError(
            "Expected one context per prediction"
        )

    updated = []

    for prediction, context in zip(
        predictions,
        contexts,
    ):
        count = context.count.to(prediction.dtype)
        neighbor_weight = count / (count + 1)

        updated.append(
            prediction
            + relaxation
            * neighbor_weight
            * (context.mean - prediction)
        )

    return updated
