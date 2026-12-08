from dataclasses import dataclass

import torch

from muno.agents.temporal_agents.temporal_partition import TemporalConnection


@dataclass(frozen=True)
class TemporalMessage:
    sender_id: int
    receiver_id: int
    states: torch.Tensor
    times: torch.Tensor

    @property
    def initial_state(self):
        return self.states[:, :, 0]

    @property
    def payload_bytes(self):
        return (
            self.states.numel() * self.states.element_size()
            + self.times.numel() * self.times.element_size()
        )


@dataclass(frozen=True)
class TemporalContext:
    values: torch.Tensor
    mask: torch.Tensor


def _prediction_times(prediction, times):
    if prediction.ndim != 5 or not prediction.is_floating_point():
        raise ValueError("Expected physical predictions [B, C, T, H, W]")

    times = torch.as_tensor(times, device=prediction.device, dtype=torch.float64)
    if times.ndim == 1:
        times = times.unsqueeze(0).expand(prediction.shape[0], -1)

    if times.shape != (prediction.shape[0], prediction.shape[2]):
        raise ValueError("Times must match the prediction batch and time dimensions")
    if not torch.isfinite(times).all():
        raise ValueError("Times must be finite")
    if not torch.all(times[:, 1:] > times[:, :-1]):
        raise ValueError("Times must be strictly increasing")

    return times


class TemporalCommunication:
    def __init__(self, mode="overlap_messages"):
        if mode not in ("state_only", "overlap_messages"):
            raise ValueError("Mode must be state_only or overlap_messages")
        self.mode = mode

    def send(
        self,
        prediction,
        times,
        connection: TemporalConnection,
        *,
        detach=False,
    ):
        times = _prediction_times(prediction, times)
        sender = connection.sender_slice
        receiver = connection.receiver_slice

        if (
            sender.step not in (None, 1)
            or receiver.step not in (None, 1)
            or sender.start is None
            or sender.stop is None
            or not 0 <= sender.start < sender.stop <= prediction.shape[2]
            or receiver.start != 0
            or receiver.stop != sender.stop - sender.start
        ):
            raise ValueError("Invalid temporal connection slices")

        stop = (
            sender.start + 1
            if self.mode == "state_only"
            else sender.stop
        )
        states = prediction[:, :, sender.start:stop]
        message_times = times[:, sender.start:stop]

        if detach:
            states = states.detach()
            message_times = message_times.detach()

        return TemporalMessage(
            sender_id=connection.sender_id,
            receiver_id=connection.receiver_id,
            states=states,
            times=message_times,
        )

    def receive(
        self,
        prediction,
        times,
        *,
        receiver_id,
        message=None,
    ):
        times = _prediction_times(prediction, times)
        mask = prediction.new_zeros(
            prediction.shape[0], 1, prediction.shape[2], 1, 1
        )

        if message is None:
            return TemporalContext(values=prediction, mask=mask)
        if message.receiver_id != receiver_id:
            raise ValueError("Message is addressed to another temporal agent")

        states = message.states.to(
            device=prediction.device, dtype=prediction.dtype
        )
        if (
            states.ndim != 5
            or states.shape[:2] != prediction.shape[:2]
            or states.shape[3:] != prediction.shape[3:]
        ):
            raise ValueError(
                "Message and receiver must use the same physical state grid"
            )

        count = states.shape[2]
        if not 1 <= count <= prediction.shape[2]:
            raise ValueError("Message overlap exceeds the receiver block")

        message_times = _prediction_times(states, message.times)
        if not torch.equal(message_times, times[:, :count]):
            raise ValueError(
                "Message and receiver times must refer to identical frames"
            )

        if self.mode == "state_only" or count == 1:
            return TemporalContext(values=prediction, mask=mask)

        values = torch.cat(
            (
                prediction[:, :, :1],
                states[:, :, 1:],
                prediction[:, :, count:],
            ),
            dim=2,
        )
        mask[:, :, 1:count] = 1

        return TemporalContext(values=values, mask=mask)
