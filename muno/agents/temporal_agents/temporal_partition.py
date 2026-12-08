from dataclasses import dataclass


@dataclass(frozen=True)
class TemporalBlock:
    agent_id: int
    start: int
    model_stop: int
    valid_stop: int
    owned_stop: int

    @property
    def model_slice(self):
        return slice(self.start, self.model_stop)

    @property
    def valid_slice(self):
        return slice(self.start, self.valid_stop)

    @property
    def owned_slice(self):
        return slice(self.start, self.owned_stop)

    @property
    def valid_local_slice(self):
        return slice(0, self.valid_stop - self.start)

    @property
    def owned_local_slice(self):
        return slice(0, self.owned_stop - self.start)


@dataclass(frozen=True)
class TemporalConnection:
    sender_id: int
    receiver_id: int
    sender_slice: slice
    receiver_slice: slice


@dataclass(frozen=True)
class TemporalLayout:
    num_steps: int
    block_steps: int
    overlap_steps: int
    blocks: tuple[TemporalBlock, ...]
    connections: tuple[TemporalConnection, ...]

    @property
    def num_states(self):
        return self.num_steps + 1

    @property
    def stride(self):
        return self.block_steps - self.overlap_steps


class TemporalPartitionAgent:
    """Partition time indices; all slice stops are exclusive."""

    def __init__(self, block_steps: int, overlap_steps: int = 0):
        if type(block_steps) is not int or type(overlap_steps) is not int:
            raise TypeError("block_steps and overlap_steps must be integers")
        if block_steps < 1:
            raise ValueError("block_steps must be positive")
        if not 0 <= overlap_steps < block_steps:
            raise ValueError("Expected 0 <= overlap_steps < block_steps")

        self.block_steps = block_steps
        self.overlap_steps = overlap_steps

    def build(self, num_steps: int) -> TemporalLayout:
        if type(num_steps) is not int:
            raise TypeError("num_steps must be an integer")
        if num_steps < 1:
            raise ValueError("num_steps must be positive")

        stride = self.block_steps - self.overlap_steps
        starts = [0]
        while starts[-1] + self.block_steps < num_steps:
            starts.append(starts[-1] + stride)

        blocks = []
        for agent_id, start in enumerate(starts):
            model_stop = start + self.block_steps + 1
            valid_stop = min(model_stop, num_steps + 1)
            owned_stop = (
                starts[agent_id + 1]
                if agent_id + 1 < len(starts)
                else num_steps + 1
            )
            blocks.append(
                TemporalBlock(
                    agent_id=agent_id,
                    start=start,
                    model_stop=model_stop,
                    valid_stop=valid_stop,
                    owned_stop=owned_stop,
                )
            )

        connections = []
        for sender, receiver in zip(blocks, blocks[1:]):
            overlap_stop = min(sender.valid_stop, receiver.valid_stop)
            connections.append(
                TemporalConnection(
                    sender_id=sender.agent_id,
                    receiver_id=receiver.agent_id,
                    sender_slice=slice(
                        receiver.start - sender.start,
                        overlap_stop - sender.start,
                    ),
                    receiver_slice=slice(0, overlap_stop - receiver.start),
                )
            )

        return TemporalLayout(
            num_steps=num_steps,
            block_steps=self.block_steps,
            overlap_steps=self.overlap_steps,
            blocks=tuple(blocks),
            connections=tuple(connections),
        )
