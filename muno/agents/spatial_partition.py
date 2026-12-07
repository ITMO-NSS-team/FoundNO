from dataclasses import dataclass
from typing import Sequence

import torch


@dataclass(frozen=True)
class SpatialPatch:
    agent_id: int
    row: int
    col: int
    core_bounds: tuple[int, int, int, int]
    read_bounds: tuple[int, int, int, int]
    y_indices: tuple[int, ...]
    x_indices: tuple[int, ...]

    @property
    def input_shape(self):
        return len(self.y_indices), len(self.x_indices)

    def select_core(self, prediction):
        if tuple(prediction.shape[-2:]) != self.input_shape:
            raise ValueError(
                "Prediction must preserve the patch spatial shape"
            )

        y0, y1, x0, x1 = self.core_bounds
        ry0, _, rx0, _ = self.read_bounds

        return prediction[
            ...,
            y0 - ry0:y1 - ry0,
            x0 - rx0:x1 - rx0,
        ]


@dataclass(frozen=True)
class SpatialLayout:
    shape: tuple[int, int]
    grid: tuple[int, int]
    periodic: tuple[bool, bool]
    halo: int
    patches: tuple[SpatialPatch, ...]


@dataclass(frozen=True)
class SpatialConnection:
    sender_id: int
    receiver_id: int
    sender_y: tuple[int, ...]
    sender_x: tuple[int, ...]
    receiver_y: tuple[int, ...]
    receiver_x: tuple[int, ...]

    @property
    def spatial_size(self):
        return len(self.receiver_y) * len(self.receiver_x)


def _axis_overlap(sender_indices, receiver_indices):
    sender_positions = {
        global_index: local_index
        for local_index, global_index in enumerate(sender_indices)
    }

    sender_local = []
    receiver_local = []

    for local_index, global_index in enumerate(receiver_indices):
        if global_index in sender_positions:
            sender_local.append(sender_positions[global_index])
            receiver_local.append(local_index)

    return tuple(sender_local), tuple(receiver_local)


def build_overlap_connections(layout):
    """Connect distinct agents whose observed spatial regions overlap."""
    connections = []

    for receiver in layout.patches:
        for sender in layout.patches:
            if sender.agent_id == receiver.agent_id:
                continue

            sender_y, receiver_y = _axis_overlap(
                sender.y_indices,
                receiver.y_indices,
            )
            sender_x, receiver_x = _axis_overlap(
                sender.x_indices,
                receiver.x_indices,
            )

            if receiver_y and receiver_x:
                connections.append(
                    SpatialConnection(
                        sender_id=sender.agent_id,
                        receiver_id=receiver.agent_id,
                        sender_y=sender_y,
                        sender_x=sender_x,
                        receiver_y=receiver_y,
                        receiver_x=receiver_x,
                    )
                )

    return tuple(connections)


class SpatialPartitionAgent:
    """Partition the last two axes; preserve batch, channels and time."""

    def __init__(self, grid=(2, 2), halo=4, *, periodic):
        if len(grid) != 2 or any(
            type(n) is not int or n < 1 for n in grid
        ):
            raise ValueError("grid must contain two positive integers")

        if type(halo) is not int or halo < 0:
            raise ValueError("halo must be a non-negative integer")

        if len(periodic) != 2 or any(
            type(flag) is not bool for flag in periodic
        ):
            raise ValueError("periodic must contain two booleans")

        self.grid = tuple(grid)
        self.halo = halo
        self.periodic = tuple(periodic)

    def _axis_region(self, start, stop, size, periodic):
        # A region covering the entire axis needs no duplicated halo.
        if start == 0 and stop == size:
            return 0, size, tuple(range(size))

        read_start = start - self.halo
        read_stop = stop + self.halo

        if periodic:
            if read_stop - read_start > size:
                raise ValueError(
                    "Periodic patch repeats spatial points; reduce halo"
                )

            indices = tuple(
                i % size for i in range(read_start, read_stop)
            )
        else:
            read_start = max(0, read_start)
            read_stop = min(size, read_stop)
            indices = tuple(range(read_start, read_stop))

        return read_start, read_stop, indices

    def build_layout(self, height, width):
        if any(
            type(n) is not int or n < 1
            for n in (height, width)
        ):
            raise ValueError(
                "Spatial dimensions must be positive integers"
            )

        rows, cols = self.grid

        if rows > height or cols > width:
            raise ValueError("Partition would contain empty regions")

        patches = []

        for row in range(rows):
            y0 = row * height // rows
            y1 = (row + 1) * height // rows

            ry0, ry1, ys = self._axis_region(
                y0,
                y1,
                height,
                self.periodic[0],
            )

            for col in range(cols):
                x0 = col * width // cols
                x1 = (col + 1) * width // cols

                rx0, rx1, xs = self._axis_region(
                    x0,
                    x1,
                    width,
                    self.periodic[1],
                )

                patches.append(
                    SpatialPatch(
                        agent_id=row * cols + col,
                        row=row,
                        col=col,
                        core_bounds=(y0, y1, x0, x1),
                        read_bounds=(ry0, ry1, rx0, rx1),
                        y_indices=ys,
                        x_indices=xs,
                    )
                )

        return SpatialLayout(
            shape=(height, width),
            grid=self.grid,
            periodic=self.periodic,
            halo=self.halo,
            patches=tuple(patches),
        )

    def extract(self, x, layout):
        if x.ndim not in (4, 5):
            raise ValueError(
                "Expected [B, C, H, W] or [B, C, T, H, W]"
            )

        if tuple(x.shape[-2:]) != layout.shape:
            raise ValueError(
                "Tensor spatial shape does not match layout"
            )

        inputs = []

        for patch in layout.patches:
            ys = torch.tensor(
                patch.y_indices,
                dtype=torch.long,
                device=x.device,
            )
            xs = torch.tensor(
                patch.x_indices,
                dtype=torch.long,
                device=x.device,
            )

            inputs.append(
                x.index_select(-2, ys).index_select(-1, xs)
            )

        return inputs

    def partition(self, x):
        if x.ndim not in (4, 5):
            raise ValueError(
                "Expected [B, C, H, W] or [B, C, T, H, W]"
            )

        layout = self.build_layout(*x.shape[-2:])
        return layout, self.extract(x, layout)

    def assemble(
        self,
        predictions: Sequence[torch.Tensor],
        layout,
    ):
        rows, cols = layout.grid

        if len(predictions) != len(layout.patches):
            raise ValueError(
                "Expected exactly one prediction per agent"
            )

        cores = [
            patch.select_core(prediction)
            for patch, prediction in zip(
                layout.patches,
                predictions,
            )
        ]

        return torch.cat(
            [
                torch.cat(
                    cores[row * cols:(row + 1) * cols],
                    dim=-1,
                )
                for row in range(rows)
            ],
            dim=-2,
        )
