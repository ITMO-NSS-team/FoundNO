from dataclasses import dataclass

import torch
from torch import nn

from muno.agents.spatial_agents.spatial_partition import (
    SpatialLayout,
    SpatialPartitionAgent,
)
from muno.agents.spatial_agents.spatial_communication import (
    NeighborContext,
    SpatialCommunication,
    fixed_consensus,
)


def clear_grid_cache(module):
    from neuralop.layers.embeddings import GridEmbedding2D, GridEmbeddingND

    for child in module.modules():
        if isinstance(child, (GridEmbedding2D, GridEmbeddingND)):
            child._grid = None
            child._res = None


class TaskOperator(nn.Module):
    def __init__(self, lifting, core, projection):
        super().__init__()
        if not isinstance(lifting, nn.Module) or not isinstance(projection, nn.Module):
            raise TypeError("lifting and projection must be nn.Module")
        if core is not None and not isinstance(core, nn.Module):
            raise TypeError("core must be nn.Module or None")

        self.lifting = lifting
        self.core = core
        self.projection = projection
        clear_grid_cache(self)

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        clear_grid_cache(self)
        return self

    def forward(self, x, *, core=None):
        if core is not None and self.core is not None:
            raise ValueError("The operator already owns a core")
        active_core = self.core if core is None else core
        if active_core is None:
            raise ValueError("An external core is required")
        return self.projection(active_core(self.lifting(x)))


@dataclass(frozen=True)
class AgentState:
    observation: torch.Tensor
    prediction: torch.Tensor


@dataclass(frozen=True)
class RoundStatistics:
    round_index: int
    message_count: int
    payload_bytes: int


@dataclass(frozen=True)
class SpatialSystemOutput:
    prediction: torch.Tensor
    local_predictions: tuple[torch.Tensor, ...]
    layout: SpatialLayout
    rounds: tuple[RoundStatistics, ...]
    history: tuple[torch.Tensor, ...]


class LocalOperatorAgent:
    def __init__(self, patch):
        self.patch = patch

    def initialize(self, observation, operator, out_channels):
        prediction = operator(observation)

        if (
            prediction.ndim != observation.ndim
            or prediction.shape[0] != observation.shape[0]
            or prediction.shape[1] != out_channels
            or prediction.shape[2:] != observation.shape[2:]
        ):
            raise ValueError(
                "Local operator must preserve batch, time and spatial axes"
            )

        return AgentState(observation, prediction)

    def update(self, state, context, corrector):
        prediction = corrector(
            state.observation,
            state.prediction,
            context,
        )

        return AgentState(state.observation, prediction)


class LearnedCorrection(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        hidden_channels,
        scale,
    ):
        super().__init__()

        self.scale = scale

        self.network = nn.Sequential(
            nn.Conv3d(
                in_channels + 2 * out_channels + 1,
                hidden_channels,
                kernel_size=3,
                padding=1,
                padding_mode="replicate",
            ),
            nn.GELU(),
            nn.Conv3d(
                hidden_channels,
                hidden_channels,
                kernel_size=3,
                padding=1,
                padding_mode="replicate",
            ),
            nn.GELU(),
            nn.Conv3d(
                hidden_channels,
                out_channels,
                kernel_size=1,
            ),
        )

        # Initially preserve the pretrained operator prediction.
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, observation, prediction, context):
        mask = context.mask.to(prediction.dtype).expand(
            prediction.shape[0],
            1,
            *prediction.shape[2:],
        )

        features = torch.cat(
            (
                observation.to(prediction.dtype),
                prediction,
                context.mean - prediction,
                mask,
            ),
            dim=1,
        )

        if prediction.ndim == 4:
            correction = self.network(
                features.unsqueeze(2)
            ).squeeze(2)
        else:
            correction = self.network(features)

        return prediction + self.scale * correction


class SpatialAgentSystem(nn.Module):
    MODES = {
        "independent",
        "consensus",
        "learned",
        "local",
    }

    def __init__(
        self,
        operator,
        in_channels,
        out_channels,
        *,
        grid=(2, 2),
        halo=4,
        periodic,
        hidden_channels=16,
        correction_scale=1.0,
        train_operator=False,
    ):
        super().__init__()

        if not isinstance(operator, nn.Module):
            raise TypeError(
                "operator must be a torch.nn.Module"
            )

        if any(
            type(n) is not int or n < 1
            for n in (
                in_channels,
                out_channels,
                hidden_channels,
            )
        ):
            raise ValueError(
                "Channel counts must be positive integers"
            )

        if not 0.0 < correction_scale <= 1.0:
            raise ValueError(
                "correction_scale must be in (0, 1]"
            )

        self.operator = operator
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.partitioner = SpatialPartitionAgent(
            grid=grid,
            halo=halo,
            periodic=periodic,
        )

        self.corrector = LearnedCorrection(
            in_channels,
            out_channels,
            hidden_channels,
            correction_scale,
        )

        self.layout = None
        self.agents = ()
        self.communication = None

        self.set_operator_trainable(train_operator)

    def set_operator_trainable(self, enabled):
        if type(enabled) is not bool:
            raise TypeError("enabled must be bool")

        self._operator_trainable = enabled
        self.operator.requires_grad_(enabled)
        self.operator.train(self.training and enabled)

        return self

    def train(self, mode=True):
        super().train(mode)

        if not self._operator_trainable:
            self.operator.eval()

        return self

    def predict_operator(self, x, *, core=None):
        if core is None:
            return self.operator(x)
        if not isinstance(self.operator, TaskOperator):
            raise TypeError("External core requires TaskOperator")
        return self.operator(x, core=core)

    def _prepare_layout(self, x):
        if (
            self.layout is None
            or self.layout.shape != tuple(x.shape[-2:])
        ):
            self.layout = self.partitioner.build_layout(
                *x.shape[-2:]
            )

            self.agents = tuple(
                LocalOperatorAgent(patch)
                for patch in self.layout.patches
            )

            self.communication = SpatialCommunication(
                self.layout
            )
            self.communication.train(self.training)

        if self.communication.count_0.device != x.device:
            self.communication.to(x.device)

    @staticmethod
    def _local_context(prediction):
        count = torch.zeros(
            (1,) * (prediction.ndim - 2)
            + prediction.shape[-2:],
            dtype=torch.long,
            device=prediction.device,
        )

        return NeighborContext(prediction, count)

    def forward(
        self,
        x,
        *,
        mode="learned",
        rounds=1,
        relaxation=1.0,
        record_history=False,
        core=None,
    ):
        if mode not in self.MODES:
            raise ValueError(f"Unknown mode: {mode}")

        if type(rounds) is not int or rounds < 0:
            raise ValueError(
                "rounds must be a non-negative integer"
            )

        if not 0.0 <= relaxation <= 1.0:
            raise ValueError(
                "relaxation must be between 0 and 1"
            )

        if (
            x.ndim not in (4, 5)
            or not x.is_floating_point()
            or x.shape[1] != self.in_channels
        ):
            raise ValueError(
                "Invalid input shape, channel count or dtype"
            )

        self._prepare_layout(x)

        observations = self.partitioner.extract(
            x,
            self.layout,
        )

        def apply_operator(observation):
            return self.predict_operator(observation, core=core)

        states = [
            agent.initialize(
                observation,
                apply_operator,
                self.out_channels,
            )
            for agent, observation in zip(
                self.agents,
                observations,
            )
        ]

        history = []
        statistics = []

        if record_history:
            history.append(
                self.partitioner.assemble(
                    [state.prediction for state in states],
                    self.layout,
                ).detach()
            )

        effective_rounds = (
            0 if mode == "independent" else rounds
        )

        for round_index in range(effective_rounds):
            predictions = [
                state.prediction for state in states
            ]

            if mode == "local":
                contexts = [
                    self._local_context(prediction)
                    for prediction in predictions
                ]

                statistics.append(
                    RoundStatistics(round_index, 0, 0)
                )
            else:
                exchange = self.communication(
                    predictions,
                    round_index,
                )

                contexts = exchange.contexts

                statistics.append(
                    RoundStatistics(
                        round_index,
                        exchange.message_count,
                        exchange.payload_bytes,
                    )
                )

            # All updates use contexts from the same previous round.
            if mode == "consensus":
                updated = fixed_consensus(
                    predictions,
                    contexts,
                    relaxation,
                )

                states = [
                    AgentState(
                        state.observation,
                        prediction,
                    )
                    for state, prediction in zip(
                        states,
                        updated,
                    )
                ]
            else:
                states = [
                    agent.update(
                        state,
                        context,
                        self.corrector,
                    )
                    for agent, state, context in zip(
                        self.agents,
                        states,
                        contexts,
                    )
                ]

            if record_history:
                history.append(
                    self.partitioner.assemble(
                        [
                            state.prediction
                            for state in states
                        ],
                        self.layout,
                    ).detach()
                )

        predictions = tuple(
            state.prediction for state in states
        )

        return SpatialSystemOutput(
            prediction=self.partitioner.assemble(
                predictions,
                self.layout,
            ),
            local_predictions=predictions,
            layout=self.layout,
            rounds=tuple(statistics),
            history=tuple(history),
        )
