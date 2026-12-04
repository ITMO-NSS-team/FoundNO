"""Замороженный base-predictor и обучаемая вспомогательная голова.

По техзаданию (``plans/MUNO_correlated_UQ_coding_spec.tex``) базовая модель
``G_0(a) = projection(core(lifting(a)))`` замораживается и не меняется, а
неопределённость предсказывает отдельная вспомогательная ветвь::

    H_ϑ(z) = P_2( P_1( F_ψ0( L_φ(z) ) ) )

где ``L_φ`` (lifting), ``P_1`` (projection_1), ``P_2`` (projection_2) обучаются,
а ``F_ψ0`` (ядро MUNO) разделяется с базовым predictor-ом и заморожено
(``requires_grad=False``, ``eval`` mode). Выход ``P_2``: один канал ``E(x)`` у
UQNO, ``K·C`` каналов (``K`` направлений) у NPPC.
"""
from __future__ import annotations

import torch
from torch import nn

from neuralop.layers.channel_mlp import ChannelMLP

from muno.utils.model_factory import _infer_in_channels, _infer_out_channels


class PosthocUncertaintyHead(nn.Module):
    """Обучаемая голова ``P_2(P_1(F_ψ0(L_φ(z))))`` вокруг замороженного ядра.

    В ``forward`` ядро вызывается напрямую (``self.core(z)``): оно уже в
    ``eval`` mode с ``requires_grad=False``, поэтому его параметры и буферы
    (BatchNorm running statistics и т.п.) не меняются при обучении головы.
    """

    def __init__(
        self,
        lifting: nn.Module,
        core: nn.Module,
        projection_1: nn.Module,
        projection_2: nn.Module,
    ):
        super().__init__()
        self.lifting = lifting
        self.core = core
        self.projection_1 = projection_1
        self.projection_2 = projection_2
        self._freeze_core()

    def _freeze_core(self) -> None:
        for p in self.core.parameters():
            p.requires_grad_(False)
        self.core.eval()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.lifting(x)
        z = self.core(z)
        z = self.projection_1(z)
        return self.projection_2(z)

    def trainable_parameters(self):
        """Параметры только обучаемой части (без замороженного ядра)."""
        for name, p in self.named_parameters():
            if p.requires_grad:
                yield name, p


def infer_hidden_channels(core: nn.Module, base_lifting: nn.Module | None = None) -> int:
    """Ширина скрытых каналов ядра ``hidden``.

    Порядок: ``core.in_channels`` -> первый свёрточный/линейный слой ядра ->
    ``out_channels`` базового лифтинга (он отображает вход в ``hidden``).
    """
    h = getattr(core, "in_channels", None)
    if h is not None:
        return int(h)
    h = _infer_in_channels(core)
    if h is not None:
        return int(h)
    if base_lifting is not None:
        h = _infer_out_channels(base_lifting)
        if h is not None:
            return int(h)
    raise ValueError(
        "Не удалось определить ширину скрытых каналов ядра (core.in_channels "
        f"отсутствует, тип {type(core).__module__}.{type(core).__qualname__})."
    )


def core_real_dtype(core: nn.Module) -> torch.dtype:
    """Вещественный dtype ядра (по первому некомплексному параметру/буферу)."""
    for p in list(core.parameters()) + list(core.buffers()):
        if not p.is_complex():
            return p.dtype
    return torch.float32


def build_head(
    core: nn.Module,
    head_in_channels: int,
    head_out_channels: int,
    model_config: dict,
    base_lifting: nn.Module | None = None,
) -> PosthocUncertaintyHead:
    """Собирает ``PosthocUncertaintyHead`` под заданные каналы входа/выхода.

    Свежие ``ChannelMLP`` для ``L_φ``/``P_1``/``P_2`` строятся по параметрам
    базовой модели (``n_dim``, ``lifting_layers``, ``projection_layers``) и
    ширине ``hidden``, взятой из замороженного ядра, и приводятся к вещественному
    dtype ядра. Ядро разделяется с базовым predictor-ом и НЕ кастуется (иначе
    потерялась бы мнимая часть спектральных весов).
    """
    hidden = infer_hidden_channels(core, base_lifting)
    real_dtype = core_real_dtype(core)
    n_dim = model_config.get("n_dim", 3)
    lifting_layers = model_config.get("lifting_layers", 3)
    projection_layers = model_config.get("projection_layers", 2)

    lifting = ChannelMLP(
        in_channels=head_in_channels,
        out_channels=hidden,
        hidden_channels=hidden,
        n_layers=lifting_layers,
        n_dim=n_dim,
    ).to(dtype=real_dtype)
    projection_1 = ChannelMLP(
        in_channels=hidden,
        out_channels=hidden,
        hidden_channels=hidden,
        n_layers=projection_layers,
        n_dim=n_dim,
    ).to(dtype=real_dtype)
    projection_2 = ChannelMLP(
        in_channels=hidden,
        out_channels=head_out_channels,
        hidden_channels=hidden,
        n_layers=projection_layers,
        n_dim=n_dim,
    ).to(dtype=real_dtype)
    return PosthocUncertaintyHead(lifting, core, projection_1, projection_2)


def freeze_module(module: nn.Module) -> None:
    """``requires_grad=False`` + ``eval()`` для всего модуля (base-predictor)."""
    for p in module.parameters():
        p.requires_grad_(False)
    module.eval()


def head_state_dict(head: nn.Module) -> dict:
    """``state_dict`` только обучаемой части головы (без замороженного ядра).

    Ядро разделяется между задачами и не обучается, поэтому его (тяжёлый)
    state хранить в чекпойнте головы незачем. Ключ ``_metadata`` (версионная
    метка dill-чекпойнта) тоже отбрасывается: ``load_state_dict`` на него
    ругается как на «unexpected key».
    """
    return {
        k: v
        for k, v in head.state_dict().items()
        if k != "_metadata" and ".core." not in k
    }


@torch.no_grad()
def base_predict(base_lifting: nn.Module, core: nn.Module, projection: nn.Module,
                 x: torch.Tensor) -> torch.Tensor:
    """Детерминированный нормированный прогноз ``û = G_0(x)`` без градиентов."""
    return projection(core(base_lifting(x)))
