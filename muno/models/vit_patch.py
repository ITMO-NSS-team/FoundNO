import torch
import torch.nn as nn
import torch.nn.functional as F

from typing import Union, Dict, Tuple
from tensordict import TensorDict

from muno.layers.skips import SkipLike

class AxialRelPosAttention(nn.Module):
    """
    Multi-head self-attention along a single axis with a learnable relative position bias
    (MPP-style), so that the same weights work on any sequence length up to max_len.
    Input / output: [N, L, D].
    qk_norm: LayerNorm on queries and keys per head (ViT-22B), bounds the attention logits.
    """
    def __init__(self, dim, n_heads, max_len=64, qk_norm=False):
        super().__init__()
        assert dim % n_heads == 0, f'dim {dim} is not divisible by n_heads {n_heads}.'
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.max_len = max_len

        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.rel_bias = nn.Parameter(torch.zeros(n_heads, 2 * max_len - 1))
        self.q_norm = nn.LayerNorm(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = nn.LayerNorm(self.head_dim) if qk_norm else nn.Identity()

    def relative_bias(self, length, device, dtype):
        pos = torch.arange(length, device=device)
        rel_idx = (pos[:, None] - pos[None, :]).clamp(-self.max_len + 1, self.max_len - 1) + self.max_len - 1
        return self.rel_bias[:, rel_idx].to(dtype)  # [heads, L, L]

    def forward(self, x):
        N, L, D = x.shape
        qkv = self.qkv(x).view(N, L, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = self.q_norm(qkv[0]), self.k_norm(qkv[1]), qkv[2]  # [N, heads, L, head_dim]

        bias = self.relative_bias(L, x.device, q.dtype).unsqueeze(0)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        out = out.transpose(1, 2).reshape(N, L, D)
        return self.proj(out)


class FactorizedViTBlock(nn.Module):
    """
    Pre-LayerNorm transformer block with axial attention: along x, then along y,
    then (optionally) along time per spatial token, then an MLP.
    Input / output: [B, T, Hp, Wp, D].
    """
    def __init__(self, dim, n_heads, mlp_ratio=4.0, max_len=64, temporal_attention=True, qk_norm=False):
        super().__init__()
        self.temporal_attention = temporal_attention

        self.norm_x = nn.LayerNorm(dim)
        self.attn_x = AxialRelPosAttention(dim, n_heads, max_len, qk_norm)
        self.norm_y = nn.LayerNorm(dim)
        self.attn_y = AxialRelPosAttention(dim, n_heads, max_len, qk_norm)
        if temporal_attention:
            self.norm_t = nn.LayerNorm(dim)
            self.attn_t = AxialRelPosAttention(dim, n_heads, max_len, qk_norm)

        hidden = int(dim * mlp_ratio)
        self.norm_mlp = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    @staticmethod
    def _along(x, attn, norm, axis):
        # Move `axis` next to the channel dim, fold the others into the batch, attend, restore.
        x_moved = x.movedim(axis, -2)
        shape = x_moved.shape
        tokens = x_moved.reshape(-1, shape[-2], shape[-1])
        out = attn(norm(tokens)).view(shape).movedim(-2, axis)
        return x + out

    def forward(self, x):
        x = self._along(x, self.attn_x, self.norm_x, axis=2)
        x = self._along(x, self.attn_y, self.norm_y, axis=3)
        if self.temporal_attention:
            x = self._along(x, self.attn_t, self.norm_t, axis=1)
        return x + self.mlp(self.norm_mlp(x))


class ViTPatchBackbone(nn.Module):
    """
    MPP-style ViT backbone (arm A1 "ViT-patch"), a drop-in replacement of the shared FNO core
    between the per-physics lifting and projection adapters.

    Takes the latent [B, C, T, X, Y] (or [B, C, X, Y]) from the lifting adapter and returns
    a tensor of the same shape:
     - patchify each time slice with Conv2d(kernel = stride = patch_size), C -> embed_dim
     - `depth` factorized blocks: axial attention along x, y, (time), then MLP
     - unpatchify: Linear embed_dim -> patch_size**2 * C, then pixel shuffle back to the grid
    Spatial sizes not divisible by patch_size are zero-padded and cropped back.
    patch_jitter (random periodic shift of the patch grid during training) is off by default.
    global_residual (output = input + backbone(input), a full-resolution skip around the patch bottleneck,
    like the pointwise skips of the FNO blocks) is off by default.
    qk_norm (LayerNorm on attention queries/keys) and zero_init_residual (output projections of every
    attention and MLP branch start at zero, so each block starts as the identity) are off by default.
    """
    def __init__(self,
                 in_channels=64,
                 out_channels=64,
                 embed_dim=1024,
                 depth=11,
                 patch_size=8,
                 mlp_ratio=4.0,
                 head_dim=64,
                 temporal_attention=True,
                 max_relative_distance=64,
                 patch_jitter=False,
                 global_residual=False,
                 qk_norm=False,
                 zero_init_residual=False):
        super().__init__()
        assert in_channels == out_channels, \
            f'ViT backbone must preserve the latent width, got in {in_channels}, out {out_channels}.'
        assert embed_dim % head_dim == 0, f'embed_dim {embed_dim} is not divisible by head_dim {head_dim}.'

        self.channels = in_channels
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.patch_jitter = patch_jitter
        self.global_residual = global_residual

        self.patchify = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.blocks = nn.ModuleList([
            FactorizedViTBlock(embed_dim, embed_dim // head_dim, mlp_ratio,
                               max_relative_distance, temporal_attention, qk_norm)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self.unpatchify = nn.Linear(embed_dim, patch_size * patch_size * in_channels)

        self.apply(self._init_weights)
        if zero_init_residual:
            for block in self.blocks:
                for branch_out in [getattr(block, f"attn_{a}").proj for a in "xyt" if hasattr(block, f"attn_{a}")]                         + [block.mlp[-1]]:
                    nn.init.zeros_(branch_out.weight)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, x, skips: Dict[int, Union[torch.Tensor, TensorDict]], 
                skip_handlers: Dict[Tuple[int, int, int, str], SkipLike] = None, 
                output_shape=None, **kwargs):
        squeeze_time = x.ndim == 4
        if squeeze_time:
            x = x.unsqueeze(2)
        x_in = x
        assert x.ndim == 5, f'Expected latent [B, C, T, X, Y] or [B, C, X, Y], got {tuple(x.shape)}.'

        B, C, T, X, Y = x.shape
        p = self.patch_size

        shifts = None
        if self.patch_jitter and self.training:
            shifts = tuple(int(s) for s in torch.randint(0, p, (2,)))
            x = torch.roll(x, shifts=shifts, dims=(-2, -1))

        pad_x, pad_y = (-X) % p, (-Y) % p
        if pad_x or pad_y:
            x = F.pad(x, (0, pad_y, 0, pad_x))
        Hp, Wp = (X + pad_x) // p, (Y + pad_y) // p

        # [B, C, T, X, Y] -> [B*T, C, X, Y] -> [B, T, Hp, Wp, D]
        tokens = self.patchify(x.transpose(1, 2).reshape(B * T, C, X + pad_x, Y + pad_y))
        tokens = tokens.view(B, T, self.embed_dim, Hp, Wp).permute(0, 1, 3, 4, 2)

        for block in self.blocks:
            tokens = block(tokens)

        # [B, T, Hp, Wp, D] -> [B*T, p*p*C, Hp, Wp] -> [B*T, C, Hp*p, Wp*p]
        out = self.unpatchify(self.norm(tokens))
        out = out.view(B * T, Hp, Wp, C * p * p).permute(0, 3, 1, 2)
        out = F.pixel_shuffle(out, p)[..., :X, :Y]
        out = out.reshape(B, T, C, X, Y).transpose(1, 2)

        if shifts is not None:
            out = torch.roll(out, shifts=(-shifts[0], -shifts[1]), dims=(-2, -1))
        if self.global_residual:
            out = out + x_in

        if squeeze_time:
            out = out.squeeze(2)
        return out.contiguous()
