"""FAST style fusion and per-channel adaptation of the frozen CNN–PHMM."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from lab3.chinese.models.cnn_phmm import CNNPHMM
from lab3.chinese.models.sen import SEN, SENError


class FASTModelError(ValueError):
    """Raised when FAST tensors or the fusion configuration are invalid."""


_FUSION_STRATEGIES = {"without_global", "connection_1", "connection_2"}
_CONTEXT_STRATEGIES = {"full_window", "three_point"}


def local_context_dimension(hidden_size: int, tau: int, strategy: str) -> int:
    """Return the local-vector width for the selected boundary/context convention."""
    _validate_context(tau, strategy)
    if hidden_size <= 0:
        raise FASTModelError("hidden_size must be positive")
    if strategy == "full_window":
        return hidden_size * (2 * tau + 1)
    return hidden_size * (1 if tau == 0 else 3)


def build_local_context(
    local: torch.Tensor,
    lengths: torch.Tensor,
    *,
    tau: int,
    strategy: str = "full_window",
) -> torch.Tensor:
    """Concatenate valid recurrent neighbors with replicated line boundaries.

    Padded positions in the returned tensor are zero. ``three_point`` samples
    ``t-tau, t, t+tau``; at tau zero it reduces to the current state.
    """
    if local.ndim != 3:
        raise FASTModelError("local SEN embeddings must have shape [B,T,H]")
    _validate_context(tau, strategy)
    batch, time_steps, hidden = local.shape
    valid_lengths = torch.as_tensor(lengths, dtype=torch.long, device=local.device)
    if valid_lengths.ndim != 1 or len(valid_lengths) != batch:
        raise FASTModelError("lengths must have shape [B]")
    if bool(((valid_lengths <= 0) | (valid_lengths > time_steps)).any()):
        raise FASTModelError("each sequence length must be in [1,T]")

    offsets: Sequence[int]
    if strategy == "full_window":
        offsets = tuple(range(-tau, tau + 1))
    elif tau == 0:
        offsets = (0,)
    else:
        offsets = (-tau, 0, tau)

    time = torch.arange(time_steps, device=local.device)[None, :]
    maximum = valid_lengths[:, None] - 1
    pieces = []
    for offset in offsets:
        indices = (time + offset).clamp(min=0)
        indices = torch.minimum(indices, maximum)
        pieces.append(local.gather(1, indices[..., None].expand(-1, -1, hidden)))
    context = torch.cat(pieces, dim=-1)
    valid_mask = time < valid_lengths[:, None]
    return context * valid_mask.unsqueeze(-1).to(dtype=context.dtype)


class StyleFusion(nn.Module):
    """Map SEN local/global states to one 200D style vector per valid frame."""

    def __init__(
        self,
        *,
        hidden_size: int = 200,
        tau: int = 3,
        strategy: str = "connection_2",
        local_context: str = "full_window",
    ) -> None:
        super().__init__()
        if strategy not in _FUSION_STRATEGIES:
            raise FASTModelError(f"unsupported fusion strategy: {strategy!r}")
        _validate_context(tau, local_context)
        if hidden_size <= 0:
            raise FASTModelError("hidden_size must be positive")
        self.hidden_size = int(hidden_size)
        self.tau = int(tau)
        self.strategy = strategy
        self.local_context = local_context
        self.local_dim = local_context_dimension(hidden_size, tau, local_context)

        if strategy == "without_global":
            input_width = self.local_dim
            self.local_transform = _two_layer_transform(input_width, hidden_size, hidden_size)
        elif strategy == "connection_1":
            input_width = hidden_size + self.local_dim
            self.joint_transform = _two_layer_transform(input_width, hidden_size, hidden_size)
        else:
            self.global_transform = _two_layer_transform(hidden_size, hidden_size, hidden_size // 2)
            self.local_transform = _two_layer_transform(self.local_dim, hidden_size, hidden_size // 2)

    def forward(
        self,
        local: torch.Tensor,
        global_style: torch.Tensor | None,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        if local.ndim != 3 or local.shape[-1] != self.hidden_size:
            raise FASTModelError(f"local must have shape [B,T,{self.hidden_size}]")
        batch, time_steps, _ = local.shape
        valid_lengths = torch.as_tensor(lengths, dtype=torch.long, device=local.device)
        context = build_local_context(
            local, valid_lengths, tau=self.tau, strategy=self.local_context
        )
        if self.strategy != "without_global":
            if global_style is None or global_style.shape != (batch, self.hidden_size):
                raise FASTModelError(
                    f"global_style must have shape [B,{self.hidden_size}] for {self.strategy}"
                )
        if self.strategy == "without_global":
            fused = self.local_transform(context)
        elif self.strategy == "connection_1":
            assert global_style is not None
            broadcast = global_style[:, None, :].expand(-1, time_steps, -1)
            fused = self.joint_transform(torch.cat((broadcast, context), dim=-1))
        else:
            assert global_style is not None
            broadcast = global_style[:, None, :].expand(-1, time_steps, -1)
            fused = torch.cat((self.global_transform(broadcast), self.local_transform(context)), dim=-1)
        valid_mask = torch.arange(time_steps, device=local.device)[None, :] < valid_lengths[:, None]
        return fused * valid_mask.unsqueeze(-1).to(dtype=fused.dtype)

    def parameter_count(self) -> int:
        """Count trainable fusion parameters for run provenance."""
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)


class ChannelAdapter(nn.Module):
    """Project a style vector to one additive bias for each convolution channel."""

    def __init__(self, hidden_size: int, out_features: int) -> None:
        super().__init__()
        if hidden_size <= 0 or out_features <= 0:
            raise FASTModelError("adapter dimensions must be positive")
        self.in_features = int(hidden_size)
        self.out_features = int(out_features)
        self.projection = nn.Linear(self.in_features, self.out_features)
        nn.init.normal_(self.projection.weight, mean=0.0, std=0.001)
        nn.init.zeros_(self.projection.bias)

    def forward(self, style: torch.Tensor) -> torch.Tensor:
        if style.shape[-1] != self.in_features:
            raise FASTModelError(
                f"adapter expects {self.in_features} style features, found {style.shape[-1]}"
            )
        return self.projection(style)


class FAST(nn.Module):
    """SEN-conditioned channel biases on the frozen first five CNN layers."""

    ADAPTER_CHANNELS = (100, 100, 200, 300, 300)

    def __init__(
        self,
        backbone: CNNPHMM,
        sen: SEN,
        *,
        fusion_strategy: str = "connection_2",
        tau: int = 3,
        local_context: str = "full_window",
    ) -> None:
        super().__init__()
        hidden_size = sen.hidden_size
        if hidden_size != 200:
            raise FASTModelError("FAST expects the published 200D SEN hidden state")
        self.backbone = backbone
        self.sen = sen
        self.fusion = StyleFusion(
            hidden_size=hidden_size,
            tau=tau,
            strategy=fusion_strategy,
            local_context=local_context,
        )
        self.adapters = nn.ModuleList(
            ChannelAdapter(hidden_size, width) for width in self.ADAPTER_CHANNELS
        )
        self.fusion_strategy = fusion_strategy
        self.tau = int(tau)
        self.local_context = local_context
        self.freeze_pretrained_modules()

    def freeze_pretrained_modules(self) -> None:
        """Freeze M2 and the unused SEN writer-classification head."""
        self.backbone.requires_grad_(False)
        self.sen.classifier.requires_grad_(False)
        self.backbone.eval()
        self.sen.classifier.eval()

    def train(self, mode: bool = True) -> FAST:
        super().train(mode)
        # BatchNorm statistics in the pretrained recognizer are immutable.
        self.backbone.eval()
        self.sen.classifier.eval()
        return self

    def forward(self, frames: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        if frames.ndim != 5 or tuple(frames.shape[2:]) != (1, 48, 48):
            raise FASTModelError(f"frames must have shape [B,T,1,48,48], got {tuple(frames.shape)}")
        batch, time_steps = frames.shape[:2]
        valid_lengths = torch.as_tensor(lengths, dtype=torch.long, device=frames.device)
        if valid_lengths.ndim != 1 or len(valid_lengths) != batch:
            raise FASTModelError("lengths must have shape [B]")
        if bool(((valid_lengths <= 0) | (valid_lengths > time_steps)).any()):
            raise FASTModelError("each sequence length must be in [1,T]")

        valid_mask = torch.arange(time_steps, device=frames.device)[None, :] < valid_lengths[:, None]
        valid_frames, valid_style = self.encode_valid_style(frames, valid_lengths)
        logits = self.recognize_valid_frames(valid_frames, valid_style)
        output = logits.new_zeros((batch, time_steps, self.backbone.num_states))
        output[valid_mask] = logits
        return output

    def encode_valid_style(
        self,
        frames: torch.Tensor,
        lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode one or more lines and return only their valid images/styles."""
        if frames.ndim != 5 or tuple(frames.shape[2:]) != (1, 48, 48):
            raise FASTModelError("frames must have shape [B,T,1,48,48]")
        batch, time_steps = frames.shape[:2]
        valid_lengths = torch.as_tensor(lengths, dtype=torch.long, device=frames.device)
        if valid_lengths.ndim != 1 or len(valid_lengths) != batch:
            raise FASTModelError("lengths must have shape [B]")
        if bool(((valid_lengths <= 0) | (valid_lengths > time_steps)).any()):
            raise FASTModelError("each sequence length must be in [1,T]")
        local, global_style = self.sen.encode(frames, valid_lengths)
        style = self.fusion(local, global_style, valid_lengths)
        mask = torch.arange(time_steps, device=frames.device)[None, :] < valid_lengths[:, None]
        return frames[mask], style[mask]

    def recognize_valid_frames(self, frames: torch.Tensor, style: torch.Tensor) -> torch.Tensor:
        """Classify a chunk of valid frames using their precomputed style vectors."""
        if frames.ndim != 4 or tuple(frames.shape[1:]) != (1, 48, 48):
            raise FASTModelError("valid frames must have shape [N,1,48,48]")
        if style.ndim != 2 or style.shape != (len(frames), self.sen.hidden_size):
            raise FASTModelError("style must have shape [N,200] and align with valid frames")
        channel_biases = [adapter(style) for adapter in self.adapters]
        return self._recognize_with_adapters(frames, channel_biases)

    def parameter_counts(self) -> dict[str, int]:
        """Report frozen and trainable parameter totals for experiment provenance."""
        backbone = sum(parameter.numel() for parameter in self.backbone.parameters())
        sen_trainable = sum(
            parameter.numel() for parameter in self.sen.parameters() if parameter.requires_grad
        )
        fusion = self.fusion.parameter_count()
        adapters = sum(parameter.numel() for parameter in self.adapters.parameters())
        return {
            "frozen_m2_backbone": backbone,
            "trainable_sen_encoder_and_gru": sen_trainable,
            "trainable_fusion": fusion,
            "trainable_adapters": adapters,
            "trainable_total": sen_trainable + fusion + adapters,
        }

    def _recognize_with_adapters(
        self,
        frames: torch.Tensor,
        channel_biases: Sequence[torch.Tensor],
    ) -> torch.Tensor:
        """Run the exact M2 feature stack, injecting biases before BN on Conv1–5."""
        values = frames
        conv_index = 0
        adapter_index = 0
        for layer in self.backbone.features:
            values = layer(values)
            if isinstance(layer, nn.Conv2d):
                conv_index += 1
                if conv_index <= len(self.adapters):
                    if adapter_index >= len(channel_biases):
                        raise FASTModelError("missing style bias for an adapted convolution")
                    bias = channel_biases[adapter_index]
                    if bias.shape != (len(frames), layer.out_channels):
                        raise FASTModelError("channel adapter width does not match its CNN layer")
                    values = values + bias[:, :, None, None]
                    adapter_index += 1
        if adapter_index != len(self.adapters):
            raise FASTModelError("CNN backbone does not expose the five expected adapter layers")
        values = values.flatten(start_dim=1)
        return self.backbone.fc2(self.backbone.fc_activation(self.backbone.fc1(values)))


def _two_layer_transform(input_width: int, hidden_width: int, output_width: int) -> nn.Sequential:
    first = nn.Linear(input_width, hidden_width)
    second = nn.Linear(hidden_width, output_width)
    nn.init.xavier_uniform_(first.weight)
    nn.init.zeros_(first.bias)
    nn.init.xavier_uniform_(second.weight)
    nn.init.zeros_(second.bias)
    return nn.Sequential(first, nn.ReLU(inplace=False), second, nn.ReLU(inplace=False))


def _validate_context(tau: int, strategy: str) -> None:
    if isinstance(tau, bool) or not isinstance(tau, int) or not 0 <= tau <= 3:
        raise FASTModelError("tau must be an integer from 0 through 3")
    if strategy not in _CONTEXT_STRATEGIES:
        raise FASTModelError(f"unsupported local context strategy: {strategy!r}")
