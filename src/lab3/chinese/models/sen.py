"""Style Extractor Network with the recurrence published in FAST equations 10–13."""

from __future__ import annotations

import torch
from torch import nn


class SENError(ValueError):
    """Raised when SEN tensors or sequence lengths violate the input contract."""


class SENImageEncoder(nn.Module):
    """Five-convolution per-frame image encoder producing 250-dimensional vectors."""

    def __init__(self) -> None:
        super().__init__()
        layers: list[nn.Module] = []

        def conv(in_channels: int, out_channels: int, *, kernel: int = 3, padding: int = 1) -> None:
            layers.extend((
                nn.Conv2d(in_channels, out_channels, kernel, stride=1, padding=padding, bias=True),
                nn.BatchNorm2d(out_channels, eps=1e-5, momentum=0.1, affine=True),
                nn.ReLU(inplace=True),
            ))

        def pool() -> None:
            layers.append(nn.MaxPool2d(kernel_size=3, stride=2, padding=0, ceil_mode=False))

        conv(1, 50, padding=0)
        pool()
        conv(50, 100)
        pool()
        conv(100, 150)
        pool()
        conv(150, 200)
        pool()
        conv(200, 250, kernel=1, padding=0)
        self.cnn = nn.Sequential(*layers)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        if frames.ndim != 4 or tuple(frames.shape[1:]) != (1, 48, 48):
            raise SENError(f"frames must have shape [N,1,48,48], got {tuple(frames.shape)}")
        return self.cnn(frames).flatten(start_dim=1)


class CustomGRUCell(nn.Module):
    """One recurrent step using the reset-before-hidden-affine FAST equations."""

    def __init__(self, input_size: int = 250, hidden_size: int = 200) -> None:
        super().__init__()
        if input_size <= 0 or hidden_size <= 0:
            raise SENError("GRU input_size and hidden_size must be positive")
        self.input_size = int(input_size)
        self.hidden_size = int(hidden_size)
        for name in ("r", "z", "n"):
            setattr(self, f"W_{name}", nn.Parameter(torch.empty(hidden_size, input_size)))
            setattr(self, f"U_{name}", nn.Parameter(torch.empty(hidden_size, hidden_size)))
            setattr(self, f"b_{name}", nn.Parameter(torch.zeros(hidden_size)))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for name in ("r", "z", "n"):
            nn.init.xavier_uniform_(getattr(self, f"W_{name}"))
            nn.init.orthogonal_(getattr(self, f"U_{name}"))
            nn.init.zeros_(getattr(self, f"b_{name}"))

    def forward(self, inputs: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        if inputs.shape[-1] != self.input_size or hidden.shape[-1] != self.hidden_size:
            raise SENError("GRU input or hidden dimension does not match its configured width")
        if inputs.shape[:-1] != hidden.shape[:-1]:
            raise SENError("GRU input and hidden batch dimensions must match")
        reset = torch.sigmoid(
            torch.nn.functional.linear(inputs, self.W_r)
            + torch.nn.functional.linear(hidden, self.U_r)
            + self.b_r
        )
        update = torch.sigmoid(
            torch.nn.functional.linear(inputs, self.W_z)
            + torch.nn.functional.linear(hidden, self.U_z)
            + self.b_z
        )
        candidate = torch.tanh(
            torch.nn.functional.linear(inputs, self.W_n)
            + torch.nn.functional.linear(reset * hidden, self.U_n)
            + self.b_n
        )
        return update * hidden + (1.0 - update) * candidate


def masked_mean_pool(local: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Mean-pool valid recurrent states, excluding every padded timestep."""
    if local.ndim != 3:
        raise SENError("local states must have shape [B,T,H]")
    valid_lengths = _validate_lengths(lengths, local.shape[0], local.shape[1], local.device)
    mask = torch.arange(local.shape[1], device=local.device)[None, :] < valid_lengths[:, None]
    summed = (local * mask.unsqueeze(-1)).sum(dim=1)
    return summed / valid_lengths.to(dtype=local.dtype).unsqueeze(-1)


class SEN(nn.Module):
    """Encode variable-length image sequences into writer-class logits."""

    def __init__(
        self,
        num_writers: int = 1_836,
        *,
        hidden_size: int = 200,
        image_encoder: nn.Module | None = None,
    ) -> None:
        super().__init__()
        if num_writers <= 0 or hidden_size <= 0:
            raise SENError("num_writers and hidden_size must be positive")
        self.num_writers = int(num_writers)
        self.hidden_size = int(hidden_size)
        self.image_encoder = image_encoder or SENImageEncoder()
        self.gru = CustomGRUCell(input_size=250, hidden_size=self.hidden_size)
        self.classifier = nn.Linear(self.hidden_size, self.num_writers, bias=True)
        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)

    def encode(self, frames: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return local hidden states ``[B,T,200]`` and global style ``[B,200]``."""
        if frames.ndim != 5 or tuple(frames.shape[2:]) != (1, 48, 48):
            raise SENError(f"frames must have shape [B,T,1,48,48], got {tuple(frames.shape)}")
        valid_lengths = _validate_lengths(lengths, frames.shape[0], frames.shape[1], frames.device)
        valid_mask = torch.arange(frames.shape[1], device=frames.device)[None, :] < valid_lengths[:, None]
        valid_frames = frames[valid_mask]
        if valid_frames.numel() == 0:
            raise SENError("SEN requires at least one valid frame")
        valid_features = self.image_encoder(valid_frames)
        if valid_features.ndim != 2 or valid_features.shape != (len(valid_frames), 250):
            raise SENError("image_encoder must return [valid_frames,250] features")
        batch_size, time_steps = frames.shape[:2]
        features = torch.zeros(
            (batch_size, time_steps, 250), dtype=valid_features.dtype, device=valid_features.device
        )
        features[valid_mask] = valid_features

        hidden = torch.zeros(
            (batch_size, self.hidden_size), dtype=features.dtype, device=features.device
        )
        outputs: list[torch.Tensor] = []
        for time_index in range(time_steps):
            active = (valid_lengths > time_index).unsqueeze(-1)
            candidate = self.gru(features[:, time_index], hidden)
            hidden = torch.where(active, candidate, hidden)
            outputs.append(torch.where(active, hidden, torch.zeros_like(hidden)))
        local = torch.stack(outputs, dim=1)
        global_style = masked_mean_pool(local, valid_lengths)
        return local, global_style

    def encode_embeddings(self, frames: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Alias for ``encode`` used by training and inspection code."""
        return self.encode(frames, lengths)

    def forward(self, frames: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        _local, global_style = self.encode(frames, lengths)
        return self.classifier(global_style)


def _validate_lengths(
    lengths: torch.Tensor,
    batch_size: int,
    time_steps: int,
    device: torch.device,
) -> torch.Tensor:
    values = torch.as_tensor(lengths, dtype=torch.long, device=device)
    if values.ndim != 1 or len(values) != batch_size:
        raise SENError("lengths must have shape [B]")
    if bool(((values <= 0) | (values > time_steps)).any()):
        raise SENError("each sequence length must be in [1,T]")
    return values
