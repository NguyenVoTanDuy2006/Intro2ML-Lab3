"""Fourteen-convolution CNN used by the writer-independent PHMM recognizer."""

from __future__ import annotations

import torch
from torch import nn


class CNNPHMM(nn.Module):
    """Classify each 48×48 frame as one tied PHMM emitting state."""

    def __init__(self, num_states: int) -> None:
        super().__init__()
        if isinstance(num_states, bool) or not isinstance(num_states, int) or num_states <= 0:
            raise ValueError("num_states must be a positive integer")
        self.num_states = int(num_states)

        layers: list[nn.Module] = []

        def conv(in_channels: int, out_channels: int, kernel: int = 3, padding: int = 1) -> None:
            layers.extend((
                nn.Conv2d(in_channels, out_channels, kernel, stride=1, padding=padding, bias=True),
                nn.BatchNorm2d(out_channels, eps=1e-5, momentum=0.1, affine=True),
                nn.ReLU(inplace=True),
            ))

        def pool() -> None:
            layers.append(nn.MaxPool2d(kernel_size=3, stride=2, padding=0, ceil_mode=False))

        conv(1, 100, padding=0)
        pool()
        conv(100, 100)
        conv(100, 200)
        conv(200, 300)
        conv(300, 300)
        pool()
        conv(300, 300)
        conv(300, 400)
        conv(400, 500)
        conv(500, 500)
        pool()
        conv(500, 500)
        conv(500, 600)
        conv(600, 700)
        conv(700, 700)
        pool()
        conv(700, 700, kernel=1, padding=0)

        self.features = nn.Sequential(*layers)
        self.fc1 = nn.Linear(700, 500, bias=True)
        self.fc2 = nn.Linear(500, self.num_states, bias=True)
        self.fc_activation = nn.ReLU(inplace=True)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Apply the documented Kaiming convolution and Xavier FC initialization."""
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward_features(self, frames: torch.Tensor) -> torch.Tensor:
        """Return the final spatial feature map, expected to be ``[B,700,1,1]``."""
        if frames.ndim != 4 or tuple(frames.shape[1:]) != (1, 48, 48):
            raise ValueError(f"frames must have shape [N,1,48,48], got {tuple(frames.shape)}")
        return self.features(frames)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        values = self.forward_features(frames).flatten(start_dim=1)
        return self.fc2(self.fc_activation(self.fc1(values)))
