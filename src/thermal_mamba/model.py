"""Mamba-inspired PyTorch regression model.

This is a custom educational architecture, not the official mamba_ssm model.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class MambaInspiredBlock(nn.Module):
    def __init__(self, d_model: int, d_state: int = 32, expand: int = 2) -> None:
        super().__init__()
        inner = expand * d_model
        self.d_state = d_state
        self.input_projection = nn.Linear(d_model, inner * 2)
        self.temporal_convolution = nn.Conv1d(
            inner, inner, kernel_size=3, padding=1, groups=inner
        )
        self.state_projection = nn.Linear(inner, d_state)
        self.state_output = nn.Linear(d_state, inner)
        self.output_projection = nn.Linear(inner, d_model)
        self.time_decay = nn.Parameter(torch.randn(d_state))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        projected, gate = self.input_projection(inputs).chunk(2, dim=-1)
        convolved = self.temporal_convolution(projected.transpose(1, 2)).transpose(1, 2)
        convolved = F.silu(convolved)

        state = torch.zeros(
            inputs.shape[0], self.d_state, device=inputs.device, dtype=inputs.dtype
        )
        decay = torch.sigmoid(self.time_decay)
        outputs: list[torch.Tensor] = []
        for step in range(inputs.shape[1]):
            state = state * decay + self.state_projection(convolved[:, step])
            outputs.append(self.state_output(state))
        sequence = torch.stack(outputs, dim=1) * F.silu(gate)
        return self.output_projection(sequence)


class ThermalDisplacementRegressor(nn.Module):
    def __init__(
        self,
        input_dim: int,
        d_model: int = 256,
        d_state: int = 32,
        layers: int = 6,
        expand: int = 2,
        dropout: float = 0.2,
        maximum_sequence_length: int = 1000,
    ) -> None:
        super().__init__()
        self.embedding = nn.Linear(input_dim, d_model)
        self.position = nn.Parameter(
            torch.randn(1, maximum_sequence_length, d_model) * 0.02
        )
        self.blocks = nn.ModuleList(
            MambaInspiredBlock(d_model, d_state, expand) for _ in range(layers)
        )
        self.normalizations = nn.ModuleList(nn.LayerNorm(d_model) for _ in range(layers))
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 2),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.shape[1] > self.position.shape[1]:
            raise ValueError("Input sequence exceeds maximum_sequence_length.")
        hidden = self.embedding(inputs) + self.position[:, : inputs.shape[1]]
        for normalization, block in zip(self.normalizations, self.blocks):
            hidden = hidden + block(normalization(hidden))
        return self.head(hidden[:, -1])
