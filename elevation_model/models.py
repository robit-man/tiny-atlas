import math
import torch
import torch.nn as nn


class FourierFeatures(nn.Module):
    def __init__(self, num_frequencies: int = 10, include_input: bool = True):
        super().__init__()
        self.num_frequencies = int(num_frequencies)
        self.include_input = bool(include_input)
        if self.num_frequencies > 0:
            freqs = 2.0 ** torch.arange(self.num_frequencies, dtype=torch.float32)
            self.register_buffer("freqs", freqs, persistent=False)
        else:
            self.register_buffer("freqs", torch.zeros(1, dtype=torch.float32), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 2] in radians
        if self.num_frequencies <= 0:
            return x if self.include_input else x.new_zeros((x.shape[0], 0))
        x_in = x
        x = x.unsqueeze(-1)  # [B, 2, 1]
        xf = x * self.freqs  # [B, 2, F]
        sin = torch.sin(xf)
        cos = torch.cos(xf)
        feat = torch.cat([sin, cos], dim=-1)  # [B, 2, 2F]
        feat = feat.reshape(x.shape[0], -1)   # [B, 4F]
        if self.include_input:
            feat = torch.cat([x_in, feat], dim=-1)  # [B, 2 + 4F]
        return feat


def _activation(name: str) -> nn.Module:
    name = str(name).lower().strip()
    if name == "relu":
        return nn.ReLU(inplace=True)
    if name == "gelu":
        return nn.GELU()
    if name == "silu":
        return nn.SiLU()
    raise ValueError(f"Unknown activation: {name}")


class LatLonMLP(nn.Module):
    def __init__(
        self,
        input_in_degrees: bool = True,
        num_frequencies: int = 10,
        include_input: bool = True,
        hidden_dim: int = 256,
        num_layers: int = 6,
        activation: str = "gelu",
        dropout: float = 0.0,
        output_scale_m: float = 1.0,
    ):
        super().__init__()
        self.input_in_degrees = bool(input_in_degrees)
        self.output_scale_m = float(output_scale_m)

        self.ff = FourierFeatures(num_frequencies=num_frequencies, include_input=include_input)
        in_dim = 2 + (4 * num_frequencies) if include_input else (4 * num_frequencies)
        if num_frequencies <= 0:
            in_dim = 2 if include_input else 0

        layers = []
        dim = in_dim
        act = _activation(activation)
        for _ in range(int(num_layers)):
            layers.append(nn.Linear(dim, hidden_dim))
            layers.append(act)
            if float(dropout) > 0.0:
                layers.append(nn.Dropout(p=float(dropout)))
            dim = hidden_dim
        layers.append(nn.Linear(dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, latlon: torch.Tensor) -> torch.Tensor:
        x = latlon
        if self.input_in_degrees:
            x = x * (math.pi / 180.0)
        x = self.ff(x)
        y = self.net(x)
        if self.output_scale_m != 1.0:
            y = y * self.output_scale_m
        return y
