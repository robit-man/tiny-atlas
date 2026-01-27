import math
from typing import Tuple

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


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, num_layers: int, activation: str = "gelu", dropout: float = 0.0):
        super().__init__()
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class HierMoE(nn.Module):
    def __init__(
        self,
        num_frequencies: int = 10,
        include_input: bool = True,
        input_in_degrees: bool = True,
        base_hidden: int = 512,
        base_layers: int = 6,
        level_hidden: int = 128,
        level_layers: int = 3,
        embed_dim: int = 16,
        activation: str = "gelu",
        dropout: float = 0.0,
        levels: Tuple[int, ...] = (0, 1, 2, 3),
        num_regions: dict = None,
        output_scale_m: float = 1.0,
    ):
        super().__init__()
        self.input_in_degrees = bool(input_in_degrees)
        self.output_scale_m = float(output_scale_m)
        self.levels = tuple(int(l) for l in levels)

        self.ff = FourierFeatures(num_frequencies=num_frequencies, include_input=include_input)
        in_dim = 2 + (4 * num_frequencies) if include_input else (4 * num_frequencies)
        if num_frequencies <= 0:
            in_dim = 2 if include_input else 0

        self.base = MLP(in_dim, base_hidden, base_layers, activation=activation, dropout=dropout)

        self.level_modules = nn.ModuleDict()
        num_regions = num_regions or {}
        for lvl in self.levels:
            n = int(num_regions.get(f"adm{lvl}", 1))
            emb = nn.Embedding(n, embed_dim, padding_idx=0)
            nn.init.zeros_(emb.weight)
            mlp = MLP(in_dim + embed_dim, level_hidden, level_layers, activation=activation, dropout=dropout)
            # init last layer to zero so residual starts at 0
            if isinstance(mlp.net[-1], nn.Linear):
                nn.init.zeros_(mlp.net[-1].weight)
                nn.init.zeros_(mlp.net[-1].bias)
            self.level_modules[f"adm{lvl}"] = nn.ModuleDict({"emb": emb, "mlp": mlp})

    def forward(self, latlon: torch.Tensor, region_ids: torch.Tensor) -> torch.Tensor:
        x = latlon
        if self.input_in_degrees:
            x = x * (math.pi / 180.0)
        feat = self.ff(x)
        out = self.base(feat)
        for i, lvl in enumerate(self.levels):
            key = f"adm{lvl}"
            if key not in self.level_modules:
                continue
            emb = self.level_modules[key]["emb"]
            mlp = self.level_modules[key]["mlp"]
            rid = region_ids[:, i].long()
            e = emb(rid)
            out = out + mlp(torch.cat([feat, e], dim=-1))
        if self.output_scale_m != 1.0:
            out = out * self.output_scale_m
        return out
