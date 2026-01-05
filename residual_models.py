#!/usr/bin/env python3
"""Tiny residual corrector networks.

Idea:
  base_pred = decoder(encoder(x))
  residual  = R(base_pred)   (or R([base_pred, grad(base_pred)]) etc.)
  final     = base_pred + residual

Keep this small so it can ship to browser as a second ONNX.
"""
from __future__ import annotations
import torch
import torch.nn as nn


class ResidualConvNet(nn.Module):
    def __init__(self, channels: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, channels, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(channels, 1, 3, padding=1),
        )

    def forward(self, y_hat_norm: torch.Tensor) -> torch.Tensor:
        """Input/output are normalized elevation patches (same scale as model output)."""
        return self.net(y_hat_norm)
