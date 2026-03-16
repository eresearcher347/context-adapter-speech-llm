#!/usr/bin/env python3
"""
Feature fusion module for combining stacked audio and context features.

This module serves as a drop-in replacement for the gated fusion component in the 
Context Adapter, transitioning the fusion behavior from gated weighting to a direct 
element-wise summation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
import math

class GatedFeatureFusion(nn.Module):
    """Sum-fuse stacked audio with context.

    The Context Adapter outputs Da*S (matching the stacked audio dimensions).
    - stacked_audio: [B, T_ref, D_ref]
    - context:      [B, K, D_ref]
    The context is interpolated over time to match T_ref.
    """

    def __init__(self, encoder_dim: int, stack_factor: int):
        super().__init__()
        self.feature_dim = encoder_dim * stack_factor  # D_ref
        # Gate projection removed for Sum Fusion experiment

    def forward(self, stacked_audio: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        # Expect stacked_audio last-dim == D_ref
        assert stacked_audio.size(-1) == self.feature_dim, "stacked_audio dim must be Da*S"

        # Align device/dtype and dims
        context = context.to(dtype=stacked_audio.dtype, device=stacked_audio.device)
        assert context.size(-1) == self.feature_dim, "context dim must be Da*S"

        # Interpolate context over time to T_ref
        T_ref = stacked_audio.size(1)
        if context.size(1) != T_ref:
            context = F.interpolate(
                context.transpose(1, 2), size=T_ref, mode="linear", align_corners=False
            ).transpose(1, 2)

        # Simple Sum Fusion
        fused = stacked_audio + context
        return fused

    def get_gate_stats(self) -> dict:
        """Return dummy gate statistics for Sum Fusion.

        Keys:
            - 'z_mean_batch': fixed at 1.0 (indicating full reliance on context/audio mix)
            - 'z_std_batch': fixed at 0.0
        """
        return {
            "z_mean_batch": 1.0,
            "z_std_batch": 0.0,
        }