import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
import math

class GatedFeatureFusion(nn.Module):
    """Gate-fuse stacked audio with context.

    ContextAdapter outputs Da*S (matches stacked audio dim).
    - stacked_audio: [B, T_ref, D_ref]
    - context:      [B, K, D_ref]
    Only context is interpolated over time to T_ref.
    """

    def __init__(self, encoder_dim: int, stack_factor: int):
        super().__init__()
        self.feature_dim = encoder_dim * stack_factor  # D_ref

        # Gate over concatenated [A, B]
        self.gate_projection = nn.Linear(2 * self.feature_dim, self.feature_dim)
        init.xavier_uniform_(self.gate_projection.weight)
        if self.gate_projection.bias is not None:
            # Initialize bias to -5 so sigmoid(bias) ≈ 0.0067 -> favors stacked_audio initially
            init.constant_(self.gate_projection.bias, -5.0)

        # Batch-wise gate statistics (updated on each forward pass)
        self.z_mean_batch: float = 0.0
        self.z_std_batch: float = 0.0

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

        # Gate and blend
        Z = torch.sigmoid(
            self.gate_projection(torch.cat([stacked_audio, context], dim=-1))
        )
        # Update simple per-batch gate stats without affecting autograd
        with torch.no_grad():
            # Use population std (unbiased=False) for stability on small batches
            self.z_mean_batch = float(Z.mean().item())
            self.z_std_batch = float(Z.std(unbiased=False).item())
        fused = (1.0 - Z) * stacked_audio + Z * context
        return fused

    def get_gate_stats(self) -> dict:
        """Return last-batch gate statistics as floats.

        Keys:
            - 'z_mean_batch': mean(Z) over last forward pass
            - 'z_std_batch': std(Z) over last forward pass (population std)
        """
        return {
            "z_mean_batch": self.z_mean_batch,
            "z_std_batch": self.z_std_batch,
        }
