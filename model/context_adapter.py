
import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class ContextAdapter(nn.Module):
    """
    Fuse text prompt embeddings with audio encoder features.

    Query: [B, Tq, prompt_dim]   (question embeddings + pads)
    Audio: [B, Ta, encoder_dim]  (audio encoder states)
    Output: [B, K, encoder_dim]  (pooled, projected, audio-enriched slots)
    """

    def __init__(
        self,
        encoder_dim: int,
        prompt_dim: int,
        num_heads: int,
        num_slots: int,
        stack_factor: int,
        conv_kernel: int,
        conv_dropout: float = 0.1,
        attn_dropout: float = 0.2,
    ) -> None:
        super().__init__()

        # Depth-wise + point-wise conv over query tokens
        self.dw = nn.Conv1d(
            prompt_dim,
            prompt_dim,
            conv_kernel,
            padding=conv_kernel // 2,
            groups=prompt_dim,
        )
        self.pw = nn.Conv1d(prompt_dim, prompt_dim, 1)
        self.q_norm = nn.LayerNorm(prompt_dim)
        self.q_drop = nn.Dropout(conv_dropout)

        # Attention pooling (learnable num_slots queries)
        self.num_slots = num_slots
        self.pool_queries = nn.Parameter(torch.empty(num_slots, prompt_dim))
        nn.init.normal_(self.pool_queries, mean=0.0, std=1.0 / math.sqrt(prompt_dim))

        self.pool_attn = nn.MultiheadAttention(
            embed_dim=prompt_dim,
            num_heads=num_heads,
            dropout=attn_dropout,
            batch_first=True,
        )

        # Project pooled queries from prompt_dim -> encoder_dim for cross-attn
        self.q2a = nn.Linear(prompt_dim, encoder_dim)

        # Cross-attention to audio features (query in encoder_dim)
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=encoder_dim,
            kdim=encoder_dim,
            vdim=encoder_dim,
            num_heads=num_heads,
            dropout=attn_dropout,
            batch_first=True,
        )
        self.out_norm = nn.LayerNorm(encoder_dim)
        self.out_drop = nn.Dropout(attn_dropout)

        # Project to stacked-audio dim Da*S
        self.to_stacked = nn.Linear(encoder_dim, encoder_dim * stack_factor)

    def forward(
        self,
        audio_embeddings: torch.Tensor,  # [B, Ta, encoder_dim]
        text_embeddings: torch.Tensor,  # [B, Tq, prompt_dim]
        audio_attention_mask: Optional[torch.Tensor] = None,  # [B, Ta] (1=valid, 0=pad)
        text_attention_mask: Optional[torch.Tensor] = None,  # [B, Tq] (1=valid, 0=pad)
        slot_lengths: Optional[torch.Tensor] = None,  # [B]
    ) -> torch.Tensor:
        B, _, _ = text_embeddings.shape
        x = text_embeddings

        # Conv branch + residual
        y = self.pw(self.dw(x.transpose(1, 2))).transpose(1, 2)
        y = self.q_drop(F.gelu(y))
        y = self.q_norm(x + y)

        # Masks (bool; True = pad) computed once
        text_pad = (
            text_attention_mask == 0 if text_attention_mask is not None else None
        )
        audio_pad = (
            audio_attention_mask == 0 if audio_attention_mask is not None else None
        )

        # Keep pads strictly zero post-LN (LN can reintroduce nonzeros)
        if text_pad is not None:
            y = y.masked_fill(text_pad.unsqueeze(-1), 0)

        # Attention pooling to num_slots
        pool_q = F.normalize(self.pool_queries, dim=-1)
        pool_q = pool_q.unsqueeze(0).expand(B, -1, -1)

        pooled, _ = self.pool_attn(
            query=pool_q,
            key=y,
            value=y,
            key_padding_mask=text_pad,
            need_weights=False,
        )

        slot_mask = None
        if slot_lengths is not None:
            if slot_lengths.dim() > 1:
                slot_lengths = slot_lengths.squeeze(-1)
            slot_lengths = slot_lengths.to(device=pooled.device)
            slot_mask = (
                torch.arange(self.num_slots, device=pooled.device)
                .unsqueeze(0)
                .expand(B, -1)
            ) >= slot_lengths.unsqueeze(1)
            pooled = pooled.masked_fill(slot_mask.unsqueeze(-1), 0)

        # Project pooled slots to audio (encoder_dim) space
        pooled_audio = self.q2a(pooled)
        if slot_mask is not None:
            pooled_audio = pooled_audio.masked_fill(slot_mask.unsqueeze(-1), 0)

        # Cross-attend pooled (projected) slots to audio
        attended, _ = self.cross_attention(
            query=pooled_audio,
            key=audio_embeddings,
            value=audio_embeddings,
            key_padding_mask=audio_pad,
            need_weights=False,
            is_causal=False,
        )

        if slot_mask is not None:
            attended = attended.masked_fill(slot_mask.unsqueeze(-1), 0)

        out = self.out_norm(pooled_audio + self.out_drop(attended))
        out = self.to_stacked(out)
        return out
