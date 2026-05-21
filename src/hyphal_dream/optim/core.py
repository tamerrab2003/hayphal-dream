"""
Optimization utilities for Hyphal-Dream.
"""
import torch
import torch.nn as nn
from typing import Optional


class OptimizedAttention(nn.Module):
    """Memory-efficient attention with flash attention fallback."""

    def __init__(self, dim: int, num_heads: int = 8):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        # Try flash attention
        try:
            from torch.nn.functional import scaled_dot_product_attention
            out = scaled_dot_product_attention(q, k, v, is_causal=False)
        except:
            # Fallback
            attn = (q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5)
            attn = attn.softmax(dim=-1)
            out = attn @ v

        out = out.transpose(1, 2).reshape(B, N, C)
        return self.proj(out)


class GradientCheckpointing:
    """Utility for gradient checkpointing to save VRAM."""

    @staticmethod
    def enable(model: nn.Module):
        if hasattr(model, 'gradient_checkpointing_enable'):
            model.gradient_checkpointing_enable()
            print("[OK] Gradient checkpointing enabled")

    @staticmethod
    def disable(model: nn.Module):
        if hasattr(model, 'gradient_checkpointing_disable'):
            model.gradient_checkpointing_disable()
            print("[OK] Gradient checkpointing disabled")
