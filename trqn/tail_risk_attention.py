#!/usr/bin/env python
# encoding: utf-8

import math, typing as t

import torch
import torch.nn as nn
import torch.nn.functional as F


class TailRiskHead(nn.Module):
    """
    Tail-risk aware head with attention mechanism.

    Input: (B, T, V) where T >= 1
    Output: (B, T, V, Q)

    Key features:
        - TailRiskAttention for extreme value detection
        - Separate networks for body/lower/upper quantiles
        - Per-timestep quantile prediction preserving temporal structure
    """

    def __init__(
            self,
            input_dim: int,  # V: variable dimension
            output_dim: int,  # V: output variable dimension
            quantiles: t.List[float],
            d_model: int = 128,
            num_heads: int = 4,
            tail_threshold: float = 0.1,
            dropout: float = 0.1,
            enforce_monotonicity: bool = True,
            min_gap: float = 1e-4
    ):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.quantiles = quantiles
        self.n_quantiles = len(quantiles)
        self.d_model = d_model
        self.enforce_monotonicity = enforce_monotonicity
        self.min_gap = min_gap

        # Find median index for monotonicity enforcement
        q_tensor = torch.tensor(quantiles)
        self.median_idx = (q_tensor - 0.5).abs().argmin().item()

        # Input projection: V -> d_model
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        # Tail-risk attention
        self.attention = TailRiskAttention(d_model, num_heads, dropout)
        self.attn_norm = nn.LayerNorm(d_model)

        # Feature fusion
        self.fusion = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model)
        )
        self.fusion_norm = nn.LayerNorm(d_model)

        # Build quantile-specific output heads
        self._build_quantile_heads(d_model, output_dim, quantiles, tail_threshold)

    def _build_quantile_heads(
            self,
            d_model: int,
            output_dim: int,
            quantiles: t.List[float],
            tail_threshold: float
    ):
        """Build separate heads for lower/body/upper quantiles."""
        q_tensor = torch.tensor(quantiles)
        self.n_lower = (q_tensor < tail_threshold).sum().item()
        self.n_upper = (q_tensor > 1 - tail_threshold).sum().item()
        self.n_body = self.n_quantiles - self.n_lower - self.n_upper

        hidden_dim = d_model // 2

        if self.n_body > 0:
            self.body_net = nn.Sequential(
                nn.Linear(d_model, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, output_dim * self.n_body)
            )

        if self.n_lower > 0:
            self.lower_net = nn.Sequential(
                nn.Linear(d_model, hidden_dim),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(hidden_dim, output_dim * self.n_lower)
            )
            self.lower_shape = nn.Parameter(torch.zeros(self.n_lower))

        if self.n_upper > 0:
            self.upper_net = nn.Sequential(
                nn.Linear(d_model, hidden_dim),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(hidden_dim, output_dim * self.n_upper)
            )
            self.upper_shape = nn.Parameter(torch.zeros(self.n_upper))

    def _enforce_monotonicity(self, x: torch.Tensor) -> torch.Tensor:
        """
        Enforce monotonicity of quantile predictions using softplus + cumsum.
        Prevents quantile crossing by building quantiles from median outward.

        Args:
            x: (B, T, V, Q) raw quantile predictions

        Returns:
            (B, T, V, Q) monotonic quantile predictions
        """
        # Split: lower | median | upper
        median = x[..., self.median_idx:self.median_idx + 1]

        # Lower quantiles: median - cumsum(reversed(softplus(gaps)))
        if self.median_idx > 0:
            lower_raw = x[..., :self.median_idx]
            lower_gaps = F.softplus(lower_raw) + self.min_gap
            # Cumsum from median outward (reverse, cumsum, reverse back)
            lower = median - torch.flip(
                torch.cumsum(torch.flip(lower_gaps, [-1]), dim=-1),
                [-1]
            )
        else:
            lower = x[..., :0]  # Empty tensor

        # Upper quantiles: median + cumsum(softplus(gaps))
        if self.median_idx < self.n_quantiles - 1:
            upper_raw = x[..., self.median_idx + 1:]
            upper_gaps = F.softplus(upper_raw) + self.min_gap
            upper = median + torch.cumsum(upper_gaps, dim=-1)
        else:
            upper = x[..., :0]  # Empty tensor

        return torch.cat([lower, median, upper], dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T, V) input tensor, T >= 1

        Returns:
            (B, T, V, Q) quantile predictions
        """
        B, T, V = x.shape

        # Project to d_model
        h = self.input_proj(x)  # (B, T, d_model)

        # Apply tail-risk attention
        h = self.attn_norm(h + self.attention(h))  # (B, T, d_model)

        # Feature fusion
        h = self.fusion_norm(h + self.fusion(h))  # (B, T, d_model)

        # Process each timestep: (B, T, d_model) -> (B*T, d_model)
        h_flat = h.reshape(B * T, self.d_model)

        # Generate quantile outputs
        outputs = []

        if self.n_lower > 0:
            lower = self.lower_net(h_flat).view(B * T, self.output_dim, self.n_lower)
            lower = lower * (1.0 + torch.tanh(self.lower_shape) * 0.5)
            outputs.append(lower)

        if self.n_body > 0:
            body = self.body_net(h_flat).view(B * T, self.output_dim, self.n_body)
            outputs.append(body)

        if self.n_upper > 0:
            upper = self.upper_net(h_flat).view(B * T, self.output_dim, self.n_upper)
            upper = upper * (1.0 + torch.tanh(self.upper_shape) * 0.5)
            outputs.append(upper)

        # Concat and reshape: (B*T, V, Q) -> (B, T, V, Q)
        out = torch.cat(outputs, dim=-1)
        out = out.view(B, T, self.output_dim, self.n_quantiles)

        # Enforce monotonicity using softplus + cumsum
        if self.enforce_monotonicity:
            out = self._enforce_monotonicity(out)

        return out


class TailRiskAttention(nn.Module):
    """
    Attention mechanism that boosts extreme value positions.
    Works with (B, T, D) tensors, where T >= 1.
    """

    def __init__(
            self,
            d_model: int,
            num_heads: int = 4,
            dropout: float = 0.1,
            tail_weight: float = 0.3
    ):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.tail_weight = tail_weight
        self.scale = math.sqrt(self.d_k)

        self.W_qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)

        self.tail_gate = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, num_heads),
            nn.Sigmoid()
        )
        self.tail_threshold = nn.Parameter(torch.tensor(2.0))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: t.Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: (B, T, D) where T >= 1

        Returns:
            (B, T, D)
        """
        B, T, D = x.shape

        # QKV projection
        qkv = self.W_qkv(x).view(B, T, 3, self.num_heads, self.d_k)
        Q, K, V = qkv.permute(2, 0, 3, 1, 4)  # 3 x (B, H, T, d_k)

        # Standard attention scores
        attn = torch.matmul(Q, K.transpose(-2, -1)) / self.scale  # (B, H, T, T)

        # Tail boost: only when T > 1
        if T > 1:
            x_mean = x.mean(dim=1, keepdim=True)
            x_std = x.std(dim=1, keepdim=True).clamp(min=1e-6)
            z_scores = ((x - x_mean).abs() / x_std).mean(dim=-1)  # (B, T)

            is_extreme = (z_scores > self.tail_threshold).float()
            tail_gate = self.tail_gate(x).transpose(1, 2)  # (B, H, T)

            boost = is_extreme.unsqueeze(1) * tail_gate
            boost = boost.unsqueeze(-1) + boost.unsqueeze(-2)
            attn = attn + self.tail_weight * boost

        if mask is not None:
            attn = attn.masked_fill(mask == 0, float('-inf'))

        attn = self.dropout(F.softmax(attn, dim=-1))
        out = torch.matmul(attn, V).transpose(1, 2).reshape(B, T, D)

        return self.W_o(out)
