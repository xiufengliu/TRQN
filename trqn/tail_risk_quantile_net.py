#!/usr/bin/env python
# encoding: utf-8

"""
    TailRiskQuantileNet (TRQN): Self-Contained Tail-Risk Quantile Forecasting Model

    Redesigned from DualTowerTailRiskV3 (DTTR) as an independent model that
    integrates temporal encoding and tail-risk processing into a unified architecture.

    Key improvements over DTTR:
        1. Self-contained: No backbone_cls dependency, built-in multi-scale encoder
        2. Integrated processing: Shared representation for point + quantile prediction
        3. Multi-scale temporal encoding: Local (decomposition) + Global (attention)
        4. Better QL-CE99/ES99 balance through shared encoder + separate heads
        5. Improved regularization for better generalization (slower, stable convergence)

    Architecture:
        Input Layer (instance norm + projection)
        → Multi-Scale Temporal Encoder (local + global paths with fusion)
        → Tail-Aware Attention + Feature Refinement
        → Dual-Path Quantile Head (body + tail with EVT modulation)
        → Calibration + Monotonicity Enforcement

    Input:  (B, T_in, V_in)
    Output: (B, T_out, V_out, Q)
"""

import math
import typing as t

import torch
import torch.nn as nn
import torch.nn.functional as F


class TailRiskQuantileNet(nn.Module):
    """
    Self-contained tail-risk quantile forecasting model.

    Integrates multi-scale temporal encoding, tail-aware attention, and
    EVT-inspired tail processing into a single unified architecture.

    Input:  (B, T_in, V_in)
    Output: (B, T_out, V_out, Q)
    """

    def __init__(
            self,
            input_window_size: int,
            input_vars: int,
            output_window_size: int,
            output_vars: int = None,
            quantiles: t.List[float] = None,
            # Encoder parameters
            d_model: int = 128,
            n_heads: int = 4,
            n_encoder_layers: int = 2,
            dim_ff: int = 256,
            # Local path parameters
            kernel_size: int = 25,
            # Tail parameters
            tail_threshold: float = 0.1,
            tail_scale_init: float = 1.5,
            # Regularization
            dropout: float = 0.1,
            attn_dropout: float = 0.05,
            # Monotonicity
            enforce_monotonicity: bool = True,
            # Instance normalization
            use_instance_scale: bool = True,
    ):
        super().__init__()

        self.input_window_size = input_window_size
        self.input_vars = input_vars
        self.output_window_size = output_window_size
        self.output_vars = output_vars or input_vars
        self.quantiles = quantiles or [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
        self.n_quantiles = len(self.quantiles)
        self.d_model = d_model
        self.tail_threshold = tail_threshold
        self.tail_scale_init = tail_scale_init
        self.enforce_monotonicity = enforce_monotonicity
        self.use_instance_scale = use_instance_scale

        # Identify tail quantile indices
        q_tensor = torch.tensor(self.quantiles)
        self.lower_tail_mask = (q_tensor < tail_threshold).tolist()
        self.upper_tail_mask = (q_tensor > 1 - tail_threshold).tolist()
        self.n_lower = sum(self.lower_tail_mask)
        self.n_upper = sum(self.upper_tail_mask)
        self.n_body = self.n_quantiles - self.n_lower - self.n_upper

        # Find median index for monotonicity
        self.median_idx = (q_tensor - 0.5).abs().argmin().item()

        # === Input Layer ===
        self.input_proj = nn.Linear(input_vars, d_model)

        # Instance normalization for better cross-dataset generalization
        # Note: This is internal feature normalization only (not reversed at output).
        # The external StandardScale handles the primary normalization/denormalization.
        if use_instance_scale:
            self.instance_norm = InstanceNorm()

        # === Multi-Scale Temporal Encoder ===
        # Local path: moving average decomposition + linear mapping
        self.local_encoder = LocalTemporalPath(
            input_window_size=input_window_size,
            output_window_size=output_window_size,
            input_vars=input_vars,
            kernel_size=kernel_size,
        )

        # Global path: transformer encoder for long-range dependencies
        self.global_encoder = GlobalTemporalPath(
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_encoder_layers,
            dim_ff=dim_ff,
            dropout=attn_dropout,
            input_window_size=input_window_size,
            output_window_size=output_window_size,
        )

        # Multi-scale fusion: combine local and global features
        self.scale_fusion = nn.Sequential(
            nn.Linear(d_model + input_vars, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
        )

        # === Tail-Aware Attention ===
        self.tail_attention = TailAwareAttention(d_model, n_heads, attn_dropout, tail_threshold)
        self.attn_norm = nn.LayerNorm(d_model)

        # Feature refinement
        self.refine = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.refine_norm = nn.LayerNorm(d_model)

        # === Point Prediction Head ===
        self.point_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, self.output_vars),
        )

        # === Tail-Specific Calibration Head ===
        self.tail_calibration = TailCalibrationHead(
            input_dim=d_model,
            output_vars=self.output_vars,
            quantiles=self.quantiles,
            tail_threshold=tail_threshold,
            tail_scale_init=tail_scale_init,
            dropout=dropout,
        )

        # === Body Quantile Head ===
        self.body_head = BodyQuantileHead(
            input_dim=d_model,
            output_vars=self.output_vars,
            quantiles=self.quantiles,
            tail_threshold=tail_threshold,
            dropout=dropout,
        )

        # === Fusion Gate ===
        self.fusion_gate = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, self.output_vars * self.n_quantiles),
        )

        # Scale factors (small for body, larger for tails)
        init_scales = torch.ones(1, 1, self.output_vars, self.n_quantiles) * 0.1
        for i, q in enumerate(self.quantiles):
            if q < tail_threshold or q > 1 - tail_threshold:
                init_scales[..., i] = 0.3
        self.scale_factors = nn.Parameter(init_scales)

        # Calibration bias: standard normal quantile offsets
        z_scores = torch.sqrt(torch.tensor(2.0)) * torch.erfinv(2 * q_tensor - 1)
        z_scores = z_scores.clamp(-6.0, 6.0)
        self.register_buffer('calibration_bias', (z_scores * 0.05).view(1, 1, 1, -1))

        # EVT-inspired tail shape parameters (learnable)
        self.lower_tail_xi = nn.Parameter(torch.zeros(self.n_lower))
        self.upper_tail_xi = nn.Parameter(torch.zeros(self.n_upper))

        # Monotonicity gaps: larger for tails (based on std normal spacing)
        gaps = []
        for i in range(self.n_quantiles - 1):
            z_i = z_scores[i].item()
            z_next = z_scores[i + 1].item()
            gap = max(abs(z_next - z_i) * 0.1, 0.01)
            gaps.append(gap)
        self.register_buffer('min_gaps', torch.tensor(gaps).view(1, 1, 1, -1))

    def forward(
            self,
            x: torch.Tensor,
            x_mask: t.Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            x: (B, T_in, V_in)

        Returns:
            (B, T_out, V_out, Q)
        """
        B = x.size(0)

        # Instance normalization (internal feature normalization)
        if self.use_instance_scale:
            x_normed = self.instance_norm(x)
        else:
            x_normed = x

        # === Multi-Scale Temporal Encoding ===
        # Local path: decomposition-based features
        local_feat = self.local_encoder(x)  # (B, T_out, V_in)

        # Global path: attention-based features
        h = self.input_proj(x_normed)  # (B, T_in, d_model)
        global_feat = self.global_encoder(h)  # (B, T_out, d_model)

        # Multi-scale fusion
        # Combine global (d_model) and local (V_in) features
        T_out = global_feat.size(1)
        local_resized = local_feat
        if local_feat.size(1) != T_out:
            local_resized = F.interpolate(
                local_feat.transpose(1, 2), size=T_out, mode='linear', align_corners=False
            ).transpose(1, 2)

        fused = self.scale_fusion(torch.cat([global_feat, local_resized], dim=-1))  # (B, T_out, d_model)

        # === Tail-Aware Attention ===
        # Use raw input for magnitude computation; resize if T_in != T_out
        x_for_attn = x
        if x.size(1) != fused.size(1):
            x_for_attn = F.interpolate(
                x.transpose(1, 2), size=fused.size(1), mode='linear', align_corners=False
            ).transpose(1, 2)
        h_out = self.attn_norm(fused + self.tail_attention(fused, x_for_attn))  # (B, T_out, d_model)

        # Feature refinement
        h_out = self.refine_norm(h_out + self.refine(h_out))  # (B, T_out, d_model)

        # === Point Prediction ===
        point_pred = self.point_head(h_out)  # (B, T_out, V_out)

        # === Quantile Scale Computation ===
        tail_scales = self.tail_calibration(h_out)  # dict with 'lower' and 'upper'
        body_scales = self.body_head(h_out)  # (B, T_out, V, n_body)
        vol_scales = self._combine_scales(tail_scales, body_scales)  # (B, T_out, V, Q)

        # Fusion gating
        gate = torch.sigmoid(
            self.fusion_gate(h_out).view(B, T_out, self.output_vars, self.n_quantiles)
        )

        # EVT-inspired tail modulation
        vol_scales = self._apply_tail_modulation(vol_scales)

        # Fusion: point + gate * scale * volatility + calibration_bias
        out = (point_pred.unsqueeze(-1)
               + gate * self.scale_factors * vol_scales
               + self.calibration_bias)

        # Monotonicity enforcement with calibration-guided gaps
        if self.enforce_monotonicity:
            out = self._enforce_monotonicity_with_gaps(out)

        return out

    def _combine_scales(
            self,
            tail_scales: t.Dict[str, torch.Tensor],
            body_scales: torch.Tensor
    ) -> torch.Tensor:
        """Combine lower tail, body, and upper tail scales."""
        parts = []
        if self.n_lower > 0:
            parts.append(tail_scales['lower'])
        if self.n_body > 0:
            parts.append(body_scales)
        if self.n_upper > 0:
            parts.append(tail_scales['upper'])
        return torch.cat(parts, dim=-1)

    def _apply_tail_modulation(self, vol_scales: torch.Tensor) -> torch.Tensor:
        """Apply EVT-inspired asymmetric tail modulation."""
        mod_weights = torch.ones(1, 1, 1, self.n_quantiles, device=vol_scales.device)

        if self.n_lower > 0:
            lower_mod = 1.0 + torch.tanh(self.lower_tail_xi) * 0.5
            mod_weights = torch.cat([
                lower_mod.view(1, 1, 1, -1),
                mod_weights[..., self.n_lower:]
            ], dim=-1)

        if self.n_upper > 0:
            upper_mod = 1.0 + torch.tanh(self.upper_tail_xi) * 0.5
            mod_weights = torch.cat([
                mod_weights[..., :-self.n_upper],
                upper_mod.view(1, 1, 1, -1)
            ], dim=-1)

        return vol_scales * mod_weights

    def _enforce_monotonicity_with_gaps(self, x: torch.Tensor) -> torch.Tensor:
        """Enforce monotonicity with calibration-guided minimum gaps."""
        median = x[..., self.median_idx:self.median_idx + 1]

        if self.median_idx > 0:
            lower_raw = x[..., :self.median_idx]
            lower_gaps = F.softplus(lower_raw) + self.min_gaps[..., :self.median_idx]
            lower = median - torch.flip(torch.cumsum(torch.flip(lower_gaps, [-1]), -1), [-1])
        else:
            lower = x[..., :0]

        if self.median_idx < self.n_quantiles - 1:
            upper_raw = x[..., self.median_idx + 1:]
            upper_gaps = F.softplus(upper_raw) + self.min_gaps[..., self.median_idx:]
            upper = median + torch.cumsum(upper_gaps, -1)
        else:
            upper = x[..., :0]

        return torch.cat([lower, median, upper], dim=-1)

    def get_point_forecast(self, x: torch.Tensor) -> torch.Tensor:
        """Get only point forecast (no quantile expansion)."""
        if self.use_instance_scale:
            x_normed = self.instance_norm(x)
        else:
            x_normed = x

        h = self.input_proj(x_normed)
        global_feat = self.global_encoder(h)

        local_feat = self.local_encoder(x)
        T_out = global_feat.size(1)
        if local_feat.size(1) != T_out:
            local_feat = F.interpolate(
                local_feat.transpose(1, 2), size=T_out, mode='linear', align_corners=False
            ).transpose(1, 2)

        fused = self.scale_fusion(torch.cat([global_feat, local_feat], dim=-1))
        x_for_attn = x
        if x.size(1) != fused.size(1):
            x_for_attn = F.interpolate(
                x.transpose(1, 2), size=fused.size(1), mode='linear', align_corners=False
            ).transpose(1, 2)
        h_out = self.attn_norm(fused + self.tail_attention(fused, x_for_attn))
        h_out = self.refine_norm(h_out + self.refine(h_out))

        return self.point_head(h_out)


# ============================================================================
# Sub-modules
# ============================================================================

class InstanceNorm(nn.Module):
    """Per-instance normalization for internal feature stabilization."""

    def __init__(self, eps: float = 1e-5, affine: bool = False):
        super().__init__()
        self.eps = eps
        self.affine = affine
        if affine:
            self.gamma = nn.Parameter(torch.ones(1))
            self.beta = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T, V)

        Returns:
            Normalized (B, T, V)
        """
        mean = x.mean(dim=1, keepdim=True)
        std = x.std(dim=1, keepdim=True).clamp(min=self.eps)
        out = (x - mean) / std
        if self.affine:
            out = out * self.gamma + self.beta
        return out


class LocalTemporalPath(nn.Module):
    """
    Local temporal feature extraction via moving average decomposition.

    Decomposes input into trend (moving average) and seasonal (residual),
    then applies linear mapping to the output window size.

    Inspired by DLinear but simplified for integration.
    """

    def __init__(
            self,
            input_window_size: int,
            output_window_size: int,
            input_vars: int,
            kernel_size: int = 25,
    ):
        super().__init__()
        self.input_window_size = input_window_size
        self.output_window_size = output_window_size
        self.input_vars = input_vars

        # Moving average for trend extraction
        self.kernel_size = kernel_size
        padding = (kernel_size - 1) // 2
        self.avg_pool = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=padding)

        # Trend linear mapping
        self.trend_linear = nn.Linear(input_window_size, output_window_size)

        # Seasonal linear mapping
        self.seasonal_linear = nn.Linear(input_window_size, output_window_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T_in, V)

        Returns:
            (B, T_out, V)
        """
        # Moving average for trend
        # Pad to handle edge effects
        trend = self.avg_pool(x.transpose(1, 2))  # (B, V, T_in)
        # Trim to original size if padding added extra elements
        if trend.size(2) > x.size(1):
            trend = trend[:, :, :x.size(1)]
        trend = trend.transpose(1, 2)  # (B, T_in, V)

        seasonal = x - trend

        # Linear mapping: T_in → T_out
        trend_out = self.trend_linear(trend.transpose(1, 2)).transpose(1, 2)   # (B, T_out, V)
        seasonal_out = self.seasonal_linear(seasonal.transpose(1, 2)).transpose(1, 2)  # (B, T_out, V)

        return trend_out + seasonal_out


class GlobalTemporalPath(nn.Module):
    """
    Global temporal feature extraction via transformer encoder.

    Uses learnable positional encoding and multi-head self-attention
    to capture long-range temporal dependencies.
    """

    def __init__(
            self,
            d_model: int,
            n_heads: int,
            n_layers: int,
            dim_ff: int,
            dropout: float,
            input_window_size: int,
            output_window_size: int,
    ):
        super().__init__()
        self.d_model = d_model
        self.input_window_size = input_window_size
        self.output_window_size = output_window_size

        # Positional encoding
        self.pos_enc = LearnablePositionalEncoding(input_window_size, d_model)

        # Transformer encoder layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_ff,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        # Temporal projection: T_in → T_out
        if input_window_size != output_window_size:
            self.temporal_proj = nn.Linear(input_window_size, output_window_size)
        else:
            self.temporal_proj = None

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """
        Args:
            h: (B, T_in, d_model) projected input features

        Returns:
            (B, T_out, d_model)
        """
        # Add positional encoding
        h = self.pos_enc(h)

        # Transformer encoding
        h = self.encoder(h)  # (B, T_in, d_model)

        # Temporal projection
        if self.temporal_proj is not None:
            h = self.temporal_proj(h.transpose(1, 2)).transpose(1, 2)

        return h


class LearnablePositionalEncoding(nn.Module):
    """Learnable positional encoding for temporal data."""

    def __init__(self, max_len: int, d_model: int):
        super().__init__()
        self.pe = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional encoding to input."""
        return x + self.pe[:, :x.size(1), :]


class TailAwareAttention(nn.Module):
    """
    Attention mechanism that emphasizes extreme values in the input sequence.

    Uses magnitude-based weighting to boost attention on tail events,
    helping the model focus on historically extreme observations.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float, tail_threshold: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.tail_threshold = tail_threshold

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        # Magnitude scoring for extreme value detection
        self.mag_scorer = nn.Sequential(
            nn.Linear(d_model + 1, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
            nn.Sigmoid()
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, x_raw: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            h: Encoded features (B, T, d_model)
            x_raw: Raw input for magnitude computation (B, T, V)
        """
        B, T, _ = h.shape

        # Compute magnitude features from raw input
        if x_raw is not None:
            x_normalized = (x_raw - x_raw.mean(dim=1, keepdim=True)) / (x_raw.std(dim=1, keepdim=True) + 1e-6)
            mag = x_normalized.abs().mean(dim=-1, keepdim=True)  # (B, T, 1)
        else:
            mag = torch.zeros(B, T, 1, device=h.device)

        # Compute magnitude-based attention bias
        mag_input = torch.cat([h, mag], dim=-1)
        mag_weight = self.mag_scorer(mag_input)  # (B, T, 1)

        # Multi-head attention
        Q = self.q_proj(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        K = self.k_proj(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # Add magnitude bias
        mag_bias = mag_weight.transpose(1, 2).unsqueeze(1)  # (B, 1, 1, T)
        attn_scores = attn_scores + mag_bias * 0.5

        attn_probs = F.softmax(attn_scores, dim=-1)
        attn_probs = self.dropout(attn_probs)

        out = torch.matmul(attn_probs, V)
        out = out.transpose(1, 2).contiguous().view(B, T, self.d_model)

        return self.out_proj(out)


class TailCalibrationHead(nn.Module):
    """
    Dedicated head for tail quantiles (Q01, Q05, Q95, Q99).

    Uses asymmetric softplus activation and EVT-inspired scaling
    for better extreme quantile estimation.
    """

    def __init__(
            self,
            input_dim: int,
            output_vars: int,
            quantiles: t.List[float],
            tail_threshold: float = 0.1,
            tail_scale_init: float = 1.5,
            dropout: float = 0.1,
    ):
        super().__init__()
        self.output_vars = output_vars
        self.quantiles = quantiles
        self.tail_threshold = tail_threshold

        self.lower_indices = [i for i, q in enumerate(quantiles) if q < tail_threshold]
        self.upper_indices = [i for i, q in enumerate(quantiles) if q > 1 - tail_threshold]
        self.n_lower = len(self.lower_indices)
        self.n_upper = len(self.upper_indices)

        if self.n_lower > 0:
            self.lower_net = nn.Sequential(
                nn.Linear(input_dim, input_dim // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(input_dim // 2, output_vars * self.n_lower)
            )
            self.lower_scale = nn.Parameter(torch.ones(self.n_lower) * tail_scale_init)

        if self.n_upper > 0:
            self.upper_net = nn.Sequential(
                nn.Linear(input_dim, input_dim // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(input_dim // 2, output_vars * self.n_upper)
            )
            self.upper_scale = nn.Parameter(torch.ones(self.n_upper) * tail_scale_init)

    def forward(self, h: torch.Tensor) -> t.Dict[str, torch.Tensor]:
        """
        Args:
            h: (B, T, d_model)

        Returns:
            Dict with 'lower' and 'upper' tail predictions
        """
        B, T, _ = h.shape
        result = {}

        if self.n_lower > 0:
            lower = self.lower_net(h).view(B, T, self.output_vars, self.n_lower)
            lower = F.softplus(lower) * self.lower_scale.view(1, 1, 1, -1)
            result['lower'] = lower

        if self.n_upper > 0:
            upper = self.upper_net(h).view(B, T, self.output_vars, self.n_upper)
            upper = F.softplus(upper) * self.upper_scale.view(1, 1, 1, -1)
            result['upper'] = upper

        return result


class BodyQuantileHead(nn.Module):
    """
    Head for body quantiles (non-tail, e.g., Q10, Q25, Q50, Q75, Q90).

    Standard processing with symmetric scaling.
    """

    def __init__(
            self,
            input_dim: int,
            output_vars: int,
            quantiles: t.List[float],
            tail_threshold: float = 0.1,
            dropout: float = 0.1,
    ):
        super().__init__()
        self.output_vars = output_vars

        self.body_indices = [
            i for i, q in enumerate(quantiles)
            if tail_threshold <= q <= (1 - tail_threshold)
        ]
        self.n_body = len(self.body_indices)

        if self.n_body > 0:
            self.body_net = nn.Sequential(
                nn.Linear(input_dim, input_dim // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(input_dim // 2, output_vars * self.n_body)
            )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """
        Args:
            h: (B, T, d_model)

        Returns:
            (B, T, V, n_body) body quantile scales
        """
        B, T, _ = h.shape

        if self.n_body > 0:
            body = self.body_net(h).view(B, T, self.output_vars, self.n_body)
            return body
        else:
            return torch.zeros(B, T, self.output_vars, 0, device=h.device)
