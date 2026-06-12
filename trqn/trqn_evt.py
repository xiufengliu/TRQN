#!/usr/bin/env python
# encoding: utf-8

"""
    TailRiskQuantileNetEVT (TRQN-EVT): extreme-value extension of TRQN.

    Novelty over TailRiskQuantileNet:
        1. Parametric Generalized-Pareto (POT) tail heads replace the bounded
           tanh tail gate. The network predicts, per (horizon, variable, tail),
           a Generalized Pareto Distribution (GPD) shape xi and scale sigma on
           top of a learned threshold u (the outermost body quantile). The tail
           quantile function then has the closed EVT form

               Q(tau) = u + (sigma/xi) * ( ((1-tau)/(1-tau_u))^{-xi} - 1 ),  xi != 0
               Q(tau) = u - sigma * ln( (1-tau)/(1-tau_u) ),                 xi  = 0

           for the UPPER tail (tau > tau_u), and the mirror form for the LOWER
           tail. This is *extrapolatable*: Q(tau) is defined for ANY tau in the
           tail, including levels (e.g. tau = 0.999) never present in the
           training grid. The body (central levels) is still produced by the
           monotone cumulative-gap construction of TRQN.

        2. The GPD tail is monotone in tau and continuous with the body at the
           threshold (Q(tau_u) = u), so the full quantile function remains
           non-crossing by construction.

    The class exposes `predict_quantile(x, tau)` to answer an arbitrary tail
    level via the fitted GPD parameters (grid-free extrapolation).

    Input:  (B, T_in, V_in)
    Output: (B, T_out, V_out, Q)
"""

import typing as t

import torch
import torch.nn as nn
import torch.nn.functional as F

from .tail_risk_quantile_net import (
    InstanceNorm, LocalTemporalPath, GlobalTemporalPath,
    TailAwareAttention, BodyQuantileHead,
)


class GPDTailHead(nn.Module):
    """
    Generalized-Pareto (peaks-over-threshold) tail head.

    Predicts, from the shared representation, a GPD shape ``xi`` and a positive
    scale ``sigma`` for each tail level group. Given a learned threshold
    (the outermost body quantile at probability ``tau_u``), it maps any tail
    probability ``tau`` to a quantile via the closed GPD inverse-CDF, enabling
    extrapolation beyond the training grid.

    Parameters
    ----------
    input_dim :
        Width of the shared representation.
    output_vars :
        Number of forecast variables.
    side :
        ``'upper'`` or ``'lower'``.
    tau_u :
        Threshold probability separating body from this tail
        (e.g. 0.90 for the upper tail with delta = 0.10).
    xi_max :
        Bound on |xi| for numerical stability (default 0.5; finite-mean tails).
    """

    def __init__(self, input_dim: int, output_vars: int, side: str,
                 tau_u: float, xi_max: float = 0.5, dropout: float = 0.1):
        super().__init__()
        assert side in ('upper', 'lower')
        self.side = side
        self.tau_u = tau_u
        self.xi_max = xi_max
        self.output_vars = output_vars

        self.net = nn.Sequential(
            nn.Linear(input_dim, input_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(input_dim // 2, output_vars * 2),  # (xi, raw_sigma) per var
        )

    def _params(self, h: torch.Tensor) -> t.Tuple[torch.Tensor, torch.Tensor]:
        """Return (xi, sigma) each of shape (B, T, V)."""
        B, T, _ = h.shape
        out = self.net(h).view(B, T, self.output_vars, 2)
        xi = self.xi_max * torch.tanh(out[..., 0])               # |xi| < xi_max
        sigma = F.softplus(out[..., 1]) + 1e-4                   # sigma > 0
        return xi, sigma

    def tail_offset(self, h: torch.Tensor, tau: float) -> torch.Tensor:
        """
        Signed offset of the tail quantile at level ``tau`` relative to the
        threshold ``u``: returns ``Q(tau) - u`` (>=0 for upper, <=0 for lower).

        Shape: (B, T, V).
        """
        xi, sigma = self._params(h)

        if self.side == 'upper':
            # exceedance probability ratio in (0, 1]
            r = (1.0 - tau) / (1.0 - self.tau_u)
        else:
            r = tau / self.tau_u
        r = torch.as_tensor(r, dtype=h.dtype, device=h.device).clamp(min=1e-6, max=1.0)

        # GPD inverse-CDF (peaks over threshold):
        #   m(tau) = (sigma/xi) * (r^{-xi} - 1),  with the xi -> 0 limit  -sigma * ln(r).
        small = xi.abs() < 1e-4
        pow_term = torch.pow(r, -xi)
        safe_xi = torch.where(small, torch.ones_like(xi), xi)  # avoid div-by-zero in unused branch
        mag = torch.where(small,
                          -sigma * torch.log(r),
                          (sigma / safe_xi) * (pow_term - 1.0))
        mag = mag.clamp(min=0.0)  # exceedance magnitude is non-negative

        return mag if self.side == 'upper' else -mag


class TailRiskQuantileNetEVT(nn.Module):
    """
    Extreme-value TRQN with parametric, extrapolatable GPD tails.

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
            d_model: int = 128,
            n_heads: int = 4,
            n_encoder_layers: int = 2,
            dim_ff: int = 256,
            kernel_size: int = 25,
            tail_threshold: float = 0.1,
            xi_max: float = 0.5,
            dropout: float = 0.1,
            attn_dropout: float = 0.05,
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
        self.use_instance_scale = use_instance_scale

        q = torch.tensor(self.quantiles)
        self.register_buffer('q_levels', q)
        self.lower_idx = [i for i, v in enumerate(self.quantiles) if v < tail_threshold]
        self.upper_idx = [i for i, v in enumerate(self.quantiles) if v > 1 - tail_threshold]
        self.body_idx = [i for i in range(self.n_quantiles)
                         if i not in self.lower_idx and i not in self.upper_idx]
        self.median_pos = int((q - 0.5).abs().argmin().item())
        # body-relative median index
        self.median_body_pos = self.body_idx.index(self.median_pos)

        # body thresholds: outermost body levels become the EVT thresholds u
        self.tau_u_upper = max(self.quantiles[i] for i in self.body_idx)   # e.g. 0.90
        self.tau_u_lower = min(self.quantiles[i] for i in self.body_idx)   # e.g. 0.10

        # === Encoder (reused from TRQN) ===
        if use_instance_scale:
            self.instance_norm = InstanceNorm()
        self.input_proj = nn.Linear(input_vars, d_model)
        self.local_encoder = LocalTemporalPath(input_window_size, output_window_size,
                                               input_vars, kernel_size)
        self.global_encoder = GlobalTemporalPath(d_model, n_heads, n_encoder_layers,
                                                 dim_ff, attn_dropout,
                                                 input_window_size, output_window_size)
        self.scale_fusion = nn.Sequential(
            nn.Linear(d_model + input_vars, d_model), nn.GELU(),
            nn.LayerNorm(d_model), nn.Dropout(dropout))
        self.tail_attention = TailAwareAttention(d_model, n_heads, attn_dropout, tail_threshold)
        self.attn_norm = nn.LayerNorm(d_model)
        self.refine = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(dropout))
        self.refine_norm = nn.LayerNorm(d_model)

        # === Heads ===
        self.point_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2), nn.GELU(),
            nn.Linear(d_model // 2, self.output_vars))
        # monotone body gaps (between consecutive BODY levels), positive via softplus
        self.n_body = len(self.body_idx)
        self.body_gap_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_model // 2, self.output_vars * max(self.n_body - 1, 1)))
        # EVT tail heads
        self.upper_tail = GPDTailHead(d_model, self.output_vars, 'upper', self.tau_u_upper, xi_max, dropout)
        self.lower_tail = GPDTailHead(d_model, self.output_vars, 'lower', self.tau_u_lower, xi_max, dropout)

        # min body gaps from standard-normal spacing (tail-aware prior on the body)
        z = torch.sqrt(torch.tensor(2.0)) * torch.erfinv(2 * q - 1)
        z = z.clamp(-6, 6)
        body_levels = [self.quantiles[i] for i in self.body_idx]
        gaps = []
        for j in range(len(body_levels) - 1):
            zi = (torch.sqrt(torch.tensor(2.0)) * torch.erfinv(torch.tensor(2 * body_levels[j] - 1))).clamp(-6, 6)
            zn = (torch.sqrt(torch.tensor(2.0)) * torch.erfinv(torch.tensor(2 * body_levels[j + 1] - 1))).clamp(-6, 6)
            gaps.append(max(abs((zn - zi).item()) * 0.1, 0.01))
        self.register_buffer('body_min_gaps', torch.tensor(gaps).view(1, 1, 1, -1))

    # -------------------------------------------------------------- encoder
    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        x_n = self.instance_norm(x) if self.use_instance_scale else x
        local = self.local_encoder(x)
        g = self.global_encoder(self.input_proj(x_n))
        T_out = g.size(1)
        if local.size(1) != T_out:
            local = F.interpolate(local.transpose(1, 2), size=T_out, mode='linear',
                                  align_corners=False).transpose(1, 2)
        fused = self.scale_fusion(torch.cat([g, local], dim=-1))
        x_a = x
        if x.size(1) != fused.size(1):
            x_a = F.interpolate(x.transpose(1, 2), size=fused.size(1), mode='linear',
                                align_corners=False).transpose(1, 2)
        h = self.attn_norm(fused + self.tail_attention(fused, x_a))
        h = self.refine_norm(h + self.refine(h))
        return h

    # -------------------------------------------------------------- body
    def _body_cube(self, h: torch.Tensor, point: torch.Tensor):
        """Monotone body quantiles. Returns (cube_body [B,T,V,n_body], u_low, u_up)."""
        B, T, _ = h.shape
        V, nb = self.output_vars, self.n_body
        raw = self.body_gap_head(h).view(B, T, V, max(nb - 1, 1))
        gaps = F.softplus(raw) + self.body_min_gaps[..., :max(nb - 1, 1)]
        mpos = self.median_body_pos
        cube = torch.zeros(B, T, V, nb, device=h.device, dtype=h.dtype)
        cube[..., mpos] = point
        for k in range(mpos - 1, -1, -1):
            cube[..., k] = cube[..., k + 1] - gaps[..., k]
        for k in range(mpos + 1, nb):
            cube[..., k] = cube[..., k - 1] + gaps[..., k - 1]
        u_low = cube[..., 0]    # outermost lower body level (tau_u_lower)
        u_up = cube[..., -1]    # outermost upper body level (tau_u_upper)
        return cube, u_low, u_up

    def forward(self, x: torch.Tensor, x_mask: t.Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self._encode(x)
        point = self.point_head(h)
        body, u_low, u_up = self._body_cube(h, point)

        B, T, V = point.shape
        out = torch.zeros(B, T, V, self.n_quantiles, device=h.device, dtype=h.dtype)
        # place body levels
        for bi, qi in enumerate(self.body_idx):
            out[..., qi] = body[..., bi]
        # upper tail via GPD, anchored at u_up
        for qi in self.upper_idx:
            out[..., qi] = u_up + self.upper_tail.tail_offset(h, self.quantiles[qi])
        # lower tail via GPD, anchored at u_low
        for qi in self.lower_idx:
            out[..., qi] = u_low + self.lower_tail.tail_offset(h, self.quantiles[qi])
        return out

    @torch.no_grad()
    def predict_quantile(self, x: torch.Tensor, tau: float) -> torch.Tensor:
        """
        Answer an arbitrary quantile level ``tau`` (possibly outside the training
        grid, e.g. 0.999) by extrapolating through the fitted GPD tail.

        Returns: (B, T_out, V_out).
        """
        h = self._encode(x)
        point = self.point_head(h)
        _, u_low, u_up = self._body_cube(h, point)
        if tau > self.tau_u_upper:
            return u_up + self.upper_tail.tail_offset(h, tau)
        if tau < self.tau_u_lower:
            return u_low + self.lower_tail.tail_offset(h, tau)
        # inside the body: linear interpolation between bracketing body levels
        body, _, _ = self._body_cube(h, point)
        levels = [self.quantiles[i] for i in self.body_idx]
        for j in range(len(levels) - 1):
            if levels[j] <= tau <= levels[j + 1]:
                w = (tau - levels[j]) / (levels[j + 1] - levels[j])
                return (1 - w) * body[..., j] + w * body[..., j + 1]
        return point
