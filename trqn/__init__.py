#!/usr/bin/env python
# encoding: utf-8

"""
TRQN: Tail-Risk Quantile Network.

Core model implementation released with the paper
"Structurally Valid Tail-Risk Quantile Forecasting for High-Dimensional
Operational Time-Series".

Components:
- TailRiskQuantileNet      backbone (M1 multi-scale encoder, M2 magnitude-aware
                           attention, M4 monotone body assembly)
- TailRiskQuantileNetEVT   integrated model with the GPD tail head (M3)
- GPDTailHead              parametric extreme-value tail head, closed-form
                           off-grid tail queries
- MonotoneConformalCalibrator  split-conformal layer with the upward
                           projection (M5), preserving non-crossing
"""

from .tail_risk_quantile_net import TailRiskQuantileNet
from .trqn_evt import TailRiskQuantileNetEVT, GPDTailHead
from .conformal import MonotoneConformalCalibrator
