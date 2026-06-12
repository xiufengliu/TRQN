# TRQN: Structurally Valid Tail-Risk Quantile Forecasting

Core model implementation and supplementary material for the paper
*Structurally Valid Tail-Risk Quantile Forecasting for High-Dimensional Operational Time-Series*.

**Supplementary material:** [`supplementary.pdf`](supplementary.pdf)

## Contents

- `trqn/tail_risk_quantile_net.py` — TRQN backbone: multi-scale temporal encoding (M1), magnitude-aware tail attention (M2), and the monotone body assembly (M4) that makes the quantile cube non-crossing by construction
- `trqn/trqn_evt.py` — `GPDTailHead` (M3), the parametric extreme-value tail with closed-form off-grid tail queries, and `TailRiskQuantileNetEVT`, the integrated model
- `trqn/conformal.py` — `MonotoneConformalCalibrator` (M5): one-sided split-conformal offsets with the upward projection that preserves non-crossing
- `trqn/tail_risk_attention.py` — magnitude-aware attention modules

## Usage

Requires PyTorch and NumPy.

```python
import torch
from trqn import TailRiskQuantileNetEVT, MonotoneConformalCalibrator

quantiles = [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
model = TailRiskQuantileNetEVT(
    input_window_size=96, input_vars=7,
    output_window_size=96, output_vars=7,
    quantiles=quantiles, d_model=128, tail_threshold=0.1,
)
x = torch.randn(32, 96, 7)          # (batch, T, V)
cube = model(x)                      # (batch, H, V, K) non-crossing quantile cube
```

Conformal calibration on held-out residuals keeps the cube non-crossing while
adding finite-sample one-sided coverage; off-grid tail levels (e.g. 0.999) are
answered in closed form through the GPD head.

The training objective is the tail-weighted pinball loss with a tail-calibration
term and a differentiable expected-shortfall term weighted by `lambda_es`
(Eq. 5 of the paper); all hyperparameters used in the experiments are stated in
the paper (Section IV-D) and the supplementary material.
