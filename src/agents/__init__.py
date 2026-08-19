"""
agents package — RL policy implementations for the PAM trading system.

Primary API (use this for all new work):
    DualPPOTrainer        — two-policy PPO with CVaR-based risk switching
    SlidingWindowRiskMeasure — rolling-window CVaR risk estimator
    RiskPenaltyWrapper    — Gymnasium wrapper that applies risk-adjusted reward
"""
# Primary API — use this for all new work.
from .dual_ppo_trainer import (
    DualPPOTrainer,
    SlidingWindowRiskMeasure,
    RiskPenaltyWrapper,
)
from .drd_v2_trainer import DRDv2Trainer, ExpertPenalties, HybridRiskGate

# Legacy names retained for reference only.
# gen1_ppo.py contains known structural bugs (see file header).
# Do NOT use these in new code.
from .gen1_ppo import (
    CustomPPO        as _LegacyCustomPPO,
    CustomPolicy1    as _LegacyCustomPolicy1,
    CustomPolicy2    as _LegacyCustomPolicy2,
)

__all__ = [
    # current
    "DualPPOTrainer",
    "SlidingWindowRiskMeasure",
    "RiskPenaltyWrapper",
    "DRDv2Trainer",
    "ExpertPenalties",
    "HybridRiskGate",
]
