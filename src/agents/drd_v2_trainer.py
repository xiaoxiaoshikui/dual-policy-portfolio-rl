from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .paper_baseline_models import EIIEPaperPolicy, MovementLSTMPredictor, RATPaperPolicy, RegimeLSTMPredictor


def weights_to_action(weights: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(weights, dtype=np.float32), 1e-8, None)
    normalized = clipped / float(clipped.sum())
    return np.log(normalized).astype(np.float32)


def post_return_weights_torch(
    weights: torch.Tensor,
    asset_returns: torch.Tensor,
    borrow_cost_rate: torch.Tensor | float = 0.0,
) -> torch.Tensor:
    asset_values = weights[..., :-1] * torch.clamp(1.0 + asset_returns, min=1e-8)
    borrow_cost = torch.as_tensor(borrow_cost_rate, dtype=weights.dtype, device=weights.device)
    if borrow_cost.ndim < weights[..., -1:].ndim:
        borrow_cost = borrow_cost.unsqueeze(-1)
    cash_value = weights[..., -1:] - borrow_cost
    gross_values = torch.cat([asset_values, cash_value], dim=-1)
    total = torch.clamp(gross_values.sum(dim=-1, keepdim=True), min=1e-8)
    return gross_values / total


@dataclass
class ExpertPenalties:
    turnover_lambda: float = 0.0
    downside_lambda: float = 0.0
    cash_drag_lambda: float = 0.0
    cash_reward_lambda: float = 0.0
    sparsity_lambda: float = 0.0


class HybridRiskGate:
    def __init__(
        self,
        *,
        theta_high: float,
        theta_low: float,
        min_dwell_steps: int,
        confidence_level: float,
        risk_window: int,
        prediction_weight: float,
    ) -> None:
        if theta_low >= theta_high:
            raise ValueError("theta_low must be strictly smaller than theta_high.")
        self.theta_high = float(theta_high)
        self.theta_low = float(theta_low)
        self.min_dwell_steps = int(min_dwell_steps)
        self.confidence_level = float(confidence_level)
        self.risk_window = int(risk_window)
        self.prediction_weight = float(prediction_weight)
        self._losses: deque[float] = deque(maxlen=self.risk_window)
        self.mode = "agg"
        self.mode_steps = 0

    def reset(self) -> None:
        self._losses.clear()
        self.mode = "agg"
        self.mode_steps = 0

    def update(self, reward: float) -> None:
        self._losses.append(float(max(0.0, -reward)))

    def realized_risk(self) -> float:
        if not self._losses:
            return 0.0
        arr = np.sort(np.array(self._losses, dtype=np.float32))[::-1]
        n_tail = max(1, int((1.0 - self.confidence_level) * len(arr)))
        return float(arr[:n_tail].mean())

    def score(self, down_prob: float) -> float:
        predictive_term = max(0.0, float(down_prob) - 0.5)
        return float(self.realized_risk() + self.prediction_weight * predictive_term)

    def select_mode(self, down_prob: float) -> tuple[str, float, float]:
        signal = self.score(down_prob)
        can_switch = self.mode_steps >= self.min_dwell_steps
        if self.mode == "agg" and can_switch and signal > self.theta_high:
            self.mode = "con"
            self.mode_steps = 0
        elif self.mode == "con" and can_switch and signal < self.theta_low:
            self.mode = "agg"
            self.mode_steps = 0
        return self.mode, signal, self.realized_risk()


class DRDv2Trainer:
    def __init__(
        self,
        *,
        train_env,
        test_env,
        device: str = "auto",
        theta_high: float = 0.03,
        theta_low: float = 0.015,
        min_dwell_steps: int = 10,
        confidence_level: float = 0.95,
        risk_window: int = 10,
        prediction_weight: float = 0.03,
        agg_updates: int = 400,
        con_updates: int = 400,
        batch_length: int = 64,
        refresh_interval: int = 20,
        learning_rate: float = 1e-3,
        agg_penalties: ExpertPenalties | None = None,
        con_penalties: ExpertPenalties | None = None,
        agg_max_leverage: float = 1.0,
        con_max_leverage: float = 1.0,
        agg_borrow_rate: float = 0.0,
        con_borrow_rate: float = 0.0,
        predictor_hidden_size: int = 32,
        predictor_epochs: int = 8,
        predictor_batch_size: int = 256,
        predictor_type: str = "movement",
        regime_horizon: int = 15,
        regime_margin: float = 0.001,
        regime_pretrain_updates: int = 120,
        regime_label_mode: str = "raw_return",
        regime_risk_penalty: float = 3.0,
        rat_temporal_channels: int = 32,
        rat_asset_embed_dim: int = 32,
        rat_num_heads: int = 4,
        eiie_temporal_channels: int = 32,
        training_variant: str = "candidate_hard",
        soft_gate_min_weight: float = 0.2,
        soft_gate_scale: float = 4.0,
        gate_calibrate: bool = False,
        gate_con_share_target: float = 0.19,
        gate_calibrate_tolerance: float = 0.02,
        seed: int = 42,
    ) -> None:
        self.train_env = train_env
        self.test_env = test_env
        self.device = torch.device("cuda" if device == "auto" and torch.cuda.is_available() else device if device != "auto" else "cpu")
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.learning_rate = float(learning_rate)
        self.agg_updates = int(agg_updates)
        self.con_updates = int(con_updates)
        self.batch_length = int(batch_length)
        self.refresh_interval = int(refresh_interval)
        self.predictor_hidden_size = int(predictor_hidden_size)
        self.predictor_epochs = int(predictor_epochs)
        self.predictor_batch_size = int(predictor_batch_size)
        self.predictor_type = str(predictor_type).strip().lower()
        self.regime_horizon = int(regime_horizon)
        self.regime_margin = float(regime_margin)
        self.regime_pretrain_updates = int(regime_pretrain_updates)
        self.regime_label_mode = str(regime_label_mode).strip().lower()
        self.regime_risk_penalty = float(regime_risk_penalty)
        self.training_variant = str(training_variant).strip().lower()
        self.soft_gate_min_weight = float(soft_gate_min_weight)
        self.soft_gate_scale = float(soft_gate_scale)
        self.agg_max_leverage = float(agg_max_leverage)
        self.con_max_leverage = float(con_max_leverage)
        self.agg_borrow_rate = float(agg_borrow_rate)
        self.con_borrow_rate = float(con_borrow_rate)
        self.agg_penalties = agg_penalties or ExpertPenalties(turnover_lambda=0.01, cash_drag_lambda=0.02)
        self.con_penalties = con_penalties or ExpertPenalties(turnover_lambda=0.04, downside_lambda=0.75, cash_reward_lambda=0.05)

        if self.training_variant not in {"candidate_hard", "full_expert", "soft_gate"}:
            raise ValueError("training_variant must be one of: candidate_hard, full_expert, soft_gate.")
        if self.predictor_type not in {"movement", "regime"}:
            raise ValueError("predictor_type must be one of: movement, regime.")
        if self.regime_label_mode not in {"raw_return", "risk_adjusted"}:
            raise ValueError("regime_label_mode must be one of: raw_return, risk_adjusted.")
        if not 0.0 < self.soft_gate_min_weight <= 1.0:
            raise ValueError("soft_gate_min_weight must be in (0, 1].")
        if self.soft_gate_scale <= 0.0:
            raise ValueError("soft_gate_scale must be positive.")
        if self.regime_horizon <= 0:
            raise ValueError("regime_horizon must be positive.")
        if self.regime_pretrain_updates <= 0:
            raise ValueError("regime_pretrain_updates must be positive.")
        if self.regime_risk_penalty < 0.0:
            raise ValueError("regime_risk_penalty must be non-negative.")
        if self.agg_max_leverage <= 0.0 or self.con_max_leverage <= 0.0:
            raise ValueError("agg_max_leverage and con_max_leverage must be positive.")
        if self.agg_borrow_rate < 0.0 or self.con_borrow_rate < 0.0:
            raise ValueError("agg_borrow_rate and con_borrow_rate must be non-negative.")

        self.gate_calibrate = bool(gate_calibrate)
        self.gate_con_share_target = float(gate_con_share_target)
        self.gate_calibrate_tolerance = float(gate_calibrate_tolerance)

        self.gate = HybridRiskGate(
            theta_high=theta_high,
            theta_low=theta_low,
            min_dwell_steps=min_dwell_steps,
            confidence_level=confidence_level,
            risk_window=risk_window,
            prediction_weight=prediction_weight,
        )

        self.agg_policy = RATPaperPolicy(
            num_assets=train_env.num_assets,
            window_size=train_env.window_size,
            num_features=train_env.num_features,
            temporal_channels=rat_temporal_channels,
            asset_embed_dim=rat_asset_embed_dim,
            num_heads=rat_num_heads,
        ).to(self.device)
        self.con_policy = EIIEPaperPolicy(
            num_assets=train_env.num_assets,
            window_size=train_env.window_size,
            num_features=train_env.num_features,
            temporal_channels=eiie_temporal_channels,
        ).to(self.device)
        predictor_input_features = train_env.num_features if self.predictor_type == "movement" else (train_env.num_assets * train_env.num_features)
        predictor_cls = MovementLSTMPredictor if self.predictor_type == "movement" else RegimeLSTMPredictor
        self.predictor = predictor_cls(
            num_features=predictor_input_features,
            hidden_size=self.predictor_hidden_size,
        ).to(self.device)
        self.train_stats: dict = {}

    def _regime_window_utility(self, memory: dict[str, np.ndarray], start_idx: int, horizon: int) -> float:
        start_value = float(max(memory["portfolio_value"][start_idx], 1e-8))
        end_value = float(max(memory["portfolio_value"][start_idx + horizon], 1e-8))
        cumulative_return = (end_value / start_value) - 1.0
        if self.regime_label_mode == "raw_return":
            return float(cumulative_return)

        path = memory["portfolio_value"][start_idx : start_idx + horizon + 1].astype(np.float64)
        step_returns = np.diff(path) / np.maximum(path[:-1], 1e-8)
        downside_mean = float(np.maximum(0.0, -step_returns).mean()) if len(step_returns) else 0.0
        return float(cumulative_return - self.regime_risk_penalty * downside_mean)

    def _mode_profile(self, mode: str) -> tuple[float, float]:
        if str(mode).startswith("con"):
            return self.con_max_leverage, self.con_borrow_rate
        return self.agg_max_leverage, self.agg_borrow_rate

    def _apply_leverage_profile(self, target_weights: torch.Tensor, max_leverage: float) -> torch.Tensor:
        risky_raw = torch.clamp(target_weights[:-1], min=0.0)
        risky_sum_raw = risky_raw.sum()
        if float(risky_sum_raw.detach().cpu()) <= 1e-8:
            zero = torch.zeros_like(risky_raw)
            one = torch.tensor([1.0], dtype=target_weights.dtype, device=target_weights.device)
            return torch.cat([zero, one], dim=0)
        risky_sum = torch.clamp(risky_sum_raw, min=1e-8)
        risky_exposure = torch.tensor(float(max_leverage), dtype=target_weights.dtype, device=target_weights.device) * risky_sum
        risky_weights = risky_raw / risky_sum * risky_exposure
        cash_weight = 1.0 - risky_exposure
        return torch.cat([risky_weights, cash_weight.unsqueeze(0)], dim=0)

    def _simulate_target_weights(
        self,
        target_weights: torch.Tensor,
        current_weights: torch.Tensor,
        steps_since_rebalance: int,
        asset_returns: torch.Tensor,
        *,
        no_trade_band: float,
        rebalance_interval: int,
        trade_fee: float,
        borrow_rate: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, torch.Tensor]:
        executed_weights = target_weights
        if rebalance_interval > 1 and steps_since_rebalance < (rebalance_interval - 1):
            executed_weights = current_weights
        else:
            candidate_turnover = 0.5 * torch.abs(target_weights - current_weights).sum()
            if no_trade_band > 0 and float(candidate_turnover.detach().cpu()) < no_trade_band:
                executed_weights = current_weights

        turnover = 0.5 * torch.abs(executed_weights - current_weights).sum()
        cost_rate = torch.clamp(torch.tensor(float(trade_fee), device=self.device) * turnover, max=0.99)
        gross_return = (executed_weights[:-1] * asset_returns).sum()
        gross_exposure = torch.clamp(executed_weights[:-1].sum(), min=0.0)
        borrow_cost_rate = torch.clamp(gross_exposure - 1.0, min=0.0) * float(borrow_rate)
        pre_fee_multiplier = torch.clamp(1.0 + gross_return - borrow_cost_rate, min=1e-8)
        net_multiplier = torch.clamp((1.0 - cost_rate) * pre_fee_multiplier, min=1e-8)
        next_weights = post_return_weights_torch(executed_weights, asset_returns, borrow_cost_rate)
        next_steps_since_rebalance = 0 if float(turnover.detach().cpu()) > 1e-8 else steps_since_rebalance + 1
        return next_weights, turnover, gross_return, borrow_cost_rate, next_steps_since_rebalance, net_multiplier

    def _build_movement_predictor_dataset(self) -> tuple[np.ndarray, np.ndarray]:
        samples: list[np.ndarray] = []
        labels: list[np.ndarray] = []
        for tick in range(self.train_env.start_tick, self.train_env.end_tick + 1):
            samples.append(self.train_env._feature_tensor[tick - self.train_env.window_size : tick])
            labels.append((self.train_env._close_returns[tick] > 0).astype(np.float32))
        x = np.stack(samples).astype(np.float32)
        y = np.stack(labels).astype(np.float32)
        t_steps, _, num_assets, num_features = x.shape
        x = x.transpose(0, 2, 1, 3).reshape(t_steps * num_assets, self.train_env.window_size, num_features)
        y = y.reshape(t_steps * num_assets)
        return x, y

    def _build_regime_predictor_dataset(self) -> tuple[np.ndarray, np.ndarray, dict]:
        num_steps = self.train_env.end_tick - self.train_env.start_tick + 1
        horizon = min(self.regime_horizon, max(1, num_steps - 1))
        max_start_idx = num_steps - horizon
        agg_memory = self._build_memory(self.agg_policy, mode="agg")
        con_memory = self._build_memory(self.con_policy, mode="con")

        def collect_samples(margin: float) -> tuple[np.ndarray, np.ndarray]:
            samples: list[np.ndarray] = []
            labels: list[float] = []
            for idx in range(0, max_start_idx):
                tick = self.train_env.start_tick + idx
                agg_utility = self._regime_window_utility(agg_memory, idx, horizon)
                con_utility = self._regime_window_utility(con_memory, idx, horizon)
                diff = con_utility - agg_utility
                if abs(diff) <= margin:
                    continue
                label = 1.0 if diff > 0 else 0.0
                window = self.train_env._feature_tensor[tick - self.train_env.window_size : tick]
                samples.append(window.reshape(self.train_env.window_size, self.train_env.num_assets * self.train_env.num_features))
                labels.append(label)
            if not samples:
                return (
                    np.empty((0, self.train_env.window_size, self.train_env.num_assets * self.train_env.num_features), dtype=np.float32),
                    np.empty((0,), dtype=np.float32),
                )
            return np.stack(samples).astype(np.float32), np.asarray(labels, dtype=np.float32)

        x, y = collect_samples(self.regime_margin)
        margin_used = float(self.regime_margin)
        fallback_used = False
        if len(y) < max(128, int(0.20 * max_start_idx)):
            x, y = collect_samples(0.0)
            margin_used = 0.0
            fallback_used = True
        if len(y) == 0:
            raise RuntimeError("Regime predictor dataset is empty after label generation.")
        meta = {
            "regime_horizon": int(horizon),
            "regime_label_mode": self.regime_label_mode,
            "regime_risk_penalty": round(float(self.regime_risk_penalty), 6),
            "regime_margin_used": round(float(margin_used), 6),
            "regime_label_fallback_zero_margin": bool(fallback_used),
            "regime_label_count": int(len(y)),
            "regime_label_con_share": round(float(np.mean(y)), 6),
            "regime_label_agg_share": round(float(1.0 - np.mean(y)), 6),
        }
        return x, y, meta

    def _pretrain_regime_experts(self) -> dict:
        all_ticks = self._all_candidate_ticks()
        agg_stats = self._train_expert(
            policy=self.agg_policy,
            mode="agg_pretrain",
            penalties=self.agg_penalties,
            candidate_ticks=all_ticks,
            num_updates=self.regime_pretrain_updates,
        )
        con_stats = self._train_expert(
            policy=self.con_policy,
            mode="con_pretrain",
            penalties=self.con_penalties,
            candidate_ticks=all_ticks,
            num_updates=self.regime_pretrain_updates,
        )
        return {
            **agg_stats,
            **con_stats,
            "regime_pretrain_updates": int(self.regime_pretrain_updates),
        }

    def train_predictor(self) -> dict:
        if self.predictor_type == "movement":
            x, y = self._build_movement_predictor_dataset()
            dataset_meta = {}
            pos_weight = None
        else:
            dataset_meta = self._pretrain_regime_experts()
            x, y, label_meta = self._build_regime_predictor_dataset()
            dataset_meta.update(label_meta)
            positives = max(float(y.sum()), 1.0)
            negatives = max(float(len(y) - y.sum()), 1.0)
            pos_weight = torch.tensor(negatives / positives, dtype=torch.float32, device=self.device)
        indices = np.arange(len(x))
        optimizer = torch.optim.Adam(self.predictor.parameters(), lr=1e-3)
        losses: list[float] = []

        self.predictor.train()
        for _ in range(self.predictor_epochs):
            self.rng.shuffle(indices)
            for start in range(0, len(indices), self.predictor_batch_size):
                batch_idx = indices[start : start + self.predictor_batch_size]
                xb = torch.as_tensor(x[batch_idx], dtype=torch.float32, device=self.device)
                yb = torch.as_tensor(y[batch_idx], dtype=torch.float32, device=self.device)
                logits = self.predictor(xb)
                if pos_weight is None:
                    loss = F.binary_cross_entropy_with_logits(logits, yb)
                else:
                    loss = F.binary_cross_entropy_with_logits(logits, yb, pos_weight=pos_weight)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                losses.append(float(loss.detach().cpu()))

        self.predictor.eval()
        with torch.no_grad():
            logits = self.predictor(torch.as_tensor(x, dtype=torch.float32, device=self.device))
            probs = torch.sigmoid(logits)
            acc = float(((probs >= 0.5).float() == torch.as_tensor(y, dtype=torch.float32, device=self.device)).float().mean().cpu())
        return {
            "predictor_type": self.predictor_type,
            "movement_predictor_loss_mean": round(float(np.mean(losses)), 6) if losses else None,
            "movement_predictor_loss_last": round(float(losses[-1]), 6) if losses else None,
            "movement_predictor_accuracy": round(acc, 6),
            **dataset_meta,
        }

    def _predict_gate_signal_window(self, window: torch.Tensor) -> torch.Tensor:
        if self.predictor_type == "movement":
            per_asset = window.permute(0, 2, 1, 3).contiguous()
            flat = per_asset.view(window.shape[0] * self.train_env.num_assets, self.train_env.window_size, self.train_env.num_features)
            logits = self.predictor(flat)
            up_prob = torch.sigmoid(logits).view(window.shape[0], self.train_env.num_assets)
            return 1.0 - up_prob.mean(dim=1)
        flat = window.reshape(window.shape[0], self.train_env.window_size, self.train_env.num_assets * self.train_env.num_features)
        logits = self.predictor(flat)
        return torch.sigmoid(logits)

    def _compute_training_signals(self) -> dict[str, np.ndarray]:
        feature_tensor = torch.as_tensor(self.train_env._feature_tensor, dtype=torch.float32, device=self.device)
        market_returns = self.train_env._close_returns[self.train_env.start_tick : self.train_env.end_tick + 1].mean(axis=1)

        losses = deque(maxlen=self.gate.risk_window)
        risk_values: list[float] = []
        for ret in market_returns:
            losses.append(float(max(0.0, -ret)))
            arr = np.sort(np.array(losses, dtype=np.float32))[::-1]
            n_tail = max(1, int((1.0 - self.gate.confidence_level) * len(arr)))
            risk_values.append(float(arr[:n_tail].mean()))

        windows = []
        for tick in range(self.train_env.start_tick, self.train_env.end_tick + 1):
            windows.append(feature_tensor[tick - self.train_env.window_size : tick])
        stacked = torch.stack(windows, dim=0)
        self.predictor.eval()
        with torch.no_grad():
            predictor_signal = self._predict_gate_signal_window(stacked).detach().cpu().numpy()

        centered_probs = np.maximum(0.0, predictor_signal - 0.5)
        scores = np.array(risk_values, dtype=np.float32) + self.gate.prediction_weight * centered_probs
        return {
            "ticks": np.arange(self.train_env.start_tick, self.train_env.end_tick + 1, dtype=np.int32),
            "risk": np.array(risk_values, dtype=np.float32),
            "down_prob": predictor_signal.astype(np.float32),
            "score": scores.astype(np.float32),
        }

    def _candidate_ticks(self, signals: dict[str, np.ndarray], mode: str) -> np.ndarray:
        ticks = signals["ticks"]
        score = signals["score"]
        if mode == "con":
            chosen = ticks[score > self.gate.theta_high]
            if len(chosen) < 32:
                quantile = np.quantile(score, 0.75)
                chosen = ticks[score >= quantile]
        else:
            chosen = ticks[score < self.gate.theta_low]
            if len(chosen) < 32:
                chosen = ticks
        max_start = max(self.train_env.start_tick, self.train_env.end_tick - self.batch_length + 1)
        chosen = chosen[chosen <= max_start]
        if len(chosen) == 0:
            chosen = np.arange(self.train_env.start_tick, max_start + 1, dtype=np.int32)
        return chosen.astype(np.int32)

    def _all_candidate_ticks(self) -> np.ndarray:
        max_start = max(self.train_env.start_tick, self.train_env.end_tick - self.batch_length + 1)
        return np.arange(self.train_env.start_tick, max_start + 1, dtype=np.int32)

    def _soft_weight(self, *, score: float, mode: str) -> float:
        midpoint = 0.5 * (self.gate.theta_high + self.gate.theta_low)
        width = max(self.gate.theta_high - self.gate.theta_low, 1e-6)
        normalized = (float(score) - midpoint) / width
        con_pref = 1.0 / (1.0 + np.exp(-self.soft_gate_scale * normalized))
        if mode == "con":
            raw = con_pref
        else:
            raw = 1.0 - con_pref
        return float(self.soft_gate_min_weight + (1.0 - self.soft_gate_min_weight) * raw)

    def _soft_weight_array(self, *, scores: np.ndarray, mode: str) -> np.ndarray:
        return np.array([self._soft_weight(score=float(score), mode=mode) for score in scores], dtype=np.float32)

    def _build_memory(self, policy: torch.nn.Module, *, mode: str) -> dict[str, np.ndarray]:
        num_steps = self.train_env.end_tick - self.train_env.start_tick + 1
        pvm = np.zeros((num_steps + 1, self.train_env.num_assets + 1), dtype=np.float32)
        pvm[0, -1] = 1.0
        values = np.ones(num_steps + 1, dtype=np.float32)
        turnovers = np.zeros(num_steps + 1, dtype=np.float32)
        rebalance_steps = np.zeros(num_steps + 1, dtype=np.int32)

        feature_tensor = torch.as_tensor(self.train_env._feature_tensor, dtype=torch.float32, device=self.device)
        close_returns = torch.as_tensor(self.train_env._close_returns, dtype=torch.float32, device=self.device)

        current_weights = torch.as_tensor(pvm[0], dtype=torch.float32, device=self.device)
        portfolio_value = torch.tensor(self.train_env.initial_cash, dtype=torch.float32, device=self.device)
        previous_turnover = torch.tensor(0.0, dtype=torch.float32, device=self.device)
        steps_since_rebalance = self.train_env.rebalance_interval - 1
        max_leverage, borrow_rate = self._mode_profile(mode)

        policy.eval()
        with torch.no_grad():
            for idx, tick in enumerate(range(self.train_env.start_tick, self.train_env.end_tick + 1)):
                window = feature_tensor[tick - self.train_env.window_size : tick].unsqueeze(0)
                state = torch.stack(
                    [
                        torch.log(torch.clamp(portfolio_value / self.train_env.initial_cash, min=1e-8)),
                        previous_turnover,
                    ]
                ).unsqueeze(0)
                target = policy.forward_from_parts(window, current_weights.unsqueeze(0), state).squeeze(0)
                target_weights = self._apply_leverage_profile(target, max_leverage=max_leverage)
                next_weights, turnover, _, _, steps_since_rebalance, net_multiplier = self._simulate_target_weights(
                    target_weights,
                    current_weights,
                    steps_since_rebalance,
                    close_returns[tick],
                    no_trade_band=self.train_env.no_trade_band,
                    rebalance_interval=self.train_env.rebalance_interval,
                    trade_fee=self.train_env.trade_fee,
                    borrow_rate=borrow_rate,
                )
                portfolio_value = portfolio_value * net_multiplier
                current_weights = next_weights
                previous_turnover = turnover
                pvm[idx + 1] = current_weights.detach().cpu().numpy().astype(np.float32)
                values[idx + 1] = float(portfolio_value.detach().cpu())
                turnovers[idx + 1] = float(previous_turnover.detach().cpu())
                rebalance_steps[idx + 1] = int(steps_since_rebalance)
        return {
            "weights": pvm,
            "portfolio_value": values,
            "turnover": turnovers,
            "steps_since_rebalance": rebalance_steps,
        }

    def _batch_loss(
        self,
        *,
        policy: torch.nn.Module,
        penalties: ExpertPenalties,
        feature_tensor: torch.Tensor,
        close_returns: torch.Tensor,
        batch_start: int,
        init_weights: np.ndarray,
        init_portfolio_value: float,
        init_turnover: float,
        init_steps_since_rebalance: int,
        mode: str,
        score_by_tick: np.ndarray | None = None,
    ) -> torch.Tensor:
        current_weights = torch.as_tensor(init_weights, dtype=torch.float32, device=self.device)
        portfolio_value = torch.tensor(float(init_portfolio_value), dtype=torch.float32, device=self.device)
        previous_turnover = torch.tensor(float(init_turnover), dtype=torch.float32, device=self.device)
        steps_since_rebalance = int(init_steps_since_rebalance)
        rewards: list[torch.Tensor] = []
        step_weights: list[torch.Tensor] = []
        max_leverage, borrow_rate = self._mode_profile(mode)

        batch_end = min(batch_start + self.batch_length - 1, self.train_env.end_tick)
        for tick in range(batch_start, batch_end + 1):
            window = feature_tensor[tick - self.train_env.window_size : tick].unsqueeze(0)
            state = torch.stack(
                [
                    torch.log(torch.clamp(portfolio_value / self.train_env.initial_cash, min=1e-8)),
                    previous_turnover,
                ]
            ).unsqueeze(0)
            target = policy.forward_from_parts(window, current_weights.unsqueeze(0), state).squeeze(0)
            target_weights = self._apply_leverage_profile(target, max_leverage=max_leverage)
            next_weights, turnover, gross_return, _, steps_since_rebalance, net_multiplier = self._simulate_target_weights(
                target_weights,
                current_weights,
                steps_since_rebalance,
                close_returns[tick],
                no_trade_band=self.train_env.no_trade_band,
                rebalance_interval=self.train_env.rebalance_interval,
                trade_fee=self.train_env.trade_fee,
                borrow_rate=borrow_rate,
            )
            reward = torch.log(net_multiplier)
            reward = reward - penalties.turnover_lambda * turnover
            reward = reward - penalties.downside_lambda * torch.relu(-gross_return)
            cash_weight = torch.relu(target_weights[-1])
            reward = reward - penalties.cash_drag_lambda * cash_weight
            reward = reward + penalties.cash_reward_lambda * cash_weight
            if penalties.sparsity_lambda > 0.0:
                risky_weights = torch.clamp(target_weights[:-1], min=0.0)
                risky_mass = risky_weights.sum()
                if float(risky_mass.detach().cpu()) > 1e-6:
                    risky_dist = torch.clamp(risky_weights / risky_mass, min=1e-8)
                    entropy = -(risky_dist * torch.log(risky_dist)).sum() / np.log(max(self.train_env.num_assets, 2))
                    reward = reward - penalties.sparsity_lambda * entropy
            if self.training_variant == "soft_gate" and score_by_tick is not None:
                step_weight = torch.tensor(
                    self._soft_weight(score=float(score_by_tick[tick - self.train_env.start_tick]), mode=mode),
                    dtype=torch.float32,
                    device=self.device,
                )
            else:
                step_weight = torch.tensor(1.0, dtype=torch.float32, device=self.device)
            rewards.append(step_weight * reward)
            step_weights.append(step_weight)

            portfolio_value = portfolio_value * net_multiplier
            current_weights = next_weights
            previous_turnover = turnover

        return -torch.stack(rewards).sum() / torch.clamp(torch.stack(step_weights).sum(), min=1e-8)

    def _train_expert(
        self,
        *,
        policy: torch.nn.Module,
        mode: str,
        penalties: ExpertPenalties,
        candidate_ticks: np.ndarray,
        num_updates: int,
        score_by_tick: np.ndarray | None = None,
    ) -> dict:
        optimizer = torch.optim.Adam(policy.parameters(), lr=self.learning_rate)
        feature_tensor = torch.as_tensor(self.train_env._feature_tensor, dtype=torch.float32, device=self.device)
        close_returns = torch.as_tensor(self.train_env._close_returns, dtype=torch.float32, device=self.device)
        memory = self._build_memory(policy, mode=mode)
        refreshes = 1
        losses: list[float] = []
        policy.train()

        for update in range(1, num_updates + 1):
            if update > 1 and (update - 1) % max(1, self.refresh_interval) == 0:
                memory = self._build_memory(policy, mode=mode)
                refreshes += 1
                policy.train()

            batch_start = int(self.rng.choice(candidate_ticks))
            mem_idx = batch_start - self.train_env.start_tick
            loss = self._batch_loss(
                policy=policy,
                penalties=penalties,
                feature_tensor=feature_tensor,
                close_returns=close_returns,
                batch_start=batch_start,
                init_weights=memory["weights"][mem_idx],
                init_portfolio_value=float(memory["portfolio_value"][mem_idx]),
                init_turnover=float(memory["turnover"][mem_idx]),
                init_steps_since_rebalance=int(memory["steps_since_rebalance"][mem_idx]),
                mode=mode,
                score_by_tick=score_by_tick,
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))

        return {
            f"{mode}_loss_mean": round(float(np.mean(losses)), 6) if losses else None,
            f"{mode}_loss_last": round(float(losses[-1]), 6) if losses else None,
            f"{mode}_refresh_count": int(refreshes),
            f"{mode}_candidate_ticks": int(len(candidate_ticks)),
        }

    def _calibrate_gate_threshold(self, signals: dict) -> dict:
        """Binary-search theta_high so training-period con_share hits the target.

        Only adjusts theta_high (upper bound). theta_low is left unchanged.
        Returns a dict of calibration diagnostics.
        """
        scores = signals["score"]
        theta_high_before = float(self.gate.theta_high)
        lo = float(self.gate.theta_low) + 1e-6
        hi = float(scores.max()) + 1e-6
        best_theta = theta_high_before
        for _ in range(40):
            mid = (lo + hi) / 2.0
            con_share = float(np.mean(scores > mid))
            if abs(con_share - self.gate_con_share_target) <= self.gate_calibrate_tolerance:
                best_theta = mid
                break
            if con_share > self.gate_con_share_target:
                lo = mid
            else:
                hi = mid
            best_theta = mid
        self.gate.theta_high = float(best_theta)
        calibrated_con_share = float(np.mean(scores > best_theta))
        return {
            "gate_calibrate": True,
            "gate_theta_high_before": round(theta_high_before, 6),
            "gate_theta_high_after": round(float(best_theta), 6),
            "gate_con_share_target": round(self.gate_con_share_target, 6),
            "gate_calibrated_con_share": round(calibrated_con_share, 6),
        }

    def train(self) -> dict:
        predictor_stats = self.train_predictor()
        signals = self._compute_training_signals()
        calibration_stats: dict = {"gate_calibrate": False}
        if self.gate_calibrate:
            calibration_stats = self._calibrate_gate_threshold(signals)
        if self.training_variant == "candidate_hard":
            agg_candidates = self._candidate_ticks(signals, "agg")
            con_candidates = self._candidate_ticks(signals, "con")
        else:
            agg_candidates = self._all_candidate_ticks()
            con_candidates = self._all_candidate_ticks()
        num_signal_ticks = max(1, int(len(signals["ticks"])))
        score = signals["score"]
        risk = signals["risk"]
        down_prob = signals["down_prob"]
        train_signal_agg_share = float(np.mean(score < self.gate.theta_low))
        train_signal_con_share = float(np.mean(score > self.gate.theta_high))
        train_signal_middle_share = max(0.0, 1.0 - train_signal_agg_share - train_signal_con_share)
        agg_weight_mean = 1.0
        con_weight_mean = 1.0
        if self.training_variant == "soft_gate":
            agg_weight_mean = float(np.mean(self._soft_weight_array(scores=score, mode="agg")))
            con_weight_mean = float(np.mean(self._soft_weight_array(scores=score, mode="con")))

        agg_stats = self._train_expert(
            policy=self.agg_policy,
            mode="agg",
            penalties=self.agg_penalties,
            candidate_ticks=agg_candidates,
            num_updates=self.agg_updates,
            score_by_tick=score if self.training_variant == "soft_gate" else None,
        )
        con_stats = self._train_expert(
            policy=self.con_policy,
            mode="con",
            penalties=self.con_penalties,
            candidate_ticks=con_candidates,
            num_updates=self.con_updates,
            score_by_tick=score if self.training_variant == "soft_gate" else None,
        )
        self.train_stats = {
            **predictor_stats,
            **calibration_stats,
            **agg_stats,
            **con_stats,
            "training_variant": self.training_variant,
            "agg_updates": int(self.agg_updates),
            "con_updates": int(self.con_updates),
            "batch_length": int(self.batch_length),
            "refresh_interval": int(self.refresh_interval),
            "soft_gate_min_weight": round(float(self.soft_gate_min_weight), 6),
            "soft_gate_scale": round(float(self.soft_gate_scale), 6),
            "agg_max_leverage": round(float(self.agg_max_leverage), 6),
            "con_max_leverage": round(float(self.con_max_leverage), 6),
            "agg_borrow_rate": round(float(self.agg_borrow_rate), 6),
            "con_borrow_rate": round(float(self.con_borrow_rate), 6),
            "agg_sparsity_lambda": round(float(self.agg_penalties.sparsity_lambda), 6),
            "con_sparsity_lambda": round(float(self.con_penalties.sparsity_lambda), 6),
            "train_signal_tick_count": int(num_signal_ticks),
            "train_signal_mean": round(float(np.mean(signals["score"])), 6),
            "train_signal_std": round(float(np.std(score)), 6),
            "train_signal_p25": round(float(np.quantile(score, 0.25)), 6),
            "train_signal_p50": round(float(np.quantile(score, 0.50)), 6),
            "train_signal_p75": round(float(np.quantile(score, 0.75)), 6),
            "train_signal_p90": round(float(np.quantile(score, 0.90)), 6),
            "train_risk_mean": round(float(np.mean(risk)), 6),
            "train_risk_p75": round(float(np.quantile(risk, 0.75)), 6),
            "train_risk_p90": round(float(np.quantile(risk, 0.90)), 6),
            "train_predictor_signal_mean": round(float(np.mean(down_prob)), 6),
            "train_predictor_signal_std": round(float(np.std(down_prob)), 6),
            "train_down_prob_mean": round(float(np.mean(signals["down_prob"])), 6),
            "train_down_prob_std": round(float(np.std(down_prob)), 6),
            "train_signal_agg_share": round(train_signal_agg_share, 6),
            "train_signal_con_share": round(train_signal_con_share, 6),
            "train_signal_middle_share": round(train_signal_middle_share, 6),
            "agg_candidate_share": round(float(len(agg_candidates) / num_signal_ticks), 6),
            "con_candidate_share": round(float(len(con_candidates) / num_signal_ticks), 6),
            "agg_training_weight_mean": round(float(agg_weight_mean), 6),
            "con_training_weight_mean": round(float(con_weight_mean), 6),
            }
        return dict(self.train_stats)

    def _predictive_signal_from_obs(self, obs: np.ndarray) -> float:
        window_flat_dim = self.test_env.window_size * self.test_env.num_assets * self.test_env.num_features
        window = np.asarray(obs[:window_flat_dim], dtype=np.float32).reshape(
            self.test_env.window_size,
            self.test_env.num_assets,
            self.test_env.num_features,
        )
        window_t = torch.as_tensor(window, dtype=torch.float32, device=self.device).unsqueeze(0)
        self.predictor.eval()
        with torch.no_grad():
            prob = self._predict_gate_signal_window(window_t)[0]
        return float(prob.detach().cpu())

    def evaluate(self, *, n_episodes: int = 1, seed: int = 42) -> tuple[list[float], list[dict]]:
        rewards: list[float] = []
        history: list[dict] = []
        rng = np.random.default_rng(seed)
        self.agg_policy.eval()
        self.con_policy.eval()

        for episode in range(n_episodes):
            obs, _ = self.test_env.reset(seed=int(rng.integers(1_000_000)))
            self.gate.reset()
            done = False
            ep_reward = 0.0
            while not done:
                predictor_signal = self._predictive_signal_from_obs(obs)
                mode, gate_score, realized_risk = self.gate.select_mode(predictor_signal)
                policy = self.con_policy if mode == "con" else self.agg_policy
                max_leverage, borrow_rate = self._mode_profile(mode)
                self.test_env.set_execution_profile(max_leverage=max_leverage, borrow_rate=borrow_rate)
                obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
                with torch.no_grad():
                    weights = policy(obs_tensor).squeeze(0).detach().cpu().numpy()
                action = weights_to_action(weights)
                obs, reward, terminated, truncated, info = self.test_env.step(action)
                done = bool(terminated or truncated)
                self.gate.update(float(reward))
                self.gate.mode_steps += 1
                info["mode"] = mode
                info["risk"] = float(realized_risk)
                info["gate_score"] = float(gate_score)
                info["down_prob"] = float(predictor_signal)
                info["predictor_signal"] = float(predictor_signal)
                info["predictor_type"] = self.predictor_type
                info["episode_id"] = int(episode)
                ep_reward += float(reward)
            rewards.append(ep_reward)
            history.extend(list(self.test_env.history))
        return rewards, history

    def save(self, output_dir) -> None:
        torch.save(self.agg_policy.state_dict(), output_dir / "drd_v2_agg.pt")
        torch.save(self.con_policy.state_dict(), output_dir / "drd_v2_con.pt")
        torch.save(self.predictor.state_dict(), output_dir / "drd_v2_predictor.pt")
