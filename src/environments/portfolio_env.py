"""
Market-level multi-asset portfolio environment.

This environment is the portfolio analogue of the legacy single-stock envs:
one episode represents one market, the observation contains joint information
from multiple assets, and the reward is based on the whole portfolio value.
"""

from __future__ import annotations

from typing import Sequence

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces


REQUIRED_FIELDS = ("Open", "High", "Low", "Close", "Volume")


class PortfolioMarketEnv(gym.Env):
    """
    Portfolio environment with an explicit cash bucket and optional leverage.

    Action
    ------
    Raw logits of shape `(num_assets + 1,)`. They are transformed by softmax
    into base weights over `[asset_1, ..., asset_N, cash]`, then the risky
    sleeve is scaled up to `max_leverage`.

    Observation
    -----------
    A flattened vector containing:
      1. rolling per-asset feature window of shape (window_size, num_assets, F)
      2. current portfolio weights (num_assets + 1)
      3. two scalar portfolio state features:
         - log(portfolio_value / initial_cash)
         - previous turnover

    Reward
    ------
    Portfolio log return after transaction costs and borrowing cost:

        reward_t = log( (1 - fee * turnover_t) * (1 + portfolio_return_t - borrow_cost_t) )

    where portfolio_return_t is computed from the full asset basket.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        df: pd.DataFrame,
        window_size: int,
        frame_bound: tuple[int, int],
        trade_fee: float,
        initial_cash: float = 1.0,
        no_trade_band: float = 0.0,
        rebalance_interval: int = 1,
        max_leverage: float = 1.0,
        borrow_rate: float = 0.0,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()

        if not isinstance(df.columns, pd.MultiIndex) or df.columns.nlevels != 2:
            raise ValueError("PortfolioMarketEnv expects a DataFrame with MultiIndex columns: (asset, field).")
        if window_size < 2:
            raise ValueError("window_size must be at least 2.")
        if not 0 <= frame_bound[0] < frame_bound[1] <= len(df):
            raise ValueError("frame_bound must satisfy 0 <= start < end <= len(df).")
        if frame_bound[0] < window_size:
            raise ValueError("frame_bound[0] must be at least window_size.")

        self.df = df.sort_index().copy()
        self.window_size = int(window_size)
        self.start_tick = int(frame_bound[0])
        self.end_tick = int(frame_bound[1] - 1)
        self.trade_fee = float(trade_fee)
        self.initial_cash = float(initial_cash)
        self.no_trade_band = float(no_trade_band)
        self.rebalance_interval = int(rebalance_interval)
        self.default_max_leverage = float(max_leverage)
        self.default_borrow_rate = float(borrow_rate)
        self.current_max_leverage = float(max_leverage)
        self.current_borrow_rate = float(borrow_rate)
        self.render_mode = render_mode
        if self.no_trade_band < 0:
            raise ValueError("no_trade_band must be >= 0.")
        if self.rebalance_interval < 1:
            raise ValueError("rebalance_interval must be >= 1.")
        if self.default_max_leverage <= 0:
            raise ValueError("max_leverage must be positive.")
        if self.default_borrow_rate < 0:
            raise ValueError("borrow_rate must be >= 0.")

        self.asset_names = list(dict.fromkeys(self.df.columns.get_level_values(0)))
        self.num_assets = len(self.asset_names)
        if self.num_assets == 0:
            raise ValueError("No assets found in the portfolio panel.")

        self._validate_required_fields()
        self._close = self._extract_field("Close")
        self._feature_tensor, self.feature_names = self._build_feature_tensor()
        self.num_features = self._feature_tensor.shape[-1]

        obs_dim = self.window_size * self.num_assets * self.num_features + (self.num_assets + 1) + 2
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(obs_dim,),
            dtype=np.float32,
        )
        self.action_space = spaces.Box(
            low=-5.0,
            high=5.0,
            shape=(self.num_assets + 1,),
            dtype=np.float32,
        )

        self.current_tick = self.start_tick
        self.portfolio_value = self.initial_cash
        self.current_weights = np.zeros(self.num_assets + 1, dtype=np.float32)
        self.current_weights[-1] = 1.0  # start fully in cash
        self.previous_turnover = 0.0
        self.history: list[dict] = []
        self._steps_since_rebalance = self.rebalance_interval - 1

    # ------------------------------------------------------------------
    # Environment lifecycle
    # ------------------------------------------------------------------

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self.current_tick = self.start_tick
        self.portfolio_value = self.initial_cash
        self.current_weights = np.zeros(self.num_assets + 1, dtype=np.float32)
        self.current_weights[-1] = 1.0
        self.previous_turnover = 0.0
        self.history = []
        self._steps_since_rebalance = self.rebalance_interval - 1
        self.current_max_leverage = self.default_max_leverage
        self.current_borrow_rate = self.default_borrow_rate
        obs = self._get_observation()
        info = self._get_info(reward=0.0, gross_return=0.0, turnover=0.0, cost_rate=0.0)
        return obs, info

    def set_execution_profile(
        self,
        *,
        max_leverage: float | None = None,
        borrow_rate: float | None = None,
    ) -> None:
        if max_leverage is not None:
            max_leverage = float(max_leverage)
            if max_leverage <= 0:
                raise ValueError("max_leverage must be positive.")
            self.current_max_leverage = max_leverage
        if borrow_rate is not None:
            borrow_rate = float(borrow_rate)
            if borrow_rate < 0:
                raise ValueError("borrow_rate must be >= 0.")
            self.current_borrow_rate = borrow_rate

    def step(self, action: np.ndarray):
        if self.current_tick > self.end_tick:
            raise RuntimeError("Episode has already ended. Call reset() before step().")

        proposed_weights = self._action_to_weights(action)
        target_weights = self._apply_execution_controls(proposed_weights)
        asset_returns = self._close_returns[self.current_tick]

        turnover = float(0.5 * np.abs(target_weights - self.current_weights).sum())
        cost_rate = min(self.trade_fee * turnover, 0.99)
        gross_exposure = float(max(target_weights[:-1].sum(), 0.0))
        borrow_cost_rate = float(max(gross_exposure - 1.0, 0.0) * self.current_borrow_rate)
        gross_return = float(np.dot(target_weights[:-1], asset_returns))
        pre_fee_multiplier = float(max(1.0 + gross_return - borrow_cost_rate, 1e-8))
        net_multiplier = float(max((1.0 - cost_rate) * pre_fee_multiplier, 1e-8))
        reward = float(np.log(net_multiplier))

        self.portfolio_value *= net_multiplier
        self.current_weights = self._post_return_weights(target_weights, asset_returns, borrow_cost_rate)
        self.previous_turnover = turnover
        if turnover > 1e-8:
            self._steps_since_rebalance = 0
        else:
            self._steps_since_rebalance += 1

        info = self._get_info(
            reward=reward,
            gross_return=gross_return,
            turnover=turnover,
            cost_rate=cost_rate,
            borrow_cost_rate=borrow_cost_rate,
            gross_exposure=gross_exposure,
        )
        self.history.append(info)

        self.current_tick += 1
        terminated = False
        truncated = self.current_tick > self.end_tick
        obs = self._get_observation()

        if self.render_mode == "human":
            self.render()

        return obs, reward, terminated, truncated, info

    def render(self):
        date = self.df.index[min(self.current_tick - 1, self.end_tick)]
        print(
            f"{date.date()} | value={self.portfolio_value:.6f} | "
            f"turnover={self.previous_turnover:.4f}"
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _validate_required_fields(self) -> None:
        missing = []
        fields = set(self.df.columns.get_level_values(1))
        for field in REQUIRED_FIELDS:
            if field not in fields:
                missing.append(field)
        if missing:
            raise ValueError(f"Missing required fields in portfolio panel: {missing}")

    def _extract_field(self, field: str) -> np.ndarray:
        field_df = self.df.xs(field, axis=1, level=1).loc[:, self.asset_names]
        return field_df.to_numpy(dtype=np.float32)

    def _build_feature_tensor(self) -> tuple[np.ndarray, Sequence[str]]:
        open_px = self._extract_field("Open")
        high_px = self._extract_field("High")
        low_px = self._extract_field("Low")
        close_px = self._close
        volume = self._extract_field("Volume")

        close_returns = self._safe_ratio(close_px[1:] - close_px[:-1], close_px[:-1])
        close_returns = np.vstack([np.zeros((1, self.num_assets), dtype=np.float32), close_returns])

        momentum_5d = self._safe_ratio(close_px[5:] - close_px[:-5], close_px[:-5])
        momentum_5d = np.vstack([np.zeros((5, self.num_assets), dtype=np.float32), momentum_5d])

        intraday_move = self._safe_ratio(close_px - open_px, open_px)
        high_low_range = self._safe_ratio(high_px - low_px, close_px)
        volume_change = self._safe_ratio(volume[1:] - volume[:-1], volume[:-1])
        volume_change = np.vstack([np.zeros((1, self.num_assets), dtype=np.float32), volume_change])

        features = np.stack(
            [
                np.clip(close_returns, -0.3, 0.3),
                np.clip(momentum_5d, -0.6, 0.6),
                np.clip(intraday_move, -0.3, 0.3),
                np.clip(high_low_range, 0.0, 0.5),
                np.clip(volume_change, -2.0, 2.0),
            ],
            axis=-1,
        ).astype(np.float32)

        self._close_returns = close_returns.astype(np.float32)
        feature_names = ("return_1d", "momentum_5d", "intraday_move", "high_low_range", "volume_change")
        return features, feature_names

    @staticmethod
    def _safe_ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
        result = np.divide(
            numerator,
            denominator,
            out=np.zeros_like(numerator, dtype=np.float32),
            where=np.abs(denominator) > 1e-8,
        )
        return np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    @staticmethod
    def _softmax(x: np.ndarray) -> np.ndarray:
        z = np.asarray(x, dtype=np.float32)
        z = z - np.max(z)
        exp_z = np.exp(z)
        return exp_z / np.sum(exp_z)

    def _action_to_weights(self, action: np.ndarray) -> np.ndarray:
        weights = self._softmax(np.asarray(action, dtype=np.float32).reshape(-1))
        if weights.shape[0] != self.num_assets + 1:
            raise ValueError(
                f"Expected action dimension {self.num_assets + 1}, got {weights.shape[0]}."
            )
        risky_raw = np.clip(weights[:-1], 0.0, None).astype(np.float32)
        risky_sum = float(risky_raw.sum())
        if risky_sum <= 1e-8:
            out = np.zeros(self.num_assets + 1, dtype=np.float32)
            out[-1] = 1.0
            return out

        risky_exposure = float(self.current_max_leverage * risky_sum)
        risky_weights = risky_raw / risky_sum * risky_exposure
        cash_weight = float(1.0 - risky_exposure)
        return np.concatenate([risky_weights, np.array([cash_weight], dtype=np.float32)]).astype(np.float32)

    def _apply_execution_controls(self, proposed_weights: np.ndarray) -> np.ndarray:
        target = np.asarray(proposed_weights, dtype=np.float32).copy()
        if self.rebalance_interval > 1 and self._steps_since_rebalance < (self.rebalance_interval - 1):
            return self.current_weights.copy()

        if self.no_trade_band > 0:
            turnover = 0.5 * np.abs(target - self.current_weights).sum()
            if float(turnover) < self.no_trade_band:
                return self.current_weights.copy()
        return target

    def _post_return_weights(
        self,
        target_weights: np.ndarray,
        asset_returns: np.ndarray,
        borrow_cost_rate: float = 0.0,
    ) -> np.ndarray:
        asset_values = target_weights[:-1] * np.maximum(1.0 + asset_returns, 1e-8)
        cash_value = np.array([target_weights[-1] - float(borrow_cost_rate)], dtype=np.float32)
        gross_values = np.concatenate([asset_values, cash_value]).astype(np.float32)
        total = float(np.sum(gross_values))
        if total <= 1e-8:
            fallback = np.zeros(self.num_assets + 1, dtype=np.float32)
            fallback[-1] = 1.0
            return fallback
        return (gross_values / total).astype(np.float32)

    def _get_observation(self) -> np.ndarray:
        if self.current_tick <= self.end_tick:
            end = self.current_tick
        else:
            end = self.end_tick + 1
        start = end - self.window_size
        window = self._feature_tensor[start:end]
        portfolio_state = np.array(
            [
                np.log(max(self.portfolio_value / self.initial_cash, 1e-8)),
                self.previous_turnover,
            ],
            dtype=np.float32,
        )
        obs = np.concatenate(
            [
                window.reshape(-1).astype(np.float32),
                self.current_weights.astype(np.float32),
                portfolio_state,
            ]
        )
        return obs

    def _get_info(
        self,
        reward: float,
        gross_return: float,
        turnover: float,
        cost_rate: float,
        borrow_cost_rate: float = 0.0,
        gross_exposure: float = 0.0,
    ) -> dict:
        date_idx = min(self.current_tick, self.end_tick)
        return {
            "date": self.df.index[date_idx],
            "portfolio_value": float(self.portfolio_value),
            "reward": float(reward),
            "gross_return": float(gross_return),
            "turnover": float(turnover),
            "cost_rate": float(cost_rate),
            "borrow_cost_rate": float(borrow_cost_rate),
            "gross_exposure": float(gross_exposure),
            "max_leverage": float(self.current_max_leverage),
            "borrow_rate": float(self.current_borrow_rate),
            "rebalance_interval": int(self.rebalance_interval),
            "no_trade_band": float(self.no_trade_band),
            "weights": self.current_weights.copy(),
            "asset_names": list(self.asset_names),
        }
