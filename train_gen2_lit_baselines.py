"""
Train literature-style control baselines for the Gen2 market-level portfolio task.

Methods
-------
- buy_hold_equal: equal-weight buy-and-hold over risky assets
- equal_weight_rebalance: UCRP-style daily equal-weight rebalance
- mean_variance_long_only: long-only Markowitz portfolio with monthly rebalance
- single_a2c: one A2C policy trained on the portfolio environment
- single_ddpg: one DDPG policy trained on the portfolio environment
- single_td3: legacy-only TD3 baseline retained for ad-hoc reference, no longer used in the main leaderboard
- eiie_style_ppo: PPO with an EIIE-style temporal convolution extractor
- rat_style_ppo: PPO with a relational-attention extractor
- sarl_style_ppo: PPO with a self-attention relation-learning extractor
- eiie_paper_direct: direct log-return optimization with an EIIE-style actor
- rat_paper_direct: direct log-return optimization with a RAT-style actor
- sarl_paper_ddpg: DDPG on states augmented by an internal movement predictor
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.optimize import minimize
from stable_baselines3 import A2C, DDPG, PPO, TD3
from stable_baselines3.common.noise import NormalActionNoise

from train_gen2 import (
    MARKET_TRADE_FEES,
    RAW_FILE_BY_MARKET,
    history_to_frame,
    load_market_panel,
    save_json,
    summarize_eval_history,
)
from src.agents.lit_feature_extractors import EIIEStyleExtractor, RATStyleExtractor, SARLStyleExtractor
from src.agents.paper_baseline_models import (
    EIIEPaperPolicy,
    MovementLSTMPredictor,
    RATPaperPolicy,
    SARLPaperExtractor,
)
from src.environments import PortfolioMarketEnv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train literature-style Gen2 baselines for market-level portfolio experiments."
    )
    parser.add_argument("--market", choices=sorted(RAW_FILE_BY_MARKET.keys()), required=True)
    parser.add_argument(
        "--method",
        choices=[
            "buy_hold_equal",
            "equal_weight_rebalance",
            "mean_variance_long_only",
            "single_a2c",
            "single_ddpg",
            "single_td3",
            "eiie_style_ppo",
            "rat_style_ppo",
            "sarl_style_ppo",
            "eiie_paper_direct",
            "rat_paper_direct",
            "sarl_paper_ddpg",
        ],
        required=True,
    )
    parser.add_argument("--data-file", default=None, help="Optional local Excel override.")
    parser.add_argument("--num-assets", type=int, default=10)
    parser.add_argument("--assets", default=None, help="Comma-separated explicit asset list.")
    parser.add_argument("--window-size", type=int, default=20)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--timesteps-single", type=int, default=80_000, help="Used by single_td3.")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--eval-episodes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--initial-cash", type=float, default=1.0)
    parser.add_argument("--verbose", type=int, default=0)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument(
        "--rebalance-frequency",
        choices=["daily", "monthly"],
        default="monthly",
        help="Used by mean_variance_long_only.",
    )
    parser.add_argument(
        "--meanvar-risk-grid",
        default="1,3,5,10,20,40",
        help="Comma-separated risk aversion candidates used by mean_variance_long_only.",
    )
    parser.add_argument(
        "--meanvar-val-ratio",
        type=float,
        default=0.2,
        help="Validation split inside the training set used to select the risk-aversion coefficient.",
    )
    parser.add_argument(
        "--a2c-net-arch",
        default="128,128",
        help="Comma-separated hidden sizes for A2C MLP policy.",
    )
    parser.add_argument("--a2c-learning-rate", type=float, default=7e-4)
    parser.add_argument("--a2c-n-steps", type=int, default=2048)
    parser.add_argument("--a2c-gamma", type=float, default=0.99)
    parser.add_argument("--a2c-ent-coef", type=float, default=0.0)
    parser.add_argument(
        "--ddpg-net-arch",
        default="256,256",
        help="Comma-separated hidden sizes for DDPG MLP policy.",
    )
    parser.add_argument("--ddpg-batch-size", type=int, default=256)
    parser.add_argument("--ddpg-learning-rate", type=float, default=1e-3)
    parser.add_argument("--ddpg-buffer-size", type=int, default=200_000)
    parser.add_argument("--ddpg-learning-starts", type=int, default=1_000)
    parser.add_argument("--ddpg-train-freq", type=int, default=1)
    parser.add_argument("--ddpg-gradient-steps", type=int, default=1)
    parser.add_argument("--ddpg-action-noise", type=float, default=0.1)
    parser.add_argument("--style-ppo-learning-rate", type=float, default=3e-4)
    parser.add_argument("--style-ppo-n-steps", type=int, default=2048)
    parser.add_argument("--style-ppo-batch-size", type=int, default=64)
    parser.add_argument("--style-ppo-n-epochs", type=int, default=10)
    parser.add_argument(
        "--style-ppo-net-arch",
        default="128,128",
        help="Comma-separated policy/value hidden sizes for literature-style PPO baselines.",
    )
    parser.add_argument("--style-temporal-channels", type=int, default=32)
    parser.add_argument("--style-asset-embed-dim", type=int, default=32)
    parser.add_argument("--style-attention-heads", type=int, default=4)
    parser.add_argument("--paper-direct-learning-rate", type=float, default=1e-3)
    parser.add_argument("--paper-direct-updates", type=int, default=400)
    parser.add_argument("--paper-direct-batch-length", type=int, default=64)
    parser.add_argument("--paper-direct-refresh-interval", type=int, default=20)
    parser.add_argument("--paper-direct-temporal-channels", type=int, default=32)
    parser.add_argument("--paper-direct-asset-embed-dim", type=int, default=32)
    parser.add_argument("--paper-direct-attention-heads", type=int, default=4)
    parser.add_argument("--sarl-predictor-hidden-size", type=int, default=32)
    parser.add_argument("--sarl-predictor-epochs", type=int, default=6)
    parser.add_argument("--sarl-predictor-batch-size", type=int, default=256)
    parser.add_argument(
        "--td3-net-arch",
        default="256,256",
        help="Comma-separated hidden sizes for TD3 MLP policy.",
    )
    parser.add_argument("--td3-batch-size", type=int, default=256)
    parser.add_argument("--td3-learning-rate", type=float, default=1e-3)
    parser.add_argument("--td3-buffer-size", type=int, default=200_000)
    parser.add_argument("--td3-learning-starts", type=int, default=1_000)
    parser.add_argument("--td3-train-freq", type=int, default=1)
    parser.add_argument("--td3-gradient-steps", type=int, default=1)
    parser.add_argument("--td3-action-noise", type=float, default=0.1)
    return parser.parse_args()


def parse_csv_floats(raw: str) -> list[float]:
    return [float(item.strip()) for item in raw.split(",") if item.strip()]


def parse_csv_ints(raw: str) -> list[int]:
    return [int(item.strip()) for item in raw.split(",") if item.strip()]


def _copy_history(history: list[dict], episode_id: int) -> list[dict]:
    copied: list[dict] = []
    for item in history:
        row = dict(item)
        row["episode_id"] = int(episode_id)
        weights = row.get("weights")
        if isinstance(weights, np.ndarray):
            row["weights"] = weights.copy()
        copied.append(row)
    return copied


def weights_to_action(weights: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(weights, dtype=np.float32), 1e-8, None)
    normalized = clipped / float(clipped.sum())
    return np.log(normalized).astype(np.float32)


def evaluate_single_policy(
    model,
    env: PortfolioMarketEnv,
    n_episodes: int,
    seed: int,
    mode_label: str,
    deterministic: bool = True,
) -> tuple[list[float], list[dict]]:
    rng = np.random.default_rng(seed)
    rewards: list[float] = []
    history: list[dict] = []

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=int(rng.integers(1_000_000)))
        done = False
        ep_reward = 0.0

        while not done:
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, reward, terminated, truncated, info = env.step(action)
            done = bool(terminated or truncated)
            info["mode"] = mode_label
            info["risk"] = None
            ep_reward += float(reward)

        rewards.append(ep_reward)
        history.extend(_copy_history(env.history, episode_id=ep))
    return rewards, history


def backtest_rule_strategy(
    method: str,
    env: PortfolioMarketEnv,
    target_weights: np.ndarray,
    n_episodes: int,
    seed: int,
    rebalance_frequency: str = "monthly",
) -> tuple[list[float], list[dict]]:
    rng = np.random.default_rng(seed)
    rewards: list[float] = []
    history: list[dict] = []

    for ep in range(n_episodes):
        _, _ = env.reset(seed=int(rng.integers(1_000_000)))
        done = False
        ep_reward = 0.0
        current_period = None
        first_step = True

        while not done:
            decision_date = env.df.index[min(env.current_tick, env.end_tick)]
            if method == "buy_hold_equal":
                desired_weights = target_weights if first_step else env.current_weights.copy()
            elif method == "equal_weight_rebalance":
                desired_weights = target_weights
            elif method == "mean_variance_long_only":
                if rebalance_frequency == "daily":
                    desired_weights = target_weights
                else:
                    period_key = (int(decision_date.year), int(decision_date.month))
                    if first_step or current_period != period_key:
                        desired_weights = target_weights
                        current_period = period_key
                    else:
                        desired_weights = env.current_weights.copy()
            else:
                raise ValueError(f"Unsupported rule-based method: {method}")

            action = weights_to_action(desired_weights)
            _, reward, terminated, truncated, info = env.step(action)
            done = bool(terminated or truncated)
            info["mode"] = method
            info["risk"] = None
            ep_reward += float(reward)
            first_step = False

        rewards.append(ep_reward)
        history.extend(_copy_history(env.history, episode_id=ep))
    return rewards, history


def close_returns(df: pd.DataFrame) -> pd.DataFrame:
    close = df.xs("Close", axis=1, level=1)
    returns = close.pct_change().replace([np.inf, -np.inf], np.nan).dropna(how="any")
    if returns.empty:
        raise RuntimeError("Not enough close-price rows to compute returns.")
    return returns


def solve_long_only_mean_variance(returns: pd.DataFrame, risk_aversion: float) -> np.ndarray:
    mu = returns.mean().to_numpy(dtype=np.float64)
    cov = returns.cov().to_numpy(dtype=np.float64)
    cov = cov + np.eye(cov.shape[0], dtype=np.float64) * 1e-6
    n_assets = len(mu)

    def objective(weights: np.ndarray) -> float:
        ret = float(mu @ weights)
        risk = float(weights @ cov @ weights)
        return -(ret - float(risk_aversion) * risk)

    x0 = np.full(n_assets, 1.0 / n_assets, dtype=np.float64)
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    bounds = [(0.0, 1.0) for _ in range(n_assets)]

    result = minimize(objective, x0=x0, method="SLSQP", bounds=bounds, constraints=constraints)
    if not result.success:
        return x0.astype(np.float32)

    weights = np.clip(result.x.astype(np.float32), 0.0, 1.0)
    total = float(weights.sum())
    if total <= 1e-8:
        return x0.astype(np.float32)
    return (weights / total).astype(np.float32)


def risky_to_portfolio_weights(risky_weights: np.ndarray, cash_weight: float = 0.0) -> np.ndarray:
    risky = np.asarray(risky_weights, dtype=np.float32)
    risky = np.clip(risky, 0.0, None)
    risky_sum = float(risky.sum())
    if risky_sum <= 1e-8:
        risky = np.zeros_like(risky)
        cash = 1.0
    else:
        risky = risky / risky_sum * float(max(0.0, 1.0 - cash_weight))
        cash = float(max(0.0, 1.0 - risky.sum()))
    return np.concatenate([risky, np.array([cash], dtype=np.float32)]).astype(np.float32)


def pick_mean_variance_weights(
    df_train: pd.DataFrame,
    trade_fee: float,
    window_size: int,
    initial_cash: float,
    risk_grid: list[float],
    val_ratio: float,
    seed: int,
    rebalance_frequency: str,
) -> tuple[np.ndarray, dict]:
    if not 0 < val_ratio < 0.5:
        raise ValueError("--meanvar-val-ratio must be in (0, 0.5).")

    split = int(len(df_train) * (1.0 - val_ratio))
    if split <= window_size or (len(df_train) - split) <= window_size:
        raise RuntimeError("Training set is too short for the requested mean-variance validation split.")

    df_est = df_train.iloc[:split].copy()
    df_val = df_train.iloc[split:].copy()

    candidates: list[dict] = []
    for risk_aversion in risk_grid:
        risky_weights = solve_long_only_mean_variance(close_returns(df_est), risk_aversion=risk_aversion)
        portfolio_weights = risky_to_portfolio_weights(risky_weights)
        env_val = PortfolioMarketEnv(
            df_val,
            window_size=window_size,
            frame_bound=(window_size, len(df_val)),
            trade_fee=trade_fee,
            initial_cash=initial_cash,
        )
        rewards, history_raw = backtest_rule_strategy(
            method="mean_variance_long_only",
            env=env_val,
            target_weights=portfolio_weights,
            n_episodes=1,
            seed=seed,
            rebalance_frequency=rebalance_frequency,
        )
        summary = summarize_eval_history(history_to_frame(history_raw))
        candidates.append(
            {
                "risk_aversion": float(risk_aversion),
                "total_return_pct": float(summary["total_return_pct"]),
                "max_drawdown_pct": float(summary["max_drawdown_pct"]),
                "mean_reward": float(np.mean(rewards)),
            }
        )

    ranked = sorted(
        candidates,
        key=lambda item: (item["total_return_pct"], item["max_drawdown_pct"], item["mean_reward"]),
        reverse=True,
    )
    best = ranked[0]
    final_risky = solve_long_only_mean_variance(close_returns(df_train), risk_aversion=best["risk_aversion"])
    final_weights = risky_to_portfolio_weights(final_risky)
    metadata = {
        "selected_risk_aversion": float(best["risk_aversion"]),
        "selection_candidates": [
            {
                "risk_aversion": float(item["risk_aversion"]),
                "total_return_pct": round(float(item["total_return_pct"]), 6),
                "max_drawdown_pct": round(float(item["max_drawdown_pct"]), 6),
                "mean_reward": round(float(item["mean_reward"]), 6),
            }
            for item in ranked
        ],
    }
    return final_weights, metadata


def post_return_weights_torch(weights: torch.Tensor, asset_returns: torch.Tensor) -> torch.Tensor:
    asset_values = weights[..., :-1] * torch.clamp(1.0 + asset_returns, min=1e-8)
    cash_value = weights[..., -1:]
    gross_values = torch.cat([asset_values, cash_value], dim=-1)
    total = torch.clamp(gross_values.sum(dim=-1, keepdim=True), min=1e-8)
    return gross_values / total


def build_direct_training_memory(
    policy: torch.nn.Module,
    train_env: PortfolioMarketEnv,
    device: torch.device,
) -> dict[str, np.ndarray]:
    num_steps = train_env.end_tick - train_env.start_tick + 1
    pvm = np.zeros((num_steps + 1, train_env.num_assets + 1), dtype=np.float32)
    pvm[0, -1] = 1.0
    value_mem = np.ones(num_steps + 1, dtype=np.float32)
    turnover_mem = np.zeros(num_steps + 1, dtype=np.float32)

    feature_tensor = torch.as_tensor(train_env._feature_tensor, dtype=torch.float32, device=device)
    close_returns = torch.as_tensor(train_env._close_returns, dtype=torch.float32, device=device)

    current_weights = torch.as_tensor(pvm[0], dtype=torch.float32, device=device)
    portfolio_value = torch.tensor(train_env.initial_cash, dtype=torch.float32, device=device)
    previous_turnover = torch.tensor(0.0, dtype=torch.float32, device=device)

    policy.eval()
    with torch.no_grad():
        for idx, tick in enumerate(range(train_env.start_tick, train_env.end_tick + 1)):
            window = feature_tensor[tick - train_env.window_size : tick].unsqueeze(0)
            weights = current_weights.unsqueeze(0)
            state = torch.stack(
                [
                    torch.log(torch.clamp(portfolio_value / train_env.initial_cash, min=1e-8)),
                    previous_turnover,
                ]
            ).unsqueeze(0)

            next_weights = policy.forward_from_parts(window, weights, state).squeeze(0)
            asset_returns = close_returns[tick]
            turnover = 0.5 * torch.abs(next_weights - current_weights).sum()
            cost_rate = torch.clamp(train_env.trade_fee * turnover, max=0.99)
            gross_return = (next_weights[:-1] * asset_returns).sum()
            net_multiplier = torch.clamp((1.0 - cost_rate) * (1.0 + gross_return), min=1e-8)

            portfolio_value = portfolio_value * net_multiplier
            current_weights = post_return_weights_torch(next_weights, asset_returns)
            previous_turnover = turnover

            pvm[idx + 1] = current_weights.detach().cpu().numpy().astype(np.float32)
            value_mem[idx + 1] = float(portfolio_value.detach().cpu())
            turnover_mem[idx + 1] = float(previous_turnover.detach().cpu())

    return {
        "weights": pvm,
        "portfolio_value": value_mem,
        "turnover": turnover_mem,
    }


def direct_policy_batch_loss(
    policy: torch.nn.Module,
    train_env: PortfolioMarketEnv,
    feature_tensor: torch.Tensor,
    close_returns: torch.Tensor,
    batch_start: int,
    batch_length: int,
    init_weights: np.ndarray,
    init_portfolio_value: float,
    init_turnover: float,
    device: torch.device,
) -> torch.Tensor:
    current_weights = torch.as_tensor(init_weights, dtype=torch.float32, device=device)
    portfolio_value = torch.tensor(float(init_portfolio_value), dtype=torch.float32, device=device)
    previous_turnover = torch.tensor(float(init_turnover), dtype=torch.float32, device=device)
    rewards: list[torch.Tensor] = []

    batch_end = min(batch_start + batch_length - 1, train_env.end_tick)
    for tick in range(batch_start, batch_end + 1):
        window = feature_tensor[tick - train_env.window_size : tick].unsqueeze(0)
        weights = current_weights.unsqueeze(0)
        state = torch.stack(
            [
                torch.log(torch.clamp(portfolio_value / train_env.initial_cash, min=1e-8)),
                previous_turnover,
            ]
        ).unsqueeze(0)
        target_weights = policy.forward_from_parts(window, weights, state).squeeze(0)
        asset_returns = close_returns[tick]
        turnover = 0.5 * torch.abs(target_weights - current_weights).sum()
        cost_rate = torch.clamp(train_env.trade_fee * turnover, max=0.99)
        gross_return = (target_weights[:-1] * asset_returns).sum()
        net_multiplier = torch.clamp((1.0 - cost_rate) * (1.0 + gross_return), min=1e-8)
        reward = torch.log(net_multiplier)
        rewards.append(reward)

        portfolio_value = portfolio_value * net_multiplier
        current_weights = post_return_weights_torch(target_weights, asset_returns)
        previous_turnover = turnover

    return -torch.stack(rewards).mean()


def train_direct_policy(
    policy: torch.nn.Module,
    train_env: PortfolioMarketEnv,
    *,
    learning_rate: float,
    num_updates: int,
    batch_length: int,
    refresh_interval: int,
    seed: int,
    device: torch.device,
) -> dict:
    rng = np.random.default_rng(seed)
    policy.to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=float(learning_rate))
    feature_tensor = torch.as_tensor(train_env._feature_tensor, dtype=torch.float32, device=device)
    close_returns = torch.as_tensor(train_env._close_returns, dtype=torch.float32, device=device)
    memory = build_direct_training_memory(policy=policy, train_env=train_env, device=device)
    losses: list[float] = []
    refreshes = 1

    max_start = max(train_env.start_tick, train_env.end_tick - max(1, batch_length) + 1)

    policy.train()
    for update in range(1, num_updates + 1):
        if update > 1 and (update - 1) % max(1, refresh_interval) == 0:
            memory = build_direct_training_memory(policy=policy, train_env=train_env, device=device)
            refreshes += 1
            policy.train()

        batch_start = int(rng.integers(train_env.start_tick, max_start + 1))
        mem_idx = batch_start - train_env.start_tick
        loss = direct_policy_batch_loss(
            policy=policy,
            train_env=train_env,
            feature_tensor=feature_tensor,
            close_returns=close_returns,
            batch_start=batch_start,
            batch_length=batch_length,
            init_weights=memory["weights"][mem_idx],
            init_portfolio_value=float(memory["portfolio_value"][mem_idx]),
            init_turnover=float(memory["turnover"][mem_idx]),
            device=device,
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().cpu()))

    memory = build_direct_training_memory(policy=policy, train_env=train_env, device=device)
    return {
        "loss_mean": round(float(np.mean(losses)), 6) if losses else None,
        "loss_last": round(float(losses[-1]), 6) if losses else None,
        "refresh_count": int(refreshes),
        "pvm_final_value": round(float(memory["portfolio_value"][-1]), 6),
    }


def evaluate_direct_policy(
    policy: torch.nn.Module,
    env: PortfolioMarketEnv,
    n_episodes: int,
    seed: int,
    mode_label: str,
    device: torch.device,
) -> tuple[list[float], list[dict]]:
    rng = np.random.default_rng(seed)
    rewards: list[float] = []
    history: list[dict] = []

    policy.eval()
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=int(rng.integers(1_000_000)))
        done = False
        ep_reward = 0.0
        while not done:
            obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            with torch.no_grad():
                weights = policy(obs_tensor).squeeze(0).detach().cpu().numpy()
            action = weights_to_action(weights)
            obs, reward, terminated, truncated, info = env.step(action)
            done = bool(terminated or truncated)
            info["mode"] = mode_label
            info["risk"] = None
            ep_reward += float(reward)
        rewards.append(ep_reward)
        history.extend(_copy_history(env.history, episode_id=ep))
    return rewards, history


def train_movement_predictor(
    train_env: PortfolioMarketEnv,
    *,
    hidden_size: int,
    epochs: int,
    batch_size: int,
    seed: int,
    device: torch.device,
) -> tuple[MovementLSTMPredictor, dict]:
    predictor = MovementLSTMPredictor(
        num_features=train_env.num_features,
        hidden_size=hidden_size,
    ).to(device)
    optimizer = torch.optim.Adam(predictor.parameters(), lr=1e-3)
    rng = np.random.default_rng(seed)

    samples: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    for tick in range(train_env.start_tick, train_env.end_tick + 1):
        samples.append(train_env._feature_tensor[tick - train_env.window_size : tick])
        labels.append((train_env._close_returns[tick] > 0).astype(np.float32))

    x = np.stack(samples).astype(np.float32)  # (T, W, A, F)
    y = np.stack(labels).astype(np.float32)   # (T, A)
    t_steps, _, num_assets, num_features = x.shape
    x = x.transpose(0, 2, 1, 3).reshape(t_steps * num_assets, train_env.window_size, num_features)
    y = y.reshape(t_steps * num_assets)

    indices = np.arange(len(x))
    predictor.train()
    losses: list[float] = []
    for _ in range(int(epochs)):
        rng.shuffle(indices)
        for start in range(0, len(indices), max(1, int(batch_size))):
            batch_idx = indices[start : start + int(batch_size)]
            xb = torch.as_tensor(x[batch_idx], dtype=torch.float32, device=device)
            yb = torch.as_tensor(y[batch_idx], dtype=torch.float32, device=device)
            logits = predictor(xb)
            loss = F.binary_cross_entropy_with_logits(logits, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))

    predictor.eval()
    with torch.no_grad():
        logits = predictor(torch.as_tensor(x, dtype=torch.float32, device=device))
        probs = torch.sigmoid(logits)
        preds = (probs >= 0.5).float()
        acc = float((preds == torch.as_tensor(y, dtype=torch.float32, device=device)).float().mean().cpu())
    return predictor, {
        "movement_predictor_loss_mean": round(float(np.mean(losses)), 6) if losses else None,
        "movement_predictor_loss_last": round(float(losses[-1]), 6) if losses else None,
        "movement_predictor_accuracy": round(acc, 6),
    }


def deterministic_training_diagnostics(method: str, seed: int, env_steps: int = 0) -> dict:
    agg_samples = int(max(0, env_steps))
    return {
        "training_scheme": method,
        "seed": int(seed),
        "env_steps": int(env_steps),
        "episodes": None,
        "modes": {
            "agg": {
                "requested_timesteps": agg_samples,
                "segment_count": 1 if agg_samples > 0 else 0,
                "avg_segment_length": float(agg_samples) if agg_samples > 0 else 0.0,
                "median_segment_length": float(agg_samples) if agg_samples > 0 else 0.0,
                "min_segment_length": agg_samples if agg_samples > 0 else 0,
                "max_segment_length": agg_samples if agg_samples > 0 else 0,
                "segments_shorter_than_threshold": 0,
                "short_segment_threshold": 0,
                "short_segment_ratio": 0.0,
                "effective_samples": agg_samples,
                "sample_coverage_ratio": 1.0 if agg_samples > 0 else None,
                "update_count": 0,
                "avg_update_batch_size": 0.0,
                "env_steps_per_update": None,
                "sample_share": 1.0 if agg_samples > 0 else 0.0,
            },
            "con": {
                "requested_timesteps": 0,
                "segment_count": 0,
                "avg_segment_length": 0.0,
                "median_segment_length": 0.0,
                "min_segment_length": 0,
                "max_segment_length": 0,
                "segments_shorter_than_threshold": 0,
                "short_segment_threshold": 0,
                "short_segment_ratio": 0.0,
                "effective_samples": 0,
                "sample_coverage_ratio": None,
                "update_count": 0,
                "avg_update_batch_size": 0.0,
                "env_steps_per_update": None,
                "sample_share": 0.0,
            },
        },
        "warnings": [],
        "sample_imbalance_ratio": None,
    }


def main() -> None:
    args = parse_args()

    if not 0 < args.train_ratio < 1:
        raise ValueError("--train-ratio must be in (0, 1).")

    market = args.market.upper()
    explicit_assets = None
    if args.assets:
        explicit_assets = [asset.strip() for asset in args.assets.split(",") if asset.strip()]

    panel, selected_assets, coverage = load_market_panel(
        market=market,
        data_file=args.data_file,
        num_assets=args.num_assets,
        explicit_assets=explicit_assets,
    )

    run_name = pd.Timestamp.now().strftime(f"run_%Y%m%d_%H%M%S_{args.method}")
    output_dir = Path(args.output_dir) if args.output_dir else Path("models") / "gen2" / market.lower() / run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    split = int(len(panel) * args.train_ratio)
    df_train = panel.iloc[:split].copy()
    df_test = panel.iloc[split:].copy()
    if len(df_train) <= args.window_size or len(df_test) <= args.window_size:
        raise RuntimeError("Not enough rows for the requested window size after the train/test split.")

    trade_fee = MARKET_TRADE_FEES[market]
    metadata = {
        "market": market,
        "method": args.method,
        "data_file": str(args.data_file or RAW_FILE_BY_MARKET[market]),
        "selected_assets": selected_assets,
        "asset_coverage_rows": coverage,
        "num_assets": len(selected_assets),
        "train_rows": len(df_train),
        "test_rows": len(df_test),
        "date_start": str(panel.index.min().date()),
        "date_end": str(panel.index.max().date()),
        "trade_fee": trade_fee,
        "window_size": args.window_size,
    }
    save_json(output_dir / "run_config.json", vars(args))
    save_json(output_dir / "market_metadata.json", metadata)

    print("=" * 60)
    print(f"Market: {market}")
    print(f"Method: {args.method}")
    print(f"Assets: {len(selected_assets)}")
    print(f"Selected: {selected_assets}")
    print(f"Rows: train={len(df_train)}, test={len(df_test)}")
    print(f"Trade fee: {trade_fee:.4f}")

    env_test = PortfolioMarketEnv(
        df_test,
        window_size=args.window_size,
        frame_bound=(args.window_size, len(df_test)),
        trade_fee=trade_fee,
        initial_cash=args.initial_cash,
    )
    extra_metadata: dict = {}
    if args.device == "auto":
        torch_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        torch_device = torch.device(args.device)

    if args.method in {
        "single_a2c",
        "single_ddpg",
        "single_td3",
        "eiie_style_ppo",
        "rat_style_ppo",
        "sarl_style_ppo",
        "sarl_paper_ddpg",
        "eiie_paper_direct",
        "rat_paper_direct",
    }:
        train_env = PortfolioMarketEnv(
            df_train,
            window_size=args.window_size,
            frame_bound=(args.window_size, len(df_train)),
            trade_fee=trade_fee,
            initial_cash=args.initial_cash,
        )
        if args.method == "single_a2c":
            net_arch = parse_csv_ints(args.a2c_net_arch)
            model = A2C(
                "MlpPolicy",
                train_env,
                seed=args.seed,
                learning_rate=args.a2c_learning_rate,
                n_steps=args.a2c_n_steps,
                gamma=args.a2c_gamma,
                ent_coef=args.a2c_ent_coef,
                policy_kwargs={"net_arch": net_arch},
                device=args.device,
                verbose=args.verbose,
            )
            extra_metadata = {"a2c_net_arch": net_arch}
        elif args.method == "single_ddpg":
            net_arch = parse_csv_ints(args.ddpg_net_arch)
            n_actions = int(train_env.action_space.shape[0])
            action_noise = NormalActionNoise(
                mean=np.zeros(n_actions, dtype=np.float32),
                sigma=np.full(n_actions, float(args.ddpg_action_noise), dtype=np.float32),
            )
            model = DDPG(
                "MlpPolicy",
                train_env,
                seed=args.seed,
                learning_rate=args.ddpg_learning_rate,
                batch_size=args.ddpg_batch_size,
                buffer_size=args.ddpg_buffer_size,
                learning_starts=args.ddpg_learning_starts,
                train_freq=args.ddpg_train_freq,
                gradient_steps=args.ddpg_gradient_steps,
                action_noise=action_noise,
                policy_kwargs={"net_arch": net_arch},
                device=args.device,
                verbose=args.verbose,
            )
            extra_metadata = {"ddpg_net_arch": net_arch}
        elif args.method in {"eiie_style_ppo", "rat_style_ppo", "sarl_style_ppo"}:
            net_arch = parse_csv_ints(args.style_ppo_net_arch)
            extractor_class = {
                "eiie_style_ppo": EIIEStyleExtractor,
                "rat_style_ppo": RATStyleExtractor,
                "sarl_style_ppo": SARLStyleExtractor,
            }[args.method]
            extractor_kwargs = {
                "num_assets": train_env.num_assets,
                "window_size": train_env.window_size,
                "num_features": train_env.num_features,
                "temporal_channels": args.style_temporal_channels,
                "asset_embed_dim": args.style_asset_embed_dim,
            }
            if args.method in {"rat_style_ppo", "sarl_style_ppo"}:
                extractor_kwargs["num_heads"] = args.style_attention_heads
            model = PPO(
                "MlpPolicy",
                train_env,
                seed=args.seed,
                learning_rate=args.style_ppo_learning_rate,
                n_steps=args.style_ppo_n_steps,
                batch_size=args.style_ppo_batch_size,
                n_epochs=args.style_ppo_n_epochs,
                policy_kwargs={
                    "net_arch": net_arch,
                    "features_extractor_class": extractor_class,
                    "features_extractor_kwargs": extractor_kwargs,
                },
                device=args.device,
                verbose=args.verbose,
            )
            extra_metadata = {
                "style_policy_net_arch": net_arch,
                "style_temporal_channels": args.style_temporal_channels,
                "style_asset_embed_dim": args.style_asset_embed_dim,
            }
            if args.method in {"rat_style_ppo", "sarl_style_ppo"}:
                extra_metadata["style_attention_heads"] = args.style_attention_heads
        elif args.method == "sarl_paper_ddpg":
            net_arch = parse_csv_ints(args.ddpg_net_arch)
            predictor, predictor_metrics = train_movement_predictor(
                train_env=train_env,
                hidden_size=args.sarl_predictor_hidden_size,
                epochs=args.sarl_predictor_epochs,
                batch_size=args.sarl_predictor_batch_size,
                seed=args.seed,
                device=torch_device,
            )
            n_actions = int(train_env.action_space.shape[0])
            action_noise = NormalActionNoise(
                mean=np.zeros(n_actions, dtype=np.float32),
                sigma=np.full(n_actions, float(args.ddpg_action_noise), dtype=np.float32),
            )
            model = DDPG(
                "MlpPolicy",
                train_env,
                seed=args.seed,
                learning_rate=args.ddpg_learning_rate,
                batch_size=args.ddpg_batch_size,
                buffer_size=args.ddpg_buffer_size,
                learning_starts=args.ddpg_learning_starts,
                train_freq=args.ddpg_train_freq,
                gradient_steps=args.ddpg_gradient_steps,
                action_noise=action_noise,
                policy_kwargs={
                    "net_arch": net_arch,
                    "features_extractor_class": SARLPaperExtractor,
                    "features_extractor_kwargs": {
                        "num_assets": train_env.num_assets,
                        "window_size": train_env.window_size,
                        "num_features": train_env.num_features,
                        "predictor_state_dict": predictor.state_dict(),
                        "predictor_hidden_size": args.sarl_predictor_hidden_size,
                        "temporal_channels": args.style_temporal_channels,
                        "asset_embed_dim": args.style_asset_embed_dim,
                        "num_heads": args.style_attention_heads,
                    },
                },
                device=args.device,
                verbose=args.verbose,
            )
            extra_metadata = {
                "ddpg_net_arch": net_arch,
                **predictor_metrics,
                "sarl_predictor_hidden_size": args.sarl_predictor_hidden_size,
                "sarl_predictor_epochs": args.sarl_predictor_epochs,
            }
        elif args.method in {"eiie_paper_direct", "rat_paper_direct"}:
            if args.method == "eiie_paper_direct":
                policy = EIIEPaperPolicy(
                    num_assets=train_env.num_assets,
                    window_size=train_env.window_size,
                    num_features=train_env.num_features,
                    temporal_channels=args.paper_direct_temporal_channels,
                )
            else:
                policy = RATPaperPolicy(
                    num_assets=train_env.num_assets,
                    window_size=train_env.window_size,
                    num_features=train_env.num_features,
                    temporal_channels=args.paper_direct_temporal_channels,
                    asset_embed_dim=args.paper_direct_asset_embed_dim,
                    num_heads=args.paper_direct_attention_heads,
                )
            direct_metrics = train_direct_policy(
                policy=policy,
                train_env=train_env,
                learning_rate=args.paper_direct_learning_rate,
                num_updates=args.paper_direct_updates,
                batch_length=args.paper_direct_batch_length,
                refresh_interval=args.paper_direct_refresh_interval,
                seed=args.seed,
                device=torch_device,
            )
            rewards, eval_history_raw = evaluate_direct_policy(
                policy=policy.to(torch_device),
                env=env_test,
                n_episodes=args.eval_episodes,
                seed=args.seed,
                mode_label=args.method,
                device=torch_device,
            )
            torch.save(
                {
                    "model_state_dict": policy.state_dict(),
                    "method": args.method,
                    "num_assets": train_env.num_assets,
                    "window_size": train_env.window_size,
                    "num_features": train_env.num_features,
                },
                output_dir / f"{market.lower()}_{args.method}.pt",
            )
            training_diagnostics = deterministic_training_diagnostics(
                method=args.method,
                seed=args.seed,
                env_steps=args.paper_direct_updates * args.paper_direct_batch_length,
            )
            extra_metadata = {
                "paper_direct_temporal_channels": args.paper_direct_temporal_channels,
                "paper_direct_asset_embed_dim": args.paper_direct_asset_embed_dim,
                "paper_direct_attention_heads": args.paper_direct_attention_heads,
                **direct_metrics,
            }
            model = None
        else:
            net_arch = parse_csv_ints(args.td3_net_arch)
            n_actions = int(train_env.action_space.shape[0])
            action_noise = NormalActionNoise(
                mean=np.zeros(n_actions, dtype=np.float32),
                sigma=np.full(n_actions, float(args.td3_action_noise), dtype=np.float32),
            )
            model = TD3(
                "MlpPolicy",
                train_env,
                seed=args.seed,
                learning_rate=args.td3_learning_rate,
                batch_size=args.td3_batch_size,
                buffer_size=args.td3_buffer_size,
                learning_starts=args.td3_learning_starts,
                train_freq=args.td3_train_freq,
                gradient_steps=args.td3_gradient_steps,
                action_noise=action_noise,
                policy_kwargs={"net_arch": net_arch},
                device=args.device,
                verbose=args.verbose,
            )
            extra_metadata = {"td3_net_arch": net_arch}
        if args.method not in {"eiie_paper_direct", "rat_paper_direct"}:
            model.learn(total_timesteps=args.timesteps_single, progress_bar=False)
            rewards, eval_history_raw = evaluate_single_policy(
                model=model,
                env=env_test,
                n_episodes=args.eval_episodes,
                seed=args.seed,
                mode_label=args.method,
                deterministic=True,
            )
            model.save(str(output_dir / f"{market.lower()}_{args.method}"))
            training_diagnostics = deterministic_training_diagnostics(
                method=args.method,
                seed=args.seed,
                env_steps=args.timesteps_single,
            )
    else:
        if args.method in {"buy_hold_equal", "equal_weight_rebalance"}:
            risky_target = np.full(len(selected_assets), 1.0 / len(selected_assets), dtype=np.float32)
            target_weights = risky_to_portfolio_weights(risky_target)
        elif args.method == "mean_variance_long_only":
            target_weights, extra_metadata = pick_mean_variance_weights(
                df_train=df_train,
                trade_fee=trade_fee,
                window_size=args.window_size,
                initial_cash=args.initial_cash,
                risk_grid=parse_csv_floats(args.meanvar_risk_grid),
                val_ratio=args.meanvar_val_ratio,
                seed=args.seed,
                rebalance_frequency=args.rebalance_frequency,
            )
        else:
            raise ValueError(f"Unsupported method: {args.method}")

        rewards, eval_history_raw = backtest_rule_strategy(
            method=args.method,
            env=env_test,
            target_weights=target_weights,
            n_episodes=args.eval_episodes,
            seed=args.seed,
            rebalance_frequency=args.rebalance_frequency,
        )
        pd.DataFrame(
            {
                "asset": [*selected_assets, "CASH"],
                "weight": target_weights.astype(float),
            }
        ).to_csv(output_dir / "target_weights.csv", index=False)
        training_diagnostics = deterministic_training_diagnostics(method=args.method, seed=args.seed)

    if extra_metadata:
        save_json(output_dir / "method_metadata.json", extra_metadata)
    save_json(output_dir / "training_diagnostics.json", training_diagnostics)

    eval_history = history_to_frame(eval_history_raw)
    if not eval_history.empty:
        eval_history.to_csv(output_dir / "eval_history.csv", index=False)
    eval_summary = summarize_eval_history(eval_history)

    summary = pd.DataFrame(
        [
            {
                "market": market,
                "training_scheme": args.method,
                "seed": int(args.seed),
                "num_assets": len(selected_assets),
                "episodes": len(rewards),
                "mean_reward": round(float(np.mean(rewards)), 6),
                "std_reward": round(float(np.std(rewards)), 6),
                "min_reward": round(float(np.min(rewards)), 6),
                "max_reward": round(float(np.max(rewards)), 6),
                "final_value": eval_summary["final_value"],
                "total_return_pct": eval_summary["total_return_pct"],
                "max_drawdown_pct": eval_summary["max_drawdown_pct"],
                "sharpe_ratio": eval_summary["sharpe_ratio"],
                "eval_steps": eval_summary["eval_steps"],
                "eval_switches": eval_summary["eval_switches"],
                "eval_agg_share": eval_summary["eval_agg_share"],
                "eval_con_share": eval_summary["eval_con_share"],
                "agg_effective_samples": training_diagnostics["modes"]["agg"]["effective_samples"],
                "con_effective_samples": training_diagnostics["modes"]["con"]["effective_samples"],
                "agg_avg_segment_length": training_diagnostics["modes"]["agg"]["avg_segment_length"],
                "con_avg_segment_length": training_diagnostics["modes"]["con"]["avg_segment_length"],
                "agg_update_count": training_diagnostics["modes"]["agg"]["update_count"],
                "con_update_count": training_diagnostics["modes"]["con"]["update_count"],
                "sample_imbalance_ratio": training_diagnostics["sample_imbalance_ratio"],
            }
        ]
    )
    summary.to_csv(output_dir / "market_eval.csv", index=False)

    print("=" * 60)
    print(summary.to_string(index=False))
    print(f"Saved artifacts -> {output_dir}")


if __name__ == "__main__":
    main()
