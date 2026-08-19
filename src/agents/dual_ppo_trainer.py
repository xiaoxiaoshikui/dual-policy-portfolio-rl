"""
Dual-policy PPO trainer with rolling CVaR-based switching.

This version trains both policies online on the same market trajectory:

- At each step, the active regime is chosen from the current rolling risk.
- The active policy produces the action.
- The environment is stepped once.
- The transition is assigned to the active policy only.
- Aggressive transitions use the raw reward.
- Conservative transitions use a risk-penalized reward.
- Each policy is updated from its own contiguous rollout chunks.

The goal is not a tightly coupled multi-head architecture. It is the simplest
working dual-policy loop that matches the intended research setup.
"""

from __future__ import annotations

import json
import os
from collections import deque
from typing import Optional

import gymnasium as gym
import numpy as np
import torch as th
from stable_baselines3 import PPO
from stable_baselines3.common.buffers import RolloutBuffer
from stable_baselines3.common.callbacks import BaseCallback
from tqdm import tqdm


class SlidingWindowRiskMeasure:
    """
    Rolling-window CVaR over losses.

    Caller must pass `loss = -reward`.
    Higher CVaR means worse downside tail risk.
    """

    def __init__(self, confidence_level: float = 0.95, window_size: int = 100):
        if not 0 < confidence_level < 1:
            raise ValueError("confidence_level must be in (0, 1).")
        if window_size < 1:
            raise ValueError("window_size must be positive.")
        self.confidence_level = float(confidence_level)
        self.window_size = int(window_size)
        self._window: deque[float] = deque(maxlen=self.window_size)

    def update(self, loss: float) -> None:
        self._window.append(float(loss))

    def compute_risk(self) -> float:
        if len(self._window) == 0:
            return 0.0
        arr = np.array(self._window, dtype=np.float32)
        arr_sorted = np.sort(arr)[::-1]
        n_tail = max(1, int((1.0 - self.confidence_level) * len(arr_sorted)))
        return float(np.mean(arr_sorted[:n_tail]))

    def reset(self) -> None:
        self._window.clear()

    def __len__(self) -> int:
        return len(self._window)


class RiskPenaltyWrapper(gym.Wrapper):
    """
    Reward-shaping wrapper retained for compatibility.

    The wrapper is still useful for legacy paths, but the current
    `DualPPOTrainer` performs conservative reward shaping inside its shared
    training loop and reads `lambda_risk` from this wrapper when present.
    """

    def __init__(
        self,
        env: gym.Env,
        risk_measure: SlidingWindowRiskMeasure,
        lambda_risk: float = 0.5,
    ):
        super().__init__(env)
        self.risk_measure = risk_measure
        self.lambda_risk = float(lambda_risk)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.risk_measure.update(-reward)
        risk = self.risk_measure.compute_risk()
        adjusted_reward = reward - self.lambda_risk * max(0.0, risk)
        return obs, adjusted_reward, terminated, truncated, info

    def reset(self, **kwargs):
        return self.env.reset(**kwargs)


class DualPPOTrainer:
    """
    Two PPO policies with online risk-based switching.

    Parameters
    ----------
    env_agg : gym.Env
        Environment used for shared trajectory generation.
    env_con : gym.Env
        Environment used to initialize the conservative PPO model.
        If this is a `RiskPenaltyWrapper`, its `lambda_risk` value is reused
        during the shared training loop.
    risk_measure : SlidingWindowRiskMeasure
        Rolling portfolio risk tracker.
    theta_high : float
        Switch from aggressive to conservative when risk exceeds this level.
    theta_low : float
        Switch from conservative back to aggressive when risk falls below this
        level. Must be strictly lower than `theta_high`.
    min_dwell_steps : int
        Minimum number of steps to remain in the current regime before another
        switch is allowed.
    ppo_kwargs : dict, optional
        Extra keyword arguments forwarded to both PPO constructors.
    verbose : int
        SB3 verbosity level.
    max_env_steps_multiplier : int
        Safety cap for shared-environment interaction steps relative to the
        requested training budgets.
    """

    def __init__(
        self,
        env_agg: gym.Env,
        env_con: gym.Env,
        risk_measure: SlidingWindowRiskMeasure,
        theta_high: float = 0.05,
        theta_low: float = 0.01,
        min_dwell_steps: int = 5,
        ppo_kwargs: Optional[dict] = None,
        verbose: int = 0,
        max_env_steps_multiplier: int = 20,
    ):
        if theta_low >= theta_high:
            raise ValueError("theta_low must be strictly less than theta_high.")
        if min_dwell_steps < 0:
            raise ValueError("min_dwell_steps must be >= 0.")
        if max_env_steps_multiplier < 1:
            raise ValueError("max_env_steps_multiplier must be >= 1.")

        self._validate_spaces(env_agg, env_con)

        kw = dict(ppo_kwargs or {})
        self.train_env = env_agg
        self.model_agg = PPO("MlpPolicy", env_agg, verbose=verbose, **kw)
        self.model_con = PPO("MlpPolicy", env_con, verbose=verbose, **kw)

        self.risk_measure = risk_measure
        self.theta_high = float(theta_high)
        self.theta_low = float(theta_low)
        self.min_dwell_steps = int(min_dwell_steps)
        self.lambda_risk = float(getattr(env_con, "lambda_risk", 0.0))
        self.max_env_steps_multiplier = int(max_env_steps_multiplier)
        self.seed = kw.get("seed")

        self._mode = "agg"
        self._mode_steps = 0
        self.last_train_stats: dict = {}

    @staticmethod
    def _validate_spaces(env_agg: gym.Env, env_con: gym.Env) -> None:
        if type(env_agg.action_space) is not type(env_con.action_space):
            raise ValueError("env_agg and env_con must use the same action space type.")
        if type(env_agg.observation_space) is not type(env_con.observation_space):
            raise ValueError("env_agg and env_con must use the same observation space type.")

        agg_obs_shape = getattr(env_agg.observation_space, "shape", None)
        con_obs_shape = getattr(env_con.observation_space, "shape", None)
        agg_act_shape = getattr(env_agg.action_space, "shape", None)
        con_act_shape = getattr(env_con.action_space, "shape", None)

        if agg_obs_shape != con_obs_shape or agg_act_shape != con_act_shape:
            raise ValueError("env_agg and env_con must expose matching observation/action shapes.")

    def _reset_switch_state(self) -> None:
        self._mode = "agg"
        self._mode_steps = 0

    def _get_model(self, mode: str) -> PPO:
        return self.model_con if mode == "con" else self.model_agg

    def _maybe_switch_mode(self, risk: float) -> str:
        can_switch = self._mode_steps >= self.min_dwell_steps
        if self._mode == "agg" and can_switch and risk > self.theta_high:
            self._mode = "con"
            self._mode_steps = 0
        elif self._mode == "con" and can_switch and risk < self.theta_low:
            self._mode = "agg"
            self._mode_steps = 0
        return self._mode

    def _sample_policy_step(
        self,
        model: PPO,
        obs: np.ndarray,
        deterministic: bool,
    ) -> tuple[np.ndarray, float, float]:
        obs_tensor = th.as_tensor(np.asarray(obs, dtype=np.float32)[None], device=model.device)
        with th.no_grad():
            actions, values, log_probs = model.policy(obs_tensor, deterministic=deterministic)

        actions_np = actions.cpu().numpy()
        if isinstance(model.action_space, gym.spaces.Box):
            if model.policy.squash_output:
                clipped_actions = model.policy.unscale_action(actions_np)
            else:
                clipped_actions = np.clip(actions_np, model.action_space.low, model.action_space.high)
        else:
            clipped_actions = actions_np

        action = np.asarray(clipped_actions[0], dtype=np.float32)
        value = float(values.cpu().numpy().reshape(-1)[0])
        log_prob = float(log_probs.cpu().numpy().reshape(-1)[0])
        return action, value, log_prob

    def _shape_reward(self, raw_reward: float, risk: float, mode: str) -> float:
        reward = float(raw_reward)
        if mode == "con":
            reward -= self.lambda_risk * max(0.0, float(risk))
        return reward

    @staticmethod
    def _new_mode_stats(requested_timesteps: int) -> dict:
        return {
            "requested_timesteps": int(requested_timesteps),
            "segment_lengths": [],
            "segment_count": 0,
            "effective_samples": 0,
            "update_count": 0,
            "update_batch_sizes": [],
        }

    def _record_segment_stats(self, stats: dict, mode: str, segment_length: int) -> None:
        mode_stats = stats["modes"][mode]
        mode_stats["segment_lengths"].append(int(segment_length))
        mode_stats["segment_count"] += 1

    def _record_update_stats(self, stats: dict, mode: str, batch_size: int) -> None:
        mode_stats = stats["modes"][mode]
        mode_stats["effective_samples"] += int(batch_size)
        mode_stats["update_count"] += 1
        mode_stats["update_batch_sizes"].append(int(batch_size))

    def _summarize_mode_stats(self, mode: str, stats: dict, env_steps: int) -> dict:
        mode_stats = stats["modes"][mode]
        seg_lengths = np.array(mode_stats["segment_lengths"], dtype=np.float32)
        update_sizes = np.array(mode_stats["update_batch_sizes"], dtype=np.float32)

        segment_count = int(mode_stats["segment_count"])
        update_count = int(mode_stats["update_count"])
        effective_samples = int(mode_stats["effective_samples"])
        requested_timesteps = int(mode_stats["requested_timesteps"])
        short_threshold = max(2, self.min_dwell_steps)

        summary = {
            "requested_timesteps": requested_timesteps,
            "segment_count": segment_count,
            "avg_segment_length": round(float(seg_lengths.mean()), 4) if segment_count else 0.0,
            "median_segment_length": round(float(np.median(seg_lengths)), 4) if segment_count else 0.0,
            "min_segment_length": int(seg_lengths.min()) if segment_count else 0,
            "max_segment_length": int(seg_lengths.max()) if segment_count else 0,
            "segments_shorter_than_threshold": int(np.sum(seg_lengths < short_threshold)) if segment_count else 0,
            "short_segment_threshold": int(short_threshold),
            "short_segment_ratio": round(float(np.mean(seg_lengths < short_threshold)), 4) if segment_count else 0.0,
            "effective_samples": effective_samples,
            "sample_coverage_ratio": round(float(effective_samples / max(1, requested_timesteps)), 4),
            "update_count": update_count,
            "avg_update_batch_size": round(float(update_sizes.mean()), 4) if update_count else 0.0,
            "env_steps_per_update": round(float(env_steps / max(1, update_count)), 4) if update_count else None,
        }
        return summary

    def _build_train_stats(self, stats: dict, env_steps: int, episodes: int) -> dict:
        summary = {
            "theta_high": self.theta_high,
            "theta_low": self.theta_low,
            "min_dwell_steps": self.min_dwell_steps,
            "lambda_risk": self.lambda_risk,
            "env_steps": int(env_steps),
            "episodes": int(episodes),
            "modes": {
                mode: self._summarize_mode_stats(mode, stats, env_steps)
                for mode in ("agg", "con")
            },
            "warnings": [],
        }

        agg_samples = summary["modes"]["agg"]["effective_samples"]
        con_samples = summary["modes"]["con"]["effective_samples"]
        total_samples = max(1, agg_samples + con_samples)
        summary["modes"]["agg"]["sample_share"] = round(float(agg_samples / total_samples), 4)
        summary["modes"]["con"]["sample_share"] = round(float(con_samples / total_samples), 4)

        for mode in ("agg", "con"):
            mode_stats = summary["modes"][mode]
            if mode_stats["effective_samples"] == 0:
                summary["warnings"].append(f"{mode}: no effective samples collected.")
            elif mode_stats["avg_segment_length"] < mode_stats["short_segment_threshold"]:
                summary["warnings"].append(
                    f"{mode}: average segment length is below the short-segment threshold."
                )
            if mode_stats["update_count"] == 0:
                summary["warnings"].append(f"{mode}: no PPO updates were performed.")

        imbalance = max(agg_samples, con_samples) / max(1, min(agg_samples, con_samples))
        summary["sample_imbalance_ratio"] = round(float(imbalance), 4)
        if min(agg_samples, con_samples) > 0 and imbalance >= 3.0:
            summary["warnings"].append(
                "Training samples are heavily imbalanced between aggressive and conservative policies."
            )
        return summary

    def get_training_diagnostics(self) -> dict:
        return dict(self.last_train_stats)

    @staticmethod
    def _format_mode_summary(mode: str, stats: dict) -> str:
        return (
            f"{mode}: samples={stats['effective_samples']}/{stats['requested_timesteps']} | "
            f"segments={stats['segment_count']} | "
            f"avg_seg={stats['avg_segment_length']:.2f} | "
            f"updates={stats['update_count']} | "
            f"avg_update_batch={stats['avg_update_batch_size']:.2f}"
        )

    def _finalize_segment(self, segment: list[dict], model: PPO) -> list[dict]:
        if not segment:
            return []

        rewards = np.array([item["reward"] for item in segment], dtype=np.float32)
        values = np.array([item["value"] for item in segment], dtype=np.float32)
        advantages = np.zeros_like(rewards, dtype=np.float32)

        last_gae = 0.0
        for step in range(len(segment) - 1, -1, -1):
            if step == len(segment) - 1:
                next_non_terminal = 0.0
                next_value = 0.0
            else:
                next_non_terminal = 1.0
                next_value = float(values[step + 1])
            delta = rewards[step] + model.gamma * next_value * next_non_terminal - values[step]
            last_gae = delta + model.gamma * model.gae_lambda * next_non_terminal * last_gae
            advantages[step] = last_gae

        returns = advantages + values
        finalized: list[dict] = []
        for idx, item in enumerate(segment):
            record = dict(item)
            record["advantage"] = float(advantages[idx])
            record["return"] = float(returns[idx])
            finalized.append(record)
        return finalized

    def _build_rollout_buffer(self, model: PPO, batch: list[dict]) -> RolloutBuffer:
        buffer = RolloutBuffer(
            buffer_size=len(batch),
            observation_space=model.observation_space,
            action_space=model.action_space,
            device=model.device,
            gae_lambda=model.gae_lambda,
            gamma=model.gamma,
            n_envs=1,
        )
        for idx, item in enumerate(batch):
            buffer.observations[idx, 0] = np.asarray(item["obs"], dtype=np.float32)
            buffer.actions[idx, 0] = np.asarray(item["action"], dtype=np.float32)
            buffer.rewards[idx, 0] = float(item["reward"])
            buffer.episode_starts[idx, 0] = float(item["episode_start"])
            buffer.values[idx, 0] = float(item["value"])
            buffer.log_probs[idx, 0] = float(item["log_prob"])
            buffer.advantages[idx, 0] = float(item["advantage"])
            buffer.returns[idx, 0] = float(item["return"])

        buffer.pos = len(batch)
        buffer.full = True
        buffer.generator_ready = False
        return buffer

    def _flush_policy_batch(
        self,
        mode: str,
        pending: list[dict],
        trained_steps: dict[str, int],
        targets: dict[str, int],
        stats: dict,
        callback: Optional[BaseCallback] = None,
    ) -> int:
        if not pending:
            return 0
        if len(pending) < 2:
            return 0

        model = self._get_model(mode)
        batch = list(pending)
        model.rollout_buffer = self._build_rollout_buffer(model, batch)
        model.num_timesteps += len(batch)
        model._update_current_progress_remaining(
            min(model.num_timesteps, max(1, targets[mode])),
            max(1, targets[mode]),
        )
        model.train()
        if callback is not None:
            callback.on_rollout_end()
        pending.clear()
        trained_steps[mode] += len(batch)
        self._record_update_stats(stats, mode, len(batch))
        return len(batch)

    def select_action(
        self,
        obs: np.ndarray,
        deterministic: bool = False,
    ) -> tuple[np.ndarray, str, float]:
        risk = self.risk_measure.compute_risk()
        self._maybe_switch_mode(risk)
        model = self._get_model(self._mode)
        action, _, _ = self._sample_policy_step(model, obs, deterministic=deterministic)
        return action, self._mode, risk

    def train(
        self,
        total_timesteps_agg: int,
        total_timesteps_con: int,
        callback_agg: Optional[BaseCallback] = None,
        callback_con: Optional[BaseCallback] = None,
    ) -> None:
        targets = {
            "agg": int(total_timesteps_agg),
            "con": int(total_timesteps_con),
        }
        if targets["agg"] < 0 or targets["con"] < 0:
            raise ValueError("Training timesteps must be >= 0.")
        if targets["agg"] == 0 and targets["con"] == 0:
            print("No training requested.")
            return

        callbacks = {
            "agg": callback_agg,
            "con": callback_con,
        }
        self.model_agg._setup_learn(
            total_timesteps=max(1, targets["agg"]),
            callback=None,
            reset_num_timesteps=True,
            tb_log_name="dual_policy_agg",
            progress_bar=False,
        )
        self.model_con._setup_learn(
            total_timesteps=max(1, targets["con"]),
            callback=None,
            reset_num_timesteps=True,
            tb_log_name="dual_policy_con",
            progress_bar=False,
        )
        for mode, callback in callbacks.items():
            if callback is None:
                continue
            callback.init_callback(self._get_model(mode))
            callback.on_training_start(locals(), globals())

        rng = np.random.default_rng(self.seed)
        trained_steps = {"agg": 0, "con": 0}
        pending_batches = {"agg": [], "con": []}
        stats = {
            "modes": {
                "agg": self._new_mode_stats(targets["agg"]),
                "con": self._new_mode_stats(targets["con"]),
            }
        }

        total_requested = max(1, targets["agg"] + targets["con"])
        max_env_steps = self.max_env_steps_multiplier * total_requested

        env_steps = 0
        episode_idx = 0
        self.risk_measure.reset()
        self._reset_switch_state()

        seed = None if self.seed is None else int(rng.integers(1_000_000))
        obs, _ = self.train_env.reset(seed=seed)
        segment: list[dict] = []
        segment_start = True

        pbar = tqdm(total=total_requested, desc="Training dual-policy PPO")
        while trained_steps["agg"] < targets["agg"] or trained_steps["con"] < targets["con"]:
            if env_steps >= max_env_steps:
                raise RuntimeError(
                    "Training aborted after reaching the shared environment step cap. "
                    "One policy did not receive enough samples under the current "
                    "switching thresholds. Lower theta_high, reduce min_dwell_steps, "
                    "or reduce the requested timesteps."
                )

            mode = self._mode
            model = self._get_model(mode)
            risk_before = self.risk_measure.compute_risk()
            action, value, log_prob = self._sample_policy_step(model, obs, deterministic=False)

            next_obs, raw_reward, terminated, truncated, info = self.train_env.step(action)
            done = bool(terminated or truncated)
            env_steps += 1

            self.risk_measure.update(-float(raw_reward))
            risk_after = self.risk_measure.compute_risk()
            self._mode_steps += 1

            if trained_steps[mode] < targets[mode]:
                transition = {
                    "obs": np.asarray(obs, dtype=np.float32).copy(),
                    "action": np.asarray(action, dtype=np.float32).copy(),
                    "reward": self._shape_reward(raw_reward=float(raw_reward), risk=risk_after, mode=mode),
                    "value": float(value),
                    "log_prob": float(log_prob),
                    "episode_start": float(segment_start),
                }
                segment.append(transition)
                segment_start = False

            callback = callbacks.get(mode)
            if callback is not None:
                callback.update_locals(
                    {
                        "obs": obs,
                        "new_obs": next_obs,
                        "reward": float(raw_reward),
                        "risk_before": float(risk_before),
                        "risk_after": float(risk_after),
                        "mode": mode,
                        "done": done,
                        "info": info,
                    }
                )
                if not callback.on_step():
                    break

            next_mode = self._mode if done else self._maybe_switch_mode(risk_after)
            chunk_full = len(segment) >= model.n_steps if segment else False
            mode_switched = (not done) and next_mode != mode
            boundary = chunk_full or done or mode_switched

            if boundary and segment:
                self._record_segment_stats(stats, mode, len(segment))
                pending_batches[mode].extend(self._finalize_segment(segment, model))
                segment = []
                segment_start = True

                remaining_target = max(0, targets[mode] - trained_steps[mode])
                should_flush = (
                    len(pending_batches[mode]) >= model.n_steps
                    or remaining_target <= len(pending_batches[mode])
                    or done
                )
                if should_flush:
                    flushed = self._flush_policy_batch(
                        mode=mode,
                        pending=pending_batches[mode],
                        trained_steps=trained_steps,
                        targets=targets,
                        stats=stats,
                        callback=callback,
                    )
                    if flushed:
                        pbar.update(min(flushed, max(0, total_requested - pbar.n)))
                        pbar.set_postfix(
                            agg=trained_steps["agg"],
                            con=trained_steps["con"],
                            mode=self._mode,
                            risk=f"{risk_after:.4f}",
                        )

            if done:
                episode_idx += 1
                self.risk_measure.reset()
                self._reset_switch_state()
                seed = None if self.seed is None else int(rng.integers(1_000_000))
                obs, _ = self.train_env.reset(seed=seed)
                segment = []
                segment_start = True
                continue

            obs = next_obs

        for mode, callback in callbacks.items():
            if callback is not None:
                callback.on_training_end()

        pbar.close()
        self.last_train_stats = self._build_train_stats(
            stats=stats,
            env_steps=env_steps,
            episodes=episode_idx + 1,
        )
        print("=" * 60)
        print(
            "Training complete. "
            f"agg_steps={trained_steps['agg']} | "
            f"con_steps={trained_steps['con']} | "
            f"env_steps={env_steps} | episodes={episode_idx + 1}"
        )
        print(self._format_mode_summary("agg", self.last_train_stats["modes"]["agg"]))
        print(self._format_mode_summary("con", self.last_train_stats["modes"]["con"]))
        if self.last_train_stats["warnings"]:
            print("Warnings:")
            for warning in self.last_train_stats["warnings"]:
                print(f"  - {warning}")

    @staticmethod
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

    def test(
        self,
        env: gym.Env,
        n_episodes: int = 50,
        seed: int = 42,
        deterministic: bool = True,
        capture_history: bool = False,
    ) -> list[float] | tuple[list[float], list[dict]]:
        rng = np.random.default_rng(seed)
        reward_over_episodes: list[float] = []
        eval_history: list[dict] = []

        tbar = tqdm(range(n_episodes), desc="Evaluating")
        for ep in tbar:
            self.risk_measure.reset()
            self._reset_switch_state()

            ep_seed = int(rng.integers(1_000_000))
            obs, _ = env.reset(seed=ep_seed)
            done = False
            ep_reward = 0.0
            last_mode = self._mode
            last_risk = 0.0

            while not done:
                action, mode, risk = self.select_action(obs, deterministic=deterministic)
                obs, reward, terminated, truncated, info = env.step(action)
                done = bool(terminated or truncated)

                self.risk_measure.update(-float(reward))
                self._mode_steps += 1

                info["mode"] = mode
                info["risk"] = float(risk)
                info["episode_id"] = int(ep)
                ep_reward += float(reward)
                last_mode = mode
                last_risk = risk

                if not done:
                    self._maybe_switch_mode(self.risk_measure.compute_risk())

            reward_over_episodes.append(ep_reward)
            if capture_history:
                eval_history.extend(self._copy_history(env.history, episode_id=ep))

            if (ep + 1) % max(1, n_episodes // 10) == 0:
                tbar.set_description(
                    f"ep={ep + 1:>4d}  "
                    f"avg_r={np.mean(reward_over_episodes):+.4f}  "
                    f"mode={last_mode}  CVaR={last_risk:.4f}"
                )

        if capture_history:
            return reward_over_episodes, eval_history
        return reward_over_episodes

    def save(self, base_path: str) -> None:
        parent = os.path.dirname(base_path)
        if parent:
            os.makedirs(parent, exist_ok=True)

        self.model_agg.save(f"{base_path}_agg")
        self.model_con.save(f"{base_path}_con")

        config = {
            "theta_high": self.theta_high,
            "theta_low": self.theta_low,
            "min_dwell_steps": self.min_dwell_steps,
            "lambda_risk": self.lambda_risk,
            "risk_confidence_level": self.risk_measure.confidence_level,
            "risk_window_size": self.risk_measure.window_size,
            "training_diagnostics": self.last_train_stats,
        }
        with open(f"{base_path}_config.json", "w", encoding="utf-8") as fh:
            json.dump(config, fh, indent=2)

        print(
            f"Saved:\n"
            f"  {base_path}_agg.zip\n"
            f"  {base_path}_con.zip\n"
            f"  {base_path}_config.json"
        )

    @classmethod
    def load(
        cls,
        base_path: str,
        env_agg: gym.Env,
        env_con: gym.Env,
    ) -> "DualPPOTrainer":
        config_path = f"{base_path}_config.json"
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Config not found: {config_path}")

        with open(config_path, encoding="utf-8") as fh:
            cfg = json.load(fh)

        risk_measure = SlidingWindowRiskMeasure(
            confidence_level=cfg["risk_confidence_level"],
            window_size=cfg["risk_window_size"],
        )

        trainer = cls.__new__(cls)
        trainer.train_env = env_agg
        trainer.model_agg = PPO.load(f"{base_path}_agg", env=env_agg)
        trainer.model_con = PPO.load(f"{base_path}_con", env=env_con)
        trainer.risk_measure = risk_measure
        trainer.theta_high = float(cfg["theta_high"])
        trainer.theta_low = float(cfg["theta_low"])
        trainer.min_dwell_steps = int(cfg.get("min_dwell_steps", 0))
        trainer.lambda_risk = float(cfg.get("lambda_risk", getattr(env_con, "lambda_risk", 0.0)))
        trainer.max_env_steps_multiplier = 20
        trainer.seed = None
        trainer._mode = "agg"
        trainer._mode_steps = 0
        trainer.last_train_stats = cfg.get("training_diagnostics", {})

        print(
            f"Loaded from:\n"
            f"  {base_path}_agg.zip\n"
            f"  {base_path}_con.zip\n"
            f"  theta_high={trainer.theta_high}, theta_low={trainer.theta_low}, "
            f"min_dwell_steps={trainer.min_dwell_steps}"
        )
        return trainer
