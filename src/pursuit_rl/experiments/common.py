"""Shared helpers for training, evaluation, and visualization."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from pursuit_rl.config import PursuitEvasionConfig
from pursuit_rl.envs.pursuit_evasion import PursuitEvasionEnv


@dataclass(slots=True)
class RolloutResult:
    total_reward: float
    length: int
    captured: bool
    final_distance: float
    pursuer_positions: np.ndarray
    evader_positions: np.ndarray
    distances: np.ndarray
    rewards: np.ndarray
    frames: list[np.ndarray]


def build_env(config: PursuitEvasionConfig | None = None, render_mode: str | None = None) -> PursuitEvasionEnv:
    return PursuitEvasionEnv(config=config, render_mode=render_mode)


def build_vector_env(
    config: PursuitEvasionConfig | None,
    num_envs: int,
    seed: int | None,
) -> DummyVecEnv:
    def make_thunk(rank: int) -> Callable[[], PursuitEvasionEnv]:
        def _init() -> PursuitEvasionEnv:
            env = PursuitEvasionEnv(config=config)
            env = Monitor(env)
            if seed is not None:
                env.reset(seed=seed + rank)
            return env

        return _init

    return DummyVecEnv([make_thunk(rank) for rank in range(num_envs)])


def rollout_episode(
    model: Any,
    env: PursuitEvasionEnv,
    deterministic: bool = True,
    record_frames: bool = False,
    seed: int | None = None,
) -> RolloutResult:
    observation, _ = env.reset(seed=seed)
    pursuer_positions = [env.pursuer_position.copy()]
    evader_positions = [env.evader_position.copy()]
    distances = [env.previous_distance]
    rewards = [0.0]
    frames: list[np.ndarray] = []

    if record_frames:
        frames.append(env.render())

    total_reward = 0.0
    captured = False
    terminated = False
    truncated = False

    while not (terminated or truncated):
        action, _ = model.predict(observation, deterministic=deterministic)
        observation, reward, terminated, truncated, info = env.step(action)
        total_reward += float(reward)

        pursuer_positions.append(env.pursuer_position.copy())
        evader_positions.append(env.evader_position.copy())
        distances.append(float(info["distance"]))
        rewards.append(float(reward))
        captured = bool(info["captured"])

        if record_frames:
            frames.append(env.render())

    return RolloutResult(
        total_reward=total_reward,
        length=len(rewards) - 1,
        captured=captured,
        final_distance=float(distances[-1]),
        pursuer_positions=np.asarray(pursuer_positions, dtype=np.float32),
        evader_positions=np.asarray(evader_positions, dtype=np.float32),
        distances=np.asarray(distances, dtype=np.float32),
        rewards=np.asarray(rewards, dtype=np.float32),
        frames=frames,
    )


def save_json(path: str | Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def load_env_config(path: str | Path | None) -> PursuitEvasionConfig:
    if path is None:
        return PursuitEvasionConfig()

    config_path = Path(path)
    if not config_path.exists():
        return PursuitEvasionConfig()

    payload = json.loads(config_path.read_text(encoding="utf-8"))
    return PursuitEvasionConfig(**payload)
