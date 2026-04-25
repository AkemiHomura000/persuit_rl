"""Continuous 2D pursuit-evasion environment."""

from __future__ import annotations

from typing import Callable

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from pursuit_rl.config import PursuitEvasionConfig
from pursuit_rl.policies.rule_based_evader import RuleBasedEvaderPolicy
from pursuit_rl.rendering import render_state_frame


def _clip_vector(vector: np.ndarray, max_norm: float) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm <= max_norm or norm < 1e-8:
        return vector.astype(np.float32)
    return (vector * (max_norm / norm)).astype(np.float32)


class PursuitEvasionEnv(gym.Env[np.ndarray, np.ndarray]):
    """A single-agent pursuit-evasion task with a scripted evader."""

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 20}

    def __init__(
        self,
        config: PursuitEvasionConfig | None = None,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        self.config = config or PursuitEvasionConfig()
        self.render_mode = render_mode
        self.evader_policy = RuleBasedEvaderPolicy(self.config)

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(
            low=-10.0,
            high=10.0,
            shape=(10,),
            dtype=np.float32,
        )

        self.pursuer_position = np.zeros(2, dtype=np.float32)
        self.pursuer_velocity = np.zeros(2, dtype=np.float32)
        self.evader_position = np.zeros(2, dtype=np.float32)
        self.evader_velocity = np.zeros(2, dtype=np.float32)
        self.previous_distance = 0.0
        self.step_count = 0

        self.pursuer_history: list[np.ndarray] = []
        self.evader_history: list[np.ndarray] = []
        self.distance_history: list[float] = []
        self.reward_history: list[float] = []

    def _sample_initial_velocity(self) -> np.ndarray:
        velocity = self.np_random.uniform(
            low=-self.config.spawn_velocity_scale,
            high=self.config.spawn_velocity_scale,
            size=2,
        )
        return np.asarray(velocity, dtype=np.float32)

    def _compute_distance(self) -> float:
        return float(np.linalg.norm(self.evader_position - self.pursuer_position))

    def _get_observation(self) -> np.ndarray:
        relative_position = self.evader_position - self.pursuer_position
        relative_velocity = self.evader_velocity - self.pursuer_velocity
        distance = float(np.linalg.norm(relative_position))

        if distance > 1e-8:
            closing_speed = -float(np.dot(relative_position, relative_velocity)) / distance
        else:
            closing_speed = 0.0

        obs = np.array(
            [
                relative_position[0] / self.config.observation_position_scale,
                relative_position[1] / self.config.observation_position_scale,
                relative_velocity[0] / self.config.observation_velocity_scale,
                relative_velocity[1] / self.config.observation_velocity_scale,
                self.pursuer_velocity[0] / self.config.pursuer_max_speed,
                self.pursuer_velocity[1] / self.config.pursuer_max_speed,
                self.evader_velocity[0] / self.config.evader_max_speed,
                self.evader_velocity[1] / self.config.evader_max_speed,
                distance / self.config.observation_position_scale,
                closing_speed / self.config.observation_velocity_scale,
            ],
            dtype=np.float32,
        )
        return np.clip(obs, -10.0, 10.0)

    def _append_history(self, reward: float) -> None:
        self.pursuer_history.append(self.pursuer_position.copy())
        self.evader_history.append(self.evader_position.copy())
        self.distance_history.append(self._compute_distance())
        self.reward_history.append(float(reward))

    def _build_info(self, distance: float, captured: bool, reward: float, distance_change: float) -> dict:
        return {
            "distance": distance,
            "distance_change": distance_change,
            "captured": captured,
            "pursuer_speed": float(np.linalg.norm(self.pursuer_velocity)),
            "evader_speed": float(np.linalg.norm(self.evader_velocity)),
            "pursuer_position": self.pursuer_position.copy(),
            "evader_position": self.evader_position.copy(),
            "reward": reward,
        }

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict | None = None,
    ) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        if seed is not None:
            self.action_space.seed(seed)

        spawn_distance = float(
            self.np_random.uniform(self.config.spawn_distance_min, self.config.spawn_distance_max)
        )
        spawn_angle = float(self.np_random.uniform(-np.pi, np.pi))
        relative_position = spawn_distance * np.array(
            [np.cos(spawn_angle), np.sin(spawn_angle)],
            dtype=np.float32,
        )

        self.pursuer_position = (-0.5 * relative_position).astype(np.float32)
        self.evader_position = (0.5 * relative_position).astype(np.float32)
        self.pursuer_velocity = self._sample_initial_velocity()
        self.evader_velocity = self._sample_initial_velocity()

        self.previous_distance = self._compute_distance()
        self.step_count = 0
        self.pursuer_history = [self.pursuer_position.copy()]
        self.evader_history = [self.evader_position.copy()]
        self.distance_history = [self.previous_distance]
        self.reward_history = [0.0]

        observation = self._get_observation()
        info = self._build_info(self.previous_distance, False, 0.0, 0.0)
        return observation, info

    def step(self, action: np.ndarray):
        pursuer_action = np.asarray(action, dtype=np.float32)
        pursuer_action = np.clip(pursuer_action, self.action_space.low, self.action_space.high)

        pursuer_acceleration = pursuer_action * self.config.pursuer_max_accel
        evader_acceleration = self.evader_policy.compute_acceleration(
            pursuer_position=self.pursuer_position,
            pursuer_velocity=self.pursuer_velocity,
            evader_position=self.evader_position,
            evader_velocity=self.evader_velocity,
        )

        self.pursuer_velocity = _clip_vector(
            self.pursuer_velocity + pursuer_acceleration * self.config.dt,
            self.config.pursuer_max_speed,
        )
        self.evader_velocity = _clip_vector(
            self.evader_velocity + evader_acceleration * self.config.dt,
            self.config.evader_max_speed,
        )

        self.pursuer_position = (self.pursuer_position + self.pursuer_velocity * self.config.dt).astype(np.float32)
        self.evader_position = (self.evader_position + self.evader_velocity * self.config.dt).astype(np.float32)

        self.step_count += 1
        distance = self._compute_distance()
        distance_change = self.previous_distance - distance

        reward = self.config.progress_reward_scale * distance_change - self.config.time_penalty
        captured = distance <= self.config.capture_radius
        if captured:
            reward += self.config.capture_bonus

        self.previous_distance = distance
        self._append_history(reward)

        terminated = bool(captured)
        truncated = bool(self.step_count >= self.config.max_steps and not terminated)
        observation = self._get_observation()
        info = self._build_info(distance, captured, float(reward), distance_change)
        return observation, float(reward), terminated, truncated, info

    def render(self):
        return render_state_frame(
            pursuer_position=self.pursuer_position,
            evader_position=self.evader_position,
            pursuer_history=self.pursuer_history,
            evader_history=self.evader_history,
            config=self.config,
            step_index=self.step_count,
            reward=self.reward_history[-1] if self.reward_history else None,
        )

    def close(self) -> None:
        return None


def make_env(
    config: PursuitEvasionConfig | None = None,
    render_mode: str | None = None,
    seed: int | None = None,
) -> Callable[[], PursuitEvasionEnv]:
    """Return a thunk that creates a configured environment instance."""

    def _thunk() -> PursuitEvasionEnv:
        env = PursuitEvasionEnv(config=config, render_mode=render_mode)
        if seed is not None:
            env.reset(seed=seed)
        return env

    return _thunk
