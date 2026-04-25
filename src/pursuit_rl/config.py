"""Shared configuration for the pursuit-evasion environment."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(slots=True)
class PursuitEvasionConfig:
    """Parameters that define the pursuit-evasion dynamics and reward."""

    dt: float = 0.1
    max_steps: int = 300
    capture_radius: float = 0.45

    spawn_distance_min: float = 4.0
    spawn_distance_max: float = 8.0
    spawn_velocity_scale: float = 0.25

    pursuer_max_speed: float = 1.35
    pursuer_max_accel: float = 1.0
    evader_max_speed: float = 1.0
    evader_max_accel: float = 0.9

    observation_position_scale: float = 10.0
    observation_velocity_scale: float = 1.5

    progress_reward_scale: float = 1.0
    time_penalty: float = 0.01
    capture_bonus: float = 50.0

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)
