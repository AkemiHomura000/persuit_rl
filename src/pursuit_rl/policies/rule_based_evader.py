"""Rule-based evader policy."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pursuit_rl.config import PursuitEvasionConfig


@dataclass(slots=True)
class RuleBasedEvaderPolicy:
    """Move directly away from the pursuer with maximum acceleration."""

    config: PursuitEvasionConfig

    def compute_acceleration(
        self,
        pursuer_position: np.ndarray,
        pursuer_velocity: np.ndarray,
        evader_position: np.ndarray,
        evader_velocity: np.ndarray,
    ) -> np.ndarray:
        escape_vector = np.asarray(evader_position - pursuer_position, dtype=np.float32)
        escape_norm = float(np.linalg.norm(escape_vector))

        if escape_norm < 1e-8:
            escape_vector = np.asarray(evader_velocity - pursuer_velocity, dtype=np.float32)
            escape_norm = float(np.linalg.norm(escape_vector))

        if escape_norm < 1e-8:
            escape_vector = np.array([1.0, 0.0], dtype=np.float32)
            escape_norm = 1.0

        direction = escape_vector / escape_norm
        return (direction * self.config.evader_max_accel).astype(np.float32)
