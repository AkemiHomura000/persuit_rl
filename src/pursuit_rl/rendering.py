"""Rendering helpers for pursuit-evasion rollouts."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
from matplotlib.patches import Circle

from pursuit_rl.config import PursuitEvasionConfig


def _as_position_array(values: Sequence[np.ndarray]) -> np.ndarray:
    if not values:
        return np.zeros((0, 2), dtype=np.float32)
    return np.asarray(values, dtype=np.float32)


def render_state_frame(
    pursuer_position: np.ndarray,
    evader_position: np.ndarray,
    pursuer_history: Sequence[np.ndarray],
    evader_history: Sequence[np.ndarray],
    config: PursuitEvasionConfig,
    step_index: int | None = None,
    reward: float | None = None,
) -> np.ndarray:
    pursuer_position = np.asarray(pursuer_position, dtype=np.float32)
    evader_position = np.asarray(evader_position, dtype=np.float32)
    pursuer_history_array = _as_position_array(pursuer_history)
    evader_history_array = _as_position_array(evader_history)

    center = 0.5 * (pursuer_position + evader_position)
    current_distance = float(np.linalg.norm(evader_position - pursuer_position))
    view_radius = max(
        config.spawn_distance_max * 1.5,
        current_distance * 1.4,
        config.capture_radius * 10.0,
    )

    fig, ax = plt.subplots(figsize=(6.2, 6.2), dpi=150)
    fig.patch.set_facecolor("#08101f")
    ax.set_facecolor("#08101f")

    ax.set_xlim(center[0] - view_radius, center[0] + view_radius)
    ax.set_ylim(center[1] - view_radius, center[1] + view_radius)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")

    if len(pursuer_history_array) > 1:
        ax.plot(
            pursuer_history_array[:, 0],
            pursuer_history_array[:, 1],
            color="#38bdf8",
            linewidth=2.0,
            alpha=0.75,
        )
    if len(evader_history_array) > 1:
        ax.plot(
            evader_history_array[:, 0],
            evader_history_array[:, 1],
            color="#fb7185",
            linewidth=2.0,
            alpha=0.75,
        )

    ax.add_patch(
        Circle(
            pursuer_position,
            config.capture_radius,
            fill=False,
            linewidth=1.5,
            linestyle="--",
            edgecolor="#f8fafc",
            alpha=0.8,
        )
    )

    ax.scatter(
        pursuer_position[0],
        pursuer_position[1],
        s=170,
        color="#38bdf8",
        edgecolor="#f8fafc",
        linewidth=1.2,
        zorder=5,
        label="Pursuer",
    )
    ax.scatter(
        evader_position[0],
        evader_position[1],
        s=170,
        color="#fb7185",
        edgecolor="#f8fafc",
        linewidth=1.2,
        zorder=5,
        label="Evader",
    )

    title = f"Step {step_index}" if step_index is not None else "Pursuit Rollout"
    if reward is not None:
        title = f"{title} | reward={reward:.3f}"
    title = f"{title} | distance={current_distance:.3f}"
    ax.set_title(title, color="#e2e8f0", fontsize=11, pad=10)

    canvas = FigureCanvas(fig)
    canvas.draw()
    frame = np.asarray(canvas.buffer_rgba(), dtype=np.uint8)[..., :3].copy()
    plt.close(fig)
    return frame


def save_animation(frames: Sequence[np.ndarray], output_path: str | Path, fps: int = 20) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not frames:
        raise ValueError("Cannot save an animation without frames.")
    imageio.mimsave(output_path, list(frames), fps=fps)


def save_episode_summary(
    pursuer_positions: Sequence[np.ndarray],
    evader_positions: Sequence[np.ndarray],
    distances: Sequence[float],
    rewards: Sequence[float],
    output_path: str | Path,
    config: PursuitEvasionConfig,
) -> None:
    pursuer_positions_array = _as_position_array(pursuer_positions)
    evader_positions_array = _as_position_array(evader_positions)
    distances_array = np.asarray(distances, dtype=np.float32)
    rewards_array = np.asarray(rewards, dtype=np.float32)

    if len(pursuer_positions_array) == 0 or len(evader_positions_array) == 0:
        raise ValueError("Cannot plot an empty rollout.")

    fig = plt.figure(figsize=(13.5, 4.8), dpi=150)
    fig.patch.set_facecolor("#08101f")
    grid = fig.add_gridspec(1, 3, width_ratios=[1.4, 1.0, 1.0])

    ax_path = fig.add_subplot(grid[0, 0])
    ax_distance = fig.add_subplot(grid[0, 1])
    ax_reward = fig.add_subplot(grid[0, 2])

    for ax in (ax_path, ax_distance, ax_reward):
        ax.set_facecolor("#0f172a")
        ax.tick_params(colors="#cbd5e1")
        for spine in ax.spines.values():
            spine.set_color("#334155")

    ax_path.plot(
        pursuer_positions_array[:, 0],
        pursuer_positions_array[:, 1],
        color="#38bdf8",
        linewidth=2.0,
        label="Pursuer",
    )
    ax_path.plot(
        evader_positions_array[:, 0],
        evader_positions_array[:, 1],
        color="#fb7185",
        linewidth=2.0,
        label="Evader",
    )
    ax_path.scatter(*pursuer_positions_array[0], s=75, color="#0ea5e9", edgecolor="white", zorder=5)
    ax_path.scatter(*evader_positions_array[0], s=75, color="#f43f5e", edgecolor="white", zorder=5)
    ax_path.scatter(*pursuer_positions_array[-1], s=95, color="#7dd3fc", edgecolor="white", zorder=6)
    ax_path.scatter(*evader_positions_array[-1], s=95, color="#fda4af", edgecolor="white", zorder=6)
    ax_path.add_patch(
        Circle(
            pursuer_positions_array[-1],
            config.capture_radius,
            fill=False,
            linewidth=1.3,
            linestyle="--",
            edgecolor="#e2e8f0",
        )
    )
    ax_path.set_title("Trajectories", color="#e2e8f0")
    ax_path.set_aspect("equal", adjustable="box")
    ax_path.legend(frameon=False, labelcolor="#e2e8f0")

    ax_distance.plot(distances_array, color="#38bdf8", linewidth=2.0)
    ax_distance.set_title("Distance", color="#e2e8f0")
    ax_distance.set_xlabel("Step", color="#cbd5e1")
    ax_distance.set_ylabel("Meters", color="#cbd5e1")

    ax_reward.plot(rewards_array, color="#f59e0b", linewidth=2.0)
    ax_reward.set_title("Reward", color="#e2e8f0")
    ax_reward.set_xlabel("Step", color="#cbd5e1")
    ax_reward.set_ylabel("Reward", color="#cbd5e1")

    fig.tight_layout(pad=2.0)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
