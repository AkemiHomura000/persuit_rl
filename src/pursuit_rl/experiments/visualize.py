"""Generate trajectory plots and animations for a trained SAC pursuit agent."""

from __future__ import annotations

import argparse
from pathlib import Path

from stable_baselines3 import SAC

from pursuit_rl.experiments.common import build_env, load_env_config, rollout_episode, save_json
from pursuit_rl.rendering import save_animation, save_episode_summary


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Visualize a trained pursuit SAC model.")
    parser.add_argument("--model-path", type=str, required=True, help="Path to the saved SAC model.")
    parser.add_argument("--env-config", type=str, default=None, help="Optional JSON file with environment settings.")
    parser.add_argument("--output-dir", type=str, default="visuals", help="Directory for exported figures and GIFs.")
    parser.add_argument("--seed", type=int, default=123, help="Random seed for the visualization rollout.")
    parser.add_argument("--stochastic", action="store_true", help="Use stochastic actions instead of deterministic predictions.")
    parser.add_argument("--fps", type=int, default=20, help="Frames per second for the GIF.")
    return parser


def main() -> None:
    parser = build_argument_parser()
    args = parser.parse_args()

    config = load_env_config(args.env_config)
    model = SAC.load(args.model_path)
    env = build_env(config)
    result = rollout_episode(
        model,
        env,
        deterministic=not args.stochastic,
        record_frames=True,
        seed=args.seed,
    )
    env.close()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "episode_summary.png"
    gif_path = output_dir / "episode.gif"
    metrics_path = output_dir / "episode_metrics.json"

    save_episode_summary(
        pursuer_positions=result.pursuer_positions,
        evader_positions=result.evader_positions,
        distances=result.distances,
        rewards=result.rewards,
        output_path=summary_path,
        config=config,
    )
    save_animation(result.frames, gif_path, fps=args.fps)
    save_json(
        metrics_path,
        {
            "total_reward": result.total_reward,
            "length": result.length,
            "captured": result.captured,
            "final_distance": result.final_distance,
        },
    )

    print(f"Saved summary plot to {summary_path}")
    print(f"Saved animation to {gif_path}")
    print(f"Saved rollout metrics to {metrics_path}")


if __name__ == "__main__":
    main()
