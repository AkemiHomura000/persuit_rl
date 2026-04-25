"""Evaluate a trained SAC pursuit agent."""

from __future__ import annotations

import argparse
from pathlib import Path

from stable_baselines3 import SAC

from pursuit_rl.experiments.common import build_env, load_env_config, rollout_episode, save_json


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate a trained pursuit SAC model.")
    parser.add_argument("--model-path", type=str, required=True, help="Path to the saved SAC model.")
    parser.add_argument("--env-config", type=str, default=None, help="Optional JSON file with environment settings.")
    parser.add_argument("--episodes", type=int, default=10, help="Number of evaluation episodes.")
    parser.add_argument("--seed", type=int, default=123, help="Random seed for evaluation rollouts.")
    parser.add_argument("--stochastic", action="store_true", help="Use stochastic actions instead of deterministic predictions.")
    parser.add_argument("--output-json", type=str, default=None, help="Optional path to save evaluation metrics as JSON.")
    return parser


def main() -> None:
    parser = build_argument_parser()
    args = parser.parse_args()

    config = load_env_config(args.env_config)
    model = SAC.load(args.model_path)
    deterministic = not args.stochastic

    episode_metrics: list[dict[str, float | bool | int]] = []
    total_rewards: list[float] = []
    episode_lengths: list[int] = []
    final_distances: list[float] = []
    successes = 0

    for episode_index in range(args.episodes):
        env = build_env(config)
        result = rollout_episode(
            model,
            env,
            deterministic=deterministic,
            record_frames=False,
            seed=args.seed + episode_index,
        )
        env.close()

        total_rewards.append(result.total_reward)
        episode_lengths.append(result.length)
        final_distances.append(result.final_distance)
        successes += int(result.captured)
        episode_metrics.append(
            {
                "episode": episode_index,
                "total_reward": result.total_reward,
                "length": result.length,
                "captured": result.captured,
                "final_distance": result.final_distance,
            }
        )

    summary = {
        "episodes": args.episodes,
        "success_rate": successes / max(args.episodes, 1),
        "mean_reward": float(sum(total_rewards) / max(len(total_rewards), 1)),
        "mean_length": float(sum(episode_lengths) / max(len(episode_lengths), 1)),
        "mean_final_distance": float(sum(final_distances) / max(len(final_distances), 1)),
        "episodes_detail": episode_metrics,
    }

    print("Evaluation summary")
    print(f"  episodes: {summary['episodes']}")
    print(f"  success rate: {summary['success_rate']:.3f}")
    print(f"  mean reward: {summary['mean_reward']:.3f}")
    print(f"  mean length: {summary['mean_length']:.1f}")
    print(f"  mean final distance: {summary['mean_final_distance']:.3f}")

    if args.output_json is not None:
        save_json(args.output_json, summary)
        print(f"Saved metrics to {Path(args.output_json)}")


if __name__ == "__main__":
    main()
