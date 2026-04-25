"""Train a SAC agent on the pursuit-evasion environment."""

from __future__ import annotations

import argparse
from pathlib import Path

from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.utils import set_random_seed

from pursuit_rl.config import PursuitEvasionConfig
from pursuit_rl.experiments.common import build_vector_env, load_env_config, save_json


def _apply_overrides(config: PursuitEvasionConfig, args: argparse.Namespace) -> PursuitEvasionConfig:
    overrides = {
        "max_steps": args.max_steps,
        "capture_radius": args.capture_radius,
        "spawn_distance_min": args.spawn_distance_min,
        "spawn_distance_max": args.spawn_distance_max,
        "spawn_velocity_scale": args.spawn_velocity_scale,
        "pursuer_max_speed": args.pursuer_max_speed,
        "pursuer_max_accel": args.pursuer_max_accel,
        "evader_max_speed": args.evader_max_speed,
        "evader_max_accel": args.evader_max_accel,
        "progress_reward_scale": args.progress_reward_scale,
        "time_penalty": args.time_penalty,
        "capture_bonus": args.capture_bonus,
        "observation_position_scale": args.observation_position_scale,
        "observation_velocity_scale": args.observation_velocity_scale,
    }

    for key, value in overrides.items():
        if value is not None:
            setattr(config, key, value)

    return config


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a SAC pursuit agent.")
    parser.add_argument("--env-config", type=str, default=None, help="Optional JSON file with environment settings.")
    parser.add_argument("--output-dir", type=str, default="runs/pursuit_sac", help="Directory for checkpoints and models.")
    parser.add_argument("--total-timesteps", type=int, default=300_000, help="Total environment steps for training.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--n-envs", type=int, default=1, help="Number of parallel training environments.")

    parser.add_argument("--learning-rate", type=float, default=3e-4, help="SAC learning rate.")
    parser.add_argument("--buffer-size", type=int, default=200_000, help="Replay buffer size.")
    parser.add_argument("--batch-size", type=int, default=256, help="Batch size.")
    parser.add_argument("--gamma", type=float, default=0.99, help="Discount factor.")
    parser.add_argument("--tau", type=float, default=0.005, help="Target network update rate.")
    parser.add_argument("--train-freq", type=int, default=1, help="Number of env steps between gradient updates.")
    parser.add_argument("--gradient-steps", type=int, default=1, help="Gradient steps per training phase.")
    parser.add_argument("--device", type=str, default="auto", help="PyTorch device, for example auto, cpu, or cuda.")
    parser.add_argument("--verbose", type=int, default=1, help="Stable-Baselines3 verbosity.")

    parser.add_argument("--eval-freq", type=int, default=5_000, help="Evaluation frequency in environment steps.")
    parser.add_argument("--eval-episodes", type=int, default=5, help="Number of episodes per evaluation.")
    parser.add_argument("--checkpoint-freq", type=int, default=10_000, help="Checkpoint frequency in environment steps.")

    parser.add_argument("--max-steps", type=int, default=None, help="Maximum steps per episode.")
    parser.add_argument("--capture-radius", type=float, default=None, help="Capture distance threshold.")
    parser.add_argument("--spawn-distance-min", type=float, default=None, help="Minimum initial separation.")
    parser.add_argument("--spawn-distance-max", type=float, default=None, help="Maximum initial separation.")
    parser.add_argument("--spawn-velocity-scale", type=float, default=None, help="Initial random velocity range.")
    parser.add_argument("--pursuer-max-speed", type=float, default=None, help="Pursuer maximum speed.")
    parser.add_argument("--pursuer-max-accel", type=float, default=None, help="Pursuer maximum acceleration.")
    parser.add_argument("--evader-max-speed", type=float, default=None, help="Evader maximum speed.")
    parser.add_argument("--evader-max-accel", type=float, default=None, help="Evader maximum acceleration.")
    parser.add_argument("--progress-reward-scale", type=float, default=None, help="Scale for distance improvement reward.")
    parser.add_argument("--time-penalty", type=float, default=None, help="Per-step time penalty.")
    parser.add_argument("--capture-bonus", type=float, default=None, help="Bonus reward for capture.")
    parser.add_argument("--observation-position-scale", type=float, default=None, help="Scaling factor for relative position observations.")
    parser.add_argument("--observation-velocity-scale", type=float, default=None, help="Scaling factor for relative velocity observations.")
    return parser


def main() -> None:
    parser = build_argument_parser()
    args = parser.parse_args()

    set_random_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_model_dir = output_dir / "best_model"
    checkpoint_dir = output_dir / "checkpoints"
    tensorboard_dir = output_dir / "tensorboard"
    best_model_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    tensorboard_dir.mkdir(parents=True, exist_ok=True)

    config = _apply_overrides(load_env_config(args.env_config), args)
    save_json(output_dir / "env_config.json", config.to_dict())
    save_json(
        output_dir / "training_config.json",
        {
            "total_timesteps": args.total_timesteps,
            "seed": args.seed,
            "n_envs": args.n_envs,
            "learning_rate": args.learning_rate,
            "buffer_size": args.buffer_size,
            "batch_size": args.batch_size,
            "gamma": args.gamma,
            "tau": args.tau,
            "train_freq": args.train_freq,
            "gradient_steps": args.gradient_steps,
            "eval_freq": args.eval_freq,
            "eval_episodes": args.eval_episodes,
            "checkpoint_freq": args.checkpoint_freq,
            "device": args.device,
            "verbose": args.verbose,
        },
    )

    train_env = build_vector_env(config, num_envs=args.n_envs, seed=args.seed)
    eval_env = build_vector_env(config, num_envs=1, seed=args.seed + 10_000)

    policy_kwargs = {
        "net_arch": {
            "pi": [256, 256],
            "qf": [256, 256],
        }
    }
    model = SAC(
        "MlpPolicy",
        train_env,
        learning_rate=args.learning_rate,
        buffer_size=args.buffer_size,
        batch_size=args.batch_size,
        gamma=args.gamma,
        tau=args.tau,
        train_freq=args.train_freq,
        gradient_steps=args.gradient_steps,
        ent_coef="auto",
        policy_kwargs=policy_kwargs,
        tensorboard_log=str(tensorboard_dir),
        verbose=args.verbose,
        seed=args.seed,
        device=args.device,
    )

    eval_freq = max(args.eval_freq // args.n_envs, 1)
    checkpoint_freq = max(args.checkpoint_freq // args.n_envs, 1)

    callbacks = [
        EvalCallback(
            eval_env,
            best_model_save_path=str(best_model_dir),
            log_path=str(output_dir / "eval"),
            eval_freq=eval_freq,
            n_eval_episodes=args.eval_episodes,
            deterministic=True,
            render=False,
        ),
        CheckpointCallback(
            save_freq=checkpoint_freq,
            save_path=str(checkpoint_dir),
            name_prefix="sac_pursuit",
        ),
    ]

    model.learn(total_timesteps=args.total_timesteps, callback=callbacks)
    model.save(output_dir / "final_model")

    train_env.close()
    eval_env.close()

    print(f"Training finished. Final model saved to: {output_dir / 'final_model.zip'}")
    print(f"Best checkpoint directory: {best_model_dir}")


if __name__ == "__main__":
    main()
