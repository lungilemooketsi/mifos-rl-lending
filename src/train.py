from __future__ import annotations

import argparse
from pathlib import Path

from stable_baselines3 import DQN, PPO
from stable_baselines3.common.monitor import Monitor

from src.calibrate import SyntheticCalibrator
from src.env import MifosLoanEnv
from src.fairness import FairnessPenaltyWrapper

WEIGHT_PROFILES: dict[str, dict[str, float]] = {
    "profit": {"profit": 1.5, "inclusion": 0.1, "default_pen": 1.5},
    "balanced": {"profit": 1.0, "inclusion": 0.35, "default_pen": 1.5},
    "inclusion": {"profit": 0.7, "inclusion": 0.9, "default_pen": 1.2},
}


def make_env(profile: str, use_fairness: bool, seed: int):
    base_env = MifosLoanEnv(
        calibrator=SyntheticCalibrator(),
        reward_weights=WEIGHT_PROFILES[profile],
        seed=seed,
    )
    if use_fairness:
        base_env = FairnessPenaltyWrapper(base_env)
    return Monitor(base_env)


def train(algo: str, profile: str, use_fairness: bool, timesteps: int, seed: int) -> None:
    out_dir = Path("reports/models")
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = "fair" if use_fairness else "shield_only"

    env = make_env(profile=profile, use_fairness=use_fairness, seed=seed)
    try:
        if algo == "ppo":
            model = PPO("MlpPolicy", env, learning_rate=3e-4, gae_lambda=0.95, seed=seed, verbose=0)
        elif algo == "dqn":
            model = DQN("MlpPolicy", env, learning_rate=1e-3, buffer_size=50_000, seed=seed, verbose=0)
        else:
            raise ValueError(f"Unsupported algo: {algo}")

        model.learn(total_timesteps=timesteps)
        model.save(out_dir / f"{algo}_{profile}_{tag}_seed{seed}")
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--algos", nargs="+", default=["ppo", "dqn"])
    parser.add_argument("--profiles", nargs="+", default=["profit", "balanced", "inclusion"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--timesteps", type=int, default=50_000)
    args = parser.parse_args()

    for algo in args.algos:
        for profile in args.profiles:
            for use_fairness in (False, True):
                for seed in args.seeds:
                    train(algo, profile, use_fairness, args.timesteps, seed)


if __name__ == "__main__":
    main()