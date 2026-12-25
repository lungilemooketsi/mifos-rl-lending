from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any

import numpy as np
from stable_baselines3 import DQN, PPO

from src.calibrate import SyntheticCalibrator
from src.env import MifosLoanEnv
from src.train import WEIGHT_PROFILES

SHOCK_REGIMES: dict[str, dict[str, float]] = {
    "baseline": {"rate_shock": 0.0, "income_shock": 0.0, "liquidity_scale": 1.0},
    "rate_hike": {"rate_shock": 0.06, "income_shock": 0.0, "liquidity_scale": 1.0},
    "stagflation": {"rate_shock": 0.06, "income_shock": 1.2, "liquidity_scale": 1.0},
    "liquidity_crunch": {"rate_shock": 0.0, "income_shock": 0.2, "liquidity_scale": 0.5},
}

MODEL_PATTERN = re.compile(
    r"^(?P<algo>ppo|dqn)_(?P<profile>[a-z]+)_(?P<tag>fair|shield_only)_seed(?P<seed>\d+)\.zip$"
)


def compute_dir(approvals_by_group: dict[str, list[int]]) -> float:
    rates = [float(np.mean(v)) for v in approvals_by_group.values() if len(v) > 0]
    if len(rates) < 2:
        return 1.0
    max_rate = max(rates)
    return float(min(rates) / max_rate) if max_rate > 1e-9 else 1.0


def compute_apr_spread(aprs_by_group: dict[str, list[float]]) -> float:
    means = [float(np.mean(v)) for v in aprs_by_group.values() if len(v) > 0]
    if len(means) < 2:
        return 0.0
    return float(max(means) - min(means))


def compute_cvar_95(values: np.ndarray) -> float:
    if values.size == 0:
        return 0.0
    q05 = float(np.quantile(values, 0.05))
    tail = values[values <= q05]
    return float(tail.mean()) if tail.size > 0 else q05


def rollout_policy(
    policy_fn,
    regime: str,
    shock_cfg: dict[str, float],
    reward_weights: dict[str, float],
    episodes: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    cal = SyntheticCalibrator()
    env_shock = {"rate_shock": shock_cfg["rate_shock"], "income_shock": shock_cfg["income_shock"]}
    liq_scale = float(shock_cfg.get("liquidity_scale", 1.0))

    env = MifosLoanEnv(
        calibrator=cal,
        shock_cfg=env_shock,
        reward_weights=reward_weights,
        seed=seed,
    )

    ep_cashflows: list[float] = []
    defaults: list[int] = []
    approvals: list[int] = []
    shields: list[int] = []
    approvals_by_group: dict[str, list[int]] = {}
    aprs_by_group: dict[str, list[float]] = {}

    try:
        for _ in range(episodes):
            ep_seed = int(rng.integers(0, 1_000_000))
            obs, _ = env.reset(seed=ep_seed, options={"liquidity_scale": liq_scale})
            done = False
            ep_cf = 0.0

            while not done:
                action = policy_fn(obs, env)
                obs, _, terminated, truncated, info = env.step(action)
                done = terminated or truncated

                ep_cf += float(info["net_cashflow"])
                defaults.append(int(info["defaulted"]))
                approvals.append(int(info["approved"]))
                shields.append(int(info["shield_triggered"]))

                group = str(info["protected_group"])
                approvals_by_group.setdefault(group, []).append(int(info["approved"]))
                if int(info["approved"]) == 1:
                    aprs_by_group.setdefault(group, []).append(float(info["apr"]))

            ep_cashflows.append(ep_cf)
    finally:
        env.close()

    cf_arr = np.array(ep_cashflows, dtype=np.float64)
    return {
        "regime": regime,
        "episodes": episodes,
        "mean_cashflow": float(cf_arr.mean()),
        "cvar_95": compute_cvar_95(cf_arr),
        "default_rate": float(np.mean(defaults)) if defaults else 0.0,
        "approval_rate": float(np.mean(approvals)) if approvals else 0.0,
        "dir_ratio": compute_dir(approvals_by_group),
        "apr_spread": compute_apr_spread(aprs_by_group),
        "shield_rate": float(np.mean(shields)) if shields else 0.0,
    }


def load_model(algo: str, path: Path):
    if algo == "ppo":
        return PPO.load(path, device="cpu")
    if algo == "dqn":
        return DQN.load(path, device="cpu")
    raise ValueError(f"Unsupported algo: {algo}")


def main(episodes: int = 200) -> None:
    rows: list[dict[str, Any]] = []
    default_weights = WEIGHT_PROFILES["balanced"]

    baselines = {
        "always_reject": lambda obs, env: 0,
        "rule_based": lambda obs, env: 2 if (obs[1] >= 0.85 and obs[3] < 0.35) else 0,
        "random": lambda obs, env: int(env.action_space.sample()),
    }

    for name, fn in baselines.items():
        for regime, shock_cfg in SHOCK_REGIMES.items():
            metrics = rollout_policy(
                policy_fn=fn,
                regime=regime,
                shock_cfg=shock_cfg,
                reward_weights=default_weights,
                episodes=episodes,
                seed=42,
            )
            rows.append(
                {
                    "agent": name,
                    "algo": "baseline",
                    "profile": "balanced",
                    "tag": "none",
                    "seed": 42,
                    **metrics,
                }
            )

    models_dir = Path("reports/models")
    if models_dir.exists():
        for zip_path in sorted(models_dir.glob("*.zip")):
            match = MODEL_PATTERN.match(zip_path.name)
            if not match:
                continue
            meta = match.groupdict()
            algo = meta["algo"]
            profile = meta["profile"]
            tag = meta["tag"]
            seed = int(meta["seed"])
            weights = WEIGHT_PROFILES.get(profile, default_weights)

            model = load_model(algo, zip_path)
            agent_id = zip_path.stem

            for regime, shock_cfg in SHOCK_REGIMES.items():
                metrics = rollout_policy(
                    policy_fn=lambda obs, env, m=model: int(m.predict(obs, deterministic=True)[0]),
                    regime=regime,
                    shock_cfg=shock_cfg,
                    reward_weights=weights,
                    episodes=episodes,
                    seed=1000 + seed,
                )
                rows.append(
                    {
                        "agent": agent_id,
                        "algo": algo,
                        "profile": profile,
                        "tag": tag,
                        "seed": seed,
                        **metrics,
                    }
                )

    out_path = Path("reports/eval_summary.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "agent",
        "algo",
        "profile",
        "tag",
        "seed",
        "regime",
        "episodes",
        "mean_cashflow",
        "cvar_95",
        "default_rate",
        "approval_rate",
        "dir_ratio",
        "apr_spread",
        "shield_rate",
    ]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} evaluation rows to {out_path}")


if __name__ == "__main__":
    main()