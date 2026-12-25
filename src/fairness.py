from __future__ import annotations

from collections import defaultdict, deque
from typing import Any

import gymnasium as gym
import numpy as np


class FairnessPenaltyWrapper(gym.Wrapper):
    """Rolling-window Lagrangian fairness wrapper using info['protected_group'] and info['approved']."""

    def __init__(
        self,
        env: gym.Env,
        window_size: int = 200,
        target_dir: float = 0.80,
        penalty_weight: float = 1.0,
        dual_lr: float = 0.05,
        max_lambda: float = 5.0,
    ) -> None:
        super().__init__(env)
        self.window_size = window_size
        self.target_dir = target_dir
        self.penalty_weight = penalty_weight
        self.dual_lr = dual_lr
        self.max_lambda = max_lambda

        self.lambda_dual: float = 0.0
        self._history: dict[str, deque[int]] = defaultdict(lambda: deque(maxlen=self.window_size))
        self._episode_violations: list[float] = []

    def reset(
        self,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if self._episode_violations:
            mean_violation = float(np.mean(self._episode_violations))
            self.lambda_dual = float(
                np.clip(self.lambda_dual + self.dual_lr * mean_violation, 0.0, self.max_lambda)
            )
            self._episode_violations.clear()
        return self.env.reset(seed=seed, options=options)

    def current_dir(self) -> float:
        rates = [float(np.mean(buf)) for buf in self._history.values() if len(buf) > 0]
        if len(rates) < 2:
            return 1.0
        max_rate = max(rates)
        if max_rate <= 1e-9:
            return 1.0
        return float(min(rates) / max_rate)

    def step(self, action: Any) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(action)

        group = info.get("protected_group")
        approved = info.get("approved")
        if group is not None and approved is not None:
            self._history[str(group)].append(int(approved))

        dir_ratio = self.current_dir()
        violation = max(0.0, self.target_dir - dir_ratio)
        self._episode_violations.append(violation)

        fairness_penalty = self.penalty_weight * (1.0 + self.lambda_dual) * violation
        shaped_reward = float(reward) - fairness_penalty

        info = dict(info)
        info["dir_ratio"] = dir_ratio
        info["fairness_violation"] = violation
        info["fairness_penalty"] = fairness_penalty
        info["lambda_dual"] = self.lambda_dual
        return obs, shaped_reward, terminated, truncated, info