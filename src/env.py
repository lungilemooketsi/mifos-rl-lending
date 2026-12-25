from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from src.calibrate import BaseCalibrator, SyntheticCalibrator


class MifosLoanEnv(gym.Env):
    """Gymnasium environment for dynamic micro-loan pricing calibrated on Mifos X."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        calibrator: BaseCalibrator | None = None,
        shock_cfg: dict[str, float] | None = None,
        shield_cfg: dict[str, float] | None = None,
        reward_weights: dict[str, float] | None = None,
        max_steps: int = 24,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.calibrator = calibrator or SyntheticCalibrator()
        self.shock_cfg = shock_cfg or {"rate_shock": 0.0, "income_shock": 0.0}
        self.shield_cfg = shield_cfg or {
            "max_dsti": 0.45,
            "min_liquidity_ratio": 0.15,
            "apr_cap": 0.36,
        }
        self.reward_weights = reward_weights or {
            "profit": 1.0,
            "inclusion": 0.35,
            "default_pen": 1.5,
        }
        self.max_steps = max_steps
        self.rng = np.random.default_rng(seed)

        # Protected attributes stay out of obs to avoid direct encoding; audited via info.
        self.observation_space = spaces.Box(
            low=-5.0,
            high=5.0,
            shape=(7,),
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(7)

        self.client: dict[str, float] = {}
        self.protected_group: str = ""
        self.liquidity: float = self.calibrator.initial_liquidity
        self.par_ratio: float = self.calibrator.initial_par
        self.macro_stress: float = 0.0
        self.step_idx: int = 0

    def reset(
        self,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.client, self.protected_group = self.calibrator.sample_client(self.rng)
        liq_scale = float(options.get("liquidity_scale", 1.0)) if options else 1.0
        self.liquidity = self.calibrator.initial_liquidity * liq_scale
        self.par_ratio = self.calibrator.initial_par
        self.macro_stress = float(np.clip(self.shock_cfg.get("income_shock", 0.0), -1.0, 3.0))
        self.step_idx = 0

        info = {"protected_group": self.protected_group, "shield_triggered": 0}
        return self._get_obs(), info

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        safe_action, shielded = self._apply_safety_shield(int(action))
        offer = self.calibrator.decode_offer(safe_action)

        if offer is None:
            approved = False
            defaulted = False
            apr = 0.0
            dsti = self.client["base_dsti"]
            interest_income = 0.0
            principal_loss = 0.0
        else:
            approved = True
            apr = offer.apr
            dsti = self.calibrator.compute_dsti(self.client, offer)
            repayment_ratio, defaulted = self.calibrator.simulate_repayment(
                client=self.client,
                offer=offer,
                dsti=dsti,
                macro_stress=self.macro_stress,
                rate_shock=float(self.shock_cfg.get("rate_shock", 0.0)),
                rng=self.rng,
            )
            interest_income = offer.principal * (apr / 12.0) * repayment_ratio
            principal_loss = offer.principal * (1.0 - repayment_ratio) if defaulted else 0.0

            self.liquidity = max(
                0.0,
                self.liquidity
                - offer.principal
                + offer.principal * repayment_ratio
                - principal_loss * 0.2,
            )

        inclusion_gain = 1.0 if approved else 0.0
        reward = (
            self.reward_weights["profit"] * (interest_income / 1_000.0)
            - self.reward_weights["default_pen"] * (principal_loss / 1_000.0)
            + self.reward_weights["inclusion"] * inclusion_gain
        )

        self.par_ratio = float(np.clip(0.9 * self.par_ratio + 0.1 * float(defaulted), 0.0, 1.0))
        noise = float(self.rng.normal(0.0, 0.05))
        self.macro_stress = float(np.clip(0.85 * self.macro_stress + noise, -1.0, 3.0))
        self.step_idx += 1

        terminated = bool(self.step_idx >= self.max_steps or self.liquidity <= 0.05)
        truncated = False

        info = {
            "protected_group": self.protected_group,
            "approved": int(approved),
            "defaulted": int(defaulted),
            "apr": float(apr),
            "dsti": float(dsti),
            "shield_triggered": int(shielded),
            "net_cashflow": float(interest_income - principal_loss),
        }
        return self._get_obs(), float(reward), terminated, truncated, info

    def _apply_safety_shield(self, action: int) -> tuple[int, bool]:
        if action == 0:
            return 0, False
        offer = self.calibrator.decode_offer(action)
        if offer is None:
            return 0, True

        dsti = self.calibrator.compute_dsti(self.client, offer)
        liq_ratio = self.liquidity / max(self.calibrator.initial_liquidity, 1e-6)
        exceeds_apr = offer.apr > self.shield_cfg["apr_cap"]
        exceeds_dsti = dsti > self.shield_cfg["max_dsti"]
        low_liquidity = liq_ratio < self.shield_cfg["min_liquidity_ratio"]

        if exceeds_apr or exceeds_dsti or low_liquidity:
            return 0, True
        return action, False

    def _get_obs(self) -> np.ndarray:
        liq_ratio = self.liquidity / max(self.calibrator.initial_liquidity, 1e-6)
        obs = np.array(
            [
                self.client["income_norm"],
                self.client["hist_repay"],
                self.client["cycle_norm"],
                self.client["base_dsti"],
                self.par_ratio,
                liq_ratio,
                self.macro_stress,
            ],
            dtype=np.float32,
        )
        return np.clip(obs, -5.0, 5.0)