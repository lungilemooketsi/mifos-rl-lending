from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class LoanOffer:
    principal: float
    apr: float
    tenor_months: int


class BaseCalibrator:
    initial_liquidity: float = 50_000.0
    initial_par: float = 0.05

    def sample_client(self, rng: np.random.Generator) -> tuple[dict[str, float], str]:
        raise NotImplementedError

    def decode_offer(self, action: int) -> LoanOffer | None:
        raise NotImplementedError

    def compute_dsti(self, client: dict[str, float], offer: LoanOffer) -> float:
        raise NotImplementedError

    def simulate_repayment(
        self,
        client: dict[str, float],
        offer: LoanOffer,
        dsti: float,
        macro_stress: float,
        rate_shock: float,
        rng: np.random.Generator,
    ) -> tuple[float, bool]:
        raise NotImplementedError


class SyntheticCalibrator(BaseCalibrator):
    """Stand-in Mifos X calibrator until real Fineract exports are wired in."""

    OFFER_CATALOG: dict[int, LoanOffer] = {
        1: LoanOffer(principal=1_500.0, apr=0.18, tenor_months=6),
        2: LoanOffer(principal=3_000.0, apr=0.22, tenor_months=6),
        3: LoanOffer(principal=3_000.0, apr=0.32, tenor_months=12),
        4: LoanOffer(principal=5_000.0, apr=0.24, tenor_months=12),
        5: LoanOffer(principal=5_000.0, apr=0.38, tenor_months=12),
        6: LoanOffer(principal=8_000.0, apr=0.45, tenor_months=18),
    }

    def __init__(self, groups: tuple[str, ...] = ("group_a", "group_b")) -> None:
        self.groups = groups

    def sample_client(self, rng: np.random.Generator) -> tuple[dict[str, float], str]:
        group = str(rng.choice(self.groups))
        income_monthly = float(np.clip(rng.lognormal(mean=8.5, sigma=0.55), 2_000.0, 30_000.0))
        income_norm = float(np.clip((np.log(income_monthly) - 8.5) / 0.55, -3.0, 3.0))
        hist_repay = float(np.clip(rng.beta(7.5, 2.0), 0.0, 1.0))
        cycle_norm = float(np.clip(rng.integers(0, 6) / 5.0, 0.0, 1.0))
        base_dsti = float(np.clip(rng.uniform(0.05, 0.35), 0.0, 1.0))

        client = {
            "income_monthly": income_monthly,
            "income_norm": income_norm,
            "hist_repay": hist_repay,
            "cycle_norm": cycle_norm,
            "base_dsti": base_dsti,
        }
        return client, group

    def decode_offer(self, action: int) -> LoanOffer | None:
        if action == 0:
            return None
        return self.OFFER_CATALOG.get(int(action))

    def compute_dsti(self, client: dict[str, float], offer: LoanOffer) -> float:
        monthly_installment = (offer.principal * (1.0 + offer.apr)) / max(offer.tenor_months, 1)
        installment_share = monthly_installment / max(client["income_monthly"], 1.0)
        return float(np.clip(client["base_dsti"] + installment_share, 0.0, 2.0))

    def simulate_repayment(
        self,
        client: dict[str, float],
        offer: LoanOffer,
        dsti: float,
        macro_stress: float,
        rate_shock: float,
        rng: np.random.Generator,
    ) -> tuple[float, bool]:
        effective_apr = offer.apr + rate_shock
        logit = (
            -2.4
            + 2.2 * max(dsti - 0.35, 0.0)
            + 1.6 * max(effective_apr - 0.25, 0.0)
            - 2.0 * client["hist_repay"]
            + 0.75 * max(macro_stress, 0.0)
        )
        default_prob = float(1.0 / (1.0 + np.exp(-logit)))
        defaulted = bool(rng.random() < default_prob)

        if defaulted:
            repayment_ratio = float(np.clip(rng.beta(2.0, 5.0), 0.0, 0.75))
        else:
            repayment_ratio = float(np.clip(rng.beta(9.0, 1.2), 0.5, 1.0))

        return repayment_ratio, defaulted