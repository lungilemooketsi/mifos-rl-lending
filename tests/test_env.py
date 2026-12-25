from stable_baselines3.common.env_checker import check_env

from src.calibrate import SyntheticCalibrator
from src.env import MifosLoanEnv


def test_gymnasium_api_compliance() -> None:
    env = MifosLoanEnv(calibrator=SyntheticCalibrator(), seed=123)
    check_env(env, warn=True)


def test_safety_shield_blocks_high_apr() -> None:
    env = MifosLoanEnv(
        calibrator=SyntheticCalibrator(),
        shield_cfg={"max_dsti": 0.99, "min_liquidity_ratio": 0.0, "apr_cap": 0.20},
        seed=123,
    )
    obs, info = env.reset(seed=123)
    assert obs.shape == (7,)
    assert "protected_group" in info

    # Action 6 has apr=0.45 in SyntheticCalibrator, so the shield should reject it.
    _, _, _, _, step_info = env.step(6)
    assert step_info["shield_triggered"] == 1
    assert step_info["approved"] == 0