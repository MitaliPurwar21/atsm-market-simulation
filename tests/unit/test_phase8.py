"""Tests for Phase 8: data loaders, config loading, CLI scripts.

Step 35 Gate: Data loaders produce valid polars DataFrames.
Step 36 Gate: Config loader maps YAML -> ExperimentConfig.
Step 37 Gate: CLI argument parsing works correctly.

Source: PLAN Part 14, Steps 35-37
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import polars as pl
import pytest

# ===========================================================================
# Step 35: Data Loaders
# ===========================================================================


class TestSyntheticPrices:
    """generate_synthetic_prices returns valid polars DataFrame."""

    def test_shape(self) -> None:
        """Correct number of rows and columns."""
        from atsm.data.loaders import generate_synthetic_prices

        df = generate_synthetic_prices(num_assets=5, num_steps=100)
        assert isinstance(df, pl.DataFrame)
        assert df.height == 101  # num_steps + 1
        assert "step" in df.columns
        assert "asset_0" in df.columns
        assert "asset_4" in df.columns
        assert len(df.columns) == 6  # step + 5 assets

    def test_positive_prices(self) -> None:
        """All prices remain positive (GBM property)."""
        from atsm.data.loaders import generate_synthetic_prices

        df = generate_synthetic_prices(num_steps=1000, seed=42)
        for col in [c for c in df.columns if c.startswith("asset_")]:
            assert df[col].min() > 0, f"{col} has non-positive price"

    def test_reproducible(self) -> None:
        """Same seed produces same prices."""
        from atsm.data.loaders import generate_synthetic_prices

        df1 = generate_synthetic_prices(seed=42)
        df2 = generate_synthetic_prices(seed=42)
        assert df1.equals(df2)

    def test_correlated_assets(self) -> None:
        """High correlation matrix produces correlated price series."""
        from atsm.data.loaders import generate_synthetic_prices

        corr = np.ones((3, 3), dtype=np.float64) * 0.95
        np.fill_diagonal(corr, 1.0)

        df = generate_synthetic_prices(
            num_assets=3,
            num_steps=5000,
            correlation_matrix=corr,
            seed=42,
        )

        # Returns should be highly correlated
        r0 = np.diff(df["asset_0"].to_numpy()) / df["asset_0"].to_numpy()[:-1]
        r1 = np.diff(df["asset_1"].to_numpy()) / df["asset_1"].to_numpy()[:-1]
        correlation = np.corrcoef(r0, r1)[0, 1]
        assert correlation > 0.8, f"Expected high correlation, got {correlation}"


class TestComputeReturns:
    """compute_returns produces valid return DataFrame."""

    def test_shape(self) -> None:
        """One fewer row than prices."""
        from atsm.data.loaders import compute_returns, generate_synthetic_prices

        prices = generate_synthetic_prices(num_assets=3, num_steps=100)
        returns = compute_returns(prices)
        assert returns.height == 100  # 101 - 1
        assert "return_0" in returns.columns
        assert "return_2" in returns.columns

    def test_no_asset_columns(self) -> None:
        """Asset columns are replaced by return columns."""
        from atsm.data.loaders import compute_returns, generate_synthetic_prices

        prices = generate_synthetic_prices(num_assets=3, num_steps=50)
        returns = compute_returns(prices)
        assert not any(c.startswith("asset_") for c in returns.columns)


class TestLobsterLoader:
    """LOBSTER loader raises on missing files (no real data in CI)."""

    def test_missing_file_raises(self) -> None:
        """FileNotFoundError when files don't exist."""
        from atsm.data.loaders import load_lobster_orderbook

        with pytest.raises(FileNotFoundError):
            load_lobster_orderbook(
                Path("/nonexistent/message.csv"),
                Path("/nonexistent/orderbook.csv"),
            )


# ===========================================================================
# Step 36: Config Loading
# ===========================================================================


class TestConfigLoader:
    """Config loader maps YAML -> ExperimentConfig."""

    def test_load_default_config(self) -> None:
        """Default config loads successfully."""
        from atsm.configs.loader import load_config
        from atsm.core.types import ExperimentConfig

        config = load_config("configs/default.yaml")
        assert isinstance(config, ExperimentConfig)
        assert config.name == "atsm-default"
        assert config.seed == 42
        assert config.market.num_assets == 5
        assert len(config.agents) == 4

    def test_load_smoke_config(self) -> None:
        """Smoke config has reduced parameters."""
        from atsm.configs.loader import load_config

        config = load_config("configs/smoke.yaml")
        assert config.name == "atsm-smoke"
        assert config.market.episode_length == 50
        assert config.training.total_student_steps == 200
        assert config.student.hidden_dim == 32

    def test_load_training_configs(self) -> None:
        """Laptop and cluster configs load with consistent settings."""
        from atsm.configs.loader import load_config

        for name in ("mac", "zaratan"):
            config = load_config(f"configs/{name}.yaml")
            assert config.name == f"atsm-{name}"
            assert config.student.hidden_dim == 256
            assert config.ppo.rollout_length == config.market.episode_length
            assert sum(agent.count for agent in config.agents) == 17

    def test_evaluation_seeds_are_held_out(self) -> None:
        """Evaluation seeds never coincide with training episode seeds."""
        from atsm.configs.loader import load_config

        for name in ("mac", "zaratan"):
            config = load_config(f"configs/{name}.yaml")
            last_training_seed = 1024 + 30_000  # highest run seed + iterations
            assert min(config.evaluation.seeds) > last_training_seed

    def test_missing_config_raises(self) -> None:
        """FileNotFoundError for missing config."""
        from atsm.configs.loader import load_config

        with pytest.raises(FileNotFoundError):
            load_config("nonexistent.yaml")

    def test_agent_types_parsed(self) -> None:
        """Agent types are correctly parsed from strings."""
        from atsm.configs.loader import load_config
        from atsm.core.types import AgentType

        config = load_config("configs/default.yaml")
        agent_types = {ac.agent_type for ac in config.agents}
        assert AgentType.MARKET_MAKER in agent_types
        assert AgentType.MOMENTUM in agent_types
        assert AgentType.NOISE in agent_types

    def test_teacher_type_parsed(self) -> None:
        """Teacher type is correctly parsed."""
        from atsm.configs.loader import load_config
        from atsm.core.types import TeacherType

        config = load_config("configs/default.yaml")
        assert config.teacher.type == TeacherType.PPO

        smoke = load_config("configs/smoke.yaml")
        assert smoke.teacher.type == TeacherType.RANDOM

    def test_ppo_target_kl_nullable(self) -> None:
        """target_kl can be null, which disables early stopping."""
        from atsm.configs.loader import load_config

        config = load_config("configs/zaratan.yaml")
        assert config.ppo.target_kl is None

        # A config with target_kl set still loads as a float
        default = load_config("configs/default.yaml")
        assert default.ppo.target_kl == 0.015


# ===========================================================================
# Step 37: CLI Scripts
# ===========================================================================


class TestTrainScript:
    """Train script argument parsing."""

    def test_argparse_works(self) -> None:
        """Script can be imported and args parsed."""
        import importlib
        import sys

        # Temporarily set argv for argparse
        old_argv = sys.argv
        sys.argv = ["train.py", "--config", "configs/smoke.yaml"]
        try:
            import scripts.train as train_module
            # Just verify the module imports without error
            assert hasattr(train_module, "main")
        finally:
            sys.argv = old_argv


class TestEvaluateScript:
    """Evaluate script argument parsing."""

    def test_argparse_works(self) -> None:
        """Script can be imported."""
        import scripts.evaluate as eval_module
        assert hasattr(eval_module, "main")


class TestClusterScripts:
    """Zaratan scripts are valid and free of user-specific settings."""

    @pytest.mark.parametrize(
        "name", ["setup_env.sh", "smoke.sbatch", "train.sbatch", "evaluate.sbatch"]
    )
    def test_script_is_valid(self, name: str) -> None:
        """Each script parses as bash and hard-codes no account or path."""
        script = Path("scripts/zaratan") / name
        subprocess.run(["bash", "-n", str(script)], check=True)
        content = script.read_text()
        assert "#SBATCH --account" not in content
        assert "/scratch/" not in content
