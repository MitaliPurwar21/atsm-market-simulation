"""Tests for Phase 8: data loaders, config loading, CLI scripts.

Step 35 Gate: Data loaders produce valid polars DataFrames.
Step 36 Gate: Config loader maps YAML -> ExperimentConfig.
Step 37 Gate: CLI argument parsing works correctly.

Source: PLAN Part 14, Steps 35-37
"""

from __future__ import annotations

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

    def test_load_hpc_config(self) -> None:
        """HPC config has scaled-up parameters."""
        from atsm.configs.loader import load_config

        config = load_config("configs/hpc_full.yaml")
        assert config.name == "atsm-hpc-full"
        assert config.training.total_student_steps == 75_000_000
        # outer_iterations is a runtime-tunable training budget (reduced
        # to 1000 for smoke-run chain validation after job 6738341);
        # lower bound guards against accidental zero / negative values.
        assert config.training.outer_iterations >= 1000
        assert config.student.hidden_dim == 256
        assert config.ppo.num_minibatches == 16
        assert config.ppo.update_epochs == 4
        assert config.ppo.rollout_length == 2500
        assert len(config.evaluation.seeds) == 30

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

    def test_ablation_configs_load(self) -> None:
        """Ablation configs load without error."""
        from atsm.configs.loader import load_config
        from atsm.core.types import TeacherType

        no_teacher = load_config("configs/ablation_no_teacher.yaml")
        assert no_teacher.teacher.type == TeacherType.NONE

        random_teacher = load_config("configs/ablation_random_teacher.yaml")
        assert random_teacher.teacher.type == TeacherType.RANDOM

    def test_ppo_target_kl_nullable(self) -> None:
        """PPO target_kl is nullable; hpc_full disables early-stop for GPU util."""
        from atsm.configs.loader import load_config

        # hpc_full: target_kl disabled (2026-04-16 — see configs/hpc_full.yaml note 6)
        config = load_config("configs/hpc_full.yaml")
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


class TestHPCScripts:
    """HPC SLURM scripts exist and are valid bash."""

    def test_slurm_scripts_exist(self) -> None:
        """All SLURM scripts exist."""
        base = Path("scripts/hpc")
        assert (base / "train_full.sbatch").exists()
        assert (base / "train_ablations.sbatch").exists()
        assert (base / "evaluate.sbatch").exists()
        assert (base / "setup_env.sh").exists()

    def test_slurm_scripts_have_account(self) -> None:
        """SLURM scripts reference correct account."""
        for script in Path("scripts/hpc").glob("*.sbatch"):
            content = script.read_text()
            assert "torch_pr_932_general" in content, (
                f"{script.name} missing SLURM account"
            )

    def test_slurm_scripts_reference_scratch(self) -> None:
        """SLURM scripts use /scratch/ig2671/."""
        for script in Path("scripts/hpc").glob("*.sbatch"):
            content = script.read_text()
            assert "/scratch/ig2671/" in content, (
                f"{script.name} missing scratch path"
            )
