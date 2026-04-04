# ATSM — Adversarial Teacher-Student Multi-Agent Market Simulation

A research framework for training robust portfolio agents through adversarial curriculum learning in multi-agent market environments.

**Research Question:** Can an adversarial RL teacher that composes heterogeneous agent populations produce a more robust portfolio agent than standard training methods, while simultaneously discovering emergent market phenomena (flash crashes, liquidity crises) as a research byproduct?

**Target Venues:** NeurIPS, ICML, AAMAS, ICAIF

## Three Contributions

1. **Compositional adversarial curricula** — the teacher composes entire populations of interacting agents, creating structurally different challenges (not just scalar parameter tweaks)
2. **Emergent market phenomena as research byproduct** — the system naturally discovers flash crashes, liquidity crises, and manipulation cascades
3. **Robustness through structural adversarial training** — adversarial scenarios involve realistic agent-driven dynamics, so the student's robustness transfers better to real-world conditions

## Architecture

```
Layer 4: TEACHER (outer loop)     — Configures market via 27-dim action space
Layer 3: STUDENT (inner loop)     — Transformer+LSTM portfolio agent
Layer 2: AGENT ZOO                — 6 agent types creating market dynamics
Layer 1: MARKET ENGINE            — 5 correlated order books with GBM prices
```

## Setup

```bash
# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install in development mode
pip install -e ".[dev]"

# Verify installation
python -c "import atsm; print(atsm.__version__)"
```

## Project Structure

| Directory | Purpose |
|-----------|---------|
| `atsm/core/` | Types, interfaces, constants, agent registry |
| `atsm/envs/` | Order book, market environments, teacher meta-env |
| `atsm/agents/zoo/` | Market maker, momentum, mean reversion, manipulator, noise, institutional |
| `atsm/agents/student/` | Asset-Temporal Transformer + LSTM + portfolio constraints |
| `atsm/agents/teacher/` | PPO teacher, Bayesian Optimization teacher, random baseline |
| `atsm/training/` | Custom PPO, SAC, inner/outer loops, imitation, checkpointing |
| `atsm/evaluation/` | Metrics, baselines, stress scenarios, statistical tests |
| `atsm/data/` | LOBSTER, Binance, calibrated synthetic data loaders |
| `atsm/viz/` | Paper figures: UMAP, learning curves, attention maps, radar charts |
| `atsm/configs/` | YAML experiment configs, ablations, stress scenarios |
| `scripts/` | Training and evaluation entry points |
| `tests/` | Unit, integration, smoke, and statistical tests |
| `paper/` | LaTeX source for publication |

## Running Experiments

```bash
# Train zoo agents sequentially
python scripts/train_zoo.py --config atsm/configs/default.yaml

# Pre-train student via imitation learning
python scripts/pretrain_student.py --config atsm/configs/default.yaml

# Train student without teacher (baseline)
python scripts/train_student.py --config atsm/configs/default.yaml

# Full teacher-student co-training
python scripts/train_teacher_student.py --config atsm/configs/default.yaml

# Run evaluation suite
python scripts/run_evaluation.py --config atsm/configs/default.yaml
```

## Development

```bash
# Format code
black .

# Lint
ruff check .

# Type check
mypy atsm/

# Run tests
pytest tests/unit/ -m unit
pytest tests/ -m "not statistical"
```

## Tech Stack

- **Python 3.11+**, **PyTorch**, **Gymnasium**, **W&B**
- **Custom PPO** (Dirichlet policy, LSTM state management, teacher integration)
- **BoTorch** for Bayesian Optimization teacher
- **Polars** for data processing, **Pandas** at viz boundaries only
