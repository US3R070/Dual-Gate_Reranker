"""The four trained systems of the final comparison (EXPERIMENT_LOG.md, v5). Every pair differs in one factor.

    Dveto  single score head, veto order only                       (plain "encoder + one scorer")
    D5     single score head + a whitened conflict probe that never scores (same labels and data as F5)
    F5     two heads, AND fusion  log s(rel) + log s(gate)          (proposed model)
    G5     two heads, SUM fusion  log s(rel + gate)                 (fusion control, else identical to F5)

Dveto reads neither gate labels nor variant rows; its checkpoints come from the v4 round.
"""
from dataclasses import dataclass, field

from losses import MarginSettings
from models import LearningRates


@dataclass(frozen=True)
class ExperimentConfig:
    code: str
    architecture: str  # key of models.ARCHITECTURES
    training_data: str  # key of ranking_data.TRAINING_TIERS
    objective: str  # key of losses.OBJECTIVES


@dataclass(frozen=True)
class TrainingSettings:
    """Shared by every run so that only the ExperimentConfig differs between experiments."""
    epochs: int = 3
    queries_per_batch: int = 16
    learning_rates: LearningRates = field(default_factory=LearningRates)
    warmup_fraction: float = 0.1
    max_grad_norm: float = 1.0
    seed: int = 0
    query_limit: int = 0  # > 0 trains on the first N queries only (quick checks)
    whitener_fit_queries: int = 256  # queries whose CLS states fit the gate whitening
    gate_warmup_steps: int = 600  # LP-FT: gate-only steps before epoch 1
    dropout: float = 0.0  # whitening amplifies dropout noise ~17x over the CLS signal
    margins: MarginSettings = field(default_factory=MarginSettings)


EXPERIMENTS = {config.code: config for config in [
    ExperimentConfig("Dveto", "single", "counterfactual", "veto"),
    ExperimentConfig("D5", "single+probe", "counterfactual+variants", "veto+gate"),
    ExperimentConfig("F5", "dual-product", "counterfactual+variants", "owned"),
    ExperimentConfig("G5", "dual-sum", "counterfactual+variants", "owned-sum"),
]}

DEFAULT_GRID = ["F5", "G5", "D5", "Dveto"]
