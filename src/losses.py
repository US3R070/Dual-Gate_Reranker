"""Training objectives of the four systems (experiments.py).

A batch holds several queries; each candidate carries its query index and tier. Ranking terms only compare
candidates of the same query. All objectives return {term_name: scalar tensor}; the training loss is the sum.
"""
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from models import fuse_by_logit_sum, fuse_by_product

# VARIANT (v5, variant_augment.py): counterfactual P+ copies that only the gate BCE sees; no order rule uses them.
POS, SOFT, HARD, RAND, VARIANT = 0, 1, 2, 3, 4
TIER_CODES = {"pos": POS, "soft": SOFT, "hard": HARD, "tfidf": RAND, "rand": RAND, "variant": VARIANT}


@dataclass
class CandidateGroups:
    """Per-candidate tier code, index of its query and gate label (1 no conflict, 0 conflict, -1 unknown)."""
    tiers: torch.Tensor
    query_index: torch.Tensor
    gate_labels: torch.Tensor

    def to(self, device):
        return CandidateGroups(self.tiers.to(device), self.query_index.to(device), self.gate_labels.to(device))


@dataclass(frozen=True)
class OrderRule:
    """Every `higher`-tier candidate must beat every `lower`-tier candidate of the same query by `margin`."""
    higher: int
    lower: int
    margin: float


@dataclass(frozen=True)
class MarginSettings:
    """Margins in log-score units (veto order) and logit units (relevance head); Δ_hard > Δ_soft is required."""
    soft: float = 0.5
    hard: float = 1.0
    auxiliary: float = 1.0
    gate_weight: float = 1.0

    def __post_init__(self):
        if self.hard <= self.soft:
            raise ValueError(f"asymmetric loss needs hard margin > soft margin, got {self.hard} <= {self.soft}")


def pairwise_hinge(values, groups, rule):
    """Mean of relu(margin - (higher - lower)) over all rule pairs within a query; 0 if no such pair."""
    same_query = groups.query_index[:, None] == groups.query_index[None, :]
    pairs = same_query & (groups.tiers[:, None] == rule.higher) & (groups.tiers[None, :] == rule.lower)
    if not pairs.any():
        return values.new_zeros(())
    gaps = values[:, None] - values[None, :]
    return F.relu(rule.margin - gaps[pairs]).mean()


class PairwiseOrderObjective:
    """Hinge terms {name: OrderRule} on one score tensor taken from the model output."""

    def __init__(self, rules, values_of):
        self.rules, self.values_of = rules, values_of

    def __call__(self, output, groups):
        values = self.values_of(output)
        return {name: pairwise_hinge(values, groups, rule) for name, rule in self.rules.items()}


def final_log_score(output):
    return output.log_score


def relevance_logit(output):
    return _head_logit(output, "rel")


def _head_logit(output, head):
    if head not in output.head_logits:
        raise ValueError(f"this objective needs a model with a {head!r} head")
    return output.head_logits[head]


def veto_tiered_objective(margins):
    """Veto order on the final log score (Dveto, D5): a constraint violation is a veto, so N_hard only has to rank below
    P+ and N_soft. N_hard vs random is left free (N_hard may sink to the random level)."""
    return PairwiseOrderObjective({
        "pos>soft": OrderRule(POS, SOFT, margins.soft),
        "soft>hard": OrderRule(SOFT, HARD, margins.hard),
        "pos>hard": OrderRule(POS, HARD, margins.soft + margins.hard),
        "pos>rand": OrderRule(POS, RAND, margins.soft),
        "soft>rand": OrderRule(SOFT, RAND, margins.soft),
    }, final_log_score)


def relevance_head_objective(margins):
    """Relevance head (F5, G5): topical relevance only, blind to the constraint. N_hard is the P+ text with one
    attribute changed, so it is compared with neither P+ nor N_soft; those differences belong to the gate."""
    return PairwiseOrderObjective({
        "rel:pos>soft": OrderRule(POS, SOFT, margins.auxiliary),
        "rel:pos>rand": OrderRule(POS, RAND, margins.auxiliary),
        "rel:hard>rand": OrderRule(HARD, RAND, margins.auxiliary),
        "rel:soft>rand": OrderRule(SOFT, RAND, margins.auxiliary),
    }, relevance_logit)


def gated_score_with_fixed_relevance(fuse):
    """Fused log score whose relevance part is detached: terms on it only train the gate path."""
    return lambda output: fuse(relevance_logit(output).detach(), _head_logit(output, "gate"))


def gate_veto_objective(margins, fuse=fuse_by_product):
    """The constraint part of the veto order (P+ and N_soft above N_hard), owned by the gate. The relevance
    head never receives a gradient that tells N_hard apart from P+ or N_soft. `fuse` must match the model's
    fusion (product for F5, logit sum for G5)."""
    return PairwiseOrderObjective({
        "veto:soft>hard": OrderRule(SOFT, HARD, margins.hard),
        "veto:pos>hard": OrderRule(POS, HARD, margins.soft + margins.hard),
    }, gated_score_with_fixed_relevance(fuse))


def additive_gate_veto_objective(margins):
    return gate_veto_objective(margins, fuse=fuse_by_logit_sum)


class GateConflictObjective:
    """Gate head: class-balanced BCE of the gate logit against the automatic conflict label
    (conflict_labels.py). Unknown labels are ignored. The gate sees every tier, including irrelevant products
    without a conflict (label 1), which a relevance copy cannot fit."""

    def __init__(self, margins):
        self.weight = margins.gate_weight

    def __call__(self, output, groups):
        logits, labels = _head_logit(output, "gate"), groups.gate_labels
        per_class = [F.binary_cross_entropy_with_logits(logits[labels == c], torch.full_like(logits[labels == c], c))
                     for c in (0.0, 1.0) if (labels == c).any()]
        loss = torch.stack(per_class).mean() if per_class else logits.new_zeros(())
        return {"gate:bce": self.weight * loss}


class CombinedObjective:
    """Merges the terms of several objectives."""

    def __init__(self, parts):
        self.parts = parts

    def __call__(self, output, groups):
        return {name: term for part in self.parts for name, term in part(output, groups).items()}


def _combined(*parts):
    return lambda margins: CombinedObjective([part(margins) for part in parts])


OBJECTIVES = {
    "veto": veto_tiered_objective,
    "veto+gate": _combined(veto_tiered_objective, GateConflictObjective),
    "owned": _combined(relevance_head_objective, GateConflictObjective, gate_veto_objective),
    "owned-sum": _combined(relevance_head_objective, GateConflictObjective, additive_gate_veto_objective),
}


def build_objective(name, margins):
    if name not in OBJECTIVES:
        raise ValueError(f"unknown objective {name!r}; choose from {sorted(OBJECTIVES)}")
    return OBJECTIVES[name](margins)
