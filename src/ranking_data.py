"""Loads the processed parquet files: training candidates grouped per query (plus batching) and scoring pools."""
from dataclasses import dataclass

import pandas as pd
import torch

from losses import TIER_CODES, CandidateGroups
from models import encode

TRAINING_TIERS = {
    "counterfactual": {"pos", "soft", "hard", "tfidf", "rand"},
    "counterfactual+variants": {"pos", "soft", "hard", "tfidf", "rand", "variant"},  # variant_augment.py
}


@dataclass
class QueryCandidates:
    query: str
    docs: list
    tiers: list  # tier codes from losses.TIER_CODES
    gate_labels: list  # conflict_labels: 1 no conflict, 0 conflict, -1 unknown


def load_query_candidates(path, training_data):
    """One QueryCandidates per query, keeping only the tiers allowed by the training-data condition."""
    if training_data not in TRAINING_TIERS:
        raise ValueError(f"unknown training data {training_data!r}; choose from {sorted(TRAINING_TIERS)}")
    pairs = pd.read_parquet(path, columns=["qid", "query", "tier", "doc", "gate_label"])
    pairs = pairs[pairs["tier"].isin(TRAINING_TIERS[training_data])]
    return [QueryCandidates(rows["query"].iat[0], rows["doc"].tolist(), rows["tier"].map(TIER_CODES).tolist(),
                            rows["gate_label"].tolist())
            for _, rows in pairs.groupby("qid", sort=True)]


def build_batch(query_lists, tokenizer):
    """Flattens several queries' candidates into one encoding plus the matching CandidateGroups."""
    queries = [item.query for item in query_lists for _ in item.docs]
    docs = [doc for item in query_lists for doc in item.docs]
    tiers = [tier for item in query_lists for tier in item.tiers]
    query_index = [i for i, item in enumerate(query_lists) for _ in item.docs]
    gate_labels = [label for item in query_lists for label in item.gate_labels]
    groups = CandidateGroups(torch.tensor(tiers), torch.tensor(query_index),
                             torch.tensor(gate_labels, dtype=torch.float))
    return encode(tokenizer, queries, docs), groups


def load_scoring_pool(path):
    """A top-100 pool (val or test) with the columns needed to score it and compute ranking metrics."""
    return pd.read_parquet(path, columns=["qid", "query", "tier", "doc", "gate_label"])
