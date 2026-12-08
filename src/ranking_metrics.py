"""Ranking metrics on a scored candidate pool (columns: qid, tier, score). Each query has exactly one P+.
Only the order of scores matters, so log scores work as well as scores.

summarize_heads adds specialisation checks for two-head models (extra columns: rel, gate, gate_label):
do the heads carry different signals, and does the gate behave like a conflict detector?"""
import numpy as np
from sklearn.metrics import roc_auc_score

TIERS = ["pos", "soft", "hard", "rand"]


def positive_ranks(pool):
    """1-based rank of the P+ inside its query pool; ties count against the P+ (pessimistic)."""
    ranks = pool.groupby("qid")["score"].rank(ascending=False, method="max")
    return ranks[pool["tier"] == "pos"]


def ndcg_at(pool, k):
    ranks = positive_ranks(pool)
    return float(np.where(ranks <= k, 1 / np.log2(ranks + 1), 0.0).mean())


def hit_at(pool, k):
    return float((positive_ranks(pool) <= k).mean())


def merged_tiers(pool):
    """TF-IDF distractors count as random."""
    return pool["tier"].replace({"tfidf": "rand"})


def tier_win_rate(pool, higher, lower):
    """Share of same-query (higher, lower) candidate pairs where `higher` scores above `lower`.
    NaN when no such pair exists."""
    tier = merged_tiers(pool)
    above = pool.loc[tier == higher, ["qid", "score"]]
    below = pool.loc[tier == lower, ["qid", "score"]]
    pairs = above.merge(below, on="qid", suffixes=("_higher", "_lower"))
    return float((pairs["score_higher"] > pairs["score_lower"]).mean()) if len(pairs) else float("nan")


def trap_intrusion_at(pool, k):
    """Share of N_hard candidates ranked inside the top k of their query."""
    ranks = pool.groupby("qid")["score"].rank(ascending=False, method="max")
    return float((ranks[pool["tier"] == "hard"] <= k).mean())


def summarize_pool(pool):
    return {
        "ndcg@10": ndcg_at(pool, 10),
        "hit@5": hit_at(pool, 5),
        "win_soft>hard": tier_win_rate(pool, "soft", "hard"),
        "win_pos>hard": tier_win_rate(pool, "pos", "hard"),
        "win_hard>rand": tier_win_rate(pool, "hard", "rand"),
        "hard_in_top10": trap_intrusion_at(pool, 10),
    }


def within_query_correlation(pool):
    """Pearson correlation of rel and gate logits after removing each query's mean, over P+, N_soft, N_hard."""
    traps = pool[pool["tier"].isin(["pos", "soft", "hard"])]
    centered = traps[["rel", "gate"]] - traps.groupby("qid")[["rel", "gate"]].transform("mean")
    return float(np.corrcoef(centered["rel"], centered["gate"])[0, 1])


def gate_open_rates(pool):
    """Share of candidates per tier whose gate is open (sigmoid(z_gate) > 0.5)."""
    open_gate = (pool["gate"] > 0).groupby(merged_tiers(pool)).mean()
    return {f"gate_open_{tier}": float(open_gate.get(tier, np.nan)) for tier in TIERS}


def gate_auc(pool):
    """How well the gate logit separates the automatic labels (no conflict vs conflict)."""
    known = pool[pool["gate_label"] >= 0]
    return float(roc_auc_score(known["gate_label"], known["gate"]))


def twin_gaps(pool):
    """Median logit gap P+ minus its N_hard twin per head. A specialised model has a small rel gap
    (same product text) and a large gate gap (constraint broken)."""
    positive = pool.loc[pool["tier"] == "pos", ["qid", "rel", "gate"]]
    twins = pool.loc[pool["tier"] == "hard", ["qid", "rel", "gate"]].merge(positive, on="qid", suffixes=("", "_pos"))
    return {f"twin_gap_{head}": float((twins[f"{head}_pos"] - twins[head]).median()) for head in ("rel", "gate")}


def win_rates_of(pool, score, prefix):
    """soft>hard and hard>rand when the pool is ranked by another score column."""
    rescored = pool.assign(score=score)
    return {f"{prefix}:soft>hard": tier_win_rate(rescored, "soft", "hard"),
            f"{prefix}:hard>rand": tier_win_rate(rescored, "hard", "rand")}


def summarize_heads(pool):
    sum_fusion = pool.assign(score=pool["rel"] + pool["gate"])
    return {
        "corr_rel_gate": within_query_correlation(pool),
        "gate_auc": gate_auc(pool),
        **gate_open_rates(pool),
        **twin_gaps(pool),
        **win_rates_of(pool, pool["rel"], "rel_only"),
        "sum:ndcg@10": ndcg_at(sum_fusion, 10),
        **win_rates_of(pool, sum_fusion["score"], "sum"),
    }
