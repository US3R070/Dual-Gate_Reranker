"""Held-out evaluation of trained runs: levels (seed mean +- std) and seed-averaged paired differences with a
query-level bootstrap. Run once per pre-registered comparison (EXPERIMENT_LOG.md); nothing here is tuned.

    .venv\\Scripts\\python.exe src\\evaluate_pools.py --pools test_top100 heldout_top100 \\
        --experiments F5 G5 D5 Dveto --pairs F5:D5 F5:G5 D5p:D5 F5:Dveto

Several pools are evaluated as one query set (their query ids are disjoint). --hard-types restricts the N_hard
rows that the constraint metrics count (e.g. the spec types model number gender team; brand pairs sit at ~0.95
soft>hard for every v4 model and cannot separate architectures); every candidate still takes part in ranking. A code ending in "p" is the
product readout log s(rel) + log s(gate) of that run's two heads (e.g. D5p = D5's score head times its probe);
"X@a" re-weights the gate inside the run's own fusion (operating points chosen on val, e.g. G5@0.65).
Scores are cached in results/scores/<pool>_<code>_seed<k>.parquet.
"""
import argparse
import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from experiments import EXPERIMENTS  # noqa: E402
from models import PairScorer, build_model, load_tokenizer  # noqa: E402
from train import CHECKPOINT_DIR, ROOT  # noqa: E402

PROCESSED = ROOT / "data" / "processed"
SCORE_DIR = ROOT / "results" / "scores"
METRICS = ["ndcg@10", "hard_in_top10", "soft>hard"]
BOOTSTRAP_SAMPLES = 2000


def gated_file(pool):
    return PROCESSED / f"{pool}_gated.parquet"


def run_scores(pool, code, seed):
    """Score, rel and gate columns of one run on one pool (cached)."""
    cache = SCORE_DIR / f"{pool}_{code}_seed{seed}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame = pd.read_parquet(gated_file(pool), columns=["qid", "query", "doc"])
    model = build_model(EXPERIMENTS[code].architecture)
    model.load_state_dict(torch.load(CHECKPOINT_DIR / f"{code}_seed{seed}" / "model.pt", map_location="cpu"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    columns = PairScorer(model.to(device), load_tokenizer(), device).score_columns(
        frame["query"].tolist(), frame["doc"].tolist())
    scores = pd.DataFrame(columns)
    SCORE_DIR.mkdir(parents=True, exist_ok=True)
    scores.to_parquet(cache)
    return scores


def log_sigmoid(z):
    return -np.logaddexp(0, -z)


def readout(run, system, code):
    """'X': the run's own score; 'Xp': log s(rel) + log s(gate); 'X@a': the run's fusion with gate weight a
    (product: log s(rel) + a log s(gate); additive: log s(rel + a gate)), a fixed on val beforehand."""
    if system == code:
        return run["score"]
    if system.endswith("p"):
        return log_sigmoid(run["rel"]) + log_sigmoid(run["gate"])
    weight = float(system.split("@")[1])
    if "sum" in EXPERIMENTS[code].architecture:
        return log_sigmoid(run["rel"] + weight * run["gate"])
    return log_sigmoid(run["rel"]) + weight * log_sigmoid(run["gate"])


def system_scores(pools, system, seed):
    """Final scores of a system on the concatenated pools (see readout for the system names)."""
    code = system.split("@")[0]
    if code not in EXPERIMENTS and code.endswith("p"):
        code = code[:-1]
    parts = [readout(run_scores(pool, code, seed), system, code) for pool in pools]
    return pd.concat(parts, ignore_index=True).to_numpy()


def per_query_tables(candidates, scores):
    """{metric: DataFrame indexed by qid with columns sum, count}."""
    frame = candidates.assign(score=scores)
    ranks = frame.groupby("qid")["score"].rank(ascending=False, method="max")
    positive = ranks[frame.tier == "pos"]
    ndcg = pd.DataFrame({"sum": np.where(positive <= 10, 1 / np.log2(positive + 1), 0.0), "count": 1.0},
                        index=frame.loc[positive.index, "qid"].to_numpy())
    is_hard = frame.tier == "counted_hard"
    hard = frame[is_hard].assign(v=(ranks[is_hard] <= 10).astype(float)).groupby("qid").v.agg(["sum", "count"])
    pairs = frame.loc[frame.tier == "soft", ["qid", "score"]].merge(frame.loc[is_hard, ["qid", "score"]], on="qid")
    wins = pairs.assign(v=(pairs.score_x > pairs.score_y).astype(float)).groupby("qid").v.agg(["sum", "count"])
    return {"ndcg@10": ndcg, "hard_in_top10": hard, "soft>hard": wins}


def load_candidates(pools, hard_types):
    """qid and tier of every candidate; N_hard rows outside `hard_types` become 'other_hard' (not counted)."""
    frame = pd.concat([pd.read_parquet(gated_file(p), columns=["qid", "tier", "attr_type"]) for p in pools],
                      ignore_index=True)
    counted = (frame.tier == "hard") & (frame.attr_type.isin(hard_types) if hard_types else True)
    tier = frame.tier.replace({"tfidf": "rand"}).where(frame.tier != "hard", "other_hard").where(~counted, "counted_hard")
    return frame[["qid"]].assign(tier=tier)


def rate(table, query_ids=None):
    selected = table if query_ids is None else table.reindex(query_ids).dropna()
    return selected["sum"].sum() / selected["count"].sum()


def paired_difference(tables, a, b, metric, seeds, rng):
    """Seed-averaged difference a - b and its 95% query-bootstrap interval: (difference, low, high, queries)."""
    query_ids = tables[(seeds[0], a)][metric].index.to_numpy()

    def diff(ids):
        return np.mean([rate(tables[(k, a)][metric], ids) - rate(tables[(k, b)][metric], ids) for k in seeds])
    boots = [diff(rng.choice(query_ids, len(query_ids))) for _ in range(BOOTSTRAP_SAMPLES)]
    low, high = np.percentile(boots, [2.5, 97.5])
    return diff(query_ids), low, high, len(query_ids)


def format_difference(metric, difference):
    value, low, high, queries = difference
    return f"{metric} {value:+.4f} [{low:+.4f}, {high:+.4f}] n={queries}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pools", nargs="+", default=["test_top100", "heldout_top100"])
    parser.add_argument("--experiments", nargs="+", required=True, help="codes; append p for the product readout")
    parser.add_argument("--pairs", nargs="*", default=[], help="A:B comparisons, e.g. F5:G5")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--hard-types", nargs="*", default=[], help="count only these N_hard attr types")
    args = parser.parse_args()
    candidates = load_candidates(args.pools, args.hard_types)
    tables = {(k, s): per_query_tables(candidates, system_scores(args.pools, s, k))
              for k in args.seeds for s in args.experiments}
    print(f"pools {args.pools}: {candidates.qid.nunique()} queries | N_hard types {args.hard_types or 'all'}")
    for system in args.experiments:
        levels = {m: [rate(tables[(k, system)][m]) for k in args.seeds] for m in METRICS}
        print(f"{system:7}", " | ".join(f"{m} {np.mean(v):.4f}+-{np.std(v, ddof=1) if len(v) > 1 else 0:.4f}"
                                       for m, v in levels.items()))
    rng = np.random.default_rng(0)
    for pair in args.pairs:
        a, b = pair.split(":")
        print(f"  {a} - {b}: " + " | ".join(format_difference(m, paired_difference(tables, a, b, m, args.seeds, rng))
                                             for m in METRICS))


if __name__ == "__main__":
    main()
