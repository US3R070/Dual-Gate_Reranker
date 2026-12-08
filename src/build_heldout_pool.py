"""v5: a second held-out top-100 pool built for statistical power on soft > hard.

    .venv\\Scripts\\python.exe src\\build_heldout_pool.py   # writes data/processed/heldout_top100.parquet
    .venv\\Scripts\\python.exe src\\conflict_labels.py      # labels it (and re-labels the other splits)
    .venv\\Scripts\\python.exe src\\variant_augment.py      # re-appends the train variant rows

The original test pool has only 243 queries with both an N_soft and an N_hard. This pool takes every STaRK val or
test query that no earlier file used (not in train_pairs, val_top100 or test_top100; these queries were never
trained on or used for model selection) and keeps those with at least one N_soft and one N_hard. It asks for up
to 4 N_soft per query (the original pools: 2) so each query contributes more soft-hard pairs, and also builds
N_soft from a gender anchor when the query has no team/model/brand anchor for it. Same trap synthesis
and pool construction as prepare_data.build_pairs (top-30 TF-IDF + same-category random products, 100 per query).
"""
import os

import numpy as np
import pandas as pd

import prepare_data
from prepare_data import PROCESSED, Catalog, build_rows, load_qa, materialize, plan_query, soft_negatives

OUTPUT = os.path.join(PROCESSED, "heldout_top100.parquet")
EARLIER_FILES = ["train_pairs.parquet", "val_top100.parquet", "test_top100.parquet"]
N_SOFT, POOL_SIZE, SEED = 4, 100, 1
# brand soft>hard is at ceiling (~0.95 for every v4 model), so queries whose only soft-capable anchor is a gender
# term also get N_soft: same gender term, different leaf category ("women's wallet" for a women's jacket query)
EXTRA_SOFT_KINDS = ("gender",)


def unused_query_ids(split):
    used = set()
    for name in EARLIER_FILES:
        used |= set(pd.read_parquet(os.path.join(PROCESSED, name), columns=["qid"]).qid)
    return [q for q in split["val"] + split["test"] if q not in used]


def plans_with_soft_and_hard(ids, qa, cat, rng):
    plans = []
    for i, qid in enumerate(ids):
        plan = plan_query(qid, qa.loc[qid, "query"], qa.loc[qid, "answer_ids"], cat, rng, n_soft=N_SOFT)
        if plan and plan["hard"] and not plan["soft"]:
            plan["soft"] = soft_negatives(plan, cat, N_SOFT, kinds=EXTRA_SOFT_KINDS)
        if plan and plan["hard"] and plan["soft"]:
            plans.append(plan)
        if (i + 1) % 500 == 0:
            print(f"planned {i + 1}/{len(ids)}, kept {len(plans)}", flush=True)
    return plans


def check_pool(pool, used_ids):
    sizes, positives = pool.groupby("qid").size(), pool.groupby("qid").label.sum()
    if not (sizes == POOL_SIZE).all() or not (positives == 1).all():
        raise ValueError(f"pool integrity: sizes {sizes.min()}-{sizes.max()}, positives {positives.min()}-{positives.max()}")
    if set(pool.qid) & used_ids:
        raise ValueError("held-out pool shares queries with an earlier file")


def main():
    rng = np.random.default_rng(SEED)
    qa, split = load_qa()
    ids = unused_query_ids(split)
    print(f"{len(ids)} unused STaRK val/test queries", flush=True)
    cat = Catalog()
    plans = plans_with_soft_and_hard(ids, qa, cat, rng)
    rows = [(plan, build_rows(plan, cat, rng, n_tfidf=30, n_rand=0, pool_size=POOL_SIZE)) for plan in plans]
    pool = materialize(rows, cat)
    check_pool(pool, set(qa.index) - set(ids))
    pool.to_parquet(OUTPUT, index=False)
    soft, hard = pool[pool.tier == "soft"], pool[pool.tier == "hard"]
    print(f"heldout_top100: {pool.qid.nunique()} queries, {len(pool)} rows | N_soft {len(soft)} "
          f"{soft.attr_type.value_counts().to_dict()} | N_hard {len(hard)} {hard.attr_type.value_counts().to_dict()} "
          f"| sources {hard.source.value_counts().to_dict()}")


if __name__ == "__main__":
    prepare_data.PARTIAL = False
    main()
