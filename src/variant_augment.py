"""v5 gate-only augmentation of the train split with multi-variant listings.

    .venv\\Scripts\\python.exe src\\conflict_labels.py   # labels first
    .venv\\Scripts\\python.exe src\\variant_augment.py   # then appends variant rows to train_pairs_gated.parquet

Most v4 false vetoes were products that list several models or sizes ("holster for P225/P250/P320"): the gate
learned "a sibling value is present -> conflict" instead of "the queried value is absent". For every train query
with a model or number trap, counterfactual copies of P+ are added:
  * variant match:    the queried value listed with a sibling ("P320/P250", "16 oz / 32 oz") -> gate_label 1
  * variant mismatch: two siblings without the queried value ("P250/P229")               -> gate_label 0
Siblings are the swap_to values of the query's own N_hard rows (a mismatch needs two of them). The rows get tier
"variant": only the gate BCE sees them, never a ranking order. Each label is re-checked with ConflictChecker and
rows where the rule disagrees are dropped. Re-running replaces earlier variant rows.
"""
import re

import numpy as np
import pandas as pd

from conflict_labels import (CONFLICT, NO_CONFLICT, PROCESSED, SPLITS, ConflictChecker, Candidate,
                             collect_team_names, combine, query_anchors)
from prepare_data import NUM_UNIT_RE, _bounded, doc_text

TRAIN_PATH = PROCESSED / "train_pairs_gated.parquet"
VARIANT_TIER = "variant"
LISTED_FIELDS = ("title", "specs", "compatible")


def list_values(text, kind, anchor, values):
    """Replaces every occurrence of the anchor value in `text` by a listing of `values`."""
    if kind == "model":
        return re.sub(_bounded(anchor), "/".join(values), text, flags=re.I)
    target = float(anchor)

    def listing(match):
        if float(match.group(1)) != target:
            return match.group(0)
        span, number = match.group(0), match.group(1)
        return " / ".join(span.replace(number, value, 1) for value in values)
    return NUM_UNIT_RE.sub(listing, text)


def variant_row(positive, kind, anchor, values):
    """A copy of the P+ row whose fields list `values` in place of the anchor; None if the title is unchanged."""
    fields = {name: str(positive[name] or "") for name in LISTED_FIELDS}
    listed = {name: list_values(text, kind, anchor, values) for name, text in fields.items()}
    if listed["title"] == fields["title"]:
        return None
    row = positive.copy()
    for name, text in listed.items():
        row[name] = text
    row["doc"] = doc_text({**listed, "brand": positive["brand"]})
    row["tier"], row["label"], row["source"] = VARIANT_TIER, 0, "variant"
    row["attr_type"], row["swap_from"], row["swap_to"] = kind, anchor, "/".join(values)
    return row


def query_variants(rows, checker, rng):
    """Variant rows of one query whose rule label agrees with the intended label, plus the number dropped."""
    positive = rows[rows.tier == "pos"].iloc[0]
    anchors = query_anchors(rows)
    kept, dropped = [], 0
    for kind in ("model", "number"):
        traps = rows[(rows.tier == "hard") & (rows.attr_type == kind)]
        anchor_values = set(traps.swap_from)
        if len(anchor_values) != 1 or "|" in next(iter(anchor_values), "|"):
            continue
        anchor = anchor_values.pop()
        siblings = [s for s in dict.fromkeys(traps.swap_to) if "|" not in s and s != anchor]
        plans = [(list(rng.permutation([anchor, s])), NO_CONFLICT) for s in siblings[:1]]
        if len(siblings) >= 2:
            plans.append((siblings[:2], CONFLICT))
        for values, intended in plans:
            row = variant_row(positive, kind, anchor, values)
            if row is None:
                continue
            candidate = Candidate.from_row(row["title"], row["brand"], row["specs"], row["compatible"])
            if combine([checker.check(a, candidate) for a in anchors]) == intended:
                kept.append(row.to_frame().T.assign(gate_label=intended))
            else:
                dropped += 1
    return kept, dropped


def add_variants(pairs, checker, seed=0):
    rng = np.random.default_rng(seed)
    base = pairs[pairs.tier != VARIANT_TIER]
    added, dropped = [], 0
    for _, rows in base.groupby("qid", sort=False):
        kept, lost = query_variants(rows, checker, rng)
        added += kept
        dropped += lost
    variants = pd.concat(added, ignore_index=True).astype(base.dtypes.to_dict())
    print(f"variant rows added: {len(variants)} ({variants.qid.nunique()} queries), dropped by the rule check: "
          f"{dropped}\n{variants.groupby(['attr_type', 'gate_label']).size().to_string()}")
    return pd.concat([base, variants], ignore_index=True).sort_values("qid", kind="stable", ignore_index=True)


def main():
    pairs = pd.read_parquet(TRAIN_PATH)
    splits = [pd.read_parquet(PROCESSED / f"{split}.parquet", columns=["attr_type", "swap_from", "swap_to"])
              for split in SPLITS]
    checker = ConflictChecker(collect_team_names(splits))
    add_variants(pairs, checker).to_parquet(TRAIN_PATH)


if __name__ == "__main__":
    main()
