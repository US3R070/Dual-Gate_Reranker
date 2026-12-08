"""Automatic labels for the hard-constraint gate: does a candidate contradict an attribute the query names?

    .venv\\Scripts\\python.exe src\\conflict_labels.py   # writes data/processed/<split>_gated.parquet

gate_label: 1 = no conflict, 0 = conflict, -1 = unknown (left out of the gate loss).
The query's anchors are read from its trap rows (attr_type, swap_from). P+ is 1 and N_hard is 0 by construction.
Every other candidate is checked against each anchor: a different value of the same attribute is a conflict;
the same value, or no value of that attribute at all, is not. A product that never mentions a team cannot
contradict "Seattle Seahawks", so an irrelevant product usually gets gate_label 1. These "open gate, low
relevance" rows are what keeps the gate from copying the relevance head.
Checks use the title (team, gender, number), the brand field (brand) or the whole product text (model: title,
specs and compatibility list, where multi-model listings such as "fits P225/P250/P320" live). A model conflict is a
sibling token of the same shape (P320 vs P250, E100 vs E300); a product with other, unrelated model-like tokens is
unknown. Queries without trap rows have unknown labels.
"""
import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from prepare_data import GENERIC_BRANDS, NUM_UNIT_RE, PRO_TEAMS, _UNIT_TO_FAM, contains, model_tokens, nickname

NO_CONFLICT, CONFLICT, UNKNOWN = 1, 0, -1
PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed"
SPLITS = ["train_pairs", "val_top100", "test_top100"] + (
    ["heldout_top100"] if (PROCESSED / "heldout_top100.parquet").exists() else [])  # v5, build_heldout_pool.py

# gender anchors live on one axis (sex or age); a title conflicts when it names the other side of that axis only
GENDER_AXES = {
    "sex": {"male": ["men's", "mens", "men", "boys", "boy's", "male"],
            "female": ["women's", "womens", "women", "ladies", "girls", "girl's", "female"]},
    "age": {"youth": ["youth", "kids", "kid's", "toddler", "junior"], "adult": ["adult"]},
}
# phrases the NCAA-name heuristic of prepare_data mistook for teams; their traps cannot be checked
NOT_TEAMS = {"Grill Cover", "One Size", "Regulation Cornhole Game Bag Set", "Stainless Steel Cabinet",
             "Tervis Tumbler"}
GENDER_SIDE = {term: (axis, side) for axis, sides in GENDER_AXES.items() for side, terms in sides.items()
               for term in terms}


def _alternation(values):
    """One case-insensitive regex matching any of `values` as a whole word, longest first."""
    body = "|".join(re.escape(v) for v in sorted(values, key=len, reverse=True))
    return re.compile(r"(?<![A-Za-z0-9])(" + body + r")(?![A-Za-z0-9])", re.I)


@dataclass(frozen=True)
class Candidate:
    title: str
    brand: str
    text: str  # title, specs and compatibility list

    @classmethod
    def from_row(cls, title, brand, specs, compatible):
        return cls(title, brand or "", " | ".join(str(x) for x in (title, specs, compatible) if x))


@dataclass(frozen=True)
class Anchor:
    kind: str
    value: str
    unit_families: frozenset = field(default_factory=frozenset)


class ConflictChecker:
    """Decides CONFLICT / NO_CONFLICT / UNKNOWN for one anchor against one candidate (title, brand)."""

    def __init__(self, team_names):
        self.team_names = {t.lower(): t for t in team_names}
        self.team_re = _alternation(team_names)
        self.pro_nicknames = {nickname(t) for teams in PRO_TEAMS.values() for t in teams}
        self.nickname_re = re.compile(r"\b(" + "|".join(map(re.escape, self.pro_nicknames)) + r")\b")

    def check(self, anchor, candidate):
        checks = {"team": self._team, "gender": self._gender, "number": self._number, "brand": self._brand,
                  "model": self._model}
        return checks[anchor.kind](anchor, candidate) if anchor.kind in checks else UNKNOWN

    def _team(self, anchor, candidate):
        title = candidate.title
        if anchor.value in NOT_TEAMS:
            return UNKNOWN
        own_nickname = nickname(anchor.value)
        if contains(title, anchor.value) or contains(title, own_nickname, case=True):
            return NO_CONFLICT
        named = {m.lower() for m in self.team_re.findall(title)}
        if any(name not in anchor.value.lower() for name in named):
            return CONFLICT
        if set(self.nickname_re.findall(title)) - {own_nickname}:
            return UNKNOWN
        return NO_CONFLICT

    def _gender(self, anchor, candidate):
        title = candidate.title
        axis, side = GENDER_SIDE[anchor.value.lower()]
        sides_named = {s for s, terms in GENDER_AXES[axis].items() if any(contains(title, t) for t in terms)}
        if side in sides_named or not sides_named:
            return NO_CONFLICT
        return CONFLICT

    def _number(self, anchor, candidate):
        if not anchor.unit_families:
            return UNKNOWN
        same_family = {float(n) for n, unit in NUM_UNIT_RE.findall(candidate.title)
                       if _UNIT_TO_FAM.get(unit.lower()) in anchor.unit_families}
        if not same_family or same_family & numbers_of(anchor.value):
            return NO_CONFLICT
        return CONFLICT

    def _model(self, anchor, candidate):
        """A query may name several models swapped together ('G-10|P228|P229'); any one of them is a match."""
        values = anchor.value.split("|")
        if any(contains(candidate.text, value) for value in values):
            return NO_CONFLICT
        tokens = model_tokens(candidate.text)
        siblings = [model_sibling_pattern(value) for value in values]
        if any(sibling.fullmatch(token) for sibling in siblings for token in tokens):
            return CONFLICT
        return UNKNOWN if tokens else NO_CONFLICT

    def _brand(self, anchor, candidate):
        brand = candidate.brand.strip()
        if contains(candidate.title, anchor.value) or brand.lower() == anchor.value.lower():
            return NO_CONFLICT
        if brand.lower() in GENERIC_BRANDS or len(brand) < 2:
            return UNKNOWN
        return CONFLICT


def combine(verdicts):
    """A candidate conflicts if any anchor conflicts; it is unknown if any anchor cannot be checked."""
    if CONFLICT in verdicts:
        return CONFLICT
    return UNKNOWN if UNKNOWN in verdicts else NO_CONFLICT


def model_sibling_pattern(value):
    """Same letters and separators, digit runs of about the same length: P320 matches P250 and P3200."""
    parts = re.findall(r"\d+|\D+", value)
    body = "".join(rf"\d{{{max(1, len(p) - 1)},{len(p) + 1}}}" if p.isdigit() else re.escape(p) for p in parts)
    return re.compile(body, re.I)


def numbers_of(value):
    """A number anchor may hold several values joined by '|' ('12|18')."""
    return {float(v) for v in value.split("|")}


def unit_families_of(value, title):
    """Unit families the P+ title uses with this number ('16' in '16 oz' -> {'oz'})."""
    return frozenset(_UNIT_TO_FAM[u.lower()] for n, u in NUM_UNIT_RE.findall(title)
                     if u.lower() in _UNIT_TO_FAM and float(n) in numbers_of(value))


def query_anchors(rows):
    """Anchors of one query, read from its N_soft / N_hard rows."""
    positive_title = rows.loc[rows.tier == "pos", "title"].iat[0]
    traps = rows[rows.tier.isin(["soft", "hard"])].drop_duplicates(["attr_type", "swap_from"])
    anchors = []
    for kind, value in zip(traps.attr_type, traps.swap_from):
        families = unit_families_of(value, positive_title) if kind == "number" else frozenset()
        anchors.append(Anchor(kind, value, families))
    return anchors


def label_query(rows, checker):
    anchors = query_anchors(rows)
    labels = []
    for tier, candidate in zip(rows.tier, candidates_of(rows)):
        if tier == "pos":
            labels.append(NO_CONFLICT)
        elif tier == "hard":
            labels.append(CONFLICT)
        elif not anchors:
            labels.append(UNKNOWN)
        else:
            labels.append(combine([checker.check(a, candidate) for a in anchors]))
    return labels


def candidates_of(rows):
    return [Candidate.from_row(*fields) for fields in zip(rows.title, rows.brand, rows.specs, rows.compatible)]


def label_pairs(pairs, checker):
    per_query = [pd.Series(label_query(rows, checker), index=rows.index)
                 for _, rows in pairs.groupby("qid", sort=False)]
    return pairs.assign(gate_label=pd.concat(per_query).astype("int8"))


def collect_team_names(frames):
    """Pro teams plus every team value the trap synthesis used (this adds the NCAA names)."""
    names = {t for teams in PRO_TEAMS.values() for t in teams}
    for frame in frames:
        traps = frame[frame.attr_type == "team"]
        names |= set(traps.swap_from.dropna()) | set(traps.swap_to.dropna())
    return sorted(n for n in names if n and n not in NOT_TEAMS)


def report(split, labeled):
    table = labeled.assign(tier=labeled.tier.replace({"tfidf": "rand"}))
    shares = table.groupby("tier").gate_label.value_counts(normalize=True).unstack(fill_value=0).round(3)
    print(f"\n{split}: {len(labeled):,} rows, label share per tier (-1 unknown, 0 conflict, 1 no conflict)")
    print(shares.to_string())


def main():
    frames = {split: pd.read_parquet(PROCESSED / f"{split}.parquet") for split in SPLITS}
    checker = ConflictChecker(collect_team_names(frames.values()))
    for split, pairs in frames.items():
        labeled = label_pairs(pairs, checker)
        labeled.to_parquet(PROCESSED / f"{split}_gated.parquet")
        report(split, labeled)


if __name__ == "__main__":
    main()
