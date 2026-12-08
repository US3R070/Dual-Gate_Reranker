"""Step 1: STARK-Amazon data preparation.

Stages (run from the repo root):
    .venv\\Scripts\\python.exe src\\prepare_data.py --stage products
        One-time conversion of SKB node_info.pkl (5.4 GB pickle) into a slim product table
        data/raw/amazon_products/part-XXX.parquet  (no reviews/QA; ~35-70 min, bounded RAM).

    .venv\\Scripts\\python.exe src\\prepare_data.py --stage pairs
        Counterfactual trap synthesis: data/processed/train_pairs.parquet and the val / test top-100 pools.

Data notes
* QA table + official split files come straight from the HF dataset repo `snap-stanford/stark`
  (the same files `stark_qa.load_qa("amazon")` reads); we do not import `stark_qa` because its
  __init__ pulls in ColBERT / PyTDC / OGB etc.
* node_info.pkl is a pickle of {product_id: dict}. StreamUnpickler reads it 1,000 products at a
  time and prunes the pickle memo between batches, so memory stays bounded.
"""
import argparse
import io
import json
import math
import os
import pickle
import re
import time
import zipfile

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
PROCESSED = os.path.join(ROOT, "data", "processed")
STARK_DIR = os.path.join(RAW, "stark")
LOCAL_PKL = os.path.join(RAW, "amazon", "processed", "node_info.pkl")
PRODUCTS_DIR = os.path.join(RAW, "amazon_products")
HF_REPO = "snap-stanford/stark"
CHUNK_BATCHES = 50  # 50 x 1000 products per parquet part file


# ----------------------------------------------------------------------------------------------
# QA + splits
# ----------------------------------------------------------------------------------------------
def load_qa():
    """Return (qa DataFrame indexed by query id with list[int] answer_ids, {split: [query ids]})."""
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(HF_REPO, "qa/amazon/stark_qa/stark_qa.csv", repo_type="dataset", local_dir=STARK_DIR)
    qa = pd.read_csv(path)
    qa["answer_ids"] = qa["answer_ids"].apply(lambda s: [int(i) for i in re.findall(r"\d+", s)])
    qa = qa.set_index("id")
    split = {}
    for s in ["train", "val", "test", "test-0.1"]:
        p = hf_hub_download(HF_REPO, f"qa/amazon/split/{s}.index", repo_type="dataset", local_dir=STARK_DIR)
        split[s] = [int(i) for i in open(p).read().split()]
    return qa, split


def load_products(columns=None, partial=False, pids=None):
    """Slim product table (built by --stage products), indexed by product id.
    partial=True reads whatever part files exist (for development while the build is running).
    pids: optional iterable of product ids to load (uses a parquet filter)."""
    if not partial and not os.path.exists(os.path.join(PRODUCTS_DIR, "_SUCCESS.json")):
        raise FileNotFoundError("product table missing: run `python src/prepare_data.py --stage products`")
    files = sorted(os.path.join(PRODUCTS_DIR, f) for f in os.listdir(PRODUCTS_DIR) if f.endswith(".parquet"))
    cols = None if columns is None else ["pid"] + [c for c in columns if c != "pid"]
    filters = [("pid", "in", sorted(set(int(p) for p in pids)))] if pids is not None else None
    df = pd.concat([pd.read_parquet(f, columns=cols, filters=filters) for f in files], ignore_index=True)
    return df.set_index("pid")


# ----------------------------------------------------------------------------------------------
# Streaming reader for node_info.pkl
# ----------------------------------------------------------------------------------------------
class StreamUnpickler(pickle._Unpickler):
    """Yield the top-level {key: value} dict of a huge pickle in SETITEMS batches.

    Every object in a pickle is memoized, so the memo alone would hold the full 5.4 GB.
    After each batch we drop memo entries except objects likely shared across products
    (numpy globals/dtypes/bools, back-referenced or very short strings) plus `keep_keys`.
    A back-reference to a pruned entry yields None and its key is added to `self.missed_keys`.
    Misses never change how the rest of the stream parses, so re-reading with
    keep_keys=missed_keys from a first pass gives an exact result.
    """

    def __init__(self, f, keep_keys=frozenset()):
        super().__init__(f)
        self.batch, self.top, self.hits = None, None, set()
        self.keep_keys, self.missed_keys, self.misses = keep_keys, set(), 0
        self.memo_count, self.batch_start, self.batch_misses = 0, 0, 0
        d = dict(self.dispatch)
        d[pickle.SETITEMS[0]] = StreamUnpickler._setitems
        d[pickle.MEMOIZE[0]] = StreamUnpickler._memoize
        d[pickle.BINGET[0]] = lambda s: s._get(s.read(1)[0])
        d[pickle.LONG_BINGET[0]] = lambda s: s._get(int.from_bytes(s.read(4), "little"))
        self.dispatch = d

    def find_class(self, module, name):
        if module.startswith("numpy.core"):  # pickled with numpy 1.x
            module = module.replace("numpy.core", "numpy._core", 1)
        return super().find_class(module, name)

    def _memoize(self):
        # stdlib uses memo[len(memo)], which breaks once entries are pruned; keep a true counter.
        self.memo[self.memo_count] = self.stack[-1]
        self.memo_count += 1

    def _get(self, i):
        self.hits.add(i)
        if i in self.memo:
            self.append(self.memo[i])
        else:
            self.misses += 1
            self.batch_misses += 1
            self.missed_keys.add(i)
            self.append(None)

    def _setitems(self):
        items = self.pop_mark()
        target = self.stack[-1]
        if self.top is None:
            self.top = self.memo[0]
        if target is self.top:  # top-level batch: hand out instead of storing
            self.batch = list(zip(items[::2], items[1::2]))
        else:
            for i in range(0, len(items), 2):
                target[items[i]] = items[i + 1]

    def _prune_memo(self):
        keep, start = {}, self.batch_start
        for k, v in self.memo.items():
            is_str = isinstance(v, str)
            if (k == 0 or k in self.keep_keys
                    or (is_str and (k in self.hits or len(v) <= 1 or (k >= start and len(v) <= 64)))
                    or isinstance(v, np.bool_)  # np.True_/np.False_ singletons, reused by every review
                    or not isinstance(v, (str, bytes, list, dict, tuple, float, int, np.generic))):
                keep[k] = v
        self.memo, self.hits, self.batch_start = keep, set(), self.memo_count

    def batches(self):
        """Yield (batch_list, n_misses_in_batch). Minimal re-implementation of Unpickler.load()."""
        self._unframer = pickle._Unframer(self._file_read, self._file_readline)
        self.read, self.readinto, self.readline = (
            self._unframer.read, self._unframer.readinto, self._unframer.readline)
        self.metastack, self.stack = [], []
        self.append, self.proto = self.stack.append, 0
        read, dispatch = self.read, self.dispatch
        while True:
            key = read(1)
            if not key or key[0] == pickle.STOP[0]:
                return
            dispatch[key[0]](self)
            if self.batch is not None:
                out, self.batch = self.batch, None
                n, self.batch_misses = self.batch_misses, 0
                self._prune_memo()
                yield out, n


def open_node_info():
    """Return (file_object, description). Local file if present, else stream the remote zip member."""
    if os.path.exists(LOCAL_PKL):
        return open(LOCAL_PKL, "rb", buffering=8 << 20), f"local {LOCAL_PKL}"
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    zf = zipfile.ZipFile(fs.open(f"datasets/{HF_REPO}/skb/amazon/processed.zip", "rb", block_size=4 << 20))
    return io.BufferedReader(zf.open("processed/node_info.pkl"), 8 << 20), "remote hf://snap-stanford/stark processed.zip"


# ----------------------------------------------------------------------------------------------
# Product -> slim record
# ----------------------------------------------------------------------------------------------
def _is_missing(x):
    return x is None or (isinstance(x, float) and math.isnan(x))


def _plain(x):
    """Convert numpy scalars / nan to JSON-friendly python values (recursively)."""
    if _is_missing(x):
        return None
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items() if not _is_missing(v)}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x if not _is_missing(v)]
    return x


def _text(x):
    x = _plain(x)
    if x is None:
        return ""
    if isinstance(x, list):
        return " ".join(_text(v) for v in x).strip()
    return re.sub(r"\s+", " ", str(x)).strip()


def slim_record(pid, p):
    """Keep only the attributes the reranker uses; reviews/QA are dropped."""
    def js(x):
        x = _plain(x)
        return json.dumps(x, ensure_ascii=False) if x not in (None, [], {}, "") else ""
    return {
        "pid": int(pid),
        "asin": _text(p.get("asin")),
        "title": _text(p.get("title")),
        "brand": _text(p.get("brand")),
        "global_category": _text(p.get("global_category")),
        "category": js(p.get("category")),      # JSON list, e.g. ["dance", "girls"]
        "feature": js(p.get("feature")),        # JSON list of bullet strings
        "details": js(p.get("details")),        # JSON dict / str (often empty)
        "description": _text(p.get("description"))[:2000],
        "price": _text(p.get("price")),
    }


# ----------------------------------------------------------------------------------------------
# Stage: products
# ----------------------------------------------------------------------------------------------
def _write_chunk(rows, chunk_id):
    path = os.path.join(PRODUCTS_DIR, f"part-{chunk_id:03d}.parquet")
    pd.DataFrame(rows).to_parquet(path, index=False)


def _stream_pass(keep_keys, only_chunks=None, max_chunk=None):
    """One pass over node_info.pkl. Writes chunk files (all, or only `only_chunks`).
    Returns (missed_keys, chunks_with_misses, n_products)."""
    f, src = open_node_info()
    print("source:", src, flush=True)
    up = StreamUnpickler(f, keep_keys)
    rows, bad_chunks, n, t0 = [], set(), 0, time.time()
    for bi, (batch, n_miss) in enumerate(up.batches()):
        chunk = bi // CHUNK_BATCHES
        if n_miss:
            bad_chunks.add(chunk)
        if only_chunks is None or chunk in only_chunks:
            rows += [slim_record(pid, p) for pid, p in batch]
        n += len(batch)
        if (bi + 1) % CHUNK_BATCHES == 0:
            if rows:
                _write_chunk(rows, chunk)
            rows = []
            el = time.time() - t0
            print(f"  {n:>8,} products | {el/60:5.1f} min | {n/el:4.0f}/s | memo {len(up.memo):,} | "
                  f"dangling refs so far {up.misses}", flush=True)
            if max_chunk is not None and chunk >= max_chunk:
                break
    if rows:
        _write_chunk(rows, bi // CHUNK_BATCHES)
    f.close()
    return up.missed_keys, bad_chunks, n


def build_products():
    os.makedirs(PRODUCTS_DIR, exist_ok=True)
    for fn in os.listdir(PRODUCTS_DIR):
        os.remove(os.path.join(PRODUCTS_DIR, fn))
    t0 = time.time()
    print("pass 1: stream all products", flush=True)
    missed, bad_chunks, n = _stream_pass(frozenset())
    info = {"products": n, "pass1_dangling_keys": len(missed), "chunks_redone": sorted(bad_chunks)}
    if bad_chunks:
        # Pass 2 keeps exactly the memo keys pass 1 pruned too early, and rewrites only affected chunks.
        print(f"pass 2: re-read with {len(missed)} kept keys, rewriting chunks {sorted(bad_chunks)}", flush=True)
        missed2, bad2, _ = _stream_pass(frozenset(missed), only_chunks=bad_chunks, max_chunk=max(bad_chunks))
        info["pass2_dangling_keys"] = len(missed2)
        assert not bad2, f"pass 2 still has dangling references in chunks {sorted(bad2)}"
    info["minutes"] = round((time.time() - t0) / 60, 1)
    with open(os.path.join(PRODUCTS_DIR, "_SUCCESS.json"), "w") as fh:
        json.dump(info, fh, indent=2)
    print("DONE", info, flush=True)


# ==============================================================================================
# Phase 1: anchors (hard attributes stated in the query) + counterfactual negatives
# ==============================================================================================
# An *anchor* is an attribute value that appears in BOTH the query and the positive product
# (e.g. query "... Arizona Cardinals bracelet", P+ "NFL Arizona Cardinals Charm Bracelet").
# Because the query names that exact value, changing it makes the product wrong:
#   N_hard = P+ with one anchor swapped (Cardinals -> Cowboys). If the swapped title exists in the
#            catalogue we use that real product, otherwise the swapped text (source="synthetic").
#   N_soft = a real product that keeps the anchor but is a different category (Cardinals wallet).
# Anchor types, strongest first: team > model > gender > number > brand.

PRO_TEAMS = {
    "NFL": ["Arizona Cardinals", "Atlanta Falcons", "Baltimore Ravens", "Buffalo Bills", "Carolina Panthers",
            "Chicago Bears", "Cincinnati Bengals", "Cleveland Browns", "Dallas Cowboys", "Denver Broncos",
            "Detroit Lions", "Green Bay Packers", "Houston Texans", "Indianapolis Colts", "Jacksonville Jaguars",
            "Kansas City Chiefs", "Oakland Raiders", "Las Vegas Raiders", "San Diego Chargers",
            "Los Angeles Chargers", "St. Louis Rams", "Los Angeles Rams", "Miami Dolphins", "Minnesota Vikings",
            "New England Patriots", "New Orleans Saints", "New York Giants", "New York Jets",
            "Philadelphia Eagles", "Pittsburgh Steelers", "San Francisco 49ers", "Seattle Seahawks",
            "Tampa Bay Buccaneers", "Tennessee Titans", "Washington Redskins"],
    "NBA": ["Atlanta Hawks", "Boston Celtics", "Brooklyn Nets", "Charlotte Hornets", "Charlotte Bobcats",
            "Chicago Bulls", "Cleveland Cavaliers", "Dallas Mavericks", "Denver Nuggets", "Detroit Pistons",
            "Golden State Warriors", "Houston Rockets", "Indiana Pacers", "Los Angeles Clippers",
            "Los Angeles Lakers", "Memphis Grizzlies", "Miami Heat", "Milwaukee Bucks", "Minnesota Timberwolves",
            "New Orleans Pelicans", "New York Knicks", "Oklahoma City Thunder", "Orlando Magic",
            "Philadelphia 76ers", "Phoenix Suns", "Portland Trail Blazers", "Sacramento Kings",
            "San Antonio Spurs", "Toronto Raptors", "Utah Jazz", "Washington Wizards"],
    "MLB": ["Arizona Diamondbacks", "Atlanta Braves", "Baltimore Orioles", "Boston Red Sox", "Chicago Cubs",
            "Chicago White Sox", "Cincinnati Reds", "Cleveland Indians", "Colorado Rockies", "Detroit Tigers",
            "Houston Astros", "Kansas City Royals", "Los Angeles Angels", "Los Angeles Dodgers", "Miami Marlins",
            "Florida Marlins", "Milwaukee Brewers", "Minnesota Twins", "New York Mets", "New York Yankees",
            "Oakland Athletics", "Philadelphia Phillies", "Pittsburgh Pirates", "San Diego Padres",
            "San Francisco Giants", "Seattle Mariners", "St. Louis Cardinals", "Tampa Bay Rays", "Texas Rangers",
            "Toronto Blue Jays", "Washington Nationals"],
    "NHL": ["Anaheim Ducks", "Arizona Coyotes", "Phoenix Coyotes", "Boston Bruins", "Buffalo Sabres",
            "Calgary Flames", "Carolina Hurricanes", "Chicago Blackhawks", "Colorado Avalanche",
            "Columbus Blue Jackets", "Dallas Stars", "Detroit Red Wings", "Edmonton Oilers", "Florida Panthers",
            "Los Angeles Kings", "Minnesota Wild", "Montreal Canadiens", "Nashville Predators",
            "New Jersey Devils", "New York Islanders", "New York Rangers", "Ottawa Senators",
            "Philadelphia Flyers", "Pittsburgh Penguins", "San Jose Sharks", "St. Louis Blues",
            "Tampa Bay Lightning", "Toronto Maple Leafs", "Vancouver Canucks", "Vegas Golden Knights",
            "Washington Capitals", "Winnipeg Jets"],
}
TWO_WORD_NICKS = {"Red Sox", "White Sox", "Blue Jays", "Trail Blazers", "Red Wings", "Blue Jackets",
                  "Maple Leafs", "Golden Knights"}
GENDER_SWAP = {"women's": "men's", "men's": "women's", "womens": "mens", "mens": "womens", "women": "men",
               "men": "women", "ladies": "men's", "girls": "boys", "boys": "girls", "girl's": "boy's",
               "boy's": "girl's", "youth": "adult", "kids": "adult", "kid's": "adult", "toddler": "adult",
               "adult": "youth"}
UNIT_FAMILIES = {
    "in": ["inches", "inch", "in", "\"", "”"], "ft": ["feet", "foot", "ft"], "oz": ["ounces", "ounce", "oz"],
    "lb": ["pounds", "pound", "lbs", "lb"], "mm": ["mm"], "cm": ["cm"], "m": ["meters", "meter", "m"],
    "yd": ["yards", "yard", "yds", "yd"], "gal": ["gallons", "gallon", "gal"], "l": ["liters", "liter", "l"],
    "ml": ["ml"], "qt": ["quarts", "quart", "qt"], "pack": ["packs", "pack", "pk", "count", "ct", "pieces",
    "piece", "pcs", "sheets"], "w": ["watts", "watt", "w"], "v": ["volts", "volt", "v"], "mah": ["mah"],
    "psi": ["psi"], "ga": ["gauge", "ga"], "lumen": ["lumens", "lumen"], "mph": ["mph"],
}
_UNIT_TO_FAM = {u: f for f, us in UNIT_FAMILIES.items() for u in us}
_UNIT_ALT = "|".join(sorted((re.escape(u) for u in _UNIT_TO_FAM), key=len, reverse=True))
# (?!-?\d): '2-in-1' is not '2 inches'
NUM_UNIT_RE = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s?-?\s?(" + _UNIT_ALT + r")(?![a-z])(?!-?\d)", re.I)
MODEL_TOKEN_RE = re.compile(r"(?<![\w-])([a-z0-9]+(?:-[a-z0-9]+)*)(?![\w-])", re.I)
GENERIC_BRANDS = {"", "unknown", "generic", "na", "n/a", "none", "other", "imported", "unbranded", "brand",
                  "sports", "sport", "pro", "outdoor", "outdoors", "team", "official", "usa", "the"}
JUNK_FEATURE = re.compile(r"return this item|returns policy|your orders|return shipping|ship it|"
                          r"shipping weight|asin:|date first listed|customer review|product dimensions", re.I)
COMPAT_RE = re.compile(r"(?:compatible with|fits|designed for|for use with)\s+([^.;,|()]{3,60})", re.I)
TIER_ORDER = {"pos": 0, "soft": 1, "hard": 2, "tfidf": 3, "rand": 4}


def is_model_token(tok):
    """Letters + digits, 3+ characters, not a number with a unit, an ordinal, a plural or a phrase like '2-in-1'."""
    return (len(tok) >= 3 and re.search(r"\d", tok) is not None and re.search(r"[a-z]", tok, re.I) is not None
            and not NUM_UNIT_RE.fullmatch(tok) and not re.fullmatch(r"\d+(st|nd|rd|th|s|x\d+)", tok, re.I)
            and not re.fullmatch(r"\d+-(in|to|for|and)-\d+", tok, re.I))


def model_tokens(text):
    return [m.group(1) for m in MODEL_TOKEN_RE.finditer(text) if is_model_token(m.group(1))]


def norm_title(t):
    return re.sub(r"[^a-z0-9]+", " ", str(t).lower()).strip()


def _bounded(value):
    return r"(?<![A-Za-z0-9])" + re.escape(value) + r"(?![A-Za-z0-9])"


def contains(text, value, case=False):
    return re.search(_bounded(value), text, 0 if case else re.I) is not None


def replace_ci(text, old, new):
    """Replace whole-word `old` (case-insensitive), keeping ALL-CAPS / Capitalised form of the match."""
    def rep(m):
        s = m.group(0)
        if s.isupper() and len(s) > 1:
            return new.upper()
        if s[:1].isupper():
            return new[:1].upper() + new[1:]
        return new
    return re.sub(_bounded(old), rep, text, flags=re.I)


def nickname(team):
    last2 = " ".join(team.split()[-2:])
    return last2 if last2 in TWO_WORD_NICKS else team.split()[-1]


def derive_ncaa_teams(titles, min_count=30):
    """College team names = the stable word prefix that follows 'NCAA' in licensed-product titles.
    E.g. 'NCAA Iowa Hawkeyes 22" Printed Mirror' -> 'Iowa Hawkeyes' (prefix counts drop after it)."""
    from collections import Counter
    stop = {"men's", "women's", "mens", "womens", "youth", "kids", "adult", "official", "licensed", "team",
            "unisex", "ladies", "boys", "girls", "toddler", "infant", "college", "logo", "fan"}
    seqs, cnt = [], Counter()
    for t in titles:
        m = re.search(r"\bNCAA\s+(.*)", t)
        if not m:
            continue
        words = []
        for w in m.group(1).split()[:6]:
            w = w.strip(",-:/()")
            if not w or not (w[0].isupper() or w in {"of", "A&M", "&"}) or w.lower() in stop or any(ch.isdigit() for ch in w):
                break
            words.append(w)
        if words:
            seqs.append(tuple(words))
            for n in range(1, len(words) + 1):
                cnt[tuple(words[:n])] += 1
    teams = set()
    for w in seqs:
        best = None
        for n in range(1, len(w) + 1):
            c = cnt[w[:n]]
            if c < min_count or (n > 1 and c < 0.6 * cnt[w[:n - 1]]):
                break
            best = w[:n]
        if best and len(best) >= 2 and best[-1] not in {"of", "&"}:
            teams.add(" ".join(best))
    # drop generic phrases and prefixes of longer names ('Alabama Crimson' < 'Alabama Crimson Tide')
    generic = {"university", "state", "college", "sports", "sport", "golf", "football", "basketball",
               "baseball", "hockey", "soccer", "the", "of", "team", "game", "day", "car", "home"}
    teams = {t for t in teams if not all(w.lower() in generic for w in t.split()) and t.split()[0].lower() not in generic}
    return sorted(t for t in teams if not any(o != t and o.startswith(t + " ") for o in teams))


class Catalog:
    """Everything Phase 1 needs about the products, built once: titles, categories, TF-IDF index."""

    def __init__(self, partial=False):
        from sklearn.feature_extraction.text import TfidfVectorizer
        t0 = time.time()
        df = load_products(["title", "brand", "category"], partial=partial)
        df = df[df.title.str.len() > 0]
        self.pids = df.index.to_numpy()
        self.pos_of = pd.Series(np.arange(len(df)), index=df.index)
        self.title = df.title.to_numpy(dtype=object)
        self.brand = df.brand.to_numpy(dtype=object)
        cats = df.category.map(lambda s: json.loads(s) if s else [])
        self.top_cat = cats.map(lambda c: c[0] if c else "").to_numpy(dtype=object)
        self.leaf_cat = cats.map(lambda c: c[-1] if c else "").to_numpy(dtype=object)
        print(f"catalog: {len(df):,} products with titles ({time.time() - t0:.0f}s)", flush=True)

        self.by_norm_title = {}
        for i, t in enumerate(self.title):
            self.by_norm_title.setdefault(norm_title(t), i)
        self.by_top = {k: np.asarray(v) for k, v in pd.Series(np.arange(len(df))).groupby(self.top_cat).groups.items()}
        # brands per leaf category (>= 3 products), most frequent first: swap pool for brand anchors
        bc = pd.DataFrame({"leaf": self.leaf_cat, "brand": self.brand})
        bc = bc[~bc.brand.str.lower().isin(GENERIC_BRANDS)]
        vc = bc.groupby(["leaf", "brand"]).size()
        vc = vc[vc >= 3].sort_values(ascending=False)
        self.brands_in_leaf = {leaf: list(g.index.get_level_values(1)) for leaf, g in vc.groupby(level=0)}
        self.by_brand = pd.Series(np.arange(len(df))).groupby(self.brand).groups

        self.teams = {lg: names for lg, names in PRO_TEAMS.items()}
        self.teams["NCAA"] = derive_ncaa_teams(self.title[[("NCAA" in t) for t in self.title]])
        print(f"teams: {({k: len(v) for k, v in self.teams.items()})}; NCAA sample {self.teams['NCAA'][:8]}", flush=True)

        t0 = time.time()
        self.vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=2_000_000, sublinear_tf=True,
                                   stop_words="english", dtype=np.float32)
        self.X = self.vec.fit_transform(self.title)          # products x vocab (CSR)
        self.XT = self.X.T.tocsr()                             # vocab x products, for fast query scoring
        print(f"tfidf: {self.X.shape} nnz={self.X.nnz:,} ({time.time() - t0:.0f}s)", flush=True)

    def tfidf_top(self, text, k):
        """Row indices of the k titles most similar to `text`, best first."""
        s = (self.vec.transform([text]) @ self.XT).tocsr()
        if s.nnz == 0:
            return np.array([], dtype=int)
        idx, val = s.indices, s.data
        top = idx[np.argsort(-val)[:k]] if len(idx) <= k else idx[np.argpartition(-val, k)[:k]]
        sims = np.asarray(s[0, top].todense()).ravel()
        return top[np.argsort(-sims)]

    def rows_containing(self, value, cap=20000):
        """Rows whose title contains `value` (via TF-IDF vocab columns, then exact regex check)."""
        toks = [t for t in self.vec.build_analyzer()(value) if t in self.vec.vocabulary_]
        if not toks:
            return np.array([], dtype=int)
        rows = None
        for t in sorted(toks, key=lambda t: self.XT[self.vec.vocabulary_[t]].nnz)[:3]:
            r = self.XT[self.vec.vocabulary_[t]].indices
            rows = r if rows is None else np.intersect1d(rows, r)
        rows = rows[:cap]
        return np.array([i for i in rows if contains(self.title[i], value)], dtype=int)


def find_anchors(query, title, brand, cat):
    """List of (type, value, extra) anchors: values stated in the query that P+ also has."""
    out, ql = [], query.lower()
    # team (pro: full name in title + full name or Capitalised nickname in query; NCAA: phrase in both)
    for lg, names in cat.teams.items():
        for t in names:
            if contains(title, t) and (contains(query, t) or (lg != "NCAA" and contains(query, nickname(t), case=True))):
                out.append(("team", t, lg))
    # keep only the longest team match (e.g. 'Florida State Seminoles' over 'Florida State')
    out = [a for a in out if not any(b != a and a[1] in b[1] for b in out)]
    # (only team anchors exist at this point)
    # model tokens: letters+digits, in both query and title, not a number+unit
    for tok in model_tokens(query):
        if contains(title, tok):
            out.append(("model", tok, None))
    for g in sorted(GENDER_SWAP, key=len, reverse=True):
        if contains(ql, g) and contains(title, g):
            out.append(("gender", g, None))
            break
    title_nums = [(float(n), _UNIT_TO_FAM[u.lower()]) for n, u in NUM_UNIT_RE.findall(title) if u.lower() in _UNIT_TO_FAM]
    for n, u in NUM_UNIT_RE.findall(query):
        key = (float(n), _UNIT_TO_FAM.get(u.lower()))
        # skip multi-size listings ('13" 14" 15" 16"'): changing one size leaves the product compatible
        if key in title_nums and sum(f == key[1] for _, f in title_nums) <= 2:
            out.append(("number", n, key[1]))
    b = (brand or "").strip()
    # brand must open the title or be absent from it; mid-title it is usually part of the product
    # name ('New Body Health Hoop'), and swapping it would break the title
    brand_ok = not contains(title, b) or title.lower().startswith(b.lower())
    if (len(b) >= 3 and brand_ok and b.lower() not in GENERIC_BRANDS and contains(query, b)
            and not any(a[1].lower() == b.lower() for a in out)):
        out.append(("brand", b, None))
    seen, uniq = set(), []
    for a in out:
        if (a[0], a[1].lower()) not in seen:
            seen.add((a[0], a[1].lower()))
            uniq.append(a)
    prio = {"team": 0, "model": 1, "gender": 2, "number": 3, "brand": 4}
    return sorted(uniq, key=lambda a: prio[a[0]])


def swap_candidates(anchor, query, leaf, cat, rng):
    """Replacement values for an anchor (most natural first), excluding anything named in the query."""
    typ, val, extra = anchor
    if typ == "team":
        pool = [t for t in cat.teams[extra] if t != val and (extra == "NCAA" or nickname(t) != nickname(val))
                and t.split()[0] != val.split()[0]]
        rng.shuffle(pool)
    elif typ == "model":
        i = max(k for k, ch in enumerate(val) if ch.isdigit())
        pool = [val[:i] + d + val[i + 1:] for d in "0123456789" if d != val[i]]
        rng.shuffle(pool)
    elif typ == "gender":
        pool = [GENDER_SWAP[val]]
    elif typ == "number":
        x = float(val)
        pool = [x * 2, x / 2, x + 1, x * 3]
        if extra == "pack":  # counts must stay whole numbers
            pool = [v for v in pool if v == int(v)]
        pool = [str(int(v)) if v == int(v) else f"{v:g}" for v in pool if v > 0]
        pool = [p for p in pool if p != val]
    else:  # brand (skip licensing brands like 'NFL by Outerstuff' - they would add a team signal)
        pool = [b for b in cat.brands_in_leaf.get(leaf, [])[:40] if b.lower() != val.lower()
                and val.lower() not in b.lower() and b.lower() not in val.lower()
                and not re.search(r"\b(NFL|NBA|MLB|NHL|NCAA|MLS)\b", b, re.I)][:20]
        rng.shuffle(pool)
    return [p for p in pool if not contains(query, p)]


def apply_swap(fields, anchor, new):
    """Swap the anchor value in every product field (title, brand, specs, compatible)."""
    typ, val, extra = anchor
    out = {}
    for k, v in fields.items():
        if typ == "team":
            v = replace_ci(v, val, new)
            if extra != "NCAA":
                v = replace_ci(v, nickname(val), nickname(new))
        elif typ == "model":
            v = re.sub(_bounded(val), lambda m: _same_case(m.group(0), new), v, flags=re.I)
        elif typ == "number":
            units = "|".join(sorted((re.escape(u) for u in UNIT_FAMILIES[extra]), key=len, reverse=True))
            v = re.sub(r"(?<![\w.])" + re.escape(val) + r"(?=\s?-?\s?(?:" + units + r")(?![a-z]))", new, v, flags=re.I)
        else:  # gender, brand
            v = replace_ci(v, val, new)
        out[k] = v
    return out


def _same_case(matched, new):
    return "".join(n.upper() if m.isupper() else n.lower() if m.islower() else n for m, n in zip(matched, new))


def product_fields(row):
    """Spec-format fields from a full product row (needs title, brand, details, feature)."""
    det = json.loads(row["details"]) if row["details"] else None
    feat = json.loads(row["feature"]) if row["feature"] else []
    feat = [f for f in feat if isinstance(f, str) and f.strip() and not JUNK_FEATURE.search(f)]
    specs = []
    if isinstance(det, dict):
        for k in ("item_model_number", "product_dimensions", "item_weight"):
            if det.get(k):
                specs.append(f"{k.replace('_', ' ')}: {det[k]}")
    specs += feat[:2]
    blob = " ".join([row["title"]] + feat)
    compat = "; ".join(dict.fromkeys(m.strip() for m in COMPAT_RE.findall(blob)))
    return {"title": row["title"], "brand": row["brand"], "specs": "; ".join(specs)[:300],
            "compatible": compat[:150]}


def doc_text(f):
    return f"{f['title']} | Brand: {f['brand']} | Specs: {f['specs']} | Compatible: {f['compatible']}"


def plan_query(qid, query, answers, cat, rng, n_hard=3, n_soft=2):
    """Choose P+ and the constraint traps for one query. Returns dict or None (no answer in catalog).
    Rows reference catalog row indices; synthetic hard negatives carry the swap to apply later."""
    ans_rows = [cat.pos_of[a] for a in answers if a in cat.pos_of.index]
    if not ans_rows:
        return None
    ans_set = set(answers)
    # P+ = the answer with the most / strongest anchors
    best, best_anchors = ans_rows[0], []
    for r in ans_rows[:20]:
        a = find_anchors(query, cat.title[r], cat.brand[r], cat)
        if len(a) > len(best_anchors):
            best, best_anchors = r, a
    plan = {"qid": qid, "query": query, "pos": best, "anchors": best_anchors, "hard": [], "soft": [],
            "answers": ans_set}
    title, leaf = cat.title[best], cat.leaf_cat[best]

    # ---- N_hard: per anchor type (strongest first). All anchors of one type are swapped together
    # (query 'Razor E100 or E200' -> swap both, otherwise the product would still fit).
    groups = {}
    for a in best_anchors:
        groups.setdefault(a[0], []).append(a)
    per_type = 2 if len(groups) == 1 else 1
    for typ, group in groups.items():
        cand = [swap_candidates(a, query, leaf, cat, rng) for a in group]
        if not all(cand):
            continue
        found, seen_titles = [], set()
        for j in range(40):
            swaps = [(a, c[j % len(c)]) for a, c in zip(group, cand)]
            f = {"title": title}
            for a, new in swaps:
                f = apply_swap(f, a, new)
            nt = f["title"]
            if (nt == title or nt in seen_titles
                    or (typ != "number" and any(contains(nt, a[1]) for a in group))):
                continue  # swap did not remove the anchor
            seen_titles.add(nt)
            r = cat.by_norm_title.get(norm_title(nt))
            if r is not None and cat.pids[r] not in ans_set:  # a real catalogue product: best
                found.insert(0, {"row": r, "swaps": swaps, "source": "real"})
            else:
                found.append({"row": None, "swaps": swaps, "source": "synthetic"})
            if sum(x["source"] == "real" for x in found) >= per_type or len(found) >= 10:
                break
        plan["hard"] += found[:per_type]
        if len(plan["hard"]) >= n_hard:
            plan["hard"] = plan["hard"][:n_hard]
            break

    plan["soft"] = soft_negatives(plan, cat, n_soft)
    return plan


SOFT_ANCHOR_KINDS = ("team", "model", "brand")


def soft_negatives(plan, cat, n_soft, kinds=SOFT_ANCHOR_KINDS):
    """N_soft: real products keeping the strongest anchor of `kinds` but in a different leaf category, most
    similar to the query first (TF-IDF), no duplicate titles."""
    title, leaf = cat.title[plan["pos"]], cat.leaf_cat[plan["pos"]]
    ans_set = plan["answers"]
    for anchor in plan["anchors"]:
        if anchor[0] not in kinds or not leaf:
            continue
        if anchor[0] == "brand":
            rows = np.asarray(cat.by_brand.get(anchor[1], []))
        else:
            rows = cat.rows_containing(anchor[1])
        rows = [r for r in rows if cat.leaf_cat[r] and cat.leaf_cat[r] != leaf and cat.pids[r] not in ans_set]
        if not rows:
            continue
        qv = cat.vec.transform([plan["query"]])
        sims = np.asarray((cat.X[rows] @ qv.T).todense()).ravel()
        seen, soft = {norm_title(title)}, []
        for i in np.argsort(-sims):
            if len(soft) >= n_soft:
                break
            nt = norm_title(cat.title[rows[i]])
            if nt not in seen:  # no duplicate titles
                seen.add(nt)
                soft.append({"row": rows[i], "anchor": anchor})
        return soft
    return []


def build_rows(plan, cat, rng, n_tfidf, n_rand, tfidf_pool=30, pool_size=None):
    """Turn a plan into candidate rows (without product fields yet).
    Train: n_tfidf sampled from the top-`tfidf_pool` TF-IDF titles, n_rand random.
    Test (pool_size=100): top-30 TF-IDF + random same-category products to fill exactly 100."""
    ans = plan["answers"]
    used = {plan["pos"]} | {h["row"] for h in plan["hard"] if h["row"] is not None} | {s["row"] for s in plan["soft"]}
    rows = [{"tier": "pos", "row": plan["pos"]}]
    rows += [{"tier": "hard", "row": h["row"], "swaps": h["swaps"], "source": h["source"]} for h in plan["hard"]]
    rows += [{"tier": "soft", "row": s["row"], "anchor": s["anchor"], "source": "real"} for s in plan["soft"]]
    top = [r for r in cat.tfidf_top(plan["query"], tfidf_pool + 60) if cat.pids[r] not in ans and r not in used]
    top = top[:tfidf_pool]
    if pool_size is None:
        top = list(rng.choice(top, size=min(n_tfidf, len(top)), replace=False)) if top else []
    rows += [{"tier": "tfidf", "row": int(r)} for r in top]
    used |= set(int(r) for r in top)
    n_need = (pool_size - len(rows)) if pool_size else n_rand
    same = cat.by_top.get(cat.top_cat[plan["pos"]], np.arange(len(cat.pids)))
    if len(same) < 5 * n_need or not cat.top_cat[plan["pos"]]:
        same = np.arange(len(cat.pids))
    picked = []
    for attempt in range(20):
        if len(picked) >= n_need:
            break
        if attempt == 1:
            same = np.arange(len(cat.pids))  # not enough in the same category: fall back to all
        for r in rng.choice(same, size=min(len(same), 2 * n_need), replace=False):
            if len(picked) >= n_need:
                break
            if r not in used and cat.pids[r] not in ans:
                picked.append(int(r))
                used.add(int(r))
    rows += [{"tier": "rand", "row": r} for r in picked]
    return rows


def materialize(plans_rows, cat):
    """Attach product fields + doc text to every row; apply synthetic swaps. Returns a DataFrame."""
    need = {int(cat.pids[r["row"]]) for _, rows in plans_rows for r in rows if r["row"] is not None}
    full = load_products(["title", "brand", "details", "feature"], partial=PARTIAL, pids=need)
    fields_of = {pid: product_fields(row) for pid, row in full.iterrows()}
    out = []
    for plan, rows in plans_rows:
        pos_fields = fields_of[int(cat.pids[plan["pos"]])]
        for r in rows:
            rec = {"qid": plan["qid"], "query": plan["query"], "tier": r["tier"], "label": int(r["tier"] == "pos"),
                   "attr_type": "", "swap_from": "", "swap_to": "", "source": r.get("source", "stark")}
            if r["row"] is None:  # synthetic counterfactual of P+
                f = pos_fields
                for a, new in r["swaps"]:
                    f = apply_swap(f, a, new)
                rec["pid"] = -1
            else:
                f = fields_of[int(cat.pids[r["row"]])]
                rec["pid"] = int(cat.pids[r["row"]])
            if "swaps" in r:
                rec["attr_type"] = r["swaps"][0][0][0]
                rec["swap_from"] = "|".join(a[1] for a, _ in r["swaps"])
                rec["swap_to"] = "|".join(n for _, n in r["swaps"])
            elif "anchor" in r:
                rec["attr_type"], rec["swap_from"] = r["anchor"][0], r["anchor"][1]
            rec.update(f)
            rec["doc"] = doc_text(f)
            out.append(rec)
    return pd.DataFrame(out)


PARTIAL = False


def build_pairs(partial=False, n_test=500, n_val=200, seed=0):
    global PARTIAL
    PARTIAL = partial
    os.makedirs(PROCESSED, exist_ok=True)
    rng = np.random.default_rng(seed)
    qa, split = load_qa()
    cat = Catalog(partial=partial)
    log = []

    def plans_for(ids, name):
        t0, plans = time.time(), []
        for i, q in enumerate(ids):
            p = plan_query(q, qa.loc[q, "query"], qa.loc[q, "answer_ids"], cat, rng)
            if p:
                p["answers"] = set(qa.loc[q, "answer_ids"])
                plans.append(p)
            if (i + 1) % 1000 == 0:
                print(f"  {name}: planned {i + 1}/{len(ids)} ({time.time() - t0:.0f}s)", flush=True)
        n_tr = sum(bool(p["hard"]) for p in plans)
        msg = (f"{name}: {len(ids)} queries, {len(plans)} with P+ in catalog, {n_tr} with >=1 N_hard "
               f"({sum(bool(p['soft']) for p in plans)} with N_soft)")
        print(msg, flush=True)
        log.append(msg)
        return plans

    # ---- train: every train query; traps where anchors exist
    train_plans = plans_for(split["train"], "train")
    pr = [(p, build_rows(p, cat, rng, n_tfidf=4, n_rand=4)) for p in train_plans]
    train = materialize(pr, cat)
    train.to_parquet(os.path.join(PROCESSED, "train_pairs.parquet"), index=False)

    # ---- val / test: Top-100 pools for queries with at least one N_hard
    for name, ids, n in [("val", split["val"], n_val), ("test", split["test"], n_test)]:
        plans = [p for p in plans_for(ids, name) if p["hard"]]
        if len(plans) > n:
            # Brand is the weakest constraint and the most frequent one: take every query that has a
            # team/model/gender/number trap first, then fill up with brand-only queries.
            strong = [i for i, p in enumerate(plans) if any(h["swaps"][0][0][0] != "brand" for h in p["hard"])]
            weak = [i for i in range(len(plans)) if i not in set(strong)]
            if len(strong) > n:
                strong = list(rng.choice(strong, n, replace=False))
            weak = list(rng.choice(weak, n - len(strong), replace=False)) if n > len(strong) else []
            plans = [plans[i] for i in sorted(strong + weak)]
            log.append(f"{name}: sampled {len(strong)} queries with non-brand traps + {len(weak)} brand-only")
        pr = [(p, build_rows(p, cat, rng, n_tfidf=30, n_rand=0, pool_size=100)) for p in plans]
        df = materialize(pr, cat)
        df.to_parquet(os.path.join(PROCESSED, f"{name}_top100.parquet"), index=False)
        log.append(f"{name}_top100: {df.qid.nunique()} queries, {len(df)} rows")

    log += run_checks(train, pd.read_parquet(os.path.join(PROCESSED, "test_top100.parquet")), qa, split, rng)
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "data_checks.log"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(log) + "\n")
    print("\n".join(log[-40:]))


def run_checks(train, test, qa, split, rng):
    """Section 4 verification checklist. Returns log lines."""
    L = ["", "=== Section 4 checks ==="]
    leak = set(train.qid).isdisjoint(set(test.qid)) and set(split["train"]).isdisjoint(split["test"])
    L.append(f"[{'PASS' if leak else 'FAIL'}] zero leakage: train/test query ids disjoint")
    sizes = test.groupby("qid").size()
    npos = test.groupby("qid").label.sum()
    bad_neg = test[(test.label == 0) & test.apply(lambda r: r.pid in set(qa.loc[r.qid, "answer_ids"]), axis=1)]
    ok = (sizes == 100).all() and (npos == 1).all() and bad_neg.empty
    L.append(f"[{'PASS' if ok else 'FAIL'}] top-100 integrity: {len(sizes)} pools, sizes {sizes.min()}-{sizes.max()}, "
             f"positives/pool {npos.min()}-{npos.max()}, negatives that are answers: {len(bad_neg)}")
    empty = (train.title.str.len() == 0).sum() + (test.title.str.len() == 0).sum()
    L.append(f"[{'PASS' if empty == 0 else 'FAIL'}] product mapping: empty titles {empty}; "
             f"non-empty specs train {(train.specs != '').mean() * 100:.1f}% test {(test.specs != '').mean() * 100:.1f}%")
    hard = pd.concat([train, test])
    hard = hard[hard.tier == "hard"]
    pos_title = pd.concat([train, test]).query("tier == 'pos'").set_index("qid").title
    unchanged = sum(r.title == pos_title.get(r.qid) for _, r in hard.iterrows())
    L.append(f"[{'PASS' if unchanged == 0 else 'FAIL'}] swap validity: {len(hard)} N_hard, {unchanged} identical to P+")
    for split_name, df in [("train", train), ("test", test)]:
        h, s = df[df.tier == "hard"], df[df.tier == "soft"]
        L.append(f"{split_name}: N_hard by type {h.attr_type.value_counts().to_dict()} | source "
                 f"{h.source.value_counts().to_dict()} | N_soft {len(s)} ({s.attr_type.value_counts().to_dict()})")
    L.append("\n=== 10 random (P+, N_soft, N_hard) triplets ===")
    q_ok = [q for q, g in test.groupby("qid") if (g.tier == "hard").any()]
    for q in rng.choice(q_ok, size=min(10, len(q_ok)), replace=False):
        g = test[test.qid == q]
        L.append(f"\nQ{q}: {g['query'].iloc[0][:160]}")
        for tier in ("pos", "soft", "hard"):
            for _, r in g[g.tier == tier].head(2).iterrows():
                tag = f"{r.attr_type}:{r.swap_from}->{r.swap_to} [{r.source}]" if tier != "pos" else ""
                L.append(f"  {tier.upper():<5} {r.title[:110]}  {tag}")
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["products", "pairs"], required=True)
    ap.add_argument("--partial", action="store_true", help="use the part files that exist so far (dev only)")
    args = ap.parse_args()
    if args.stage == "products":
        build_products()
    elif args.stage == "pairs":
        build_pairs(partial=args.partial)


if __name__ == "__main__":
    main()
