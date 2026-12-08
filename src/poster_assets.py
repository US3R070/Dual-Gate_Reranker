"""Poster material from the cached test + heldout scores, for the three plain systems D5, F5 and G5 (no gate
re-weighting, no extra variants): real example queries, the main statistics, and paper-style figures. Nothing is
trained or tuned here; run after evaluate_pools.py has cached the scores.

    python src/poster_assets.py      # writes results/poster/{examples.md, *.csv, fig*.png}

Example rules (every condition must hold for all three seeds, so no example rests on one lucky seed):
  D vs F   a spec-type N_hard sits in D5's top 10 but outside F5's top 10, and F5 keeps P+ in its top 3
  F vs G   F5 keeps P+ in its top 3 while G5 drops it out of the top 10
  D, F, G  a D-vs-F trap whose query also loses P+ from G5's top 3
"""
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from evaluate_pools import (gated_file, load_candidates, paired_difference, per_query_tables, rate,  # noqa: E402
                            run_scores, system_scores)
from train import ROOT  # noqa: E402

POOLS = ["test_top100", "heldout_top100"]
SEEDS = [0, 1, 2]
SPEC_TYPES = ["model", "number", "gender", "team"]
SYSTEMS = ["D5", "F5", "G5"]
SHORT = {"D5": "D", "F5": "F", "G5": "G"}
LABELS = {"D5": "D\nsingle head", "F5": "F\nAND (ours)", "G5": "G\nSUM"}
COLORS = {"D5": "#666666", "F5": "#257de0", "G5": "#f47230"}
PAIRS = [("F5", "D5"), ("F5", "G5")]
METRIC_NAMES = {"ndcg@10": "nDCG@10", "hard_in_top10": "N_hard in top 10", "soft>hard": "soft > hard"}
OUT = ROOT / "results" / "poster"
TOP, SAFE = 3, 10
EXAMPLES_PER_SECTION = 2
TOP_LIST = 20

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#666666", "axes.labelcolor": "#191919", "xtick.color": "#666666",
                     "ytick.color": "#666666", "axes.titlesize": 10, "axes.titleweight": "bold",
                     "savefig.dpi": 300, "savefig.bbox": "tight"})


# ---------------------------------------------------------------- data
def candidate_frame():
    columns = ["qid", "query", "tier", "attr_type", "swap_from", "swap_to", "title"]
    return pd.concat([pd.read_parquet(gated_file(p), columns=columns) for p in POOLS], ignore_index=True)


def seed_ranks(frame, systems):
    """{system: DataFrame (rows x seeds) of 1-based ranks inside each query, ties pessimistic}."""
    ranks = {}
    for system in systems:
        per_seed = {k: frame.assign(s=system_scores(POOLS, system, k)).groupby("qid")["s"]
                    .rank(ascending=False, method="max") for k in SEEDS}
        ranks[system] = pd.DataFrame(per_seed)
    return ranks


def head_logits(code):
    """Seed-averaged rel and gate logits of a two-head run on the pooled candidates."""
    runs = [pd.concat([run_scores(p, code, k) for p in POOLS], ignore_index=True) for k in SEEDS]
    return pd.concat(runs).groupby(level=0)[["rel", "gate"]].mean()


# ---------------------------------------------------------------- example mining
def always(ranks, system, condition):
    return condition(ranks[system]).all(axis=1)


def positive_rank_by_query(frame, ranks, system):
    positive = frame.tier == "pos"
    return ranks[system][positive].set_index(frame.qid[positive])


def d_vs_f_traps(frame, ranks):
    """Spec N_hard rows one model lets into its top 10 and the other keeps out (all seeds), where the model that
    keeps it out still has P+ in its top 3: (rows F5 wins, number of rows D5 wins)."""
    spec_hard = (frame.tier == "hard") & frame.attr_type.isin(SPEC_TYPES)

    def wins(better, worse):
        answer_kept = frame.qid.map((positive_rank_by_query(frame, ranks, better) <= TOP).all(axis=1))
        return (spec_hard & always(ranks, worse, lambda r: r <= SAFE) & always(ranks, better, lambda r: r > SAFE)
                & answer_kept.fillna(False).astype(bool))
    return frame.index[wins("F5", "D5")], int(wins("D5", "F5").sum())


def answer_lost(frame, ranks, system):
    """Queries whose P+ falls outside `system`'s top 3 in every seed."""
    lost = (positive_rank_by_query(frame, ranks, system) > TOP).all(axis=1)
    return set(lost[lost].index)


def f_vs_g_queries(frame, ranks, g_system):
    """Queries whose P+ is in F5's top 3 but outside g_system's top 10 (all seeds), and the reverse count."""
    f_pos, g_pos = (positive_rank_by_query(frame, ranks, s) for s in ("F5", g_system))
    wins = ((f_pos <= TOP).all(axis=1) & (g_pos > SAFE).all(axis=1))
    reverse = ((g_pos <= TOP).all(axis=1) & (f_pos > SAFE).all(axis=1))
    return wins[wins].index, int(reverse.sum())


def distinct_by_type(frame, ranks, hard_rows, per_type):
    """Up to per_type traps per attribute type, largest D5 -> F5 rank jump first, one per query."""
    jump = ranks["F5"].loc[hard_rows].mean(axis=1) - ranks["D5"].loc[hard_rows].mean(axis=1)
    chosen = frame.loc[hard_rows].assign(jump=jump).sort_values("jump", ascending=False)
    chosen = chosen.drop_duplicates("qid")
    return chosen.groupby("attr_type", sort=False).head(per_type).index


# ---------------------------------------------------------------- example text
def mean_rank(ranks, system, row):
    return f"{ranks[system].loc[row].mean():.0f}"


def cell(text, width=80):
    text = str(text).replace("|", "/").replace("\n", " ")
    return text if len(text) <= width else text[:width - 1] + "…"


def query_rows(frame, qid):
    rows = frame[frame.qid == qid]
    soft = rows[rows.tier == "soft"]
    return rows[rows.tier == "pos"].index[0], (soft.index[0] if len(soft) else None)


def hard_row_of(frame, ranks, qid):
    """The query's spec N_hard with the largest D5 -> F5 rank jump (any N_hard if no spec trap exists)."""
    hard = frame[(frame.qid == qid) & (frame.tier == "hard")]
    spec = hard[hard.attr_type.isin(SPEC_TYPES)]
    hard = spec if len(spec) else hard
    jump = ranks["F5"].loc[hard.index].mean(axis=1) - ranks["D5"].loc[hard.index].mean(axis=1)
    return jump.idxmax()


def method_table(ranks, systems, pos_row, soft_row, hard_row):
    """One row per system: rank of P+, of N_soft (if the query has one) and of the trap."""
    columns = ["method", "P+ rank"] + (["N_soft rank"] if soft_row is not None else []) + ["trap rank"]
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for system in systems:
        rows = [pos_row] + ([soft_row] if soft_row is not None else []) + [hard_row]
        values = [mean_rank(ranks, system, r) for r in rows]
        name = SHORT[system]
        lines.append("| " + " | ".join([f"**{name}**" if system == "F5" else name] + values) + " |")
    return lines


def example_block(frame, ranks, systems, hard_row, label):
    """Markdown for one query: what it asks, which product is the answer / trap / related, and a rank table."""
    pos_row, soft_row = query_rows(frame, frame.at[hard_row, "qid"])
    hard = frame.loc[hard_row]
    lines = [f"**{label}** Query: *{cell(frame.at[pos_row, 'query'], 130)}*", "",
             f"- Answer (P+): {cell(frame.at[pos_row, 'title'], 90)}",
             f"- Trap ({hard.attr_type}: {hard.swap_from} → {hard.swap_to}): {cell(hard.title, 90)}"]
    if soft_row is not None:
        lines.append(f"- Related (N_soft): {cell(frame.at[soft_row, 'title'], 90)}")
    return lines + [""] + method_table(ranks, systems, pos_row, soft_row, hard_row) + [""]


TIER_TAGS = {"pos": "**[ANSWER]** ", "hard": "**[TRAP]** ", "soft": "[related] "}


def top_list_block(frame, ranks, systems, qid, size=TOP_LIST):
    """Side-by-side top-`size` lists of one query, one column per system (ordered by mean rank over seeds)."""
    rows = frame[frame.qid == qid]
    columns = []
    for system in systems:
        order = ranks[system].loc[rows.index].mean(axis=1).sort_values(kind="stable").index[:size]
        columns.append([TIER_TAGS.get(frame.at[r, "tier"], "") + cell(frame.at[r, "title"], 55) for r in order])
    query = cell(rows["query"].iloc[0], 110)
    lines = [f"**Top {size} for the query *{query}*** (untagged = look-alike or random product):", "", "| rank | " + " | ".join(SHORT[s] for s in systems) + " |",
             "|---|" + "---|" * len(systems)]
    lines += [f"| {i + 1} | " + " | ".join(column[i] for column in columns) + " |" for i in range(size)]
    return lines + [""]


def intruder_lines(frame, ranks, logits, qid, count=3):
    """The candidates G5 ranks above P+, best first, with G5's head logits."""
    rows = frame[frame.qid == qid]
    order = ranks["G5"].loc[rows.index].mean(axis=1).sort_values().index[:count]
    return [f"  - {cell(frame.at[r, 'title'], 70)} (relevance {logits.at[r, 'rel']:+.1f}, "
            f"gate {logits.at[r, 'gate']:+.1f})" for r in order]


# ---------------------------------------------------------------- statistics
def metric_tables(hard_types, systems):
    candidates = load_candidates(POOLS, hard_types)
    return {(k, s): per_query_tables(candidates, system_scores(POOLS, s, k)) for k in SEEDS for s in systems}


def levels(tables, systems):
    rows = []
    for system in systems:
        for metric in METRIC_NAMES:
            values = [rate(tables[(k, system)][metric]) for k in SEEDS]
            rows.append({"system": system, "metric": metric, "mean": np.mean(values), "std": np.std(values, ddof=1)})
    return pd.DataFrame(rows)


def differences(tables):
    rng = np.random.default_rng(0)
    rows = []
    for a, b in PAIRS:
        for metric in METRIC_NAMES:
            value, low, high, queries = paired_difference(tables, a, b, metric, SEEDS, rng)
            rows.append({"pair": f"{a} − {b}", "metric": metric, "diff": value, "low": low, "high": high,
                         "queries": queries, "significant": low > 0 or high < 0})
    return pd.DataFrame(rows)


def violations_by_type(systems):
    rows = []
    for attr in SPEC_TYPES + ["brand"]:
        candidates = load_candidates(POOLS, [attr])
        for system in systems:
            values = [rate(per_query_tables(candidates, system_scores(POOLS, system, k))["hard_in_top10"]) for k in SEEDS]
            rows.append({"type": attr, "system": system, "mean": np.mean(values), "std": np.std(values, ddof=1)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figures
def save(fig, name):
    fig.savefig(OUT / f"{name}.png")
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)


def style_axis(ax):
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)


def figure_main_metrics(level_table):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
    for ax, metric in zip(axes, METRIC_NAMES):
        table = level_table[level_table.metric == metric].set_index("system").loc[SYSTEMS]
        for i, system in enumerate(SYSTEMS):
            mean, std = table.at[system, "mean"], table.at[system, "std"]
            ax.bar(i, mean, 0.65, yerr=std, color=COLORS[system], edgecolor="white", linewidth=1.5,
                   error_kw={"elinewidth": 1, "ecolor": "#191919", "capsize": 2})
            ax.text(i, mean + std + 0.01, f"{mean:.3f}", ha="center", va="bottom", fontsize=8, color="#191919")
        better = "lower is better" if metric == "hard_in_top10" else "higher is better"
        ax.set_title(f"{METRIC_NAMES[metric]} ({better})")
        ax.set_xticks(range(len(SYSTEMS)), [LABELS[s] for s in SYSTEMS])
        ax.set_ylim(0, (table["mean"] + table["std"]).max() * 1.15)
        style_axis(ax)
    fig.suptitle("Test + heldout (1,013 queries), spec-type traps, mean ± sd over 3 seeds", fontsize=9, y=1.02)
    save(fig, "fig1_main_metrics")


def figure_paired_differences(diff_table):
    pairs = [f"{a} − {b}" for a, b in PAIRS]
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.2), sharey=True)
    for ax, metric in zip(axes, METRIC_NAMES):
        table = diff_table[diff_table.metric == metric].set_index("pair").loc[pairs]
        y = np.arange(len(pairs))[::-1]
        for yi, (_, row) in zip(y, table.iterrows()):
            color = COLORS["F5"] if row.significant else "#9c9c9c"
            ax.plot([row.low * 100, row.high * 100], [yi, yi], color=color, linewidth=2)
            ax.plot(row["diff"] * 100, yi, "o", color=color, markersize=6, markeredgecolor="white", markeredgewidth=1.5)
        ax.axvline(0, color="#666666", linewidth=0.8)
        ax.set_yticks(y, pairs)
        ax.set_ylim(-0.6, len(pairs) - 0.4)
        ax.set_xlabel("difference (pp), 95% query bootstrap")
        ax.set_title(METRIC_NAMES[metric])
        ax.grid(axis="x", color="#e6e6e6", linewidth=0.6)
    fig.suptitle("F minus the other system (blue: interval excludes 0)", fontsize=9, y=1.05)
    save(fig, "fig2_paired_differences")


def figure_violations_by_type(type_table, systems):
    types = SPEC_TYPES + ["brand"]
    width = 0.8 / len(systems)
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    for j, system in enumerate(systems):
        table = type_table[type_table.system == system].set_index("type").loc[types]
        x = np.arange(len(types)) + (j - (len(systems) - 1) / 2) * width
        ax.bar(x, table["mean"] * 100, width * 0.92, yerr=table["std"] * 100, color=COLORS[system],
               edgecolor="white", linewidth=1, label=LABELS[system].replace("\n", " "),
               error_kw={"elinewidth": 0.8, "ecolor": "#191919", "capsize": 1.5})
    ax.set_xticks(range(len(types)), types)
    ax.set_ylabel("N_hard in top 10 (%)  ← better")  # rotated 90° CCW, so ← reads as down
    ax.set_title("Trap leakage by attribute type (brand is not in the main spec-type metric)")
    ax.legend(frameon=False, fontsize=7)
    style_axis(ax)
    save(fig, "fig3_violations_by_type")


def figure_head_logits(frame, logits, code):
    tiers = {"P+": frame.tier == "pos", "N_soft": frame.tier == "soft",
             "N_hard\n(spec)": (frame.tier == "hard") & frame.attr_type.isin(SPEC_TYPES),
             "TF-IDF": frame.tier == "tfidf", "random": frame.tier == "rand"}
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.0), sharey=False)
    for ax, head in zip(axes, ("rel", "gate")):
        data = [logits.loc[mask[mask].index, head].to_numpy() for mask in tiers.values()]
        parts = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=False,
                           medianprops={"color": "#191919", "linewidth": 1.2})
        for patch, name in zip(parts["boxes"], tiers):
            patch.set_facecolor(COLORS["F5"] if name.startswith("N_hard") else "#d9d9d9")
            patch.set_edgecolor("#666666")
        ax.axhline(0, color="#666666", linewidth=0.8, linestyle=":")
        ax.set_xticks(range(1, len(tiers) + 1), list(tiers))
        ax.set_title(f"{code} {'relevance' if head == 'rel' else 'gate'} logit by tier (mean over seeds)")
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
    save(fig, f"fig4_{code}_head_logits")


def figure_trap_ranks(frame, ranks):
    spec_hard = (frame.tier == "hard") & frame.attr_type.isin(SPEC_TYPES)
    bins = np.arange(0.5, 101, 5)
    fig, ax = plt.subplots(figsize=(5.5, 3.0))
    for system in SYSTEMS:
        values = ranks[system][spec_hard].mean(axis=1)
        ax.hist(values, bins=bins, histtype="step", linewidth=2, color=COLORS[system],
                label=f"{SHORT[system]}: {(values <= SAFE).mean():.0%} with mean rank ≤ 10")
    ax.axvline(SAFE + 0.5, color="#666666", linewidth=0.8, linestyle="--")
    ax.set_xlabel("rank of the spec-type trap among 100 candidates (mean over 3 seeds)")
    ax.set_ylabel("traps")
    ax.set_title("Where each system ranks the conflicting twin")
    ax.legend(frameon=False, fontsize=8)
    save(fig, "fig5_trap_rank_histogram")


# ---------------------------------------------------------------- report
GUIDE = """# Poster examples

Numbers come from the frozen test + heldout scores (3 seeds averaged, no retraining). Every example below holds for
all 3 seeds. Generated by `src/poster_assets.py`; re-running it overwrites this file.

## 0. Quick guide

**The task.** A user asks for one specific product. The 100 candidates include a "trap": a near-identical product
that differs in one detail (men's vs women's, model number, team, voltage...). A good system ranks the right product
high and the trap low.

**What a reranker does.** A first search step returns about 100 candidate products for the query. The reranker
scores every candidate against the query and sorts them again; only the top of the new order is shown to the user.
Each section ends with the actual top 20 of one query, so you can see that reordering.

**The products we track**
- **P+**: the correct product.
- **Trap (N_hard)**: looks the same as P+ but has one wrong detail. Should rank low.
- **N_soft**: related but not the right product. Should rank above the trap, but below P+.

**The systems** (all plain, trained as is)
- **D**: one score per product (single head).
- **F**: a relevance score plus a conflict gate that can only *remove* score (AND).
- **G**: the same two parts as F, but the gate *adds* score (SUM).

**The metrics**

| metric | why we use it | good looks like |
|---|---|---|
| nDCG@10 | Overall ranking quality in the top 10. | Higher |
| N_hard in top 10 | How often the trap shows up in the top 10. This is the failure we want to remove. | Lower |
| soft > hard | How often the related product is placed above the trap. Shows whether the system treats "wrong detail" as worse than "loosely related". | Higher |
| Rank (in the examples) | Position among 100 candidates. | 1 is best for P+; a large number is best for the trap |
"""


def percent_cell(values, metric):
    text = f"{values.at[metric, 'diff'] * 100:+.1f} pp"
    return f"**{text}**" if values.at[metric, "significant"] else text


def levels_section(level_table):
    wide = level_table.pivot(index="system", columns="metric", values="mean").loc[SYSTEMS, list(METRIC_NAMES)]
    lines = ["## 1. Overall results", "", "| system | nDCG@10 ↑ | N_hard in top 10 ↓ | soft > hard ↑ |", "|---|---|---|---|"]
    lines += [f"| {SHORT[s]} | {r['ndcg@10']:.3f} | {r['hard_in_top10']:.3f} | {r['soft>hard']:.3f} |"
              for s, r in wide.iterrows()]
    return lines


def differences_section(diff_table):
    lines = ["", "**F minus the other system** (bold = 95% bootstrap interval excludes 0, so the difference is reliable)",
             "", "| vs | nDCG@10 | N_hard in top 10 | soft > hard |", "|---|---|---|---|"]
    for pair, rows in diff_table.groupby("pair", sort=False):
        values = rows.set_index("metric")
        lines.append(f"| {SHORT[pair[-2:]]} | " + " | ".join(percent_cell(values, m) for m in METRIC_NAMES) + " |")
    return lines


def counts_section(counts):
    lines = ["", "**Win counts** (queries where the two systems clearly disagree, same on all 3 seeds)", "",
             "| case | F better | other better |", "|---|---|---|"]
    return lines + [f"| {name} | {wins} | {losses} |" for name, wins, losses in counts]


def figures_section():
    names = ["fig1_main_metrics", "fig2_paired_differences", "fig3_violations_by_type", "fig4_F5_head_logits",
             "fig5_trap_rank_histogram"]
    return ["", "## 2. Figures (PNG and PDF next to this file)", ""] + [f"![{n}]({n}.png)" for n in names]


def d_vs_f_section(frame, ranks, rows):
    lines = ["", "## 3. D vs F: F pushes the trap out", "",
             "**Why:** D gives each product one number, so a trap with one wrong word still looks almost identical to "
             "the answer. F's gate catches the conflict.", "",
             "**Result:** the answer stays at the top and the trap drops far below.", ""]
    for i, row in enumerate(rows, 1):
        lines += example_block(frame, ranks, ["D5", "F5"], row, f"Example {i}.")
    return lines + top_list_block(frame, ranks, ["D5", "F5"], frame.at[rows[0], "qid"])


def f_vs_g_section(frame, ranks, queries, logits):
    lines = ["", "## 4. F vs G: SUM promotes irrelevant products", "",
             "**Why:** in G the gate *adds* score. A product with no conflict gets a boost even if it has little to do "
             "with the query, so it can overtake the real answer. In F the gate can only subtract.", "",
             "**Result:** with G the answer falls from the top to far down the list.", ""]
    for i, qid in enumerate(queries, 1):
        lines += example_block(frame, ranks, ["F5", "G5"], hard_row_of(frame, ranks, qid), f"Example {i}.")
        lines += ["What G ranks above the answer (low relevance, but the gate is wide open):", ""]
        lines += intruder_lines(frame, ranks, logits, qid) + [""]
    return lines + top_list_block(frame, ranks, ["F5", "G5"], queries[0])


def all_three_section(frame, ranks, rows):
    lines = ["", "## 5. D, F and G on one query", "",
             "**Why:** to see all three side by side on the same query.", "",
             "**Result:** only F both keeps the trap out of the top 10 and keeps the answer in the top 3.", ""]
    for row in rows:
        lines += example_block(frame, ranks, SYSTEMS, row, "Example.")
    return lines + top_list_block(frame, ranks, SYSTEMS, frame.at[rows[0], "qid"])


def write_report(lines):
    (OUT / "examples.md").write_text(GUIDE + "\n" + "\n".join(lines) + "\n", encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    frame = candidate_frame()
    ranks = seed_ranks(frame, SYSTEMS)

    caught, d_reverse = d_vs_f_traps(frame, ranks)
    g_wins, g_reverse = f_vs_g_queries(frame, ranks, "G5")
    triple_rows = [r for r in caught if frame.at[r, "qid"] in answer_lost(frame, ranks, "G5")]
    counts = [("D vs F: trap in the top 10 of only one", len(caught), d_reverse),
              ("G vs F: answer in the top 3 of one, outside the top 10 of the other", len(g_wins), g_reverse)]

    d_vs_f_rows = list(distinct_by_type(frame, ranks, caught, per_type=1))[:EXAMPLES_PER_SECTION]
    g_queries = sorted(g_wins, key=lambda q: -positive_rank_by_query(frame, ranks, "G5").loc[q].mean())
    all_three_rows = list(distinct_by_type(frame, ranks, triple_rows, per_type=1))[:1]

    spec_tables = metric_tables(SPEC_TYPES, SYSTEMS)
    level_table, diff_table = levels(spec_tables, SYSTEMS), differences(spec_tables)
    type_table = violations_by_type(SYSTEMS)

    figure_main_metrics(level_table)
    figure_paired_differences(diff_table)
    figure_violations_by_type(type_table, SYSTEMS)
    figure_head_logits(frame, head_logits("F5"), "F5")
    figure_trap_ranks(frame, ranks)

    for name, table in (("stats_levels", level_table), ("stats_differences", diff_table),
                        ("stats_violations_by_type", type_table)):
        table.to_csv(OUT / f"{name}.csv", index=False)

    write_report(levels_section(level_table) + differences_section(diff_table) + counts_section(counts)
                 + figures_section() + d_vs_f_section(frame, ranks, d_vs_f_rows)
                 + f_vs_g_section(frame, ranks, g_queries[:EXAMPLES_PER_SECTION], head_logits("G5"))
                 + all_three_section(frame, ranks, all_three_rows))
    print(f"wrote {OUT}")
    for name, wins, losses in counts:
        print(f"  {name}: {wins} vs {losses}")


if __name__ == "__main__":
    main()
