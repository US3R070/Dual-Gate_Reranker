# Dual-Gate Reranker for Near-Miss Product Search

COMP 576 / ELEC 576 (Introduction to Deep Learning) final project, Rice University, Fall 2026.

## Summary

- **Problem.** A search reranker often puts a "near-miss" product near the top. A near-miss looks almost the same as
  the right product but has one wrong spec. An example is an HP 63 ink cartridge for a query about HP 67. The wrong
  cartridge does not fit the printer, so it is useless to the shopper.
- **Method.** We give a small reranker two output heads. A relevance head asks "is this the right kind of product?".
  A constraint gate asks "are the hard specs met?". The final score is relevance × gate, so a failed gate vetoes the
  product.
- **Result.** On 1,013 held-out queries, the gate cuts wrong-spec products in the top 10 from 19.0% to 10.6%. The
  change in overall ranking quality (nDCG@10, −1.2 points) is not statistically significant.
- **Fusion.** We also compared multiplying the two heads (AND) with adding them (SUM). AND is better at every matched
  operating point.

The poster is in `results/poster.pdf` (source: `results/poster.pptx`).

## Background: what a reranker does

A product search runs in two steps:

1. A fast retrieval step finds about 100 candidate products for the query.
2. A **reranker** scores each candidate against the query and sorts the list again. The shopper sees only the top few.

This project uses a **cross-encoder** reranker. A cross-encoder reads the query and the product text together as one
input, so every query word can attend to every product word. We start from `cross-encoder/ms-marco-MiniLM-L-6-v2`
[2, 3], a 6-layer model with 22.7M parameters, already trained for passage ranking.

The input for one candidate is:

```text
[CLS] query [SEP] title | Brand: ... | Specs: ... | Compatible: ... [SEP]
```

## The problem: one score cannot say "similar but incompatible"

A standard reranker gives each product one relevance score. "HP 63 Tri-color Ink Cartridge" shares almost every word
with "HP 67 ink cartridge", so its relevance score is high. One score has no separate way to express "this matches
the topic, but one required spec is wrong". Recent work makes the same point for e-commerce rerankers [1].

## Method: a dual-gate reranker

```text
query + product text
        │
  MiniLM-L6 cross-encoder (6 Transformer layers)
        │  [CLS] vector (384 numbers)
   ┌────┴──────────────────────┐
relevance head r          constraint gate c
"right product?"          "hard specs met?"
   └────┬──────────────────────┘
   score = r × c        (c ≈ 0 vetoes the product)
```

- **Relevance head.** It is the pretrained MS MARCO output layer. It reads the pooled `[CLS]` vector.
- **Constraint gate.** It is one new linear layer (385 parameters). It reads the `[CLS]` hidden state after a fixed
  ZCA whitening [6]. Section "What each version taught us" explains why the whitening is necessary.
- **AND fusion.** The final log score is log r + log c. Each term is at most 0. So a high relevance score cannot buy
  back a closed gate, and an open gate cannot raise an irrelevant product. This is the idea of a product of experts
  [7].
- **Training.** Each head owns its own loss terms:
  - The relevance head learns "correct product and related product above random products". It never compares the
    twin with the correct product.
  - The gate learns the conflict labels. It also owns the order "correct product and related product above the
    twin" on the final score.
  - The gate trains alone for 600 steps before the full model trains (linear probing, then fine-tuning [5]).

## Data

We use the Amazon part of STaRK [4], a product search benchmark. Its catalogue is sports and outdoors products. We
use STaRK's official train / val / test split, so no test query appears in training.

Each evaluation query gets a fixed pool of **100 candidates**:

| Candidate type | What it is | Where it ranks in a good system |
|---|---|---|
| Correct product | STaRK's ground-truth answer | Top |
| Related product (N_soft) | Same team, model or brand, but a different kind of product | Below the correct product |
| Wrong-spec twin (N_hard) | A copy of the correct product with one spec swapped | Below the related product |
| Distractors | Products found by TF-IDF word overlap, plus random products | Low |

How we built the training signal:

- **Twins.** We copy the correct product and swap one spec type: model, number (sizes, volts), gender, team or brand.
  Some twins are real catalogue products. Most are synthetic text copies.
- **Gate labels.** A rule compares each product title with the specs that the query names. The rule writes "conflict",
  "no conflict" or "unknown". No person labelled the data.
- **Multi-variant rows.** We added 570 rows for products that list several models or sizes ("P320/P250"). They teach
  the gate that a listing that includes the queried model is not a conflict.

| Split | Queries | Use |
|---|---|---|
| Train | 5,910 | Training (60,103 query-product rows) |
| Val | 200 | Model and setting choices |
| Test | 500 | Final evaluation, read once |
| Held-out | 513 | Final evaluation, built from unused STaRK queries for extra power |

The main constraint metrics count only the spec-type twins (model, number, gender, team). Brand twins are easy for
every model (about 95% correct), so they cannot separate the systems. We report brand separately.

## The four systems

Every pair of systems differs in one factor only. All systems use the same data, settings and 3 random seeds.

| Code | Architecture | What it tests |
|---|---|---|
| Dveto | One score head, trained on the ranking order | Plain "encoder + one score" baseline |
| D5 | One score head, plus a gate probe that is trained but never scores | Same labels as F5, without the AND |
| **F5** | **Two heads, AND fusion: r × c** | **Proposed model** |
| G5 | Two heads, SUM fusion: σ(z_rel + z_gate) | Same as F5, but adds instead of multiplies |

## Results

All numbers are on test + held-out (1,013 queries), spec-type twins, mean of 3 seeds.

**Metrics**

- **nDCG@10**: overall ranking quality of the top 10 (higher is better).
- **Twins in top 10**: share of wrong-spec twins that reach the top 10 (lower is better).
- **Soft > hard**: share of pairs where the related product ranks above the twin (higher is better).

| System | nDCG@10 | Twins in top 10 | Soft > hard |
|---|---|---|---|
| Dveto | 0.617 | 20.7% | 0.809 |
| D5 | 0.612 | 19.0% | 0.820 |
| **F5 (ours)** | 0.600 | **10.6%** | 0.880 |
| G5 (SUM, trained weight) | 0.473 | 7.0% | 0.927 |

**F5 vs D5** (paired difference, 95% query-bootstrap interval):

| Metric | Difference | Interval | Significant |
|---|---|---|---|
| Twins in top 10 | −8.4 points | [−11.3, −5.5] | Yes |
| Soft > hard | +6.0 points | [+2.8, +9.3] | Yes |
| nDCG@10 | −1.2 points | [−2.6, +0.1] | No |

**AND vs SUM.** At its trained weight, G5 lets fewer twins through, but its nDCG@10 drops by 12.7 points. A fair
comparison changes the gate weight of G5 until one metric matches F5:

- At equal twin rate, F5 has +5.9 points nDCG@10 (interval [+4.2, +7.5]).
- At equal nDCG@10, F5 lets 7.7 points fewer twins through (interval [−10.4, −5.2]).

The reason: in a sum, an open gate adds score to irrelevant products and lifts them above the correct one. In the
product, the gate can only remove score.

**By spec type** (twins in top 10, D5 → F5): model 46.7% → 20.4%, number 33.3% → 20.3%, gender 11.2% → 7.2%, team
5.1% → 3.3%, brand 10.2% → 7.7%. The gate helps most on model numbers and numeric specs.

## What each version taught us

The final model is the fifth design. Each earlier version failed for a reason that we measured.

| Version | What we tried | What happened | Lesson |
|---|---|---|---|
| v1-v2 | Two heads, one shared ranking loss | The gate became a copy of the relevance head (correlation 0.999) | Each head needs its own loss |
| v3 | Gate trained on its own conflict labels, reading the pooled `[CLS]` | Gate AUC 0.48 (chance level) | Inside one query, the pooled `[CLS]` varies along almost one direction, so the gate saw no signal |
| v4 | Gate reads a whitened `[CLS]` | Independent heads (correlation −0.06), twins −9 points | Whitening gives the gate its own signal |
| v4 | A floor on the gate at inference, to recover nDCG | Same trade-off curve, no free gain | The cost must be fixed through gate quality |
| v5 | Model-number labels and multi-variant rows | nDCG +1.5 points on val, false vetoes unchanged | Partial success |
| v5 | AND vs SUM with the same two heads | AND wins at every matched point | The product fusion matters |

`EXPERIMENT_LOG.md` has the full record of every round, with its hypothesis, the expected effect and the measured
result.

## Conclusion

1. **One score is not enough.** A single head trained on the same labels still lets 19% of wrong-spec twins into the
   top 10.
2. **A separately trained gate fixes most of it.** Multiplying by the gate cuts this to 10.6%. The nDCG@10 cost is
   not significant.
3. **AND, not SUM.** With the same two heads, the product keeps 5.9 more nDCG@10 points at an equal twin rate.

**Limitations**

- **False vetoes.** On val, the gate closes on 15.7% of correct products, and on 31.9% of queries that name a model.
- **Where the gain comes from.** D5's own gate probe, used as a gate at test time, performs about as well as F5. So
  the gain comes from gating with a separately trained signal, not from the two-head architecture alone.
- **Operating point.** If we lower F5's gate weight to 0.5, F5 lands almost on D5's point. F5's advantage is that
  it can reach a much stricter point at a small cost.
- **Synthetic twins.** Only 39 test queries have real-catalogue twins. That is too few to test real twins alone.
- **World knowledge.** In hand-built probes, the gate missed incompatibilities that the title does not state, for
  example Lightning vs USB-C.

**Next steps:** reduce false vetoes on multi-model listings, and test on real near-miss pairs.

## Repository layout

```text
COMP_576_Final/
├── README.md              This file
├── EXPERIMENT_LOG.md      Full plan and v1-v5 experiment log
├── requirements.txt
├── src/
│   ├── prepare_data.py        Build the product table, twins, train pairs and top-100 pools
│   ├── conflict_labels.py     Rule-based gate labels -> data/processed/*_gated.parquet
│   ├── variant_augment.py     Multi-variant gate rows for the train split
│   ├── build_heldout_pool.py  The 513-query held-out pool
│   ├── models.py              Single-head and dual-gate models
│   ├── losses.py              Ranking and gate losses
│   ├── experiments.py         The four systems (Dveto, D5, F5, G5) and shared settings
│   ├── ranking_data.py        Per-query batching
│   ├── ranking_metrics.py     Validation metrics
│   ├── train.py               Train one system and seed
│   ├── run_grid.py            Train all systems x seeds (resumable)
│   ├── evaluate_pools.py      Test metrics and paired bootstrap
│   ├── poster_assets.py       Poster statistics and figures (fig1, fig3)
│   └── smoke_test.py          Fast environment and pipeline check
├── data/
│   ├── raw/               STaRK files and product table (not in git)
│   └── processed/         Train pairs and top-100 pools (not in git)
├── checkpoints/           Final models: Dveto, D5, F5, G5 x 3 seeds (not in git)
└── results/
    ├── poster.pptx, poster.pdf
    ├── poster/            Poster figures and CSV tables
    ├── scores/            Cached model scores on val / test / held-out
    ├── train_logs/        Per-epoch training logs
    └── *.log              Data checks and the one-time test outputs
```

`results/poster/` also holds `fig6_and_vs_sum_frontier.*` and `fig_model_*.svg`. Scripts outside `src/` made these
files. The HP 67 example on the poster is a hand-built query, not a STaRK query. Its script is not in this repo.

## How to run

**Environment.** Python with a CUDA build of PyTorch. We used an RTX 5060 (8 GB) laptop GPU. The `.venv` uses
`--system-site-packages` to reuse the base PyTorch install.

```powershell
pip install -r requirements.txt
```

**Steps** (from the repo root):

1. Check the setup (about 20 s):
   `.venv\Scripts\python.exe src\smoke_test.py`
2. Build the product table from the STaRK knowledge base. This step is one-time and takes about 1.5 h:
   `.venv\Scripts\python.exe src\prepare_data.py --stage products`
3. Build the train pairs and the val / test pools (about 3 min):
   `.venv\Scripts\python.exe src\prepare_data.py --stage pairs`
4. Build the held-out pool:
   `.venv\Scripts\python.exe src\build_heldout_pool.py`
5. Write the gate labels, then add the multi-variant rows:
   `.venv\Scripts\python.exe src\conflict_labels.py`
   `.venv\Scripts\python.exe src\variant_augment.py`
6. Train all systems with 3 seeds. Each run takes about 10-20 min:
   `.venv\Scripts\python.exe src\run_grid.py`
7. Evaluate on test + held-out, spec-type twins:
   `.venv\Scripts\python.exe src\evaluate_pools.py --pools test_top100 heldout_top100 --experiments F5 G5 D5 D5p Dveto --pairs F5:D5 F5:G5 D5p:D5 F5:Dveto --hard-types model number gender team`
8. Make the poster statistics and figures:
   `.venv\Scripts\python.exe src\poster_assets.py`

## References

1. W. Shen et al., "Requirement–Evidence Alignment for Compositional E-Commerce Queries," arXiv:2608.02500, 2026.
2. R. Nogueira and K. Cho, "Passage Re-ranking with BERT," arXiv:1901.04085, 2019.
3. W. Wang et al., "MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained
   Transformers," NeurIPS, 2020.
4. S. Wu et al., "STaRK: Benchmarking LLM Retrieval on Textual and Relational Knowledge Bases," NeurIPS Datasets and
   Benchmarks Track, 2024.
5. A. Kumar et al., "Fine-Tuning can Distort Pretrained Features and Underperform Out-of-Distribution," ICLR, 2022.
6. A. Kessy, A. Lewin, and K. Strimmer, "Optimal Whitening and Decorrelation," The American Statistician, 72(4),
   309–314, 2018.
7. G. E. Hinton, "Training Products of Experts by Minimizing Contrastive Divergence," Neural Computation, 14(8),
   1771–1800, 2002.
