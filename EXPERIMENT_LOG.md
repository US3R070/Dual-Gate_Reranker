# Experiment log: Dual-Gate Reranker (COMP 576)

This file is the full working record of the project: the original plan (sections 1-5), every training round
(v1-v5) with its hypothesis and result, and the implementation notes. For a short overview, read README.md.
Sections 1-5 are the plan as written at the start. Some details changed later. The v1-v5 entries in Phase 2
record what was done.

---

## 1. Project Starting Point & Core Concept

### 1.1 Problem Statement
Small Cross-Encoder rerankers suffer from **lexical overlap bias**: they treat all matching words equally. For example, given the query *"iPhone 18 Pro phone case"*, a standard reranker often ranks an *"iPhone 18 Plus phone case"* (physically unusable) higher than an *"iPhone 18 Pro charger"* (compatible accessory) simply because *"phone case"* overlaps.

### 1.2 Core Solution (Zero-Annotation Dual-Gate Reranker)
* **Backbone Model:** `cross-encoder/ms-marco-MiniLM-L-6-v2` (22.7M parameters, pre-trained on MS MARCO).
* **Input Format (Sequential Cross-Encoder):**
  `[CLS] {Query} [SEP] {Title} | Brand: {Brand} | Specs: {Specs} | Compatible: {Compatible} [SEP]` (`max_length = 256`).
* **Architectural Change (Dual-Gate Output):**
  Replace the single classification head with two sigmoid heads operating on the `[CLS]` embedding $h$:
  1. **Relevance Head:** $s_{rel} = \sigma(W_{rel} h + b_{rel}) \in (0, 1)$ — scores general topic/category match.
  2. **Hard-Constraint Gate:** $s_{gate} = \sigma(W_{gate} h + b_{gate}) \in (0, 1)$ — scores strict compatibility (device model, connector type, core specs).
  3. **Final Score:** $\text{Score}(q, d) = s_{rel} \times s_{gate}$ (differentiable logical-AND gate).
* **Dataset (`snap-stanford/stark` — STARK-Amazon):**
  * **CRITICAL DATA NOTE:** The Hugging Face QA table only contains text queries and integer `answer_ids`. The actual product attributes (`title`, `brand`, `details`, `description`) live in the **Semi-Structured Knowledge Base (`skb/amazon/processed.zip` -> `node_info.pkl`)**, accessed via the `stark-qa` Python package (`load_qa("amazon")` and `load_skb("amazon", download_processed=True)`).
  * Use STARK's official `qa_dataset.get_idx_split()` (~7,000–8,000 train queries, 500 sampled test queries) to guarantee zero train/test leakage.
* **No Vector DB (Static Top-100 Simulation):**
  Instead of running FAISS/Milvus, pre-build a static `data/processed/test_top100.parquet` where each of the 500 test queries has a fixed pool of **100 candidates**:
  * `1` Ground-truth positive ($P^+$)
  * `~30` High lexical-overlap distractors (retrieved via `scikit-learn` TF-IDF on product titles)
  * `~5` Synthetic constraint traps ($N_{soft}$ and $N_{hard}$)
  * `~64` Random products from the same broad category

---

## 2. Directory Structure (Keep It Simple & Flat)

Create and strictly follow this exact directory layout so every artifact has one obvious place:

```text
COMP_576_Final/
├── README.md                 # Short overview: problem, method, results, how to run
├── EXPERIMENT_LOG.md         # This file: plan + experiment log (v1-v5)
├── requirements.txt          # Minimal Python dependencies
├── data/
│   ├── raw/                  # Cached STARK-Amazon QA & SKB files (gitignored)
│   └── processed/            # train_pairs / val / test / heldout top-100 (+ *_gated with gate labels)
├── src/
│   │   # 1. data and augmentation
│   ├── prepare_data.py       # Parse STARK, synthesize N_soft/N_hard, build train pairs and Top-100 pools
│   ├── conflict_labels.py    # Automatic gate labels (team/gender/number/brand/model) -> *_gated.parquet
│   ├── variant_augment.py    # Gate-only multi-variant rows appended to train_pairs_gated
│   ├── build_heldout_pool.py # Second held-out top-100 pool (heldout_top100) for soft>hard power
│   │   # 2. model training
│   ├── models.py             # Single head & DualGateMiniLM (whitened gate; AND / SUM / probe readout), PairScorer
│   ├── losses.py             # Veto order, relevance-head order, gate BCE, gate-owned veto (product / sum)
│   ├── experiments.py        # The four systems Dveto / D5 / F5 / G5 + shared TrainingSettings
│   ├── ranking_data.py       # Per-query candidate loading and batching
│   ├── ranking_metrics.py    # Validation metrics: nDCG@10, Hit@5, tier win-rates, head checks
│   ├── train.py              # Train one system (--experiment F5 --seed N)
│   ├── run_grid.py           # Train systems x seeds, resumable
│   │   # 3. checks
│   ├── smoke_test.py         # Fast end-to-end environment & pipeline check (11 checks)
│   │   # 4. experiments and analysis
│   ├── evaluate_pools.py     # Levels + seed-averaged paired bootstrap on test/heldout pools (score cache)
│   └── poster_assets.py      # Plain D5 / F5 / G5 only: example queries, statistics and figures -> results/poster/
├── checkpoints/              # <code>_seed<N>/model.pt + config.json for Dveto, D5, F5, G5 (gitignored)
└── results/
    ├── train_logs/           # <code>_seed<N>.jsonl per-epoch logs, grid_v5.log
    ├── scores/               # Cached val/test/heldout scores per run (score, rel, gate)
    ├── poster/               # Poster figures: fig1/3/6 (png/pdf), fig_model_1-3 (svg), CSV tables
    ├── poster.pptx, poster.pdf  # Final poster
    └── *.log                 # data checks, heldout build, one-shot v5 test outputs
```

Repo cleanup (2026-12-04): the v1-v4 code paths (systems A-G, D3/F3/F3J, F4/D4; BCE, tiered and auxiliary
objectives; un-whitened gate) were removed from `src/`; the final systems' checkpoints reproduce their cached
scores to <2e-5. Superseded checkpoints, logs, val score caches, `data/processed/archive_v4` and a copy of the
pre-cleanup `src/` and this file were moved to `../_archive_repo_cleanup/` (outside the repo); that archive was
removed on 2026-12-07, so v1-v4 can no longer be rerun (their results are kept in the log below). Architecture keys
were renamed: `dual-product-wcls` -> `dual-product`, `dual-sum-wcls` -> `dual-sum`, `single+wprobe` ->
`single+probe` (always the whitened gate); older checkpoints' config.json files keep the old names.

---

## 3. Step-by-Step Experiment Pipeline

### Phase 0: Environment Setup & Validation Test Run (Do This First)
* Install `torch`, `transformers`, `stark-qa`, `scikit-learn`, `pandas`, `pyarrow`, `tqdm`.
* Run `src/smoke_test.py` (see Section 5) to confirm GPU/CPU availability, STARK SKB download/mapping, and Dual-Gate forward/backward pass.

### Phase 1: Data Processing & Counterfactual Synthesis (`src/prepare_data.py`)
1. Load STARK-Amazon QA and SKB (`node_info`). Filter for queries/products containing explicit structured attributes (device models like `iPhone 15 Pro/Plus`, connectors like `Lightning/USB-C`, specs like `15W/20W`, categories like `Case/Charger`).
2. Counterfactual Perturbation (Zero Human Labeling): For each training query's true match $P^+$, swap structured fields to generate two negative tiers:
   * Soft Negative ($N_{soft}$): Keep hard compatibility intact, swap category or secondary spec (e.g., iPhone 15 Pro charger for an iPhone 15 Pro case query).
   * Hard Negative ($N_{hard}$): Keep category/spec intact, swap hard compatibility (e.g., iPhone 15 Plus case).
3. Save `data/processed/train_pairs.parquet` (~8,000 queries) and `data/processed/test_top100.parquet` (500 queries × 100 candidates = 50,000 rows).

### Phase 2: Controlled Ablation Training (`src/models.py` & `src/train.py`)
The original Stage 3 -> Stage 4 step changed architecture-adjacent training data AND loss at once, so it
could not show whether gains come from the dual gate or from the counterfactual negatives. The ablation
is therefore a grid where every comparison differs in exactly one factor. All runs are evaluated on the
same `test_top100.parquet`.

| Code | Architecture | Training data | Loss | Role |
|---|---|---|---|---|
| A | single head, no training | - | - | Raw baseline (old Stage 1) |
| B | single head | standard (P+, TF-IDF, random) | BCE | Standard fine-tune (old Stage 2) |
| C | dual, product fusion | standard | BCE | Architecture only (old Stage 3) |
| **D** | **single head** | **counterfactual (+ N_soft, N_hard)** | **tiered margin** | **Key control: same data/loss as F** |
| E | dual, product fusion | counterfactual | tiered margin | Dual gate without per-head supervision |
| F | dual, product fusion | counterfactual | tiered margin + per-head auxiliary | Full proposed model (old Stage 4) |
| **G** | **dual, additive fusion** (z_rel + z_gate) | counterfactual | tiered margin + per-head auxiliary | **Fusion control: AND vs compensation** |

Comparisons and the question each answers:
* B vs D: effect of counterfactual data + tiered loss alone.
* **D vs F: architecture effect with data and loss held fixed (main evidence).**
* E vs F: whether the auxiliary loss makes the two heads specialise.
* **F vs G: whether the multiplicative AND matters, beyond having two supervised heads.**
  In log space product fusion is log σ(z_rel) + log σ(z_gate); log σ(z) is capped at 0, so high
  relevance cannot buy back a closed gate. Additive fusion lets z_rel grow without bound and compensate.
* B vs C: expected ≈ equal (two heads without a reason to specialise collapse to one relevance signal).

Hypotheses stated up front: F > D, F > G, E < F, B ≈ C. If D ≈ F, the gain is from data/loss and the
remaining dual-gate benefit is interpretability; report it honestly.

Loss design:
* Tier order: Score(P+) > Score(N_soft) > Score(N_hard) > Score(N_random); TF-IDF distractors share the
  random tier. N_hard stays above random (same category, partly relevant), but always below N_soft.
* Tiered margin is computed on **log score** (product fusion becomes a sum; healthier gradients than
  margins in (0,1) probability space). Δ_hard > Δ_soft, in log units.
* Per-head auxiliary loss (F, G) uses *relative* hinge constraints on head logits, never absolute targets,
  so the gate is lowered for N_hard but not driven to 0 (which would break hard > random), weight 0.5:
  gate: z_gate(P+) > z_gate(N_hard), z_gate(N_soft) > z_gate(N_hard);
  relevance: z_rel(N_hard) > z_rel(N_soft), z_rel(P+) > z_rel(N_soft), z_rel(N_hard) > z_rel(random).
  The heads deliberately disagree on (N_soft, N_hard); this opposite pair is what forces two different
  directions. The gate is not supervised on random products (their constraint status is unknown).
* v1 lesson (2026-12-02, 2 epochs, gate-only aux rules): the gate rules matched the main ranking order, so
  F/G's gate became a rescaled copy of the relevance head (identical AUCs), E's gate learned the inverse, and
  gate logits stayed in ~[0.1, 1.3] (no veto power). D-G all reached val soft>hard ≈ 0.64. Outputs archived in
  `checkpoints/_v1_2epoch/` and `results/train_logs/_v1_2epoch/`.
* v2 lesson (2026-12-02, 5 epochs, opposite rel/gate pair above, gate LR 1e-3): the gate gained range
  (logits ~-3..+2.6) but F/G's gate was still a relevance copy (val corr(z_rel, z_gate) = 0.999,
  z_gate ~ 2.2 z_rel + 3.1); rel lost its hard>soft rule; F was below D on soft>hard (-5.4 pp, query
  bootstrap CI [-9.4, -2.5]). Every gate signal agreed with the relevance order and hard>rand forbade a real
  veto. P+ vs its hard twin was already 100% for all models, so the encoder does see the attribute.
  Archived in `checkpoints/_v2_5epoch/` and `results/train_logs/_v2_5epoch/`.

v3 design (2026-12-02): the gate is a **conflict detector**, the relevance head is constraint-blind.
* `src/conflict_labels.py` labels every candidate (`*_gated.parquet`, column `gate_label`): does the title
  (team, gender, number) or brand field contradict an attribute the query names? 1 no conflict, 0 conflict,
  -1 unknown (model tokens, queries without trap rows). P+ = 1, N_hard = 0. Irrelevant products that name no
  team/gender/size get 1: "open gate, low relevance" rows that a relevance copy cannot fit.
* Gate: class-balanced BCE on its logit (`gate:bce`). Relevance head: pos>soft, pos>rand, hard>rand,
  soft>rand on its logit; it never compares N_hard with P+ or N_soft (that difference belongs to the gate).
* Veto order on the final score (D3, F3J): pos>soft, soft>hard, pos>hard, pos>rand, soft>rand; **no
  hard>rand**, so a constraint violation may sink to the random level.
* Grid (`experiments.CURRENT_GRID`, 3 epochs): D3 = single score head + conflict probe head that never
  scores (same labels, no AND); F3 = product fusion, each head only on its own loss, no final-score loss;
  F3J = F3 plus the veto order on the final score (does joint training re-collapse the heads?). F3 has no
  fusion-dependent loss, so the sum-fusion control (old G) is read from the same weights (`sum:*` metrics).
* Success checks (val, logged per epoch): corr_rel_gate within query < 0.3; gate open on pos/soft/no-conflict
  random, closed on N_hard; twin_gap_rel small and twin_gap_gate large; F3 soft>hard above D3.
* v3 lesson (2026-12-02, seed 0, 3 epochs): D3 soft>hard 0.797 vs v2 D 0.688 (+10.9 pp, query bootstrap CI
  [5.9, 16.7]), N_hard in top-10 15.7% vs 27.2%, nDCG -2.3 pp (n.s.). F3 failed: gate AUC 0.48, gate:bce stuck
  at 0.625 from epoch 1, corr 1.000, soft>hard 0.30. F3J re-collapsed (corr 0.999). Measured cause: within a
  query the pooled [CLS] is ~1-dimensional (99.5-99.8% of variance on one direction, participation ratio 1.0,
  at init and after training; CLS hidden PR 1.1-1.6, token mean PR 1.8-2.7). A standardised linear probe on
  the same pooled features reaches AUC 0.875 (D3 encoder), so the information exists in low-variance
  directions that a gradient-trained head does not reach. Outputs: `checkpoints/D3|F3|F3J_seed0`.

v4 protocol (agreed 2026-12-02). Loop: see the problem -> hypothesise a fix -> state the expected effect ->
train -> compare with the expectation (if not met, diagnose and go back) -> record confirmed causes here ->
only then the real runs. Prefer common causes and mainstream fixes; the goal stays the thesis question:
does the dual-gate AND judge specs/compatibility better than a single head given the same information?
* Problems considered (all common, none exotic): P1 shared-representation collapse of multiple heads
  (multi-task interference, non-identifiable product split); P2 anisotropic embeddings (variance on few
  directions); P3 a small-init new head on a low-LR backbone cannot shape the encoder (LP-FT motivation);
  P4 confounded comparisons (several changes at once, one seed, 76 val queries with traps).
* Step 1, frozen-feature test (encoder fixed, only a gate head trained on gate_label): encoders init and F3;
  inputs pooled / CLS hidden / token mean; preprocessing raw / standardise / LayerNorm / whitening;
  optimisers = training-matched AdamW, 10x LR + 5x steps, L-BFGS (linear optimum). Decision rules:
  raw+Adam fails but L-BFGS or normalised input works -> conditioning (P2), use S1; larger LR alone works ->
  budget/init only; pooled always fails but token mean / CLS works -> pooler drops it, use S2; nothing works on
  init features -> the encoder must learn it, use S2 + S3 with a trainable gate path.
* Fixes (mainstream only, pick the minimal set the test supports): S1 normalise the new head's input
  (LayerNorm / standardisation / whitening); S2 a separate representation path per head (own pooling,
  LoRA/adapter if needed; MMoE/PLE-style towers); S3 LP-FT warm-up of the gate before joint training; S4
  per-head supervision with stop-gradient (v3). Gradient-surgery methods (PCGrad, GradNorm) only as a fallback.
* Gate before any thesis comparison (val): corr_rel_gate < 0.3, gate_auc >= 0.85, twin_gap_rel small and
  twin_gap_gate large. Runs that fail this gate do not test the AND and are not compared on ranking.
* Thesis comparison: AND model vs a single-head control with the same labels and the same extra parameters
  and representation path (capacity-matched); AND vs SUM read from the same weights; D3-noprobe (veto order
  only) to split D3's gain. 3 seeds, query-level paired bootstrap. Primary metrics: soft>hard, N_hard in
  top-10; nDCG@10 must not drop significantly.
* Pre-registered reading: gate independent and AND significantly beats the matched single head -> thesis
  supported; gate independent but no gain -> the AND adds interpretability, not accuracy; gate cannot be made
  independent -> dual gate is infeasible at the representation level of this cross-encoder (report PR = 1.0).
* Step 1 result (2026-12-03, frozen features, ~9.9k labelled train rows / 1.8k queries, val AUC on gate_label):
  - Conditioning confirmed (P2). init and F3 encoders, pooled input, raw features + training-matched AdamW:
    AUC 0.48, equal to using z_rel itself as the gate (corr 0.997). 10x LR + 5x steps: 0.50 (not a budget
    problem). Per-sample LayerNorm: 0.48 (it cannot remove a direction shared across samples). Whitening
    (ZCA): the same AdamW reaches the L-BFGS optimum, 0.72 (init) / 0.76 (F3), corr with z_rel 0.42 / 0.21.
    The effective gate weight after whitening is orthogonal to the dominant direction (|cos| = 0.000).
  - Pre-pooler CLS hidden is the better gate input: whitened 0.76 (init) / 0.77 (F3); token mean 0.73-0.74.
  - Ceiling of a frozen pretrained encoder ~0.77 < 0.85: the encoder must learn conflict features.
  - The D3 encoder has them (0.86-0.88 for every input/preprocessing) but entangled with its score
    (corr 0.88-0.99 even after whitening; D3's own score head scores 0.823 as a gate): once a single score is
    trained to carry the constraint, the encoder mixes both signals into one direction (P1).
  - MLP heads overfit (train BCE 0.02-0.06) with no val gain: keep the gate linear.
  - Infra note: run CPU parts with OMP/MKL threads = 1 (torch, MKL and sklearn's vcomp OpenMP runtimes in one
    Windows process hung once); scripts in the session scratchpad, results summarised here.
* v4 design (follows from Step 1; each loss term has exactly one owner head):
  - Gate input = pre-pooler CLS hidden -> fixed ZCA whitening (fp32 buffers fit once on the initial encoder
    from 256 train queries, eps = 1e-3 x median eigenvalue; not refit later, to avoid jumps in the gate input)
    -> linear gate. The relevance head keeps the pooler.
  - LP-FT warm-up: before epoch 1, 200 steps that train only the gate head (encoder and rel frozen) on gate:bce;
    logged as epoch 0.
  - F4 objective "owned": rel head = relevance order (rel:pos>soft, pos>rand, hard>rand, soft>rand); gate =
    gate:bce + veto hinge terms soft>hard and pos>hard on log sigma(rel.detach()) + log sigma(gate). The
    constraint signal reaches the encoder only through the whitened gate path; rel never sees N_hard vs P+.
  - Controls: D4 = single score head (veto order) + the same whitened CLS probe trained on gate:bce that never
    scores (capacity- and information-matched); Dveto = single head, veto order only (splits D3's gain).
    AND vs SUM read from F4's weights (`sum:*`).
  - Expected (pre-registered): after warm-up gate AUC ~0.76, corr ~0.4; after training gate AUC >= 0.85,
    corr < 0.3, twin_gap_rel < 1, twin_gap_gate > 3; soft>hard >= D4, N_hard in top-10 <= D4, nDCG not below D4.
    Risk to watch: whitening amplifies gradients into low-variance directions (loss spikes, nDCG drop).
  - Confirmed failure + fix (2026-12-03): with dropout on, F4/D4 gate:bce jumped from 0.85 to 8.4 in the
    first epoch. Measured: whitening fit in eval mode turns the train-mode dropout noise on the CLS state
    (raw norm 2.2) into norm 445 vs a signal norm of 26; fitting in train mode still leaves noise 21 > signal
    6.7. Fix: `TrainingSettings.dropout = 0.0` for every v4 run (all nn.Dropout incl. attention), matching the
    frozen test. v4 comparisons are internal (F4 / D4 / Dveto all without dropout), not against D3.
  - Short F4 check (1,600 queries, 100 warm-up steps, 1 epoch, seed 99): stable (gate:bce 0.66); final
    soft>hard 0.688 while rel alone gives 0.431 and twin_gap_rel 0.73, i.e. the gate carries the constraint
    and rel stays constraint-blind; corr 0.42, gate AUC 0.71, nDCG 0.49 (short run); gate open on P+ only 59%.
    Warm-up raised to 600 steps (the frozen test needed ~1k steps to converge).
* v4 seed-0 result (2026-12-03, 3 epochs, no dropout; val; query-level paired bootstrap, 2000 resamples):
  - After warm-up (epoch 0) F4 gate AUC 0.739, corr 0.40, as predicted from the frozen test (0.76 / ~0.4).
  - F4 passes every specialisation check from epoch 1 on. Final: corr -0.06, gate AUC 0.887, twin_gap_rel
    0.43 vs twin_gap_gate 6.38, gate open pos 0.84 / soft 0.75 / hard 0.06 / rand 0.45; rel alone ranks
    soft>hard only 0.279 (constraint-blind, as designed). D4's probe stays entangled (corr 0.90).
  - Levels (ndcg@10 / N_hard in top-10 / soft>hard): F4 0.572 / 8.8% / 0.866; D4 0.599 / 17.2% / 0.775;
    Dveto 0.612 / 19.3% / 0.764; F4 read with SUM fusion 0.459 / 6.6% / 0.891.
  - F4 - D4: soft>hard +9.1 pp [4.6, 14.2], N_hard top-10 -8.5 pp [-13.0, -4.3], nDCG -2.7 pp [-6.4, +1.0].
    F4 - Dveto: soft>hard +10.1 pp, N_hard top-10 -10.6 pp, nDCG -4.1 pp [-7.8, -0.6] (significant).
    D4 - Dveto: all n.s. -> the probe labels add nothing to a single head; D3's v3 gain came from the veto
    order. F4 - F4(SUM): nDCG +11.3 pp [6.7, 16.1] at similar constraint metrics -> the capped product keeps
    the gate from swamping relevance (SUM not trained separately: a readout control only).
  - Cost of the AND: 16.5% of P+ get a closed gate; in 14/200 queries the gate pushes P+ out of the top 10.
    Several are products listing multiple models/variants (holster for "P225 P250 P320"), but the labelling
    rule does not explain most of them: applied to P+ like any other candidate, the rule says "no conflict"
    for 26 of the 33 vetoed P+ (the other 7 are "unknown", mostly model-token queries, veto rate 30% vs 15%).
    So most false vetoes are gate generalisation errors (gate AUC 0.887), not label artefacts.
  - Next: seeds 1-2 for F4/D4/Dveto (same settings) before any claim.
* v4 three-seed result (seeds 0-2, val, seed-averaged difference with query bootstrap):
  - mean +- std (nDCG / N_hard top-10 / soft>hard): F4 0.568+-.008 / 9.0%+-.3 / 0.873+-.006; D4 0.605+-.005 /
    17.9%+-.8 / 0.780+-.015; Dveto 0.611+-.003 / 19.2%+-.2 / 0.771+-.006. F4 specialisation holds on all seeds
    (corr -0.05..-0.07, gate AUC 0.88-0.89, twin gaps rel ~0.5 vs gate ~6.2).
  - F4 - D4: soft>hard +9.3 pp [4.7, 14.8], N_hard top-10 -9.0 pp [-13.1, -5.4], nDCG -3.7 pp [-6.9, -0.4]
    (significant cost). D4 - Dveto: n.s. everywhere. F4 product vs F4 SUM readout: nDCG +9.3 pp.
  - Operating-point check (val, descriptive): score = log s(rel) + a log s(gate), a in [0, 1]. F4's curve passes
    through D4's point at a = 0.4 (0.599 / 17.7% / 0.762 vs D4 0.605 / 17.9% / 0.780): F4's gain over D4 is mostly
    a stricter operating point, not a better trade-off. D4's own probe used as a gate (D4p, a = 1): 0.596 /
    10.2% / 0.841, which dominates F4 in the practical range and beats D4 alone (a = 0.3: nDCG -0.2 pp, N_hard
    top-10 -5.6 pp, soft>hard +4.4 pp).
  - Interpretation: the AND helps, but making the relevance head constraint-blind is the wrong decomposition
    for ranking. F4's rel alone has nDCG 0.497 vs D4 0.605: attribute conflicts are also relevance evidence
    (many TF-IDF distractors are wrong-team / wrong-brand items), so the best combination found is a
    constraint-aware score head times an independently supervised conflict gate (D4p).
  - Because val drove these choices, the claim is tested once on the untouched test set (500 queries) with
    a fixed at 1 (plain product, no tuning), 3 seeds, query bootstrap. Pre-registered expectations: D4p vs D4:
    soft>hard and N_hard top-10 better (CI excludes 0), nDCG within -1 pp; D4p vs F4: nDCG higher (CI excludes 0),
    constraint metrics within a few pp; F4 vs D4 replicates the val pattern (better constraints, lower nDCG).
* v4 TEST result (2026-12-03, run once, a = 1, 3 seeds, 500 queries / 243 with soft-hard pairs; seed-averaged
  difference with query bootstrap). Levels (nDCG / N_hard top-10 / soft>hard): F4 0.607 / 10.7% / 0.906;
  D4p 0.603 / 11.2% / 0.909; D4 0.617 / 17.9% / 0.884; Dveto 0.624 / 19.2% / 0.880.
  - D4p - D4: N_hard top-10 -6.7 pp [-8.5, -4.9], soft>hard +2.5 pp [1.5, 3.6], nDCG -1.5 pp [-2.2, -0.8].
    Expectation met for constraints; the nDCG cost is slightly larger than the pre-registered -1 pp.
  - F4 - D4: N_hard top-10 -7.2 pp [-9.8, -4.8], soft>hard +2.1 pp [-0.4, 4.8], nDCG -1.1 pp [-3.3, +1.1].
  - D4p - F4: all n.s. (nDCG -0.4 pp [-2.5, 1.7]). The val claim "D4p dominates F4" did NOT replicate: on test
    the two AND variants are equivalent; F4 additionally has independent, interpretable heads.
  - D4 - Dveto: N_hard top-10 -1.3 pp [-2.3, -0.4], others n.s. (the probe labels alone barely help).
  - By trap type (N_hard top-10, D4 -> F4 / D4p): model 47.3% -> 20.3% / 30.6%; number 32.8% -> 20.4% /
    23.5% (soft>hard 0.37 -> 0.61 / 0.48); gender 12.1% -> 8.7% / 7.0%; brand 14.7% -> 9.8% / 8.2%; team
    5.2% -> 2.5% / 3.1%. The largest gains are on fine-grained spec tokens (model numbers, sizes), where F4's
    dedicated gate is strongest. Real-catalogue N_hard only (39 queries): differences n.s. (too few).
  - Conclusion for the thesis: a multiplicative conflict gate, trained on its own labels through a whitened
    path, reduces constraint-violating items in the top 10 by ~40% relative to a capacity-matched single head
    (17.9% -> ~11%) on held-out test data, at a small nDCG cost (-1.1 to -1.5 pp). The fully specialised dual
    gate (F4) achieves this with genuinely independent heads (val corr ~ -0.06), which v1-v3 never reached.

v5 round (set up 2026-12-03, not trained yet). Narrative the runs must support, each with its own comparison:
(1) why not encoder + one trained score: single heads with the same labels (Dveto, D) leave ~18-19% violations
in the top 10, and a gate trained on raw pooled features collapses into a relevance copy (v3, frozen test);
(2) why two heads: a separately supervised conflict gate (F, and D's own probe used as a gate) cuts them by ~40%;
(3) why AND: the same two heads trained with additive fusion (G5) must do worse. (3) had no trained control in
v4 (the SUM readout of F4's weights is not one: that gate was trained for the product), so G5 is the priority.
* Data (gate supervision only; ranking tiers and val/test pools unchanged):
  - Model-token labels (`ConflictChecker._model`, on title + specs + compatibility list): the queried model
    present -> no conflict; a sibling token of the same shape (P320 vs P250) -> conflict; other model-like
    tokens -> unknown; none -> no conflict. Rule check on rows with known truth: P+ never flagged as a conflict
    (0 of 2,626 train / 700 val+test; ~1% unknown), model N_hard flagged 97% (the rest unknown). Unknown labels: val 2,250 -> 1,177, test 5,372 -> 3,171 (a multi-model anchor 'G-10|P228|P229' matches any of its values).
  - Multi-variant rows (`variant_augment.py`, tier "variant", gate BCE only): for train queries with a model or
    number trap, P+ listing the queried value with a sibling ("P320/P250", "16 oz / 32 oz") -> 1, and two siblings
    without it -> 0. 570 rows / 334 queries, all re-checked by the rule. Targets the v4 false vetoes on
    multi-model listings.
  - v4 label files archived in `data/processed/archive_v4/` (F4/D4 reproduce only with those).
* nDCG cost, inference-only fix rejected (val, cached v4 scores, 3 seeds): a gate floor
  log s(rel) + log(eps + (1 - eps) s(gate)) trades along the same frontier (F4 eps 0.03: nDCG +0.3 pp,
  N_hard top-10 +1.7 pp; eps 0.1: +1.1 / +5.5 pp). No free gain, so the cost is addressed through gate quality
  (fewer false vetoes), not calibration.
* Baseline for the data change, v4 checkpoints scored with the v5 val labels: F4 gate AUC 0.86-0.87 overall but
  0.65-0.69 on queries with a model anchor (23 val queries); P+ closed 16.5-18.5% overall, 30-44% on model queries.
  D4's probe: AUC 0.89 / 0.68-0.71, P+ closed 7-8.5% / 17-22%.
* Grid `CURRENT_GRID = F5, G5, D5` (all "counterfactual+variants", same settings as v4, 3 seeds; ~10-20 min
  per run on this GPU): F5 = F4 recipe, G5 = dual-sum-wcls + "owned-sum" (veto hinge on s(rel.detach() + gate),
  so only the fusion differs from F5), D5 = D4 recipe (score head + whitened probe). Dveto ignores gate labels
  and variant rows, so the v4 Dveto checkpoints are reused. Smoke test 11/11 (variant rows change only gate:bce;
  the additive veto sends no gradient to W_rel); 1-epoch / 128-query runs of F5 and G5 complete.
* Pre-registered expectations (val, 3 seeds, query bootstrap), checked before any test use:
  - F5 vs F4: model-anchor gate AUC up (>= 0.72), P+ closed on model queries down (< 25%), P+ closed overall
    <= 14%, nDCG +0.5 to +1.5 pp, N_hard top-10 within +-1 pp. Small effect expected: only 124 train queries have a
    model trap.
  - F5 vs G5 (thesis point 3): N_hard top-10 lower for F5 (CI excludes 0) at nDCG not lower; the additive gate
    can be outvoted by a high relevance logit, so G5's errors should concentrate on high-rel N_hard (twins).
    If F5 ~ G5, report that the gain comes from the separately supervised gate, not from AND specifically.
  - F5 / D5p vs D5: replicate v4 (N_hard top-10 about -7 pp, CI excludes 0).
* Held-out pool for power (`build_heldout_pool.py`, built 2026-12-03): every STaRK val/test query no earlier file
  used (2,490), kept if it has an N_soft and an N_hard; up to 4 N_soft per query (original pools: 2); queries
  whose only soft-capable anchor is a gender term get a gender N_soft (same term, other leaf category).
  `heldout_top100`: 513 queries, 51,300 rows, all 100-candidate pools with one P+, disjoint from every earlier
  file. It is brand-heavy (N_hard: brand 880, team 50, gender 43, model 16, number 7) because the original test
  sampling already took the non-brand queries. Queries with soft-hard pairs: test 243 (145 with a spec-type
  N_hard) + heldout 513 (88) = 756 (233). Labelled by `conflict_labels.py` (the other splits' labels unchanged).
* Primary constraint metric (v5 pre-registration): soft>hard and N_hard in top-10 counted on the spec-type traps
  (model, number, gender, team; `evaluate_pools.py --hard-types model number gender team`), brand reported
  separately. Reason: brand soft>hard is at ceiling for every v4 model on test (D4 0.949, D4p 0.954, F4 0.938),
  so brand pairs add samples that cannot separate architectures. Disclosure: this choice was made after seeing
  the v4 test breakdown by type. Exploratory v4 check on test (3 seeds, spec types only): F4 - D4 soft>hard
  +6.1 pp [2.3, 10.3] (n = 145), N_hard top-10 -8.8 pp [-12.2, -5.7]; D4p - D4 +4.9 pp [2.9, 7.1]; F4 - Dveto
  +6.6 pp [2.4, 10.8]. The heldout pool is untouched and serves as the confirmation for v5.
* Test use: the 500-query test set has been read once (v4); v5 models are evaluated on test + heldout once, with
  this section as the pre-registration:
  `evaluate_pools.py --pools test_top100 heldout_top100 --experiments F5 G5 D5 D5p Dveto
  --pairs F5:D5 F5:G5 D5p:D5 F5:Dveto --hard-types model number gender team`, plus the same without --hard-types.
* v5 val result (2026-12-04, 3 seeds, 200 queries / 76 with soft-hard pairs; `evaluate_pools.py --pools val_top100`).
  Levels (nDCG / N_hard top-10 / soft>hard): F5 0.583 / 9.1% / 0.877; G5 0.451 / 6.2% / 0.914; D5 0.606 / 18.3% /
  0.769; D5p 0.597 / 9.7% / 0.844; Dveto 0.611 / 19.2% / 0.771. Specialisation: F5 corr -0.03..-0.09, gate AUC
  0.864-0.869; G5 likewise (corr -0.08..-0.15); D5's probe entangled again (corr 0.90).
  - F5 - F4: nDCG +1.5 pp [0.6, 2.5], constraints unchanged (expectation met for nDCG). D5 - D4: all n.s., as
    expected (D's score never uses the gate). Not met: P+ closed 15.7% overall (expected <= 14%) and 31.9% on
    model queries (expected < 25%); the nDCG gain does not come from fewer closed P+ gates on model queries.
  - F5 - D5: N_hard top-10 -9.3 pp [-13.4, -5.6], soft>hard +10.8 pp [5.9, 16.3] (spec types +12.2 pp), nDCG
    -2.3 pp [-5.3, +0.9]. F5 - Dveto similar.
  - AND vs SUM: at the trained weight G5 is stricter (N_hard top-10 6.2% vs 9.1%) but loses 13.2 pp nDCG
    [8.2, 17.6], so the pre-registered "F5 lower N_hard at a = 1" was not met as stated. Mechanism: the gate is
    open on many irrelevant products (no conflict), and in a sum an open gate adds score and lifts them above P+;
    in the product log s(gate) <= 0, so the gate can only remove score. Matched operating points (gate weight a of
    G5's own fusion, chosen on val, frozen): a = 0.65 matches F5's N_hard top-10 (9.1%) -> F5 nDCG +5.5 pp
    [1.9, 9.0]; a = 0.45 matches F5's nDCG -> F5 N_hard top-10 -7.3 pp [-10.0, -4.5], soft>hard +8.3 pp
    [4.1, 13.1]. Over a in [0.25, 1.5] F5's frontier lies above G5's except at a = 0.25 (both > 28% N_hard).
* v5 test pre-registration (written before the run; test + heldout, 1,013 queries, run once): F5 - D5 and F5 - Dveto:
  N_hard top-10 and spec-type soft>hard better (CI excludes 0), nDCG within -2 pp. F5 - G5@0.65: nDCG higher
  (CI excludes 0). F5 - G5@0.45: N_hard top-10 lower and soft>hard higher (CI excludes 0). D5p - D5 replicates v4.
  F5 vs D5p: no direction predicted (v4 test: equivalent).
* v5 TEST result (2026-12-04, run once; test + heldout = 1,013 queries; spec types = model/number/gender/team:
  449 queries with such an N_hard, 233 with spec soft-hard pairs; logs `results/test_v5_*.log`). Levels, spec
  types (nDCG / N_hard top-10 / soft>hard): F5 0.600 / 10.6% / 0.880; D5 0.612 / 19.0% / 0.820; Dveto 0.617 /
  20.7% / 0.809; D5p 0.603 / 12.3% / 0.868; G5 0.473 / 7.0% / 0.927; G5@0.65 0.542 / 11.2% / 0.892; G5@0.45
  0.589 / 18.3% / 0.840.
  - (1)+(2) F5 - D5: N_hard top-10 -8.4 pp [-11.3, -5.5], soft>hard +6.0 pp [2.8, 9.3], nDCG -1.2 pp [-2.6, +0.1].
    F5 - Dveto: -10.1 pp [-13.2, -7.5], +7.1 pp [3.9, 10.6], nDCG -1.7 pp [-3.1, -0.3]. Met. Heldout alone (never
    seen before): F5 - D5 soft>hard +6.0 pp [1.6, 11.0], N_hard top-10 -6.9 pp [-14.0, -0.6], nDCG -2.2 pp
    [-4.0, -0.3] (slightly beyond the -2 pp bound on this pool alone).
  - (3) AND vs SUM at matched operating points (fixed on val): F5 - G5@0.65 (same N_hard top-10): nDCG +5.9 pp
    [4.2, 7.5], spec constraints n.s. F5 - G5@0.45 (same nDCG): N_hard top-10 -7.7 pp [-10.4, -5.2], soft>hard
    +4.0 pp [1.4, 6.9]. Met. At its trained weight G5 loses 12.7 pp nDCG [10.8, 14.7]. Both pools agree in sign.
  - D5p - D5 replicates v4 (N_hard -6.6 pp, soft>hard +4.7 pp, nDCG -1.0 pp, all CI exclude 0). F5 vs D5p: spec
    metrics and nDCG n.s.; with brand pairs included D5p is ahead on soft>hard (-1.6 pp [-2.7, -0.6] for F5).
  - All traps including brand: F5 - D5 N_hard top-10 -4.5 pp [-6.0, -2.9]; soft>hard -0.6 pp n.s. (brand pairs
    at ~0.95 for every model, as anticipated).
  - Not achieved: fewer false vetoes (P+ closed on val 15.7% overall, 31.9% on model queries); F5's nDCG gain over
    F4 (+1.5 pp on val) comes from elsewhere. The spec-type restriction was chosen after the v4 test breakdown
    (disclosed above); the heldout pool is the clean confirmation.
  - Conclusion for the thesis: a single trained score leaves ~20% spec-violating items in the top 10; adding a
    separately supervised conflict gate halves that (-8 to -10 pp) at ~1-2 pp nDCG; and combining the same two
    heads by AND rather than by a sum is better at every matched operating point (+5.9 pp nDCG at equal
    violations, or -7.7 pp violations at equal nDCG), because a sum lets an open gate add score to irrelevant
    products while log s(gate) <= 0 can only remove it.

Training settings (v2, `experiments.TrainingSettings`): 5 epochs, 16 queries per batch, AdamW with
backbone 2e-5, pretrained scoring head 1e-4 (MS MARCO classifier / relevance head), new gate head 1e-3,
10% linear warmup then linear decay, grad-norm clip 1.0, bf16 training, fp32 validation, max_len 256,
Δ_soft 0.5 / Δ_hard 1.0 (log units), auxiliary margin 1.0 (logits). Seed 0 first; more seeds later.

Fairness controls:
* Same initialisation (relevance path from the MS MARCO classifier), same epochs, batch composition,
  LR schedule and LR rule for every run; no per-run early stopping (fixed budget, final weights).
  Only the newly initialised gate head gets the higher LR, standard practice for new heads.
* D and F get the same Δ grid on `val_top100`. Dual adds only ~385 parameters, ruling out capacity.
* 3 seeds per configuration; report mean ± std and a query-level paired bootstrap for D vs F and F vs G.

Metrics (Phase 3): Priority Win-Rate (soft > hard) per attr_type and for `source=real` separately,
hard > random rate, trap intrusion rate (N_hard in top-10), nDCG@10 / Hit@5 (must not drop), latency,
and for dual models the s_rel / s_gate distributions per tier plus the AUC of s_gate for P+ vs N_hard.

Optional if time allows: (1) data-size curve with 25/50/100% of counterfactual queries for D and F;
(2) held-out attribute type (train without `team` traps, test on `team`).

### Phase 3: Evaluation & Interpretability (`src/evaluate.py`)
Evaluate Stages 1–4 and export metrics to `results/ablation_summary.csv`:
* General Retrieval Sanity Check: `nDCG@10` and `Hit@5` on the Top-100 pools.
* Constraint Priority Win-Rate: Percentage of conflict pairs where $\text{Score}(N_{soft}) > \text{Score}(N_{hard})$ (Target: `>85%` for Stage 4).
* Inference Latency: Mean wall-clock time (ms) to score 100 candidates per query.
* Gate Inspection: Log individual $(s_{rel}, s_{gate})$ values on sample trap queries for qualitative error analysis.

## 4. Verification & Sanity Check List
* [ ] STARK Product Mapping Check: Confirm `answer_ids` map cleanly to `skb.node_info[aid]` and that `title` and `details` are non-empty strings (not raw integers or `None`).
* [ ] Zero Data Leakage Check: Verify `set(train_query_ids).isdisjoint(set(test_query_ids))` is `True`.
* [ ] Top-100 Pool Integrity: Every test query in `test_top100.parquet` has exactly 100 rows, contains exactly 1 ground-truth positive, and TF-IDF distractors do not accidentally include the ground-truth `answer_id`.
* [ ] Synthetic Swap Validity: Print 10 random $(P^+, N_{soft}, N_{hard})$ triplets to terminal/log and verify that swaps actually altered the intended attribute without producing broken/empty text.
* [ ] Gate Collapse Prevention Check: In `DualGateMiniLM`, verify `b_gate` is initialized to `+1.0` (so initial $s_{gate} \approx 0.73$) and optimizer uses differential learning rates (`lr=2e-5` for MiniLM backbone, `lr=1e-4` for the two linear heads).
* [ ] Gradient Flow Check: Confirm both `W_rel.weight.grad` and `W_gate.weight.grad` are non-zero after 1 backward step.

## 5. Validation Test Run Specification (`src/smoke_test.py`)
Implement + run `src/smoke_test.py` that executes the following 5 checks in under 2 minutes:
1. Environment Check: Print Python version, PyTorch version, and whether CUDA/MPS/CPU is active.
2. STARK Tiny Load Check: Load STARK-Amazon (`load_qa("amazon")` and `load_skb("amazon", download_processed=True)`), fetch the first 5 queries, map their `answer_ids` via `skb.node_info[aid]`, and print 1 formatted input string (`[CLS] Query [SEP] Title | Brand | Specs ...`).
3. Stage 1 Raw Inference Check: Load `cross-encoder/ms-marco-MiniLM-L-6-v2` from Hugging Face and run a forward pass on 4 dummy `(query, product)` pairs to verify logit output shapes and latency.
4. Dual-Gate Model Forward & Backward Check: Instantiate `DualGateMiniLM` (with `b_gate` initialized to `+1.0`), run a dummy forward pass to verify `s_rel`, `s_gate`, and `final_score = s_rel * s_gate` are all strictly in `(0, 1)`, compute a dummy Asymmetric Margin Loss, call `loss.backward()`, and assert non-zero gradients on both heads and backbone.
5. Final Output: Print `[SMOKE TEST PASSED]` with a clear summary of any warnings or disk/memory usage.

---

## Implementation notes (added during setup)

* The repo root `COMP_576_Final/` plays the role of `constraint-reranker/` above.
* **`stark-qa` package is not imported.** Its `__init__` eagerly imports ColBERT, PyTDC, OGB,
  langdetect, gritlm, llm2vec, etc., which are heavy and do not install cleanly on Python 3.14.
  `load_qa` / `load_skb` only download files from the `snap-stanford/stark` HF dataset repo, so
  the scripts fetch those same files with `huggingface_hub` and read them with pandas / pickle.
  The official split files (`qa/amazon/split/{train,val,test,test-0.1}.index`) are used as-is,
  so the train/test separation is identical to `get_idx_split()`.
* Environment: `.venv` created with `--system-site-packages` so it reuses the base Anaconda
  `torch 2.9.0+cu128` build (needed for the RTX 5060 / Blackwell GPU).
* `node_info.pkl` (5.4 GB, extracted alone from the 3.5 GB zip into `data/raw/amazon/processed/`)
  is too large to unpickle on a 16 GB laptop. `prepare_data.py --stage products` reads it with
  `StreamUnpickler`, 1,000 products at a time, pruning the pickle memo between batches. Pass 1
  records memo keys that were pruned too early; pass 2 keeps them and rewrites the affected chunks,
  so the result is exact (checked: 12,000 full records identical to a no-pruning read). Output:
  `data/raw/amazon_products/part-*.parquet` (pid, asin, title, brand, global_category, category,
  feature, details, description, price; JSON strings for list/dict fields). ~1.5 h one-time.
* `DualGateMiniLM` (models.py): h = BERT pooled [CLS] (`tanh(W_pool h_cls)`), so the relevance head
  is initialised from the pretrained MS MARCO classifier (Stages 2-4 start from the same relevance
  knowledge). Gate head: weight ~ N(0, 0.02), bias +1.0. Optimizer: backbone 2e-5, relevance head 1e-4,
  gate head 1e-3 (from v2; see Phase 2).
* `tiered_margin_loss`: hinge terms pos>soft (Δ_soft), soft>hard (Δ_hard), hard>rand (Δ_soft),
  plus pos>hard and pos>rand so P+ stays on top when a tier is missing. Defaults Δ_soft=0.1,
  Δ_hard=0.3 (to be tuned).
* **Phase 1 scope decision (2026-11-29): constraints broadened to STARK attributes.** The SKB is
  100% "Sports and Outdoors"; only ~6% of queries mention a device/connector/numeric spec, so
  "hard constraint" = an *anchor*: a value the query names AND the positive product has. Types
  (strongest first): team (pro leagues + 68 NCAA teams derived from titles) > model token (e.g.
  P228, E100) > gender/age > number+unit > brand.
  * N_hard = P+ with all anchors of one type swapped; a real catalogue product if the swapped title
    exists (`source=real`), else swapped text (`source=synthetic`).
  * N_soft = real product with the same team/model/brand anchor but a different leaf category.
  * Test sampling: all queries with a team/model/gender/number trap first, brand-only fill the rest
    (brand = stated preference, weakest). Report Win-Rate per attr_type and for `source=real`.
* Phase 1 output (`--stage pairs`, ~3 min): `train_pairs.parquet` 60,103 rows / 5,910 queries
  (2,390 with N_hard, 1,405 with N_soft; per query 1 pos + 4 TF-IDF + 4 random + traps);
  `val_top100.parquet` 200 x 100; `test_top100.parquet` 500 x 100 (362 non-brand + 138 brand-only
  queries; 886 N_hard, 476 N_soft). Section 4 checks + 10 triplets: `results/data_checks.log`.
* Known label noise: "G10" (a material) can be treated as a model token; "similar to X" queries
  can make the referenced product X an N_soft; STARK answer sets are incomplete, so TF-IDF
  distractors may contain unlabeled relevant products.
* The official split has **5,910 train / 1,548 val / 1,642 test** queries (plus a 164-query
  `test-0.1`), not ~7–8k train. Products have no explicit "compatible" field. It must be extracted
  from title/feature text (a naive regex finds it for ~6% of products).
* `src/smoke_test.py` follows Section 5 (9 checks, ~20 s). Until the product table is built it
  streams the first 2,000 products and maps only the answer_ids found there (warning printed).
