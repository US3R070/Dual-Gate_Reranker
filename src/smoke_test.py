"""Step 0 / Section 5: fast end-to-end environment & pipeline check (target < 2 min).

    .venv\\Scripts\\python.exe src\\smoke_test.py

Checks
 1. Environment: Python / PyTorch versions, active device (CUDA / MPS / CPU).
 2. STARK tiny load: QA + official splits (leakage check), map the first 5 queries' answer_ids to
    products, print one formatted cross-encoder input.
    Products come from the slim table built by `prepare_data.py --stage products`. If it is not
    built yet, the first 2,000 products are streamed instead and only answers inside them are mapped.
 3. Stage 1 raw inference: off-the-shelf ms-marco-MiniLM-L-6-v2 on 4 dummy pairs (shape + latency).
 4. Dual-Gate forward/backward: b_gate = +1.0, s_rel / s_gate / score strictly in (0,1), dummy
    Asymmetric Tiered Margin Loss, backward, non-zero grads on both heads and backbone,
    differential learning rates.
 5. Summary: [SMOKE TEST PASSED] + warnings + disk / memory usage.
"""
import json
import os
import platform
import shutil
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prepare_data as pdx  # noqa: E402
from losses import HARD, POS, RAND, SOFT, VARIANT, CandidateGroups, MarginSettings, build_objective  # noqa: E402
from models import (MODEL_NAME, CrossEncoderBaseline, DualGateMiniLM, doc_text, encode,  # noqa: E402
                    LearningRates, load_tokenizer, param_groups)

CHECKS, WARNINGS = {}, []


def section(title):
    print("\n" + "=" * 72 + f"\n{title}\n" + "=" * 72, flush=True)


def check(name, ok, msg=""):
    CHECKS[name] = bool(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {msg}", flush=True)


def specs_text(row):
    """Short 'Specs' string from details (dict) or the first feature bullets."""
    def load(s):
        return json.loads(s) if s else None
    det, feat = load(row["details"]), load(row["feature"])
    if isinstance(det, dict) and det:
        return "; ".join(f"{k}: {v}" for k, v in det.items() if k != "asin")[:300]
    if feat:
        return "; ".join(feat[:3])[:300]
    return ""


def get_products(needed_ids):
    """{pid: row dict} for needed_ids. Slim table if built, else stream the first 2,000 products."""
    try:
        df = pdx.load_products()
        found = df.reindex(sorted(needed_ids)).dropna(subset=["title"])
        return {int(i): r for i, r in found.iterrows()}, f"product table ({len(df):,} products)"
    except FileNotFoundError:
        WARNINGS.append("product table not built yet: run `src/prepare_data.py --stage products`; "
                        "only answers among the first 2,000 products could be mapped")
        f, src = pdx.open_node_info()
        up, out = pdx.StreamUnpickler(f), {}
        for bi, (batch, _) in enumerate(up.batches()):
            out.update({int(pid): pdx.slim_record(pid, p) for pid, p in batch if int(pid) in needed_ids})
            if bi >= 1:
                break
        f.close()
        return out, f"streamed first 2,000 products ({src})"


def main():
    t_start = time.time()

    # -------------------------------------------------------------- 1. environment
    section("1. Environment check")
    print(f"Python   {sys.version.split()[0]}  ({platform.platform()})")
    print(f"PyTorch  {torch.__version__}  (CUDA build {torch.version.cuda})")
    if torch.cuda.is_available():
        device = torch.device("cuda")
        prop = torch.cuda.get_device_properties(0)
        print(f"Device   CUDA: {prop.name}, {prop.total_memory / 2**30:.1f} GiB, sm_{prop.major}{prop.minor}, "
              f"bf16={torch.cuda.is_bf16_supported()}")
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Device   MPS (Apple GPU)")
    else:
        device = torch.device("cpu")
        print("Device   CPU")
        WARNINGS.append("no GPU found; training will be slow")
    check("environment", True, f"(device={device.type})")

    # -------------------------------------------------------------- 2. STARK tiny load
    section("2. STARK tiny load check")
    qa, split = pdx.load_qa()
    print(f"QA rows {len(qa):,} | split sizes {{{', '.join(f'{k}: {len(v)}' for k, v in split.items())}}}")
    disjoint = set(split["train"]).isdisjoint(split["test"]) and set(split["val"]).isdisjoint(split["test"])
    check("zero_leakage", disjoint, "(train/val vs test query ids disjoint)")

    first5 = qa.index[:5]
    needed = {a for q in first5 for a in qa.loc[q, "answer_ids"]}
    products, src = get_products(needed)
    print("products from:", src)
    n_ok = n_all = 0
    example = None
    for q in first5:
        aids = qa.loc[q, "answer_ids"]
        mapped = [a for a in aids if a in products]
        n_all += len(aids)
        n_ok += sum(isinstance(products[a]["title"], str) and products[a]["title"] != "" for a in mapped)
        print(f"  q{q}: {qa.loc[q, 'query'][:70]!r}")
        for a in aids[:3]:
            t = products[a]["title"][:70] if a in products else "<not available>"
            print(f"      -> {a:>7}: {t}")
        if mapped and example is None:
            r = products[mapped[0]]
            example = (qa.loc[q, "query"], doc_text(r["title"], r["brand"], specs_text(r), ""))
    full_table = src.startswith("product table")
    check("answer_mapping", n_ok == n_all if full_table else n_ok > 0,
          f"({n_ok}/{n_all} answer_ids mapped to non-empty titles)")
    if example:
        print("\nformatted input:\n  [CLS] " + example[0] + " [SEP] " + example[1][:300] + " [SEP]")

    tok = load_tokenizer()

    # -------------------------------------------------------------- 3. Stage 1 raw inference
    section("3. Stage 1 raw inference check")
    pairs = [
        ("iPhone 15 Pro phone case", doc_text("Slim case for iPhone 15 Pro", "Acme", "TPU, 6.1 in", "iPhone 15 Pro")),
        ("iPhone 15 Pro phone case", doc_text("Slim case for iPhone 15 Plus", "Acme", "TPU, 6.7 in", "iPhone 15 Plus")),
        ("iPhone 15 Pro phone case", doc_text("20W USB-C charger", "Acme", "20W, USB-C", "iPhone 15 Pro")),
        ("iPhone 15 Pro phone case", doc_text("Garden hose 50 ft", "Yardy", "rubber", "")),
    ]
    base = CrossEncoderBaseline().to(device).eval()
    enc = encode(tok, [p[0] for p in pairs], [p[1] for p in pairs]).to(device)
    with torch.no_grad():
        base(**enc)  # warm-up
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        out = base(**enc)
        if device.type == "cuda":
            torch.cuda.synchronize()
    lat = (time.time() - t0) * 1000
    logits = out.log_score
    print(f"params {sum(p.numel() for p in base.parameters()) / 1e6:.1f}M | log-score shape {tuple(logits.shape)} | "
          f"forward {lat:.1f} ms for 4 pairs")
    for (q, d), l in zip(pairs, logits.tolist()):
        print(f"  {l:+7.3f}  {d[:60]}")
    check("stage1_inference", logits.shape == (4,) and torch.isfinite(logits).all().item())
    del base

    # -------------------------------------------------------------- 4. Dual-Gate forward/backward
    section("4. Dual-Gate forward & backward check")
    model = DualGateMiniLM().to(device).train()
    b_gate = model.gate_head.bias.item()
    print(f"DualGateMiniLM {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M params | b_gate init {b_gate:+.2f}")
    check("gate_bias_init", abs(b_gate - 1.0) < 1e-6, "(b_gate = +1.0)")
    groups = param_groups(model, LearningRates())
    print("optimizer groups:", [(f"{sum(p.numel() for p in g['params']):,} params", g["lr"]) for g in groups])
    check("differential_lr", [g["lr"] for g in groups] == [2e-5, 1e-4, 1e-3],
          "(backbone 2e-5, relevance head 1e-4, gate head 1e-3)")
    opt = torch.optim.AdamW(groups)

    # one dummy query with the four tiers: P+, N_soft, N_hard, N_random (pairs[0..3])
    enc = encode(tok, [p[0] for p in pairs], [p[1] for p in pairs]).to(device)
    out = model(**enc)
    s_rel, s_gate, score = out.head_logits["rel"].sigmoid(), out.head_logits["gate"].sigmoid(), out.score
    for n, v in [("s_rel", s_rel), ("s_gate", s_gate), ("score", score)]:
        print(f"  {n:<6} {[round(x, 4) for x in v.tolist()]}")
    in_range = all(((v > 0) & (v < 1)).all().item() for v in (s_rel, s_gate, score))
    check("scores_in_(0,1)", in_range, f"(mean s_gate {s_gate.mean().item():.3f}, expected ~0.73)")

    # tiers: pos = P+ (pair 0), soft = charger (pair 2), hard = Plus case (pair 1), rand = hose (pair 3)
    # gate labels: P+ and N_soft keep the constraint, N_hard breaks it, the hose names no team (no conflict)
    groups = CandidateGroups(torch.tensor([POS, HARD, SOFT, RAND]), torch.zeros(4, dtype=torch.long),
                             torch.tensor([1.0, 0.0, 1.0, 1.0])).to(device)
    # a wide relevance margin keeps the relevance terms active on the pretrained head
    term_tensors = build_objective("owned", MarginSettings(auxiliary=20.0))(out, groups)
    loss = torch.stack(list(term_tensors.values())).sum()
    terms = {name: term.item() for name, term in term_tensors.items()}
    opt.zero_grad()
    loss.backward()
    g_rel = model.rel_head.weight.grad.abs().sum().item()
    g_gate = model.gate_head.weight.grad.abs().sum().item()
    g_bb = sum(p.grad.abs().sum().item() for p in model.encoder.parameters() if p.grad is not None)
    print(f"owned loss {loss.item():.4f} terms {({k: round(v, 4) for k, v in terms.items()})}")
    print(f"grad |sum|: W_rel {g_rel:.3e} | W_gate {g_gate:.3e} | backbone {g_bb:.3e}")
    nonzero = g_rel > 0 and g_gate > 0 and g_bb > 0
    if loss.item() == 0:
        WARNINGS.append("dummy margin loss was already 0, so gradients could not be checked")
    check("gradient_flow", nonzero, "(non-zero on W_rel, W_gate, backbone)")
    opt.step()
    head_parameters = model.pretrained_head_parameters() + model.new_head_parameters()
    check("optimizer_step", all(torch.isfinite(p).all().item() for p in head_parameters))
    check_v5_objectives(model, tok, pairs, device)

    # -------------------------------------------------------------- 5. summary
    section("5. Summary")
    disk = shutil.disk_usage(pdx.ROOT)
    raw_gb = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(pdx.RAW) for f in fs) / 2**30
    print(f"disk: data/raw uses {raw_gb:.2f} GiB | free on drive {disk.free / 2**30:.1f} GiB")
    try:
        import psutil
        vm = psutil.virtual_memory()
        print(f"RAM: {vm.available / 2**30:.1f} GiB available of {vm.total / 2**30:.1f} GiB | "
              f"this process {psutil.Process().memory_info().rss / 2**30:.2f} GiB")
        if vm.available < 2 * 2**30:
            WARNINGS.append(f"low free RAM ({vm.available / 2**30:.1f} GiB); close other apps before training")
    except ImportError:
        pass
    if device.type == "cuda":
        print(f"GPU: peak allocated {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")
    elapsed = time.time() - t_start
    if elapsed > 120:
        WARNINGS.append(f"smoke test took {elapsed:.0f}s (> 2 min target)")
    for k, v in CHECKS.items():
        print(f"  {'PASS' if v else 'FAIL'}  {k}")
    print("warnings:" if WARNINGS else "warnings: none")
    for w in WARNINGS:
        print("  -", w)
    passed = all(CHECKS.values())
    print(f"\n{sum(CHECKS.values())}/{len(CHECKS)} checks passed in {elapsed:.1f}s")
    print("[SMOKE TEST PASSED]" if passed else "[SMOKE TEST FAILED]")
    sys.exit(0 if passed else 1)


def check_v5_objectives(model, tok, pairs, device):
    """A variant row only changes the gate BCE; the additive veto ('owned-sum') sends no gradient to W_rel."""
    variant_pairs = pairs[:4] + [pairs[0]]
    out = model(**encode(tok, [p[0] for p in variant_pairs], [p[1] for p in variant_pairs]).to(device))
    labels = torch.tensor([1.0, 0.0, 1.0, 1.0, 0.0])
    with_variant = CandidateGroups(torch.tensor([POS, HARD, SOFT, RAND, VARIANT]), torch.zeros(5, dtype=torch.long),
                                   labels).to(device)
    without_variant = CandidateGroups(torch.tensor([POS, HARD, SOFT, RAND, VARIANT]),
                                      torch.zeros(5, dtype=torch.long), labels.clone().fill_(-1.0)).to(device)
    without_variant.gate_labels[:4] = labels[:4].to(device)
    owned = build_objective("owned", MarginSettings())
    a, b = owned(out, with_variant), owned(out, without_variant)
    orders_equal = all(torch.equal(a[k], b[k]) for k in a if k != "gate:bce")
    check("variant_gate_only", orders_equal and not torch.equal(a["gate:bce"], b["gate:bce"]),
          "(variant rows change gate:bce only)")
    model.zero_grad()
    terms = build_objective("owned-sum", MarginSettings())(out, with_variant)
    (terms["veto:soft>hard"] + terms["veto:pos>hard"]).backward()
    rel_grad = model.rel_head.weight.grad
    check("additive_veto_owned_by_gate", (rel_grad is None or rel_grad.abs().sum().item() == 0)
          and model.gate_head.weight.grad.abs().sum().item() > 0, "(owned-sum veto trains the gate path only)")
    model.zero_grad()


if __name__ == "__main__":
    main()
