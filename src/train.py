"""Trains one system of experiments.py.

    .venv\\Scripts\\python.exe src\\train.py --experiment F5 --seed 0
    .venv\\Scripts\\python.exe src\\train.py --experiment F5 --epochs 1 --query-limit 64   # quick check

Every run uses the same TrainingSettings and keeps its final weights (fixed budget, no early stopping).
Outputs: checkpoints/<code>_seed<seed>/{model.pt, config.json} and results/train_logs/<code>_seed<seed>.jsonl
(one line per epoch: mean loss terms and validation metrics on val_top100).
"""
import argparse
import json
import math
import random
from collections import defaultdict
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup

from experiments import EXPERIMENTS, TrainingSettings
from losses import GateConflictObjective, build_objective
from models import PairScorer, build_model, load_tokenizer, param_groups
from ranking_data import build_batch, load_query_candidates, load_scoring_pool
from ranking_metrics import summarize_heads, summarize_pool

ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / "data" / "processed" / "train_pairs_gated.parquet"  # conflict_labels.py output
VAL_PATH = ROOT / "data" / "processed" / "val_top100_gated.parquet"
CHECKPOINT_DIR = ROOT / "checkpoints"
LOG_DIR = ROOT / "results" / "train_logs"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_dropout(model, probability):
    """Every dropout of the model, attention dropout included (transformers reads nn.Dropout.p)."""
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = probability


def split_into_batches(items, batch_size):
    return [items[i:i + batch_size] for i in range(0, len(items), batch_size)]


class GateWarmUp:
    """Trains only the gate head (AdamW at the new-head LR) while every other parameter is frozen."""

    def __init__(self, model, settings, device):
        self.model, self.device = model, device
        self.gate_parameters = model.new_head_parameters()
        self.optimizer = torch.optim.AdamW(self.gate_parameters, lr=settings.learning_rates.new_head, weight_decay=0.0)
        self.objective = GateConflictObjective(settings.margins)

    def run(self, batches, tokenizer):
        gate_ids = {id(p) for p in self.gate_parameters}
        frozen = [p for p in self.model.parameters() if id(p) not in gate_ids]
        for parameter in frozen:
            parameter.requires_grad_(False)
        self.model.eval()
        losses = [self._step(batch, tokenizer) for batch in tqdm(batches, desc="gate warm-up")]
        for parameter in frozen:
            parameter.requires_grad_(True)
        return {"gate:bce": float(np.mean(losses))}

    def _step(self, batch, tokenizer):
        encoding, groups = build_batch(batch, tokenizer)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            output = self.model(**encoding.to(self.device))
        loss = self.objective(output, groups.to(self.device))["gate:bce"]
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()


class TrainingRun:
    """Trains one ExperimentConfig with the shared TrainingSettings, validating after each epoch."""

    def __init__(self, config, settings):
        set_seed(settings.seed)
        self.config, self.settings = config, settings
        self.run_name = f"{config.code}_seed{settings.seed}"
        self.device = pick_device()
        self.tokenizer = load_tokenizer()
        self.model = build_model(config.architecture).to(self.device)
        set_dropout(self.model, settings.dropout)
        self.objective = build_objective(config.objective, settings.margins)
        self.train_queries = self._load_train_queries()
        self.val_pool = load_scoring_pool(VAL_PATH)
        self.optimizer, self.scheduler = self._build_optimizer()

    def _load_train_queries(self):
        queries = load_query_candidates(TRAIN_PATH, self.config.training_data)
        return queries[:self.settings.query_limit] if self.settings.query_limit > 0 else queries

    def _build_optimizer(self):
        optimizer = torch.optim.AdamW(param_groups(self.model, self.settings.learning_rates))
        steps_per_epoch = math.ceil(len(self.train_queries) / self.settings.queries_per_batch)
        total_steps = steps_per_epoch * self.settings.epochs
        warmup_steps = int(total_steps * self.settings.warmup_fraction)
        return optimizer, get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    def train(self):
        if self.model.whitened_gate:
            self._prepare_gate()
        shuffler = random.Random(self.settings.seed)
        for epoch in range(1, self.settings.epochs + 1):
            epoch_order = shuffler.sample(self.train_queries, len(self.train_queries))
            mean_terms = self._train_epoch(epoch_order, epoch)
            self._log_epoch(epoch, mean_terms, self._validate())
        self._save_checkpoint()

    def _prepare_gate(self):
        """Fit the gate whitening once on the initial encoder, then an LP-FT warm-up that trains only the
        gate head on gate:bce (encoder and relevance head frozen). Logged as epoch 0."""
        order = random.Random(self.settings.seed + 1).sample(self.train_queries, len(self.train_queries))
        self.model.eval()
        sample = split_into_batches(order[:self.settings.whitener_fit_queries], self.settings.queries_per_batch)
        self.model.fit_gate_whitener(build_batch(batch, self.tokenizer)[0].to(self.device) for batch in sample)
        warm_up = GateWarmUp(self.model, self.settings, self.device)
        batches = split_into_batches(order, self.settings.queries_per_batch)[:self.settings.gate_warmup_steps]
        mean_terms = warm_up.run(batches, self.tokenizer)
        self._log_epoch(0, mean_terms, self._validate())

    def _train_epoch(self, queries, epoch):
        self.model.train()
        term_sums = defaultdict(float)
        batches = split_into_batches(queries, self.settings.queries_per_batch)
        for batch in tqdm(batches, desc=f"{self.run_name} epoch {epoch}"):
            for name, value in self._training_step(batch).items():
                term_sums[name] += value
        return {name: total / len(batches) for name, total in term_sums.items()}

    def _training_step(self, query_lists):
        encoding, groups = build_batch(query_lists, self.tokenizer)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            output = self.model(**encoding.to(self.device))
        terms = self.objective(output, groups.to(self.device))
        self.optimizer.zero_grad()
        torch.stack(list(terms.values())).sum().backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.settings.max_grad_norm)
        self.optimizer.step()
        self.scheduler.step()
        return {name: term.item() for name, term in terms.items()}

    def _validate(self):
        # Free the allocator cache left by training so fp32 scoring fits in VRAM.
        torch.cuda.empty_cache()
        scorer = PairScorer(self.model, self.tokenizer, self.device)
        columns = scorer.score_columns(self.val_pool["query"].tolist(), self.val_pool["doc"].tolist())
        pool = self.val_pool.assign(**columns)
        head_metrics = summarize_heads(pool) if "gate" in columns else {}
        return {**summarize_pool(pool), **head_metrics}

    def _log_epoch(self, epoch, mean_terms, val_metrics):
        record = {"run": self.run_name, "epoch": epoch, "loss": mean_terms, "val": val_metrics}
        print(json.dumps(record), flush=True)
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        with open(LOG_DIR / f"{self.run_name}.jsonl", "a", encoding="utf-8") as log_file:
            log_file.write(json.dumps(record) + "\n")

    def _save_checkpoint(self):
        run_dir = CHECKPOINT_DIR / self.run_name
        run_dir.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), run_dir / "model.pt")
        run_config = {"experiment": asdict(self.config), "settings": asdict(self.settings)}
        (run_dir / "config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")


def parse_settings():
    parser = argparse.ArgumentParser(description="Train one system of experiments.py.")
    parser.add_argument("--experiment", choices=sorted(EXPERIMENTS), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=TrainingSettings.epochs)
    parser.add_argument("--query-limit", type=int, default=0, help="train on the first N queries only")
    args = parser.parse_args()
    settings = replace(TrainingSettings(), seed=args.seed, epochs=args.epochs, query_limit=args.query_limit)
    return EXPERIMENTS[args.experiment], settings


if __name__ == "__main__":
    TrainingRun(*parse_settings()).train()
