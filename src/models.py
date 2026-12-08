"""Model definitions (EXPERIMENT_LOG.md): a single-head cross-encoder and the dual-head MiniLM.

Every model maps a tokenised batch of (query, product) pairs to a ScoreOutput whose log_score is the
log of the final relevance score in (0, 1). Training and evaluation only rely on that interface.

    model = build_model("dual-product")  # F5
    output = model(**encode(tokenizer, ["iPhone 15 Pro case"], ["Slim case for iPhone 15 Pro | ..."]))
    output.score  # tensor([0.71])
"""
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
MAX_LEN = 256


def load_tokenizer(name=MODEL_NAME):
    return AutoTokenizer.from_pretrained(name)


def encode(tokenizer, queries, docs):
    """[CLS] query [SEP] doc [SEP]; only the product side is truncated."""
    return tokenizer(list(queries), list(docs), truncation="only_second", max_length=MAX_LEN,
                     padding=True, return_tensors="pt")


def doc_text(title, brand, specs, compatible):
    return f"{title} | Brand: {brand} | Specs: {specs} | Compatible: {compatible}"


@dataclass
class ScoreOutput:
    """log_score: log of the final score. head_logits: per-head logits ("rel", "gate"), empty for one head."""
    log_score: torch.Tensor
    head_logits: dict = field(default_factory=dict)

    @property
    def score(self):
        return self.log_score.exp()


def _load_pretrained(name):
    return AutoModelForSequenceClassification.from_pretrained(name)


class CrossEncoderBaseline(nn.Module):
    """Single-head reranker (Dveto): score = sigmoid(logit)."""
    whitened_gate = False

    def __init__(self, name=MODEL_NAME):
        super().__init__()
        self.model = _load_pretrained(name)

    def forward(self, **encoding):
        logit = self.model(**encoding).logits.squeeze(-1).float()
        return ScoreOutput(log_score=F.logsigmoid(logit))

    def pretrained_head_parameters(self):
        return list(self.model.classifier.parameters())

    def new_head_parameters(self):
        return []


# Fusion strategies: how the two head logits become one log score.
def fuse_by_product(z_rel, z_gate):
    """AND gate: log(sigmoid(z_rel) * sigmoid(z_gate)). Each term is capped at 0, so relevance cannot
    compensate for a closed gate."""
    return F.logsigmoid(z_rel) + F.logsigmoid(z_gate)


def fuse_by_logit_sum(z_rel, z_gate):
    """Compensatory control (G5): sigmoid(z_rel + z_gate); an open gate can offset low relevance and vice versa."""
    return F.logsigmoid(z_rel + z_gate)


def score_by_relevance_only(z_rel, _z_gate):
    """Single-head control with a conflict probe (D5): the gate head is trained but never scores."""
    return F.logsigmoid(z_rel)


class FeatureWhitener(nn.Module):
    """Fixed ZCA whitening x -> (x - mean) W, with W = Cov^(-1/2). Buffers, not trained; identity until fit.

    Within a query the pooled [CLS] of the cross-encoder keeps ~99.7% of its variance on one direction, so a
    gradient-trained linear head on raw features only learns that direction (a relevance copy). Whitening equalises
    the directions; in the frozen-feature test it took the same AdamW head from AUC 0.48 to the L-BFGS optimum."""

    def __init__(self, size):
        super().__init__()
        self.register_buffer("mean", torch.zeros(size))
        self.register_buffer("matrix", torch.eye(size))

    @torch.no_grad()
    def fit(self, features):
        x = features.double()
        centered = x - x.mean(0)
        eigenvalues, eigenvectors = torch.linalg.eigh(centered.T @ centered / (len(x) - 1))
        eigenvalues = eigenvalues.clamp_min(0)
        damping = 1e-3 * eigenvalues.median()
        inverse_root = eigenvectors @ torch.diag((eigenvalues + damping).rsqrt()) @ eigenvectors.T
        self.mean.copy_(x.mean(0).float())
        self.matrix.copy_(inverse_root.float())

    def forward(self, features):
        return (features - self.mean) @ self.matrix


class DualGateMiniLM(nn.Module):
    """Shared MiniLM encoder with a relevance head (on the pooled [CLS]) and a hard-constraint gate head.

    The relevance head is copied from the pretrained MS MARCO classifier so every run starts from the same
    relevance knowledge. The gate starts open and input-independent (bias +1 -> sigmoid ~ 0.73). Its input is
    the pre-pooler CLS hidden state after fixed ZCA whitening, computed in fp32 because whitening amplifies
    low-variance directions.
    """
    whitened_gate = True

    def __init__(self, fusion=fuse_by_product, gate_bias_init=1.0):
        super().__init__()
        pretrained = _load_pretrained(MODEL_NAME)
        hidden_size = pretrained.config.hidden_size
        self.encoder = pretrained.bert
        self.dropout = nn.Dropout(pretrained.config.hidden_dropout_prob)
        self.rel_head = nn.Linear(hidden_size, 1)
        self.rel_head.load_state_dict(pretrained.classifier.state_dict())
        self.gate_head = nn.Linear(hidden_size, 1)
        nn.init.normal_(self.gate_head.weight, std=0.02)
        nn.init.constant_(self.gate_head.bias, gate_bias_init)
        self.gate_whitener = FeatureWhitener(hidden_size)
        self.fusion = fusion

    def forward(self, **encoding):
        encoded = self.encoder(**encoding)
        z_rel = self.rel_head(self.dropout(encoded.pooler_output)).squeeze(-1).float()
        z_gate = self.gate_head(self._gate_input(encoded)).squeeze(-1).float()
        return ScoreOutput(log_score=self.fusion(z_rel, z_gate), head_logits={"rel": z_rel, "gate": z_gate})

    def _gate_input(self, encoded):
        with torch.autocast(encoded.last_hidden_state.device.type, enabled=False):
            return self.gate_whitener(encoded.last_hidden_state[:, 0].float())

    @torch.no_grad()
    def fit_gate_whitener(self, encodings):
        """Fits the whitening on the CLS states of an iterable of tokenised batches (eval mode, no gradients)."""
        states = [self.encoder(**encoding).last_hidden_state[:, 0].float() for encoding in encodings]
        self.gate_whitener.fit(torch.cat(states))

    def pretrained_head_parameters(self):
        return list(self.rel_head.parameters())

    def new_head_parameters(self):
        return list(self.gate_head.parameters())


ARCHITECTURES = {
    "single": CrossEncoderBaseline,
    "single+probe": lambda: DualGateMiniLM(fusion=score_by_relevance_only),
    "dual-product": lambda: DualGateMiniLM(fusion=fuse_by_product),
    "dual-sum": lambda: DualGateMiniLM(fusion=fuse_by_logit_sum),
}


def build_model(architecture):
    if architecture not in ARCHITECTURES:
        raise ValueError(f"unknown architecture {architecture!r}; choose from {sorted(ARCHITECTURES)}")
    return ARCHITECTURES[architecture]()


@dataclass(frozen=True)
class LearningRates:
    """Pretrained encoder, pretrained scoring head (MS MARCO classifier / relevance head), new gate head."""
    backbone: float = 2e-5
    pretrained_head: float = 1e-4
    new_head: float = 1e-3


def param_groups(model, rates):
    """Optimizer groups with differential learning rates; the same rule applies to every model.
    Groups without parameters (the single-head model has no new head) are left out."""
    head_ids = {id(p) for p in model.pretrained_head_parameters() + model.new_head_parameters()}
    backbone = [p for p in model.parameters() if id(p) not in head_ids]
    groups = [
        {"params": backbone, "lr": rates.backbone, "weight_decay": 0.01},
        {"params": model.pretrained_head_parameters(), "lr": rates.pretrained_head, "weight_decay": 0.0},
        {"params": model.new_head_parameters(), "lr": rates.new_head, "weight_decay": 0.0},
    ]
    return [group for group in groups if group["params"]]


class PairScorer:
    """Final log score (column "score") and, for two-head models, the head logits ("rel", "gate") of
    (query, doc) pairs, without gradients; used for validation and evaluation.
    Runs in full fp32: bf16 logits keep ~3 significant digits and would create ties inside a 100-candidate pool.
    Chunks stay small because fp32 activations of 256 pairs overflow 8 GB of VRAM (Windows then pages to RAM)."""
    PAIRS_PER_CHUNK = 64

    def __init__(self, model, tokenizer, device):
        self.model, self.tokenizer, self.device = model, tokenizer, device

    @torch.no_grad()
    def score_columns(self, queries, docs):
        self.model.eval()
        step = self.PAIRS_PER_CHUNK
        chunks = [self._score_chunk(queries[i:i + step], docs[i:i + step]) for i in range(0, len(queries), step)]
        return {name: torch.cat([chunk[name] for chunk in chunks]).cpu().numpy() for name in chunks[0]}

    def _score_chunk(self, queries, docs):
        encoding = encode(self.tokenizer, queries, docs).to(self.device)
        output = self.model(**encoding)
        return {"score": output.log_score, **output.head_logits}
