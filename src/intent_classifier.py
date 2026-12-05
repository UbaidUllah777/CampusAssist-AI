"""Text-only baseline and frozen DistilBERT intent classifier."""

from collections.abc import Sequence
from hashlib import file_digest
from pathlib import Path

from huggingface_hub import snapshot_download
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import torch
from torch import Tensor, nn
from transformers import AutoModel, AutoTokenizer, DistilBertModel, PreTrainedTokenizerBase

from .data_preparation import LABELS, ROOT
from .preprocessing import preprocess_text


MODEL_DIR = ROOT / "model/intent"
CACHE_DIR = ROOT / ".hf_cache"
MODEL_ID = "distilbert/distilbert-base-uncased"
MODEL_REVISION = "12040accade4e8a0f71eabdb258fecc2e7e948be"
MODEL_SHA256 = "5e3f1108e3cb34ee048634875d8482665b65ac713291a7e32396fb18f6ff0063"
SNAPSHOT_FILES = ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "vocab.txt")
TRAINING_CONFIG = "intent_training_config.json"
MODEL_METADATA = "intent_metadata.json"
LABEL_FILE = "intent_labels.json"
THRESHOLD_FILE = "intent_threshold.json"
BASELINE_FILE = "tfidf_logreg.joblib"
HEAD_FILE = "distilbert_head.safetensors"
LABEL_MAPPING = {name: index for index, name in enumerate(LABELS)}


def file_sha256(path: Path) -> str:
    """Hash a file without reading the entire checkpoint into memory."""
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def pretrained_snapshot(model_id: str, revision: str, *, download: bool = False) -> Path:
    """Resolve the approved snapshot and verify its official weight checksum."""
    if (model_id, revision) != (MODEL_ID, MODEL_REVISION):
        raise ValueError("Unexpected pretrained DistilBERT model or revision")
    path = CACHE_DIR / "distilbert-base-uncased" / revision
    if download:
        snapshot_download(model_id, revision=revision, local_dir=path, token=False,
                          allow_patterns=SNAPSHOT_FILES)
    if not all((path / name).is_file() for name in SNAPSHOT_FILES):
        raise ValueError("Pinned model files are missing. Run python -m src.train_intent fetch.")
    if file_sha256(path / "model.safetensors") != MODEL_SHA256:
        raise ValueError("The pinned DistilBERT weight checksum does not match")
    return path


def load_pretrained(snapshot: Path) -> tuple[DistilBertModel, PreTrainedTokenizerBase]:
    """Load the official encoder and tokenizer locally, rejecting missing weights."""
    encoder, loading = AutoModel.from_pretrained(
        snapshot, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        output_loading_info=True,
    )
    if not isinstance(encoder, DistilBertModel) or encoder.config.dim != 768:
        raise ValueError("Unexpected architecture for the pinned DistilBERT encoder")
    if any(loading.get(key) for key in ("missing_keys", "mismatched_keys", "error_msgs")):
        raise ValueError("The pretrained encoder weights did not load completely")
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False, use_fast=True)
    if tokenizer.vocab_size != encoder.config.vocab_size or tokenizer.cls_token_id is None:
        raise ValueError("Tokenizer vocabulary does not match the pretrained encoder")
    return encoder, tokenizer


def make_baseline(seed: int, ngram_range: Sequence[int], c: float, max_iter: int) -> Pipeline:
    """Build a TF-IDF and logistic regression pipeline for raw text."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(preprocessor=baseline_text, lowercase=False, ngram_range=tuple(ngram_range),
                                   token_pattern=r"(?u)\b\w\w*\b", sublinear_tf=True)),
        ("logreg", LogisticRegression(C=c, max_iter=max_iter, random_state=seed, solver="lbfgs")),
    ])


def baseline_text(text: str) -> str:
    """Normalize input and lowercase it consistently for TF-IDF."""
    return preprocess_text(text).lower()


class FrozenDistilBertIntent(nn.Module):
    """Read the first-token representation and train only a dropout-linear head."""

    def __init__(self, encoder: DistilBertModel, dropout: float) -> None:
        super().__init__()
        self.encoder = encoder.requires_grad_(False)
        self.encoder.eval()
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(encoder.config.dim, len(LABELS)))

    def train(self, mode: bool = True) -> "FrozenDistilBertIntent":
        super().train(mode)
        self.encoder.eval()
        return self

    @torch.no_grad()
    def encode(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        """Return one frozen feature vector per query."""
        return self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0, :]

    def forward(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        """Return raw class logits with shape [batch, number of labels]."""
        return self.head(self.encode(input_ids, attention_mask))


def tokenize(tokenizer: PreTrainedTokenizerBase, texts: Sequence[str], max_length: int) -> dict[str, Tensor]:
    """Pad within the current batch and preserve the tokenizer attention mask."""
    batch = tokenizer([preprocess_text(text) for text in texts], padding=True, truncation=True,
                      max_length=max_length, return_attention_mask=True, return_tensors="pt")
    return {name: batch[name] for name in ("input_ids", "attention_mask")}


def token_length_summary(tokenizer: PreTrainedTokenizerBase, texts: Sequence[str], max_length: int) -> dict:
    """Audit untruncated lengths, including the model's special tokens."""
    ids = tokenizer([preprocess_text(text) for text in texts], add_special_tokens=True,
                    truncation=False, padding=False, verbose=False)["input_ids"]
    lengths = np.array([len(example) for example in ids])
    return {"rows": len(lengths), "min": int(lengths.min()), "median": float(np.median(lengths)),
            "p95": round(float(np.percentile(lengths, 95)), 2), "max": int(lengths.max()),
            "max_length": max_length, "would_truncate": int((lengths > max_length).sum())}


def frozen_features(model: FrozenDistilBertIntent, tokenizer: PreTrainedTokenizerBase,
                    texts: Sequence[str], max_length: int, batch_size: int) -> Tensor:
    """Encode supplied texts on CPU in small batches for head training."""
    return torch.cat([
        model.encode(**tokenize(tokenizer, texts[start:start + batch_size], max_length))
        for start in range(0, len(texts), batch_size)
    ])
