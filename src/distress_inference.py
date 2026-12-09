"""Load the frozen DistilBERT runtime from approved local files."""
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
from threading import Lock

from safetensors.torch import load as load_safetensors
import torch

from .distress_classifier import FrozenDistressEncoder, LABEL_ORDER, PREPROCESSING, TRAINING, clean_text, positive_scores
from .escalation import THRESHOLD
from .intent_classifier import MODEL_ID, MODEL_REVISION, SNAPSHOT_FILES, file_sha256, load_pretrained

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = ROOT / "model/distress/phase2"
SNAPSHOT_DIR = ROOT / ".hf_cache/distilbert-base-uncased" / MODEL_REVISION
FREEZE_NAME = "experiment_freeze.json"
HEAD_NAME = "distilbert_head.safetensors"
FREEZE_SHA256 = "c36a4369f1d01f3be7480a4dae61bd94d74ecd1126d046d51f4030a91ecee234"
HEAD_SHA256 = "3d789962d70abe48b5982476e0cfd169b9938685b768fd37d78c28f9e754c253"
MAX_SEQUENCE_LENGTH = 40
MAX_MODEL_CHARACTERS = 8192
RUNTIME_PACKAGES = (
    "torch", "transformers", "huggingface-hub", "tokenizers", "safetensors",
    "numpy", "scikit-learn", "scipy", "joblib",
)
_INIT_LOCK = Lock()


def _verified_freeze(artifact_dir: Path) -> dict:
    content = (artifact_dir / FREEZE_NAME).read_bytes()
    if sha256(content).hexdigest() != FREEZE_SHA256:
        raise ValueError("Unapproved distress experiment manifest")
    freeze = json.loads(content)
    selected = freeze["selected"]
    if (selected["model"] != "distilbert" or selected["threshold"] != THRESHOLD
            or selected["passes_gate"] is not True or freeze["label_order"] != list(LABEL_ORDER)
            or freeze["max_sequence_length"] != MAX_SEQUENCE_LENGTH
            or freeze["preprocessing"] != PREPROCESSING
            or freeze["architecture"]["distilbert"] != TRAINING["distilbert"]
            or freeze["files"][HEAD_NAME] != HEAD_SHA256):
        raise ValueError("Incompatible distress runtime metadata")
    environment = freeze["environment"]
    if (platform.python_version() != environment["python"]
            or any(version(name) != environment["packages"][name] for name in RUNTIME_PACKAGES)):
        raise ValueError("Incompatible distress runtime package versions")
    return freeze


def _verify_snapshot(directory: Path, entry: dict) -> None:
    if (entry["model_id"], entry["revision"]) != (MODEL_ID, MODEL_REVISION):
        raise ValueError("Unapproved public encoder revision")
    hashes = entry["file_sha256"]
    if set(hashes) != set(SNAPSHOT_FILES):
        raise ValueError("Incomplete local encoder file inventory")
    for name, expected in hashes.items():
        if file_sha256(directory / name) != expected:
            raise ValueError("Encoder snapshot checksum mismatch")


@dataclass(frozen=True)
class DistressRuntime:
    model: FrozenDistressEncoder
    tokenizer: object

    @torch.inference_mode()
    def score(self, text: str) -> float | None:
        if len(text) > MAX_MODEL_CHARACTERS:
            return None
        cleaned = clean_text(text)
        if not any(char.isalnum() for char in cleaned):
            return None
        encoded = self.tokenizer(cleaned, return_tensors="pt", truncation=False, verbose=False)
        token_ids = encoded["input_ids"]
        if token_ids.shape[-1] > MAX_SEQUENCE_LENGTH:
            return None
        features = self.model.encoder(input_ids=token_ids, attention_mask=encoded["attention_mask"])
        logits = self.model.head(features.last_hidden_state[:, 0, :])
        return float(positive_scores(logits)[0])


def load_runtime(
    artifact_dir: Path = ARTIFACT_DIR, snapshot_dir: Path = SNAPSHOT_DIR,
) -> DistressRuntime:
    """Load only the selected head, pinned snapshot and trusted manifest."""
    freeze = _verified_freeze(artifact_dir)
    content = (artifact_dir / HEAD_NAME).read_bytes()
    if sha256(content).hexdigest() != HEAD_SHA256:
        raise ValueError("Distress head checksum mismatch")
    _verify_snapshot(snapshot_dir, freeze["encoder_snapshot"])
    encoder, tokenizer = load_pretrained(snapshot_dir)
    config = freeze["architecture"]["distilbert"]
    model = FrozenDistressEncoder(encoder, hidden_size=config["hidden_size"], dropout=config["dropout"])
    state = load_safetensors(content)
    expected = model.head.state_dict()
    if set(state) != set(expected) or any(
        tensor.shape != expected[name].shape or tensor.dtype != expected[name].dtype
        or not torch.isfinite(tensor).all().item() for name, tensor in state.items()
    ):
        raise ValueError("Incompatible distress head state")
    model.head.load_state_dict(state, strict=True)
    model.requires_grad_(False)
    model.cpu().eval()
    return DistressRuntime(model, tokenizer)


@lru_cache(maxsize=1)
def _cached_runtime() -> DistressRuntime:
    return load_runtime()


def predict_positive_score(text: str) -> float | None:
    if len(text) > MAX_MODEL_CHARACTERS:
        return None
    # Serialize first loads so concurrent requests share one successful initialization.
    with _INIT_LOCK:
        runtime = _cached_runtime()
    return runtime.score(text)
