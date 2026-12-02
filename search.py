from dataclasses import dataclass
from hashlib import file_digest
import json
from pathlib import Path
import platform
import subprocess
from tempfile import NamedTemporaryFile

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


ROOT = Path(__file__).resolve().parent
MODEL_REVISION = "826711e54e001c83835913827a843d8dd0a1def9"
MODEL_URL = f"https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/{MODEL_REVISION}"
MODEL_FILES = {
    "tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
    "onnx/model_qint8_arm64.onnx": "4278337fd0ff3c68bfb6291042cad8ab363e1d9fbc43dcb499fe91c871902474",
    "onnx/model.onnx": "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452",
}


def model_file(remote_path: str) -> Path:
    directory = ROOT / "Models"
    directory.mkdir(exist_ok=True)
    target = directory / Path(remote_path).name

    def verified(path: Path) -> bool:
        with path.open("rb") as file:
            return file_digest(file, "sha256").hexdigest() == MODEL_FILES[remote_path]

    if target.is_file() and verified(target):
        return target

    with NamedTemporaryFile(dir=directory, suffix=".part", delete=False) as file:
        temporary = Path(file.name)
    try:
        subprocess.run(
            [
                "curl", "--fail", "--silent", "--show-error", "--location",
                "--retry", "2", "--max-time", "75",
                f"{MODEL_URL}/{remote_path}?download=true", "-o", str(temporary),
            ],
            check=True,
        )
        if not verified(temporary):
            raise ValueError(f"Checksum mismatch for {remote_path}")
        temporary.replace(target)
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError(f"Could not download {remote_path}. Check internet access and curl.") from error
    finally:
        temporary.unlink(missing_ok=True)
    return target


class Embedder:
    def __init__(self) -> None:
        self.tokenizer = Tokenizer.from_file(str(model_file("tokenizer.json")))
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        weight_file = (
            "onnx/model_qint8_arm64.onnx"
            if platform.machine().lower() in {"arm64", "aarch64"}
            else "onnx/model.onnx"
        )
        self.weight_name = Path(weight_file).name
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(
            str(model_file(weight_file)), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self.input_names = {item.name for item in self.session.get_inputs()}

    def encode(self, texts: list[str]) -> np.ndarray:
        batch = self.tokenizer.encode_batch(texts)
        inputs = {
            "input_ids": np.asarray([item.ids for item in batch], dtype=np.int64),
            "attention_mask": np.asarray([item.attention_mask for item in batch], dtype=np.int64),
            "token_type_ids": np.asarray([item.type_ids for item in batch], dtype=np.int64),
        }
        token_vectors, *_ = self.session.run(
            None, {name: inputs[name] for name in self.input_names}
        )
        mask = inputs["attention_mask"][:, :, None].astype(np.float32)
        pooled = (token_vectors * mask).sum(axis=1) / mask.sum(axis=1)
        return pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    department: str
    year: int
    doc_type: str
    access: str
    supervisor: str
    abstract: str


@dataclass(frozen=True)
class Filters:
    department: str | None = None
    year_from: int | None = None
    year_to: int | None = None
    doc_type: str | None = None
    supervisor: str | None = None
    access: str | None = None

    def matches(self, doc: Document) -> bool:
        return (
            (self.department is None or self.department == doc.department)
            and (self.year_from is None or doc.year >= self.year_from)
            and (self.year_to is None or doc.year <= self.year_to)
            and (self.doc_type is None or self.doc_type == doc.doc_type)
            and (self.supervisor is None or self.supervisor == doc.supervisor)
            and (self.access is None or self.access == doc.access)
        )


@dataclass(frozen=True)
class Hit:
    document: Document
    score: float


class VectorIndex:
    def __init__(self) -> None:
        data = json.loads((ROOT / "data/repository.json").read_text(encoding="utf-8"))
        self.documents = [Document(**record) for record in data]
        self.embedder = Embedder()
        self.vectors = self.embedder.encode(
            [f"{doc.title}. {doc.abstract}" for doc in self.documents]
        )
        self.open_documents = [doc for doc in self.documents if doc.access == "open"]

    def search(
        self,
        query: str,
        k: int = 5,
        filters: Filters = Filters(),
        *,
        strategy: str = "pre",
        threshold: float | None = None,
    ) -> list[Hit]:
        vector = self.embedder.encode([query])[0]
        return self.rank(vector, k, filters, strategy=strategy, threshold=threshold)

    def rank(
        self,
        vector: np.ndarray,
        k: int,
        filters: Filters = Filters(),
        *,
        strategy: str = "pre",
        threshold: float | None = None,
        allow_restricted: bool = False,
    ) -> list[Hit]:
        if strategy not in {"pre", "post"}:
            raise ValueError("Choose pre-filtering or post-filtering.")
        candidates = [
            i for i, doc in enumerate(self.documents)
            if (allow_restricted or doc.access == "open")
            and (strategy == "post" or filters.matches(doc))
        ]
        if not candidates:
            return []
        similarities = (self.vectors[candidates] @ vector).clip(-1.0, 1.0)
        ordered = np.argsort(-similarities, kind="stable")[:k]

        hits = []
        for position in ordered:
            score = float(similarities[position])
            doc = self.documents[candidates[position]]
            if threshold is not None and score < threshold:
                break
            if strategy == "pre" or filters.matches(doc):
                hits.append(Hit(doc, score))
        return hits
