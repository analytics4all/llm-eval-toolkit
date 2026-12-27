"""Optional local Hugging Face model adapters.

No document text is sent to a hosted inference API. Model downloads are needed
on first use unless an existing local model is selected.
"""
from typing import Sequence

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_NLI_MODEL = "cross-encoder/nli-deberta-v3-base"


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL, *,
                 revision: str | None = None, device: str = "cpu",
                 local_files_only: bool = False, batch_size: int = 32):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError("Install the semantic extra: pip install '.[semantic]'") from exc
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.model = SentenceTransformer(
            model_name, revision=revision, device=device,
            trust_remote_code=False, local_files_only=local_files_only,
            model_kwargs={"use_safetensors": True},
        )
        self.batch_size = batch_size
        self.metadata = {"adapter": type(self).__name__, "model_id": model_name,
                         "requested_revision": revision, "device": device,
                         "max_input_tokens": self.model.max_seq_length}

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        for i, text in enumerate(texts, 1):
            ids = self.model.tokenizer(text, truncation=False, add_special_tokens=True,
                                       verbose=False)["input_ids"]
            if len(ids) > self.model.max_seq_length:
                raise ValueError(f"Embedding unit {i} exceeds model token limit; split it into shorter units")
        return self.model.encode(list(texts), batch_size=self.batch_size,
                                 normalize_embeddings=True, convert_to_numpy=True,
                                 show_progress_bar=False).tolist()


class TransformersNLIScorer:
    def __init__(self, model_name: str = DEFAULT_NLI_MODEL, *,
                 revision: str | None = None, device: str = "cpu",
                 local_files_only: bool = False, batch_size: int = 8):
        try:
            import torch
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
        except ImportError as exc:
            raise RuntimeError("Install the semantic extra: pip install '.[semantic]'") from exc
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        kwargs = {"revision": revision, "local_files_only": local_files_only,
                  "trust_remote_code": False}
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, **kwargs)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name, use_safetensors=True, **kwargs).to(device).eval()
        self.torch, self.device, self.batch_size = torch, device, batch_size
        self.labels = {int(k): str(v).casefold() for k, v in self.model.config.id2label.items()}
        if (set(self.labels) != {0, 1, 2}
                or set(self.labels.values()) != {"entailment", "contradiction", "neutral"}):
            raise ValueError("NLI model must expose three named labels (entailment, contradiction, neutral)")
        limits = [self.tokenizer.model_max_length, getattr(self.model.config, "max_position_embeddings", None)]
        limits = [x for x in limits if isinstance(x, int) and 0 < x < 10**7]
        if not limits:
            raise ValueError("NLI model must expose an explicit maximum input length")
        self.max_length = min(limits)
        self.metadata = {"adapter": type(self).__name__, "model_id": model_name,
                         "requested_revision": revision, "device": device,
                         "max_input_tokens": self.max_length, "label_mapping": self.labels}

    def predict(self, pairs: Sequence[tuple[str, str]]) -> list[dict[str, float]]:
        results = []
        for start in range(0, len(pairs), self.batch_size):
            batch = pairs[start:start+self.batch_size]
            premises, hypotheses = zip(*batch)
            encoded = self.tokenizer(list(premises), list(hypotheses),
                                     truncation=False, padding=False, verbose=False)
            for i, ids in enumerate(encoded["input_ids"], start+1):
                if len(ids) > self.max_length:
                    raise ValueError(f"NLI pair {i} exceeds model token limit; split evidence or claim")
            model_inputs = self.tokenizer.pad(encoded, padding=True, return_tensors="pt")
            model_inputs = {k: v.to(self.device) for k, v in model_inputs.items()}
            with self.torch.inference_mode():
                logits = self.model(**model_inputs).logits
                probabilities = self.torch.softmax(logits.float(), dim=-1).cpu().tolist()
            results.extend({self.labels[i]: p for i, p in enumerate(row)} for row in probabilities)
        return results


class LocalOnnxNLI:
    """CPU inference with an explicitly supplied local DeBERTa NLI export."""

    def __init__(self, directory):
        import hashlib
        import json
        try:
            import onnxruntime as ort
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise RuntimeError("Install the policy extra for local ONNX inference") from exc
        config = json.loads((directory/"config.json").read_text(encoding="utf-8"))
        self.labels = [config["id2label"][str(i)].lower() for i in range(3)]
        if set(self.labels) != {"neutral", "entailment", "contradiction"}:
            raise ValueError("Expected explicit three-way NLI labels")
        self.limit = config["max_position_embeddings"]
        self.tokenizer = Tokenizer.from_file(str(directory/"tokenizer.json"))
        self.tokenizer.no_truncation()
        self.tokenizer.enable_padding(pad_id=config.get("pad_token_id", 0))
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(str(directory/"model_quantized.onnx"), options,
                                            providers=["CPUExecutionProvider"])
        self.metadata = dict(adapter="LocalOnnxNLI", runtime=ort.__version__, labels=self.labels,
                             files={n: hashlib.sha256((directory/n).read_bytes()).hexdigest()
                                    for n in ("config.json", "tokenizer.json", "model_quantized.onnx")})

    def predict(self, pairs):
        import numpy as np
        encoded = self.tokenizer.encode_batch(pairs)
        if any(len(v.ids) > self.limit for v in encoded):
            raise ValueError("NLI pair exceeds model input limit")
        inputs = {"input_ids": [v.ids for v in encoded], "attention_mask": [v.attention_mask for v in encoded],
                  "token_type_ids": [v.type_ids for v in encoded]}
        features = {v.name: np.asarray(inputs[v.name], dtype=np.int64) for v in self.session.get_inputs()}
        logits = self.session.run(None, features)[0]
        weights = np.exp(logits - logits.max(axis=1, keepdims=True))
        return [dict(zip(self.labels, row, strict=True))
                for row in (weights/weights.sum(axis=1, keepdims=True)).tolist()]
