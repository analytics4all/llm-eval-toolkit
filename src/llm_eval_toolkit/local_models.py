"""Explicit local-only Ollama adapter. No automatic downloads or hosted fallback."""
import json
import math
import re
from dataclasses import dataclass
from urllib import request

from .benchmark import NoRedirect

BASE_URL = "http://127.0.0.1:11434"
MAX_BODY = 16 * 1024 * 1024


def model_name(name):
    if (not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*(?::[A-Za-z0-9][A-Za-z0-9_.-]*)?", name)
            or "cloud" in re.split(r"[:_.-]", name.casefold())):
        raise ValueError("Use a locally installed non-cloud Ollama model name[:tag]")
    return name if ":" in name else name + ":latest"


@dataclass(frozen=True)
class Generation:
    text: str
    input_tokens: int | None
    output_tokens: int | None


class LocalOllama:
    """Only trusts a user-controlled local daemon; disable its cloud features separately."""

    def __init__(self, name, *, max_tokens=128, timeout=120, seed=42, expected_digest=None):
        self.name = model_name(name)
        if (type(max_tokens) is not int or not 0 < max_tokens <= 32768
                or type(timeout) not in (int, float) or not 0 < timeout < math.inf
                or type(seed) is not int or not 0 <= seed < 2**31):
            raise ValueError("Invalid generation settings")
        if expected_digest is not None and not re.fullmatch(r"[a-f0-9]{64}", expected_digest):
            raise ValueError("Expected digest must be a lowercase SHA-256")
        self.max_tokens, self.timeout, self.seed = max_tokens, timeout, seed
        self._opener = request.build_opener(request.ProxyHandler({}), NoRedirect())
        self.digest = self._installed_digest()
        if expected_digest is not None and self.digest != expected_digest:
            raise ValueError("Installed model digest does not match pin")

    def _call(self, route, body=None):
        req = request.Request(BASE_URL + route,
                              None if body is None else json.dumps(body, allow_nan=False).encode("utf-8"),
                              {"Content-Type": "application/json"})
        with self._opener.open(req, timeout=self.timeout) as response:
            data = response.read(MAX_BODY + 1)
        if len(data) > MAX_BODY:
            raise ValueError("Local response exceeds size limit")
        result = json.loads(data)
        if not isinstance(result, dict) or "error" in result:
            raise ValueError("Invalid local model response")
        return result

    def _installed_digest(self):
        models = self._call("/api/tags").get("models")
        if not isinstance(models, list):
            raise ValueError("Invalid installed-model inventory")
        matches = [r for r in models if isinstance(r, dict) and r.get("name") == self.name]
        if len(matches) != 1:
            raise ValueError("Requested model is not uniquely installed; no automatic downloads")
        row = matches[0]
        digest = row.get("digest")
        if (not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest)
                or type(row.get("size")) is not int or row["size"] <= 0
                or row.get("remote_model") or row.get("remote_host")):
            raise ValueError("Model is not a verifiable local installation")
        return digest

    def verify_identity(self):
        if self._installed_digest() != self.digest:
            raise ValueError("Local model digest changed during evaluation")

    @property
    def metadata(self):
        return {"provider": "ollama", "endpoint": BASE_URL, "model": self.name,
                "digest": self.digest, "temperature": 0, "seed": self.seed,
                "max_tokens": self.max_tokens, "timeout": self.timeout}

    def generate(self, messages, *, json_mode=False):
        body = {"model": self.name, "messages": messages, "stream": False,
                "options": {"temperature": 0, "seed": self.seed, "num_predict": self.max_tokens}}
        if json_mode:
            body["format"] = "json"
        data = self._call("/api/chat", body)
        # A successful HTTP status alone isn't a complete generation.
        message = data.get("message")
        if (data.get("done") is not True or data.get("model") != self.name
                or data.get("done_reason") == "length"
                or not isinstance(message, dict) or message.get("tool_calls")
                or not isinstance(message.get("content"), str) or not message["content"].strip()):
            raise ValueError("Incomplete, mismatched or invalid model generation")
        counts = (data.get("prompt_eval_count"), data.get("eval_count"))
        if any(c is not None and (type(c) is not int or c < 0) for c in counts):
            raise ValueError("Invalid token usage")
        return Generation(message["content"], *counts)

    def __call__(self, messages):
        return self.generate(messages, json_mode=True).text
