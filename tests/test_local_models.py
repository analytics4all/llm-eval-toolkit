import io
import json
from argparse import Namespace
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.request import ProxyHandler

from llm_eval_toolkit.dataset_registry import create_snapshot, save_snapshot
from llm_eval_toolkit.local_models import LocalOllama
from llm_eval_toolkit.local_benchmark import run_local
from examples.reference_application import run as reference_run

HEX = "a"*64
HEX2 = "b"*64


def inventory(digest=HEX):
    return {"models": [{"name": name, "size": 10, "digest": digest}
                       for name in ("base:latest", "candidate:latest")]}


def response(name="base:latest", content="yes", **kwargs):
    data = {"model": name, "done": True, "done_reason": "stop", "message": {"content": content},
            "prompt_eval_count": 4, "eval_count": 2}
    data.update(kwargs)
    return data


def transport(req, **kwargs):
    if req.full_url.endswith("/api/tags"):
        return io.BytesIO(json.dumps(inventory()).encode())
    body = json.loads(req.data)
    return io.BytesIO(json.dumps(response(body["model"])).encode())


class LocalModelsTests(unittest.TestCase):
    @patch("llm_eval_toolkit.local_models.request.build_opener")
    def test_loopback_and_settings(self, opener):
        opener.return_value.open.side_effect = transport
        client = LocalOllama("base", seed=123, expected_digest=HEX)
        result = client.generate([{"role": "user", "content": "prompt"}])
        self.assertEqual((result.text, result.input_tokens, result.output_tokens), ("yes", 4, 2))
        req = opener.return_value.open.call_args.args[0]
        self.assertEqual(req.full_url, "http://127.0.0.1:11434/api/chat")
        self.assertEqual(json.loads(req.data)["options"]["seed"], 123)
        self.assertEqual(client.metadata["digest"], HEX)
        self.assertEqual(opener.call_args.args[0].proxies, {})
        self.assertIsNone(opener.call_args.args[1].redirect_request(None))
        client.verify_identity()

    @patch("llm_eval_toolkit.local_models.request.build_opener")
    def test_cloud_and_missing_models_fail_before_prompt(self, opener):
        for name in ("qwen:cloud", "model-cloud:latest", "https://example.org", "ns/model"):
            with self.assertRaises(ValueError):
                LocalOllama(name)
        opener.assert_not_called()
        for rows in ([], [{"name":"base:latest","digest":HEX,"size":0}],
                     [{"name":"base:latest","digest":HEX,"size":20,"remote_host":"https://example.org"}]):
            opener.return_value.open.side_effect = lambda *a, **k: io.BytesIO(json.dumps({"models": rows}).encode())
            with self.assertRaises(ValueError):
                LocalOllama("base")

    @patch("llm_eval_toolkit.local_models.request.build_opener")
    def test_digest_drift_and_incomplete_response(self, opener):
        opener.return_value.open.side_effect = transport
        client = LocalOllama("base")
        for invalid in (response(done=False), response(done_reason="length"), response(name="other:latest"),
                        response(prompt_eval_count=-1), response(message={"content":"yes","tool_calls":[{}]})):
            opener.return_value.open.side_effect = lambda *a, **k: io.BytesIO(json.dumps(invalid).encode())
            with self.assertRaises(ValueError):
                client.generate([])
        opener.return_value.open.side_effect = lambda *a, **k: io.BytesIO(json.dumps(inventory(HEX2)).encode())
        with self.assertRaisesRegex(ValueError, "digest changed"):
            client.verify_identity()

    @patch("llm_eval_toolkit.local_models.request.build_opener")
    def test_local_benchmark_dataset_cluster_and_evidence(self, opener):
        opener.return_value.open.side_effect = transport
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            rows = [{"id": str(i), "prompt": f"Question {i}", "reference": "yes",
                     "category": "test", "split": "test", **({"group_id":"related"} if i < 2 else {})}
                    for i in range(3)]
            snapshot = create_snapshot(rows, "example", "1.0.0")
            save_snapshot(root/"dataset.json", snapshot)
            args = Namespace(dataset=root/"dataset.json", split="test", models=["base", "candidate"],
                             output=root/"result.json", max_tokens=32, seed=42, timeout=10)
            self.assertEqual(run_local(args), 0)
            report = json.loads(args.output.read_text())
            self.assertEqual(report["dataset"]["sha256"], snapshot["sha256"])
            self.assertEqual(report["summary"]["demo:ollama:base:latest"]["strict_accuracy"], 1)
            self.assertEqual(report["comparisons"][0]["independent_units"], 2)
            self.assertEqual(report["comparisons"][0]["n"], 3)
            sent = [json.loads(c.args[0].data) for c in opener.return_value.open.call_args_list if c.args[0].data]
            self.assertTrue(all(set(p["messages"][0]) == {"role", "content"} for p in sent))
            self.assertFalse(any("reference" in p["messages"][0]["content"] for p in sent))

    @patch("llm_eval_toolkit.local_models.request.build_opener")
    def test_local_reference_gate_blocks_invalid_model_responses(self, opener):
        # Simulated transport only: the server produces invalid JSON for every generation.
        opener.return_value.open.side_effect = transport
        with TemporaryDirectory() as tmp:
            root = Path(tmp)/"reference"
            report = reference_run(root, "base", "candidate")
            self.assertEqual(report["decision"], "blocked")
            self.assertFalse(report["approved"])
            quality = json.loads((root/"candidate-quality.json").read_text())
            self.assertEqual(quality["model_metadata"]["digest"], HEX)
            self.assertEqual(quality["summary"]["demo:ollama:candidate:latest"]["success"], 0)

    @patch("llm_eval_toolkit.local_models.request.build_opener")
    def test_unavailable_local_service_no_artifacts(self, opener):
        opener.return_value.open.side_effect = ConnectionRefusedError()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)/"reference"
            with self.assertRaises(OSError):
                reference_run(root, "base", "candidate")
            self.assertFalse(root.exists())
