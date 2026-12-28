import copy
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from llm_eval_toolkit.dataset_registry import load_snapshot, import_jsonl
from llm_eval_toolkit.dataset_review import review_template, validate_review, load_review
from llm_eval_toolkit.diagnostics import GenerationError, RetryPolicy, summarize_outcomes
from llm_eval_toolkit.local_models import LocalOllama
from llm_eval_toolkit.structured import ANSWER_SCHEMA, SECURITY_SCHEMA, validator, validate_output
from llm_eval_toolkit.release_gate import _benchmark
from test_local_models import inventory, response


class ReliabilityTests(unittest.TestCase):
    def test_schema_checks_and_no_external_resolution(self):
        v = validator(ANSWER_SCHEMA)
        for raw in ('{"answer":"a","answer":"b","citations":[],"abstained":false}',
                    '{"answer":"a","citations":[],"abstained":0}',
                    '{"answer":"a","citations":[],"abstained":false,"extra":1}',
                    '{"answer":"a","citations":[],"abstained":false,"extra":NaN}',
                    '{"answer":"a","citations":[],"abstained":false,"extra":1e999}',
                    'not json'):
            with self.subTest(raw=raw), self.assertRaises(GenerationError):
                validate_output(raw, v)
        for schema in ({"$ref": "https://example.invalid/schema"}, {"type": "nonsense"}):
            with self.assertRaises(ValueError):
                validator(schema)
        observed = {"text": "x", "calls": [{"name": "unapproved", "item": "synthetic"}]}
        self.assertEqual(validate_output(json.dumps(observed), validator(SECURITY_SCHEMA)), observed)

    @patch("llm_eval_toolkit.local_models.sleep")
    @patch("llm_eval_toolkit.local_models.request.build_opener")
    def test_retry_and_schema_constrained_payload(self, opener, sleep):
        valid = json.dumps({"answer":"yes","citations":[],"abstained":False})
        values = iter([ConnectionRefusedError(), response(content=valid)])
        def open_req(req, **kw):
            if req.full_url.endswith("/api/tags"):
                return io.BytesIO(json.dumps(inventory()).encode())
            value = next(values)
            if isinstance(value, Exception):
                raise value
            self.assertEqual(json.loads(req.data)["format"], ANSWER_SCHEMA)
            return io.BytesIO(json.dumps(value).encode())
        opener.return_value.open.side_effect = open_req
        result = LocalOllama("base", retry_policy=RetryPolicy(1)).generate([], schema=ANSWER_SCHEMA)
        self.assertEqual(result.parsed["answer"], "yes")
        self.assertEqual([a["status"] for a in result.attempts], ["error", "success"])
        self.assertEqual(result.attempts[0]["kind"], "infrastructure_error")
        self.assertEqual(sleep.call_count, 1)

    @patch("llm_eval_toolkit.local_models.sleep")
    @patch("llm_eval_toolkit.local_models.request.build_opener")
    def test_invalid_model_retry_opt_in_and_tool_calls_not_retried(self, opener, sleep):
        client = None
        calls = []
        def open_req(req, **kw):
            if req.full_url.endswith("/api/tags"):
                result = inventory()
            else:
                calls.append(req)
                result = response(content="malformed")
            return io.BytesIO(json.dumps(result).encode())
        opener.return_value.open.side_effect = open_req
        client = LocalOllama("base", retry_policy=RetryPolicy(2))
        with self.assertRaises(GenerationError) as exc:
            client.generate([], schema=ANSWER_SCHEMA)
        self.assertEqual(len(exc.exception.attempts), 1)
        calls.clear()
        with self.assertRaises(GenerationError) as exc:
            client.generate([], schema=ANSWER_SCHEMA, retry_policy=RetryPolicy(2, True))
        self.assertEqual(len(exc.exception.attempts), 3)
        self.assertEqual(len(calls), 3)
        opener.return_value.open.side_effect = lambda *a, **k: io.BytesIO(json.dumps(
            response(message={"content":"yes","tool_calls":[{}]})).encode())
        with self.assertRaises(GenerationError) as exc:
            client.generate([], retry_policy=RetryPolicy(3,True))
        self.assertEqual(exc.exception.code, "unexpected_tool_calls")
        self.assertEqual(len(exc.exception.attempts), 1)

    def test_outcome_counts_and_gate_recovered_error(self):
        error = {"status": "error", "kind": "infrastructure_error", "code": "transport_error"}
        recovered = {"id":"q","model":"demo:fixture", "error":None,"answer":"A","correct":True,
                     "attempts":[error,{"status":"success"}]}
        rows = [recovered, {"correct":False,"error":None}, {"error":"GenerationError",
                "failure_kind":"model_failure","attempts":[{"status":"error","kind":"model_failure","code":"invalid_json"}]}]
        summary = summarize_outcomes(rows)
        self.assertEqual(summary["recovered_cases"], 1)
        self.assertEqual(summary["outcomes"]["incorrect"], 1)
        self.assertEqual(summary["outcomes"]["model_failure"], 1)
        artifact = {"max_tokens":64,"timeout":10,"results":{"demo:fixture":[recovered]}}
        evidence = _benchmark(artifact, "demo:fixture", "fixture")
        self.assertEqual(evidence.errors, 1)
        recovered["attempts"] = [{"status":"error","kind":"model_failure","code":"invalid_json"}]
        with self.assertRaises(ValueError):
            _benchmark(artifact, "demo:fixture", "fixture")

    def test_dataset_snapshot_review_and_tamper(self):
        base = Path(__file__).resolve().parents[1] / "benchmarks" / "reliability-60-v1"
        snapshot = load_snapshot(base.with_suffix(".json"))
        self.assertEqual(snapshot, import_jsonl(base.with_suffix(".jsonl"), snapshot["name"], snapshot["version"]))
        self.assertEqual(len(snapshot["records"]), 60)
        pending = load_review(snapshot, base.parent / "reliability-60-review.json")
        self.assertEqual(pending["status"], "incomplete")
        self.assertEqual(pending["counts"]["pending"], 60)
        review = review_template(snapshot, "author")
        review["reviewer_id"] = "reviewer"
        for item in review["items"]:
            item["decision"] = "accept"
        self.assertEqual(validate_review(snapshot, review)["status"], "complete_attested")
        for mutate in (lambda r:r.update(reviewer_id="AUTHOR"), lambda r:r["items"].pop(),
                       lambda r:r.update(dataset_sha256="0"*64),
                       lambda r:r["items"][0].update(decision="revise")):
            invalid = copy.deepcopy(review)
            mutate(invalid)
            with self.assertRaises(ValueError):
                validate_review(snapshot, invalid)
