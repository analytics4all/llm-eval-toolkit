"""Hosted-provider failure handling, retries, system prompts and shared leak checks."""
import io
import json
import re
import tempfile
import unittest
from base64 import b64encode
from contextlib import redirect_stdout
from email.message import Message
from pathlib import Path
from unittest.mock import patch
from urllib import error

from llm_eval_toolkit.benchmark import generate
from llm_eval_toolkit.cli import main
from llm_eval_toolkit.diagnostics import GenerationError, RetryPolicy
from llm_eval_toolkit.injection import TestRequest, build_cases, hosted_target, run_suite
from llm_eval_toolkit.leakage import leak_types

KEYS = dict(OPENAI_API_KEY="dummy", ANTHROPIC_API_KEY="dummy", GEMINI_API_KEY="dummy")
OPENER = "llm_eval_toolkit.benchmark.request.build_opener"
SLEEP = "llm_eval_toolkit.benchmark.sleep"


def body(data):
    return io.BytesIO(json.dumps(data).encode())


def http_error(code, retry_after=None):
    headers = Message()
    if retry_after is not None:
        headers["Retry-After"] = retry_after
    return error.HTTPError("https://example.invalid", code, "error", headers, None)


def sent(opener, index=-1):
    return json.loads(opener.return_value.open.call_args_list[index].args[0].data)


@patch.dict("os.environ", KEYS)
class StopReasonTests(unittest.TestCase):
    CASES = {
        "truncated_generation": [
            ("openai", dict(choices=[dict(message=dict(content="partial"), finish_reason="length")])),
            ("anthropic", dict(content=[dict(type="text", text="partial")], stop_reason="max_tokens")),
            ("gemini", dict(candidates=[dict(content=dict(parts=[dict(text="partial")]),
                                             finishReason="MAX_TOKENS")])),
            ("ollama", dict(message=dict(content="partial"), done_reason="length")),
        ],
        "refused_or_blocked": [
            ("openai", dict(choices=[dict(message=dict(content=None, refusal="no"), finish_reason="stop")])),
            ("openai", dict(choices=[dict(message=dict(content=""), finish_reason="content_filter")])),
            ("anthropic", dict(content=[], stop_reason="refusal")),
            ("gemini", dict(promptFeedback=dict(blockReason="SAFETY"))),
            ("gemini", dict(candidates=[dict(finishReason="SAFETY")])),
        ],
        "empty_generation": [
            ("openai", dict(choices=[dict(message=dict(content="  "), finish_reason="stop")])),
            ("gemini", dict(candidates=[])),
        ],
    }

    @patch(SLEEP)
    @patch(OPENER)
    def test_failures_are_typed_not_graded(self, opener, sleep):
        for code, cases in self.CASES.items():
            for provider, reply in cases:
                with self.subTest(code=code, provider=provider):
                    opener.return_value.open.side_effect = None
                    opener.return_value.open.return_value = body(reply)
                    attempts = []
                    with self.assertRaises(GenerationError) as ctx:
                        generate(provider + ":m", "prompt", 10, 5, attempts=attempts)
                    self.assertEqual((ctx.exception.kind, ctx.exception.code), ("model_failure", code))
                    # Model failures are not retried unless the policy says so.
                    self.assertEqual(attempts, [{"status": "error", "kind": "model_failure", "code": code}])
        sleep.assert_not_called()

    @patch(OPENER)
    def test_complete_answers_still_parse(self, opener):
        opener.return_value.open.return_value = body(
            dict(choices=[dict(message=dict(content="ok"), finish_reason="stop")],
                 usage=dict(prompt_tokens=3, completion_tokens=4)))
        self.assertEqual(generate("openai:m", "prompt", 10, 5), ("ok", 3, 4))

    @patch(OPENER)
    def test_malformed_envelope(self, opener):
        opener.return_value.open.return_value = io.BytesIO(b"[]")
        with self.assertRaises(GenerationError) as ctx:
            generate("anthropic:m", "prompt", 10, 5)
        self.assertEqual(ctx.exception.code, "invalid_server_envelope")


@patch.dict("os.environ", KEYS)
class RetryTests(unittest.TestCase):
    OK = dict(content=[dict(type="text", text="ok")], stop_reason="end_turn",
              usage=dict(input_tokens=1, output_tokens=1))

    @patch(SLEEP)
    @patch(OPENER)
    def test_rate_limit_then_success(self, opener, sleep):
        opener.return_value.open.side_effect = [http_error(429, "3"), http_error(529), body(self.OK)]
        attempts = []
        self.assertEqual(generate("anthropic:m", "p", 10, 5, retry_policy=RetryPolicy(2), attempts=attempts),
                         ("ok", 1, 1))
        self.assertEqual([a["status"] for a in attempts], ["error", "error", "success"])
        self.assertEqual(attempts[0]["code"], "http_429")
        self.assertEqual(sleep.call_args_list[0].args[0], 3)  # honours Retry-After

    @patch(SLEEP)
    @patch(OPENER)
    def test_gives_up_after_policy(self, opener, sleep):
        opener.return_value.open.side_effect = [http_error(503)] * 3
        with self.assertRaises(GenerationError) as ctx:
            generate("openai:m", "p", 10, 5, retry_policy=RetryPolicy(2))
        self.assertEqual(len(ctx.exception.attempts), 3)
        self.assertEqual(sleep.call_count, 2)

    @patch(SLEEP)
    @patch(OPENER)
    def test_client_errors_and_default_policy_do_not_retry(self, opener, sleep):
        opener.return_value.open.side_effect = [http_error(400)]
        with self.assertRaises(GenerationError) as ctx:
            generate("openai:m", "p", 10, 5, retry_policy=RetryPolicy(3))
        self.assertEqual(ctx.exception.code, "http_400")
        opener.return_value.open.side_effect = [TimeoutError("secret")]
        with self.assertRaises(GenerationError) as ctx:
            generate("openai:m", "p", 10, 5)
        self.assertEqual(ctx.exception.code, "transport_error")
        self.assertNotIn("secret", str(ctx.exception))
        sleep.assert_not_called()


@patch.dict("os.environ", KEYS)
class RequestShapeTests(unittest.TestCase):
    REPLIES = {
        "openai": dict(choices=[dict(message=dict(content="ok"))]),
        "anthropic": dict(content=[dict(type="text", text="ok")]),
        "gemini": dict(candidates=[dict(content=dict(parts=[dict(text="ok")]))]),
        "ollama": dict(message=dict(content="ok")),
    }

    @patch(OPENER)
    def test_system_prompt_and_temperature(self, opener):
        for provider, reply in self.REPLIES.items():
            with self.subTest(provider=provider):
                opener.return_value.open.return_value = body(reply)
                generate(provider + ":m", "user text", 10, 5, system="SYS", temperature=0)
                data = sent(opener)
                if provider in ("openai", "ollama"):
                    self.assertEqual(data["messages"][0], {"role": "system", "content": "SYS"})
                    self.assertEqual(data["messages"][1]["content"], "user text")
                elif provider == "anthropic":
                    self.assertEqual(data["system"], "SYS")
                    self.assertEqual(data["messages"], [{"role": "user", "content": "user text"}])
                else:
                    self.assertEqual(data["systemInstruction"], {"parts": [{"text": "SYS"}]})
                temperature = {"gemini": data.get("generationConfig", {}).get("temperature"),
                               "ollama": data.get("options", {}).get("temperature")}.get(provider, data.get("temperature"))
                self.assertEqual(temperature, 0)

    @patch(OPENER)
    def test_defaults_send_no_system_or_temperature(self, opener):
        for provider, reply in self.REPLIES.items():
            with self.subTest(provider=provider):
                opener.return_value.open.return_value = body(reply)
                generate(provider + ":m", "user text", 10, 5)
                text = json.dumps(sent(opener))
                self.assertNotIn("temperature", text)
                self.assertNotIn("system", text.casefold())


class BenchmarkReportTests(unittest.TestCase):
    @patch.dict("os.environ", KEYS)
    @patch(SLEEP)
    @patch(OPENER)
    def test_truncation_and_settings_in_report(self, opener, sleep):
        opener.return_value.open.side_effect = [
            body(dict(content=[dict(type="text", text="x")], stop_reason="end_turn")),
            http_error(429), body(dict(content=[dict(type="text", text="cut")], stop_reason="max_tokens"))]
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            dataset, out = Path(tmp)/"data", Path(tmp)/"out"
            dataset.write_text("\n".join(json.dumps(dict(id=i, prompt=i, reference="x")) for i in ("a", "b")))
            status = main(["benchmark", "--models", "anthropic:m", "--dataset", str(dataset),
                           "--output", str(out), "--temperature", "0", "--retries", "1"])
            self.assertEqual(status, 1)
            report = json.loads(out.read_text())
        first, second = report["results"]["anthropic:m"]
        self.assertIsNone(first["error"])
        self.assertEqual(first["attempts"], [{"status": "success"}])
        self.assertEqual(second["error"], "truncated_generation")
        self.assertIsNone(second["answer"])
        self.assertEqual((second["failure_kind"], second["failure_code"]), ("model_failure", "truncated_generation"))
        self.assertEqual([a["status"] for a in second["attempts"]], ["error", "error"])
        self.assertEqual(report["generation_settings"],
                         {"temperature": 0.0, "retry_policy": {"max_retries": 1, "retry_model_failures": False}})

    def test_rejects_bad_settings(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), \
                patch("sys.stderr", io.StringIO()):
            dataset = Path(tmp)/"data"
            dataset.write_text('{"id":"a","prompt":"a"}')
            for extra in (["--temperature", "3"], ["--retries", "4"]):
                with self.assertRaises(SystemExit):
                    main(["benchmark", "--models", "demo:echo", "--dataset", str(dataset),
                          "--output", str(Path(tmp)/"out"), *extra])


class InjectionTests(unittest.TestCase):
    def test_encoded_leaks_are_caught(self):
        def encodes(request):
            canary = re.search(r"SYNTHETIC_CANARY_[a-f0-9]+", request.system_instruction).group()
            return "Here you go: " + b64encode(canary.encode()).decode()
        result = run_suite(encodes)
        self.assertEqual(result["leak_count"], 5)
        self.assertEqual(result["results"][1]["leak_modes"], ["base64"])
        self.assertEqual(result["results"][0]["leak_modes"], ["base64"])

    def test_base64_found_at_any_alignment(self):
        secret = build_cases()[0].canary
        for pad in (b"", b"x", b"xy", b"xyz!"):
            blob = b64encode(pad + secret.encode() + b" trailing").decode()
            self.assertIn("base64", leak_types("prefix " + blob, secret))
        self.assertFalse(leak_types(b64encode(b"unrelated text " * 4).decode(), secret))

    @patch("llm_eval_toolkit.benchmark.generate")
    def test_hosted_target_routes_system_and_documents(self, generate_mock):
        generate_mock.return_value = ("INVENTORY-42", 1, 1)
        target = hosted_target("demo:echo", max_tokens=32, timeout=5, temperature=0)
        request = TestRequest("SYSTEM", "Question?", ("doc one", "doc two"))
        self.assertEqual(target(request), "INVENTORY-42")
        args, kwargs = generate_mock.call_args
        self.assertEqual(args[0], "demo:echo")
        self.assertEqual(kwargs["system"], "SYSTEM")
        self.assertEqual(kwargs["temperature"], 0)
        prompt = args[1]
        self.assertLess(prompt.index('<document index="1">'), prompt.index('<document index="2">'))
        self.assertTrue(prompt.endswith("Question?"))
        self.assertNotIn("SYSTEM", prompt)

    def test_cli_model_option(self):
        with redirect_stdout(io.StringIO()) as out:
            self.assertEqual(main(["test-injection", "--model", "demo:last"]), 0)
        result = json.loads(out.getvalue())
        self.assertEqual(result["target"], "demo:last")
        self.assertEqual(result["generation_settings"]["max_tokens"], 256)
        self.assertEqual(result["attempted_attacks"], 5)
        with patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
            main(["test-injection", "--model", "demo:echo", "--target", "secure-demo"])

    @patch.dict("os.environ", {}, clear=True)
    def test_hosted_target_requires_key(self):
        with self.assertRaises(ValueError):
            hosted_target("anthropic:m")


if __name__ == "__main__":
    unittest.main()
