import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from llm_eval_toolkit.cli import main
from llm_eval_toolkit.benchmark import generate


class BenchmarkTests(unittest.TestCase):
    @patch.dict("os.environ", OPENAI_API_KEY="dummy", GEMINI_API_KEY="dummy",
                ANTHROPIC_API_KEY="dummy")
    @patch("llm_eval_toolkit.benchmark.request.build_opener")
    def test_providers(self, opener):
        replies = {
            "openai": dict(choices=[dict(message=dict(content="ok"))],
                           usage=dict(prompt_tokens=3, completion_tokens=4)),
            "anthropic": dict(content=[dict(type="text", text="ok")],
                              usage=dict(input_tokens=3, output_tokens=4)),
            "gemini": dict(candidates=[dict(content=dict(parts=[dict(text="ok")]))],
                           usageMetadata=dict(promptTokenCount=3, candidatesTokenCount=3,
                                              thoughtsTokenCount=1)),
            "ollama": dict(message=dict(content="ok"), prompt_eval_count=3, eval_count=4)}
        for provider, reply in replies.items():
            opener.return_value.open.return_value = io.BytesIO(json.dumps(reply).encode())
            self.assertEqual(generate(provider+":test", "prompt", 100, 10), ("ok", 3, 4))
            req = opener.return_value.open.call_args.args[0]
            self.assertNotIn("dummy", req.full_url)
            self.assertIn("prompt", req.data.decode())

    @patch("llm_eval_toolkit.benchmark.generate")
    def test_partial_failure(self, generate_mock):
        generate_mock.side_effect = [("x", 2, 3), TimeoutError("secret"), ("y", None, None),
                                     ("x", 2, 3)]
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            dataset, out, prices = [Path(tmp)/name for name in ("data", "out", "prices")]
            dataset.write_text("\n".join(json.dumps(dict(id=i, prompt=i, reference="x"))
                                         for i in ("a", "b")))
            prices.write_text('{"ollama:a":[1,2]}')
            status = main(["benchmark", "--models", "ollama:a", "ollama:b",
                           "--prices", str(prices), "--dataset", str(dataset), "--output", str(out)])
            self.assertEqual(status, 1)
            self.assertNotIn("secret", out.read_text())
            report = json.loads(out.read_text())
            self.assertAlmostEqual(report["summary"]["ollama:a"]["usd"], 16e-6)
            self.assertIsNone(report["summary"]["ollama:b"]["usd"])
            self.assertEqual(report["comparisons"][0]["n"], 1)
            self.assertEqual(report["comparisons"][0]["stats"]["estimate"], -1)
