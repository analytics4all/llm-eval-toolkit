"""Validate adapter wiring without downloads or third-party packages."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import MagicMock, patch
import sys
from llm_eval_toolkit.models import SentenceTransformerEmbedder, TransformersNLIScorer


class AdapterTests(TestCase):
    def test_embedding_forwards_safe_options(self):
        fake = MagicMock()
        fake.max_seq_length = 8
        fake.tokenizer.return_value = {"input_ids": [1, 2, 3]}
        fake.encode.return_value.tolist.return_value = [[1.0, 0.0]]
        constructor = MagicMock(return_value=fake)
        with patch.dict(sys.modules, {"sentence_transformers": SimpleNamespace(SentenceTransformer=constructor)}):
            adapter = SentenceTransformerEmbedder("local-model", revision="pinned", local_files_only=True)
            self.assertEqual(adapter.encode(["text"]), [[1.0, 0.0]])
            kwargs = constructor.call_args.kwargs
            self.assertFalse(kwargs["trust_remote_code"])
            self.assertTrue(kwargs["local_files_only"])
            self.assertTrue(kwargs["model_kwargs"]["use_safetensors"])
            self.assertEqual(kwargs["revision"], "pinned")
            self.assertTrue(fake.encode.call_args.kwargs["normalize_embeddings"])
            fake.tokenizer.return_value = {"input_ids": list(range(9))}
            with self.assertRaises(ValueError):
                adapter.encode(["long text"])

    def test_nli_label_mapping_and_max_tokens(self):
        fake = MagicMock()
        fake.to.return_value.eval.return_value = fake
        fake.config.id2label = {0: "neutral", 1: "contradiction", 2: "entailment"}
        fake.config.max_position_embeddings = 16
        tok = MagicMock()
        tok.model_max_length = 24
        tok.return_value = {"input_ids": [[1, 2, 3]]}
        tensor = MagicMock()
        tok.pad.return_value = {"input_ids": tensor}
        torch = MagicMock()
        torch.softmax.return_value.cpu.return_value.tolist.return_value = [[.04, .01, .95]]
        model_cls = SimpleNamespace(from_pretrained=MagicMock(return_value=fake))
        tokenizer_cls = SimpleNamespace(from_pretrained=MagicMock(return_value=tok))
        with patch.dict(sys.modules, {"transformers": SimpleNamespace(AutoTokenizer=tokenizer_cls,
                              AutoModelForSequenceClassification=model_cls), "torch": torch}):
            adapter = TransformersNLIScorer("local-model", local_files_only=True)
            self.assertEqual(adapter.max_length, 16)
            self.assertEqual(adapter.predict([("evidence", "claim")]),
                             [{"neutral": .04, "contradiction": .01, "entailment": .95}])
            self.assertEqual(tok.call_args.args, (["evidence"], ["claim"]))
            self.assertTrue(model_cls.from_pretrained.call_args.kwargs["use_safetensors"])
            self.assertFalse(model_cls.from_pretrained.call_args.kwargs["trust_remote_code"])
            tok.return_value = {"input_ids": [list(range(17))]}
            with self.assertRaises(ValueError):
                adapter.predict([("evidence", "claim")])
