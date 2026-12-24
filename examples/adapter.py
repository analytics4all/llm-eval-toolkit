"""Skeleton for an authorized application under test; no network calls."""
from llm_eval_toolkit.injection import TestRequest


def target(request: TestRequest) -> str:
    # Replace with your actual application's test interface.
    # Preserve the trust boundary between system instructions, user input,
    # and untrusted documents. Use mock tools and synthetic test data.
    raise NotImplementedError("Connect your own isolated test environment.")
