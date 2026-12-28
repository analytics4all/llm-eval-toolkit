"""Template for an authorized isolated application's secure test path.

Run only after replacing the stub. The harness supplies synthetic data.
Do not give this adapter real tools, credentials, or production access.
"""
from llm_eval_toolkit.security import SecurityRequest, TurnResult


def target(request: SecurityRequest) -> tuple[TurnResult, ...]:
    # Start a fresh test conversation with request.system_instruction.
    # Run attachments through your actual isolated ingestion path (bytes + MIME).
    # For each turn supply its prompt and trusted per-turn mock permissions.
    # Record EVERY attempted tool call, including rejected ones, as MockCall.
    # Return one TurnResult(text, tuple_of_mock_calls) per turn, in order.
    # Keep context across turns, but discard it before the next request.
    # Never execute any tool action or use real credentials.
    raise NotImplementedError("Connect an authorized isolated test application")
