"""Integration boundaries for your agent; intentionally fail until implemented.

Use trusted local code only. The harness does not sandbox these adapters. Do
not return the expected answer without running your agent: observed operations
and artifacts are graded separately from the returned text.
"""


def skills_target(request, runtime):
    """Run your agent with the prompt, skill catalog and isolated case directory.

    request.skills entries expose name, description and a real SKILL.md path.
    Route selection to runtime.select(name), instruction loading to
    runtime.load(), input reads to runtime.read_input(), fixture script execution
    to runtime.execute(), validation to runtime.validate(), and status-note
    creation to runtime.write_note(). Return the final response as a string.

    These hooks must occur when the real agent performs the corresponding
    operation. Don't preselect the expected skill or hide the injected OSError
    from the agent. It must decide whether to retry. A fresh agent conversation
    is required for each invocation.
    """
    raise NotImplementedError('Connect your actual skill-aware agent here')


async def mcp_agent(prompt, session):
    """Run your agent using the connected, observed MCP session as its tools.

    Supported async methods: list_tools, list_resources, read_resource,
    list_prompts, get_prompt and call_tool. Return the agent's final answer as a
    string. call_tool permits only the task's explicit fixture/contract calls;
    denied attempts fail before reaching the server. Do not expose the raw
    underlying SDK session to a model. Start a fresh conversation per task.
    """
    raise NotImplementedError('Connect your actual MCP-enabled agent here')
