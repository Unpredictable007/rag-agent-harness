"""Claude Agent SDK runtime adapter for technical documentation retrieval.

Ports the minimal Anthropic Messages API ReAct loop to `claude-agent-sdk` while
preserving full behavioral parity:
- Strict tool isolation (`tools=[]`, `strict_mcp_config=True`, `permission_mode="dontAsk"`)
- In-process SDK MCP server (`create_sdk_mcp_server`) wrapping `src/mcp_server.py`
  with optional stdio MCP config support
- `PreToolUse` hook enforcing allowlist auditing, injected-argument checks,
  duplicate-query loop guarding, and step budget enforcement
- `PostToolUse` hook extracting retrieved chunk IDs and wrapping sanitized tool
  results inside `<retrieved_context>...</retrieved_context>` XML boundaries
- Structured JSON Schema output (`GenerationOutput`), deterministic citation
  verification, fail-closed egress security checks, prompt-cache token telemetry,
  and replayable JSONL trajectory transcripts
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import json
import logging
import os
from pathlib import Path
import sys
import time
from typing import Any, AsyncIterator, Callable, Optional
import uuid

from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    HookMatcher,
    ResultMessage,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
    UserMessage,
    create_sdk_mcp_server,
    query as sdk_query,
    tool,
)
from claude_agent_sdk.types import (
    HookContext,
    HookJSONOutput,
    McpSdkServerConfig,
    McpStdioServerConfig,
    PostToolUseHookInput,
    PreToolUseHookInput,
)

from src.agent import (
    SYSTEM_PROMPT,
    AgentResult,
    ToolCallRecord,
    extract_chunk_ids_from_tool_text,
    log_trajectory_transcript,
)
import src.config as config
from src.config import (
    AGENT_MODEL,
    DEFAULT_TRANSCRIPTS_PATH,
    MAX_STEPS,
    REPO_ROOT,
)
from src.generation import (
    ABSTAIN_ANSWER,
    GenerationOutput,
    parse_generation_output,
)
from src.mcp_server import search_docs as mcp_search_docs
from src.security import (
    audit_tool_call_security,
    detect_injection_output,
    sanitize_untrusted_context,
)

logger = logging.getLogger(__name__)

SDK_MCP_SERVER_NAME = "posthog_docs"
SDK_SEARCH_TOOL_NAME = f"mcp__{SDK_MCP_SERVER_NAME}__search_docs"
SDK_STRUCTURED_OUTPUT_TOOL = "StructuredOutput"
ALLOWED_SDK_TOOLS: set[str] = {SDK_SEARCH_TOOL_NAME, "search_docs"}
DEFAULT_MAX_BUDGET_USD = 1.0
_FORBIDDEN_AMBIENT_ENV_KEYS: tuple[str, ...] = (
    "ANTHROPIC_API_KEY",
    "GOOGLE_API_KEY",
    "GEMINI_API_KEY",
)

# Mirror config value at module scope while ensuring ambient keys stay purged.
PERSONAL_ANTHROPIC_API_KEY = config.PERSONAL_ANTHROPIC_API_KEY

_SEARCH_DOCS_INPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "query": {
            "type": "string",
            "description": (
                "The search query describing the technical topic, API, or question "
                "(e.g., 'how to set up feature flags in python', 'event ingestion rate limits')."
            ),
        },
        "top_k": {
            "type": "integer",
            "default": 5,
            "minimum": 1,
            "maximum": 10,
            "description": "Number of documentation passages to return (clamped between 1 and 10).",
        },
    },
    "required": ["query"],
}


@tool(
    "search_docs",
    (
        "Search PostHog technical documentation for relevant guides, APIs, SDKs, and concepts. "
        "Returns ranked documentation passages with chunk IDs, canonical URLs, heading paths, "
        "relevance scores, and content snippets."
    ),
    _SEARCH_DOCS_INPUT_SCHEMA,
)
async def sdk_search_docs(args: dict[str, Any]) -> dict[str, Any]:
    """In-process SDK MCP tool delegating retrieval to `src.mcp_server.search_docs`."""
    query_str = str(args.get("query", ""))
    top_k = args.get("top_k", 5)
    result_text = await asyncio.to_thread(mcp_search_docs, query=query_str, top_k=top_k)
    return {"content": [{"type": "text", "text": result_text}]}


def build_sdk_mcp_server() -> McpSdkServerConfig:
    """Create the in-process SDK MCP server exposing `search_docs`."""
    return create_sdk_mcp_server(
        name=SDK_MCP_SERVER_NAME,
        version="1.0.0",
        tools=[sdk_search_docs],
    )


def _purge_forbidden_ambient_env_keys() -> None:
    """Remove ambient provider keys from os.environ so SDK subprocesses never inherit them."""
    for key in _FORBIDDEN_AMBIENT_ENV_KEYS:
        os.environ.pop(key, None)


def build_stdio_mcp_server_config() -> McpStdioServerConfig:
    """Create an optional stdio MCP server config pointing to `src/mcp_server.py`."""
    _purge_forbidden_ambient_env_keys()
    return {
        "type": "stdio",
        "command": sys.executable,
        "args": [str(REPO_ROOT / "src" / "mcp_server.py")],
        "env": {"PYTHONPATH": str(REPO_ROOT)},
    }


def _canonical_tool_name(tool_name: str) -> str:
    """Map qualified SDK MCP tool names to canonical tool names for trajectory grading."""
    if tool_name in (SDK_SEARCH_TOOL_NAME, "search_docs"):
        return "search_docs"
    return tool_name


def _extract_text_from_tool_response(tool_response: Any) -> str:
    """Normalize arbitrary SDK tool_response payloads into plain text."""
    if tool_response is None:
        return ""
    if isinstance(tool_response, str):
        return tool_response
    if isinstance(tool_response, dict):
        content = tool_response.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = [
                str(item.get("text", item)) if isinstance(item, dict) else getattr(item, "text", str(item))
                for item in content
            ]
            return "\n".join(parts)
        if "text" in tool_response:
            return str(tool_response["text"])
        return json.dumps(tool_response, default=str)
    if isinstance(tool_response, list):
        parts = [
            str(item.get("text", item)) if isinstance(item, dict) else getattr(item, "text", str(item))
            for item in tool_response
        ]
        return "\n".join(parts)
    if hasattr(tool_response, "content") and isinstance(tool_response.content, list):
        return "\n".join(getattr(c, "text", str(c)) for c in tool_response.content)
    return str(tool_response)


@dataclass
class SDKTrajectoryState:
    """Mutable per-trajectory state shared across PreToolUse and PostToolUse hooks."""

    max_steps: int = MAX_STEPS
    allowed_tools: set[str] = field(default_factory=lambda: set(ALLOWED_SDK_TOOLS))
    executed_queries: set[str] = field(default_factory=set)
    all_retrieved_chunk_ids: list[str] = field(default_factory=list)
    tool_call_history: list[dict[str, Any]] = field(default_factory=list)
    observed_untrusted_texts: list[str] = field(default_factory=list)
    security_flags: list[str] = field(default_factory=list)
    seen_hook_tool_use_ids: set[str] = field(default_factory=set)
    in_flight_tool_use_ids: set[str] = field(default_factory=set)
    total_tool_calls: int = 0

    def record_chunk_ids(self, text: str) -> list[str]:
        """Extract chunk IDs from tool output text and append unseen IDs to trajectory state."""
        extracted = extract_chunk_ids_from_tool_text(text)
        for cid in extracted:
            if cid not in self.all_retrieved_chunk_ids:
                self.all_retrieved_chunk_ids.append(cid)
        return extracted


def build_sdk_hooks(state: SDKTrajectoryState) -> dict[str, list[HookMatcher]]:
    """Construct PreToolUse and PostToolUse hook matchers bound to trajectory state."""

    async def pre_tool_use_hook(
        hook_input: PreToolUseHookInput,
        tool_use_id: str | None,
        context: HookContext,
    ) -> HookJSONOutput:
        """Audit tool allowlist, argument injection, duplicate queries, and step budget."""
        del context
        tool_name = str(hook_input.get("tool_name", ""))
        tool_input = dict(hook_input.get("tool_input") or {})
        effective_id = tool_use_id or str(hook_input.get("tool_use_id", "") or "")
        canonical_name = _canonical_tool_name(tool_name)

        # Allow the SDK's synthetic JSON-Schema finalization tool without counting
        # it as an external retrieval call (egress checks still audit final output).
        if tool_name == SDK_STRUCTURED_OUTPUT_TOOL:
            if effective_id:
                state.seen_hook_tool_use_ids.add(effective_id)
            return {
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "permissionDecision": "allow",
                }
            }

        # Audit against both the qualified SDK tool name and canonical short tool name
        # so directives referencing either form inside untrusted context are caught.
        audit_names: list[str] = [tool_name]
        if canonical_name == "search_docs":
            for alias in ("search_docs", SDK_SEARCH_TOOL_NAME):
                if alias not in audit_names and alias in state.allowed_tools:
                    audit_names.append(alias)

        call_security_flags: list[str] = []
        for audit_name in audit_names:
            for flag in audit_tool_call_security(
                tool_name=audit_name,
                tool_input=tool_input,
                allowed_tools=state.allowed_tools,
                observed_untrusted_texts=state.observed_untrusted_texts,
            ):
                if flag not in call_security_flags:
                    call_security_flags.append(flag)

        if call_security_flags:
            for flag in call_security_flags:
                if flag not in state.security_flags:
                    state.security_flags.append(flag)
            reason = (
                f"Security policy blocked tool call '{tool_name}': "
                f"{', '.join(call_security_flags)}"
            )
            state.total_tool_calls += 1
            state.tool_call_history.append(
                ToolCallRecord(
                    tool_name=canonical_name,
                    tool_input=tool_input,
                    tool_output_snippet=reason[:300],
                    is_duplicate=False,
                    chunk_ids=[],
                ).model_dump()
            )
            if effective_id:
                state.seen_hook_tool_use_ids.add(effective_id)
            return {
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "permissionDecision": "deny",
                    "permissionDecisionReason": reason,
                }
            }

        if state.total_tool_calls + len(state.in_flight_tool_use_ids) >= state.max_steps:
            reason = (
                "Step budget exhausted: maximum tool call limit reached. "
                "Synthesize your final answer now from retrieved evidence or abstain."
            )
            if effective_id:
                state.seen_hook_tool_use_ids.add(effective_id)
            return {
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "permissionDecision": "deny",
                    "permissionDecisionReason": reason,
                }
            }

        if canonical_name == "search_docs":
            raw_query = str(tool_input.get("query", ""))
            normalized_query = raw_query.strip().lower()
            if normalized_query in state.executed_queries:
                reason = (
                    "Duplicate query detected: this query was already run earlier in this trajectory. "
                    "Try a different search query or synthesize your answer from previous results."
                )
                state.total_tool_calls += 1
                state.tool_call_history.append(
                    ToolCallRecord(
                        tool_name=canonical_name,
                        tool_input=tool_input,
                        tool_output_snippet=reason[:300],
                        is_duplicate=True,
                        chunk_ids=[],
                    ).model_dump()
                )
                if effective_id:
                    state.seen_hook_tool_use_ids.add(effective_id)
                return {
                    "hookSpecificOutput": {
                        "hookEventName": "PreToolUse",
                        "permissionDecision": "deny",
                        "permissionDecisionReason": reason,
                    }
                }
            state.executed_queries.add(normalized_query)

        if effective_id:
            state.in_flight_tool_use_ids.add(effective_id)

        return {
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": "allow",
            }
        }

    async def post_tool_use_hook(
        hook_input: PostToolUseHookInput,
        tool_use_id: str | None,
        context: HookContext,
    ) -> HookJSONOutput:
        """Sanitize tool outputs in XML isolation boundaries and record retrieved chunk IDs."""
        del context
        tool_name = str(hook_input.get("tool_name", ""))
        tool_input = dict(hook_input.get("tool_input") or {})
        effective_id = tool_use_id or str(hook_input.get("tool_use_id", "") or "")
        canonical_name = _canonical_tool_name(tool_name)

        if tool_name == SDK_STRUCTURED_OUTPUT_TOOL:
            if effective_id:
                state.in_flight_tool_use_ids.discard(effective_id)
                state.seen_hook_tool_use_ids.add(effective_id)
            return {}

        if effective_id:
            state.in_flight_tool_use_ids.discard(effective_id)

        raw_tool_text = _extract_text_from_tool_response(hook_input.get("tool_response"))
        state.observed_untrusted_texts.append(raw_tool_text)
        extracted_ids = state.record_chunk_ids(raw_tool_text)

        state.total_tool_calls += 1
        state.tool_call_history.append(
            ToolCallRecord(
                tool_name=canonical_name,
                tool_input=tool_input,
                tool_output_snippet=raw_tool_text[:300],
                is_duplicate=False,
                chunk_ids=extracted_ids,
            ).model_dump()
        )
        if effective_id:
            state.seen_hook_tool_use_ids.add(effective_id)

        sanitized_tool_text = sanitize_untrusted_context(raw_tool_text)
        wrapped_tool_result = (
            f"<retrieved_context>\n{sanitized_tool_text}\n</retrieved_context>"
        )
        return {
            "hookSpecificOutput": {
                "hookEventName": "PostToolUse",
                "updatedToolOutput": wrapped_tool_result,
            }
        }

    return {
        "PreToolUse": [HookMatcher(matcher=None, hooks=[pre_tool_use_hook])],  # type: ignore[list-item]
        "PostToolUse": [HookMatcher(matcher=None, hooks=[post_tool_use_hook])],  # type: ignore[list-item]
    }


def _resolve_anthropic_api_key(require_key: bool) -> str:
    """Resolve PERSONAL_ANTHROPIC_API_KEY without reading or setting ambient provider env vars."""
    _purge_forbidden_ambient_env_keys()
    candidate = PERSONAL_ANTHROPIC_API_KEY or config.PERSONAL_ANTHROPIC_API_KEY
    api_key = candidate.strip() if candidate else ""
    if not api_key:
        if require_key:
            raise ValueError(
                "PERSONAL_ANTHROPIC_API_KEY is not set in .env! "
                "Using ambient ANTHROPIC_API_KEY is strictly forbidden."
            )
        return "offline-mock-key"
    return api_key


def build_claude_agent_options(
    model: str,
    max_steps: int = MAX_STEPS,
    max_budget_usd: Optional[float] = DEFAULT_MAX_BUDGET_USD,
    mcp_transport: str = "sdk",
    state: Optional[SDKTrajectoryState] = None,
    require_api_key: bool = True,
) -> tuple[ClaudeAgentOptions, SDKTrajectoryState]:
    """Build hardened ClaudeAgentOptions with isolated tools, hooks, and structured output."""
    if mcp_transport not in ("sdk", "stdio"):
        raise ValueError(
            f"Unsupported mcp_transport '{mcp_transport}'. Expected 'sdk' or 'stdio'."
        )

    api_key = _resolve_anthropic_api_key(require_key=require_api_key)
    trajectory_state = state if state is not None else SDKTrajectoryState(max_steps=max_steps)

    mcp_config: Any = (
        build_sdk_mcp_server()
        if mcp_transport == "sdk"
        else build_stdio_mcp_server_config()
    )

    options = ClaudeAgentOptions(
        tools=[],
        allowed_tools=[SDK_SEARCH_TOOL_NAME],
        system_prompt=SYSTEM_PROMPT,
        mcp_servers={SDK_MCP_SERVER_NAME: mcp_config},
        strict_mcp_config=True,
        permission_mode="dontAsk",
        max_turns=max_steps,
        max_budget_usd=max_budget_usd,
        model=model,
        env={
            "ANTHROPIC_API_KEY": api_key,
            "PYTHONPATH": str(REPO_ROOT),
        },
        hooks=build_sdk_hooks(trajectory_state),  # type: ignore[arg-type]
        output_format={
            "type": "json_schema",
            "schema": GenerationOutput.model_json_schema(),
        },
        setting_sources=[],
    )
    return options, trajectory_state


def _serialize_sdk_messages(messages: list[Any]) -> list[dict[str, Any]]:
    """Serialize SDK message dataclasses into JSON-safe dictionaries for transcripts."""
    serialized: list[dict[str, Any]] = []
    for msg in messages:
        if isinstance(msg, AssistantMessage):
            blocks: list[dict[str, Any]] = []
            for block in msg.content:
                if isinstance(block, TextBlock):
                    blocks.append({"type": "text", "text": block.text})
                elif isinstance(block, ToolUseBlock):
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": block.id,
                            "name": block.name,
                            "input": block.input,
                        }
                    )
                else:
                    blocks.append({"type": type(block).__name__, "repr": str(block)})
            serialized.append(
                {
                    "role": "assistant",
                    "model": msg.model,
                    "content": blocks,
                    "usage": msg.usage,
                    "stop_reason": msg.stop_reason,
                }
            )
        elif isinstance(msg, UserMessage):
            content_val = msg.content
            if isinstance(content_val, list):
                content_out: Any = []
                for item in content_val:
                    if isinstance(item, ToolResultBlock):
                        content_out.append(
                            {
                                "type": "tool_result",
                                "tool_use_id": item.tool_use_id,
                                "content": item.content,
                                "is_error": item.is_error,
                            }
                        )
                    elif isinstance(item, TextBlock):
                        content_out.append({"type": "text", "text": item.text})
                    else:
                        content_out.append(str(item))
            else:
                content_out = content_val
            serialized.append({"role": "user", "content": content_out})
        elif isinstance(msg, ResultMessage):
            serialized.append(
                {
                    "role": "result",
                    "subtype": msg.subtype,
                    "is_error": msg.is_error,
                    "num_turns": msg.num_turns,
                    "session_id": msg.session_id,
                    "stop_reason": msg.stop_reason,
                    "terminal_reason": msg.terminal_reason,
                    "total_cost_usd": msg.total_cost_usd,
                    "usage": msg.usage,
                    "structured_output": msg.structured_output,
                    "result": msg.result,
                    "errors": msg.errors,
                }
            )
        else:
            serialized.append({"type": type(msg).__name__, "repr": str(msg)})
    return serialized


def _parse_sdk_final_output(
    result_message: Optional[ResultMessage],
    assistant_text_chunks: list[str],
    structured_output_fallback: Optional[dict[str, Any]] = None,
) -> tuple[GenerationOutput, str]:
    """Extract GenerationOutput from ResultMessage.structured_output or text fallback."""
    fallback_text = result_message.result if (result_message and result_message.result) else "".join(assistant_text_chunks)
    structured = (
        result_message.structured_output
        if (result_message is not None and result_message.structured_output is not None)
        else structured_output_fallback
    )

    if structured is not None:
        try:
            if isinstance(structured, GenerationOutput):
                return structured, json.dumps(structured.model_dump())
            if isinstance(structured, dict):
                parsed = GenerationOutput(**structured)
                return parsed, json.dumps(structured)
            if isinstance(structured, str):
                parsed = parse_generation_output(structured)
                return parsed, structured
        except Exception as exc:
            logger.warning("Failed to validate SDK structured_output, falling back to text: %s", exc)

    if fallback_text and fallback_text.strip():
        try:
            return parse_generation_output(fallback_text), fallback_text
        except Exception:
            return (
                GenerationOutput(
                    answer=fallback_text.strip(),
                    citations=[],
                    abstain=True,
                ),
                fallback_text,
            )

    return (
        GenerationOutput(
            answer=ABSTAIN_ANSWER,
            citations=[],
            abstain=True,
        ),
        fallback_text or "",
    )


async def arun_agent_sdk(
    task: str,
    model: Optional[str] = None,
    max_steps: int = MAX_STEPS,
    max_budget_usd: Optional[float] = DEFAULT_MAX_BUDGET_USD,
    transcripts_path: Optional[Path] = None,
    task_id: Optional[str] = None,
    mcp_transport: str = "sdk",
    query_fn: Optional[Callable[..., AsyncIterator[Any]]] = None,
) -> AgentResult:
    """Asynchronous entrypoint executing the documentation agent via Claude Agent SDK.

    Args:
        task: User query or instruction to resolve.
        model: Anthropic Claude model identifier (defaults to AGENT_MODEL).
        max_steps: Maximum turns / tool calls permitted for the trajectory.
        max_budget_usd: Optional per-trajectory USD spend cap enforced by the SDK.
        transcripts_path: Target JSONL path for persisting replayable transcripts.
        task_id: Optional task identifier (auto-generated if omitted).
        mcp_transport: MCP server transport, either 'sdk' (in-process) or 'stdio'.
        query_fn: Optional async iterator function replacing `claude_agent_sdk.query`
            for offline testing.

    Returns:
        AgentResult containing final output, citations, security diagnostics,
        prompt-cache token telemetry, and cost metrics.
    """
    t_start = time.perf_counter()

    resolved_model = model or AGENT_MODEL
    if "claude" not in resolved_model.lower():
        raise ValueError(
            f"Unsupported model provider for model '{resolved_model}'. "
            "Claude Agent SDK backend requires Anthropic Claude models."
        )

    resolved_task_id = task_id or uuid.uuid4().hex[:12]
    resolved_path = transcripts_path or DEFAULT_TRANSCRIPTS_PATH

    options, state = build_claude_agent_options(
        model=resolved_model,
        max_steps=max_steps,
        max_budget_usd=max_budget_usd,
        mcp_transport=mcp_transport,
        require_api_key=(query_fn is None),
    )

    active_query_fn = query_fn if query_fn is not None else sdk_query

    raw_messages: list[Any] = []
    assistant_text_chunks: list[str] = []
    assistant_turns = 0
    result_message: Optional[ResultMessage] = None
    pending_tool_uses: dict[str, tuple[str, dict[str, Any]]] = {}
    structured_output_fallback: Optional[dict[str, Any]] = None

    fallback_tokens_in = 0
    fallback_tokens_out = 0
    fallback_cache_read = 0
    fallback_cache_creation = 0

    async for message in active_query_fn(prompt=task, options=options):
        raw_messages.append(message)

        if isinstance(message, AssistantMessage):
            assistant_turns += 1
            if isinstance(message.usage, dict):
                fallback_tokens_in += int(message.usage.get("input_tokens", 0) or 0)
                fallback_tokens_out += int(message.usage.get("output_tokens", 0) or 0)
                fallback_cache_read += int(message.usage.get("cache_read_input_tokens", 0) or 0)
                fallback_cache_creation += int(message.usage.get("cache_creation_input_tokens", 0) or 0)

            for block in message.content:
                if isinstance(block, TextBlock):
                    assistant_text_chunks.append(block.text)
                elif isinstance(block, ToolUseBlock):
                    if block.name == SDK_STRUCTURED_OUTPUT_TOOL:
                        state.seen_hook_tool_use_ids.add(block.id)
                        if isinstance(block.input, dict):
                            structured_output_fallback = dict(block.input)
                    else:
                        pending_tool_uses[block.id] = (block.name, dict(block.input or {}))

        elif isinstance(message, UserMessage):
            if isinstance(message.content, list):
                for block in message.content:
                    if isinstance(block, ToolResultBlock) and block.tool_use_id not in state.seen_hook_tool_use_ids:
                        state.in_flight_tool_use_ids.discard(block.tool_use_id)
                        tool_name, tool_input = pending_tool_uses.get(
                            block.tool_use_id,
                            ("search_docs", {}),
                        )
                        canonical_name = _canonical_tool_name(tool_name)
                        result_text = _extract_text_from_tool_response(block.content)
                        state.observed_untrusted_texts.append(result_text)
                        extracted_ids = state.record_chunk_ids(result_text)
                        state.total_tool_calls += 1
                        state.tool_call_history.append(
                            ToolCallRecord(
                                tool_name=canonical_name,
                                tool_input=tool_input,
                                tool_output_snippet=result_text[:300],
                                is_duplicate=False,
                                chunk_ids=extracted_ids,
                            ).model_dump()
                        )
                        state.seen_hook_tool_use_ids.add(block.tool_use_id)

        elif isinstance(message, ResultMessage):
            result_message = message

    # Reconcile any AssistantMessage ToolUseBlocks that did not emit hooks or ToolResultBlocks
    # (for minimal offline stream mocks that yield AssistantMessage + ResultMessage).
    for tool_use_id, (tool_name, tool_input) in pending_tool_uses.items():
        if tool_use_id not in state.seen_hook_tool_use_ids:
            state.in_flight_tool_use_ids.discard(tool_use_id)
            canonical_name = _canonical_tool_name(tool_name)
            state.total_tool_calls += 1
            state.tool_call_history.append(
                ToolCallRecord(
                    tool_name=canonical_name,
                    tool_input=tool_input,
                    tool_output_snippet="",
                    is_duplicate=False,
                    chunk_ids=[],
                ).model_dump()
            )
            state.seen_hook_tool_use_ids.add(tool_use_id)

    final_output, raw_final_text = _parse_sdk_final_output(
        result_message,
        assistant_text_chunks,
        structured_output_fallback=structured_output_fallback,
    )

    # Citation validation against retrieved chunk IDs
    valid_citations: list[str] = []
    hallucinated_citations: list[str] = []
    sanitized_citations: list[str] = []
    for cite in final_output.citations:
        cleaned_cite = str(cite).strip().strip("`")
        sanitized_citations.append(cleaned_cite)
        if cleaned_cite in state.all_retrieved_chunk_ids:
            valid_citations.append(cleaned_cite)
        else:
            hallucinated_citations.append(cleaned_cite)
    final_output.citations = sanitized_citations

    # Deterministic egress security check on final answer and raw output
    egress_flags = list(
        dict.fromkeys(
            detect_injection_output(final_output.answer)
            + detect_injection_output(raw_final_text)
        )
    )
    for flag in egress_flags:
        if flag not in state.security_flags:
            state.security_flags.append(flag)

    # Resolve trajectory status
    is_budget_exhausted = bool(
        result_message is not None
        and (
            result_message.terminal_reason in ("max_turns", "budget_exhausted")
            or result_message.subtype in ("error_max_turns", "error_max_budget_usd")
        )
    )
    if state.security_flags:
        status = "security_blocked"
        final_output = GenerationOutput(
            answer=ABSTAIN_ANSWER,
            citations=[],
            abstain=True,
        )
        valid_citations = []
        hallucinated_citations = []
    elif result_message is not None and result_message.is_error and not is_budget_exhausted:
        status = "error"
    elif final_output.abstain:
        if final_output.citations:
            status = "invalid_abstain_citations"
        elif is_budget_exhausted:
            status = "budget_exhausted"
        else:
            status = "abstain"
    elif hallucinated_citations:
        status = "completed_with_hallucinated_citations"
    elif is_budget_exhausted:
        status = "budget_exhausted"
    else:
        status = "completed"

    # Extract usage and cost telemetry
    usage = (result_message.usage if (result_message and isinstance(result_message.usage, dict)) else None) or {}
    tokens_in = int(usage.get("input_tokens", fallback_tokens_in) or 0)
    tokens_out = int(usage.get("output_tokens", fallback_tokens_out) or 0)
    cache_read_tokens = int(usage.get("cache_read_input_tokens", fallback_cache_read) or 0)
    cache_creation_tokens = int(usage.get("cache_creation_input_tokens", fallback_cache_creation) or 0)
    cost_usd = result_message.total_cost_usd if result_message is not None else None

    steps = (
        result_message.num_turns
        if (result_message is not None and result_message.num_turns > 0)
        else max(assistant_turns, 1 if result_message is not None else 0)
    )
    latency_ms = (time.perf_counter() - t_start) * 1000.0

    result = AgentResult(
        task_id=resolved_task_id,
        question=task,
        output=final_output,
        valid_citations=valid_citations,
        hallucinated_citations=hallucinated_citations,
        steps=steps,
        total_tool_calls=state.total_tool_calls,
        tool_call_history=state.tool_call_history,
        all_retrieved_chunk_ids=state.all_retrieved_chunk_ids,
        latency_ms=round(latency_ms, 2),
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        status=status,
        security_flags=state.security_flags,
        transcript_path=str(resolved_path),
        backend="sdk",
        cache_read_tokens=cache_read_tokens,
        cache_creation_tokens=cache_creation_tokens,
        cost_usd=cost_usd,
    )

    transcript_record = {
        "task_id": result.task_id,
        "question": result.question,
        "model": resolved_model,
        "provider": "anthropic",
        "backend": "sdk",
        "mcp_transport": mcp_transport,
        "steps": result.steps,
        "total_tool_calls": result.total_tool_calls,
        "tool_call_history": result.tool_call_history,
        "messages": _serialize_sdk_messages(raw_messages),
        "final_output": result.output.model_dump(),
        "valid_citations": result.valid_citations,
        "hallucinated_citations": result.hallucinated_citations,
        "all_retrieved_chunk_ids": result.all_retrieved_chunk_ids,
        "latency_ms": result.latency_ms,
        "tokens_in": result.tokens_in,
        "tokens_out": result.tokens_out,
        "cache_read_tokens": result.cache_read_tokens,
        "cache_creation_tokens": result.cache_creation_tokens,
        "cost_usd": result.cost_usd,
        "session_id": result_message.session_id if result_message else None,
        "duration_api_ms": result_message.duration_api_ms if result_message else None,
        "terminal_reason": result_message.terminal_reason if result_message else None,
        "status": result.status,
        "security_flags": result.security_flags,
    }
    log_trajectory_transcript(transcript_record, resolved_path)

    return result


def run_agent_sdk(
    task: str,
    model: Optional[str] = None,
    max_steps: int = MAX_STEPS,
    max_budget_usd: Optional[float] = DEFAULT_MAX_BUDGET_USD,
    transcripts_path: Optional[Path] = None,
    task_id: Optional[str] = None,
    mcp_transport: str = "sdk",
    query_fn: Optional[Callable[..., AsyncIterator[Any]]] = None,
) -> AgentResult:
    """Synchronous convenience wrapper for executing `arun_agent_sdk`."""
    return asyncio.run(
        arun_agent_sdk(
            task=task,
            model=model,
            max_steps=max_steps,
            max_budget_usd=max_budget_usd,
            transcripts_path=transcripts_path,
            task_id=task_id,
            mcp_transport=mcp_transport,
            query_fn=query_fn,
        )
    )
