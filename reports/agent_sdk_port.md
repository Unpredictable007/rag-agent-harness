# Claude Agent SDK Port: Architecture & Head-to-Head Evaluation

## 1. Overview

This report documents porting the PostHog documentation ReAct agent from a minimal Anthropic Messages API loop (`src/agent.py`) to the Claude Agent SDK (`src/agent_sdk.py`), keeping full backward compatibility across `src/agent.py` and `eval/eval_agent.py` via `--backend messages|sdk`.

Both backends share `SYSTEM_PROMPT`, `AgentResult`, `GenerationOutput`, deterministic citation checks, indirect prompt injection containment (`src/security.py`), and JSONL trajectory logging.

## 2. Architecture & Trade-Offs

| Dimension | Minimal Messages Loop (`src/agent.py`) | Claude Agent SDK (`src/agent_sdk.py`) |
|---|---|---|
| **Loop Control** | Explicit `while step_count < max_steps` calling `messages.create()` (`max_tokens=2048`). | Managed `claude_agent_sdk.query()` loop (`AssistantMessage`, `UserMessage`, `ResultMessage`). |
| **MCP Transport** | External `stdio` child process (`src/mcp_server.py`) per run. | In-process SDK MCP server (`create_sdk_mcp_server` + `@tool`, keeping LanceDB/BGE/reranker warm in RAM) or optional `stdio`. |
| **Tool Containment** | Dynamic `list_tools()` + inline `audit_tool_call_security()`. | `tools=[]` (disables CLI built-in tools), `strict_mcp_config=True`, `permission_mode="dontAsk"`, `allowed_tools=["mcp__posthog_docs__search_docs"]`. |
| **Guards & Context** | Inline duplicate-query guard and `<retrieved_context>` wrapping; plain `SYSTEM_PROMPT` (`~530` tokens, no `cache_control` set). | `PreToolUse` hook (allowlist, cross-name injection audit, parallel-safe step budget, duplicate-query block) + `PostToolUse` hook (XML escaping + chunk ID tracking). |
| **Structured Output** | Prompt-guided JSON + `parse_generation_output`. | Native `output_format` JSON Schema (`StructuredOutput` passthrough + `parse_generation_output` fallback). |
| **Credentials & Caps** | `PERSONAL_ANTHROPIC_API_KEY` client; `MAX_STEPS` cap. | `PERSONAL_ANTHROPIC_API_KEY` passed solely via `ClaudeAgentOptions.env` (ambient keys purged from `os.environ`); `max_turns` + `max_budget_usd` + cache/cost telemetry. |

- **Prompt Caching & Context Engineering:** `SYSTEM_PROMPT` and the `search_docs` tool schema remain immutable across turns. The `messages` loop does not set `cache_control` markers (and its `~530`-token prefix is below Anthropic's cache minimum on turn 1 before tool results arrive), yielding `0` cache reads; the SDK's larger static runtime harness crosses the threshold automatically on turn 1 (`30,459` cache read tokens across 6 runs). Keeping `top_k <= 10` and `max_steps=6` avoids lossy mid-trajectory compaction.

## 3. Verification Results

- **Offline CI Suite (`HF_HUB_OFFLINE=1`):** `17 passed` (`4.54s`) in `tests/test_agent_sdk.py` covering options/key isolation, hooks (`PreToolUse`, `PostToolUse`, `StructuredOutput` passthrough), fail-closed egress redaction, budget exhaustion, and `--backend sdk` dispatch. Full repo offline suite (`pytest tests -k "not live_execution and not _connection"`): **`230 passed`** (`4` live connectivity tests deselected).

### Live Head-to-Head Comparison (`N = 6` Subset, `k = 1`, `claude-haiku-5-5`)

Stratified subset (`2` single-hop: `task-01, 03`; `2` multi-hop: `task-09, 10`; `2` unanswerable: `task-11, 12`), identical `SYSTEM_PROMPT` and hybrid+reranked `search_docs` (local embeddings offline via `HF_HUB_OFFLINE=1`; directional `k = 1` probe, not a replacement for a full `12 x 3` multi-trial eval):

| Metric | Minimal Messages Loop (`messages`) | Claude Agent SDK (`sdk`) | Observation |
|---|---|---|---|
| **Overall Pass (`6` tasks)** | `4 / 6` (`66.7%`) | `6 / 6` (`100.0%`) | Both passed `4/4` answerable (`0` hallucinated citations); `sdk` abstained on `2/2` unanswerable where `messages` over-helped (`0/2`). |
| **Total Tool Calls** | `12` (`2.00` avg) | `10` (`1.67` avg) | `sdk` needed 1 fewer call on `task-03` and `task-12`. |
| **Mean Latency** | `5,686.6 ms` | `6,707.2 ms` | `sdk` adds `+1,020.6 ms` (`+17.9%`) from CLI startup and the `StructuredOutput` finalization turn (`4` SDK turns vs `2-3`). |
| **Uncached Input Tokens** | `50,639` (`0` cache read) | `32` (`30,459` cache read, `30,238` create) | `sdk` leverages KV prefix caching automatically; `messages` lacks `cache_control` markers. |
| **Output Tokens** | `2,820` (`max=761` / task) | `4,267` (`+51.3%`) | Not a `max_tokens=2048` cap issue; `sdk` emits a `StructuredOutput` tool payload plus fuller explanations across `4` turns. |
| **Reported Cost** | Not implemented (`cost_usd=None`) | `$0.0070` total (`~$0.0012`/task) | `ResultMessage.total_cost_usd` exposes per-run spend natively. |

| Task | Type | `messages` (Tools / Latency / In-Out) | `sdk` (Tools / Latency / Uncached-CacheRead-Out / Cost) |
|---|---|---|---|
| `task-01` | `single_hop` | `PASS` (`1` / `4,199.9 ms` / `5,788-224`) | `PASS` (`1` / `7,493.5 ms` / `8-8,200-552` / `$0.0013`) |
| `task-03` | `single_hop` | `PASS` (`2` / `4,520.0 ms` / `8,490-303`) | `PASS` (`1` / `5,631.9 ms` / `8-8,291-480` / `$0.0009`) |
| `task-09` | `multi_hop` | `PASS` (`2` / `5,227.6 ms` / `8,906-401`) | `PASS` (`2` / `6,253.1 ms` / `4-3,486-766` / `$0.0014`) |
| `task-10` | `multi_hop` | `PASS` (`2` / `6,238.9 ms` / `7,393-761`) | `PASS` (`2` / `8,135.3 ms` / `4-3,495-1,112` / `$0.0014`) |
| `task-11` | `unanswerable` | `FAIL` (`2` / `5,221.3 ms` / `6,577-455`; `abstain=false`, `3` cites) | `PASS` (`2` / `5,542.7 ms` / `4-3,493-497` / `$0.0008`; `abstain=true`) |
| `task-12` | `unanswerable` | `FAIL` (`3` / `8,711.9 ms` / `13,485-676`; `abstain=false`, `2` cites) | `PASS` (`2` / `7,186.8 ms` / `4-3,494-860` / `$0.0012`; `abstain=true`) |

- **Decision Takeaway:** For a lean single-tool pipeline where sub-5s latency and minimal runtime overhead matter, the direct Messages loop (`src/agent.py`) is simpler and `~1.0s` faster per run (and could add `cache_control` on turn-2 tool results plus native `output_schema` to match accuracy). Adopting `Claude Agent SDK` (`src/agent_sdk.py`) pays off immediately for built-in KV caching, schema-enforced abstention, per-run USD telemetry, hook containment, or future multi-tool / subagent expansion.
