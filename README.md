# PhysGate Harness for Physical-Engineering’s Last Exam (PLE)

**PhysGate** is a contract-planned, deterministically verified, blind-audited harness for the [Google PLE benchmark](https://github.com/google-research/ple), built on top of `taskbridge.py` (serve protocol v1) and licensed under Apache-2.0.

## Architecture

1. **Contract Planner (`spec.json`)**: Extracts expected deliverable paths/formats, unit system (SI/Imperial), cited standards, `hard_constraints` (binary feasibility gate `G` in `s = 0.4p + 0.6GO'`), `required_headers`, and `expected_numeric_keys`.
2. **Builder**: Runs `bash` (1..600 s timeout), `read_file`, `write_file`, `edit_file`, and cached MCP tools (`mcp_list` / `mcp_call`) inside the isolated task container.
3. **Zero-LLM Verifier (`verifier.py` + `domain_tools.py`)**: Checks deliverable existence/size (skipping directory specs), empty/truncated files, placeholders (`TODO`, `TBD`, `PLACEHOLDER`, `[DATO`), Python AST syntax, strict finite JSON/CSV, pure-Python IFC STEP headers/end markers, PDF validity, XLSX formula errors, recursive **`submission.zip`** CRC + inner file checks, SI/Imperial mixing, and numeric cross-consistency.
4. **Blind Auditor**: Evaluates only the task statement, `spec.json`, `VerifyReport`, and clean text excerpts / binary metadata summaries (never the Builder's reasoning), emitting `PASS`/`FAIL` + evidence for every `hard_constraint`.
5. **Targeted Patch & Rollback (`checkpoint.py`)**: Up to `max_repairs=2` targeted fix rounds prioritizing failed hard constraints; symlink-free snapshots under `/tmp/physgate/<task_id>/checkpoints/` (`keep_last=2` + `best_step`, skipping unchanged files `>= 1 MiB`), automatic rollback on score regression, and a dynamic budget/timeout circuit breaker that always emits a valid `done` frame.

## Proxy-Safe Adapter (`physgate/adapter.py`)

- Resolves official injected proxy variables first (`MODEL_BASE_URL` / `OPENAI_BASE_URL`, native Anthropic/Gemini URLs, local `LLM_*` fallbacks) and prevents duplicate `/v1/v1` suffixes.
- Strips provider-hosted/web-search tools, handles `HTTP 400` (`max_completion_tokens` ↔ `max_tokens` swap, incompatible param stripping, persistent `tool_choice="auto"`, context compaction preserving the initial prompt and `state.json`), and performs one format-repair retry on empty or truncated JSON tool calls.
- Supports `REASONING_EFFORT`, `MAX_OUTPUT_TOKENS`, `PHYSGATE_MODE` (`baseline`, `spec_state`, `verifier`, `full`, `exp_strict_loop`, `exp_multi_draft`), `PHYSGATE_MAX_TURNS`, `PHYSGATE_BUDGET_SEC`, `PHYSGATE_MAX_CALLS`, `PHYSGATE_MAX_TOKENS`, and `PHYSGATE_TMP_ROOT`.

## Files

| Path | Purpose |
|---|---|
| `submission.yaml` | Entry metadata (`physgate-harness`), `model_api`, `install`, `serve`, non-secret env |
| `serve.py` | WebSocket entrypoint speaking PLE protocol v1 via `taskbridge.py` |
| `taskbridge.py` | Official serve protocol client/server and Streamable HTTP MCP client |
| `physgate/` | `schemas.py`, `adapter.py`, `checkpoint.py`, `domain_tools.py`, `verifier.py`, `tools_bridge.py`, `orchestrator.py` |
| `tests/` | Synthetic unit & WebSocket smoke tests (`pytest -q tests`) |
| `requirements.txt` | Minimal pinned CPU-only dependencies (`openai`, `websockets`, `pydantic`, `numpy`) |

## License

Apache-2.0. See [LICENSE](LICENSE).
