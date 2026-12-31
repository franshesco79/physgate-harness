"""Task-container tool definitions, execution helpers, and contract parsing."""

from __future__ import annotations

import json
import re
from typing import Any

from physgate.schemas import AuditVerdict, DeliverableSpec, TaskSpec

RESULT_CHARS = 18_000
MAX_SNAPSHOT_BYTES = 8 * 1024 * 1024


def _fn_tool(name: str, description: str, **params: str) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {k: {"type": v} for k, v in params.items()},
                "required": list(params),
            },
        },
    }


BUILDER_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a bash command in the task container (default 120s, max 600s).",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "timeout_sec": {"type": "integer", "description": "Optional timeout 1..600s"},
                },
                "required": ["command"],
            },
        },
    },
    _fn_tool("read_file", "Read a file inside the task container.", path="string"),
    _fn_tool("write_file", "Create or overwrite a file in the task container.", path="string", content="string"),
    _fn_tool(
        "edit_file",
        "Replace an exact unique substring in an existing text file inside the task container.",
        path="string",
        old_text="string",
        new_text="string",
    ),
]
READ_ONLY_TOOLS = BUILDER_TOOLS[:2]
MCP_TOOLS = [
    _fn_tool("mcp_call", "Call a tool on the task's MCP server.", server="string", tool="string", arguments_json="string"),
    _fn_tool("mcp_list", "List tools available on a task MCP server.", server="string"),
]


def clip_text(text: str, limit: int = RESULT_CHARS) -> str:
    if len(text) <= limit:
        return text
    half = limit // 2
    return f"{text[:half]}\n[... {len(text) - limit} chars truncated ...]\n{text[-half:]}"


def tools_for_session(session: Any, *, read_only: bool = False) -> list[dict[str, Any]]:
    base = list(READ_ONLY_TOOLS if read_only else BUILDER_TOOLS)
    if getattr(session, "mcp_servers", None):
        base.extend(MCP_TOOLS)
    return base


async def run_session_tool(session: Any, fn: dict[str, Any]) -> str:
    """Execute one function call against a taskbridge Session (or compatible mock)."""
    name = fn.get("name", "")
    try:
        args = json.loads(fn.get("arguments") or "{}")
        if not isinstance(args, dict):
            raise ValueError("arguments must be a JSON object")
        fn["arguments"] = json.dumps(args, allow_nan=False)
    except (TypeError, ValueError) as exc:
        fn["arguments"] = "{}"
        return f"error: invalid arguments ({exc})"
    try:
        if name == "bash":
            raw_to = args.get("timeout_sec", 120)
            to_sec = max(1, min(600, int(raw_to))) if isinstance(raw_to, (int, float)) else 120
            res = await session.exec(args["command"], timeout_sec=to_sec)
            return clip_text(f"exit code {res['exit_code']}\n{res.get('output', '')}")
        if name == "read_file":
            raw = await session.read_file(args["path"])
            return clip_text(raw.decode("utf-8", errors="replace"))
        if name == "write_file":
            size = await session.write_file(args["path"], args["content"])
            return f"wrote {size} bytes to {args['path']}"
        if name == "edit_file":
            raw = await session.read_file(args["path"])
            text = raw.decode("utf-8", errors="replace")
            old = args["old_text"]
            count = text.count(old)
            if count == 0:
                return f"error: old_text not found in {args['path']}"
            if count > 1:
                return f"error: old_text matched {count} times in {args['path']}; provide more context"
            updated = text.replace(old, args["new_text"], 1)
            size = await session.write_file(args["path"], updated)
            return f"edited {args['path']} ({size} bytes)"
        if name == "mcp_list":
            client = await _get_mcp_client(session, args.get("server", ""))
            return clip_text(json.dumps(await client.list_tools()))
        if name == "mcp_call":
            client = await _get_mcp_client(session, args.get("server", ""))
            payload = json.loads(args.get("arguments_json") or "{}")
            return clip_text(json.dumps(await client.call_tool(args["tool"], payload)))
        return f"error: unknown tool '{name}'"
    except Exception as exc:  # noqa: BLE001
        if type(exc).__name__ == "Cancelled":
            raise
        return f"error: {type(exc).__name__}: {exc}"


async def _get_mcp_client(session: Any, server_name: str) -> Any:
    import taskbridge  # lazy import for testability

    srv = _find_mcp(session, server_name)
    url = srv["url"]
    cache = getattr(session, "_physgate_mcp_cache", None)
    if cache is None:
        cache = {}
        setattr(session, "_physgate_mcp_cache", cache)
    if url not in cache:
        client = taskbridge.MCPClient(session, url)
        await client.initialize()
        cache[url] = client
    return cache[url]


def _find_mcp(session: Any, server_name: str) -> dict[str, Any]:
    servers = getattr(session, "mcp_servers", []) or []
    for s in servers:
        if s.get("name") == server_name or not server_name:
            return s
    raise KeyError(f"MCP server '{server_name}' not found")


def _extract_json_block(text: str) -> dict[str, Any] | None:
    if not text:
        return None
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    candidate = m.group(1) if m else text[text.find("{") : text.rfind("}") + 1] if "{" in text and "}" in text else ""
    if not candidate:
        return None
    try:
        obj = json.loads(candidate)
        return obj if isinstance(obj, dict) else None
    except ValueError:
        return None


def parse_task_spec(task_id: str, instruction: str, raw_text: str) -> TaskSpec:
    """Parse planner JSON into TaskSpec with safe heuristic fallback."""
    obj = _extract_json_block(raw_text)
    if obj:
        try:
            obj.setdefault("task_id", task_id)
            return TaskSpec.model_validate(obj)
        except Exception:  # noqa: BLE001
            pass
    raw_paths = re.findall(r"(?:/app|/filesystem)/[A-Za-z0-9._/\-]+", instruction)
    paths = sorted({p.rstrip(".,;:)") for p in raw_paths if p.rstrip(".,;:)")})
    if not paths:
        for fname in re.findall(r"`([A-Za-z0-9._\-]+\.(?:txt|md|py|json|csv|pdf|xlsx|docx|ifc|zip))`", instruction):
            paths.append(f"/app/{fname}")
    deliverables = [DeliverableSpec(path=p, fmt=p.rsplit(".", 1)[-1] if "." in p else "text") for p in paths]
    low = instruction.lower()
    disc = (
        "electrical" if any(k in low for k in ("cable", "feeder", "solar", "voltage", "13.8 kv", "division 26"))
        else "mechanical" if any(k in low for k in ("mep", "cooling", "fire", "hvac", "flush", "les"))
        else "structural" if any(k in low for k in ("diaphragm", "shear", "roof deck", "seismic", "wind"))
        else "civil" if any(k in low for k in ("footing", "compaction", "shoring", "spillway", "grading", "site"))
        else "general"
    )
    return TaskSpec(task_id=task_id, discipline=disc, deliverables=deliverables, summary=instruction[:300])


def parse_audit_verdict(raw_text: str) -> AuditVerdict:
    """Parse blind auditor response into AuditVerdict."""
    obj = _extract_json_block(raw_text)
    if obj:
        try:
            obj.setdefault("raw_text", raw_text)
            return AuditVerdict.model_validate(obj)
        except Exception:  # noqa: BLE001
            pass
    stripped = raw_text.strip("*_. \r\n\t").upper()
    if stripped in ("", "PASS") or stripped.startswith("PASS\n"):
        return AuditVerdict(verdict="PASS", rationale="Auditor returned PASS", raw_text=raw_text)
    return AuditVerdict(verdict="FAIL", rationale=raw_text[:400], raw_text=raw_text)


async def read_deliverables(session: Any, spec: TaskSpec) -> dict[str, bytes]:
    """Read existing declared regular-file deliverables (<= 8 MiB each), skipping directory entries."""
    outputs: dict[str, bytes] = {}
    for d in spec.deliverables:
        if d.path.endswith("/") or d.fmt.lower() in ("dir", "directory"):
            continue
        try:
            data = await session.read_file(d.path)
            if isinstance(data, (bytes, bytearray)) and len(data) <= MAX_SNAPSHOT_BYTES:
                outputs[d.path] = bytes(data)
        except Exception:  # noqa: BLE001
            continue
    return outputs
