"""Proxy-safe LLM adapter for official PLE gateway and local dev fallbacks."""

from __future__ import annotations

import asyncio
import copy
import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable

CONTEXT_FULL_RE = re.compile(
    r"context.?(length|window|size|limit)|maximum context|too many tokens"
    r"|prompt is too long|maximum prompt length|exceed[^.]{0,40}(token|context)",
    re.I,
)
UNSUPPORTED_RE = re.compile(
    r"unsupported|unrecogni[sz]ed|unknown|not supported|does not support"
    r"|not (allowed|permitted)|extra (inputs|fields)|unexpected|invalid value",
    re.I,
)
HOSTED_TOOL_TYPES = frozenset({
    "web_search", "web_search_preview", "file_search", "code_interpreter",
    "computer_use_preview", "mcp", "google_search", "url_context", "code_execution",
})
STRIPPABLE_PARAMS = ("reasoning_effort", "temperature", "top_p", "top_k", "max_completion_tokens", "max_tokens")
DEFAULT_RETRY_WAITS = (2.0, 5.0, 15.0, 30.0)


@dataclass
class EndpointConfig:
    """Resolved endpoint and authentication metadata (never logs key values)."""

    provider: str
    base_url: str
    api_key: str
    model: str
    source: str
    native_urls: dict[str, str] = field(default_factory=dict)


@dataclass
class AdapterTelemetry:
    """Mutable per-task telemetry accumulated across LLM calls."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    latency_ms: float = 0.0
    calls: int = 0
    errors_400: int = 0
    retries: int = 0


def _normalize_base_url(url: str) -> str:
    """Strip trailing slashes and collapse accidental duplicate /v1/v1 suffixes."""
    cleaned = url.strip().rstrip("/")
    while cleaned.endswith("/v1/v1"):
        cleaned = cleaned[:-3]
    return cleaned


def resolve_endpoint(env: dict[str, str] | None = None, mock: bool = False) -> EndpointConfig:
    """Resolve model endpoint preferring official PLE proxy environment variables."""
    src = os.environ if env is None else env
    model = (src.get("MODEL_NAME") or src.get("LLM_MODEL") or ("mock-model" if mock else "")).strip()
    native = {
        k: src[k].strip()
        for k in ("ANTHROPIC_BASE_URL", "GOOGLE_GEMINI_BASE_URL")
        if src.get(k, "").strip()
    }
    if mock:
        return EndpointConfig("mock", "http://mock.local/v1", "mock-key", model or "mock-model", "mock", native)
    # Priority 1: official proxy variables (MODEL_BASE_URL / OPENAI_BASE_URL).
    for url_var, key_vars, provider in (
        ("MODEL_BASE_URL", ("MODEL_API_KEY", "OPENAI_API_KEY"), "openai"),
        ("OPENAI_BASE_URL", ("OPENAI_API_KEY", "MODEL_API_KEY"), "openai"),
        ("ANTHROPIC_BASE_URL", ("ANTHROPIC_API_KEY", "MODEL_API_KEY"), "anthropic"),
        ("GOOGLE_GEMINI_BASE_URL", ("GEMINI_API_KEY", "MODEL_API_KEY"), "gemini"),
        ("LLM_BASE_URL", ("LLM_API_KEY", "OPENAI_API_KEY", "MODEL_API_KEY"), "openai"),
    ):
        url = src.get(url_var, "").strip()
        if url:
            key = next((src.get(k, "").strip() for k in key_vars if src.get(k, "").strip()), "")
            return EndpointConfig(provider, _normalize_base_url(url), key, model, url_var, native)
    return EndpointConfig("openai", "", "", model, "missing", native)


def sanitize_tools(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
    """Strip provider-hosted / web-search tools forbidden in Stage 2."""
    if not tools:
        return None
    cleaned = [t for t in tools if isinstance(t, dict) and t.get("type") == "function"
               and t.get("type") not in HOSTED_TOOL_TYPES]
    return cleaned or None


def _is_protected_message(idx: int, msg: dict[str, Any], total: int) -> bool:
    """Protect system prompt (0), initial task instruction (1), latest turn, and state.json notes."""
    if idx in (0, 1) or idx == total - 1:
        return True
    txt = str(msg.get("content") or "")
    return "state.json" in txt or "TaskSpec" in txt


def compact_messages(messages: list[dict[str, Any]], keep_chars: int = 800) -> int:
    """Progressively truncate oldest large non-protected messages; returns count truncated."""
    total = len(messages)
    long_idx = [
        i for i, m in enumerate(messages)
        if not _is_protected_message(i, m, total)
        and m.get("role") == "tool"
        and isinstance(m.get("content"), str)
        and len(m["content"]) > keep_chars * 2
    ]
    if not long_idx:
        # Fallback 1: non-protected user/assistant turns.
        long_idx = [
            i for i, m in enumerate(messages)
            if not _is_protected_message(i, m, total)
            and m.get("role") in ("user", "assistant")
            and isinstance(m.get("content"), str)
            and len(m["content"]) > keep_chars * 2
        ]
    if not long_idx:
        # Fallback 2: a single huge latest tool output blew context (still protects 0, 1, state.json).
        long_idx = [
            i for i, m in enumerate(messages)
            if i not in (0, 1)
            and m.get("role") == "tool"
            and isinstance(m.get("content"), str)
            and len(m["content"]) > keep_chars * 2
            and "state.json" not in m["content"]
        ]
    if not long_idx:
        return 0
    cut = long_idx[: max(1, len(long_idx) // 2)]
    for i in cut:
        messages[i] = {
            **messages[i],
            "content": messages[i]["content"][:keep_chars] + "\n[... compacted to fit context ...]",
        }
    return len(cut)


def _needs_format_repair(msg: dict[str, Any]) -> str:
    """Return reason string if assistant message is empty or has truncated/invalid JSON tool args."""
    tcs = msg.get("tool_calls") or []
    content = str(msg.get("content") or "").strip()
    if not content and not tcs:
        return "empty_response"
    for call in tcs:
        fn = call.get("function") or {}
        raw_args = fn.get("arguments")
        if not isinstance(raw_args, str):
            return "invalid_tool_json"
        try:
            parsed = json.loads(raw_args or "{}")
            if not isinstance(parsed, dict):
                return "invalid_tool_json"
        except ValueError:
            return "truncated_tool_json"
    return ""


def mark_claude_cache(messages: list[dict[str, Any]], model: str) -> list[dict[str, Any]]:
    """Add ephemeral cache_control markers on system + newest message for Claude."""
    if "claude" not in model.lower() or not messages:
        return messages
    out = list(messages)
    for idx in {0, len(out) - 1}:
        msg = out[idx]
        content = msg.get("content")
        if isinstance(content, str) and content:
            out[idx] = {
                **msg,
                "content": [{"type": "text", "text": content, "cache_control": {"type": "ephemeral"}}],
            }
    return out


class ProxySafeAdapter:
    """Unified OpenAI-compatible adapter with HTTP 400 recovery, backoff, and mock mode."""

    def __init__(
        self,
        *,
        env: dict[str, str] | None = None,
        mock: bool = False,
        mock_fn: Callable[[list[dict[str, Any]], dict[str, Any]], dict[str, Any]] | None = None,
        timeout_sec: float = 1800.0,
        max_output_tokens: int | None = None,
        retry_waits: tuple[float, ...] = DEFAULT_RETRY_WAITS,
        async_client: Any = None,
    ) -> None:
        self.config = resolve_endpoint(env=env, mock=mock)
        self.mock = mock
        self.mock_fn = mock_fn
        self.timeout_sec = timeout_sec
        self.max_output_tokens = max_output_tokens or int(os.environ.get("MAX_OUTPUT_TOKENS", "32000"))
        self.retry_waits = retry_waits
        self.telemetry = AdapterTelemetry()
        self._client = async_client
        self._dropped_params: set[str] = set()
        self._use_max_tokens_alias: bool = False
        self._force_tool_choice_auto: bool = False

    def _get_client(self) -> Any:
        if self._client is None:
            import openai  # lazy import keeps unit tests & dry-run fast

            self._client = openai.AsyncOpenAI(
                base_url=self.config.base_url or None,
                api_key=self.config.api_key or "unused",
                max_retries=1,
                timeout=self.timeout_sec,
            )
        return self._client

    def _build_kwargs(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        tool_choice: str,
        reasoning_effort: str | None,
    ) -> dict[str, Any]:
        kw: dict[str, Any] = {
            "model": self.config.model,
            "messages": mark_claude_cache(messages, self.config.model),
        }
        token_key = "max_tokens" if self._use_max_tokens_alias else "max_completion_tokens"
        if token_key not in self._dropped_params:
            kw[token_key] = self.max_output_tokens
        safe_tools = sanitize_tools(tools)
        if safe_tools:
            kw["tools"] = safe_tools
            tc = "auto" if self._force_tool_choice_auto else (tool_choice if tool_choice in ("auto", "none") else "auto")
            kw["tool_choice"] = tc
        mlow = self.config.model.lower()
        if reasoning_effort:
            eff = "high" if ("gemini" in mlow and reasoning_effort == "max") else reasoning_effort
            kw["reasoning_effort"] = eff
        for bad in self._dropped_params:
            kw.pop(bad, None)
        return kw

    def _handle_400(self, exc: Exception, messages: list[dict[str, Any]], kw: dict[str, Any]) -> bool:
        self.telemetry.errors_400 += 1
        text = str(exc)
        if CONTEXT_FULL_RE.search(text):
            return compact_messages(messages) > 0
        if UNSUPPORTED_RE.search(text):
            low = text.lower()
            if "max_completion_tokens" in low and not self._use_max_tokens_alias:
                self._use_max_tokens_alias = True
                return True
            if "max_tokens" in low and self._use_max_tokens_alias and "max_tokens" not in self._dropped_params:
                self._dropped_params.add("max_tokens")
                return True
            for param in STRIPPABLE_PARAMS:
                if param in low and param not in self._dropped_params:
                    self._dropped_params.add(param)
                    return True
            if "tool_choice" in low and "tool_choice" in kw and not self._force_tool_choice_auto:
                self._force_tool_choice_auto = True
                return True
            if "max_completion_tokens" in kw and "max_completion_tokens" not in self._dropped_params:
                self._dropped_params.add("max_completion_tokens")
                return True
        # Last-resort compaction preserving initial task and state.json.
        return compact_messages(messages, keep_chars=600) > 0

    def _record_usage(self, usage: dict[str, Any] | None, latency_ms: float) -> None:
        self.telemetry.calls += 1
        self.telemetry.latency_ms += latency_ms
        if not usage:
            return
        self.telemetry.prompt_tokens += int(usage.get("prompt_tokens") or 0)
        self.telemetry.completion_tokens += int(usage.get("completion_tokens") or 0)
        details = usage.get("prompt_tokens_details") or {}
        cached = details.get("cached_tokens") if isinstance(details, dict) else getattr(details, "cached_tokens", 0)
        self.telemetry.cached_tokens += int(cached or 0)

    def _default_mock(self, messages: list[dict[str, Any]], kw: dict[str, Any]) -> dict[str, Any]:
        last = messages[-1].get("content", "") if messages else ""
        pt = max(10, sum(len(str(m.get("content", ""))) for m in messages) // 4)
        return {
            "message": {"role": "assistant", "content": f"MOCK_OK: {str(last)[:80]}"},
            "finish_reason": "stop",
            "usage": {"prompt_tokens": pt, "completion_tokens": 16, "prompt_tokens_details": {"cached_tokens": 0}},
        }

    async def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str = "auto",
        reasoning_effort: str | None = None,
        on_usage: Callable[[str, int, int, int], Any] | None = None,
    ) -> dict[str, Any]:
        """Run one chat completion with web search disabled, 400 recovery, and backoff."""
        work_msgs = copy.deepcopy(messages)
        waits = iter(self.retry_waits)
        format_repaired = False
        for _ in range(len(self.retry_waits) + 5):
            kw = self._build_kwargs(work_msgs, tools, tool_choice, reasoning_effort)
            t0 = time.monotonic()
            try:
                if self.mock:
                    res = (self.mock_fn or self._default_mock)(work_msgs, kw)
                else:
                    raw = await asyncio.wait_for(self._get_client().chat.completions.create(**kw), self.timeout_sec)
                    choice = raw.choices[0]
                    usage_obj = raw.usage
                    res = {
                        "message": choice.message.model_dump(exclude_none=True),
                        "finish_reason": choice.finish_reason or "stop",
                        "usage": usage_obj.model_dump() if usage_obj else {},
                    }
                dt = (time.monotonic() - t0) * 1000.0
                usage = res.get("usage") or {}
                self._record_usage(usage, dt)
                if on_usage:
                    det = usage.get("prompt_tokens_details") or {}
                    c_tok = int((det.get("cached_tokens") if isinstance(det, dict) else 0) or 0)
                    maybe = on_usage(self.config.model, int(usage.get("prompt_tokens") or 0),
                                     int(usage.get("completion_tokens") or 0), c_tok)
                    if asyncio.iscoroutine(maybe):
                        await maybe
                repair_reason = _needs_format_repair(res.get("message") or {})
                if repair_reason and not format_repaired:
                    format_repaired = True
                    self.telemetry.retries += 1
                    work_msgs.append({
                        "role": "user",
                        "content": (
                            f"Format issue detected ({repair_reason}). Retry immediately with a non-empty reply "
                            "and strictly valid, complete JSON object for every tool call argument."
                        ),
                    })
                    continue
                return res
            except Exception as exc:  # noqa: BLE001
                status = getattr(exc, "status_code", None)
                if status == 400 and self._handle_400(exc, work_msgs, kw):
                    self.telemetry.retries += 1
                    continue
                wait = next(waits, None)
                if wait is not None and (status is None or status in (408, 409, 429) or status >= 500):
                    self.telemetry.retries += 1
                    await asyncio.sleep(0.0 if self.mock else wait)
                    continue
                raise
        raise RuntimeError("ProxySafeAdapter exhausted retry attempts")
