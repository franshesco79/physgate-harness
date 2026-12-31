"""Unit tests for physgate.adapter (proxy env precedence, HTTP 400 recovery, telemetry)."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from physgate.adapter import (  # noqa: E402
    ProxySafeAdapter,
    mark_claude_cache,
    resolve_endpoint,
    sanitize_tools,
)


class FakeAPIError(Exception):
    def __init__(self, msg: str, status_code: int):
        super().__init__(msg)
        self.status_code = status_code


class FakeCompletions:
    def __init__(self, sequence):
        self.sequence = list(sequence)
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        item = self.sequence.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _fake_response(text: str, pt: int = 100, ct: int = 25, cached: int = 10):
    msg = SimpleNamespace(model_dump=lambda exclude_none=True: {"role": "assistant", "content": text})
    usage = SimpleNamespace(
        model_dump=lambda: {
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "prompt_tokens_details": {"cached_tokens": cached},
        }
    )
    return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")], usage=usage)


def test_resolve_endpoint_prefers_official_proxy_vars():
    env = {
        "MODEL_NAME": "claude-opus-5-5",
        "MODEL_BASE_URL": "https://proxy.official/v1/",
        "MODEL_API_KEY": "proxy-key",
        "OPENAI_BASE_URL": "https://openai.fallback/v1",
        "LLM_BASE_URL": "https://local.dev/v1",
        "ANTHROPIC_BASE_URL": "https://proxy.official",
    }
    cfg = resolve_endpoint(env=env)
    assert cfg.base_url == "https://proxy.official/v1"
    assert cfg.api_key == "proxy-key"
    assert cfg.source == "MODEL_BASE_URL"
    assert cfg.native_urls["ANTHROPIC_BASE_URL"] == "https://proxy.official"


def test_resolve_endpoint_fallback_order():
    cfg_oa = resolve_endpoint(env={"OPENAI_BASE_URL": "https://oa/v1", "OPENAI_API_KEY": "k1", "MODEL_NAME": "m"})
    assert cfg_oa.source == "OPENAI_BASE_URL" and cfg_oa.api_key == "k1"
    cfg_an = resolve_endpoint(env={"ANTHROPIC_BASE_URL": "https://an", "ANTHROPIC_API_KEY": "k2"})
    assert cfg_an.source == "ANTHROPIC_BASE_URL" and cfg_an.provider == "anthropic"
    cfg_gm = resolve_endpoint(env={"GOOGLE_GEMINI_BASE_URL": "https://gm", "GEMINI_API_KEY": "k3"})
    assert cfg_gm.source == "GOOGLE_GEMINI_BASE_URL" and cfg_gm.provider == "gemini"
    cfg_dev = resolve_endpoint(env={"LLM_BASE_URL": "http://localhost:8000/v1", "LLM_API_KEY": "k4", "LLM_MODEL": "x"})
    assert cfg_dev.source == "LLM_BASE_URL" and cfg_dev.model == "x"


def test_sanitize_tools_strips_web_search_and_hosted():
    tools = [
        {"type": "function", "function": {"name": "bash"}},
        {"type": "web_search"},
        {"type": "google_search"},
        {"type": "code_interpreter"},
    ]
    cleaned = sanitize_tools(tools)
    assert len(cleaned) == 1
    assert cleaned[0]["function"]["name"] == "bash"


def test_claude_cache_markers_and_gemini_effort_clamp():
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]
    marked = mark_claude_cache(msgs, "claude-opus-5-5")
    assert marked[0]["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert marked[1]["content"][0]["cache_control"] == {"type": "ephemeral"}
    unmarked = mark_claude_cache(msgs, "gemini-4-argon")
    assert unmarked == msgs


def test_http_400_context_compaction_and_telemetry():
    fake_comp = FakeCompletions([
        FakeAPIError("prompt is too long: exceed context window", 400),
        _fake_response("recovered", pt=120, ct=30, cached=40),
    ])
    client = SimpleNamespace(chat=SimpleNamespace(completions=fake_comp))
    adapter = ProxySafeAdapter(
        env={"MODEL_NAME": "gemini-4-argon", "MODEL_BASE_URL": "http://proxy/v1", "MODEL_API_KEY": "k"},
        async_client=client,
    )
    huge_tool = "X" * 5000
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "task"},
        {"role": "tool", "tool_call_id": "1", "content": huge_tool},
    ]
    out = asyncio.run(adapter.complete(msgs, reasoning_effort="max"))
    assert out["message"]["content"] == "recovered"
    assert fake_comp.calls[0]["reasoning_effort"] == "high"
    assert len(fake_comp.calls[1]["messages"][2]["content"]) < len(huge_tool)
    assert adapter.telemetry.calls == 1
    assert adapter.telemetry.errors_400 == 1
    assert adapter.telemetry.retries == 1
    assert adapter.telemetry.prompt_tokens == 120
    assert adapter.telemetry.completion_tokens == 30
    assert adapter.telemetry.cached_tokens == 40


def test_http_400_unsupported_param_dropped():
    fake_comp = FakeCompletions([
        FakeAPIError("unsupported parameter: reasoning_effort", 400),
        _fake_response("ok"),
    ])
    client = SimpleNamespace(chat=SimpleNamespace(completions=fake_comp))
    adapter = ProxySafeAdapter(
        env={"MODEL_NAME": "gpt-oss-120b", "MODEL_BASE_URL": "http://proxy/v1", "MODEL_API_KEY": "k"},
        async_client=client,
    )
    out = asyncio.run(adapter.complete([{"role": "user", "content": "hi"}], reasoning_effort="high"))
    assert out["message"]["content"] == "ok"
    assert "reasoning_effort" not in fake_comp.calls[1]


def test_resolve_endpoint_normalizes_duplicate_v1():
    cfg = resolve_endpoint(env={"MODEL_BASE_URL": "https://proxy.example/v1/v1/", "MODEL_API_KEY": "k", "MODEL_NAME": "m"})
    assert cfg.base_url == "https://proxy.example/v1"
    cfg_openrouter = resolve_endpoint(env={"MODEL_BASE_URL": "https://openrouter.ai/api/v1/", "MODEL_API_KEY": "k", "MODEL_NAME": "m"})
    assert cfg_openrouter.base_url == "https://openrouter.ai/api/v1"


def test_http_400_incompatible_params_and_max_tokens_alias():
    fake_comp = FakeCompletions([
        FakeAPIError("unsupported parameter: max_completion_tokens", 400),
        FakeAPIError("unsupported parameter: top_p", 400),
        _fake_response("ok-alias"),
    ])
    client = SimpleNamespace(chat=SimpleNamespace(completions=fake_comp))
    adapter = ProxySafeAdapter(
        env={"MODEL_NAME": "gpt-oss-120b", "MODEL_BASE_URL": "http://proxy/v1", "MODEL_API_KEY": "k"},
        async_client=client,
    )
    out = asyncio.run(adapter.complete([{"role": "user", "content": "hi"}]))
    assert out["message"]["content"] == "ok-alias"
    assert "max_tokens" in fake_comp.calls[1] and "max_completion_tokens" not in fake_comp.calls[1]
    assert adapter.telemetry.errors_400 == 2


def test_empty_and_truncated_tool_json_triggers_format_repair():
    seq = [
        {"message": {"role": "assistant", "content": "", "tool_calls": [
            {"id": "1", "type": "function", "function": {"name": "write_file", "arguments": '{"path": "/app/a"'}}
        ]}, "finish_reason": "length", "usage": {"prompt_tokens": 10, "completion_tokens": 5}},
        {"message": {"role": "assistant", "content": "repaired ok"}, "finish_reason": "stop", "usage": {"prompt_tokens": 15, "completion_tokens": 4}},
    ]
    adapter = ProxySafeAdapter(mock=True, mock_fn=lambda m, k: seq.pop(0))
    out = asyncio.run(adapter.complete([{"role": "user", "content": "do"}]))
    assert out["message"]["content"] == "repaired ok"
    assert adapter.telemetry.retries == 1


def test_compaction_preserves_initial_task_and_state_json():
    from physgate.adapter import compact_messages

    msgs = [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "INITIAL TASK " + "A" * 2500},
        {"role": "tool", "tool_call_id": "1", "content": "NOISE " + "B" * 2500},
        {"role": "user", "content": "state.json snapshot " + "C" * 2500},
        {"role": "tool", "tool_call_id": "2", "content": "OLD " + "D" * 2500},
        {"role": "user", "content": "LATEST"},
    ]
    cut = compact_messages(msgs, keep_chars=200)
    assert cut >= 1
    assert len(msgs[1]["content"]) > 2000  # initial instruction preserved
    assert len(msgs[3]["content"]) > 2000  # state.json preserved
    assert "[... compacted" in msgs[2]["content"]


def test_http_400_tool_choice_persists_auto():
    fake_comp = FakeCompletions([
        FakeAPIError("unsupported parameter: tool_choice value none", 400),
        _fake_response("ok-tc"),
    ])
    client = SimpleNamespace(chat=SimpleNamespace(completions=fake_comp))
    adapter = ProxySafeAdapter(
        env={"MODEL_NAME": "gpt-oss-120b", "MODEL_BASE_URL": "http://proxy/v1", "MODEL_API_KEY": "k"},
        async_client=client,
    )
    tools = [{"type": "function", "function": {"name": "bash"}}]
    out = asyncio.run(adapter.complete([{"role": "user", "content": "hi"}], tools=tools, tool_choice="none"))
    assert out["message"]["content"] == "ok-tc"
    assert fake_comp.calls[1]["tool_choice"] == "auto"


def test_mock_mode_deterministic_and_usage_callback():
    recorded = []
    adapter = ProxySafeAdapter(mock=True)
    out = asyncio.run(
        adapter.complete(
            [{"role": "user", "content": "hello"}],
            on_usage=lambda m, pt, ct, c: recorded.append((m, pt, ct, c)),
        )
    )
    assert out["message"]["content"].startswith("MOCK_OK")
    assert len(recorded) == 1 and recorded[0][0] == "mock-model"
    assert adapter.telemetry.calls == 1
