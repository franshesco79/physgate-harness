"""Comprehensive unit and WebSocket smoke tests for PhysGate core."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import sys
import zipfile
from pathlib import Path

import websockets

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from physgate.adapter import ProxySafeAdapter  # noqa: E402
from physgate.checkpoint import CheckpointManager  # noqa: E402
from physgate.domain_tools import (  # noqa: E402
    check_cable_schedule_rows,
    check_mep_records,
    detect_unit_system,
    inspect_ifc_bytes,
    inspect_xlsx_bytes,
)
from physgate.orchestrator import PhysGateConfig, PhysGateOrchestrator  # noqa: E402
from physgate.schemas import DeliverableSpec, TaskSpec  # noqa: E402
from physgate.verifier import verify_outputs  # noqa: E402


class FakeSession:
    """In-memory mock matching taskbridge.Session interface."""

    def __init__(self, instruction: str, task_id: str = "t-synth", timeout_sec: float | None = 3600.0):
        self.task = {"session": task_id, "instruction": instruction}
        self.instruction = instruction
        self.workdir = "/app"
        self.limits = {"agent_timeout_sec": timeout_sec}
        self.mcp_servers = []
        self.files: dict[str, bytes] = {}
        self.final_message = ""
        self.usage_events: list[tuple[str, int, int, int]] = []
        self._time_left = timeout_sec

    def time_left(self) -> float | None:
        return self._time_left

    async def exec(self, command: str, timeout_sec: int = 120):
        return {"exit_code": 0, "output": f"mock exec: {command}", "truncated": False, "timed_out": False}

    async def read_file(self, path: str) -> bytes:
        if path not in self.files:
            raise FileNotFoundError(path)
        return self.files[path]

    async def write_file(self, path: str, data: str | bytes, append: bool = False) -> int:
        raw = data.encode("utf-8") if isinstance(data, str) else bytes(data)
        self.files[path] = (self.files.get(path, b"") + raw) if append else raw
        return len(raw)

    async def usage(self, model: str, input_tokens: int, output_tokens: int, cache_read_tokens: int = 0) -> None:
        self.usage_events.append((model, input_tokens, output_tokens, cache_read_tokens))

    async def log(self, text: str) -> None:
        pass


def _msg(content: str, tool_calls=None):
    m = {"role": "assistant", "content": content}
    if tool_calls:
        m["tool_calls"] = tool_calls
    return {"message": m, "finish_reason": "stop", "usage": {"prompt_tokens": 50, "completion_tokens": 20}}


def _write_call(call_id: str, path: str, content: str):
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": "write_file", "arguments": json.dumps({"path": path, "content": content})},
    }


def test_clean_full_pipeline_and_blind_auditor_isolation(tmp_path: Path):
    auditor_prompts = []
    step = {"n": 0}

    def mock_fn(messages, kw):
        sys_txt = messages[0]["content"]
        if "contract planner" in sys_txt.lower():
            return _msg(json.dumps({
                "task_id": "synth-clean",
                "discipline": "electrical",
                "deliverables": [
                    {"path": "/app/calc.json", "fmt": "json", "required": True, "min_bytes": 2},
                    {"path": "/app/report.md", "fmt": "md", "required": True, "min_bytes": 5},
                ],
                "unit_system": "SI",
            }))
        if "blind independent engineering auditor" in sys_txt.lower():
            auditor_prompts.append(messages[1]["content"])
            return _msg(json.dumps({"verdict": "PASS", "rationale": "All checks pass", "defects": []}))
        # Builder
        step["n"] += 1
        if step["n"] == 1:
            return _msg("SECRET_BUILDER_THOUGHT_XYZ", tool_calls=[
                _write_call("c1", "/app/calc.json", json.dumps({"power_kw": 250.0})),
                _write_call("c2", "/app/report.md", "Total load is 250.0 kW in SI units."),
            ])
        return _msg("Delivered calc.json and report.md with 250.0 kW.")

    adapter = ProxySafeAdapter(mock=True, mock_fn=mock_fn)
    cfg = PhysGateConfig(mode="full", tmp_root=tmp_path, telemetry_jsonl=tmp_path / "tel.jsonl")
    orch = PhysGateOrchestrator(adapter, cfg)
    sess = FakeSession("Deliver /app/calc.json and /app/report.md in kW.", task_id="synth-clean")
    summary = asyncio.run(orch.solve(sess))
    assert "250.0" in summary
    assert len(auditor_prompts) == 1
    assert "SECRET_BUILDER_THOUGHT_XYZ" not in auditor_prompts[0]
    tel_line = json.loads((tmp_path / "tel.jsonl").read_text(encoding="utf-8").strip())
    assert tel_line["final_score"] == 1.0
    assert tel_line["mode"] == "full"


def test_verifier_detects_nan_and_repair_fixes_it(tmp_path: Path):
    calls = {"builder": 0}

    def mock_fn(messages, kw):
        sys_txt = messages[0]["content"].lower()
        if "contract planner" in sys_txt:
            return _msg(json.dumps({
                "task_id": "synth-fix",
                "deliverables": [{"path": "/app/out.json", "fmt": "json", "required": True, "min_bytes": 2}],
            }))
        if "blind independent" in sys_txt:
            return _msg(json.dumps({"verdict": "FAIL", "defects": [{"defect_id": "D1", "description": "fix NaN"}]}))
        calls["builder"] += 1
        if calls["builder"] == 1:
            return _msg("draft", tool_calls=[_write_call("1", "/app/out.json", '{"x": NaN}')])
        if calls["builder"] == 2:
            return _msg("initial done")
        if calls["builder"] == 3:
            return _msg("patching", tool_calls=[_write_call("2", "/app/out.json", '{"x": 42.5}')])
        return _msg("repaired out.json")

    adapter = ProxySafeAdapter(mock=True, mock_fn=mock_fn)
    cfg = PhysGateConfig(mode="full", max_repairs=1, tmp_root=tmp_path)
    sess = FakeSession("Write /app/out.json", task_id="synth-fix")
    asyncio.run(PhysGateOrchestrator(adapter, cfg).solve(sess))
    assert json.loads(sess.files["/app/out.json"].decode("utf-8")) == {"x": 42.5}


def test_regression_triggers_rollback_to_best(tmp_path: Path):
    calls = {"builder": 0}

    def mock_fn(messages, kw):
        sys_txt = messages[0]["content"].lower()
        if "contract planner" in sys_txt:
            return _msg(json.dumps({
                "task_id": "synth-rb",
                "deliverables": [{"path": "/app/good.json", "fmt": "json", "required": True, "min_bytes": 2}],
            }))
        if "blind independent" in sys_txt:
            return _msg(json.dumps({
                "verdict": "PARTIAL",
                "defects": [{"defect_id": "D1", "severity": "minor", "description": "check style"}],
            }))
        calls["builder"] += 1
        if calls["builder"] == 1:
            return _msg("write good", tool_calls=[_write_call("1", "/app/good.json", '{"val": 10}')])
        if calls["builder"] == 2:
            return _msg("v1 done")
        if calls["builder"] == 3:
            # Regression: corrupt JSON during patch
            return _msg("write bad", tool_calls=[_write_call("2", "/app/good.json", "{broken")])
        return _msg("v2 done")

    adapter = ProxySafeAdapter(mock=True, mock_fn=mock_fn)
    tel_path = tmp_path / "rb.jsonl"
    cfg = PhysGateConfig(mode="full", max_repairs=1, tmp_root=tmp_path, telemetry_jsonl=tel_path)
    sess = FakeSession("Write /app/good.json", task_id="synth-rb")
    asyncio.run(PhysGateOrchestrator(adapter, cfg).solve(sess))
    assert json.loads(sess.files["/app/good.json"].decode("utf-8")) == {"val": 10}
    rec = json.loads(tel_path.read_text(encoding="utf-8").strip())
    assert "repair_regression_rolled_back" in rec["failure_tags"]


def test_circuit_breaker_stops_and_emits_telemetry(tmp_path: Path):
    adapter = ProxySafeAdapter(mock=True, mock_fn=lambda m, k: _msg("ok"))
    tel_path = tmp_path / "cb.jsonl"
    cfg = PhysGateConfig(mode="full", max_calls=1, tmp_root=tmp_path, telemetry_jsonl=tel_path)
    sess = FakeSession("Produce /app/a.txt", task_id="synth-cb")
    summary = asyncio.run(PhysGateOrchestrator(adapter, cfg).solve(sess))
    assert summary
    rec = json.loads(tel_path.read_text(encoding="utf-8").strip())
    assert rec["circuit_breaker_reason"] == "max_calls_exceeded"


def test_ablation_modes_call_counts(tmp_path: Path):
    counts = {}
    for mode in ("baseline", "spec_state", "verifier", "full"):
        adapter = ProxySafeAdapter(mock=True, mock_fn=lambda m, k: _msg('{"verdict": "PASS"}'))
        cfg = PhysGateConfig(mode=mode, tmp_root=tmp_path / mode)
        sess = FakeSession("Produce /app/x.txt", task_id=f"m-{mode}")
        asyncio.run(PhysGateOrchestrator(adapter, cfg).solve(sess))
        counts[mode] = adapter.telemetry.calls
    assert counts["baseline"] == 1
    assert counts["spec_state"] == 2
    assert counts["verifier"] == 4  # planner + builder + 2 repairs (missing /app/x.txt)
    assert counts["full"] >= counts["verifier"]


def test_verifier_csv_py_and_domain_tools():
    spec = TaskSpec(
        task_id="dt",
        discipline="electrical",
        unit_system="SI",
        deliverables=[DeliverableSpec(path="/app/bad.py"), DeliverableSpec(path="/app/s.csv")],
    )
    rep = verify_outputs(spec, {
        "/app/bad.py": b"def broken(:\n  pass\n",
        "/app/s.csv": b"id,val\n1,NaN\n",
    })
    assert not rep.passed and rep.score <= 0.4
    assert "python_syntax_error" in rep.failure_tags
    assert "invalid_csv" in rep.failure_tags
    assert detect_unit_system("12 kW and 50 CFM")["system"] == "mixed"
    assert check_cable_schedule_rows([{"load_a": 100, "ampacity": 80, "vdrop_pct": 12}])
    assert check_mep_records([{"diameter_mm": -10, "clashes": 2}])
    ifc_info = inspect_ifc_bytes(b"ISO-10303-21;FILE_SCHEMA(('IFC4'));#1=IFCWALL();END-ISO-10303-21;")
    assert ifc_info["valid_header"] and ifc_info["has_end_marker"] and ifc_info["schema"] == "IFC4"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("xl/worksheets/sheet1.xml", "<worksheet><c><v>#REF!</v></c></worksheet>")
    assert inspect_xlsx_bytes(buf.getvalue())["formula_errors"]


def test_checkpoint_no_symlinks_and_rollback(tmp_path: Path):
    ckpt = CheckpointManager("cp-test", root_dir=tmp_path)
    ckpt.snapshot(0, {"/app/a.txt": b"v0"}, score=0.9)
    ckpt.snapshot(1, {"/app/a.txt": b"v1"}, score=0.4)
    for item in ckpt.task_dir.rglob("*"):
        assert not item.is_symlink()
    best_step, best_score, files = ckpt.rollback_to_best()
    assert best_step == 0 and best_score == 0.9 and files["/app/a.txt"] == b"v0"


def test_checkpoint_rotation_and_skip_large_unchanged(tmp_path: Path):
    ckpt = CheckpointManager("rot-test", root_dir=tmp_path, keep_last=2, large_unchanged_bytes=100)
    big = b"Z" * 200
    ckpt.register_baseline({"/app/base.bin": big})
    ckpt.snapshot(0, {"/app/a.txt": b"v0", "/app/base.bin": big}, score=0.95)
    ckpt.snapshot(1, {"/app/a.txt": b"v1", "/app/base.bin": big}, score=0.50)
    ckpt.snapshot(2, {"/app/a.txt": b"v2", "/app/base.bin": big}, score=0.60)
    ckpt.snapshot(3, {"/app/a.txt": b"v3", "/app/base.bin": big}, score=0.70)
    kept = sorted(p.name for p in ckpt.ckpt_root.iterdir() if p.is_dir())
    # Must keep best (step_0) + last 2 (step_2, step_3); step_1 pruned!
    assert kept == ["step_0", "step_2", "step_3"]
    assert "/app/base.bin" in ckpt.skipped_unchanged
    meta = json.loads((ckpt.ckpt_root / "step_3" / "manifest.json").read_text(encoding="utf-8"))
    assert "/app/base.bin" not in meta["files"]
    assert "/app/base.bin" in meta["skipped_unchanged"]


def test_verifier_placeholders_truncation_and_required_headers():
    spec = TaskSpec(
        task_id="ph",
        deliverables=[DeliverableSpec(path="/app/memo.md", min_bytes=5)],
        required_headers=["Executive Summary", "Conclusion"],
        expected_numeric_keys=["total_kw"],
    )
    rep = verify_outputs(spec, {
        "/app/memo.md": b"# Draft\nTODO: fill values\n[DATO_REAL_PENDIENTE]\n```python\nx=1\n",
    })
    assert not rep.passed
    assert "placeholder_detected" in rep.failure_tags
    assert "truncated_file" in rep.failure_tags
    assert "missing_required_header" in rep.failure_tags
    assert "missing_expected_key" in rep.failure_tags


def test_hard_constraints_prioritized_and_tagged(tmp_path: Path):
    patch_prompts = []

    def mock_fn(messages, kw):
        sys_txt = messages[0]["content"].lower()
        if "contract planner" in sys_txt:
            return _msg(json.dumps({
                "task_id": "hc-test",
                "deliverables": [{"path": "/app/out.md", "fmt": "md", "min_bytes": 4}],
                "hard_constraints": ["Voltage drop <= 3%"],
            }))
        if "blind independent" in sys_txt:
            return _msg(json.dumps({
                "verdict": "FAIL",
                "rationale": "Hard constraint violated",
                "hard_constraint_checks": [
                    {"constraint": "Voltage drop <= 3%", "verdict": "FAIL", "evidence": "out.md: 4.2%"}
                ],
                "defects": [
                    {"defect_id": "D2", "severity": "minor", "description": "minor wording"},
                    {"defect_id": "D1", "severity": "critical", "is_hard_constraint": True, "description": "reduce vdrop <= 3%"},
                ],
            }))
        if "PRIORITY 1" in messages[1]["content"]:
            patch_prompts.append(messages[1]["content"])
            if any(m.get("role") == "tool" for m in messages):
                return _msg("patch done")
            return _msg("fixed", tool_calls=[_write_call("w2", "/app/out.md", "Voltage drop = 2.4%.")])
        if any(m.get("role") == "tool" for m in messages):
            return _msg("init done")
        return _msg("init", tool_calls=[_write_call("w1", "/app/out.md", "Voltage drop = 4.2%.")])

    tel_path = tmp_path / "hc.jsonl"
    cfg = PhysGateConfig(mode="full", max_repairs=1, tmp_root=tmp_path, telemetry_jsonl=tel_path)
    sess = FakeSession("Deliver /app/out.md with vdrop <= 3%", task_id="hc-test")
    asyncio.run(PhysGateOrchestrator(ProxySafeAdapter(mock=True, mock_fn=mock_fn), cfg).solve(sess))
    assert patch_prompts and "Voltage drop <= 3%" in patch_prompts[0]
    assert patch_prompts[0].find("D1") < patch_prompts[0].find("D2")
    rec = json.loads(tel_path.read_text(encoding="utf-8").strip())
    assert "hard_constraint_failed" in rec["failure_tags"]


def test_zip_verification_catches_corrupt_and_inner_errors():
    spec = TaskSpec(task_id="zip-t", deliverables=[DeliverableSpec(path="/app/submission.zip", fmt="zip")])
    bad = verify_outputs(spec, {"/app/submission.zip": b"not a zip"})
    assert not bad.passed and bad.score <= 0.4 and "invalid_zip" in bad.failure_tags

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("calc.json", '{"val": NaN}')
        zf.writestr("notes.md", "TODO: finish")
    inner_bad = verify_outputs(spec, {"/app/submission.zip": buf.getvalue()})
    assert not inner_bad.passed
    assert "invalid_json" in inner_bad.failure_tags
    assert "placeholder_detected" in inner_bad.failure_tags

    good_buf = io.BytesIO()
    with zipfile.ZipFile(good_buf, "w") as zf:
        zf.writestr("calc.json", '{"power_kw": 120.0}')
        zf.writestr("notes.md", "Verified output: 120.0 kW.")
    good = verify_outputs(spec, {"/app/submission.zip": good_buf.getvalue()})
    assert good.passed and good.score == 1.0


def test_edit_file_tool_and_bash_timeout_clamp():
    from physgate.tools_bridge import run_session_tool

    seen_timeouts = []

    class _ExecSpySession(FakeSession):
        async def exec(self, command: str, timeout_sec: int = 120):
            seen_timeouts.append(timeout_sec)
            return {"exit_code": 0, "output": "ok", "truncated": False, "timed_out": False}

    sess = _ExecSpySession("t")
    asyncio.run(sess.write_file("/app/a.py", "x = 1\ny = 2\n"))
    out = asyncio.run(run_session_tool(sess, {
        "name": "edit_file",
        "arguments": json.dumps({"path": "/app/a.py", "old_text": "y = 2", "new_text": "y = 42"}),
    }))
    assert "edited /app/a.py" in out and sess.files["/app/a.py"] == b"x = 1\ny = 42\n"
    miss = asyncio.run(run_session_tool(sess, {
        "name": "edit_file",
        "arguments": json.dumps({"path": "/app/a.py", "old_text": "nope", "new_text": "z"}),
    }))
    assert "not found" in miss
    asyncio.run(run_session_tool(sess, {
        "name": "bash",
        "arguments": json.dumps({"command": "echo hi", "timeout_sec": 9999}),
    }))
    assert seen_timeouts == [600]


def test_parse_spec_trailing_punct_and_directory_skip():
    from physgate.tools_bridge import parse_task_spec, read_deliverables

    spec = parse_task_spec("p", "Write /app/report.md, and check /app/files/.", "")
    paths = [d.path for d in spec.deliverables]
    assert "/app/report.md" in paths
    assert "/app/report.md," not in paths
    # Directory entry must not trigger missing_deliverable or read_file error
    spec_dir = TaskSpec(task_id="d", deliverables=[DeliverableSpec(path="/app/files/", fmt="dir")])
    rep = verify_outputs(spec_dir, {})
    assert "missing_deliverable" not in rep.failure_tags
    got = asyncio.run(read_deliverables(FakeSession("t"), spec_dir))
    assert got == {}


def test_summarize_binary_zip_for_blind_audit():
    from physgate.domain_tools import summarize_deliverable_for_audit

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("result.json", '{"ok": true}')
    summary = summarize_deliverable_for_audit("/app/submission.zip", buf.getvalue())
    assert summary.startswith("[ZIP ") and "result.json" in summary and "valid=True" in summary


def test_max_turns_reached_still_runs_auditor(tmp_path: Path):
    audited = []

    def mock_fn(messages, kw):
        sys_txt = messages[0]["content"].lower()
        if "contract planner" in sys_txt:
            return _msg(json.dumps({"task_id": "mt", "deliverables": [{"path": "/app/a.txt", "fmt": "txt", "min_bytes": 1}]}))
        if "blind independent" in sys_txt:
            audited.append(True)
            return _msg(json.dumps({"verdict": "PASS", "defects": []}))
        return _msg("still working", tool_calls=[_write_call("w", "/app/a.txt", "ok")])

    tel_path = tmp_path / "mt.jsonl"
    cfg = PhysGateConfig(mode="full", max_agent_turns=1, max_repairs=1, tmp_root=tmp_path, telemetry_jsonl=tel_path)
    sess = FakeSession("Deliver /app/a.txt", task_id="mt")
    asyncio.run(PhysGateOrchestrator(ProxySafeAdapter(mock=True, mock_fn=mock_fn), cfg).solve(sess))
    assert audited, "Blind auditor should still run even if Builder hit max_turns_reached"
    rec = json.loads(tel_path.read_text(encoding="utf-8").strip())
    assert "max_turns_reached" in rec["failure_tags"]
    assert rec["circuit_breaker_reason"] == ""


def test_run_session_tool_propagates_cancelled():
    import pytest
    import taskbridge
    from physgate.tools_bridge import run_session_tool

    class _CancelSession(FakeSession):
        async def exec(self, command: str, timeout_sec: int = 120):
            raise taskbridge.Cancelled("timeout")

    with pytest.raises(taskbridge.Cancelled):
        asyncio.run(run_session_tool(_CancelSession("t"), {
            "name": "bash",
            "arguments": json.dumps({"command": "sleep 999"}),
        }))


def test_websocket_smoke_protocol(tmp_path: Path):
    import taskbridge

    async def run_smoke():
        def mock_fn(messages, kw):
            sys_txt = messages[0]["content"].lower()
            if "contract planner" in sys_txt:
                return _msg(json.dumps({
                    "task_id": "smoke",
                    "deliverables": [{"path": "/app/hello.txt", "fmt": "txt", "required": True, "min_bytes": 5}],
                }))
            if "blind independent" in sys_txt:
                return _msg(json.dumps({"verdict": "PASS", "defects": []}))
            if any(m.get("role") == "tool" for m in messages):
                return _msg("done")
            return _msg("writing hello", tool_calls=[_write_call("w1", "/app/hello.txt", "HELLO\n")])

        adapter = ProxySafeAdapter(mock=True, mock_fn=mock_fn)
        cfg = PhysGateConfig(mode="full", tmp_root=tmp_path)
        orch = PhysGateOrchestrator(adapter, cfg)

        async def handler(ws):
            await taskbridge._session(ws, orch.solve)

        async with websockets.serve(handler, "127.0.0.1", 0, max_size=16 << 20, ping_interval=None) as srv:
            port = srv.sockets[0].getsockname()[1]
            written = {}
            async with websockets.connect(f"ws://127.0.0.1:{port}") as ws:
                await ws.send(json.dumps({
                    "type": "task",
                    "protocol": 1,
                    "session": "smoke1",
                    "instruction": "Create /app/hello.txt with HELLO and reply done.",
                    "workdir": "/app",
                    "limits": {"agent_timeout_sec": 120},
                    "mcp_servers": [],
                }))
                done_msg = None
                while True:
                    frame = json.loads(await ws.recv())
                    ftype = frame.get("type")
                    if ftype == "write_file":
                        written[frame["path"]] = base64.b64decode(frame["content_b64"])
                        await ws.send(json.dumps({"type": "result", "id": frame["id"], "ok": True, "size": len(written[frame["path"]])}))
                    elif ftype == "read_file":
                        data = written.get(frame["path"])
                        if data is None:
                            await ws.send(json.dumps({"type": "result", "id": frame["id"], "ok": False, "error": "not found"}))
                        else:
                            await ws.send(json.dumps({"type": "result", "id": frame["id"], "ok": True, "content_b64": base64.b64encode(data).decode(), "size": len(data), "truncated": False}))
                    elif ftype == "done":
                        done_msg = frame
                        break
            assert written.get("/app/hello.txt") == b"HELLO\n"
            assert done_msg is not None and "done" in done_msg["final_message"].lower()

    asyncio.run(run_smoke())
