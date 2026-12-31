"""PhysGate orchestrator: Planner -> Builder -> Verifier -> Blind Auditor -> Patch/Rollback."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from physgate.adapter import ProxySafeAdapter
from physgate.checkpoint import CheckpointManager
from physgate.domain_tools import summarize_deliverable_for_audit
from physgate.schemas import (
    AuditVerdict,
    PhysGateMode,
    StateRecord,
    TaskSpec,
    TaskTelemetry,
    VerifyReport,
)
from physgate.tools_bridge import (
    clip_text,
    parse_audit_verdict,
    parse_task_spec,
    read_deliverables,
    run_session_tool,
    tools_for_session,
)
from physgate.verifier import verify_outputs

PLANNER_SYS = (
    "You are a contract planner for an engineering task in a Linux container ({workdir}) with no internet. "
    "Do NOT modify files. Explicitly list `hard_constraints` (safety/feasibility rules that set binary gate G=0 "
    "in s=0.4p+0.6GO' if ANY fails) and `required_headers`/`expected_numeric_keys`. Reply with JSON matching TaskSpec: "
    "{{task_id, discipline, deliverables:[{{path,fmt,required,description,min_bytes}}], unit_system, "
    "standards_cited, hard_constraints, constraints, required_headers, expected_numeric_keys, summary}}."
)
BUILDER_SYS = (
    "You are a principal engineer working inside a Linux container ({workdir}) with no internet. "
    "Compute with code, write deliverables exactly at the requested paths and formats, and do NOT leave "
    "extra files in {workdir}. Finish with a concise summary listing every file written and key results."
)
AUDITOR_SYS = (
    "You are a BLIND independent engineering auditor. You see ONLY the task statement, deterministic "
    "VerifyReport, and actual deliverable excerpts (never the builder's reasoning). Verify EVERY "
    "hard_constraint with explicit PASS/FAIL verdict and file/value evidence (binary gate G in s=0.4p+0.6GO'). "
    "Mark any failed hard constraint as severity='critical' and is_hard_constraint=true. Reply with JSON: "
    "{{verdict:'PASS'|'FAIL'|'PARTIAL', rationale:'...', "
    "hard_constraint_checks:[{{constraint:'...', verdict:'PASS'|'FAIL', evidence:'file:value'}}], "
    "defects:[{{defect_id:'D1', severity:'critical'|'major'|'minor', target:'path', "
    "is_hard_constraint:true|false, description:'...', suggested_fix:'...', failure_tag:'...'}}]}}."
)


@dataclass
class PhysGateConfig:
    mode: PhysGateMode = "full"
    max_repairs: int = 2
    max_agent_turns: int = 80
    budget_sec: float = 19_800.0  # 5h30 default safety margin under 6h cap
    wrap_up_margin_sec: float = 240.0
    max_calls: int = 120
    max_tokens: int = 2_000_000
    reasoning_effort: str | None = None
    run_calc_scripts: bool = False
    tmp_root: Path | None = None
    telemetry_jsonl: Path | None = None

    @classmethod
    def from_env(cls) -> "PhysGateConfig":
        mode = os.environ.get("PHYSGATE_MODE", "full")
        repairs = int(os.environ.get("PHYSGATE_MAX_REPAIRS", "4" if mode == "exp_strict_loop" else "2"))
        effort = os.environ.get("REASONING_EFFORT", "").strip() or None
        return cls(
            mode=mode,  # type: ignore[arg-type]
            max_repairs=repairs,
            max_agent_turns=int(os.environ.get("PHYSGATE_MAX_TURNS", "80")),
            budget_sec=float(os.environ.get("PHYSGATE_BUDGET_SEC", "19800")),
            max_calls=int(os.environ.get("PHYSGATE_MAX_CALLS", "120")),
            max_tokens=int(os.environ.get("PHYSGATE_MAX_TOKENS", "2000000")),
            reasoning_effort=effort,
            run_calc_scripts=os.environ.get("PHYSGATE_RUN_SCRIPTS", "0") == "1",
        )


class PhysGateOrchestrator:
    """Runs one task session through the configured PhysGate ablation pipeline."""

    def __init__(self, adapter: ProxySafeAdapter, config: PhysGateConfig | None = None) -> None:
        self.adapter = adapter
        self.config = config or PhysGateConfig.from_env()

    def _breaker_reason(self, session: Any, t0: float) -> str:
        elapsed = time.monotonic() - t0
        if elapsed >= self.config.budget_sec:
            return "budget_sec_exceeded"
        left = session.time_left()
        raw_budget = getattr(session, "limits", {}).get("agent_timeout_sec")
        margin = (
            min(self.config.wrap_up_margin_sec, max(5.0, float(raw_budget) * 0.1))
            if isinstance(raw_budget, (int, float)) and raw_budget > 0
            else self.config.wrap_up_margin_sec
        )
        if left is not None and left <= margin:
            return "deadline_margin"
        tel = self.adapter.telemetry
        if tel.calls >= self.config.max_calls:
            return "max_calls_exceeded"
        if (tel.prompt_tokens + tel.completion_tokens) >= self.config.max_tokens:
            return "max_tokens_exceeded"
        return ""

    async def _run_loop(
        self,
        session: Any,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        t0: float,
        *,
        max_turns: int,
    ) -> tuple[str, str]:
        last_text = ""
        for _ in range(max_turns):
            reason = self._breaker_reason(session, t0)
            if reason:
                return last_text, reason
            res = await self.adapter.complete(
                messages,
                tools=tools,
                tool_choice="auto" if tools else "none",
                reasoning_effort=self.config.reasoning_effort,
                on_usage=session.usage,
            )
            msg = res.get("message") or {}
            text = str(msg.get("content") or "")
            if text:
                last_text = text
                session.final_message = text
            messages.append(msg)
            tool_calls = msg.get("tool_calls") or []
            if not tools or not tool_calls:
                return last_text, ""
            for call in tool_calls:
                fn = call.get("function") or {}
                out = await run_session_tool(session, fn)
                messages.append({"role": "tool", "tool_call_id": call.get("id", "1"), "content": out})
        return last_text, "max_turns_reached"

    async def _restore_outputs(self, session: Any, outputs: dict[str, bytes]) -> None:
        for path, data in outputs.items():
            await session.write_file(path, data)

    async def _blind_audit(
        self, session: Any, spec: TaskSpec, report: VerifyReport, outputs: dict[str, bytes], t0: float
    ) -> tuple[AuditVerdict, str]:
        excerpts = {
            p: summarize_deliverable_for_audit(p, b, 3000) for p, b in list(outputs.items())[:8]
        }
        audit_prompt = (
            f"## Task\n{session.instruction}\n\n"
            f"## Contract (spec.json)\n{spec.model_dump_json()}\n\n"
            f"## VerifyReport\n{report.model_dump_json()}\n\n"
            f"## Deliverable Excerpts\n{excerpts}"
        )
        msgs = [
            {"role": "system", "content": AUDITOR_SYS},
            {"role": "user", "content": audit_prompt},
        ]
        raw, reason = await self._run_loop(session, msgs, tools=None, t0=t0, max_turns=2)
        return parse_audit_verdict(raw), reason

    async def solve(self, session: Any) -> str:
        t0 = time.monotonic()
        task_id = str(getattr(session, "task", {}).get("session") or getattr(session, "task", {}).get("task_id") or "task")
        mode = self.config.mode
        ckpt = CheckpointManager(task_id, root_dir=self.config.tmp_root)
        state = StateRecord(task_id=task_id, mode=mode)
        use_spec = mode in ("spec_state", "verifier", "full", "exp_strict_loop", "exp_multi_draft")
        use_verifier = mode in ("verifier", "full", "exp_strict_loop", "exp_multi_draft")
        use_auditor = mode in ("full", "exp_strict_loop", "exp_multi_draft")
        max_repairs = 0 if mode in ("baseline", "spec_state") else self.config.max_repairs
        breaker_reason = ""
        failure_tags: list[str] = []

        # 1) Contract Planner (spec.json)
        spec = parse_task_spec(task_id, session.instruction, "")
        if use_spec and not (breaker_reason := self._breaker_reason(session, t0)):
            p_msgs = [
                {"role": "system", "content": PLANNER_SYS.format(workdir=session.workdir)},
                {"role": "user", "content": session.instruction},
            ]
            plan_raw, r = await self._run_loop(
                session, p_msgs, tools=None, t0=t0, max_turns=1
            )
            breaker_reason = breaker_reason or r
            spec = parse_task_spec(task_id, session.instruction, plan_raw)
        if breaker_reason == "max_turns_reached":
            failure_tags.append("max_turns_reached")
            breaker_reason = ""
        ckpt.save_spec(spec)
        ckpt.save_state(state)
        initial_outputs = await read_deliverables(session, spec)
        if initial_outputs:
            ckpt.register_baseline(initial_outputs)

        # 2) Builder (optional exp_multi_draft runs one extra initial draft note)
        contract_ctx = f"\n\n## TaskSpec (spec.json)\n{spec.model_dump_json()}" if use_spec else ""
        b_msgs = [
            {"role": "system", "content": BUILDER_SYS.format(workdir=session.workdir)},
            {"role": "user", "content": f"{session.instruction}{contract_ctx}"},
        ]
        summary, r = await self._run_loop(
            session, b_msgs, tools=tools_for_session(session), t0=t0, max_turns=self.config.max_agent_turns
        )
        if r == "max_turns_reached":
            failure_tags.append("max_turns_reached")
        elif r:
            breaker_reason = breaker_reason or r
        state.last_summary = summary

        # 3) Verify -> Blind Audit -> Targeted Patch -> Rollback loop
        outputs = await read_deliverables(session, spec)
        report = verify_outputs(spec, outputs, run_calc_scripts=self.config.run_calc_scripts) if use_verifier else VerifyReport(passed=True, score=1.0)
        ckpt.snapshot(0, outputs, report.score)
        state.best_score, state.best_step = ckpt.best_score, ckpt.best_step
        state.completed_deliverables = sorted(outputs.keys())
        failure_tags.extend(report.failure_tags)
        ckpt.save_state(state)

        for repair_idx in range(1, max_repairs + 1):
            if breaker_reason := (breaker_reason or self._breaker_reason(session, t0)):
                break
            verdict = AuditVerdict(verdict="PASS" if report.passed else "FAIL", rationale="verifier-only")
            if use_auditor:
                verdict, ar = await self._blind_audit(session, spec, report, outputs, t0)
                if ar == "max_turns_reached":
                    failure_tags.append("max_turns_reached")
                elif ar:
                    breaker_reason = breaker_reason or ar
                if any(hc.verdict == "FAIL" for hc in verdict.hard_constraint_checks):
                    failure_tags.append("hard_constraint_failed")
                if verdict.defects:
                    failure_tags.extend(d.failure_tag for d in verdict.defects if d.failure_tag)
                    if any(d.is_hard_constraint for d in verdict.defects):
                        failure_tags.append("hard_constraint_failed")
            hard_failed = any(hc.verdict == "FAIL" for hc in verdict.hard_constraint_checks)
            if report.passed and verdict.verdict == "PASS" and not hard_failed:
                break
            ordered_defects = sorted(
                verdict.defects,
                key=lambda d: (0 if d.is_hard_constraint else 1, 0 if d.severity == "critical" else 1 if d.severity == "major" else 2),
            )
            state.step = repair_idx
            state.repair_count = repair_idx
            state.active_defects = ordered_defects
            ckpt.save_state(state)

            failed_hcs = [hc.model_dump() for hc in verdict.hard_constraint_checks if hc.verdict == "FAIL"]
            patch_prompt = (
                f"## Task\n{session.instruction}\n\n"
                f"## PRIORITY 1 — Failed Hard Constraints (binary gate G=0)\n{failed_hcs}\n\n"
                f"## Prioritized Defects\n{[d.model_dump() for d in ordered_defects]}\n\n"
                f"## Deterministic VerifyReport (score={report.score})\n{report.model_dump_json()}\n\n"
                f"## Blind Auditor Verdict ({verdict.verdict})\n{verdict.rationale}\n\n"
                "Fix ALL failed hard constraints FIRST, then remaining defects. Do not rewrite passing files."
            )
            patch_msgs = [
                {"role": "system", "content": BUILDER_SYS.format(workdir=session.workdir)},
                {"role": "user", "content": patch_prompt},
            ]
            p_sum, pr = await self._run_loop(
                session, patch_msgs, tools=tools_for_session(session), t0=t0, max_turns=self.config.max_agent_turns
            )
            if pr == "max_turns_reached":
                failure_tags.append("max_turns_reached")
            elif pr:
                breaker_reason = breaker_reason or pr
            new_outputs = await read_deliverables(session, spec)
            new_report = verify_outputs(spec, new_outputs, run_calc_scripts=self.config.run_calc_scripts)
            prev_best_score, prev_best_step = ckpt.best_score, ckpt.best_step
            ckpt.snapshot(repair_idx, new_outputs, new_report.score)
            if new_report.score < prev_best_score:
                rolled = ckpt.load_step(prev_best_step)
                await self._restore_outputs(session, rolled[1])
                ckpt.best_step, ckpt.best_score = prev_best_step, prev_best_score
                failure_tags.append("repair_regression_rolled_back")
                outputs, report = rolled[1], verify_outputs(spec, rolled[1])
            else:
                outputs, report, summary = new_outputs, new_report, p_sum or summary
                failure_tags.extend(new_report.failure_tags)
            state.best_score, state.best_step = ckpt.best_score, ckpt.best_step
            state.last_summary = summary
            ckpt.save_state(state)

        if breaker_reason and ckpt.best_step >= 0:
            best = ckpt.rollback_to_best()
            if best:
                await self._restore_outputs(session, best[2])
            failure_tags.append(breaker_reason)

        tel = self.adapter.telemetry
        rec = TaskTelemetry(
            task_id=task_id,
            mode=mode,
            model=self.adapter.config.model,
            prompt_tokens=tel.prompt_tokens,
            completion_tokens=tel.completion_tokens,
            cached_tokens=tel.cached_tokens,
            latency_ms=round(tel.latency_ms, 2),
            calls=tel.calls,
            errors_400=tel.errors_400,
            retries=tel.retries,
            final_score=report.score,
            best_step=max(0, ckpt.best_step),
            repair_count=state.repair_count,
            elapsed_sec=round(time.monotonic() - t0, 3),
            circuit_breaker_reason=breaker_reason,
            failure_tags=sorted(set(failure_tags)),
        )
        ckpt.append_telemetry(rec, out_path=self.config.telemetry_jsonl)
        return summary or session.final_message or "Completed."
