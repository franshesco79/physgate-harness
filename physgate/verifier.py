"""Zero-LLM deterministic verifier for PhysGate deliverables."""

from __future__ import annotations

import ast
import csv
import io
import json
import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from physgate.domain_tools import (
    check_cable_schedule_rows,
    check_mep_records,
    detect_unit_system,
    extract_numbers,
    inspect_ifc_bytes,
    inspect_pdf_bytes,
    inspect_xlsx_bytes,
    inspect_zip_bytes,
)
from physgate.schemas import CheckResult, TaskSpec, VerifyReport

BAD_TOKENS = frozenset({"nan", "inf", "-inf", "+inf", "infinity", "-infinity"})
PLACEHOLDER_RE = re.compile(r"\b(?:TODO|TBD|PLACEHOLDER|FIXME)\b|\[DATO[A-Z_]*|<YOUR_|<FILL_", re.I)
TRUNCATION_RE = re.compile(r"\[\.{3}\s*(?:truncated|cut|compacted)|<<\s*EOF\b", re.I)


def _parse_json_strict(text: str) -> Any:
    def _reject_const(val: str) -> None:
        raise ValueError(f"Non-finite JSON constant: {val}")

    return json.loads(text, parse_constant=_reject_const)


def _check_csv(text: str) -> tuple[bool, list[dict[str, Any]], str]:
    reader = csv.reader(io.StringIO(text))
    rows = list(reader)
    if not rows:
        return False, [], "empty CSV"
    width = len(rows[0])
    bad_rows: list[str] = []
    for i, r in enumerate(rows):
        if len(r) != width:
            bad_rows.append(f"row {i}: {len(r)} cols != {width}")
        for cell in r:
            if cell.strip().lower() in BAD_TOKENS:
                bad_rows.append(f"row {i}: bad token '{cell}'")
    if bad_rows:
        return False, [], "; ".join(bad_rows[:5])
    dicts = [dict(zip(rows[0], r)) for r in rows[1:]]
    return True, dicts, f"{len(rows) - 1} data rows, {width} cols"


def _run_python_script(data: bytes, timeout_sec: float = 5.0) -> tuple[bool, str]:
    with tempfile.NamedTemporaryFile(suffix=".py", delete=False) as tf:
        tf.write(data)
        tmp_path = Path(tf.name)
    try:
        proc = subprocess.run(
            [sys.executable, str(tmp_path)],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        if proc.returncode != 0:
            return False, (proc.stderr or proc.stdout).strip()[:240]
        return True, "script exited 0"
    except subprocess.TimeoutExpired:
        return False, f"script timed out after {timeout_sec}s"
    finally:
        tmp_path.unlink(missing_ok=True)


def _collect_numeric_facts(obj: Any, prefix: str, out: dict[str, float]) -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)) and math.isfinite(obj):
        out[prefix] = float(obj)
    elif isinstance(obj, dict):
        for k, v in list(obj.items())[:40]:
            _collect_numeric_facts(v, f"{prefix}.{k}" if prefix else str(k), out)


def verify_outputs(
    spec: TaskSpec,
    outputs: dict[str, bytes],
    *,
    run_calc_scripts: bool = False,
    script_timeout_sec: float = 5.0,
) -> VerifyReport:
    """Validate deliverables deterministically without any LLM calls."""
    checks: list[CheckResult] = []
    warnings: list[str] = []
    numeric_facts: dict[str, float] = {}
    text_blobs: list[str] = []
    failure_tags: list[str] = []

    expected = spec.deliverables or []
    for d in expected:
        if d.path.endswith("/") or d.fmt.lower() in ("dir", "directory"):
            continue
        raw = outputs.get(d.path)
        if raw is None:
            checks.append(CheckResult(
                name=f"exists:{Path(d.path).name}",
                passed=False,
                severity="critical" if d.required else "major",
                score=0.0,
                message=f"Missing deliverable: {d.path}",
                target=d.path,
                failure_tag="missing_deliverable",
            ))
            continue
        ok_size = len(raw) >= d.min_bytes
        checks.append(CheckResult(
            name=f"size:{Path(d.path).name}",
            passed=ok_size,
            severity="critical" if d.required else "minor",
            score=1.0 if ok_size else 0.0,
            message=f"{len(raw)} bytes (min {d.min_bytes})",
            target=d.path,
            failure_tag="" if ok_size else "empty_deliverable",
        ))

    # Expand valid ZIP deliverables (e.g. submission.zip in 12/29 dev tasks) for inner validation.
    expanded_items: list[tuple[str, bytes]] = []
    for path, raw in sorted(outputs.items()):
        expanded_items.append((path, raw))
        if Path(path).suffix.lower() == ".zip" and raw:
            zinfo = inspect_zip_bytes(raw)
            checks.append(CheckResult(
                name=f"zip:{Path(path).name}",
                passed=zinfo["valid_zip"],
                severity="critical",
                score=1.0 if zinfo["valid_zip"] else 0.0,
                message=zinfo["error"] or f"{len(zinfo['names'])} member(s)",
                target=path,
                failure_tag="" if zinfo["valid_zip"] else "invalid_zip",
            ))
            for mname, mbytes in sorted(zinfo["members"].items()):
                expanded_items.append((f"{path}!/{mname}", mbytes))

    for path, raw in expanded_items:
        suffix = Path(path.split("!/")[-1]).suffix.lower()
        name = Path(path.split("!/")[-1]).name
        if suffix == ".zip":
            continue
        if not raw or not raw.strip():
            checks.append(CheckResult(
                name=f"non_empty:{name}", passed=False, severity="critical",
                score=0.0, message=f"Empty or whitespace-only deliverable: {path}",
                target=path, failure_tag="empty_deliverable",
            ))
            continue
        if suffix == ".py":
            text = raw.decode("utf-8", errors="replace")
            try:
                ast.parse(text)
                checks.append(CheckResult(name=f"py_syntax:{name}", passed=True, target=path, message="AST valid"))
                if run_calc_scripts:
                    ok_run, msg = _run_python_script(raw, script_timeout_sec)
                    checks.append(CheckResult(
                        name=f"py_exec:{name}", passed=ok_run, severity="major",
                        score=1.0 if ok_run else 0.0, message=msg, target=path,
                        failure_tag="" if ok_run else "script_runtime_error",
                    ))
            except SyntaxError as exc:
                checks.append(CheckResult(
                    name=f"py_syntax:{name}", passed=False, severity="critical",
                    score=0.0, message=f"SyntaxError: {exc.msg} line {exc.lineno}",
                    target=path, failure_tag="python_syntax_error",
                ))
        elif suffix == ".json":
            try:
                obj = _parse_json_strict(raw.decode("utf-8"))
                checks.append(CheckResult(name=f"json:{name}", passed=True, target=path, message="valid finite JSON"))
                _collect_numeric_facts(obj, name, numeric_facts)
                if isinstance(obj, list) and obj and isinstance(obj[0], dict):
                    issues = (check_cable_schedule_rows(obj) if spec.discipline == "electrical"
                              else check_mep_records(obj) if spec.discipline == "mechanical" else [])
                    if issues:
                        checks.append(CheckResult(
                            name=f"domain:{name}", passed=False, severity="major",
                            score=0.3, message="; ".join(issues[:4]), target=path,
                            failure_tag="domain_constraint_violation",
                        ))
            except (UnicodeDecodeError, ValueError) as exc:
                checks.append(CheckResult(
                    name=f"json:{name}", passed=False, severity="critical",
                    score=0.0, message=str(exc)[:200], target=path, failure_tag="invalid_json",
                ))
        elif suffix == ".csv":
            ok_csv, rows, msg = _check_csv(raw.decode("utf-8", errors="replace"))
            checks.append(CheckResult(
                name=f"csv:{name}", passed=ok_csv, severity="major",
                score=1.0 if ok_csv else 0.0, message=msg, target=path,
                failure_tag="" if ok_csv else "invalid_csv",
            ))
            if ok_csv:
                if spec.discipline == "electrical":
                    for i in check_cable_schedule_rows(rows)[:5]:
                        warnings.append(f"{name}: {i}")
                elif spec.discipline == "mechanical":
                    for i in check_mep_records(rows)[:5]:
                        warnings.append(f"{name}: {i}")
        elif suffix == ".ifc":
            info = inspect_ifc_bytes(raw)
            ok_ifc = info["valid_header"] and info["has_end_marker"]
            checks.append(CheckResult(
                name=f"ifc:{name}", passed=ok_ifc, severity="critical",
                score=1.0 if ok_ifc else 0.0, message=str(info), target=path,
                failure_tag="" if ok_ifc else "invalid_ifc",
            ))
        elif suffix == ".pdf":
            info = inspect_pdf_bytes(raw)
            checks.append(CheckResult(
                name=f"pdf:{name}", passed=info["valid_pdf"], severity="major",
                score=1.0 if info["valid_pdf"] else 0.0, message=f"pages={info['pages']}",
                target=path, failure_tag="" if info["valid_pdf"] else "invalid_pdf",
            ))
        elif suffix == ".xlsx":
            info = inspect_xlsx_bytes(raw)
            ok_xl = info["valid_xlsx"] and not info["formula_errors"]
            checks.append(CheckResult(
                name=f"xlsx:{name}", passed=ok_xl, severity="major",
                score=1.0 if ok_xl else 0.0,
                message=f"sheets={info['sheets']} errors={info['formula_errors'][:3]}",
                target=path, failure_tag="" if ok_xl else "invalid_xlsx",
            ))
        elif suffix in (".md", ".txt", ".rst", ".html", ".xml", ".yaml", ".yml"):
            text_blobs.append(raw.decode("utf-8", errors="replace"))

    combined_text = "\n".join(text_blobs)
    if combined_text:
        ph_hits = sorted(set(PLACEHOLDER_RE.findall(combined_text)))
        if ph_hits:
            checks.append(CheckResult(
                name="no_placeholders",
                passed=False,
                severity="major",
                score=0.0,
                message=f"Unfilled placeholders detected: {', '.join(ph_hits[:6])}",
                failure_tag="placeholder_detected",
            ))
        trunc_hits = TRUNCATION_RE.findall(combined_text)
        unclosed_fence = combined_text.count("```") % 2 == 1
        if trunc_hits or unclosed_fence:
            why = "unclosed markdown code fence" if unclosed_fence else f"truncation marker: {trunc_hits[0]}"
            checks.append(CheckResult(
                name="no_truncation",
                passed=False,
                severity="major",
                score=0.0,
                message=f"Possible truncated deliverable ({why})",
                failure_tag="truncated_file",
            ))
        for hdr in spec.required_headers:
            if hdr and hdr.lower() not in combined_text.lower():
                checks.append(CheckResult(
                    name=f"header:{hdr[:24]}",
                    passed=False,
                    severity="major",
                    score=0.0,
                    message=f"Required header/section missing: {hdr}",
                    failure_tag="missing_required_header",
                ))
        all_lower = (combined_text + "\n" + "\n".join(numeric_facts.keys())).lower()
        for key in spec.expected_numeric_keys:
            if key and key.lower() not in all_lower:
                checks.append(CheckResult(
                    name=f"key:{key[:24]}",
                    passed=False,
                    severity="minor",
                    score=0.0,
                    message=f"Expected numeric key missing: {key}",
                    failure_tag="missing_expected_key",
                ))
        uinfo = detect_unit_system(combined_text)
        if spec.unit_system in ("SI", "Imperial") and uinfo["system"] == "mixed":
            warnings.append(f"Mixed SI/Imperial units detected: {uinfo['si_tokens'][:5]} vs {uinfo['imperial_tokens'][:5]}")
            failure_tags.append("mixed_units_warning")
        elif spec.unit_system in ("SI", "Imperial") and uinfo["system"] == "unknown":
            warnings.append(f"Expected {spec.unit_system} units not clearly detected in text deliverables")
            failure_tags.append("missing_units_warning")
        if numeric_facts:
            report_nums = extract_numbers(combined_text, limit=200)
            checked, matched = 0, 0
            for key, val in list(numeric_facts.items())[:10]:
                if abs(val) < 1e-6:
                    continue
                checked += 1
                if any(math.isclose(val, rn, rel_tol=0.02, abs_tol=1e-2) for rn in report_nums):
                    matched += 1
            if checked > 0:
                ratio = matched / checked
                ok_cons = ratio >= 0.5
                checks.append(CheckResult(
                    name="numeric_cross_consistency",
                    passed=ok_cons,
                    severity="minor",
                    score=ratio,
                    message=f"{matched}/{checked} structured numbers mirrored in text report",
                    failure_tag="" if ok_cons else "numeric_inconsistency",
                ))

    if not checks:
        return VerifyReport(passed=bool(outputs), score=1.0 if outputs else 0.0, warnings=warnings)
    critical_failed = any(not c.passed and c.severity == "critical" for c in checks)
    raw_score = sum(c.score for c in checks) / len(checks)
    score = min(0.4, raw_score) if critical_failed else raw_score
    tags = sorted(set(failure_tags + [c.failure_tag for c in checks if not c.passed and c.failure_tag]))
    return VerifyReport(
        passed=all(c.passed for c in checks),
        score=round(score, 4),
        checks=checks,
        warnings=warnings,
        numeric_facts=numeric_facts,
        failure_tags=tags,
    )
