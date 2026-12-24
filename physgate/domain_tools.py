"""Lightweight CPU-only engineering checks prioritizing Mechanical and Electrical."""

from __future__ import annotations

import io
import re
import zipfile
from typing import Any

SI_UNITS = re.compile(
    r"\b(?:kW|MW|kVA|MVA|kWh|MPa|kPa|Pa|mm|cm|m|km|m2|m3|kN|MN|kg|°C|degC|L/s|m3/h|Hz|kV|V|A|mA|Ω|ohm)\b"
)
IMP_UNITS = re.compile(
    r"\b(?:BTU|Btu/h|kBtu/h|TR|CFM|GPM|gpm|psi|ksi|kip|kips|ft|in|sq\s*ft|°F|degF|lb|lbs|psf|plf|AWG|kcmil)\b"
)
XLSX_ERROR_TOKENS = ("#REF!", "#DIV/0!", "#VALUE!", "#NAME?", "#N/A", "#NUM!")
IFC_HEADER_RE = re.compile(r"ISO-10303-21", re.I)
IFC_SCHEMA_RE = re.compile(r"FILE_SCHEMA\s*\(\s*\(\s*'([^']+)'", re.I)
IFC_ENTITY_RE = re.compile(r"=\s*(IFC[A-Z0-9_]+)\s*\(")


def detect_unit_system(text: str) -> dict[str, Any]:
    """Classify SI vs Imperial tokens present in engineering text."""
    si_hits = sorted(set(SI_UNITS.findall(text)))
    imp_hits = sorted(set(IMP_UNITS.findall(text)))
    if si_hits and imp_hits:
        system = "mixed"
    elif si_hits:
        system = "SI"
    elif imp_hits:
        system = "Imperial"
    else:
        system = "unknown"
    return {"system": system, "si_tokens": si_hits[:20], "imperial_tokens": imp_hits[:20]}


def check_cable_schedule_rows(rows: list[dict[str, Any]]) -> list[str]:
    """Basic Electrical sanity checks for LV/MV cable sizing rows."""
    issues: list[str] = []
    for idx, row in enumerate(rows):
        lower = {str(k).lower(): v for k, v in row.items()}
        for k in ("length", "length_m", "length_ft", "ampacity", "load_a", "current_a"):
            val = lower.get(k)
            if isinstance(val, (int, float)) and val < 0:
                issues.append(f"row {idx}: negative {k}={val}")
        load_a = lower.get("load_a") or lower.get("current_a")
        amp = lower.get("ampacity") or lower.get("derated_ampacity")
        if isinstance(load_a, (int, float)) and isinstance(amp, (int, float)) and amp < load_a:
            issues.append(f"row {idx}: ampacity ({amp}) < load ({load_a})")
        vdrop = lower.get("vdrop_pct") or lower.get("voltage_drop_pct")
        if isinstance(vdrop, (int, float)) and (vdrop < 0 or vdrop > 10):
            issues.append(f"row {idx}: unusual voltage drop {vdrop}%")
    return issues


def check_mep_records(records: list[dict[str, Any]]) -> list[str]:
    """Basic Mechanical/MEP sanity checks for routing, cooling, and LCC tables."""
    issues: list[str] = []
    for idx, row in enumerate(records):
        lower = {str(k).lower(): v for k, v in row.items()}
        for k in ("diameter", "diameter_mm", "flow_gpm", "flow_lps", "power_kw", "clashes", "clash_count"):
            val = lower.get(k)
            if isinstance(val, (int, float)) and val < 0:
                issues.append(f"row {idx}: negative {k}={val}")
        clashes = lower.get("clashes") or lower.get("clash_count")
        if isinstance(clashes, (int, float)) and clashes > 0:
            issues.append(f"row {idx}: unresolved clashes={clashes}")
    return issues


def inspect_ifc_bytes(data: bytes) -> dict[str, Any]:
    """Pure-Python IFC STEP sanity check (zero heavy CAD dependencies)."""
    text = data[:500_000].decode("utf-8", errors="replace")
    has_header = bool(IFC_HEADER_RE.search(text))
    m_schema = IFC_SCHEMA_RE.search(text)
    entities = IFC_ENTITY_RE.findall(text)
    return {
        "valid_header": has_header,
        "schema": m_schema.group(1) if m_schema else "",
        "entity_count_sample": len(entities),
        "has_end_marker": "END-ISO-10303-21" in data[-4096:].decode("utf-8", errors="replace"),
    }


def inspect_pdf_bytes(data: bytes) -> dict[str, Any]:
    """Lightweight PDF inspection using pypdf if installed, else magic/page-count fallback."""
    is_pdf = data.startswith(b"%PDF-")
    if not is_pdf:
        return {"valid_pdf": False, "pages": 0, "text_preview": ""}
    try:
        import pypdf  # optional lightweight dependency

        reader = pypdf.PdfReader(io.BytesIO(data))
        preview = (reader.pages[0].extract_text() or "")[:400] if reader.pages else ""
        return {"valid_pdf": True, "pages": len(reader.pages), "text_preview": preview}
    except Exception:  # noqa: BLE001
        pages = len(re.findall(rb"/Type\s*/Page[^s]", data))
        return {"valid_pdf": True, "pages": pages, "text_preview": ""}


def inspect_xlsx_bytes(data: bytes) -> dict[str, Any]:
    """Check XLSX zip integrity and scan XML/cells for Excel formula errors."""
    errors: list[str] = []
    sheets: list[str] = []
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            names = zf.namelist()
            sheets = [n for n in names if n.startswith("xl/worksheets/sheet") and n.endswith(".xml")]
            for sname in sheets:
                xml = zf.read(sname).decode("utf-8", errors="replace")
                for tok in XLSX_ERROR_TOKENS:
                    if tok in xml:
                        errors.append(f"{sname}: contains {tok}")
    except zipfile.BadZipFile:
        return {"valid_xlsx": False, "sheets": 0, "formula_errors": ["invalid zip archive"]}
    return {"valid_xlsx": bool(sheets), "sheets": len(sheets), "formula_errors": errors[:20]}


def extract_numbers(text: str, limit: int = 80) -> list[float]:
    """Extract finite numeric literals from text for cross-artifact sanity checks."""
    nums: list[float] = []
    for raw in re.findall(r"(?<![A-Za-z0-9_])[-+]?\d+(?:,\d{3})*(?:\.\d+)?(?![A-Za-z0-9_])", text):
        try:
            val = float(raw.replace(",", ""))
        except ValueError:
            continue
        if abs(val) > 1e-12:
            nums.append(val)
        if len(nums) >= limit:
            break
    return nums
