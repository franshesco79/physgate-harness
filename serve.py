# Copyright 2026 PhysGate Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""PhysGate WebSocket entrypoint speaking the official PLE serve protocol (v1)."""

from __future__ import annotations

import os
from pathlib import Path

import taskbridge

from physgate.adapter import ProxySafeAdapter
from physgate.orchestrator import PhysGateConfig, PhysGateOrchestrator


async def solve(session: taskbridge.Session) -> str:
    """Solve one PLE task session using PhysGateOrchestrator."""
    mock_mode = os.environ.get("PHYSGATE_MOCK", "0") == "1"
    cfg = PhysGateConfig.from_env()
    tel_env = os.environ.get("PHYSGATE_TELEMETRY_JSONL", "").strip()
    if tel_env:
        cfg.telemetry_jsonl = Path(tel_env)
    adapter = ProxySafeAdapter(mock=mock_mode)
    orchestrator = PhysGateOrchestrator(adapter=adapter, config=cfg)
    return await orchestrator.solve(session)


if __name__ == "__main__":
    taskbridge.run(solve)
