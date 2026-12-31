"""Disk-backed checkpoint and compact state manager under /tmp/physgate/<task_id>."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path

from physgate.schemas import StateRecord, TaskSpec, TaskTelemetry, utc_now_iso

DEFAULT_MAX_BYTES = 256 * 1024 * 1024  # 256 MiB cap inside the 1 GiB /tmp budget
DEFAULT_KEEP_LAST = 2
DEFAULT_LARGE_UNCHANGED_BYTES = 1 * 1024 * 1024  # 1 MiB threshold to skip unchanged large files


def _safe_id(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._-")
    return cleaned[:96] or "task"


def _rel_storage_name(container_path: str) -> str:
    digest = hashlib.sha256(container_path.encode("utf-8")).hexdigest()[:12]
    base = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(container_path).name)[:64] or "file"
    return f"{digest}_{base}"


def default_tmp_root() -> Path:
    """Resolve runtime temp root: /tmp/physgate on Linux/Stage 2, writable fallback on Windows."""
    env_root = os.environ.get("PHYSGATE_TMP_ROOT", "").strip()
    if env_root:
        return Path(env_root)
    if os.name != "nt":
        return Path("/tmp/physgate")
    return Path(tempfile.gettempdir()) / "physgate"


class CheckpointManager:
    """Manages spec.json, state.json, telemetry JSONL, and rollback snapshots without symlinks."""

    def __init__(
        self,
        task_id: str,
        root_dir: Path | str | None = None,
        max_bytes: int = DEFAULT_MAX_BYTES,
        keep_last: int = DEFAULT_KEEP_LAST,
        large_unchanged_bytes: int = DEFAULT_LARGE_UNCHANGED_BYTES,
    ) -> None:
        self.task_id = task_id
        self.root = Path(root_dir) if root_dir is not None else default_tmp_root()
        self.task_dir = self.root / _safe_id(task_id)
        self.ckpt_root = self.task_dir / "checkpoints"
        self.max_bytes = max_bytes
        self.keep_last = max(1, keep_last)
        self.large_unchanged_bytes = large_unchanged_bytes
        self.baseline_hashes: dict[str, str] = {}
        self.skipped_unchanged: dict[str, str] = {}
        self.best_step: int = -1
        self.best_score: float = -1.0
        self.task_dir.mkdir(parents=True, exist_ok=True)
        self.ckpt_root.mkdir(parents=True, exist_ok=True)

    def register_baseline(self, outputs: dict[str, bytes]) -> None:
        """Record initial file digests so large unchanged files are skipped in snapshots."""
        for container_path, data in outputs.items():
            self.baseline_hashes.setdefault(container_path, hashlib.sha256(data).hexdigest())

    @property
    def spec_path(self) -> Path:
        return self.task_dir / "spec.json"

    @property
    def state_path(self) -> Path:
        return self.task_dir / "state.json"

    @property
    def telemetry_path(self) -> Path:
        return self.task_dir / "telemetry.jsonl"

    def save_spec(self, spec: TaskSpec) -> Path:
        self.spec_path.write_text(spec.model_dump_json(indent=2), encoding="utf-8")
        return self.spec_path

    def load_spec(self) -> TaskSpec | None:
        if not self.spec_path.exists():
            return None
        return TaskSpec.model_validate_json(self.spec_path.read_text(encoding="utf-8"))

    def save_state(self, state: StateRecord) -> Path:
        state.updated_at = utc_now_iso()
        self.state_path.write_text(state.model_dump_json(indent=2), encoding="utf-8")
        return self.state_path

    def load_state(self) -> StateRecord | None:
        if not self.state_path.exists():
            return None
        return StateRecord.model_validate_json(self.state_path.read_text(encoding="utf-8"))

    def append_telemetry(self, rec: TaskTelemetry, out_path: Path | None = None) -> Path:
        target = out_path or self.telemetry_path
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as fh:
            fh.write(rec.model_dump_json() + "\n")
        return target

    def _dir_size(self, path: Path) -> int:
        total = 0
        for item in path.rglob("*"):
            if item.is_file() and not item.is_symlink():
                total += item.stat().st_size
        return total

    def _prune_if_needed(self) -> None:
        dirs = sorted(
            (p for p in self.ckpt_root.iterdir() if p.is_dir() and p.name.startswith("step_")),
            key=lambda p: int(p.name.split("_", 1)[1]),
        )
        # Always retain only the `keep_last` most recent steps plus `best_step`.
        keep_steps = {int(d.name.split("_", 1)[1]) for d in dirs[-self.keep_last :]}
        if self.best_step >= 0:
            keep_steps.add(self.best_step)
        for d in dirs:
            step = int(d.name.split("_", 1)[1])
            if step not in keep_steps:
                shutil.rmtree(d, ignore_errors=True)
        # Enforce hard byte budget on remaining non-best snapshots if needed.
        if self._dir_size(self.ckpt_root) <= self.max_bytes:
            return
        for d in dirs:
            if not d.exists():
                continue
            step = int(d.name.split("_", 1)[1])
            if step == self.best_step:
                continue
            shutil.rmtree(d, ignore_errors=True)
            if self._dir_size(self.ckpt_root) <= self.max_bytes:
                break

    def snapshot(self, step: int, outputs: dict[str, bytes], score: float) -> Path:
        """Persist raw bytes for changed/small editable outputs at step_N; update best score tracker."""
        step_dir = self.ckpt_root / f"step_{step}"
        if step_dir.exists():
            shutil.rmtree(step_dir)
        step_dir.mkdir(parents=True, exist_ok=True)
        manifest: dict[str, str] = {}
        skipped: list[str] = []
        for container_path, data in outputs.items():
            digest = hashlib.sha256(data).hexdigest()
            if (
                len(data) >= self.large_unchanged_bytes
                and self.baseline_hashes.get(container_path) == digest
            ):
                skipped.append(container_path)
                self.skipped_unchanged[container_path] = digest
                continue
            fname = _rel_storage_name(container_path)
            (step_dir / fname).write_bytes(data)
            manifest[container_path] = fname
        meta = {
            "step": step,
            "score": score,
            "files": manifest,
            "skipped_unchanged": skipped,
            "created_at": utc_now_iso(),
        }
        (step_dir / "manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        if score >= self.best_score:
            self.best_score = score
            self.best_step = step
        self._prune_if_needed()
        return step_dir

    def load_step(self, step: int) -> tuple[float, dict[str, bytes]]:
        step_dir = self.ckpt_root / f"step_{step}"
        meta_path = step_dir / "manifest.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Checkpoint step_{step} not found")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        outputs: dict[str, bytes] = {}
        for container_path, fname in meta.get("files", {}).items():
            fpath = step_dir / fname
            if fpath.is_file() and not fpath.is_symlink():
                outputs[container_path] = fpath.read_bytes()
        return float(meta.get("score", 0.0)), outputs

    def rollback_to_best(self) -> tuple[int, float, dict[str, bytes]] | None:
        """Return (best_step, best_score, outputs) for the best recorded checkpoint."""
        if self.best_step < 0:
            return None
        score, outputs = self.load_step(self.best_step)
        return self.best_step, score, outputs

    def cleanup(self) -> None:
        """Remove temporary task directory (called optionally in tests or tight /tmp)."""
        shutil.rmtree(self.task_dir, ignore_errors=True)
