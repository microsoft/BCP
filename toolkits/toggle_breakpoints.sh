#!/usr/bin/env bash

set -euo pipefail

usage() {
    echo "Usage: $0 <open|close>"
}

if [[ $# -ne 1 ]]; then
    usage
    exit 1
fi

mode="$1"
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

case "$mode" in
    open|close) ;;
    *)
        usage
        exit 1
        ;;
esac

python3 - "$repo_root" "$mode" <<'PY'
from __future__ import annotations

import pathlib
import sys

repo_root = pathlib.Path(sys.argv[1])
mode = sys.argv[2]

targets = [
    ("rlinf/runners/embodied_runner.py", 271),
    ("rlinf/workers/actor/fsdp_actor_worker.py", 1119),
    ("rlinf/workers/env/env_worker.py", 1175),
    ("rlinf/workers/rollout/hf/huggingface_worker.py", 445),
]

SEARCH_RADIUS = 8
PROTECTION_RADIUS = 12


def normalize_line(line: str) -> tuple[str, str] | None:
    stripped = line.strip()
    if stripped == "breakpoint()":
        return line[: len(line) - len(line.lstrip())], "open"
    if stripped == "# breakpoint()":
        return line[: len(line) - len(line.lstrip())], "closed"
    return None


def replace_once(lines: list[str], path: pathlib.Path, target_line: int) -> str:
    search_candidates = []
    search_start = max(0, target_line - 1 - SEARCH_RADIUS)
    search_end = min(len(lines), target_line + SEARCH_RADIUS + 1)
    for index in range(search_start, search_end):
        if normalize_line(lines[index]) is not None:
            search_candidates.append(index)

    if len(search_candidates) != 1:
        raise RuntimeError(
            "Expected exactly one breakpoint in the search window "
            f"[line {search_start + 1}, line {search_end}] near line {target_line} in {path}, "
            f"found {len(search_candidates)}"
        )

    protection_candidates = []
    protection_start = max(0, target_line - 1 - PROTECTION_RADIUS)
    protection_end = min(len(lines), target_line + PROTECTION_RADIUS + 1)
    for index in range(protection_start, protection_end):
        if normalize_line(lines[index]) is not None:
            protection_candidates.append(index)

    if len(protection_candidates) != 1:
        raise RuntimeError(
            "Expected exactly one breakpoint in the protection window "
            f"[line {protection_start + 1}, line {protection_end}] near line {target_line} in {path}, "
            f"found {len(protection_candidates)}"
        )

    index = search_candidates[0]
    normalized = normalize_line(lines[index])
    assert normalized is not None
    indent, state = normalized

    if mode == "open":
        if state == "open":
            return "already-open"
        lines[index] = f"{indent}breakpoint()\n"
        return "opened"

    if state == "closed":
        return "already-closed"
    lines[index] = f"{indent}# breakpoint()\n"
    return "closed"


for relative_path, target_line in targets:
    path = repo_root / relative_path
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    status = replace_once(lines, path, target_line)
    if status in {"opened", "closed"}:
        path.write_text("".join(lines), encoding="utf-8")
    print(f"{status}: {relative_path}")
PY