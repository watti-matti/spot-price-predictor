"""One calibration history per variant of the price model.

What the calibrators learn is the error of one forecast. The SE1 term
changes that forecast when it is `on`, so `on` and `shadow`/`off` need
their own history. Up to v2.22.14 changing the setting deleted what had
been learned, and changing it back deleted it again. Now the history not in
use waits under `kept/<key>/` beside the active files.

The active files stay where they always were, and the sidecar beside them
says whose they are. A switch is a series of moves within one directory
tree. The sidecar is rewritten between moving the old files out and the new
ones in, so a switch that was interrupted is completed at the next start and
never mixes the two.

Pure module, no Home Assistant imports.
"""
from __future__ import annotations

import json
import logging
import os
import re
import shutil
from collections.abc import Collection, Iterable
from pathlib import Path
from typing import Any

_LOGGER = logging.getLogger(__name__)

KEPT_DIR = "kept"
_RECORD = "kept.json"


def _dir(state_dir: Path, key: str) -> Path:
    return state_dir / KEPT_DIR / re.sub(r"[^A-Za-z0-9.-]", "_", key)


def _files(folder: Path, patterns: Iterable[str]) -> list[Path]:
    return sorted({p for pat in patterns for p in folder.glob(pat) if p.is_file()})


def remove(state_dir: Path, patterns: Iterable[str]) -> list[str]:
    """Delete the active files. Returns the names of those deleted."""
    gone = []
    for p in _files(state_dir, patterns):
        try:
            p.unlink()
            gone.append(p.name)
        except OSError as exc:
            _LOGGER.warning("calibration: could not discard %s (%s)", p, exc)
    return gone


def set_aside(state_dir: Path, patterns: Iterable[str], record: dict[str, Any]) -> None:
    """Move the active files to the store of `record["model_fingerprint"]`."""
    target = _dir(state_dir, record["model_fingerprint"])
    try:
        target.mkdir(parents=True, exist_ok=True)
        (target / _RECORD).write_text(json.dumps(record), encoding="utf-8")
        for p in _files(state_dir, patterns):
            os.replace(p, target / p.name)
    except OSError as exc:
        _LOGGER.warning("calibration: could not keep the history of the previous "
                        "setting (%s); it starts again", exc)
        remove(state_dir, patterns)


def kept_record(state_dir: Path, key: str) -> dict[str, Any] | None:
    """The sidecar of a kept history, or None when there is none to restore."""
    folder = _dir(state_dir, key)
    try:
        record = json.loads((folder / _RECORD).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(record, dict) or record.get("model_fingerprint") != key:
        return None
    return record if len(list(folder.iterdir())) > 1 else None


def restore(state_dir: Path, key: str) -> None:
    """Move a kept history back. Call it after the sidecar names `key`.

    Also completes a switch that was interrupted here: an active file is
    newer than a kept one and is left alone."""
    folder = _dir(state_dir, key)
    if not folder.is_dir():
        return
    try:
        for p in sorted(folder.iterdir()):
            if p.name != _RECORD and not (state_dir / p.name).exists():
                os.replace(p, state_dir / p.name)
        shutil.rmtree(folder)
    except OSError as exc:
        _LOGGER.warning("calibration: could not restore %s (%s)", folder, exc)


def prune(state_dir: Path, keys: Collection[str]) -> None:
    """Delete kept histories of other models than `keys`."""
    wanted = {_dir(state_dir, k).name for k in keys}
    root = state_dir / KEPT_DIR
    for folder in root.iterdir() if root.is_dir() else ():
        if folder.name not in wanted:
            shutil.rmtree(folder, ignore_errors=True)


def switch(state_dir: Path, patterns: Iterable[str], record: dict[str, Any],
           key: str, related: Collection[str] | None) -> dict[str, Any] | None:
    """Take the active files of `record` out of use, for `key` to take over.

    `related`: the keys this model can have, depending on settings. Their
    histories are kept, all others are deleted. None: not known now, so
    nothing is deleted on a guess.

    Returns the sidecar of the history kept for `key`, or None when it has to
    start from nothing. The caller writes the new sidecar and then calls
    `restore`."""
    patterns = tuple(patterns)
    previous = record.get("model_fingerprint")
    if previous and (related is None or previous in related):
        set_aside(state_dir, patterns, record)
    else:
        remove(state_dir, patterns)
    if related is not None:
        prune(state_dir, {key, *related})
    return kept_record(state_dir, key)
