"""Pydantic models and audit-trail helpers for the Day 27 HITL lab.

`audit_log.json` lives next to this file and is treated as an **append-only**
JSON array: every write reads the existing list, appends one record and rewrites
the whole file through a temporary file + atomic ``os.replace`` so history is
never lost, even if the process dies mid-write.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

AUDIT_LOG_PATH = Path(__file__).resolve().parent / "audit_log.json"

# decision values that may appear in an AuditEntry
DECISION_AUTO = "auto_execute"   # agent executed a low-risk action, no human
DECISION_APPROVE = "approve"     # human approved the proposed action
DECISION_REJECT = "reject"       # human rejected -> action aborted
DECISION_EDIT = "edit"           # human edited the action, then approved


class AuditEntry(BaseModel):
    """One immutable record in the audit trail."""

    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    agent_id: str
    action: str
    confidence: float
    reviewer_id: Optional[str] = None          # None for pure agent decisions
    decision: str                              # see DECISION_* constants above
    customer_id: Optional[str] = None          # extra context, not required by spec
    reasoning: Optional[str] = None            # extra context, not required by spec


def read_audit(path: "os.PathLike[str] | str" = AUDIT_LOG_PATH) -> list[dict]:
    """Return the current audit list (``[]`` if the file is missing/corrupt)."""
    p = Path(path)
    if not p.exists():
        return []
    try:
        with p.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (json.JSONDecodeError, OSError):
        return []
    return data if isinstance(data, list) else []


def append_audit(
    entry: AuditEntry,
    path: "os.PathLike[str] | str" = AUDIT_LOG_PATH,
) -> AuditEntry:
    """Append ``entry`` to the audit log without rewriting existing history."""
    p = Path(path)
    entries = read_audit(p)
    entries.append(entry.model_dump())

    tmp = p.parent / (p.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(entries, fh, indent=2, ensure_ascii=False)
    os.replace(tmp, p)  # atomic on POSIX and Windows
    return entry
