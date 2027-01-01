"""Crash-safe progress journal for the daily task queue.

The queue itself lives in ok-script's task config.  This small journal records
which enabled rows of an interrupted pass are still pending, which row needs a
human check, and the spending/handoff flags granted for that pass.  Resuming
never replays completed rows and never authorizes new spending; the only way
past an unresolved row is the explicit ``confirm_and_skip_current`` action
after the player checked the ledger and game screen.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path

from src.config_guard import atomic_write_json
from src.daily_queue import normalize_rows, state_key
from src.queue_policy import (
    ALLOW_SPENDING_KEY, SKIP_COFFEE_REWARD_KEY, SKIP_RED_VINE_LOSS_KEY,
)

JOURNAL_VERSION = 1
JOURNAL_DIRNAME = "recovery"
JOURNAL_FILENAME = "daily_queue_state.json"
UNRESOLVED_STATUSES = frozenset(("failed", "blocked", "handoff_hold", "return_unconfirmed"))
_DONE_STATUSES = frozenset(("completed", "skipped", "off"))


class QueueJournalError(RuntimeError):
    """The queue journal is corrupt or the requested transition is unsafe."""


def _now_iso(now=None) -> str:
    moment = datetime.fromtimestamp(
        datetime.now(timezone.utc).timestamp() if now is None else float(now),
        timezone.utc,
    )
    return moment.isoformat(timespec="seconds")


def _valid_state(value) -> bool:
    if not isinstance(value, dict) or value.get("version") != JOURNAL_VERSION:
        return False
    try:
        rows = normalize_rows(value.get("rows"))
    except ValueError:
        return False
    keys = {row["key"] for row in rows}
    pending = value.get("pending")
    done = value.get("done")
    if not isinstance(pending, list) or not isinstance(done, list):
        return False
    if any(type(item) is not str for item in pending + done):
        return False
    if len(set(pending)) != len(pending) or len(set(done)) != len(done):
        return False
    if not set(pending) <= keys or not set(done) <= keys or set(pending) & set(done):
        return False
    active = value.get("active", "")
    if type(active) is not str or (active and active not in pending):
        return False
    if type(value.get("active_status", "")) is not str:
        return False
    if type(value.get("active_unresolved")) is not bool:
        return False
    if type(value.get("reason", "")) is not str:
        return False
    for key in (ALLOW_SPENDING_KEY, SKIP_COFFEE_REWARD_KEY, SKIP_RED_VINE_LOSS_KEY):
        if type(value.get(key)) is not bool:
            return False
    if type(value.get("started_at", "")) is not str:
        return False
    return True


def _blank_state(rows, flags: dict[str, bool], now=None) -> dict:
    clean = normalize_rows(rows)
    pending = [row["key"] for row in clean if row["enabled"]]
    return {
        "version": JOURNAL_VERSION,
        "rows": clean,
        "pending": pending,
        "done": [row["key"] for row in clean if not row["enabled"]],
        "active": "",
        "active_status": "",
        "active_unresolved": False,
        "reason": "",
        ALLOW_SPENDING_KEY: bool(flags.get(ALLOW_SPENDING_KEY, False)),
        SKIP_COFFEE_REWARD_KEY: bool(flags.get(SKIP_COFFEE_REWARD_KEY, False)),
        SKIP_RED_VINE_LOSS_KEY: bool(flags.get(SKIP_RED_VINE_LOSS_KEY, False)),
        "started_at": _now_iso(now),
    }


class QueueJournal:
    """Durable journal file (or in-memory when ``path`` is None)."""

    def __init__(self, path=None):
        self.path = Path(path) if path is not None else None
        self._memory: dict | None = None

    def load(self) -> tuple[dict | None, str]:
        """Return ``(state, error)``; ``state`` is None when no pass is saved."""
        if self.path is None:
            state = deepcopy(self._memory)
            if state is None:
                return None, ""
            if not _valid_state(state):
                return None, "The saved daily queue progress is invalid; check it by hand."
            return state, ""
        try:
            if not self.path.exists():
                return None, ""
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError, UnicodeError) as exc:
            return None, (
                f"The saved daily queue progress cannot be read or is corrupt ({type(exc).__name__})."
            )
        if not _valid_state(raw):
            return None, "The saved daily queue progress is invalid; check it by hand."
        return raw, ""

    def save(self, state: dict) -> None:
        if not _valid_state(state):
            raise QueueJournalError("Attempted to save invalid daily queue progress.")
        clean = deepcopy(state)
        if self.path is None:
            self._memory = clean
            return
        try:
            atomic_write_json(self.path, clean)
        except OSError as exc:
            raise QueueJournalError(
                f"The daily queue progress could not be saved ({type(exc).__name__})."
            ) from exc

    def clear(self) -> None:
        if self.path is None:
            self._memory = None
            return
        try:
            self.path.unlink(missing_ok=True)
        except OSError as exc:
            raise QueueJournalError(
                f"The daily queue progress could not be cleared ({type(exc).__name__})."
            ) from exc

    def begin(self, rows, *, allow_spending=False, skip_coffee_reward=False,
              skip_red_vine_loss=False, now=None) -> dict:
        state = _blank_state(
            rows,
            {
                ALLOW_SPENDING_KEY: allow_spending,
                SKIP_COFFEE_REWARD_KEY: skip_coffee_reward,
                SKIP_RED_VINE_LOSS_KEY: skip_red_vine_loss,
            },
            now=now,
        )
        if not state["pending"]:
            self.clear()
            return state
        self.save(state)
        return state

    @staticmethod
    def active_unresolved(state: dict | None) -> bool:
        return bool(state and state.get("active_unresolved"))

    @staticmethod
    def resume_rows(state: dict) -> list[dict]:
        pending = set(state["pending"])
        return [row for row in state["rows"] if row["key"] in pending]

    @staticmethod
    def resume_flags(state: dict) -> dict[str, bool]:
        """Resuming an interrupted pass never grants spending or reward skipping."""
        return {
            ALLOW_SPENDING_KEY: False,
            SKIP_COFFEE_REWARD_KEY: False,
            SKIP_RED_VINE_LOSS_KEY: False,
            "original_allow_spending": state[ALLOW_SPENDING_KEY],
        }

    def record_run(self, state: dict, records, *, cancelled=False, cleanup_failed=False,
                   cleanup_reason="", now=None) -> dict | None:
        """Update pending/done sets from one runtime pass; clear when finished."""
        clean = normalize_rows(state["rows"])
        by_key = {row["key"]: row for row in clean}
        status = {
            record["key"]: record
            for record in (records or ())
            if isinstance(record, dict) and record.get("key") in by_key
        }
        pending = list(state["pending"])
        done = list(state["done"])
        active = ""
        active_status = ""
        active_unresolved = False
        cleanup_detail = str(cleanup_reason or "").strip()
        reason = ""
        for key in list(pending):
            record = status.get(key)
            if record is None:
                continue
            row_status = str(record.get("status", "") or "")
            row_reason = str(record.get("reason", "") or "").strip()
            if row_status in _DONE_STATUSES:
                pending.remove(key)
                if key not in done:
                    done.append(key)
                continue
            if row_status in UNRESOLVED_STATUSES or (cleanup_failed and row_status != "stopped"):
                if not active_unresolved:
                    active = key
                    active_status = row_status or "failed"
                    active_unresolved = True
                    parts = [part for part in (row_reason, cleanup_detail) if part]
                    reason = " | ".join(dict.fromkeys(parts))
            elif row_status == "stopped" or cancelled:
                # A stopped row is not proven finished.  Keep it pending; the
                # next explicit continue starts from it with no spending.
                if not active and row_status not in ("", "blocked") and "stopped before this step started" not in row_reason:
                    active = key
                    active_status = row_status or "stopped"
        if cleanup_failed:
            active_unresolved = True
            if not reason and cleanup_detail:
                reason = cleanup_detail
        if cancelled and not active_unresolved and pending:
            active = pending[0]
            active_status = "stopped"
        if not pending:
            self.clear()
            return None
        updated = deepcopy(state)
        # A failed earlier row can own "active" while gifts also need review.
        gift_status = status.get("builtin:gifts", {}).get("status")
        if gift_status in UNRESOLVED_STATUSES:
            updated["gift_review"] = True
        updated.update(
            rows=clean,
            pending=pending,
            done=done,
            active=active,
            active_status=active_status,
            active_unresolved=active_unresolved,
            reason=reason,
        )
        self.save(updated)
        return updated

    def confirm_and_skip_current(self, *, now=None) -> tuple[dict | None, str]:
        """Archive the row awaiting a human check and point at the next row."""
        state, error = self.load()
        if error:
            raise QueueJournalError(error)
        if state is None:
            raise QueueJournalError("There is no unfinished queue progress to confirm.")
        active = state.get("active", "")
        if not active and state.get("pending"):
            active = state["pending"][0]
        if not active or active not in state["pending"]:
            raise QueueJournalError("There is no current queue row to skip.")
        pending = [key for key in state["pending"] if key != active]
        done = list(state["done"])
        if active not in done:
            done.append(active)
        if not pending:
            self.clear()
            return None, active
        updated = deepcopy(state)
        updated.update(
            pending=pending,
            done=done,
            active="",
            active_status="",
            active_unresolved=False,
            reason="",
        )
        self.save(updated)
        return updated, active



__all__ = [
    "JOURNAL_VERSION",
    "QueueJournal",
    "QueueJournalError",
]
