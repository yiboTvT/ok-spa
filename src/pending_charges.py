"""Durable, fail-closed ledger for charge operations awaiting verification.

A stamina-spending click can succeed while its receipt is lost (window focus
changed, OCR read failed, process killed).  Keeping that uncertainty in memory
would forget it on restart and let the next run spend stamina again.  This
module records the planned charge on disk *before* the click is sent and only
a verified receipt, explicit player review or daily gift rollover
removes it from the pending list.  Archived records are kept, and there is
deliberately no bulk clear operation.

The ledger is independent of ok-script's task config so a damaged task config
reset cannot unlock it.  ``src.config_guard.atomic_write_json`` provides the
same-folder temp file + replace used for crash-safe config writes.

Blocking is scoped: every record carries a ``group`` (the risk class of the
action, defaulting to ``kind``).  A pending record only blocks new charges of
the same group, so an unresolved reward claim does not stop unrelated
activities.  A damaged ledger (``corrupt``) still blocks every group.  Records
written by older versions carry no ``group`` and are treated as a legacy
wildcard that blocks all groups until reviewed.

Each write holds a per-path process lock and a short, non-blocking file
lock. Readers rely on atomic replacement. Other writers must use this same
protocol. No lock is held during OCR, pause, or input.
"""
from __future__ import annotations

import json
import os
import shutil
import threading
import time
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any, Callable

from src.config_guard import atomic_write_json

LEDGER_VERSION = 1
LEDGER_DIRNAME = "recovery"
LEDGER_FILENAME = "pending_charges.json"

_LOCKS: dict[str, threading.RLock] = {}
_LOCKS_GUARD = threading.Lock()


class PendingChargeError(RuntimeError):
    """The pending-charge ledger could not be updated safely."""


@dataclass(frozen=True)
class _StabilizerDispatch:
    """Only the attempt that staged the record can finish this dispatch."""
    before_press: Callable[[], None]
    settle: Callable[[], bool]


@dataclass(frozen=True)
class PendingSnapshot:
    """Read-only view of the ledger, including its fail-closed error state."""

    pending: tuple[dict, ...] = ()
    archives: tuple[dict, ...] = ()
    corrupt: bool = False
    error: str = ""
    backup: str = ""

    @property
    def blocked(self) -> bool:
        """True while anything is pending or the ledger is unreadable."""
        return self.corrupt or bool(self.pending)

    def blocking_for(self, group: str) -> tuple[dict, ...]:
        """Pending records that must block a new charge of ``group``."""
        if not isinstance(group, str) or not group.strip():
            raise ValueError("group must be a non-empty string")
        key = group.strip()
        return tuple(record for record in self.pending if record_blocks(record, key))

    def blocked_for(self, group: str) -> bool:
        """Fail-closed answer to "may ``group`` attempt a new charge now?"."""
        return self.corrupt or bool(self.blocking_for(group))

    def confirmed_count(self, kind: str | None = None, *, since: float | None = None) -> int:
        """Confirmed claims in the archive, the ledger's own receipt count.

        Only records settled as ``confirmed`` count; attempts withdrawn before
        sending and records the player archived without proof never do.  ``kind``
        narrows to one ledger kind, ``since`` keeps records settled at or after
        the given epoch second.  Read-only, so schedulers can diff two calls.
        """
        total = 0
        for record in self.archives:
            if not isinstance(record, dict) or record.get("resolution") != "confirmed":
                continue
            if kind is not None and record.get("kind") != kind:
                continue
            if since is not None:
                try:
                    archived = float(record.get("archived_ts"))
                except (TypeError, ValueError):
                    continue
                if archived < since:
                    continue
            total += 1
        return total


def record_blocks(record: dict, group: str) -> bool:
    """Whether one pending ``record`` blocks a charge in ``group``.

    Records without a ``group`` were written before scoped blocking existed;
    they keep blocking every group until the player reviews them.
    """
    recorded = record.get("group") if isinstance(record, dict) else None
    if not isinstance(recorded, str) or not recorded:
        return True
    return recorded == group


def _iso(now: float | None) -> tuple[str, float]:
    timestamp = time.time() if now is None else float(now)
    moment = datetime.fromtimestamp(timestamp, timezone.utc)
    return moment.isoformat(timespec="seconds"), timestamp


def _empty_state() -> dict:
    return {"version": LEDGER_VERSION, "next_id": 1, "pending": [], "archives": []}


def _preserve_corrupt(path: Path) -> str:
    """Keep one readable copy of a corrupt ledger without multiplying backups.

    Snapshots are taken whenever the settings panel refreshes, so a timestamped
    copy per read would fill the folder.  A fixed sibling keeps the original
    evidence once; the damaged original itself is never overwritten or reset.
    """
    backup = path.with_name(f"{path.stem}.corrupt{path.suffix}")
    try:
        if not backup.exists():
            shutil.copy2(path, backup)
        return str(backup)
    except OSError:
        return ""


def _valid_state(state: Any) -> bool:
    if not isinstance(state, dict):
        return False
    if state.get("version") != LEDGER_VERSION:
        return False
    pending = state.get("pending")
    archives = state.get("archives")
    next_id = state.get("next_id")
    if not isinstance(pending, list) or not isinstance(archives, list):
        return False
    if isinstance(next_id, bool) or not isinstance(next_id, int) or next_id < 1:
        return False
    records = pending + archives
    seen: set[str] = set()
    for record in records:
        if not isinstance(record, dict):
            return False
        record_id = record.get("id")
        if not isinstance(record_id, str) or not record_id or record_id in seen:
            return False
        seen.add(record_id)
        if not isinstance(record.get("kind"), str) or not record.get("kind"):
            return False
        if record.get("phase") not in ("prepared", "dispatched"):
            return False
        if "group" in record:
            group = record.get("group")
            if not isinstance(group, str) or not group.strip():
                return False
    if any("resolution" not in record for record in archives):
        return False
    return True


class PendingChargeLedger:
    """Crash-safe pending-charge records for one config folder.

    ``path=None`` keeps the ledger in memory only; unit tests use it to avoid
    touching the real config folder.  Production callers should use
    :func:`default_ledger`, which resolves the active ok-script config folder.
    """

    def __init__(self, path=None):
        self.path: Path | None = Path(path) if path is not None else None
        self._memory = _empty_state()
        self._staging = None
        if self.path is not None:
            key = str(self.path.resolve())
            with _LOCKS_GUARD:
                self._lock = _LOCKS.setdefault(key, threading.RLock())
        else:
            self._lock = threading.RLock()

    # -- reads ---------------------------------------------------------------
    def snapshot(self) -> PendingSnapshot:
        with self._lock:
            state, problem = self._load()
            if problem is not None:
                return problem
            return PendingSnapshot(
                pending=tuple(deepcopy(state["pending"])),
                archives=tuple(deepcopy(state["archives"])),
            )

    def pending_records(self) -> tuple[dict, ...]:
        return self.snapshot().pending

    def blocking_for(self, group: str) -> tuple[dict, ...]:
        """Pending records blocking ``group`` (see PendingSnapshot.blocking_for)."""
        return self.snapshot().blocking_for(group)

    def blocked_for(self, group: str) -> bool:
        """Whether ``group`` is blocked now (corrupt ledger blocks all groups)."""
        return self.snapshot().blocked_for(group)

    # -- writes --------------------------------------------------------------
    def begin(self, kind: str, *, task: str = "", detail: dict | None = None,
              expected: dict | None = None, now: float | None = None,
              group: str | None = None) -> dict:
        """Persist a record for a charge that is about to be attempted.

        Refuses while a record of the same risk ``group`` (default: ``kind``)
        is pending or the ledger is unreadable: a new charge must never start
        until the previous uncertainty in its group is cleared.  Unrelated
        groups stay usable.  Raises :class:`PendingChargeError` when the
        record is not safely on disk; callers must then not send the click.
        """
        if not isinstance(kind, str) or not kind.strip():
            raise ValueError("kind must be a non-empty string")
        risk_group = kind if group is None else group
        if not isinstance(risk_group, str) or not risk_group.strip():
            raise ValueError("group must be a non-empty string")
        risk_group = risk_group.strip()
        with self._writer():
            state, problem = self._load()
            if problem is not None:
                raise PendingChargeError(problem.error or "pending ledger is unreadable")
            blockers = [record for record in state["pending"]
                        if record_blocks(record, risk_group)]
            if blockers:
                raise PendingChargeError(
                    "an earlier charge is still awaiting manual review: "
                    + ", ".join(str(record["id"]) for record in blockers))
            created_at, created_ts = _iso(now)
            record = {
                "id": f"charge-{state['next_id']:04d}",
                "kind": kind.strip(),
                "group": risk_group,
                "task": str(task or ""),
                "created_at": created_at,
                "created_ts": created_ts,
                "phase": "prepared",
                "dispatched_at": None,
                "detail": deepcopy(detail) if isinstance(detail, dict) else {},
                "expected": deepcopy(expected) if isinstance(expected, dict) else {},
            }
            state["next_id"] += 1
            state["pending"].append(record)
            self._save(state)
            return deepcopy(record)

    def mark_dispatched(self, record_id: str, *, now: float | None = None) -> bool:
        """Persist that the click is about to be handed to the input backend.

        Callers must only send the click after this returns True; the
        ``dispatched`` phase is already on disk when True is returned.
        """
        with self._writer():
            state, problem = self._load(require_clean=True)
            record = self._find(state["pending"], record_id)
            if record is None:
                return False
            dispatched_at, _ = _iso(now)
            record["phase"] = "dispatched"
            record["dispatched_at"] = dispatched_at
            self._save(state)
            return True

    def _revision(self):
        if self.path is None:
            return self._memory
        st = self.path.stat()
        return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns

    def stage_stabilizer(self, prepare, recheck):
        """Check a new daily stabilizer twice, entirely inside the hover callback.

        A veto is explicit. A read/write exception, changed owner, changed
        ledger or unknown decision never authorizes either withdrawal or press.
        No existing id can be supplied. No lock spans a pause or frame read.
        """
        owner = os.getpid(), threading.current_thread(), self.path
        writes = []

        def persist(write):
            if self._staging is not None:
                raise PendingChargeError("Another stabilizer write is active")
            self._staging = writes
            try:
                return write()
            finally:
                self._staging = None

        def require_current(state=None):
            # Writers replace the file atomically. After the last input guard
            # compare its revision without another slow JSON read or callback.
            try:
                revision = self._revision()
            except OSError as exc:
                raise PendingChargeError("Stabilizer record unavailable") from exc
            if self.path is None and state is None:
                state = revision
            if (owner != (os.getpid(), threading.current_thread(), self.path)
                    or (state is not None and state != expected) or not writes
                    or (revision is not writes[-1] if self.path is None else revision != writes[-1])):
                raise PendingChargeError("Stabilizer record changed during verification")

        def verify():
            decision = recheck()
            with self._lock:
                if decision is False:
                    self._archive(rid, resolution="withdrawn_before_send", note="", now=None,
                                  guard=require_current)
                    return False
                if decision is not True:
                    raise PendingChargeError("Stabilizer confirmation unavailable")
                require_current(self._load(require_clean=True)[0])
                return True

        with self._lock:
            expected, _ = self._load(require_clean=True)
            if expected["pending"]:
                raise PendingChargeError("An earlier charge requires review")
            row = persist(prepare)
            rid = row["id"]
            if (len(writes) != 1 or row["kind"] != "training_stabilizer" or row["group"] != row["kind"]
                    or row["task"] != "AutoDailyTask" or row["phase"] != "prepared"
                    or row["dispatched_at"] is not None or rid != f"charge-{expected['next_id']:04d}"):
                raise PendingChargeError("Unexpected stabilizer record")
            expected["next_id"] += 1
            expected["pending"].append(deepcopy(row))
            require_current(self._load(require_clean=True)[0])

        if not verify():
            return None
        with self._lock:
            require_current(self._load(require_clean=True)[0])
            stamp, now = _iso(None)
            marked = persist(lambda: self.mark_dispatched(rid, now=now))
            if marked is False and len(writes) == 1:
                self._archive(rid, resolution="withdrawn_before_send", note="", now=None,
                              guard=require_current)
                raise PendingChargeError("未保存稳定剂发送记录。")
            if marked is not True or len(writes) != 2:
                raise PendingChargeError("未保存稳定剂发送记录。")
            expected["pending"][0].update(phase="dispatched", dispatched_at=stamp)
            require_current(self._load(require_clean=True)[0])
        if not verify():
            return None

        def settle():
            # Validate the original ledger and record inside the same writer
            # transaction as the archive. IDs can recur in a replaced ledger.
            return self._archive(rid, resolution="confirmed", note="", now=None,
                                 guard=require_current)

        return _StabilizerDispatch(require_current, settle)

    def settle(self, record_id: str, *, now: float | None = None) -> bool:
        """Archive a record whose receipt was verified; returns False if gone."""
        return self._archive(record_id, resolution="confirmed", note="", now=now)

    def withdraw(self, record_id: str, *, now: float | None = None) -> bool:
        """Archive a record that was prepared but provably never sent.

        Only a record that is still ``prepared`` (nothing marked as dispatched)
        may be withdrawn; the attempt does not count as sent.  Returns False
        when the record is not pending.  Raises :class:`PendingChargeError`
        when the record was already dispatched - that uncertainty needs a
        receipt or manual review, never a silent rollback.
        """
        return self._archive(record_id, resolution="withdrawn_before_send", note="", now=now)

    def confirm_gift_receipt(self, expected, partner, left, shared, *, now=None):
        """Recheck the exact pending snapshot and day under the ledger lock."""
        from src.gift_recovery import dispatched_gift, receipt_detail
        with self._lock:
            stamp = time.time() if now is None else now
            row = dispatched_gift(self.snapshot())
            if row is None or row != expected:
                return False
            info = receipt_detail(row, stamp)
            if not info or (partner, left, shared) != (
                    info["partner"], info["remaining_after"], info["shared_after"]):
                return False
            return self._archive(row["id"], resolution="confirmed",
                                 note="同日赠礼双帧核对个人及共享剩余次数", now=stamp)

    def archive_previous_gifts(self, *, now=None):
        """Only dispatched daily gifts expire. Never infer a successful receipt."""
        stamp = time.time() if now is None else now
        zone = timezone(timedelta(hours=8))
        current = datetime.fromtimestamp(stamp, zone)
        reset = current.replace(hour=4, minute=0, second=0, microsecond=0)
        if current < reset:
            reset -= timedelta(days=1)
        archived = []
        with self._lock:
            state, problem = self._load()
            if problem is not None:
                return ()
            for row in state["pending"]:
                if (row.get("kind"), row.get("group"), row.get("phase")) != (
                        "partner_gift", "partner_gifts", "dispatched"):
                    continue
                try:
                    sent = datetime.fromisoformat(row["dispatched_at"])
                    created = datetime.fromisoformat(row["created_at"])
                    if not (created <= sent < reset and
                            int(row["created_ts"]) == int(created.timestamp())):
                        continue
                except (KeyError, TypeError, ValueError, OverflowError, OSError):
                    continue
                if self._archive(row["id"], resolution="daily_reset_unverified",
                                 note="UTC+8 04:00 跨日，赠礼结果未确认", now=stamp):
                    archived.append(row["id"])
        return tuple(archived)

    def archive_manually(self, record_id: str, *, note: str = "",
                         now: float | None = None) -> bool:
        """Archive one pending record after the player checked the game."""
        return self._archive(record_id, resolution="archived_by_user",
                             note=str(note or "").strip()[:500], now=now)

    # -- internals -----------------------------------------------------------
    def _archive(self, record_id: str, *, resolution: str, note: str,
                 now: float | None, guard=None) -> bool:
        with self._writer():
            state, _problem = self._load(require_clean=True)
            if guard is not None:
                guard(state)
            record = self._find(state["pending"], record_id)
            if record is None:
                return False
            if (guard is None and resolution == "withdrawn_before_send"
                    and (record.get("phase") != "prepared" or record.get("dispatched_at"))):
                raise PendingChargeError(
                    f"charge {record_id} was already dispatched; manual review is required")
            archived_at, archived_ts = _iso(now)
            archived = deepcopy(record)
            archived["archived_at"] = archived_at
            archived["archived_ts"] = archived_ts
            archived["resolution"] = resolution
            archived["user_note"] = note
            if guard is not None and resolution == "withdrawn_before_send":
                archived["prepress_veto"] = True
            state["pending"] = [item for item in state["pending"]
                                if item.get("id") != record_id]
            state["archives"].append(archived)
            self._save(state)
            return True

    @staticmethod
    def _find(records: list[dict], record_id: str) -> dict | None:
        for record in records:
            if record.get("id") == record_id:
                return record
        return None

    @contextmanager
    def _writer(self):
        """Serialize only load/change/replace, never frame reads or key presses."""
        with self._lock:
            if self.path is None:
                yield
                return
            try:
                from PySide6.QtCore import QLockFile
                path = self.path.resolve()
                path.parent.mkdir(parents=True, exist_ok=True)
                guard = QLockFile(str(path) + ".lock")
                guard.setStaleLockTime(0)
                if not guard.tryLock(0):
                    raise PendingChargeError("Another process is updating the charge ledger")
            except (ImportError, OSError) as exc:
                raise PendingChargeError("Cannot lock the charge ledger") from exc
            try:
                yield
            finally:
                guard.unlock()

    def _lock_context(self):
        return self._lock

    def _load(self, *, require_clean: bool = False) -> tuple[dict, PendingSnapshot | None]:
        """Return ``(state, None)`` or ``(empty, corrupt_snapshot)``."""
        if self.path is None:
            state = deepcopy(self._memory)
            if not _valid_state(state):
                problem = PendingSnapshot(corrupt=True, error="待核记录状态无效")
                if require_clean:
                    raise PendingChargeError(problem.error)
                return _empty_state(), problem
            return state, None

        path = self.path
        try:
            if not path.exists():
                return _empty_state(), None
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            backup = _preserve_corrupt(path)
            problem = PendingSnapshot(
                corrupt=True,
                error=f"待核记录文件编码无效：{path}",
                backup=backup,
            )
            if require_clean:
                raise PendingChargeError(problem.error) from exc
            return _empty_state(), problem
        except OSError as exc:
            problem = PendingSnapshot(
                corrupt=True, error=f"待核记录文件无法读取：{path}（{type(exc).__name__}）")
            if require_clean:
                raise PendingChargeError(problem.error) from exc
            return _empty_state(), problem

        try:
            state = json.loads(text)
        except json.JSONDecodeError as exc:
            backup = _preserve_corrupt(path)
            problem = PendingSnapshot(
                corrupt=True,
                error=(f"待核记录文件损坏：{path}（{type(exc).__name__}）"),
                backup=backup,
            )
            if require_clean:
                raise PendingChargeError(problem.error) from exc
            return _empty_state(), problem

        if not _valid_state(state):
            backup = _preserve_corrupt(path)
            problem = PendingSnapshot(
                corrupt=True,
                error=f"待核记录文件格式不受支持或内容无效：{path}",
                backup=backup,
            )
            if require_clean:
                raise PendingChargeError(problem.error)
            return _empty_state(), problem
        return state, None

    def _save(self, state: dict) -> None:
        self._persist(state)
        if self._staging is not None:
            self._staging.append(self._revision())

    def _persist(self, state: dict) -> None:
        if self.path is None:
            self._memory = deepcopy(state)
            return
        try:
            atomic_write_json(self.path, state)
        except OSError as exc:
            raise PendingChargeError(
                f"无法写入待核记录 {self.path}（{type(exc).__name__}）；未发送领取点击"
            ) from exc


def default_ledger() -> PendingChargeLedger:
    """Ledger under the active ok-script config folder (not task config)."""
    folder = ""
    try:
        from ok import og

        app = getattr(og, "app", None)
        config = getattr(app, "config", None)
        if isinstance(config, dict):
            folder = str(config.get("config_folder") or "")
    except Exception:
        folder = ""
    if not folder:
        try:
            from ok.util.config import Config

            folder = str(getattr(Config, "config_folder", "") or "")
        except Exception:
            folder = ""
    folder = folder or "configs"
    return PendingChargeLedger(
        Path(folder) / LEDGER_DIRNAME / LEDGER_FILENAME)
