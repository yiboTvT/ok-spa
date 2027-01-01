"""Recovery rules for daily gifts. No input, spending or ledger writes."""
from datetime import datetime, timedelta, timezone

from src.gift_rules import DAILY_LIMIT, DAILY_SHARED_LIMIT

GIFT = "builtin:gifts"


def gift_day(record, now):
    """Return -1 for a previous dispatch day, 0 for today, None if invalid."""
    try:
        sent = datetime.fromisoformat(record["dispatched_at"])
        created = datetime.fromisoformat(record["created_at"])
        if not (created <= sent <= datetime.fromtimestamp(now, timezone.utc)
                and int(record["created_ts"]) == int(created.timestamp())):
            return None
        # UTC+8 civil time minus the 04:00 reset.
        zone = timezone(timedelta(hours=8))
        reset = timedelta(hours=4)
        today = (datetime.fromtimestamp(now, zone) - reset).date()
        if (sent.astimezone(zone) - reset).date() < today:
            return -1
        if (created.astimezone(zone) - reset).date() == today:
            return 0
    except (ValueError, TypeError, KeyError, OverflowError, OSError):
        pass
    return None


def dispatched_gift(snapshot):
    if snapshot.corrupt or len(snapshot.pending) != 1:
        return None
    row, = snapshot.pending
    if (row.get("kind"), row.get("group"), row.get("phase"), row.get("task")) != (
            "partner_gift", "partner_gifts", "dispatched", "AutoDailyTask"):
        return None
    return row


def receipt_detail(row, now):
    if gift_day(row, now) != 0:
        return None
    info = row.get("detail")
    if not isinstance(info, dict) or info.get("task") != "AutoDailyTask":
        return None
    name = info.get("partner")
    if not isinstance(name, str) or not name.strip() or name.strip() != name:
        return None
    fields = ("count", "received_today", "remaining_after", "shared_after")
    if not all(type(info.get(k)) is int for k in fields):
        return None
    count, received, left, shared = (info[k] for k in fields)
    if (1 <= count <= DAILY_LIMIT and 0 <= received <= DAILY_LIMIT - count
            and received + count + left == DAILY_LIMIT
            and 0 <= shared <= DAILY_SHARED_LIMIT - received - count):
        return info
    return None


def recovery_queue(rows, state, config, snapshot):
    """Decide whether the gift row needs verification within a new pass."""
    if config.get("Read Only (No Claim)", True) is not False or snapshot.corrupt:
        return False
    if not any(r["key"] == GIFT and r["enabled"] for r in rows):
        return False
    if snapshot.blocked:
        return dispatched_gift(snapshot) is not None
    return bool(state and GIFT in state["pending"] and (
        state.get("gift_review") is True or
        (state["active"] == GIFT and state["active_status"] in
         ("blocked", "failed", "stopped", "return_unconfirmed"))))
