"""Pure decision rules for the partner gift routine.

This module owns no I/O, no UI state and no game access.  A caller reads the
observable facts (roster, rapport levels, owned cards, shop offers, ledger
markers), passes them here, and receives a deterministic plan.  Keeping the
rules side-effect free makes the daily selection, the purchase combination
search and the config migration testable without a game window.

Config fields are read either by their English task-config key (``FIELD_KEYS``)
or by their dataclass field name.  Any invalid value rejects the whole config
(``normalize_config`` returns ``None``) so a corrupted setting can never
authorize spending.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass
import re
from typing import Any

# ---------------------------------------------------------------------------
# Limits and config schema
# ---------------------------------------------------------------------------

DAILY_LIMIT = 3          # a partner accepts at most this many gifts per day
MAX_PEOPLE = 4
# The game allows 12 gifts per day across all partners.  Each partner still
# accepts at most three of them (``DAILY_LIMIT``); the shared allowance is the
# separate pool that limits the whole daily walk.
DAILY_SHARED_LIMIT = DAILY_LIMIT * MAX_PEOPLE
MAX_COINS = 9_999_999
MAX_LEVEL = 10

CONFIG_KEY_ENABLED = "Enable Partner Gifts"
CONFIG_KEY_PEOPLE = "Gift Recipients Per Day"
CONFIG_KEY_EACH = "Gifts Per Recipient"
CONFIG_KEY_ONLY = "Gift Only For"
CONFIG_KEY_SKIP = "Gift Skip"
CONFIG_KEY_LIKE_ONLY = "Only Liked Gifts"
CONFIG_KEY_BUY = "Buy Missing Gifts"
CONFIG_KEY_PREFERENCE = "Gift Purchase Preference"
CONFIG_KEY_RESERVE = "Gift Coin Reserve"
DAILY_COIN_CAP = 120_000
CONFIG_KEY_LIMIT = "Gift Coin Limit"
CONFIG_KEY_ORDER = "Gift Recipient Order"

# Short aliases for callers that prefer to reference the keys by field role.
ENABLED = CONFIG_KEY_ENABLED
PEOPLE = CONFIG_KEY_PEOPLE
EACH = CONFIG_KEY_EACH
ONLY = CONFIG_KEY_ONLY
SKIP = CONFIG_KEY_SKIP
LIKE_ONLY = CONFIG_KEY_LIKE_ONLY
BUY = CONFIG_KEY_BUY
PREFERENCE = CONFIG_KEY_PREFERENCE
RESERVE = CONFIG_KEY_RESERVE
LIMIT = CONFIG_KEY_LIMIT
ORDER = CONFIG_KEY_ORDER

# Canonical field name for every live task-config key (schema / UI order).
FIELD_KEYS: dict[str, str] = {
    "enabled": CONFIG_KEY_ENABLED,
    "people_per_day": CONFIG_KEY_PEOPLE,
    "items_per_person": CONFIG_KEY_EACH,
    "only": CONFIG_KEY_ONLY,
    "skip": CONFIG_KEY_SKIP,
    "like_only": CONFIG_KEY_LIKE_ONLY,
    "buy_missing": CONFIG_KEY_BUY,
    "preference": CONFIG_KEY_PREFERENCE,
    "coin_reserve": CONFIG_KEY_RESERVE,
    "coin_limit": CONFIG_KEY_LIMIT,
    "order": CONFIG_KEY_ORDER,
}

PREFER_AFFINITY = "affinity"   # affinity first: among equally full baskets spend more
PREFER_CHEAP = "cheap"         # cheaper first: among equally full baskets spend less
PREFERENCE_AFFINITY_FIRST = PREFER_AFFINITY
PREFERENCE_CHEAP_FIRST = PREFER_CHEAP

_PREFERENCE_ALIASES = {
    "affinity": PREFER_AFFINITY,
    "best": PREFER_AFFINITY,
    "like": PREFER_AFFINITY,
    "liked": PREFER_AFFINITY,
    "liked_first": PREFER_AFFINITY,
    "like_first": PREFER_AFFINITY,
    "affinity_first": PREFER_AFFINITY,
    "cheap": PREFER_CHEAP,
    "cheaper": PREFER_CHEAP,
    "cheapest": PREFER_CHEAP,
    "cheap_first": PREFER_CHEAP,
    "cheaper_first": PREFER_CHEAP,
}


class _InvalidConfig(ValueError):
    """Internal marker used to reject a whole config fail-closed."""


@dataclass(frozen=True)
class GiftConfig:
    """Normalized, validated gift settings.

    ``liked`` means a gift carries the heart mark the partner likes.  With
    ``like_only`` on (the default) only those gifts are sent; turning it off
    permits other usable gifts as a fallback, but they are still deferred until
    after the liked gifts and any purchase attempt have had their turn.

    ``order`` is a priority list of names for the daily walk: listed names come
    first in the given order, the remaining recipients keep roster order.
    """

    enabled: bool = False
    people_per_day: int = 1
    items_per_person: int = 3
    only: tuple[str, ...] = ()
    skip: tuple[str, ...] = ()
    like_only: bool = True
    buy_missing: bool = True
    preference: str = PREFER_AFFINITY
    coin_reserve: int = 0
    coin_limit: int = 0        # 0 means no per-run spending cap
    order: tuple[str, ...] = ()


def default_gift_config() -> dict[str, Any]:
    """Fresh task-config values for the gift fields (switch off by default)."""
    return {
        CONFIG_KEY_ENABLED: False,
        CONFIG_KEY_PEOPLE: 1,
        CONFIG_KEY_EACH: 3,
        CONFIG_KEY_ONLY: [],
        CONFIG_KEY_SKIP: [],
        CONFIG_KEY_LIKE_ONLY: True,
        CONFIG_KEY_BUY: True,
        CONFIG_KEY_PREFERENCE: PREFER_AFFINITY,
        CONFIG_KEY_RESERVE: 0,
        CONFIG_KEY_LIMIT: 0,
        CONFIG_KEY_ORDER: [],
    }


# Read-only reference tables for callers that build settings UI / help text.
# Use :func:`default_gift_config` when a mutable dict is needed.
DEFAULTS: dict[str, Any] = default_gift_config()
DESCRIPTIONS: dict[str, str] = {
    CONFIG_KEY_ENABLED: (
        "Send partner gifts automatically. Off by default; turning it on "
        "authorizes this routine to send and buy gifts."
    ),
    CONFIG_KEY_PEOPLE: (
        "How many partners may use a gift slot per day (1-4). Ignored when "
        "an explicit recipient list is set."
    ),
    CONFIG_KEY_EACH: (
        "How many gifts one partner may receive per day (1-3). Gifts already "
        "sent by hand today count."
    ),
    CONFIG_KEY_ONLY: (
        "Only send to these partners, in this order. Leave empty to follow "
        "the character list."
    ),
    CONFIG_KEY_SKIP: "Never send to these partners.",
    CONFIG_KEY_LIKE_ONLY: (
        "Only send heart-marked liked gifts. Turn off to let other owned "
        "gifts fill a gap."
    ),
    CONFIG_KEY_BUY: (
        "Buy liked gifts that are missing, only within the coin reserve and "
        "spending limit."
    ),
    CONFIG_KEY_PREFERENCE: (
        "Affinity buys and sends gold gifts only. Cheap buys and sends "
        "purple gifts only."
    ),
    CONFIG_KEY_RESERVE: "Always keep at least this many antique coins unspent.",
    CONFIG_KEY_LIMIT: "At most this many antique coins per run; 0 means unlimited.",
    CONFIG_KEY_ORDER: (
        "Partners listed here are handled first in this order; the rest "
        "keep character-list order."
    ),
}


def _raw_field(mapping: Mapping[str, Any], field: str) -> tuple[bool, Any]:
    """Read a field by its task-config key first, then by its field name."""
    key = FIELD_KEYS[field]
    if key in mapping:
        return True, mapping[key]
    if field in mapping:
        return True, mapping[field]
    return False, None


def _bool_field(mapping: Mapping[str, Any], field: str, default: bool) -> bool:
    present, value = _raw_field(mapping, field)
    if not present:
        return default
    if type(value) is not bool:
        raise _InvalidConfig(field)
    return value


def _int_field(mapping: Mapping[str, Any], field: str, default: int, low: int, high: int) -> int:
    present, value = _raw_field(mapping, field)
    if not present:
        return default
    if type(value) is not int or not low <= value <= high:
        raise _InvalidConfig(field)
    return value


def _names_field(
    mapping: Mapping[str, Any], field: str, default: tuple[str, ...]
) -> tuple[str, ...]:
    present, value = _raw_field(mapping, field)
    if not present:
        return default
    if not isinstance(value, (list, tuple)) or any(not isinstance(item, str) for item in value):
        raise _InvalidConfig(field)
    return tuple(item.strip() for item in value if item.strip())


def _preference_key(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError(f"unknown gift purchase preference: {value!r}")
    key = value.strip().lower().replace("-", "_").replace(" ", "_")
    canonical = _PREFERENCE_ALIASES.get(key)
    if canonical is None:
        raise ValueError(f"unknown gift purchase preference: {value!r}")
    return canonical


def normalize_config(config: Mapping[str, Any]) -> GiftConfig | None:
    """Validate and normalize a mapping; return ``None`` if anything is invalid."""
    if not isinstance(config, Mapping):
        return None
    try:
        enabled = _bool_field(config, "enabled", False)
        people = _int_field(config, "people_per_day", 1, 1, MAX_PEOPLE)
        each = _int_field(config, "items_per_person", DAILY_LIMIT, 1, DAILY_LIMIT)
        only = _names_field(config, "only", ())
        skip = _names_field(config, "skip", ())
        like_only = _bool_field(config, "like_only", True)
        buy = _bool_field(config, "buy_missing", True)
        present, raw_preference = _raw_field(config, "preference")
        preference = PREFER_AFFINITY if not present else _preference_key(raw_preference)
        reserve = _int_field(config, "coin_reserve", 0, 0, MAX_COINS)
        coin_limit = _int_field(config, "coin_limit", 0, 0, MAX_COINS)
        order = _names_field(config, "order", ())
    except (ValueError, TypeError):
        return None
    return GiftConfig(
        enabled=enabled,
        people_per_day=people,
        items_per_person=each,
        only=only,
        skip=skip,
        like_only=like_only,
        buy_missing=buy,
        preference=preference,
        coin_reserve=reserve,
        coin_limit=coin_limit,
        order=order,
    )


normalize_gift_config = normalize_config


# ---------------------------------------------------------------------------
# Character and gift names
# ---------------------------------------------------------------------------

# Selectable roster for settings.  Unknown new partners can still be served in
# roster order; they simply cannot be pre-picked in the settings list.
NAMES: tuple[str, ...] = (
    "汀思黎", "阿芙", "库拉蒂", "梭闪", "古科", "边沁", "劳伦", "厄什栗",
    "馨西亚二世", "考狄莱", "摩戈", "法索", "尔阁", "咯噔队长", "蓝舌", "格林",
    "雷可司", "菲斯", "红蔷薇",
)

_PLAIN = re.compile(r"[^\u4e00-\u9fffA-Za-z0-9]")


def plain(text: Any) -> str:
    """Keep only CJK characters, ASCII letters and digits.

    Punctuation, book-title marks, brackets and stray icons are read
    differently from frame to frame, so they never participate in matching.
    """
    if text is None:
        return ""
    return _PLAIN.sub("", str(text))


def alike(first: Any, second: Any) -> bool:
    """Whether two readings name the same thing.

    Long names tolerate one misread character: at least 70% of the characters
    must overlap.  Distinct gifts or partners share at most two characters, so
    they stay below that threshold.
    """
    a, b = plain(first), plain(second)
    if not a or not b:
        return False
    shared = sum((Counter(a) & Counter(b)).values())
    return shared >= 0.7 * max(len(a), len(b))


def who(text: Any, known: Iterable[str] = NAMES) -> str | None:
    """Resolve a roster reading to one known name, or keep the cleaned text.

    The icon beside a name sometimes bleeds into the OCR line.  An exact known
    name wins; failing that, exactly one fuzzy match wins.  Unknown characters
    keep their cleaned text so the routine still works for a growing roster.
    """
    cleaned = plain(text)
    if not cleaned:
        return None
    names = tuple(known)
    found = [name for name in names if name in cleaned]
    if not found:
        found = [name for name in names if alike(name, cleaned)]
    return found[0] if len(found) == 1 else cleaned


# ---------------------------------------------------------------------------
# Daily selection
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Recipient:
    """Observable state of one partner before the daily gift walk."""

    name: str
    level: int | None = 1            # None = no rapport progress visible
    received_today: int = 0          # manual gifts or earlier runs already received today
    liked_owned: bool = False        # backpack holds at least one liked (heart) gift
    other_owned: bool = False        # backpack holds at least one usable unliked gift
    has_affinity: bool = True        # False = partner has no rapport program at all


@dataclass(frozen=True)
class RecipientDecision:
    """What the walk decided for one candidate.

    ``action`` is one of:

    ``serve``
        Visit the partner and send ``want`` gifts.
    ``complete``
        The partner already received today's allowance (``already_done``);
        the visit is unnecessary, but the partner still uses one of the
        ``people_per_day`` slots, matching the game limit.
    ``skip``
        Not visited and the people quota is untouched.  Reasons:
        ``max_level``, ``no_progress``, ``no_affinity``, ``no_gift`` or
        ``missing`` (an ``only`` target that is not in the roster).
    ``stop``
        The shared daily gift allowance is exhausted (``shared_exhausted``).
    """

    name: str
    action: str
    reason: str = ""
    want: int = 0
    received_today: int = 0


@dataclass(frozen=True)
class DailySelection:
    """Ordered walk result for one run."""

    decisions: tuple[RecipientDecision, ...]
    shared_left: int
    served: int                 # people slots consumed: serve + complete

    @property
    def to_serve(self) -> tuple[RecipientDecision, ...]:
        return tuple(item for item in self.decisions if item.action == "serve")

    @property
    def to_visit(self) -> tuple[RecipientDecision, ...]:
        return tuple(item for item in self.decisions if item.action in ("serve", "complete"))

    @property
    def skipped(self) -> tuple[RecipientDecision, ...]:
        return tuple(item for item in self.decisions if item.action == "skip")

    @property
    def stop_reason(self) -> str:
        for item in self.decisions:
            if item.action == "stop":
                return item.reason
        return ""


def service_need(config: GiftConfig, recipient: Recipient) -> int:
    """How many more gifts a partner may receive today (before shared limit)."""
    already = max(0, min(DAILY_LIMIT, recipient.received_today))
    return max(0, min(config.items_per_person, DAILY_LIMIT) - already)


def visit_block_reason(
    recipient: Recipient,
    config: GiftConfig,
    *,
    buying: bool = True,
) -> str | None:
    """Why a partner cannot usefully be visited, or ``None`` when they can.

    ``buying`` tells whether a purchase attempt is still possible (enabled in
    the config and not short of coins).  A partner with no liked gift is still
    visited while buying can fill the gap; once buying stops, only an owned
    gift of an acceptable kind keeps the visit possible.
    """
    if recipient.level is None:
        return "no_progress"
    if recipient.level >= MAX_LEVEL:
        return "max_level"
    if not recipient.has_affinity:
        return "no_affinity"
    purchase_open = config.buy_missing and buying
    if config.like_only:
        acceptable = recipient.liked_owned or purchase_open
    else:
        acceptable = recipient.liked_owned or recipient.other_owned or purchase_open
    if not acceptable:
        return "no_gift"
    return None


def _candidate_names(recipients: Iterable[Recipient], config: GiftConfig) -> list[str | None]:
    """Ordered candidate names after only / skip / priority-order rules."""
    roster = list(recipients)
    known_keys = {who(item.name) for item in roster}
    if config.only:
        base = [who(name) for name in config.only]
    else:
        base = [who(item.name) for item in roster]

    skipped = {who(name) for name in config.skip}
    priority: list[str | None] = []
    seen: set[str | None] = set()
    for raw in config.order:
        name = who(raw)
        if name in base and name not in seen and name not in skipped:
            priority.append(name)
            seen.add(name)

    ordered: list[str | None] = list(priority)
    for name in base:
        if name is None or name in seen or name in skipped:
            continue
        ordered.append(name)
        seen.add(name)

    # An `only` target that is absent from the roster still gets a visible
    # "missing" decision instead of silently disappearing.
    for name in base:
        if name is not None and name not in ordered and name not in seen and name not in skipped:
            ordered.append(name)
            seen.add(name)
    return ordered


def select_recipients(
    recipients: Iterable[Recipient],
    config: GiftConfig,
    *,
    buying: bool = True,
    sent_today: int = 0,
) -> DailySelection:
    """Walk the roster and decide who gets how many gifts this run.

    ``sent_today`` is the number of gifts already given today, including
    manual gifts and earlier runs.  ``buying`` is false once the run is short
    of coins; from then on only owned gifts can be sent, while ``like_only`` is
    still honoured.
    """
    roster = list(recipients)
    by_name: dict[str | None, Recipient] = {}
    for item in roster:
        by_name.setdefault(who(item.name), item)

    shared_left = max(0, DAILY_SHARED_LIMIT - max(0, sent_today))
    served = 0
    decisions: list[RecipientDecision] = []
    for name in _candidate_names(roster, config):
        if name is None:
            continue
        target = by_name.get(name)
        if target is None:
            decisions.append(RecipientDecision(name, "skip", "missing"))
            continue
        received = max(0, min(DAILY_LIMIT, target.received_today))
        block = visit_block_reason(target, config, buying=buying)
        if block is not None:
            decisions.append(RecipientDecision(name, "skip", block, received_today=received))
            continue
        want = service_need(config, target)
        if want <= 0:
            decisions.append(
                RecipientDecision(name, "complete", "already_done", 0, received)
            )
            served += 1
        elif shared_left <= 0:
            decisions.append(
                RecipientDecision(name, "stop", "shared_exhausted", 0, received)
            )
            break
        else:
            actual = min(want, shared_left)
            reason = "partial" if actual < want else ""
            decisions.append(
                RecipientDecision(name, "serve", reason, actual, received)
            )
            shared_left -= actual
            served += 1
        if shared_left <= 0 or (not config.only and served >= config.people_per_day):
            break
    return DailySelection(tuple(decisions), shared_left, served)


# ---------------------------------------------------------------------------
# Gift choice and fallback
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GiftCard:
    """One usable gift card in the send panel, in the order shown on screen."""

    name: str
    liked: bool = False
    usable: bool = True
    owned: int = 1
    tier: str = ""       # informational quality label; choice uses card order


@dataclass(frozen=True)
class GiftPick:
    name: str
    count: int
    liked: bool


def choose_gifts(
    cards: Iterable[GiftCard],
    want: int,
    *,
    allow_unliked: bool = False,
) -> tuple[GiftPick, ...]:
    """Pick cards until ``want`` is reached or no card is usable.

    Liked cards are always tried first, in the order given.  Unliked cards are
    eligible only when ``allow_unliked`` is true ("send other gifts too") and
    then follow the liked cards, in the order given.  A card's owned count is
    consumed once; a card that cannot cover the remainder contributes only
    what it has.
    """
    left = max(0, want)
    picks: list[GiftPick] = []
    items = list(cards)
    ordered = [card for card in items if card.liked]
    if allow_unliked:
        ordered.extend(card for card in items if not card.liked)
    for card in ordered:
        if left <= 0:
            break
        if not card.usable or card.owned <= 0:
            continue
        count = min(card.owned, left)
        picks.append(GiftPick(card.name, count, card.liked))
        left -= count
    return tuple(picks)


def allow_unliked_gifts(config: GiftConfig, *, buying: bool = False) -> bool:
    """Whether unliked gifts may be picked in the current pass.

    With buying open (``buying`` true) the first pass stays liked-only even
    when ``like_only`` is off: owned liked gifts and the purchase top-up get
    the first chance to fill the count.  Call again with ``buying=False``
    after the purchase attempt to permit unliked owned gifts as the fallback.
    """
    return (not config.like_only) and not buying


# ---------------------------------------------------------------------------
# Coin budget and purchase planning
# ---------------------------------------------------------------------------


def budget(coins: int, reserve: int = 0, limit: int = 0, spent: int = 0) -> int:
    """Coins still spendable this run.

    ``reserve`` is the balance floor that must remain.  ``limit`` is the
    per-run cap; 0 means unlimited and ``spent`` is what this run already used.
    The result never goes below zero.
    """
    left = coins - reserve
    return max(0, left if limit == 0 else min(left, limit - spent))


@dataclass(frozen=True)
class Good:
    """One shop offer.  ``stock=None`` means the offer's stock is not reported."""

    name: str
    price: int
    stock: int | None = None


ShopGood = Good


@dataclass(frozen=True)
class PurchaseOrder:
    good: Good
    count: int


@dataclass(frozen=True)
class PurchasePlan:
    orders: tuple[PurchaseOrder, ...]
    need: int
    money: int
    total: int
    cost: int
    short: bool
    preference: str = PREFER_AFFINITY


def _non_negative_int(value: Any, name: str) -> int:
    if type(value) is not int:
        raise TypeError(f"{name} must be an int")
    return max(0, value)


def plan_purchase(
    liked: Iterable[str] | str,
    goods: Iterable[Good],
    need: int,
    money: int,
    preference: str = PREFER_AFFINITY,
) -> PurchasePlan:
    """Plan what to buy for one partner with ``money`` available.

    Only offers whose name matches a wanted liked gift are considered; offers
    with a non-positive price, zero/negative stock, or a name that does not
    match are skipped.  The plan:

    * never buys more than the exact missing count ``need``;
    * fills the count first, then uses ``preference`` to choose among equally
      full baskets: ``affinity`` spends more (the pricier gift adds more
      rapport), ``cheap`` spends less;
    * lists each kind at most once, in shop order;
    * reports ``short=True`` when the budget or stock cannot reach ``need``;
    * buys nothing and is not short when ``need`` is zero.

    Among equal-count, equal-cost baskets the lexicographically smaller count
    vector wins, which prefers later-listed shop offers deterministically.
    """
    canonical = _preference_key(preference)
    wanted_count = _non_negative_int(need, "need")
    available_money = _non_negative_int(money, "money")
    names = (liked,) if isinstance(liked, str) else tuple(liked)
    offers = list(goods)

    if wanted_count == 0:
        return PurchasePlan((), 0, available_money, 0, 0, False, canonical)

    options: list[tuple[Good, int, int]] = []
    for good in offers:
        price = good.price
        if price <= 0:
            continue
        if good.stock is not None and good.stock <= 0:
            continue
        if not any(alike(good.name, name) for name in names):
            continue
        cap = wanted_count if good.stock is None else min(wanted_count, good.stock)
        if cap > 0:
            options.append((good, price, cap))

    if not options or available_money <= 0:
        return PurchasePlan((), wanted_count, available_money, 0, 0, wanted_count > 0, canonical)

    # states[count][cost] = lexicographically smallest count tuple reaching that
    # exact (count, cost) from the options processed so far.  Processing from
    # the right lets the tuple stay in shop order.
    states: list[dict[int, tuple[int, ...]]] = [dict() for _ in range(wanted_count + 1)]
    states[0][0] = ()
    for index in range(len(options) - 1, -1, -1):
        price = options[index][1]
        cap = options[index][2]
        nxt: list[dict[int, tuple[int, ...]]] = [dict() for _ in range(wanted_count + 1)]
        for count, bucket in enumerate(states):
            for cost, suffix in bucket.items():
                candidate = (0,) + suffix
                previous = nxt[count].get(cost)
                if previous is None or candidate < previous:
                    nxt[count][cost] = candidate
                limit = min(cap, wanted_count - count)
                for amount in range(1, limit + 1):
                    new_cost = cost + amount * price
                    if new_cost > available_money:
                        break
                    candidate = (amount,) + suffix
                    previous = nxt[count + amount].get(new_cost)
                    if previous is None or candidate < previous:
                        nxt[count + amount][new_cost] = candidate
        states = nxt

    total, counts, cost = 0, (), 0
    for count in range(wanted_count, 0, -1):
        bucket = states[count]
        if not bucket:
            continue
        best_cost = max(bucket) if canonical == PREFER_AFFINITY else min(bucket)
        total, counts, cost = count, bucket[best_cost], best_cost
        break

    orders = tuple(
        PurchaseOrder(good=options[index][0], count=amount)
        for index, amount in enumerate(counts)
        if amount > 0
    )
    return PurchasePlan(
        orders=orders,
        need=wanted_count,
        money=available_money,
        total=total,
        cost=cost,
        short=total < wanted_count,
        preference=canonical,
    )


def purchase(
    liked: Iterable[str] | str,
    goods: Iterable[Good],
    need: int,
    money: int,
    preference: str = PREFER_AFFINITY,
) -> tuple[PurchaseOrder, ...]:
    """Shortcut returning only the purchase orders of :func:`plan_purchase`."""
    return plan_purchase(liked, goods, need, money, preference).orders


def purchase_budget(config: GiftConfig, coins: int, *, spent: int = 0) -> int:
    """Spendable coins for this run under the config's reserve and limit."""
    return budget(coins, config.coin_reserve, config.coin_limit, spent)


def plan_purchase_for(
    config: GiftConfig,
    liked: Iterable[str] | str,
    goods: Iterable[Good],
    need: int,
    coins: int,
    *,
    spent: int = 0,
) -> PurchasePlan:
    """Only the selected exchange tier is eligible, even with a short budget."""
    tier_price = 2000 if config.preference == PREFER_CHEAP else 10000
    return plan_purchase(
        liked,
        (good for good in goods if good.price == tier_price),
        need,
        purchase_budget(config, coins, spent=spent),
        config.preference,
    )


# ---------------------------------------------------------------------------
# Pending / failed purchase markers
# ---------------------------------------------------------------------------

MARKER_PENDING = "pending"       # maybe started, outcome unknown
MARKER_FAILED = "failed"         # verified not completed
MARKER_CONFIRMED = "confirmed"   # verified received
_MARKER_STATES = frozenset((MARKER_PENDING, MARKER_FAILED, MARKER_CONFIRMED))


@dataclass(frozen=True)
class PurchaseMarker:
    """One explicit observation about an attempted purchase.

    Markers are facts recorded by the caller, never authorization.  Only a
    ``confirmed`` marker contributes stock; the new routine still sends only
    through its own verified, ledger-backed actions.
    """

    gift: str
    state: str = MARKER_PENDING
    count: int = 1
    recipient: str = ""
    reference: str = ""
    note: str = ""

    def __post_init__(self) -> None:
        if self.state not in _MARKER_STATES:
            raise ValueError(f"unknown purchase marker state: {self.state!r}")
        if type(self.count) is not int or self.count < 1:
            raise ValueError("purchase marker count must be a positive int")
        if not plain(self.gift):
            raise ValueError("purchase marker needs a gift name")


def pending_marker(
    gift: str, count: int = 1, *, recipient: str = "", reference: str = "", note: str = ""
) -> PurchaseMarker:
    return PurchaseMarker(gift, MARKER_PENDING, count, recipient, reference, note)


def failed_marker(
    gift: str, count: int = 1, *, recipient: str = "", reference: str = "", note: str = ""
) -> PurchaseMarker:
    return PurchaseMarker(gift, MARKER_FAILED, count, recipient, reference, note)


def confirmed_marker(
    gift: str, count: int = 1, *, recipient: str = "", reference: str = "", note: str = ""
) -> PurchaseMarker:
    return PurchaseMarker(gift, MARKER_CONFIRMED, count, recipient, reference, note)


def _same_gift(marker: PurchaseMarker, gift: str) -> bool:
    return plain(marker.gift) == plain(gift)


def purchase_blocked(markers: Iterable[PurchaseMarker]) -> bool:
    """Whether any unresolved purchase marker blocks new automatic purchases.

    A pending marker means the previous attempt may have spent coins or
    delivered stock.  Until it is reconciled the whole purchase phase must
    stand down.  Failed and confirmed markers do not block; an unknown state
    from an externally built object also blocks, fail-closed.
    """
    for marker in markers:
        if getattr(marker, "state", None) not in (MARKER_FAILED, MARKER_CONFIRMED):
            return True
    return False


def marker_stock(markers: Iterable[PurchaseMarker], gift: str | None = None) -> int:
    """Verified stock already received according to confirmed markers."""
    total = 0
    for marker in markers:
        if getattr(marker, "state", None) != MARKER_CONFIRMED:
            continue
        if gift is not None and not _same_gift(marker, gift):
            continue
        total += marker.count
    return total


@dataclass(frozen=True)
class MarkerSummary:
    blocked: bool
    owned: int
    missing: int
    pending_count: int
    failed_count: int
    attention: tuple[PurchaseMarker, ...]


def summarize_purchase_markers(
    markers: Iterable[PurchaseMarker],
    *,
    gift: str | None = None,
    base_owned: int = 0,
    need: int = 0,
) -> MarkerSummary:
    """Combine markers with already-owned stock for one gift need.

    * ``pending`` blocks purchases and counts toward ``attention`` and
      ``pending_count``; it adds no stock and does not reduce ``missing``.
    * ``failed`` does not block a retry, adds no stock, does not reduce
      ``missing``, and stays in ``attention``/``failed_count``.
    * ``confirmed`` adds its count to ``owned`` and therefore reduces
      ``missing``.

    With ``gift`` given, stock/counts/attention cover that gift only; blocking
    always considers every marker because an unresolved purchase can affect
    the whole coin balance.  With ``gift=None`` all confirmed stock is summed.
    """
    items = tuple(markers)
    counts = [0, 0]
    owned = max(0, base_owned)
    attention: list[PurchaseMarker] = []
    for marker in items:
        state = getattr(marker, "state", None)
        relevant = gift is None or _same_gift(marker, gift)
        if state == MARKER_PENDING:
            if relevant:
                counts[0] += 1
                attention.append(marker)
        elif state == MARKER_FAILED:
            if relevant:
                counts[1] += 1
                attention.append(marker)
        elif state == MARKER_CONFIRMED:
            if relevant:
                owned += marker.count
        elif relevant:
            # Unknown state: surface it for review; purchase_blocked is true.
            attention.append(marker)
    goal = max(0, need)
    return MarkerSummary(
        blocked=purchase_blocked(items),
        owned=owned,
        missing=max(0, goal - owned),
        pending_count=counts[0],
        failed_count=counts[1],
        attention=tuple(attention),
    )


# ---------------------------------------------------------------------------
# Legacy gift-config migration
# ---------------------------------------------------------------------------

# Old tier-plan keys.  These literals mirror the retired task config so this
# module can recognize it without importing the old rule module.
LEGACY_PLAN_KEY = "Partner Gift Plan"
LEGACY_PROGRESS_KEY = "Partner Gift Progress"
LEGACY_SWITCH_KEY = "Send Partner Gifts"
QUALITY_TOKENS: tuple[str, ...] = ("blue", "purple", "gold")

GIFT_RULES_VERSION = 1
GIFT_RULES_VERSION_KEY = "Partner Gift Rules Version"
GIFT_BACKUP_KEY = "Partner Gift Legacy Backup"


@dataclass(frozen=True)
class LegacyGiftScan:
    detected: bool
    has_rows: bool
    has_progress: bool
    switch_on: bool
    row_count: int
    quality_tokens: tuple[str, ...]


def _legacy_rows(plan: Any) -> list[Any]:
    if isinstance(plan, Mapping):
        rows = plan.get("rows", [])
    elif isinstance(plan, (list, tuple)):
        rows = plan
    else:
        rows = []
    return list(rows) if isinstance(rows, (list, tuple)) else []


def scan_legacy_gift_config(config: Mapping[str, Any]) -> LegacyGiftScan:
    """Detect user-authored old purple/gold/blue rows or old progress.

    Fresh old defaults (an empty row list, the switch off) are not treated as
    legacy data.  Rows with an ``allow`` list, row/plan quality fields, old
    progress or a switched-on old plan are.
    """
    plan = config.get(LEGACY_PLAN_KEY)
    rows = _legacy_rows(plan)
    has_rows = bool(rows)
    quality: set[str] = set()

    def collect(value: Any) -> None:
        if isinstance(value, str):
            token = value.strip().lower()
            if token in QUALITY_TOKENS:
                quality.add(token)
        elif isinstance(value, (list, tuple)):
            for item in value:
                collect(item)

    for row in rows:
        if not isinstance(row, Mapping):
            continue
        collect(row.get("allow"))
        for field in ("quality", "qualities", "tier", "tiers"):
            collect(row.get(field))
    if isinstance(plan, Mapping):
        for field in ("quality", "qualities"):
            collect(plan.get(field))

    progress = config.get(LEGACY_PROGRESS_KEY)
    has_progress = bool(progress)
    switch_on = bool(config.get(LEGACY_SWITCH_KEY, False))
    ordered_tokens = tuple(token for token in QUALITY_TOKENS if token in quality)
    detected = has_rows or has_progress or switch_on or bool(ordered_tokens)
    return LegacyGiftScan(
        detected=detected,
        has_rows=has_rows,
        has_progress=has_progress,
        switch_on=switch_on,
        row_count=len(rows),
        quality_tokens=ordered_tokens,
    )


@dataclass(frozen=True)
class GiftConfigMigration:
    config: dict[str, Any]
    migrated: bool
    backup: dict[str, Any] | None
    scan: LegacyGiftScan
    enabled: bool
    version: int


def migrate_gift_config(config: Mapping[str, Any]) -> GiftConfigMigration:
    """Migrate old gift config without granting new spending authority.

    Behaviour:

    * The input mapping is never mutated; a deep-copied config is returned.
    * Old rows (including purple/gold/blue quality selections), progress and
      the old switch are archived once under ``GIFT_BACKUP_KEY`` with
      ``archived``/``read_only`` hints.  An existing backup is never
      overwritten, so the first archive survives later runs.
    * The active old plan/progress keys are removed and the old switch is set
      to false, so the retired routine cannot act on them.
    * New fields are filled from :func:`default_gift_config` when absent.  The
      new enabled switch is false unless a *new* enabled value was already
      explicitly true; the old switch never enables it.
    * A version marker makes repeated calls stable.

    Persisting the returned mapping and the backup is the caller's job; this
    function performs no file I/O.
    """
    if not isinstance(config, Mapping):
        raise TypeError("gift config must be a mapping")
    out: dict[str, Any] = deepcopy(dict(config))

    # Move field-name aliases onto the canonical task-config keys.
    for field, key in FIELD_KEYS.items():
        if field in out:
            alias_value = out.pop(field)
            if key not in out:
                out[key] = alias_value

    scan = scan_legacy_gift_config(out)
    existing_backup = out.get(GIFT_BACKUP_KEY)
    # Task configs always carry the hidden backup default as ``{}``.  An empty
    # placeholder is not an existing archive; otherwise the first migration
    # would leave legacy rows unarchived just because ok-script filled that
    # default before calling us.
    backup: dict[str, Any] | None = (
        deepcopy(existing_backup)
        if isinstance(existing_backup, Mapping) and existing_backup else None
    )
    migrated = False
    if scan.detected:
        if backup is None:
            backup = {
                "archived": True,
                "read_only": True,
                "format": "legacy_partner_gift_plan",
                "plan": deepcopy(out.get(LEGACY_PLAN_KEY)),
                "progress": deepcopy(out.get(LEGACY_PROGRESS_KEY)),
                "switch": deepcopy(out.get(LEGACY_SWITCH_KEY)),
                "quality_tokens": list(scan.quality_tokens),
            }
            out[GIFT_BACKUP_KEY] = backup
        migrated = True

    out.pop(LEGACY_PLAN_KEY, None)
    out.pop(LEGACY_PROGRESS_KEY, None)
    if LEGACY_SWITCH_KEY in out:
        out[LEGACY_SWITCH_KEY] = False

    explicit_enabled = (
        type(out.get(CONFIG_KEY_ENABLED)) is bool and out.get(CONFIG_KEY_ENABLED) is True
    )
    for key, value in default_gift_config().items():
        out.setdefault(key, value)
    if type(out.get(CONFIG_KEY_ENABLED)) is not bool or (scan.detected and not explicit_enabled):
        out[CONFIG_KEY_ENABLED] = explicit_enabled

    try:
        previous_version = int(out.get(GIFT_RULES_VERSION_KEY, 0))
    except (TypeError, ValueError):
        previous_version = 0
    version = max(previous_version, GIFT_RULES_VERSION)
    out[GIFT_RULES_VERSION_KEY] = version
    enabled = out[CONFIG_KEY_ENABLED] is True
    return GiftConfigMigration(
        config=out,
        migrated=migrated,
        backup=deepcopy(backup) if backup is not None else None,
        scan=scan,
        enabled=enabled,
        version=version,
    )


# ---------------------------------------------------------------------------
# Default daily order and one-time order migration
# ---------------------------------------------------------------------------

GIFT_STEP_ID = "gifts"
FOOTPRINT_STEP_IDS = ("roam", "footprint")

DAILY_ORDER_VERSION_KEY = "Daily Plan Version"
GIFT_ORDER_VERSION = 8
_RETIRED_GIFT_ORDER_STEPS = frozenset({"coffee_idle"})

# The retired default put the gift step after the footprint step.
LEGACY_DEFAULT_DAILY_ORDER: tuple[str, ...] = (
    "training", "estate", "roam", "pass", "plan", "activity", "mail", "gifts", "coffee_idle",
)
_LEGACY_FOOTPRINT_DEFAULT_ORDER: tuple[str, ...] = tuple(
    "footprint" if step == "roam" else step for step in LEGACY_DEFAULT_DAILY_ORDER
)
_LEGACY_DEFAULT_ORDERS = (LEGACY_DEFAULT_DAILY_ORDER, _LEGACY_FOOTPRINT_DEFAULT_ORDER)


def place_gifts_before_footprint(
    order: Iterable[str],
    *,
    gift: str = GIFT_STEP_ID,
    footprint: Iterable[str] = FOOTPRINT_STEP_IDS,
) -> tuple[str, ...]:
    """Move ``gift`` ahead of the first footprint step, adding it if absent."""
    steps = list(order)
    if gift not in steps:
        steps.append(gift)
    targets = set(footprint)
    indices = [index for index, step in enumerate(steps) if step in targets]
    if not indices:
        return tuple(steps)
    gift_index = steps.index(gift)
    target_index = indices[0]
    if gift_index > target_index:
        steps.pop(gift_index)
        steps.insert(target_index, gift)
    return tuple(steps)


# Fresh-install order: gift before roam/footprint; the retired idle-coffee
# cleanup step is no longer part of any daily order.
DAILY_DEFAULT_ORDER: tuple[str, ...] = tuple(
    step for step in place_gifts_before_footprint(LEGACY_DEFAULT_DAILY_ORDER)
    if step not in _RETIRED_GIFT_ORDER_STEPS
)
DEFAULT_DAILY_ORDER = DAILY_DEFAULT_ORDER


def new_install_daily_order() -> list[str]:
    """Fresh-install order for the daily steps."""
    return list(DAILY_DEFAULT_ORDER)


@dataclass(frozen=True)
class DailyOrderMigration:
    order: tuple[str, ...]
    version: int
    changed: bool
    migrated_legacy_default: bool


def migrate_daily_order(order: Iterable[str] | None, version: int = 0) -> DailyOrderMigration:
    """Move only the retired default order; keep every custom arrangement.

    * No saved order (new install / reset) yields the fresh default.
    * A saved order equal to the retired default (with ``roam`` or the
      ``footprint`` spelling) becomes the new default with gifts first.
    * Any other saved order is preserved exactly, including a custom order
      that happens to put gifts last.
    * Once the saved version reaches ``GIFT_ORDER_VERSION`` the migration is
      spent: even the legacy default-shaped order is kept, so a user who later
      moves gifts back to the end is not overruled on the next run.
    """
    try:
        known_version = int(version)
    except (TypeError, ValueError):
        known_version = 0
    if known_version >= GIFT_ORDER_VERSION:
        if order is None:
            # No saved order on an already-migrated install: the fresh
            # default is canonical and nothing needs rewriting.
            return DailyOrderMigration(DAILY_DEFAULT_ORDER, known_version, False, False)
        original = tuple(order)
        steps = tuple(
            step for step in original if step not in _RETIRED_GIFT_ORDER_STEPS
        )
        # Never lower a marker written by a newer version.
        return DailyOrderMigration(steps, known_version, steps != original, False)
    if order is None:
        return DailyOrderMigration(DAILY_DEFAULT_ORDER, GIFT_ORDER_VERSION, True, False)
    original = tuple(order)
    steps = tuple(step for step in original if step not in _RETIRED_GIFT_ORDER_STEPS)
    for legacy in _LEGACY_DEFAULT_ORDERS:
        if original == legacy:
            new_order = tuple(
                step for step in place_gifts_before_footprint(legacy)
                if step not in _RETIRED_GIFT_ORDER_STEPS
            )
            return DailyOrderMigration(
                new_order,
                GIFT_ORDER_VERSION,
                new_order != steps,
                True,
            )
    return DailyOrderMigration(steps, GIFT_ORDER_VERSION, steps != original, False)
