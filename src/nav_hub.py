"""Shared navigation hub: unified screen classification and safe recovery.

This module intentionally stays near the bottom of the dependency graph
(stdlib, ``cv2``, ``numpy``, ``src.frame_geometry``, ``src.keybindings``, lazy
``src.game_language`` OCR canonicalization, and lazy ``src.blocking_dialogs``
dialog parsing) so ``daily_navigation``, ``activity_nav``, ``hotel``,
``training_flow`` and task entry points can reuse a single safety/classification
layer without import cycles.

Compatibility & convergence rationale (AGENTS framework-first contract):
* ``src.daily_navigation.return_home`` only covers explicit caller-supplied
  action tables (e.g. Estate back-out chains) and cannot classify Omnipotent
  Affairs hub pages or perform cross-mode modal safety checks without circular
  imports; ``src.activity_nav`` is scoped to activity-specific entry flows.
* ``nav_hub`` reuses ``src.game_language`` for English/multilingual OCR
  canonicalization and ``src.blocking_dialogs.parse_blocking_dialog`` for
  blocking modal detection (e.g. ``mode_switch``), and enforces the same
  fail-closed contract as ``docs/recovery.md`` (never pressing Back on
  ``UNKNOWN`` frames).
* Convergence condition: once ``daily_navigation`` and ``activity_nav`` adopt
  ``nav_hub.classify_screen`` as their shared classifier, duplicate per-task
  modal/reward classifiers can be retired into this single module.

Safety invariants:
* Never click confirm on any exit, purchase, recharge, gacha, refill, redeem
  or spending modal.  Dangerous modals halt immediately with ``NavHubError``.
* Never press Back on ``UNKNOWN`` frames (aligned with ``docs/recovery.md``).
* Never send blind ``Esc`` presses during black/loading transition frames;
  pause the step timer and wait up to ``loading_timeout`` instead.
* Omnipotent Affairs (``城中动向 → 万能事务``) recognition combines the
  verified 2560x1440 / 1920x1080 top-left anchors with fuzzy OCR fallback for
  the four mode cards (including partial occlusion such as ``加啡工坊``).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import re
import time
from typing import Callable, Iterable
from unicodedata import normalize

import cv2
import numpy as np

from src import keybindings
from src.frame_geometry import (
    REF_HEIGHT,
    REF_WIDTH,
    FrameGeometryError,
    client_area,
    resize_reference,
)


class NavHubError(RuntimeError):
    """Raised when navigation or safe recovery cannot proceed."""


class ScreenKind(str, Enum):
    WORLD = "world"
    MAIN_MENU = "main_menu"
    CITY_TRENDS = "city_trends"
    OMNIPOTENT_HUB = "omnipotent_hub"
    ACTIVITY_MAP = "activity_map"
    TODO_PANEL = "todo_panel"
    LOADING = "loading"
    MODAL_CONFIRM = "modal_confirm"
    DIALOGUE = "dialogue"
    REWARD_OVERLAY = "reward_overlay"
    IN_ACTIVITY = "in_activity"
    UNKNOWN = "unknown"


# Verified live SilverPalace (2560x1440, 16:9) anchors as normalized (x1, y1, x2, y2).
# Expanded slightly from tight text boxes to tolerate DPI/font/crop variance.
OMNIPOTENT_ANCHORS: dict[str, tuple[float, float, float, float]] = {
    "breadcrumb_city": (0.04, 0.025, 0.125, 0.062),   # live: [0.057, 0.0375, 0.0383, 0.0187]
    "title_hub": (0.04, 0.05, 0.145, 0.098),          # live: [0.0555, 0.059, 0.0539, 0.0285]
    "card_coffee": (0.045, 0.675, 0.165, 0.785),      # live: [0.075, 0.7132, 0.0445, 0.025]
    "card_riding": (0.185, 0.675, 0.335, 0.785),      # live: [0.2125, 0.7132, 0.0816, 0.025]
    "card_vine": (0.355, 0.675, 0.485, 0.785),        # live: [0.3871, 0.7139, 0.048, 0.0236]
    "card_high_risk": (0.505, 0.675, 0.655, 0.785),   # live: [0.5336, 0.7132, 0.0703, 0.025]
}

# Exact and OCR-tolerant aliases per Omnipotent Affairs mode card.
# "加啡工坊" / "咖非工坊" cover partial left-edge occlusion (e.g. desktop pet) or stroke drop.
OMNIPOTENT_CARDS: dict[str, tuple[str, ...]] = {
    "coffee": ("咖啡工坊", "加啡工坊", "咖非工坊", "咖啡工坊", "咖啡坊"),
    "riding": ("皇家骑术竞技赛", "骑术竞技赛", "皇家骑术"),
    "vine": ("红藤秘弈", "红藤卡牌", "红腾秘弈"),
    "high_risk": ("侦破高危人员", "高危人员"),
}
# Keep deduplicated tuple order for public introspection.
OMNIPOTENT_CARDS = {
    key: tuple(dict.fromkeys(aliases)) for key, aliases in OMNIPOTENT_CARDS.items()
}

CARD_DISPLAY_NAMES: dict[str, str] = {
    "coffee": "咖啡工坊",
    "riding": "皇家骑术竞技赛",
    "vine": "红藤秘弈",
    "high_risk": "侦破高危人员",
}

# Canonical clickable art areas on the 1920x1080 Omnipotent Affairs hub.
# The card text sits around y=770..797; clicking slightly above hits the card body.
_CARD_CLICK_OFFSET_Y = -200

# Strong modal phrases that halt immediately even without a companion Cancel/Confirm button.
_STRONG_DANGEROUS_KEYWORDS: tuple[str, ...] = (
    # Exit / abort / abandon
    "退出游戏",
    "退出登录",
    "确定退出",
    "是否退出",
    "确认退出",
    "终止并结算",
    "放弃本次",
    "放弃奖励",
    "是否放弃",
    "结束经营",
    "返回登录",
    # Purchase / recharge / spending / gacha confirmations
    "确认付款",
    "立即付款",
    "确认支付",
    "立即支付",
    "立即购买",
    "确认购买",
    "购买确认",
    "是否购买",
    "购买铁币",
    "充值",
    "确认充值",
    "前往充值",
    "立即充值",
    "首充",
    "确认续费",
    "自动续费",
    "确认续订",
    "自动续订",
    "立即抽卡",
    "抽卡确认",
    "立即招募",
    "招募确认",
    # Refill / insufficient resources
    "空闲行程补充",
    "补充体力",
    "补充精力",
    "补充行程",
    "是否补充",
    "体力不足",
    "精力不足",
    "行程不足",
    "铁币不足",
    "余额不足",
    # Redemption / spending confirmations
    "确认兑换",
    "兑换确认",
    "是否兑换",
    "输入兑换码",
    "确认消耗",
    "消耗确认",
    "是否消耗",
)

# Generic risk words requiring modal context (confirm/cancel buttons or price marker)
# and excluded from the left-side quest tracker and standalone HUD gacha banners.
_DANGEROUS_KEYWORDS: tuple[str, ...] = (
    "购买",
    "支付",
    "付费",
    "续订",
    "续费",
    "抽卡",
    "招募",
    "退出",
    "放弃",
    "终止",
    "补充",
    "兑换",
    "消耗",
)

# Modal/confirm markers that distinguish an actual prompt from passive HUD text.
_MODAL_BUTTON_MARKERS: tuple[str, ...] = ("确认", "确定", "取消", "是否")
_PRICE_CONTEXT_RE = re.compile(r"[¥￥$]\s*\d|\d+(?:\.\d{1,2})?\s*元")
_HUD_BANNER_RE = re.compile(
    r"^(?:UP|限定|常驻|常规|定向|角色|武器|新手|活动)(?:招募|抽卡)$",
    re.IGNORECASE,
)
_PASSIVE_COST_RE = re.compile(r"^消耗[:：]\s*\d+$")

_SAFE_REWARD_TITLES: tuple[str, ...] = ("已获得", "获得奖励", "领取成功")
_SAFE_REWARD_DISMISS: tuple[str, ...] = ("点击空白处", "点击任意", "空白处关闭", "点击关闭", "轻触关闭")
_REWARD_UNSAFE_MARKERS: tuple[str, ...] = ("确认", "确定", "取消", "前往", "购买", "兑换")

_MAP_LOCATIONS: dict[str, tuple[str, ...]] = {
    "coffee": ("咖啡工坊", "莫戈街", "临河区", "爵区"),
    "vine": ("红藤秘弈", "红藤卡牌"),
    "riding": ("皇家骑术", "白日大道", "教堂北区"),
    "high_risk": ("高危人员", "侦破高危"),
}

_UID_RE = re.compile(r"(?i)UID\s*[:：]?\s*\d+")
_SPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class ScreenState:
    kind: ScreenKind
    confidence: float = 0.0
    label: str = ""
    point: tuple[int, int] | None = None
    reason: str = ""
    cards: dict[str, tuple[int, int]] = field(default_factory=dict)


@dataclass(frozen=True)
class _OcrItem:
    text: str
    cx: float
    cy: float
    has_point: bool


def _clean_text(value: object) -> str:
    text = normalize("NFKC", str(value or ""))
    return _SPACE_RE.sub("", text).strip()


def _redact_uid(text: str) -> str:
    return _UID_RE.sub("UID:****", str(text))


def _coerce_ocr_items(ocr_lines: Iterable[object] | None) -> list[_OcrItem]:
    """Accept str, (text, cx, cy), dict{t/text,cx,cy,x,y}, or ok-script Box."""
    items: list[_OcrItem] = []
    if ocr_lines is None:
        return items
    for entry in ocr_lines:
        if entry is None:
            continue
        if isinstance(entry, _OcrItem):
            items.append(entry)
            continue
        if isinstance(entry, str):
            text = _clean_text(entry)
            if text:
                items.append(_OcrItem(text, 0.0, 0.0, False))
            continue
        if isinstance(entry, dict):
            raw = entry.get("t", entry.get("text", entry.get("name", "")))
            text = _clean_text(raw)
            if not text:
                continue
            if "cx" in entry and "cy" in entry:
                items.append(_OcrItem(text, float(entry["cx"]), float(entry["cy"]), True))
            elif "x" in entry and "y" in entry:
                w = float(entry.get("width", entry.get("w", 0)) or 0)
                h = float(entry.get("height", entry.get("h", 0)) or 0)
                items.append(_OcrItem(text, float(entry["x"]) + w / 2.0, float(entry["y"]) + h / 2.0, True))
            else:
                items.append(_OcrItem(text, 0.0, 0.0, False))
            continue
        if isinstance(entry, (tuple, list)) and len(entry) >= 3:
            text = _clean_text(entry[0])
            if text:
                try:
                    items.append(_OcrItem(text, float(entry[1]), float(entry[2]), True))
                except (TypeError, ValueError):
                    items.append(_OcrItem(text, 0.0, 0.0, False))
            continue
        if hasattr(entry, "name") or hasattr(entry, "text"):
            raw = getattr(entry, "name", None)
            if raw is None:
                raw = getattr(entry, "text", "")
            text = _clean_text(raw)
            if not text:
                continue
            if hasattr(entry, "x") and hasattr(entry, "y"):
                x = float(getattr(entry, "x", 0) or 0)
                y = float(getattr(entry, "y", 0) or 0)
                w = float(getattr(entry, "width", 0) or 0)
                h = float(getattr(entry, "height", 0) or 0)
                items.append(_OcrItem(text, x + w / 2.0, y + h / 2.0, True))
            else:
                items.append(_OcrItem(text, 0.0, 0.0, False))
    return items


def _scale_items_to_ref(items: list[_OcrItem], width: int, height: int) -> list[_OcrItem]:
    if width <= 0 or height <= 0 or (width == REF_WIDTH and height == REF_HEIGHT):
        return items
    sx = REF_WIDTH / float(width)
    sy = REF_HEIGHT / float(height)
    return [
        _OcrItem(it.text, it.cx * sx, it.cy * sy, it.has_point) if it.has_point else it
        for it in items
    ]


def _in_anchor(item: _OcrItem, anchor_key: str, width: int = REF_WIDTH, height: int = REF_HEIGHT) -> bool:
    if not item.has_point:
        return False
    x1, y1, x2, y2 = OMNIPOTENT_ANCHORS[anchor_key]
    nx = item.cx / float(width)
    ny = item.cy / float(height)
    return x1 <= nx <= x2 and y1 <= ny <= y2


def _edit_distance_le_one(a: str, b: str) -> bool:
    """True when strings ``a`` and ``b`` are equal or differ by at most 1 char."""
    if a == b:
        return True
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        return sum(ca != cb for ca, cb in zip(a, b)) <= 1
    if la > lb:
        a, b = b, a
    # len(a) + 1 == len(b)
    i = j = diffs = 0
    while i < len(a) and j < len(b):
        if a[i] == b[j]:
            i += 1
            j += 1
        else:
            diffs += 1
            if diffs > 1:
                return False
            j += 1
    return True


def _match_card_key(text: str, *, allow_fuzzy: bool = False) -> str | None:
    if not text:
        return None
    for key, aliases in OMNIPOTENT_CARDS.items():
        if any(alias in text for alias in aliases):
            return key
    if allow_fuzzy:
        for key, canonical in CARD_DISPLAY_NAMES.items():
            # Allow 1-character OCR corruption or missing leading char inside the card ROI.
            if len(text) >= max(3, len(canonical) - 1) and (
                _edit_distance_le_one(text, canonical)
                or (len(text) >= 3 and text in canonical)
            ):
                return key
    return None


def find_omnipotent_cards(
    ocr_lines: Iterable[object] | None,
    width: int = REF_WIDTH,
    height: int = REF_HEIGHT,
) -> dict[str, tuple[int, int]]:
    """Return ``{card_key: (cx, cy)}`` for recognized Omnipotent Affairs cards.

    Coordinates are scaled to the 1920x1080 reference frame.  Fuzzy matching
    (1-char OCR drift or missing occluded edge character) is restricted to each
    card's verified normalized ROI so unrelated UI words cannot false-match.
    """
    items = _scale_items_to_ref(_coerce_ocr_items(ocr_lines), width, height)
    found: dict[str, tuple[int, int]] = {}
    for item in items:
        if not item.has_point:
            continue
        # Pass 1: known card ROI allows fuzzy match (e.g. "加啡工坊" / "啡工坊").
        matched_roi = None
        for key in CARD_DISPLAY_NAMES:
            if _in_anchor(item, f"card_{key}", REF_WIDTH, REF_HEIGHT):
                matched_roi = key
                break
        if matched_roi is not None:
            card = _match_card_key(item.text, allow_fuzzy=True)
            if card == matched_roi and card not in found:
                found[card] = (round(item.cx), round(item.cy))
                continue
        # Pass 2: exact alias match anywhere on the bottom card strip (y in 0.64..0.85).
        ny = item.cy / float(REF_HEIGHT)
        if 0.64 <= ny <= 0.85:
            card = _match_card_key(item.text, allow_fuzzy=False)
            if card is not None and card not in found:
                found[card] = (round(item.cx), round(item.cy))
    return found


def is_loading_frame(frame: np.ndarray | None) -> bool:
    """True for missing/black fade frames or ultra-uniform loading screens."""
    if frame is None:
        return True
    shape = getattr(frame, "shape", None)
    if shape is None or len(shape) < 2 or frame.size == 0:
        return True
    bgr = frame[:, :, :3] if frame.ndim == 3 else frame
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    mean = float(np.mean(gray))
    std = float(np.std(gray))
    if mean < 18.0 and std < 12.0:
        return True
    if std < 4.5:
        return True
    return False


def _infer_frame_width(items: list[_OcrItem], width: int | None) -> float:
    if width is not None and width > 0:
        return float(width)
    max_cx = max((it.cx for it in items if it.has_point), default=0.0)
    if max_cx > REF_WIDTH:
        return 2560.0
    if max_cx > 1280.0:
        return float(REF_WIDTH)
    return 1280.0


def is_dangerous_modal(
    ocr_lines: Iterable[object] | None,
    *,
    width: int | None = None,
) -> str | None:
    """Return the matched risk keyword when OCR shows a dangerous modal, else None.

    Safety tiers:
    1. Strong modal phrases (e.g. ``确认购买``, ``放弃奖励``, ``退出游戏``)
       halt immediately regardless of position or companion buttons.
    2. Generic keywords (e.g. ``购买``, ``消耗``, ``招募``) require modal
       context (``确认``/``确定``/``取消``/``是否`` or a price token such as
       ``¥30.00``) and ignore left-edge quest tracker items (``x < 0.25*W``)
       and standalone HUD gacha banners (e.g. ``UP 招募``).
    """
    items = _coerce_ocr_items(ocr_lines)
    if not items:
        return None
    non_uid = [item for item in items if "UID" not in item.text.upper()]
    if not non_uid:
        return None
    texts = [item.text for item in non_uid]
    joined = "".join(texts)

    for keyword in _STRONG_DANGEROUS_KEYWORDS:
        if any(keyword in text for text in texts) or keyword in joined:
            return keyword

    has_button_context = any(marker in joined for marker in _MODAL_BUTTON_MARKERS)
    has_price_context = bool(_PRICE_CONTEXT_RE.search(joined))
    if not (has_button_context or has_price_context):
        return None

    frame_w = _infer_frame_width(non_uid, width)
    left_bar_limit = 0.25 * frame_w
    eligible_texts: list[str] = []
    for item in non_uid:
        if item.has_point and item.cx < left_bar_limit:
            continue
        if _HUD_BANNER_RE.match(item.text):
            continue
        if not has_button_context and _PASSIVE_COST_RE.match(item.text):
            continue
        eligible_texts.append(item.text)
    if not eligible_texts:
        return None
    eligible_joined = "".join(eligible_texts)
    for keyword in _DANGEROUS_KEYWORDS:
        if any(keyword in text for text in eligible_texts) or keyword in eligible_joined:
            return keyword
    return None


def is_safe_reward_overlay(ocr_lines: Iterable[object] | None) -> bool:
    """True only for plain receipt overlays (e.g. ``已获得``) with no risk words."""
    items = _coerce_ocr_items(ocr_lines)
    if not items:
        return False
    if is_dangerous_modal(items) is not None:
        return False
    texts = [item.text for item in items]
    joined = "".join(texts)
    if any(marker in joined for marker in _REWARD_UNSAFE_MARKERS):
        return False
    has_title = any(title in joined for title in _SAFE_REWARD_TITLES)
    if not has_title:
        return False
    if any(hint in joined for hint in _SAFE_REWARD_DISMISS):
        return True
    # Standalone "已获得" with no confirm/cancel/go/buy controls is still safe to inspect.
    return len(joined) <= 24


def _normalize_frame(frame: np.ndarray | None) -> tuple[np.ndarray | None, int, int]:
    """Normalize a 16:9 frame to 1920x1080; leave non-16:9 frames untouched."""
    if frame is None or getattr(frame, "shape", None) is None or len(frame.shape) < 2:
        return None, 0, 0
    h, w = int(frame.shape[0]), int(frame.shape[1])
    try:
        cropped = client_area(frame)
        norm = resize_reference(cropped, interpolation=cv2.INTER_LINEAR)
        return norm, REF_WIDTH, REF_HEIGHT
    except FrameGeometryError:
        return frame, w, h


def _canonicalize_ocr_items(items: list[_OcrItem]) -> list[_OcrItem]:
    """Translate English OCR items to canonical Chinese via game_language."""
    if not items:
        return items
    try:
        from src import game_language
        translate = game_language.canonicalize_text
    except Exception:
        return items
    translated_items: list[_OcrItem] = []
    for item in items:
        translated = translate(item.text)
        if translated and translated != item.text:
            translated_items.append(_OcrItem(translated, item.cx, item.cy, item.has_point))
        else:
            translated_items.append(item)
    return translated_items


def _safe_ocr_call(ocr_fn: Callable | None, frame: np.ndarray) -> list[_OcrItem]:
    if ocr_fn is None or frame is None:
        return []
    raw = ocr_fn(frame)
    return _canonicalize_ocr_items(_coerce_ocr_items(raw))


def _find_text_point(
    items: list[_OcrItem],
    keywords: tuple[str, ...],
    box: tuple[float, float, float, float] | None = None,
    width: int = REF_WIDTH,
    height: int = REF_HEIGHT,
) -> tuple[int, int] | None:
    hits = []
    for item in items:
        if not item.has_point:
            continue
        if not any(kw in item.text for kw in keywords):
            continue
        if box is not None:
            nx, ny = item.cx / float(width), item.cy / float(height)
            if not (box[0] <= nx <= box[2] and box[1] <= ny <= box[3]):
                continue
        hits.append((round(item.cx), round(item.cy)))
    return hits[0] if len(hits) == 1 else None


def _default_ocr_fn(session) -> Callable | None:
    """Build a read-only OCR callable from a session or its attached task."""
    sess_ocr = getattr(session, "ocr", None)
    if callable(sess_ocr):
        return sess_ocr
    task = getattr(session, "task", None)
    task_ocr = getattr(task, "ocr", None)
    if callable(task_ocr):
        def _call(frame):
            try:
                return task_ocr(frame=frame, threshold=0.75) or ()
            except TypeError:
                try:
                    return task_ocr(frame=frame) or ()
                except TypeError:
                    return task_ocr(frame) or ()
        return _call
    return None


def _safe_hit_call(hit_fn, key, x1, y1, x2, y2, threshold=0.90):
    if hit_fn is None:
        return None
    try:
        return hit_fn(key, x1, y1, x2, y2, threshold=threshold)
    except TypeError:
        return hit_fn(key, x1, y1, x2, y2)


def _classify_with_templates(frame: np.ndarray, hit_fn) -> ScreenState | None:
    if hit_fn is None or frame is None or frame.shape[:2] != (REF_HEIGHT, REF_WIDTH):
        return None
    try:
        obtained = _safe_hit_call(hit_fn, "obtained", 874, 182, 1046, 284, 0.83)
        if not obtained:
            obtained = _safe_hit_call(hit_fn, "mail_got", 874, 182, 1046, 284, 0.83)
        close_hint = _safe_hit_call(hit_fn, "close_text", 814, 932, 1106, 1030, 0.81)
        if obtained and close_hint:
            return ScreenState(
                ScreenKind.REWARD_OVERLAY, confidence=0.9, label="已获得", point=close_hint,
            )

        # Activity maps (coffee / vine)
        if (_safe_hit_call(hit_fn, "coffee_nav_map", 1314, 10, 1625, 106, 0.86)
                and _safe_hit_call(hit_fn, "coffee_nav_pin", 43, 213, 264, 305, 0.86)):
            travel = _safe_hit_call(hit_fn, "coffee_nav_travel", 1370, 930, 1850, 1050, 0.86)
            return ScreenState(
                ScreenKind.ACTIVITY_MAP, confidence=0.9, label="coffee", point=travel,
            )
        if (_safe_hit_call(hit_fn, "vine_nav_map", 1320, 17, 1630, 110, 0.86)
                and _safe_hit_call(hit_fn, "vine_nav_pin", 44, 215, 262, 305, 0.86)):
            travel = _safe_hit_call(hit_fn, "vine_nav_travel", 1420, 936, 1818, 1031, 0.86)
            return ScreenState(
                ScreenKind.ACTIVITY_MAP, confidence=0.9, label="vine", point=travel,
            )

        # City Trends hub -> Omnipotent Affairs entry
        hub = (_safe_hit_call(hit_fn, "activity_hub", 850, 324, 1066, 491, 0.84)
               or _safe_hit_call(hit_fn, "activity_hover", 850, 324, 1066, 491, 0.86))
        if (hub
                and _safe_hit_call(hit_fn, "activity_income", 425, 491, 617, 687, 0.83)
                and _safe_hit_call(hit_fn, "activity_insights", 1256, 491, 1510, 687, 0.83)):
            return ScreenState(
                ScreenKind.CITY_TRENDS, confidence=0.9, label="万能事务", point=hub,
            )

        # Open-world HUD vs overlays / main menu
        has_roam = bool(_safe_hit_call(hit_fn, "roam", 290, 191, 497, 281, 0.86))
        has_todo = bool(_safe_hit_call(hit_fn, "todo_training", 26, 24, 222, 110, 0.86))
        if has_roam or has_todo:
            return ScreenState(ScreenKind.TODO_PANEL, confidence=0.9, label="待办事项")

        menu_anchor = _safe_hit_call(hit_fn, "menu_anchor", 250, 255, 475, 355, 0.84)
        menu_label = _safe_hit_call(hit_fn, "menu_label", 490, 568, 632, 644, 0.88)
        if menu_anchor and menu_label:
            city = _safe_hit_call(hit_fn, "activity_city", 370, 544, 534, 646, 0.84)
            return ScreenState(ScreenKind.MAIN_MENU, confidence=0.9, label="城中动向", point=city)

        hud_h = _safe_hit_call(hit_fn, "hud_h", 310, 25, 365, 88, 0.84)
        hud_tab = _safe_hit_call(hit_fn, "hud_tab", 1780, 1008, 1895, 1069, 0.84)
        hud_j = None if hud_tab else _safe_hit_call(hit_fn, "hud_j", 38, 134, 108, 220, 0.81)
        hud_esc = _safe_hit_call(hit_fn, "hud_esc", 1780, 77, 1895, 135, 0.81)
        hud_alt = None if hud_esc else _safe_hit_call(hit_fn, "hud_alt", 1780, 77, 1895, 135, 0.81)
        if hud_h and (hud_tab or hud_j) and (hud_esc or hud_alt) and not obtained and not close_hint:
            return ScreenState(ScreenKind.WORLD, confidence=0.9)
    except Exception:
        # Template ambiguity or missing patch falls through to OCR fallback cleanly.
        return None
    return None


def _classify_with_ocr(ocr_lines: Iterable[object], width: int, height: int) -> ScreenState:
    items = _scale_items_to_ref(_coerce_ocr_items(ocr_lines), width, height)
    if not items:
        return ScreenState(ScreenKind.UNKNOWN, reason="无有效 OCR 结果")

    # 1. Dangerous confirmation modals take absolute precedence over everything else.
    risk = is_dangerous_modal(items, width=REF_WIDTH)
    if risk is not None:
        return ScreenState(
            ScreenKind.MODAL_CONFIRM,
            confidence=0.95,
            label=risk,
            reason=f"检测到敏感确认框（{risk}）",
        )

    # 2. Plain reward receipt overlay.
    if is_safe_reward_overlay(items):
        point = _find_text_point(items, _SAFE_REWARD_DISMISS) or (960, 980)
        return ScreenState(ScreenKind.REWARD_OVERLAY, confidence=0.9, label="已获得", point=point)

    texts = [item.text for item in items]
    joined = "".join(texts)

    # 3. Omnipotent Affairs 4-card hub (城中动向 · 万能事务).
    has_breadcrumb = any(
        "城中动向" in it.text and _in_anchor(it, "breadcrumb_city", REF_WIDTH, REF_HEIGHT)
        for it in items
    )
    has_hub_title = any(
        "万能事务" in it.text and _in_anchor(it, "title_hub", REF_WIDTH, REF_HEIGHT)
        for it in items
    )
    cards = find_omnipotent_cards(items, REF_WIDTH, REF_HEIGHT)
    if (has_hub_title and (has_breadcrumb or len(cards) >= 1)) or len(cards) >= 2:
        return ScreenState(
            ScreenKind.OMNIPOTENT_HUB,
            confidence=0.92 if (has_hub_title and has_breadcrumb) else 0.85,
            label="万能事务",
            cards=cards,
        )

    # 4. City Trends sub-menu containing 万能事务.
    if ("城中动向" in joined or has_breadcrumb) and "万能事务" in joined:
        hub_pt = _find_text_point(items, ("万能事务",), (0.35, 0.25, 0.65, 0.55))
        return ScreenState(ScreenKind.CITY_TRENDS, confidence=0.85, label="万能事务", point=hub_pt)

    # 5. Main menu (Esc menu).
    if ("城中动向" in joined and ("待办事项" in joined or "背包" in joined or "MENU" in joined.upper())):
        city_pt = _find_text_point(items, ("城中动向",), (0.14, 0.45, 0.34, 0.66))
        return ScreenState(ScreenKind.MAIN_MENU, confidence=0.85, label="城中动向", point=city_pt)

    # 6. To-do / training panel (F2).
    if "待办事项" in joined or ("城中漫游" in joined and ("历练" in joined or "希尔伯特旅馆" in joined)):
        return ScreenState(ScreenKind.TODO_PANEL, confidence=0.85, label="待办事项")

    # 7. Activity quick-travel map.
    travel_pt = _find_text_point(items, ("快速移动",), (0.68, 0.84, 0.98, 0.99))
    if travel_pt is not None:
        matched_mode = ""
        for mode, keywords in _MAP_LOCATIONS.items():
            if any(kw in joined for kw in keywords):
                matched_mode = mode
                break
        return ScreenState(
            ScreenKind.ACTIVITY_MAP,
            confidence=0.85 if matched_mode else 0.72,
            label=matched_mode,
            point=travel_pt,
        )

    # 8. Story dialogue.
    if any(kw in joined for kw in ("跳过剧情", "点击继续", "自动播放")) and "待办事项" not in joined:
        return ScreenState(ScreenKind.DIALOGUE, confidence=0.75, label="剧情对话")

    # 9. World HUD OCR fallback (strictly excludes menus/panels).
    has_h = any(it.text == "H" and it.cx < 450 and it.cy < 180 for it in items if it.has_point)
    has_corner = any(
        it.text.lower() in ("esc", "alt") and it.cx > 1650 and it.cy < 200
        for it in items if it.has_point
    )
    if has_h and has_corner and not any(kw in joined for kw in ("万能事务", "待办事项", "城中漫游")):
        return ScreenState(ScreenKind.WORLD, confidence=0.78)

    return ScreenState(ScreenKind.UNKNOWN, reason="未匹配已知界面锚点")


def classify_screen(
    frame: np.ndarray | None,
    *,
    ocr_fn: Callable | None = None,
    hit_fn: Callable | None = None,
    is_in_activity: Callable[[np.ndarray], bool] | None = None,
    fallback_classifier: Callable[[np.ndarray], ScreenState | None] | None = None,
) -> ScreenState:
    """Classify one frame via template-first checks with OCR fallback.

    Higher-layer callers (e.g. ``daily_navigation`` / ``coffee.navigation``)
    may inject ``fallback_classifier`` without introducing reverse imports into
    this bottom-layer module.
    """
    if frame is None or is_loading_frame(frame):
        return ScreenState(ScreenKind.LOADING, confidence=1.0, reason="黑屏或加载过渡帧")

    norm, width, height = _normalize_frame(frame)
    if norm is None:
        return ScreenState(ScreenKind.LOADING, confidence=1.0, reason="无效画面帧")

    cached_items: list[_OcrItem] | None = None
    if ocr_fn is not None:
        # Always run dangerous-modal detection before trusting any positive
        # activity/template match so a confirmation dialog covering the HUD
        # cannot bypass the safety guard.
        try:
            raw_boxes = ocr_fn(norm) or ()
        except Exception as exc:
            # Fail closed: if OCR fails, never trust positive template or
            # activity matches because dangerous-modal checks did not run.
            return ScreenState(
                ScreenKind.UNKNOWN,
                reason=f"OCR 失败（{type(exc).__name__}），已拒绝正向分类",
            )
        try:
            from src.blocking_dialogs import MODE_SWITCH, parse_blocking_dialog

            prompt = parse_blocking_dialog(raw_boxes, width, height)
        except Exception:
            prompt = None
        if prompt is not None and prompt.kind == MODE_SWITCH:
            return ScreenState(
                ScreenKind.MODAL_CONFIRM,
                confidence=0.95,
                label="模式切换",
                reason="检测到阻塞确认框（模式切换）",
            )
        cached_items = _canonicalize_ocr_items(_coerce_ocr_items(raw_boxes))
        risk = is_dangerous_modal(cached_items, width=width)
        if risk is not None:
            return ScreenState(
                ScreenKind.MODAL_CONFIRM,
                confidence=0.95,
                label=risk,
                reason=f"检测到敏感确认框（{risk}）",
            )

    if is_in_activity is not None and bool(is_in_activity(norm)):
        return ScreenState(ScreenKind.IN_ACTIVITY, confidence=0.95, reason="已处于目标玩法界面")

    template_state = _classify_with_templates(norm, hit_fn)
    if template_state is not None:
        return template_state

    if ocr_fn is None:
        if fallback_classifier is not None:
            delegated = fallback_classifier(norm)
            if delegated is not None:
                return delegated
        return ScreenState(ScreenKind.UNKNOWN, reason="模板未命中且未提供 OCR")

    items = cached_items if cached_items is not None else _safe_ocr_call(ocr_fn, norm)
    state = _classify_with_ocr(items, width, height)
    if state.kind == ScreenKind.UNKNOWN and fallback_classifier is not None:
        delegated = fallback_classifier(norm)
        if delegated is not None:
            return delegated
    return state


def _press_back(session) -> None:
    session.press(keybindings.key_for("back"))


def _log(session, message: str) -> None:
    logger = getattr(session, "log", None)
    if callable(logger):
        try:
            logger(_redact_uid(message))
        except Exception:
            pass


def _read_session_frame(session):
    """Support both ``screen()`` (Coffee/Card/Hotel) and ``capture()`` (TaskRewardsSession)."""
    screen_fn = getattr(session, "screen", None)
    if callable(screen_fn):
        return screen_fn()
    capture_fn = getattr(session, "capture", None)
    if callable(capture_fn):
        return capture_fn()
    raise NavHubError("会话对象缺少 screen()/capture() 方法")


def _session_clock(session, clock):
    if clock is not None:
        return clock
    now_fn = getattr(session, "now", None)
    return now_fn if callable(now_fn) else time.monotonic


def _scale_click_point(
    point: tuple[int, int],
    click_ref_size: tuple[int, int],
) -> tuple[int, int]:
    cw, ch = click_ref_size
    if (cw, ch) == (REF_WIDTH, REF_HEIGHT):
        return point
    return (round(point[0] * cw / REF_WIDTH), round(point[1] * ch / REF_HEIGHT))


def _resolve_hit_fn(frame, hit_fn, hit_factory):
    if hit_factory is not None:
        try:
            return hit_factory(frame)
        except Exception:
            return None
    return hit_fn


def recover_to_world(
    session,
    *,
    is_in_activity: Callable[[np.ndarray], bool] | None = None,
    ocr_fn: Callable | None = None,
    hit_fn: Callable | None = None,
    hit_factory: Callable | None = None,
    fallback_classifier: Callable[[np.ndarray], ScreenState | None] | None = None,
    click_ref_size: tuple[int, int] = (REF_WIDTH, REF_HEIGHT),
    max_back_presses: int = 6,
    step_timeout: float = 30.0,
    loading_timeout: float = 60.0,
    poll_interval: float = 0.2,
    back_settle: float = 0.55,
    guard: Callable[[], None] | None = None,
    clock: Callable[[], float] | None = None,
) -> ScreenState:
    """Safely return from an unknown or nested UI back to WORLD or IN_ACTIVITY.

    Uses dual clocks: ``step_timeout`` tracks actionable recovery time and is
    paused on black/loading transition frames; ``loading_timeout`` bounds how
    long loading frames may continue without any readable screen.
    """
    guard = guard or getattr(session, "_ensure_running", lambda: None)
    clock = _session_clock(session, clock)
    if ocr_fn is None:
        ocr_fn = _default_ocr_fn(session)

    start = float(clock())
    last_tick = start
    step_deadline = start + float(step_timeout)
    loading_deadline = start + float(loading_timeout)
    back_presses = 0
    reward_clicks = 0
    unknown_streak = 0

    while True:
        guard()
        now = float(clock())
        elapsed = max(0.0, now - last_tick)
        last_tick = now

        frame = _read_session_frame(session)
        norm_frame, _w, _h = _normalize_frame(frame)
        active_hit = _resolve_hit_fn(norm_frame, hit_fn, hit_factory)
        state = classify_screen(
            frame,
            ocr_fn=ocr_fn,
            hit_fn=active_hit,
            is_in_activity=is_in_activity,
            fallback_classifier=fallback_classifier,
        )

        if state.kind in (ScreenKind.WORLD, ScreenKind.IN_ACTIVITY):
            return state

        if state.kind == ScreenKind.LOADING:
            step_deadline += elapsed
            if now >= loading_deadline:
                raise NavHubError(
                    f"加载过渡超时（{loading_timeout:g}s），未能回到主界面，已停止"
                )
            session.sleep(poll_interval)
            continue

        loading_deadline = now + float(loading_timeout)

        if state.kind == ScreenKind.MODAL_CONFIRM:
            raise NavHubError(
                f"检测到敏感确认框（{state.label or state.reason}），已停止且未发送确认或返回"
            )

        if state.kind == ScreenKind.REWARD_OVERLAY:
            unknown_streak = 0
            if reward_clicks >= 3:
                raise NavHubError("奖励浮层连续关闭 3 次仍未消失，已停止")
            tx, ty = _scale_click_point(state.point or (960, 980), click_ref_size)
            guard()
            session.click(tx, ty)
            reward_clicks += 1
            _log(session, f"安全关闭奖励浮层 ({reward_clicks}/3)")
            session.sleep(back_settle)
            continue

        if now >= step_deadline:
            raise NavHubError(
                f"返回主界面超时（{step_timeout:g}s，当前：{state.kind.value}），已停止"
            )

        if state.kind == ScreenKind.UNKNOWN:
            unknown_streak += 1
            if unknown_streak < 2:
                session.sleep(poll_interval)
                continue
            raise NavHubError(
                "无法识别当前界面（unknown），已停止且未发送返回"
            )
        unknown_streak = 0

        if back_presses >= max_back_presses:
            raise NavHubError(
                f"已连续返回 {max_back_presses} 次仍未回到主界面（当前：{state.kind.value}），已停止"
            )

        guard()
        _press_back(session)
        back_presses += 1
        _log(session, f"恢复主界面：按返回键（{back_presses}/{max_back_presses}，当前：{state.kind.value}）")
        session.sleep(back_settle)


def check_safe_before_back(
    frame: np.ndarray | None,
    ocr_fn: Callable | None = None,
) -> str | None:
    """Return risk keyword if ``frame`` shows a dangerous modal, else ``None``."""
    if frame is None or is_loading_frame(frame) or ocr_fn is None:
        return None
    norm, _w, _h = _normalize_frame(frame)
    if norm is None:
        return None
    return is_dangerous_modal(_safe_ocr_call(ocr_fn, norm))


def _card_click_point(state: ScreenState, card_key: str) -> tuple[int, int] | None:
    pt = state.cards.get(card_key)
    if pt is not None:
        return (pt[0], max(80, pt[1] + _CARD_CLICK_OFFSET_Y))
    # Never fabricate coordinates if the card text itself was not recognized.
    return None


def open_omnipotent_mode(
    card_key: str,
    session,
    *,
    guard: Callable[[], None] | None = None,
    clock: Callable[[], float] | None = None,
    ocr_fn: Callable | None = None,
    hit_fn: Callable | None = None,
    hit_factory: Callable | None = None,
    click_ref_size: tuple[int, int] = (REF_WIDTH, REF_HEIGHT),
    max_back_presses: int = 6,
    step_timeout: float = 30.0,
    loading_timeout: float = 60.0,
    poll_interval: float = 0.25,
) -> ScreenState:
    """Navigate ``WORLD -> MAIN_MENU -> CITY_TRENDS -> OMNIPOTENT_HUB -> card``.

    Supports all four live mode cards (``coffee``, ``riding``, ``vine``,
    ``high_risk``).  For modes without a dedicated gameplay driver (``riding``
    and ``high_risk``), stops on the confirmed opened page with a clear Chinese
    ``reason`` instead of fabricating further clicks.
    """
    if card_key not in OMNIPOTENT_CARDS:
        raise ValueError(f"unsupported omnipotent card_key: {card_key}")
    guard = guard or getattr(session, "_ensure_running", lambda: None)
    clock = _session_clock(session, clock)
    if ocr_fn is None:
        ocr_fn = _default_ocr_fn(session)

    start = float(clock())
    last_tick = start
    step_deadline = start + float(step_timeout)
    loading_deadline = start + float(loading_timeout)
    retries: dict[str, int] = {}
    reward_clicks = 0
    recovered = False

    while True:
        guard()
        now = float(clock())
        elapsed = max(0.0, now - last_tick)
        last_tick = now

        frame = _read_session_frame(session)
        norm_frame, _w, _h = _normalize_frame(frame)
        active_hit = _resolve_hit_fn(norm_frame, hit_fn, hit_factory)
        state = classify_screen(frame, ocr_fn=ocr_fn, hit_fn=active_hit)

        if state.kind == ScreenKind.LOADING:
            step_deadline += elapsed
            if now >= loading_deadline:
                raise NavHubError(f"加载超时（{loading_timeout:g}s），未能打开{CARD_DISPLAY_NAMES[card_key]}")
            session.sleep(poll_interval)
            continue
        loading_deadline = now + float(loading_timeout)

        if state.kind == ScreenKind.MODAL_CONFIRM:
            raise NavHubError(
                f"检测到敏感确认框（{state.label or state.reason}），已停止导航"
            )

        if state.kind == ScreenKind.ACTIVITY_MAP and (not state.label or state.label == card_key):
            note = (
                f"已打开{CARD_DISPLAY_NAMES[card_key]}地图界面"
                if card_key in ("coffee", "vine")
                else f"已打开{CARD_DISPLAY_NAMES[card_key]}入口（该模式暂未接入后续自动玩法，已安全停留在当前页面）"
            )
            return ScreenState(
                state.kind, confidence=state.confidence, label=card_key,
                point=state.point, reason=note,
            )

        if now >= step_deadline:
            raise NavHubError(
                f"打开{CARD_DISPLAY_NAMES[card_key]}超时（当前：{state.kind.value}），已停止"
            )

        if state.kind == ScreenKind.REWARD_OVERLAY:
            if reward_clicks >= 3:
                raise NavHubError("奖励浮层连续关闭 3 次仍未消失，已停止")
            guard()
            tx, ty = _scale_click_point(state.point or (960, 980), click_ref_size)
            session.click(tx, ty)
            reward_clicks += 1
            _log(session, f"安全关闭奖励浮层 ({reward_clicks}/3)")
            session.sleep(0.5)
            continue

        if state.kind == ScreenKind.WORLD:
            if retries.get("world", 0) >= 2:
                raise NavHubError("多次按返回键后未打开主菜单，已停止")
            guard()
            _press_back(session)
            retries["world"] = retries.get("world", 0) + 1
            _log(session, f"打开{CARD_DISPLAY_NAMES[card_key]}：打开主菜单")
            session.sleep(0.6)
            continue

        if state.kind == ScreenKind.MAIN_MENU:
            if state.point is None:
                raise NavHubError("主菜单中未唯一识别到「城中动向」，已停止")
            if retries.get("main_menu", 0) >= 2:
                raise NavHubError("点击「城中动向」后未切换界面，已停止")
            guard()
            session.click(*_scale_click_point(state.point, click_ref_size))
            retries["main_menu"] = retries.get("main_menu", 0) + 1
            _log(session, f"打开{CARD_DISPLAY_NAMES[card_key]}：进入城中动向")
            session.sleep(0.6)
            continue

        if state.kind == ScreenKind.CITY_TRENDS:
            if state.point is None:
                raise NavHubError("城中动向中未唯一识别到「万能事务」，已停止")
            if retries.get("city_trends", 0) >= 2:
                raise NavHubError("点击「万能事务」后未切换界面，已停止")
            guard()
            session.click(*_scale_click_point(state.point, click_ref_size))
            retries["city_trends"] = retries.get("city_trends", 0) + 1
            _log(session, f"打开{CARD_DISPLAY_NAMES[card_key]}：进入万能事务")
            session.sleep(0.6)
            continue

        if state.kind == ScreenKind.OMNIPOTENT_HUB:
            target = _card_click_point(state, card_key)
            if target is None:
                raise NavHubError(
                    f"万能事务界面未识别到「{CARD_DISPLAY_NAMES[card_key]}」卡片，已停止"
                )
            if retries.get("hub_card", 0) >= 2:
                if card_key in ("riding", "high_risk"):
                    return ScreenState(
                        ScreenKind.OMNIPOTENT_HUB,
                        confidence=state.confidence,
                        label=card_key,
                        point=target,
                        reason=f"点击「{CARD_DISPLAY_NAMES[card_key]}」后界面未确认跳转，已安全停机（未伪造后续坐标）",
                        cards=state.cards,
                    )
                raise NavHubError(
                    f"点击「{CARD_DISPLAY_NAMES[card_key]}」后未打开对应地图，已停止"
                )
            guard()
            session.click(*_scale_click_point(target, click_ref_size))
            retries["hub_card"] = retries.get("hub_card", 0) + 1
            _log(session, f"打开{CARD_DISPLAY_NAMES[card_key]}：点击模式卡片")
            session.sleep(0.8)
            continue

        # Unknown / nested screen: recover to WORLD once before retrying.
        if not recovered:
            recovered = True
            recover_to_world(
                session,
                ocr_fn=ocr_fn,
                hit_fn=hit_fn,
                hit_factory=hit_factory,
                click_ref_size=click_ref_size,
                max_back_presses=max_back_presses,
                step_timeout=step_timeout,
                loading_timeout=loading_timeout,
                guard=guard,
                clock=clock,
            )
            now_after_recover = float(clock())
            last_tick = now_after_recover
            step_deadline = now_after_recover + float(step_timeout)
            loading_deadline = now_after_recover + float(loading_timeout)
            retries.clear()
            continue

        raise NavHubError(
            f"无法确认当前页面（{state.kind.value}），已停止打开{CARD_DISPLAY_NAMES[card_key]}"
        )


__all__ = [
    "CARD_DISPLAY_NAMES",
    "NavHubError",
    "OMNIPOTENT_ANCHORS",
    "OMNIPOTENT_CARDS",
    "ScreenKind",
    "ScreenState",
    "check_safe_before_back",
    "classify_screen",
    "find_omnipotent_cards",
    "is_dangerous_modal",
    "is_loading_frame",
    "is_safe_reward_overlay",
    "open_omnipotent_mode",
    "recover_to_world",
]
