"""OCR reader for the City Estate ordinary-income panel (16:9, Simplified Chinese).

All search rectangles and click points are expressed on a 1920x1080 reference
client area. They still need a first run on this repository's real game capture
before the claim option is enabled. The reader never invents missing numbers.
"""
import inspect
import logging
import re
import threading
import time
from unicodedata import normalize

import cv2
from ok import Box

from src.estate import (ASSIST, CITY, EMPTY, ESTATE, HOME, INCOME, MENU, ONE_KEY,
                        REPORT, UNKNOWN, EstateReading, EstateView)
from src.frame_geometry import (
    FrameGeometryError,
    REF_HEIGHT,
    REF_WIDTH,
    client_area,
    geometry_of,
    resize_reference,
)
from src.runtime_clock import timing_paused
from src.task_control import task_is_disabled

DEFAULT_FRAME_TIMEOUT = 6.0
_FRAME_POLL_INTERVAL = 0.05


def _task_stopped(task):
    if task_is_disabled(task):
        return True
    exit_is_set = getattr(task, "exit_is_set", None)
    if callable(exit_is_set):
        try:
            return bool(exit_is_set())
        except Exception:
            return False
    return False


def _resolve_next_frame(task):
    next_frame = getattr(task, "next_frame", None)
    executor = getattr(task, "executor", None)
    exec_next = getattr(executor, "next_frame", None) if executor is not None else None
    if callable(next_frame):
        cls_fn = getattr(type(task), "next_frame", None)
        is_instance_override = "next_frame" in getattr(task, "__dict__", {})
        if (not is_instance_override
                and getattr(cls_fn, "__module__", "") == "ok.task.task"
                and callable(exec_next)):
            return exec_next
        return next_frame
    if callable(exec_next):
        return exec_next
    return None


def _accepts_time_out(fn):
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    param = params.get("time_out")
    return param is not None and param.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    )

INCOME_BUTTON = (317, 96, 428, 129)
CITY_BUTTON = (318, 552, 507, 623)
ESTATE_BUTTON = (414, 556, 631, 619)
ASSIST_PROMPT_REGION = (1520, 140, 1810, 200)
ASSIST_BUTTON_REGION = (1780, 125, 1900, 215)
# Distance of the circular button centre from the prompt's left edge, in
# prompt-box widths.  In the 58 reference frame the prompt spans 204 px and
# the button centre is about 269 px to the right of its left edge.
ASSIST_BUTTON_OFFSET = 1.32
REPORT_TITLE_REGION = (780, 170, 1130, 300)
ONE_KEY_REGION = (1080, 940, 1330, 1040)


def client(frame):
    """Return a 1920x1080 BGR image, or None for a non-16:9 client area."""
    try:
        image = client_area(frame, inset_sides=True)
    except FrameGeometryError:
        return None
    shrink = image.shape[1] > REF_WIDTH or image.shape[0] > REF_HEIGHT
    return resize_reference(
        image[:, :, :3],
        interpolation=cv2.INTER_AREA if shrink else cv2.INTER_CUBIC,
        always=True,
    )


_LOGGER = logging.getLogger(__name__)
_UID_REDACT_RE = re.compile(r"(?i)UID\s*[:：]?\s*\d+")
_UID_LABEL_RE = re.compile(r"(?i)^UID\s*[:：]?$")
_PURE_DIGITS_RE = re.compile(r"^\d{5,}$")
_WALLET_REGION = (1420, 25, 1740, 110)
_WALLET_PRIMARY_SLOTS = ((1460, 1587), (1612, 1735))
_WALLET_FALLBACK_SLOTS = ((1440, 1600), (1600, 1755))
_WALLET_PRIMARY_Y = (39, 82)
_WALLET_FALLBACK_Y = (34, 88)


def _format_wallet_diag(words):
    raw_list = list(words or ())
    uid_label_centers = []
    for box in raw_list:
        raw_text = str(getattr(box, "name", "") or "").strip()
        if _UID_LABEL_RE.match(raw_text) or (
            "uid" in raw_text.lower() and not _UID_REDACT_RE.search(raw_text)
        ):
            uid_label_centers.append(_center(box))

    cleaned = []
    prev_was_uid_label = False
    for box in raw_list:
        raw_text = str(getattr(box, "name", "") or "")
        cx, cy = _center(box)
        stripped = raw_text.strip()
        is_uid_label = bool(
            _UID_LABEL_RE.match(stripped)
            or ("uid" in stripped.lower() and not _UID_REDACT_RE.search(stripped))
        )
        if _UID_REDACT_RE.search(raw_text):
            text = _UID_REDACT_RE.sub("UID:****", raw_text)
        elif is_uid_label:
            text = "UID:****"
        elif _PURE_DIGITS_RE.match(stripped) and (
            prev_was_uid_label
            or any(
                abs(cy - uy) <= 28 and 0 <= (cx - ux) <= 240
                for ux, uy in uid_label_centers
            )
        ):
            text = "****"
        else:
            text = raw_text
        cleaned.append(f"{text}@({round(cx)},{round(cy)})")
        prev_was_uid_label = is_uid_label
    return cleaned


def _fill_balance(balance, words, slots, top, bottom):
    left_val, right_val = balance
    if left_val is None:
        left_val = numbers(words, slots[0][0], top, slots[0][1], bottom)
    if right_val is None:
        right_val = numbers(words, slots[1][0], top, slots[1][1], bottom)
    return (left_val, right_val)


def _unique(items):
    return items[0] if len(items) == 1 else None


def _center(box):
    return box.x + box.width / 2, box.y + box.height / 2


def numbers(words, left, top, right, bottom):
    values = [
        int(box.name.replace(",", "")) for box in words
        if left < _center(box)[0] < right and top < _center(box)[1] < bottom
        and re.fullmatch(r"\d{1,3}(?:,\d{3})+|\d{1,9}", box.name)
    ]
    return _unique(values)


def button_point(words, label, target):
    left, top, right, bottom = target
    points = [
        (round(_center(box)[0]), round(_center(box)[1]))
        for box in words
        if box.name == label and left < _center(box)[0] < right
        and top < _center(box)[1] < bottom
    ]
    return _unique(points)


def _canonical_label(text):
    return "".join(text.replace(",", "").replace("，", "").split())


def assist_prompt_button(words):
    """Centre of the circular button to the right of the unique assist prompt."""
    boxes = [box for box in words
             if _canonical_label(box.name) == _canonical_label(ASSIST)]
    box = _unique(boxes)
    if box is None:
        return None
    point = (round(box.x + box.width * ASSIST_BUTTON_OFFSET), round(_center(box)[1]))
    left, top, right, bottom = ASSIST_BUTTON_REGION
    if not (left < point[0] < right and top < point[1] < bottom):
        return None
    return point


def milestone_layout_unknown(words):
    """The milestone panel is mid-rearrange: neither its claim label nor its lower rows exist."""
    return not any(box.name == "可获得奖励" for box in words) and not any(box.y > 286 for box in words)


class EstateReader:
    """Scans one captured frame and returns an :class:`EstateReading`.

    ``task`` needs ``ocr(frame=..., threshold=...)`` and ``next_frame()``.
    """

    def __init__(self, task, threshold=0.75, frame_timeout=DEFAULT_FRAME_TIMEOUT):
        self.task = task
        self.threshold = float(threshold)
        self.frame_timeout = max(0.0, float(frame_timeout))
        self.last_geometry = None
        self.last_wallet_diag = ()
        self._capture_inflight = None

    def _scan(self, image, x, y, right, bottom, zoom=2, pad=False):
        part = image[y:bottom, x:right]
        dx, dy = (10, 5) if pad else (0, 0)
        if pad:
            part = cv2.copyMakeBorder(part, dy, dy, dx, dx, cv2.BORDER_REPLICATE)
        part = cv2.resize(part, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
        found = []
        for box in self.task.ocr(frame=part, threshold=self.threshold) or ():
            text = "".join(normalize("NFKC", box.name or "").split())
            found.append(Box(x - dx + box.x / zoom, y - dy + box.y / zoom,
                             box.width / zoom, box.height / zoom,
                             box.confidence, text))
        return found

    @staticmethod
    def _names(words):
        return {box.name for box in words}

    def _read_assist_report(self, image):
        if "协助报告" not in self._names(self._scan(image, *REPORT_TITLE_REGION)):
            return None
        buttons = self._scan(image, *ONE_KEY_REGION, zoom=1.4)
        return EstateReading(EstateView(REPORT),
                             {ONE_KEY: button_point(buttons, ONE_KEY, ONE_KEY_REGION)})

    def _capture_frame(self, timeout=None):
        """Fetch one frame with a pause-aware active timeout and stop guard."""
        task = self.task
        if _task_stopped(task):
            return None, "stopped"
        limit = self.frame_timeout if timeout is None else max(0.0, float(timeout))
        if limit <= 0.0:
            if _task_stopped(task):
                return None, "stopped"
            return None, "capture_timeout"

        def _wait_unpaused():
            while timing_paused(task):
                if _task_stopped(task):
                    return False
                time.sleep(_FRAME_POLL_INTERVAL)
            return not _task_stopped(task)

        def _wait_event(done_event, remaining_budget):
            last_tick = time.monotonic()
            while True:
                if _task_stopped(task):
                    self._capture_inflight = None
                    return "stopped", remaining_budget
                if timing_paused(task):
                    if not _wait_unpaused():
                        self._capture_inflight = None
                        return "stopped", remaining_budget
                    last_tick = time.monotonic()
                    continue
                if done_event.is_set():
                    return "ready", remaining_budget
                now = time.monotonic()
                remaining_budget -= max(0.0, now - last_tick)
                last_tick = now
                if remaining_budget <= 0.0:
                    return "capture_timeout", 0.0
                if done_event.wait(timeout=min(_FRAME_POLL_INTERVAL, remaining_budget)):
                    return "ready", remaining_budget

        # Wait out pause without consuming the active frame timeout budget so
        # focus loss or manual pause never turns into a terminal failure.
        if not _wait_unpaused():
            return None, "stopped"

        remaining = limit
        # Avoid spawning extra daemon threads if an earlier capture is still hung.
        inflight = self._capture_inflight
        if inflight is not None:
            status, remaining = _wait_event(inflight["done"], remaining)
            if status != "ready":
                return None, status
            self._capture_inflight = None
            if _task_stopped(task):
                return None, "stopped"

        if not _wait_unpaused():
            return None, "stopped"
        fetch = _resolve_next_frame(task)
        if fetch is None:
            return None, "capture"
        if remaining <= 0.0:
            return None, "capture_timeout"
        pass_timeout = _accepts_time_out(fetch)
        done = threading.Event()
        outcome = {}

        def _worker():
            try:
                if pass_timeout:
                    outcome["frame"] = fetch(time_out=remaining)
                else:
                    outcome["frame"] = fetch()
            except BaseException as exc:
                outcome["error"] = exc
            finally:
                done.set()

        thread = threading.Thread(target=_worker, name="estate-frame-capture", daemon=True)
        self._capture_inflight = {"done": done, "thread": thread}
        thread.start()

        status, remaining = _wait_event(done, remaining)
        if status != "ready":
            return None, status
        self._capture_inflight = None

        error = outcome.get("error")
        if error is not None:
            raise error
        frame = outcome.get("frame")
        if frame is None:
            return None, "capture"
        return frame, ""

    def read(self, frame=None, timeout=None):
        if frame is None:
            frame, reason = self._capture_frame(timeout=timeout)
            if frame is None:
                return EstateReading(EstateView(), reason=reason or "capture")
        image = client(frame)
        if image is None:
            return EstateReading(EstateView(), reason="aspect")
        self.last_geometry = geometry_of(image)
        try:
            return self._read_client(image, raw_frame=frame)
        except (cv2.error, IndexError, ValueError) as error:
            return EstateReading(EstateView(), reason=f"reader_error:{type(error).__name__}")

    def _scan_raw_wallet(self, raw_frame):
        """Crop wallet directly from a sub-1080p client frame to avoid 3.75x blur."""
        try:
            raw_client = client_area(raw_frame, inset_sides=True)
        except FrameGeometryError:
            return ()
        if raw_client.ndim != 3 or raw_client.shape[2] < 3:
            return ()
        rh, rw = raw_client.shape[:2]
        if rw <= 0 or rh <= 0 or rw >= REF_WIDTH:
            return ()
        sx, sy = rw / REF_WIDTH, rh / REF_HEIGHT
        x0 = max(0, int(round(_WALLET_REGION[0] * sx)))
        y0 = max(0, int(round(_WALLET_REGION[1] * sy)))
        x1 = min(rw, int(round(_WALLET_REGION[2] * sx)))
        y1 = min(rh, int(round(_WALLET_REGION[3] * sy)))
        if x1 <= x0 or y1 <= y0:
            return ()
        part = raw_client[y0:y1, x0:x1, :3]
        dx, dy = 10, 5
        zoom = 2.0
        bordered = cv2.copyMakeBorder(part, dy, dy, dx, dx, cv2.BORDER_REPLICATE)
        scaled = cv2.resize(bordered, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
        found = []
        for box in self.task.ocr(frame=scaled, threshold=self.threshold) or ():
            text = "".join(normalize("NFKC", box.name or "").split())
            found.append(Box(
                (x0 - dx + box.x / zoom) / sx,
                (y0 - dy + box.y / zoom) / sy,
                (box.width / zoom) / sx,
                (box.height / zoom) / sy,
                box.confidence,
                text,
            ))
        return found

    def _read_balance(self, image, raw_frame=None):
        """Read (left, right) wallet balances strictly, retrying safely on miss."""
        x0, y0, x1, y1 = _WALLET_REGION
        wallet = self._scan(image, x0, y0, x1, y1, 2.5)
        balance = tuple(
            numbers(wallet, left, _WALLET_PRIMARY_Y[0], right, _WALLET_PRIMARY_Y[1])
            for left, right in _WALLET_PRIMARY_SLOTS
        )
        if None not in balance:
            self.last_wallet_diag = ()
            return balance
        # Step 1: check already-read tokens across the non-overlapping full span
        # (eliminates the 25px dead zone between 1587 and 1612).
        candidates = list(wallet)
        balance = _fill_balance(
            balance, wallet, _WALLET_FALLBACK_SLOTS,
            _WALLET_FALLBACK_Y[0], _WALLET_FALLBACK_Y[1],
        )
        # Step 2: retry padded scans at 3.0x and 1.5x without changing strict regex.
        if None in balance:
            for retry_zoom in (3.0, 1.5):
                retry_words = self._scan(image, x0, y0, x1, y1, retry_zoom, pad=True)
                candidates.extend(retry_words)
                balance = _fill_balance(
                    balance, retry_words, _WALLET_FALLBACK_SLOTS,
                    _WALLET_FALLBACK_Y[0], _WALLET_FALLBACK_Y[1],
                )
                if None not in balance:
                    break
        # Step 3: for 1280x720 captures, avoid double upscaling (1.5x * 2.5x).
        if None in balance and raw_frame is not None and callable(getattr(self.task, "ocr", None)):
            raw_words = self._scan_raw_wallet(raw_frame)
            if raw_words:
                candidates.extend(raw_words)
                balance = _fill_balance(
                    balance, raw_words, _WALLET_FALLBACK_SLOTS,
                    _WALLET_FALLBACK_Y[0], _WALLET_FALLBACK_Y[1],
                )
        if None in balance:
            self.last_wallet_diag = tuple(_format_wallet_diag(candidates)[:12])
            _LOGGER.info(
                "estate_reader wallet incomplete: balance=%s candidates=%s",
                balance, self.last_wallet_diag,
            )
        else:
            self.last_wallet_diag = ()
        return balance

    def _read_client(self, image, raw_frame=None):
        panel = self._scan(image, 16, 32, 490, 251)
        title = self._names(box for box in panel if box.y < 86)
        if "城市地产" not in title:
            report = self._read_assist_report(image)
            if report is not None:
                return report
            buttons = self._scan(image, 238, 385, 811, 660, 1.4)
            button_names = self._names(buttons)
            if "城中动向" in title:
                if "地产" in button_names:
                    return EstateReading(
                        EstateView(CITY), {"地产": button_point(buttons, "地产", ESTATE_BUTTON)})
                return EstateReading(EstateView(), reason="city_button")
            if "城中动向" in button_names and {"待办事项", "背包"} <= button_names:
                return EstateReading(
                    EstateView(MENU),
                    {"城中动向": button_point(buttons, "城中动向", CITY_BUTTON)})
            hud = self._scan(image, 20, 10, 380, 230)
            corner = self._scan(image, 1700, 0, 1915, 150)
            if "H" in self._names(hud) and self._names(corner) & {"Esc", "Alt"}:
                return EstateReading(EstateView(HOME))
            return EstateReading(EstateView(), reason="page_unrecognized")

        if "城中动向" in title:
            return EstateReading(EstateView(), reason="page_transition")

        def bright(x, y, right, bottom):
            return int((image[y:bottom, x:right].min(axis=2) > 214).sum())

        # Dark frames still OCR their underlying labels; income-flight animation
        # covers the normally dark progress bars.
        if bright(107, 42, 227, 88) < 60 or bright(145, 139, 221, 167) < 20:
            return EstateReading(EstateView(), reason="panel_loading")
        if bright(267, 165, 424, 190) > 210 or bright(48, 165, 210, 187) > 340:
            return EstateReading(EstateView(), reason="panel_animating")

        labels = [box.name for box in panel if 94 < _center(box)[1] < 131]
        timers = [match.groups() for text in labels
                  if (match := re.fullmatch(r"(\d{1,2}):([0-5]\d)后可领取收益", text))]
        ready = "当前可领取" in labels
        conflict = len(timers) > 1 or (ready and any("后可" in text or ":" in text for text in labels))
        if not ready and not timers and not conflict:
            return EstateReading(EstateView(), reason="claim_labels")
        cooldown = (int(timers[0][0]) * 60 + int(timers[0][1])
                    if len(timers) == 1 else None)

        side = self._scan(image, 22, 246, 482, 512, 1.65)
        plan = self._scan(image, 810, 10, 1120, 215)
        if "里程碑" not in self._names(side) or "计划阶段" not in self._names(plan):
            return EstateReading(EstateView(), reason="panel_titles")
        if milestone_layout_unknown(side):
            # A frame taken while the milestone panel is rearranging can show
            # the unchanged labels but not their real layout; never claim from it.
            return EstateReading(EstateView(), reason="milestone_layout")

        balance = self._read_balance(image, raw_frame=raw_frame)

        amounts, rates = [], []
        for x, right in ((78, 230), (300, 437)):
            value = numbers(panel, x, 135, right, 171)
            if value is None:
                zoomed = self._scan(image, x, 133, right, 170, 3, pad=True)
                value = numbers(zoomed, x, 135, right, 171)
            if (value is None and bright(x, 138, right, 168) > 20
                    and bright(x, 138, right - 35, 168) < 12):
                value = self._read_zero(image, x, right)
            amounts.append(value)
            rates.append(_unique([
                int(match[1]) for box in panel
                if x < _center(box)[0] < right and box.y > 171
                and (match := re.fullmatch(r"\+?(\d{1,6})/分钟", box.name))
            ]))

        if cooldown is not None and None in rates:
            return EstateReading(EstateView(), reason="rate_obscured")

        income_point = button_point(panel, INCOME, INCOME_BUTTON) if ready else None
        view = EstateView(ESTATE, tuple(amounts), tuple(rates), balance,
                          ready, cooldown, conflict)
        buttons = {INCOME: income_point}
        assist_point = assist_prompt_button(self._scan(image, *ASSIST_PROMPT_REGION))
        if assist_point is not None:
            buttons[ASSIST] = assist_point
        return EstateReading(view, buttons)

    def _read_zero(self, image, x, right):
        """Single-zero fallback: one high-confidence '0' row, never an inferred zero."""
        line = image[133:170, x:right]
        line = cv2.copyMakeBorder(line, 5, 5, 10, 10, cv2.BORDER_REPLICATE)
        line = cv2.resize(line, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        rows = [box for box in self.task.ocr(frame=line, threshold=0.93) or ()
                if box.confidence >= 0.93]
        if len(rows) == 1 and rows[0].name == "0":
            return 0
        return None
