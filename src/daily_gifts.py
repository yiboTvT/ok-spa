"""Opt-in daily partner gifts, driven by the pure rules in ``src.gift_rules``.

The runner only observes pages and carries out the decisions the rules return:
who is visited, how many gifts are sent, which liked gifts are bought within the
coin budget and when a shortfall leaves a charge pending manual review.
"""
from dataclasses import dataclass, replace

from src import gift_rules, keybindings
from src.daily import ModuleResult
from src.daily_gift_reader import GiftReader, Page
from src.daily_rewards import DailyRewardsRunner, RewardsError, _is_stopped_error
from src.pending_charges import default_ledger

#: Ledger blocking group shared by partner-gift and gift-restock records.
GIFT_GROUP = "partner_gifts"

# Exchange items only, grouped by partner: (purple +200, gold +400).
# https://sp.csxylic.com/acquaintances/ and https://silvernia.dev/zh-tw/guides/gifts/
_EXCHANGE = {
    "厄什栗": (("科学前沿(合订本)",), ("永生花束", "精致的异国衣装",)),
    "库拉蒂": (("花边杂志", "好运护符",), ("小型训练器械组",)),
    "雷可司": (("珐琅怀表",), ("小型训练器械组",)),
    "红蔷薇": (("观叶植物",), ("柔蜜金酒", "限量口红",)),
    "馨西亚二世": (("大耳兔奶糖", "自律机械猫咪玩偶",), ("珍稀热带水果",)),
    "摩戈": (("复古唱片",), ("永生花束", "限量口红",)),
    "汀思黎": (("大耳兔奶糖", "科学前沿(合订本)",), ("袖珍液银卡尺",)),
    "法索": (("科学前沿(合订本)", "珐琅怀表",), ("观赏型液银生物",)),
    "阿芙": (("大耳兔奶糖", "自律机械猫咪玩偶",), ("观赏型液银生物",)),
    "格林": (("花边杂志", "魔术扑克",), ("精致的异国衣装",)),
    "劳伦": (("自律机械猫咪玩偶",), ("柔蜜金酒", "关键情报",)),
    "尔阁": (("花边杂志", "复古唱片",), ("柔蜜金酒",)),
    "边沁": (("复古唱片", "珐琅怀表",), ("关键情报",)),
    "咯噔队长": (("大耳兔奶糖", "魔术扑克",), ("袖珍液银卡尺",)),
    "蓝舌": (("复古唱片", "魔术扑克",), ("关键情报",)),
    "考狄莱": (("观叶植物",), ("限量口红", "精致的异国衣装",)),
    "梭闪": (("自律机械猫咪玩偶",), ("小型训练器械组", "珍稀热带水果",)),
    "菲斯": (("花边杂志",), ("限量口红", "珍稀热带水果",)),
    "古科": (("观叶植物",), ("袖珍液银卡尺", "观赏型液银生物",)),
}


@dataclass(frozen=True)
class _Gap:
    name: str
    level: int
    left: int
    need: int
    candidates: tuple


def _completed_today(snapshot, now):
    from datetime import datetime, timedelta, timezone
    zone = timezone(timedelta(hours=8))
    day = (datetime.fromtimestamp(now, zone) - timedelta(hours=4)).date()
    done = set()
    for row in snapshot.archives:
        if (row.get("kind") != "partner_gift" or row.get("resolution") != "confirmed"
                or row.get("phase") != "dispatched"):
            continue
        try:
            stamp = datetime.fromisoformat(row["dispatched_at"])
            detail = row["detail"]
            if (stamp.tzinfo and (stamp.astimezone(zone) - timedelta(hours=4)).date() == day
                    and detail["remaining_after"] == 0
                    and detail["received_today"] + detail["count"] == gift_rules.DAILY_LIMIT):
                done.add(detail["partner"])
        except (KeyError, ValueError, TypeError, OverflowError):
            continue
    return done


def _daily_purchases(snapshot, now):
    """Count dispatched purchases for the UTC+8 04:00 game day."""
    from datetime import datetime, timedelta, timezone
    zone = timezone(timedelta(hours=8))
    reset = timedelta(hours=4)
    today = (datetime.fromtimestamp(now, zone) - reset).date()
    units = 0
    for row in snapshot.archives:
        if row.get("kind") != "gift_purchase" or row.get("phase") != "dispatched":
            continue
        try:
            sent = datetime.fromisoformat(row["dispatched_at"])
            if sent.tzinfo is None:
                raise ValueError
            if (sent.astimezone(zone) - reset).date() < today:
                continue
            price, count = row["detail"]["price"], row["detail"]["amount"]
            if type(price) is not int or type(count) is not int or min(price, count) <= 0:
                raise ValueError
        except (KeyError, ValueError, TypeError, OverflowError):
            return gift_rules.DAILY_SHARED_LIMIT
        units += count
    return units


def _tier(value):
    return "purple" if value.preference == gift_rules.PREFER_CHEAP else "gold"

_BLOCK_TEXT = {
    "max_level": "默契已满级，跳过",
    "no_progress": "暂无默契成长，跳过",
    "no_affinity": "没有默契系统，跳过",
    "no_gift": "没有可用的授权礼物，跳过",
    "missing": "不在同谋列表中，跳过",
    "shared_exhausted": "今日全员赠礼次数已用尽",
}


def _received_today(counts):
    """Ordinary gifts the partner already received today.

    The reader's ``Counts.left`` already excludes any temporary ``(+n)``
    bonus shown on the bag row. Only the ordinary daily allowance may be
    treated as received, sent, or still needed; bonus chances are never
    offered as gifts by this runner.
    """
    return max(0, min(gift_rules.DAILY_LIMIT, gift_rules.DAILY_LIMIT - counts.left))


class GiftRunner(DailyRewardsRunner):
    #: First-page grace: a run often starts right as a dialogue/cutscene or
    #: transition is finishing, so the world HUD can take longer than the 10 s
    #: used for in-flow page waits (a real capture missed it by under a second).
    START_TIMEOUT = 30
    PROFILE_TIMEOUT = 20
    SEEK_DELAY = .15
    SEEK_LOCKED_LIMIT = 12
    SHOP_TIMEOUT = 15
    CLEANUP_TIMEOUT = 6
    _LEAVE_KINDS = ("world", "menu", "profile", "visitor", "bag", "selected", "gift_dialog",
                    "exchange", "listing", "shop", "offer", "locked", "office", "interact", "talk")
    _BACKABLE_PAGES = {"menu", "profile", "offer", "exchange", "shop", "listing", "locked"}

    def __init__(self, session, reader=None, ledger=None, recover_gifts=False,
                 buy_after_receipt=False, **kwargs):
        super().__init__(session, reader=reader or GiftReader(getattr(session, "task", None)), **kwargs)
        self.recover_gifts = recover_gifts
        self.buy_after_receipt = buy_after_receipt
        self.ledger = ledger if ledger is not None else default_ledger()
        self.pending = ""
        self.spent = 0
        self.sent = 0
        self.shared_left = None
        self.locked_seen = set()
        self.short = False
        self.value = None
        self._read_only = True
        self._tracking = False
        self._last_page = None
        self._dirty = False

    # ------------------------------------------------------------------
    # Navigation primitives
    # ------------------------------------------------------------------
    def _click(self, x, y):
        if self._tracking:
            self._dirty = True
        super()._click(x, y)

    def _scroll(self, x, y, count):
        self._check()
        if self._tracking:
            self._dirty = True
        self.session.scroll(x, y, count)

    def _press(self, key):
        if self._tracking:
            self._dirty = True
        super()._press(key)

    def _see(self, *kinds, timeout=10, predicate=None):
        def read(image):
            if "return_reward" in kinds and self.reader.return_reward(image):
                return Page("return_reward")
            if "world" in kinds and self._is_world(image):
                return Page("world")
            if "visitor_menu" in kinds and type(self.reader) is GiftReader:
                page = self.reader.read(image, visitor_menu=True)
            elif kinds == ("bag",) and type(self.reader) is GiftReader:
                page = self.reader.read_bag(image)
                if page is None:
                    page = self.reader.read(image)
            else:
                page = self.reader.read(image)
                if page is None and "bag" in kinds and type(self.reader) is GiftReader:
                    page = self.reader.read_bag(image)
            if page and page.kind in kinds and (predicate is None or predicate(page)):
                return page
            return None

        try:
            page = self._stable(read, f"未能核实页面或结果（{' / '.join(kinds)}），已停止。", timeout)
        except RewardsError as exc:
            issue = getattr(self.reader, "selection_issue", None)
            if kinds == ("selected",) and exc.code == "unconfirmed" and issue:
                raise RewardsError(f"{exc} 末帧未通过：{issue}。", exc.code) from exc
            raise
        if self._tracking:
            self._last_page = page
            self._dirty = False
        return page

    def _back(self):
        self._press(keybindings.key_for("back"))

    def _menu_from_world(self, timeout=None):
        wait = self.START_TIMEOUT if getattr(self, "_first_menu", False) else (
            10 if timeout is None else timeout)
        self._first_menu = False
        # A run may also start with the Esc menu already open: use it directly
        # instead of sending a back key that would close it again.
        page = self._see("world", "menu", timeout=wait)
        if page.kind == "menu":
            return
        self._back()
        self._see("menu")

    def _can_close_gift(self, page, image):
        if page.kind != "bag":
            return self.reader.read(image) == page

        # Navigation only. Either reader can confirm the same partner's
        # unselected bag. Never use this decision to send or settle a gift.
        def matches(current):
            return bool(current and current.kind == "bag" and current.name
                        and current.name == page.name)

        local = getattr(self.reader, "read_bag", None)
        if callable(local) and matches(local(image)):
            return True
        return matches(self.reader.read(image))

    def _leave(self, page, timeout=None):
        # Only navigation controls leave a known page. Never send a gift or
        # claim click here, including when a ledger record stays pending.
        wait = 10 if timeout is None else timeout
        for _ in range(8):
            if page.kind == "world":
                return
            if page.kind == "visitor":
                self._click(*page.button)
            elif page.kind in {"bag", "selected", "gift_dialog"}:
                for attempt in range(3 if page.kind == "bag" else 1):
                    if attempt:
                        self._wait(.25)
                    self._check()
                    if self._can_close_gift(page, self._capture()):
                        break
                else:
                    raise RewardsError("关闭前未确认同一角色的赠礼页面。")
                if page.kind == "gift_dialog":
                    self._click(*page.button)
                else:
                    self._click(1231, 41)
            elif page.kind in self._BACKABLE_PAGES:
                self._back()
            else:
                break
            page = self._see(*self._LEAVE_KINDS, timeout=wait,
                             predicate=lambda new: new.kind != page.kind or new.name != page.name)
        raise RewardsError("无法确认已返回主界面。")

    def _observe_current(self):
        def read(image):
            if self._is_world(image):
                return Page("world")
            page = self.reader.read(image)
            if page is None and type(self.reader) is GiftReader:
                page = self.reader.read_bag(image)
            return page

        return self._stable(read, "清场时未能确认当前页面。", self.CLEANUP_TIMEOUT)

    def _recover_home(self):
        """Confirm home afresh, or leave a known page with navigation only."""
        try:
            page = self._observe_current()
        except RewardsError as exc:
            safe_before = self._last_page is not None and (
                self._last_page.kind in self._BACKABLE_PAGES or self._last_page.kind == "world")
            if exc.code != "unconfirmed" or not self._dirty or not safe_before:
                raise
            # Our own input was sent after a page where back is known to be
            # navigation-only, but the result is unreadable. Send exactly one
            # back key as the conservative fallback; never guess a click, and
            # still require a fresh observation before claiming home.
            self._back()
            page = self._observe_current()
        if page.kind in {"world", "menu"}:
            return
        self._leave(page, timeout=self.CLEANUP_TIMEOUT)

    def _record_locked(self):
        try:
            detail = self.reader.locked_detail(self._capture())
        except Exception:
            detail = ""
        marker = detail or "未知位置"
        if marker not in self.locked_seen:
            self.locked_seen.add(marker)
            self._note(f"发现尚未解锁的同谋（{marker}），已跳过。")
        return marker

    def _find(self, name):
        self._menu_from_world()
        self._click(757, 382)
        page = self._see("profile", "locked", timeout=self.PROFILE_TIMEOUT)
        for _ in range(2):
            seen, locked = set(), 0
            key = "e" if _ == 0 else "q"
            while len(seen) < 60:
                if page.kind == "profile":
                    if gift_rules.alike(page.name, name):
                        return page
                    if page.name in seen:
                        break
                    seen.add(page.name)
                    locked = 0
                else:
                    self._record_locked()
                    locked += 1
                    if locked > self.SEEK_LOCKED_LIMIT:
                        break
                self._press(key)
                self._wait(self.SEEK_DELAY)
                page = self._see("profile", "locked", timeout=self.PROFILE_TIMEOUT)
        self._leave(page)
        return None

    def _start_dialogue(self):
        key = keybindings.key_for("interact")
        self._press(key)
        started = self._clock()
        uninterrupted = True

        def observe(image):
            nonlocal uninterrupted
            page = (self.reader.read(image, visitor_menu=True) if type(self.reader) is GiftReader
                    else self.reader.read(image))
            if page is None or page.kind != "talk":
                # Once the prompt disappears, never retry on a later prompt.
                uninterrupted = False
                return page if page and page.kind in ("visitor", "visitor_menu") else None
            return page if uninterrupted and self._clock() - started >= 3 else None

        page = self._stable(observe, "按对话键后未确认访客页，画面已变化，不补按。", 30)
        if page.kind in ("visitor", "visitor_menu"):
            return page
        # Two stable talk frames after the grace period, then one fresh
        # recheck immediately before input. Never retry the gift action.
        self._wait(.5)
        if self.reader.read(self._capture()) == page:
            self._press(key)
            self.session.log("赠礼：对话选项持续未切换，已补按一次对话键。")
        return self._see("visitor", "visitor_menu", timeout=30)

    def _click_gift_row(self, page, name, level):
        if (page.kind not in ("visitor", "visitor_menu")
                or not gift_rules.alike(page.name, name) or page.level != level):
            raise RewardsError("访客页面与同谋档案不一致，已停止。")
        # Re-read the visible label just before mouse input. F denotes keyboard
        # focus and may be absent. Never fall back to a fixed point or keypress.
        frame = self._capture()
        current = (self.reader.read(frame, visitor_menu=True) if type(self.reader) is GiftReader
                   else self.reader.read(frame))
        if (not current or current.kind not in ("visitor", "visitor_menu")
                or (current.name, current.level, current.button) != (page.name, page.level, page.button)
                or not current.gift_point):
            raise RewardsError("未能复核同谋及赠送礼物文字位置，已停止。")
        self._click(*current.gift_point)

    def _enter_bag(self, profile, name):
        self._click(547, 192)
        page = self._see("office", "interact", "talk", "visitor", "visitor_menu", timeout=45)
        if page.kind == "office":
            if not gift_rules.alike(page.name, name):
                raise RewardsError("事务所提示的同谋与当前选择不一致，已停止。")
            self._click(*page.button)
            page = self._see("interact", "talk", "visitor", "visitor_menu", timeout=45)
        if page.kind == "interact":
            for _ in range(5):
                self._scroll(720, 351, -1)
                self._wait(.3)
                page = self._see("interact", "talk", "visitor", "visitor_menu", timeout=10)
                if page.kind != "interact":
                    break
            if page.kind == "interact":
                raise RewardsError("未能与同谋开始对话，已停止。")
        if page.kind == "talk":
            page = self._start_dialogue()
        self._click_gift_row(page, name, profile.level)
        bag = self._see("bag", timeout=30)
        if bag.name != name or bag.level != profile.level:
            raise RewardsError("赠礼页面与同谋档案不一致，已停止。")
        return self._check_stock(bag)

    def _check_stock(self, bag):
        if (type(self.reader) is GiftReader and self.value and bag.counts.left
                and bag.counts.shared and (self.value.like_only or self.value.buy_missing)
                and not self._recipient(bag.name, bag).liked_owned):
            bag = self._recheck_inventory(bag)
        return bag

    def _recheck_inventory(self, bag):
        # The menu can settle before the inventory icons finish appearing.
        self._wait(.7)
        frame = None

        def read(image):
            nonlocal frame
            page = self.reader.read_bag(image) or self.reader.read(image)
            if (page and page.kind == "bag" and page.name == bag.name
                    and page.level == bag.level and page.counts == bag.counts):
                frame = image
                return page
            return None

        checked = self._stable(read, "库存复核未确认同一角色及次数，停止选礼和补购。", 10)
        if self._recipient(bag.name, checked).liked_owned:
            self.session.log(f"赠礼：{bag.name} 延迟复核识别到可用爱心礼物。")
            return checked
        import cv2
        from pathlib import Path
        detail = " ".join(f"{t.x}:{t.tier}/心{int(t.liked)}/可用{int(t.usable)}"
                          for t in checked.tiles)
        self.session.log(f"赠礼：{bag.name} 目标={_tier(self.value)} 库存复核 {detail}")
        try:
            folder = Path("reports/daily/gift_inventory")
            folder.mkdir(parents=True, exist_ok=True)
            ok, data = cv2.imencode(".png", frame[550:635, 32:1248])
            if ok:
                (folder / (bag.name + ".png")).write_bytes(data.tobytes())
        except (OSError, cv2.error) as error:
            self.session.log(f"赠礼栏诊断图保存失败：{error}")
        return checked

    def _open_bag(self, name):
        profile = self._find(name)
        if profile is None:
            return None
        if profile.level >= gift_rules.MAX_LEVEL:
            self._leave(profile)
            return None
        return self._enter_bag(profile, name)

    # ------------------------------------------------------------------
    # Ledger
    # ------------------------------------------------------------------
    def _reconcile_gift(self, record):
        """Navigate only. Never infer a failed click or send while awaiting proof."""
        from src.gift_recovery import receipt_detail
        import time

        detail = receipt_detail(record, time.time())
        if detail is None:
            raise RewardsError("旧赠礼记录缺少有效的当日回执信息，保留待核。")
        name = detail["partner"]
        self.pending = record["id"]
        self._tracking = True
        current = self._observe_current()
        if current.kind == "bag":
            bag = current
        elif current.kind == "world":
            bag = self._open_bag(name)
        else:
            raise RewardsError("请从大世界或待核角色的赠礼背包重新启动。")
        if (bag is None or bag.kind != "bag" or bag.name != name or bag.counts is None
                or bag.counts.left != detail["remaining_after"]
                or bag.counts.shared != detail["shared_after"]):
            raise RewardsError("待核角色或个人、共享剩余次数不符，未核销，未重送。")
        self._check()
        if not self.ledger.confirm_gift_receipt(record, bag.name, bag.counts.left, bag.counts.shared):
            raise RewardsError("核对期间账本或游戏日发生变化，未自动核销。")
        self.pending = ""
        self.shared_left = bag.counts.shared
        self._note(f"{name} · 双帧核实上次赠礼 {detail['count']} 份，已核销，不计入本轮新赠。")
        if self.value.only and next(iter(gift_rules._candidate_names((), self.value)), None) == name:
            self._verified_bag = bag
        else:
            self._leave(bag)

    def _dispatch(self, kind, page, detail, verify):
        self._check()
        if self.reader.read(self._capture()) != page:
            raise RewardsError("点击前页面已变化或未能核实，未执行。", "page_changed")
        try:
            record = self.ledger.begin(kind=kind, task="AutoDailyTask", detail=detail, group=GIFT_GROUP)
        except RewardsError:
            raise
        except Exception as exc:
            raise RewardsError(f"无法写入待核账本（{type(exc).__name__}），未执行。", "pending_store") from exc
        pending = record.get("id") if isinstance(record, dict) else ""
        if not pending:
            raise RewardsError("待核账本未返回记录编号，未执行。", "pending_store")
        self.pending = pending
        try:
            marked = self.ledger.mark_dispatched(pending)
        except Exception as exc:
            marked = False
            self._note(f"标记待核记录 {pending} 失败（{type(exc).__name__}）。")
        if not marked:
            # Nothing was clicked, so a still-prepared record may be withdrawn.
            try:
                withdrawn = self.ledger.withdraw(pending)
            except Exception:
                withdrawn = False
            if withdrawn:
                self.pending = ""
            raise RewardsError("待核账本无法标记为已派发，未执行。", "pending_store")
        self._click(*page.button)
        receipt = verify()
        try:
            settled = bool(self.ledger.settle(pending))
        except Exception as exc:
            raise RewardsError(f"回执已核实，但账本结算异常（{type(exc).__name__}）。", "pending_store") from exc
        if not settled:
            raise RewardsError("回执已核实，但待核账本未能结算。", "pending_store")
        self.pending = ""
        return receipt

    # ------------------------------------------------------------------
    # Roster and pre-visit survey
    # ------------------------------------------------------------------
    def _roster(self):
        """Read partner names in roster order without assuming a starting slot."""
        self._menu_from_world(timeout=self.START_TIMEOUT)
        self._click(757, 382)
        page = self._see("profile", "locked", timeout=self.PROFILE_TIMEOUT)
        forward, forward_names, wrapped = [], set(), False
        locked_run = 0
        for _ in range(40):
            if page.kind == "profile":
                if page.name in forward_names:
                    break
                forward.append(page)
                forward_names.add(page.name)
                locked_run = 0
                prev = page.name
            else:
                self._record_locked()
                locked_run += 1
                if locked_run > self.SEEK_LOCKED_LIMIT:
                    break
                prev = None
            self._press("e")
            self._wait(self.SEEK_DELAY)
            nxt = self._see("profile", "locked", timeout=self.PROFILE_TIMEOUT)
            if nxt.kind == "profile" and nxt.name in forward_names:
                if prev is not None and nxt.name == prev and nxt.name == forward[-1].name:
                    wrapped = False
                else:
                    wrapped = True
                page = nxt
                break
            page = nxt
        if wrapped:
            order = list(forward)
        else:
            back, back_names = [], set()
            locked_run = 0
            for _ in range(40):
                prev_name = page.name if page.kind == "profile" else None
                self._press("q")
                self._wait(self.SEEK_DELAY)
                nxt = self._see("profile", "locked", timeout=self.PROFILE_TIMEOUT)
                if nxt.kind == "profile" and prev_name is not None and nxt.name == prev_name:
                    page = nxt
                    break
                if nxt.kind == "profile":
                    if nxt.name not in forward_names and nxt.name not in back_names:
                        back.append(nxt)
                        back_names.add(nxt.name)
                    locked_run = 0
                else:
                    self._record_locked()
                    locked_run += 1
                    if locked_run > self.SEEK_LOCKED_LIMIT:
                        break
                page = nxt
            order = list(reversed(back)) + forward
        self._leave(page)
        return order

    # ------------------------------------------------------------------
    # Sending from the bag
    # ------------------------------------------------------------------
    def _gift_receipt(self, bag, expected):
        def matches(page):
            return (page.name == bag.name and bag.level <= page.level <= gift_rules.MAX_LEVEL
                    and (page.kind != "bag" or page.counts == expected))

        dismissed = set()
        while True:
            kinds = ["bag", "gift_dialog", "return_reward"]
            if dismissed:
                kinds.extend(("visitor", "visitor_menu", "world"))
            page = self._see(*kinds, timeout=30, predicate=lambda p: p.kind == "world" or matches(p))
            if page.kind not in ("return_reward", "gift_dialog"):
                break
            if page.kind in dismissed:
                raise RewardsError("赠礼浮层未关闭，未重复点击。", "pending_receipt")
            dismissed.add(page.kind)
            if page.kind == "return_reward":
                if not self.reader.return_reward(self._capture()):
                    raise RewardsError("回礼界面已变化，未点击。", "pending_receipt")
                self._dismiss_got()
            else:
                self._click(*page.button)
        if page.kind == "world":
            page = self._open_bag(bag.name)
            if page is None or not matches(page):
                raise RewardsError("离开赠礼页后未能核实回执，未重复赠送。", "pending_receipt")
        elif page.kind in ("visitor", "visitor_menu"):
            self._click_gift_row(page, bag.name, bag.level)
            page = self._see("bag", timeout=30, predicate=matches)
        if page.counts != expected:
            raise RewardsError("赠礼回执与预期次数不一致。", "pending_receipt")
        return page

    @staticmethod
    def _selection_diff(bag, page):
        fields = []
        if page.name != bag.name:
            fields.append(f"同谋 {bag.name}→{page.name}")
        if page.counts is None:
            fields.append("次数未读出")
        else:
            if page.counts.left != bag.counts.left:
                fields.append(f"个人剩余 {bag.counts.left}→{page.counts.left}")
            if page.counts.shared != bag.counts.shared:
                fields.append(f"共享剩余 {bag.counts.shared}→{page.counts.shared}")
        return "，".join(fields)

    def _verify_selection(self, bag, chosen, tile):
        page = self._see("selected", predicate=lambda p: dict(p.stacks) != chosen)
        diff = self._selection_diff(bag, page)
        if not diff:
            return page
        # Selection previews can animate. Observe only, never click again.
        detail = f"选礼格 x={tile.x}，已选与库存 {page.stacks}，{diff}"
        self._note(detail + "，原地双帧复核。")
        try:
            check = self._see("selected", timeout=4)
        except RewardsError as exc:
            if exc.code != "unconfirmed":
                raise
            raise RewardsError(detail + "，复核超时，未赠送。") from exc
        remaining = self._selection_diff(bag, check)
        if remaining or check.stacks != page.stacks:
            raise RewardsError(detail + "，复核仍不一致：" + (remaining or "选中件数或库存变化") + "，未赠送。")
        return check

    def _send_owned(self, bag, want, *, allow_unliked, liked_names):
        """Send up to ``want`` owned gifts, following choose_gifts per card."""
        if bag.kind != "bag" or not 1 <= bag.level < gift_rules.MAX_LEVEL:
            raise RewardsError("选礼前未确认默契等级低于满级，未赠送。")
        chosen = {}
        picked = 0
        for liked_pass in ((True, False) if allow_unliked else (True,)):
            for tile in bag.tiles:
                if picked >= want:
                    break
                if not tile.usable or tile.tier != _tier(self.value) or tile.liked != liked_pass:
                    continue
                amount, available = chosen.get(tile.x, (0, 0))
                first = amount == 0
                want_at_tile = 0
                while picked < want:
                    if first:
                        want_at_tile = want - picked
                    elif amount >= min(available, want_at_tile):
                        break
                    self._click(tile.x, 594)
                    self._check()
                    self.session.move(640, 360)
                    page = self._verify_selection(bag, chosen, tile)
                    current = [t for t in page.tiles if t.x == tile.x]
                    if (not current or not current[0].usable or current[0].liked != tile.liked
                            or current[0].tier != tile.tier
                            or any(not any(t.x == x and t.tier == tile.tier for t in page.tiles)
                                   for x in chosen)):
                        raise RewardsError("选中的礼物格与点击前不一致，停止赠送。")
                    stacks = dict(page.stacks)
                    if set(stacks) != set(chosen) | {tile.x}:
                        raise RewardsError("已选礼物清单与点击记录不一致，停止赠送。")
                    if any(stacks[x] != previous for x, previous in chosen.items() if x != tile.x):
                        raise RewardsError("混选时先前礼物件数或库存变化，停止赠送。")
                    new_amount, new_available = stacks.get(tile.x, (0, 0))
                    if new_amount != amount + 1:
                        raise RewardsError("礼物件数没有按次增加，停止赠送。")
                    if not first and new_available != available:
                        raise RewardsError("礼物库存读数发生变化，停止赠送。")
                    if new_amount > new_available:
                        raise RewardsError("礼物件数超过读数中的可赠数量，停止赠送。")
                    if first:
                        label = page.item or f"格子{tile.x}"
                        picks = gift_rules.choose_gifts(
                            [gift_rules.GiftCard(label, liked=tile.liked, usable=True, owned=new_available)],
                            want - picked, allow_unliked=allow_unliked or tile.liked)
                        if not picks:
                            raise RewardsError("规则没有选中刚打开的可用礼物，停止赠送。")
                        want_at_tile = picks[0].count
                    if liked_pass and page.item and page.item not in liked_names:
                        liked_names.append(page.item)
                    amount, available = new_amount, new_available
                    chosen[tile.x] = (amount, available)
                    picked = sum(used for used, _ in chosen.values())
                    first = False
                    if amount >= new_available or picked >= want:
                        break
        if picked == 0:
            return bag, 0
        # Both counters are actual remaining values (bonus already excluded).
        # A receipt only counts once each has dropped by the ordinary gifts picked.
        expected = type(bag.counts)(bag.counts.left - picked, bag.counts.shared - picked)
        detail = {"task": "AutoDailyTask", "gift": page.item, "partner": bag.name,
                  "count": picked, "received_today": _received_today(bag.counts),
                  "remaining_after": expected.left, "shared_after": expected.shared}
        receipt = self._dispatch("partner_gift", page, detail, lambda: self._gift_receipt(bag, expected))
        self.sent += picked
        self.shared_left = receipt.counts.shared
        return receipt, picked

    # ------------------------------------------------------------------
    # Shop
    # ------------------------------------------------------------------
    def _shop_from_world(self):
        self._menu_from_world()
        self._click(979, 382)
        page = self._see("exchange", "listing", timeout=self.SHOP_TIMEOUT)
        if page.kind == "exchange":
            self._click(*page.button)
            page = self._see("listing", timeout=self.SHOP_TIMEOUT)
        return page

    def _listing_after_back(self, page):
        """Back out of an offer until the listing is visible again."""
        for _ in range(2):
            self._back()
            try:
                page = self._see("listing", "exchange", timeout=10)
            except RewardsError:
                raise
            if page.kind == "listing":
                return page
            self._click(*page.button)
        return self._see("listing", timeout=self.SHOP_TIMEOUT)

    def _purchase_receipt(self, offer):
        key = gift_rules.plain(offer.item)
        if offer.limit_left is None:
            return self._see("offer", timeout=30, predicate=lambda p: (
                p.limit_left is None and gift_rules.plain(p.item) == key
                and p.price == offer.price and p.balance == offer.balance - offer.price
                and p.stock == offer.stock + 1))

        icon = self._last_frame[266:362, 376:472, :3].copy()
        reward = self._stable(lambda frame: self.reader.single_reward(frame, icon, offer.amount),
                              "未确认同款奖励及数量，保留待核。", 30)
        self._click(*reward.button)
        return self._see("listing", timeout=15, predicate=lambda p: (
            p.kind == "listing" and p.balance >= 0 and p.balance == offer.balance - offer.price))

    def _set_quantity(self, offer, amount):
        # Price on the dialog is the total. Only press + after rechecking the
        # preceding quantity. Never repeat a press on a missing readback.
        current = offer
        for n in range(2, amount + 1):
            self._check()
            if self.reader.read(self._capture()) != current:
                raise RewardsError("调整数量前商品变化，未购买。", "page_changed")
            self._click(860, 428)
            expected = replace(offer, amount=n, price=offer.price*n)
            current = self._see("offer", timeout=self.SHOP_TIMEOUT,
                                predicate=lambda p: p == expected)
        return current

    def _restock_batch(self, gaps, value):
        """One shop visit after the inventory pass. Verify each order against its exact quantity and debit."""
        import time
        bought = {}
        labels = tuple(dict.fromkeys(label for gap in gaps for label in gap.candidates))
        if not labels or not self.shared_left:
            return bought
        price = 2000 if _tier(value) == "purple" else 10000
        units = _daily_purchases(self.ledger.snapshot(), time.time())
        slots = min(self.shared_left, gift_rules.DAILY_SHARED_LIMIT - units)
        if value.coin_limit:
            slots = min(slots, (value.coin_limit - self.spent) // price)
        if slots <= 0:
            self.short = True
            self._note("本次或今日剩余额度不足，未购买。")
            return bought
        self.reader.wanted = labels
        try:
            listing = self._shop_from_world()
            rejected = set()
            for gap in gaps:
                if slots <= 0:
                    break
                remaining = min(gap.need, slots)
                while remaining:
                    # Re-locate after every back navigation. A fuzzy OCR
                    # match alone must never authorize a purchase.
                    options = {}
                    for text, point in listing.tiles:
                        options.setdefault(gift_rules.plain(text), []).append(point)
                    key = next((k for k in map(gift_rules.plain, gap.candidates)
                                if k not in rejected and len(options.get(k, ())) == 1), None)
                    if key is None:
                        self._note(f"{gap.name} · 未找到唯一匹配的同品质商品，未补足。")
                        break
                    self._click(*options[key][0])
                    offer = self._see("offer", timeout=self.SHOP_TIMEOUT,
                                      predicate=lambda p: p.amount == 1 and gift_rules.plain(p.item) == key)
                    if offer.price != price or offer.limit_left == 0:
                        rejected.add(key)
                        listing = self._listing_after_back(offer)
                        continue
                    units = _daily_purchases(self.ledger.snapshot(), time.time())
                    available = gift_rules.purchase_budget(value, offer.balance, spent=self.spent)
                    if units >= gift_rules.DAILY_SHARED_LIMIT or available < price:
                        self.short = True
                        listing = self._listing_after_back(offer)
                        slots = 0
                        break
                    amount = min(remaining, slots, gift_rules.DAILY_LIMIT,
                                 gift_rules.DAILY_SHARED_LIMIT - units,
                                 available // price,
                                 offer.limit_left if offer.limit_left is not None else 1)
                    offer = self._set_quantity(offer, amount)
                    detail = {"task": "AutoDailyTask", "gift": offer.item, "partner": gap.name,
                              "price": price, "coins_before": offer.balance,
                              "amount": amount, "spent_before": self.spent}
                    if offer.limit_left is None:
                        detail["owned_before"] = offer.stock
                    else:
                        detail["limit_before"] = offer.limit_left
                    receipt = self._dispatch(
                        "gift_purchase", offer, detail,
                        lambda: self._purchase_receipt(offer))
                    self.spent += price * amount
                    bought[gap.name] = bought.get(gap.name, 0) + amount
                    slots -= amount
                    remaining -= amount
                    listing = receipt if receipt.kind == "listing" else self._listing_after_back(receipt)
            self._leave(listing)
            self._note(f"集中补购 · 已核实 {sum(bought.values())} 件，花费 {self.spent} 古董币。")
            return bought
        except RewardsError as exc:
            if exc.code in ("unconfirmed", "page_changed", "pending_receipt"):
                issues = getattr(self.reader, "offer_issues", None)
                detail = "、".join(issues or ["页面未稳定或商品、扣款不符"])
                self._note(f"补购核验失败 · {detail}")
                try:
                    self._save_failure_diagnostic("gift_shop", exc, details={
                        "issue": detail, "pending": bool(self.pending)})
                except Exception as error:
                    self._note(f"补购诊断保存失败（{type(error).__name__}）")
            raise
        finally:
            self.reader.wanted = ()

    def _finish_gaps(self, gaps, value):
        if not gaps or not self.shared_left:
            return
        self._note("赠礼第二轮：集中补购并复赠，缺口：" + "、".join(f"{g.name} {g.need} 份" for g in gaps))
        bought = self._restock_batch(gaps, value)
        for gap in gaps:
            if not self.shared_left:
                break
            count = bought.get(gap.name, 0)
            want = min(self.shared_left, count if value.like_only else gap.need)
            if not want:
                self._note(f"{gap.name} · 仍缺 {gap.need} 份。")
                continue
            bag = self._open_bag(gap.name)
            if (bag is None or bag.name != gap.name or bag.level != gap.level
                    or bag.counts.left != gap.left or bag.counts.shared != self.shared_left):
                raise RewardsError("集中补购后角色、等级或次数变化，停止赠送。")
            bag, picked = self._send_owned(bag, want, allow_unliked=not value.like_only,
                                           liked_names=[])
            self._note(f"{gap.name} · 补购 {count} 件，回访赠送 {picked} 份，仍缺 {gap.need-picked} 份。")
            self._leave(bag)

    # ------------------------------------------------------------------
    # Serving one partner
    # ------------------------------------------------------------------
    def _recipient(self, name, bag):
        return gift_rules.Recipient(
            name=name,
            level=bag.level,
            received_today=_received_today(bag.counts),
            liked_owned=any(tile.usable and tile.tier == _tier(self.value) and tile.liked for tile in bag.tiles),
            other_owned=any(tile.usable and tile.tier == _tier(self.value) and not tile.liked for tile in bag.tiles),
        )

    def _decisions(self, value):
        roster = () if value.only else self._roster()
        import time
        done = _completed_today(self.ledger.snapshot(), time.time())
        served = 0
        # Yield the open bag so owned stock is used before visiting the next partner.
        for name in gift_rules._candidate_names(roster, value):
            if not value.only and served >= value.people_per_day:
                break
            if not name:
                continue
            if self.shared_left == 0:
                self._note("今日全员赠礼次数已用尽，结束赠礼。")
                break
            if name in done and self._verified_bag is None:
                self._note(f"{name} · 今日已核实送满，跳过进包。")
                served += 1
                continue
            bag, self._verified_bag = self._verified_bag, None
            if bag is not None and bag.name != name:
                raise RewardsError("核销后名单已变化，已停止。")
            if bag is not None:
                # Recovery can reuse an open bag without passing through _enter_bag.
                bag = self._check_stock(bag)
            recipient = self._recipient(name, bag) if bag is not None else None
            profile = None if bag is not None else self._find(name)
            if not value.only and profile is None and bag is None:
                raise RewardsError("核对时找不到已列出的同谋，已停止。")
            if profile is not None:
                if profile.level >= gift_rules.MAX_LEVEL:
                    recipient = gift_rules.Recipient(name=name, level=profile.level)
                    self._leave(profile)
                else:
                    bag = self._enter_bag(profile, name)
                    if self.shared_left is None:
                        self.shared_left = bag.counts.shared
                    elif bag.counts.shared != self.shared_left:
                        raise RewardsError("核对同谋时共享赠礼次数发生变化，已停止。")
                    recipient = self._recipient(name, bag)
            sent_today = (gift_rules.DAILY_SHARED_LIMIT - self.shared_left
                          if self.shared_left is not None else 0)
            selection = gift_rules.select_recipients(
                [recipient] if recipient else [], replace(value, only=(name,), order=()),
                buying=value.buy_missing and not self.short, sent_today=sent_today)
            decision, = selection.decisions
            if bag is not None and decision.action != "serve":
                self._leave(bag)
                bag = None
            if decision.action in ("complete", "serve"):
                served += 1
            yield decision, recipient, bag
            if decision.action == "stop":
                break

    def _serve(self, decision, recipient, value, bag=None):
        name = decision.name
        if bag is None:
            profile = self._find(name)
            if profile is None:
                raise RewardsError("结算前找不到已核对的同谋，已停止。")
            if profile.level >= gift_rules.MAX_LEVEL:
                raise RewardsError("结算前同谋默契已满级，已停止。")
            bag = self._enter_bag(profile, name)
        if self.shared_left is None:
            self.shared_left = bag.counts.shared
        if bag.counts.shared != self.shared_left:
            raise RewardsError("结算前共享赠礼次数与核对结果不一致，已停止。")
        received = _received_today(bag.counts)
        if received != recipient.received_today:
            raise RewardsError("结算前同谋今日已收次数与核对结果不一致，已停止。")
        want = min(decision.want, gift_rules.service_need(value, recipient), bag.counts.left, bag.counts.shared)
        if want <= 0:
            self._note(f"{name} · 已无可赠次数，跳过。")
            self._leave(bag)
            return
        liked_names = []
        buying_open = value.buy_missing and not self.short
        bag, picked = self._send_owned(
            bag, want, allow_unliked=gift_rules.allow_unliked_gifts(value, buying=buying_open),
            liked_names=liked_names)
        if picked:
            self._note(f"{name} · 已核实赠送 {picked} 份，今日累计已赠 {_received_today(bag.counts)} 份。")
        want -= picked
        if bag.level >= gift_rules.MAX_LEVEL:
            self._note(f"{name} · 赠礼后已满级，不再补购或追加赠送。")
            self._leave(bag)
            return
        gap = None
        if want > 0 and buying_open:
            if bag.name != name:
                raise RewardsError("记录缺口前同谋姓名变化，停止补购。")
            known = _EXCHANGE.get(name, ((), ()))[0 if _tier(value) == "purple" else 1]
            names = tuple(dict.fromkeys([*liked_names, *known]))
            gap = _Gap(name, bag.level, bag.counts.left, min(want, bag.counts.left), names)
        elif want > 0:
            self._note(f"{name} · 仍缺 {want} 份，本轮不补购。")
        self._leave(bag)
        return gap

    # ------------------------------------------------------------------
    # Entry point
    # ------------------------------------------------------------------
    def run(self, config):
        self._first_menu = True
        self.spent = 0
        self._verified_bag = None
        self.shared_left = None
        value = gift_rules.normalize_config(config)
        status, reason = "completed", ""
        self._tracking = False
        self._last_page = None
        self._dirty = False
        try:
            if value is None:
                raise RewardsError("同谋赠礼配置无效。")
            self.value = value
            if (config.get("Read Only (No Claim)", True) is not False or not value.enabled):
                status, reason = "not_applicable", "同谋赠礼未开启或处于只读模式。"
            else:
                for record_id in self.ledger.archive_previous_gifts():
                    self._note(f"已跨过北京时间 04:00，归档旧赠礼 {record_id}，结果未确认。")
                state = self.ledger.snapshot()
                waiting = state.pending if state.corrupt else state.blocking_for(GIFT_GROUP)
                from src.gift_recovery import dispatched_gift
                candidate = dispatched_gift(state) if self.recover_gifts else None
                if self.recover_gifts and state.blocked and candidate is None:
                    raise RewardsError("恢复时存在其他待核记录，已停止。")
                if candidate is not None:
                    self._reconcile_gift(candidate)
                    state = self.ledger.snapshot()
                    waiting = state.pending
                if state.corrupt or waiting:
                    self.pending = ", ".join(r["id"] for r in waiting)
                    raise RewardsError("待核账本存在未决记录或不可读。")
                if candidate is not None and self.buy_after_receipt:
                    # Only the gift row regains its original permission after a clean ledger.
                    value = self.value = replace(value, buy_missing=True)
                self._read_only = False
                self._tracking = True
                if self.recover_gifts and candidate is None:
                    # A failed OCR pass can leave the unselected bag open.
                    # Return by verified navigation, then use the normal survey.
                    current = self._observe_current()
                    if (current.kind == "bag" and value.only and current.counts is not None
                            and current.name == next(iter(gift_rules._candidate_names((), value)), None)):
                        self._verified_bag = current
                        self.shared_left = current.counts.shared
                    elif current.kind in {"bag", "visitor", "menu"}:
                        self._leave(current)
                    elif current.kind != "world":
                        raise RewardsError("恢复赠礼前请返回大世界，未执行赠送。")
                self._note("赠礼第一轮：逐人核对并赠送现有库存。")
                gaps = []
                for decision, recipient, bag in self._decisions(value):
                    if decision.action == "serve":
                        gap = self._serve(decision, recipient, value, bag)
                        if gap is not None and gap.need:
                            gaps.append(gap)
                    elif decision.action == "complete":
                        self._note(f"{decision.name} · 今日已达设定次数，跳过。")
                    elif decision.action == "stop":
                        self._note("今日全员赠礼次数已用尽，结束赠礼。")
                    else:
                        self._note(f"{decision.name} · {_BLOCK_TEXT.get(decision.reason, decision.reason)}。")
                self._finish_gaps(gaps, value)
                self._note(f"同谋赠礼完成 · 已核实 {self.sent} 份，花费 {self.spent} 古董币。")
        except Exception as exc:
            status = "stopped" if _is_stopped_error(exc, self.session) or (
                isinstance(exc, RewardsError) and exc.code == "foreground") else "blocked"
            reason = str(exc) if isinstance(exc, RewardsError) else f"同谋赠礼异常（{type(exc).__name__}）。"
            if self.pending:
                reason += f" 待核记录 {self.pending}，请手动核对。"
        home = False
        if self._tracking:
            try:
                self._recover_home()
                home = True
            except Exception as exc:
                detail = str(exc) if isinstance(exc, RewardsError) else f"同谋赠礼清场异常（{type(exc).__name__}）。"
                self._note(f"清场未确认返回主菜单或大世界：{detail}")
            finally:
                self._tracking = False
        summary = f"同谋赠礼 · 已核实 {self.sent} 份，已花费 {self.spent} 古董币。"
        return ModuleResult(
            module="partner_gifts", status=status, success=status == "completed",
            outcome=status, returned_home=home,
            notes=list(self.report.notes),
            report="\n".join(filter(None, [summary, *self.report.notes, reason])),
            reasons={"gifts": reason} if reason else {})
