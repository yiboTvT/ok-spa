"""Observations in the daily runner's normalized 1280 × 720 client.

Only page facts are read here; what to send, how much to buy and the coin
limits are decided by ``src.gift_rules``.  The card stripe gives the tier, while the separate
heart mark records whether the partner likes it.
"""
from dataclasses import dataclass
import re

import cv2
import numpy as np

from src.daily_rewards_reader import RewardsReader
from src.gift_rules import DAILY_LIMIT, DAILY_SHARED_LIMIT, alike


@dataclass(frozen=True)
class Tile:
    """One gift card visible in the send panel."""

    x: int
    liked: bool
    usable: bool
    tier: str = "unknown"


@dataclass(frozen=True)
class Counts:
    """Actual remaining gifts for this partner and for every partner today.

    ``left`` is the ordinary allowance still usable, with any temporary
    ``(+n)`` bonus already removed from the displayed row.
    """

    left: int
    shared: int


# The live bag row shows ordinary remaining plus temporary bonus, for example
# ``3/3(+0)``, ``1/3(+1)`` or the full-width ``1/3（+1）``. An absent bracket
# means no bonus. Anything else is not a row this reader is willing to guess.
_GIFT_ROW = r"\s*([0-9])/([0-9])\s*(?:[(（]\+([0-9])[)）])?\s*"


def parse_counts(row, shared):
    """Turn the bag's OCR texts into actual remaining :class:`Counts`.

    ``row`` is the partner's gift allowance line and ``shared`` is the text
    matched after ``今日可赠送:``. The bracketed bonus in the row is already
    included in the displayed numerator; it is subtracted here so ``left`` is
    only what may be spent as an ordinary gift. Unreadable rows, a wrong
    denominator, out-of-range values or an impossible bonus return ``None``
    rather than a misleading zero.
    """
    if not isinstance(row, str) or not isinstance(shared, str):
        return None
    match = re.fullmatch(_GIFT_ROW, row)
    if match is None or re.fullmatch(r"[0-9]|1[0-2]", shared) is None:
        return None
    shown, limit, bonus = match.groups()
    shown, limit, bonus = int(shown), int(limit), int(bonus or 0)
    if limit != DAILY_LIMIT or shown > limit:
        return None
    left = shown - bonus
    shared_left = int(shared)
    if not 0 <= left <= DAILY_LIMIT or not 0 <= shared_left <= DAILY_SHARED_LIMIT:
        return None
    return Counts(left, shared_left)


# The partner row on the 侧写 page: eight round avatars, one per partner.
AVATAR_ROW = tuple((326 + 80 * index, 40) for index in range(8))
_AVATAR_Y, _AVATAR_X = np.mgrid[0:120, 0:1280]
_AVATAR_RINGS = tuple(
    ((_AVATAR_X - x) ** 2 + (_AVATAR_Y - y) ** 2 >= 24 * 24)
    & ((_AVATAR_X - x) ** 2 + (_AVATAR_Y - y) ** 2 <= 31 * 31)
    for x, y in AVATAR_ROW)


def _selected_slot(frame):
    """The partner on show wears the ornate ring; the others wear plain ones."""
    light = cv2.cvtColor(np.ascontiguousarray(frame[:120]), cv2.COLOR_BGR2HSV)[:, :, 2]
    scores = [float((light[ring] > 170).mean()) for ring in _AVATAR_RINGS]
    best = max(scores)
    slot = scores.index(best)
    runner_up = max(scores[:slot] + scores[slot + 1:])
    return slot + 1 if best >= .2 and best - runner_up >= .08 else 0


def tiles(frame):
    """Read the gift cards in screen order.

    A lit bar means the partner accepts the gift; a dimmed tile ends the row.
    The pink heart at the top left means the partner likes this gift.  The
    stripe is calibrated on 1280x720 normalized game captures.
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    result = []
    for i in range(18):
        x = round((110 + 95 * i) / 1.5)
        stripe = hsv[618:620, x - 20:x + 20]
        hue, sat, light = cv2.split(stripe)
        if np.median(light) < 155:
            break
        usable = bool(np.median(sat) >= 45 and np.median(light) >= 155)
        h, s, v = cv2.split(hsv[575:587, x - 16:x - 3])
        heart = ((h <= 4) | (h >= 176)) & (s >= 105) & (s <= 180) & (v >= 225)
        # Reject ambiguous, blue and dim stripes instead of guessing a tier.
        lit = (sat >= 45) & (light >= 155)
        tier = "unknown"
        for label, low, high in (("purple", 124, 145), ("gold", 15, 30)):
            if (lit & (hue >= low) & (hue <= high)).mean() >= .7:
                tier = label
                break
        result.append(Tile(x, bool(heart.mean() > .52), usable, tier))
    return tuple(result)


@dataclass(frozen=True)
class Page:
    kind: str
    name: str = ""
    level: int = 0
    counts: Counts | None = None
    tiles: tuple = ()
    button: tuple = ()
    item: str = ""
    price: int = 0
    balance: int = 0
    stock: int = 0
    stacks: tuple = ()
    limit_left: int | None = None
    amount: int = 1
    gift_point: tuple = ()

    def __post_init__(self):
        # Selected cards preview the future level. It can change between
        # frames, including immediately before the final send click.
        if self.kind == "selected":
            object.__setattr__(self, "level", 0)


def _one(values):
    return values[0] if len(values) == 1 else None


class Words:
    def __init__(self, words):
        self.words = words

    def point(self, label, x=640, y=360, dx=640, dy=360):
        return _one([(cx, cy) for text, cx, cy in self.words if text == label
                     and abs(cx - x) <= dx and abs(cy - y) <= dy])

    def match(self, pattern, x=640, y=360, dx=640, dy=360):
        return _one([m.group(1) for text, cx, cy in self.words
                     if abs(cx - x) <= dx and abs(cy - y) <= dy
                     and (m := re.fullmatch(pattern, text))])

    def number(self, label):
        text = self.match(label + r":?([0-9]{1,8})")
        return int(text) if text is not None else None


class GiftReader(RewardsReader):
    PROFILE_STRICT_THRESHOLD = .86
    PROFILE_SOFT_THRESHOLD = .72
    PROFILE_LEVEL_SOFT_THRESHOLD = .84

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        #: Gift names the runner is currently looking for in the exchange.
        #: The shop screen is recognised by its title; a gift name is matched
        #: against this wanted set instead of a built-in colour catalogue.
        self.wanted = ()

    def return_reward(self, frame):
        # Require both the reward title and the empty-area dismissal prompt.
        return (self.scene(frame) == "got"
                and self.tpl.visible(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), "dismiss", .68))

    def read_bag(self, frame):
        """Only for a known bag transition. Keep overlay and identity checks."""
        if not self._exit_visible(frame):
            return None
        def region(*box):
            return self.words(frame, *box, threshold=self.PROFILE_STRICT_THRESHOLD)
        title = Words(region(12, 12, 180, 80))
        if not title.point("赠送礼物", 106, 43, 52, 22):
            return self.read(frame)
        if Words(region(540, 235, 740, 315)).point("提示", 640, 276, 65, 22):
            return None
        header = Words(region(930, 80, 1270, 190))
        if not header.point("默契等级", 1190, 110, 42, 15):
            return self.read(frame)
        name = header.match(r"([\u4e00-\u9fff·]{1,12})", 1060, 153, 85, 16)
        details = Words(region(930, 458, 1280, 698))
        if details.point("清空选择", 991, 658, 64, 18):
            return None  # Not an unselected bag. Do not read a preview level.
        if not name or not details.point(name + "今日可接受", 1185, 481, 65, 14):
            return self.read(frame)
        level = self._level(frame, (1140, 119, 1250, 185))
        if level is None:
            level = self._level(frame, (1160, 119, 1225, 181))
        return None if level is None else self._bag(frame, details, name, level)

    def read(self, frame, wanted=None, *, visitor_menu=False):
        self.selection_issue = "选礼页面标识"
        self.offer_issues = ["未见道具详情"]
        names = tuple(self.wanted if wanted is None else wanted)
        words = Words(self.words(frame, 0, 0, 1280, 720,
                                 threshold=self.PROFILE_STRICT_THRESHOLD))
        at = words.point
        if at("提示", 640, 276, 65, 22):
            name = self._office_name(words.words)
            if not name and frame is not None:
                name = self._office_name(self.words(frame, 380, 320, 900, 383, scale=2, threshold=.78))
            confirm = at("确认", 754, 426, 70, 22)
            cancel = at("取消", 525, 426, 70, 22)
            if name and frame is not None and not (confirm and cancel):
                buttons = Words(self.words(frame, 405, 400, 875, 453, scale=2, threshold=.82))
                confirm = buttons.point("确认", 754, 426, 70, 22)
                cancel = buttons.point("取消", 525, 426, 70, 22)
            if name and confirm and cancel:
                return Page("office", name, button=confirm)
            return None
        if at("同谋", 757, 400, 30, 23) and at("银河商港", 979, 399, 42, 23):
            return Page("menu")
        if names and at("点击空白区域关闭", 640, 615, 190, 100):
            return Page("shop_reward", button=(640, 620))
        if (names and not at("道具详情", 365, 195, 65, 25)
                and at("取消", 524, 508, 55, 18) and at("确认", 754, 508, 55, 18)):
            # The decorative lettering sometimes merges with the heading.
            local = Words(self.words(frame, 285, 165, 470, 224, threshold=.86, scale=3))
            if local.point("道具详情", 365, 195, 65, 25):
                words = Words([*words.words, ("道具详情", 365, 195)])
                at = words.point
        if names and at("道具详情", 365, 195, 65, 25):
            self.offer_issues = []
            return self._gift_offer(words, names, self.offer_issues)
        if at("内幕交换", 105, 50, 70, 22):
            page = self._shop(words, names)
            book = "科学前沿(合订本)"
            if (page and page.kind in ("listing", "exchange") and book in names
                    and not any(n == book or xy == (364, 410) for n, xy in page.tiles)):
                # Only open the card. The offer still needs its full name and price.
                from src.gift_rules import plain
                rows = self.words(frame, 302, 492, 426, 537, threshold=.86, scale=3)
                label = "".join(plain(t) for t, x, y in sorted(rows, key=lambda r: (r[2], r[1])))
                if label in ("科学前沿", "科学前沿合", "科学前沿合订", "科学前沿合订本"):
                    return Page("listing", balance=page.balance, tiles=tuple(sorted((*page.tiles, (book, (364, 410))))))
            return page
        if at("互动", 720, 351, 40, 16) or at("对话", 720, 401, 40, 16):
            menu = Words(self.words(frame, 605, 325, 750, 426, scale=2, threshold=.80))
            key = menu.point("F", 630, 376, 12, 37)
            if key:
                for label, y, kind in (("互动", 351, "interact"), ("对话", 401, "talk")):
                    if abs(key[1] - y) <= 12 and menu.point(label, 720, y, 40, 16):
                        return Page(kind)
            return None
        if self._locked(words):
            return Page("locked")
        profile = self._profile(frame, words)
        if (profile is None and not at("默契等级", 1190, 110, 42, 15)
                and not at("清空选择", 991, 658, 64, 18)):
            # A rotating character or a UI transition can blur the profile
            # labels just after the click. Re-read with a softer floor before
            # giving up; every other page keeps the strict threshold.
            soft = Words(self.words(frame, 0, 0, 1280, 720,
                                    threshold=self.PROFILE_SOFT_THRESHOLD))
            profile = self._profile(frame, soft, soft=True)
        if profile is not None:
            return profile
        # The selected page has its own anchors. Do not OCR the animated
        # preview digit or use it to infer a real, unselected bag level.
        if at("赠送礼物", 106, 43, 52, 22) and at("清空选择", 991, 658, 64, 18):
            name = words.match(r"([一-鿿·]{1,12})", 1060, 153, 85, 16)
            self.selection_issue = "同谋姓名或个人次数标题"
            if not name or not at(name + "今日可接受", 1185, 481, 65, 14):
                return None
            selected = self._bag(frame, words, name, 0)
            return selected if selected and selected.kind == "selected" else None
        if at("默契等级", 1190, 110, 42, 15):
            name = words.match(r"([\u4e00-\u9fff·]{1,12})", 1060, 153, 85, 16)
            level = self._level(frame, (1140, 119, 1250, 185))
            if level is None:
                level = self._level(frame, (1160, 119, 1225, 181))
            if not name or level is None:
                return None
            gift = at("赠送礼物", 995, 388, 55, 25)
            if gift:
                menu = Words(self.words(frame, 865, 352, 1045, 502, scale=2, threshold=.80))
                # The enlarged crop can lose the key. Never override a conflicting
                # local selection or use the softer profile OCR for this fallback.
                rows = [[(x, y) for t, x, y in source.words
                         if t == "F" and 865 <= x < 1045 and 352 <= y < 502]
                        for source in (words, menu)]
                # Mouse targeting uses the unique label center, independent of
                # keyboard focus. Key input still requires strict F recognition.
                if visitor_menu and words.point("赠送礼物") != gift:
                    return None
                target = gift if visitor_menu else ()
                kind = "visitor_menu" if visitor_menu else "visitor"
                if not visitor_menu:
                    if not any(rows):
                        y = gift[1]
                        key = _one(self.words(frame, 872, y - 19, 914, y + 20,
                                              scale=4, threshold=.86))
                        if key and key[0] == "F":
                            rows.append([key[1:]])
                    if (not any(rows) or any(len(row) > 1 for row in rows)
                            or any(abs(x - 893) > 14 or abs(y - gift[1]) > 12
                                   for row in rows for x, y in row)):
                        return None
                # Full-frame OCR may merge the exit icon into the label.
                # Reject ambiguous or conflicting rows across both OCR passes.
                exits = [[(x, y) for t, x, y in source.words
                          if t == "离开" and 865 <= x < 1045 and 352 <= y < 502]
                         for source in (words, menu)]

                def exit_at(y, tolerance):
                    return any(exits) and all(len(row) <= 1 for row in exits) and all(
                        abs(cx - 970) <= 50 and abs(cy - y) <= tolerance
                        for row in exits for cx, cy in row)

                if (at("更换访客", 980, 423, 60, 20) and exit_at(475, 16)
                        and abs(gift[1] - 375) <= 12):
                    return Page(kind, name, level, button=(970, 475), gift_point=target)
                if exit_at(450, 12) and abs(gift[1] - 400) <= 12:
                    return Page(kind, name, level, button=(970, 450), gift_point=target)
            if at("赠送礼物", 106, 43, 52, 22):
                if at(name + "今日可接受", 1185, 481, 65, 14):
                    return self._bag(frame, words, name, level)
                if (any(300 < x < 980 and abs(y - 613) <= 18 and len(text) >= 4
                        for text, x, y in words.words) and self._exit_visible(frame)):
                    return Page("gift_dialog", name, level, button=(1231, 41))
            return None
        if at("内幕交换"):
            return self._shop(words, names)
        if at("银河商港"):
            return Page("shop")
        return None

    @staticmethod
    def _office_name(words):
        parts = sorted((y, x, text) for text, x, y in words
                       if 365 < x < 915 and abs(y - 352) <= 24)
        lines = []
        for y, x, text in parts:
            if not lines or y - lines[-1][0] > 9:
                lines.append((y, []))
            lines[-1][1].append((x, text))
        body = "".join(text for _, line in lines for _, text in sorted(line))
        body = re.sub(r"\s+", "", body)
        match = re.fullmatch(
            r"([\u4e00-\u9fff·]{1,12})暂未被邀请来访[,，]?是否前往事务所门口向\1赠送礼物[?？]?", body)
        if not match:
            match = re.fullmatch(r"是否返回事务所[,，]?向([\u4e00-\u9fff·]{1,12})赠送礼物[?？]?", body)
        return match.group(1) if match else None

    @staticmethod
    def _locked(words):
        """A locked partner shows a banner where the profile stats would be."""
        return any(abs(cx - 281) <= 230 and abs(cy - 332) <= 34
                   and "尚未解锁" in text for text, cx, cy in words.words)

    def locked_detail(self, frame):
        """Describe a locked partner by its avatar slot and unlock hint.

        The name in the top-left banner is blurred on this page, so the
        record kept for the user is the highlighted avatar slot plus the
        unlock hint the game prints under the banner.
        """
        if frame.shape[:2] != (720, 1280):
            return ""
        hint = _one([text for text, cx, cy in
                     self.words(frame, 60, 358, 520, 402,
                                threshold=self.PROFILE_STRICT_THRESHOLD)
                     if "解锁" in text])
        slot = _selected_slot(frame)
        return "，".join(filter(None, [f"第 {slot} 位" if slot else "", hint]))

    def _profile(self, frame, words, soft=False):
        """Recognise the partner profile without relying on the corner label.

        ``侧写`` sits under the top-left banner in failure screenshots and can
        be missed while the character model animates; ``默契等级`` beside the
        large level digit plus the repeated name is unique to this page.
        """
        at = words.point
        if not at("默契等级", 454, 182, 55, 22):
            return None
        # Read the large name in the portrait panel first (the one the user
        # sees next to the arrow). Cross-check the small header name when it
        # is readable; a hidden/blurred header must not reject the profile.
        # The corner label is small and can confuse one look-alike character
        # (for example 瞪/噔). Only a header that plainly names a different
        # partner vetoes the profile; a tolerant reading keeps the large name
        # as the identity anchor together with the level and gift context.
        name = words.match(r"([\u4e00-\u9fff·]{1,12})", 270, 216, 95, 22)
        if not name:
            return None
        header = words.match(r"([\u4e00-\u9fff·]{1,12})", 125, 52, 80, 12)
        if header and header != name and not alike(header, name):
            return None
        threshold = (.92 if not soft else self.PROFILE_LEVEL_SOFT_THRESHOLD)
        level = self._level(frame, (410, 194, 501, 278), threshold=threshold)
        if level is None or (level < 10 and not at("赠礼", 562, 162, 45, 22)):
            return None
        return Page("profile", name, level)

    def _level(self, frame, region, threshold=.92):
        digit = _one(self.words(frame, *region, scale=3, threshold=threshold))
        if digit and re.fullmatch(r"[1-9]|10", digit[0]):
            return int(digit[0])
        return None

    @staticmethod
    def _exit_visible(frame):
        icon = cv2.cvtColor(frame[25:57, 1215:1247], cv2.COLOR_BGR2HSV)
        gold = cv2.inRange(icon, (14, 45, 143), (33, 180, 255))
        return all(.08 <= quadrant.mean() / 255 <= .32
                   for half in np.vsplit(gold, 2) for quadrant in np.hsplit(half, 2))

    def _gift_row(self, frame, words):
        def counter_tokens(source):
            return [text for text, x, y in source.words
                    if abs(x - 1200) <= 60 and abs(y - 507) <= 13]

        tokens = counter_tokens(words)
        # OCR can split 3/3(+0) into "3" and "(+0)". Never infer the
        # denominator or bonus. Require a complete independent crop reading.
        split = (len(tokens) == 2 and re.fullmatch(r"[0-3]", tokens[0])
                 and re.fullmatch(r"\(\+[0-3]\)", tokens[1]))
        zero_suffix = tokens in (["(+0)"], ["+0)"], ["+0"], ["(+0"])
        if not tokens or zero_suffix or split:
            crop = self.words(frame, 1100, 490, 1260, 524, scale=3, threshold=.86)
            recovered = counter_tokens(Words(crop))
            if len(recovered) != 1:
                return None
            row = recovered[0]
            if split and row != tokens[0] + "/3" + tokens[1]:
                return None
            if zero_suffix and not row.endswith("(+0)"):
                return None
            tokens = recovered
        # Keep the full bonus expression for upstream parse_counts.
        return tokens[0] if len(tokens) == 1 else None

    def _bag(self, frame, words, name, level):
        row = self._gift_row(frame, words)
        pattern = r"今日可赠送:([0-9]|1[0-2])"
        shared = words.match(pattern, 1190, 537, 65, 13)
        if shared is None:
            # Both selected and post-receipt bags need the same fallback.
            # A full frame can drop the trailing digit. Never replace a
            # conflicting value or combine separate OCR fragments.
            region = [text for text, x, y in words.words
                      if abs(x - 1190) <= 65 and abs(y - 537) <= 13]
            if not region or region in (["今日可赠送:"], ["今日可赠送"]):
                crop = self.words(frame, 1100, 524, 1268, 553, scale=3, threshold=.86)
                if len(crop) == 1:
                    shared = Words(crop).match(pattern, 1190, 537, 65, 13)
        if row is None or shared is None or not self._exit_visible(frame):
            self.selection_issue = ("个人次数" if row is None else
                                    "共享次数" if shared is None else "退出图标")
            return None
        self.selection_issue = "次数格式或范围"
        counts = parse_counts(row, shared)
        if counts is None:
            return None
        self.selection_issue = "礼物格或选中标记"
        found = tiles(frame)
        if not counts.left or not counts.shared:
            return Page("bag", name, level, counts)
        if not found:
            return None
        # A selected stack shows a round white minus badge in the top right.
        marked = [tile.x for tile in found
                  if (frame[567:588, tile.x + 10:tile.x + 29].min(axis=2) > 230).mean() > .55
                  or (frame[621:623, tile.x - 20:tile.x + 20].min(axis=2) > 155).mean() > .8]
        send = words.point("赠送", 1168, 659, 62, 18)
        clear = words.point("清空选择", 991, 658, 64, 18)
        if words.point("请选择要赠送的礼物", 1178, 664, 74, 25):
            if not marked and not send and not clear:
                return Page("bag", name, level, counts, found)
            return None
        if not clear or not marked or len(marked) > 3:
            return None
        self.selection_issue = "赠送按钮"
        if not send:
            send = Words(self.words(frame, 1100, 635, 1240, 683, scale=3, threshold=.86)).point(
                "赠送", 1168, 659, 40, 16)
        if not send:
            return None
        # Stabilize tiny OCR center jitter only inside the verified button.
        if abs(send[0] - 1168) <= 3 and abs(send[1] - 659) <= 3:
            send = (1168, 659)
        self.selection_issue = "选中件数或库存"
        stacks = []
        for x in marked:
            amounts = self.words(frame, x - 31, 596, x + 27, 620, threshold=.92, scale=4)
            # Hover effects can erase the slash (1/9 -> 19). Never infer it.
            if not amounts or (len(amounts) == 1 and re.fullmatch(r"[0-9]+", amounts[0][0])):
                amounts = self.words(frame, x - 2, 600, x + 26, 618, threshold=.92, scale=4)
            amount = _one(amounts)
            if not amount or not re.fullmatch(r"[1-3]/[1-9][0-9]*", amount[0]):
                return None
            used, stock = map(int, amount[0].split("/"))
            if used > stock:
                return None
            stacks.append((x, (used, stock)))
        if sum(used for _, (used, _) in stacks) > min(counts.left, counts.shared):
            return None
        item = words.match(r"《?([\u4e00-\u9fff()·]{2,16})》?", 220, 446, 100, 13)
        self.selection_issue = "双帧一致性或件数未变化"
        return Page("selected", name, level, counts, found, send, item or "", stacks=tuple(stacks))

    @staticmethod
    def _same_reward_icon(icon, frame):
        # 1280x720. Compare the centre of the actual pre-click illustration
        # against the single centred card. Exclude glow, border and count.
        if icon is None or icon.shape != (96, 96, 3) or frame.shape[:2] != (720, 1280):
            return False
        card = frame[347:433, 597:683, :3]
        for width in (58, 57, 59):
            small = cv2.resize(icon, (width, width), interpolation=cv2.INTER_AREA)
            if cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).std() < 12:
                continue
            scores = cv2.matchTemplate(card, small, cv2.TM_CCOEFF_NORMED)
            _, score, _, (x, y) = cv2.minMaxLoc(scores)
            if (score >= .82 and abs(x + width / 2 - 43) <= 4
                    and abs(y + width / 2 - 43) <= 4):
                return True
        return False

    def single_reward(self, frame, icon, amount=1):
        """Only the matching reward and exact count can authorize dismissal."""
        self.offer_issues = ["奖励标题或关闭提示"]
        words = Words(self.words(frame, 0, 0, 1280, 720, threshold=.86))
        if not (words.point("已获得", 640, 154, 70, 22)
                and words.point("点击空白区域关闭", 640, 660, 120, 30)):
            return None
        self.offer_issues = ["奖励图标不符"]
        if not self._same_reward_icon(icon, frame):
            return None
        self.offer_issues = ["奖励数量不符"]
        rows = self.words(frame, 596, 432, 685, 453, threshold=.92, scale=4)
        if len(rows) != 1 or not Words(rows).point(str(amount), 640, 440, 4, 4):
            return None
        self.offer_issues = []
        return Page("shop_reward", button=(640, 620))

    @staticmethod
    def _gift_offer(words, wanted, issues=None):
        from src.gift_rules import plain
        from src.tradeport_rules import paid_redline_hit
        at = words.point
        title = words.match(r"(.+)", 670, 234, 126, 19)
        item = _one([n for n in wanted if plain(n) == plain(title)])
        price = words.match(r"([0-9]{4,5})", 912, 393, 42, 15)
        coins = words.match(r"([0-9]{1,8})", 1210, 40, 52, 18)
        limit = words.match(r"限购:?([0-9]{1,2})/99", 640, 463, 70, 14)
        amount = words.match(r"兑换数量:?([1-3])", 608, 394, 56, 14)
        checks = {
            "付费风险": not paid_redline_hit([t for t, _, _ in words.words]),
            "道具详情": at("道具详情", 365, 195, 65, 25),
            "礼物类别": at("礼物", 927, 239, 40, 16),
            "取消": at("取消", 524, 508, 55, 18),
            "确认": at("确认", 754, 508, 55, 18),
            "数量": amount,
            "完整商品名": item,
            "总价": amount and price and int(price) in (2000*int(amount), 10000*int(amount)),
            "余额": coins,
            "限购": limit is not None,
        }
        if issues is not None:
            issues.extend(name for name, ok in checks.items() if not ok)
        if not all(checks.values()):
            return None
        return Page("offer", button=(754, 508), item=item, price=int(price),
                    balance=int(coins), limit_left=int(limit), amount=int(amount))

    @staticmethod
    def _shop(words, wanted=()):
        """Read the exchange screen relative to the liked gift names wanted."""
        tab = words.point("内幕交换")
        if not tab:
            return None
        # The title is not a navigation control. Only switch via the gifts tab.
        if tab[1] < 75 and tab[0] < 260:
            from src.gift_rules import plain
            from src.tradeport_rules import TAB_GIFTS
            if (not words.point("礼物", *TAB_GIFTS, 42, 17)
                    or not words.point("素材", 112, 98, 42, 17)):
                return None
            cards = []
            labels = {}
            for text, x, y in words.words:
                if not (35 < x < 1245 and min(abs(y-310), abs(y-513)) < 19):
                    continue
                col = round((x-98)/133)
                if 0 <= col < 9 and abs(x-(98+133*col)) <= 45:
                    labels.setdefault((col, y < 400), []).append((y, x, plain(text)))
            for (col, upper), parts in labels.items():
                key = "".join(t for _, _, t in sorted(parts))
                hits = [n for n in wanted if plain(n) == key or
                        (len(key) >= 6 and plain(n).startswith(key))]
                if len(hits) == 1:
                    cards.append((hits[0], (98+133*col, 205 if upper else 410)))
            coins = words.match(r"([0-9]{1,8})", 1106, 40, 54, 18)
            balance = int(coins) if coins is not None else -1
            if not cards:
                return Page("exchange", button=TAB_GIFTS, balance=balance)
            return Page("listing", tiles=tuple(sorted(cards)), balance=balance)
        matched = []
        for text, x, y in words.words:
            if not text or not any(alike(text, name) for name in wanted):
                continue
            if not any(text == seen and (x, y) == point for seen, point in matched):
                matched.append((text, (x, y)))
        if not words.point("购买"):
            if words.point("银河商港") and not matched:
                return None
            return Page("listing", tiles=tuple(matched))
        item = _one([text for text, _ in matched])
        price = words.number("单价")
        coins = words.number("古董币")
        stock = words.number("已拥有")
        button = words.point("购买")
        if not item or None in (price, coins, stock, button):
            return None
        if (words.number("数量") != 1 or price <= 0 or coins < 0 or stock < 0
                or words.number("合计") != price):
            return None
        return Page("offer", button=button, item=item, price=price, balance=coins, stock=stock)
