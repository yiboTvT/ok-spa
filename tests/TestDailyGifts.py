"""Offline state-machine checks for the partner-gift runtime.

No game, no device input and no real spending: the session stub below keeps a
tiny in-memory model of pages, bag selection, shop stock, coins and the two
daily counters, and drives the real ``GiftRunner`` through that model.
"""
from dataclasses import replace
from unittest import TestCase
from unittest.mock import Mock, patch

import cv2
import numpy as np

from src import gift_rules
from src.daily_gift_reader import Counts, GiftReader, Page, Tile, Words, tiles
from src.daily_gifts import GIFT_GROUP, GiftRunner
from src.daily_rewards import RewardsError
from src.pending_charges import PendingChargeLedger

A = "大耳兔牛奶糖"
B = "观赏型液银生物"
C = "永生花束"
A_FU = "阿芙"
FA_SO = "法索"
SW = (757, 382)
CLICK_BAG = (547, 192)
GIFT_BUTTON = (1168, 659)


def config(**overrides):
    raw = gift_rules.default_gift_config()
    raw.update({
        gift_rules.ENABLED: True,
        gift_rules.PEOPLE: 1,
        gift_rules.EACH: 3,
        gift_rules.ONLY: [A_FU],
        gift_rules.SKIP: [],
        gift_rules.LIKE_ONLY: True,
        gift_rules.BUY: True,
        gift_rules.PREFERENCE: gift_rules.PREFER_CHEAP,
        gift_rules.RESERVE: 0,
        gift_rules.LIMIT: 0,
        gift_rules.ORDER: [],
    })
    for key, value in overrides.items():
        raw[key] = value
    raw["Read Only (No Claim)"] = overrides.get("read_only") is True
    return raw


def person(name, tiles=(), *, level=2, received=0, shared=12, locked=False, likes=True):
    return {"name": name, "level": level, "received": received, "shared": shared,
            "locked": locked, "tiles": [dict(t) for t in tiles],
            "likes": {t["label"] for t in tiles if t["liked"]}}


def tile(x, label, liked=True, owned=1, usable=True, tier="purple"):
    return {"x": x, "label": label, "liked": liked, "owned": owned, "usable": usable,
            "selected": 0, "tier": tier}


class FakeGiftWorld:
    """Session + reader in one: reads pages from state and mutates state on input."""

    def __init__(self, people, goods=(), *, coins=5000, start="listing", open_index=0, ledger=None):
        self.people = people
        self.goods = [dict(g) for g in goods]
        self.coins = coins
        self.start = start
        self.open_index = open_index
        self.place = "world"
        self.current = open_index
        self.good_index = 0
        self.actions = []
        self.time = 0
        self.image = np.zeros((720, 1280, 3), np.uint8)
        self.locked_text = ""
        self.sent = []          # (partner, item, count)
        self.buys = []          # (item, price)
        self.ignore_send_once = False
        self.ignore_buy_once = False
        self.runner = GiftRunner(self, self, ledger or PendingChargeLedger(), clock=lambda: self.time, poll=.5)
        self.ledger = self.runner.ledger

    # ---- session surface -------------------------------------------------
    def capture(self):
        return self.image

    def world(self, frame=None):
        return self.place == "world"

    def stopped(self):
        return False

    def foreground(self):
        return True

    def log(self, message):
        pass

    def sleep(self, seconds):
        self.time += seconds

    def foreground_lost(self):
        return False

    # ---- reader surface --------------------------------------------------
    def return_reward(self, frame):
        return self.place == "return_reward"

    def read(self, frame=None, wanted=None):
        if self.place == "world":
            return Page("world")
        if self.place == "menu":
            return Page("menu")
        who = self.people[self.current]
        if self.place == "profile":
            return Page("locked") if who["locked"] else Page("profile", who["name"], who["level"])
        if self.place == "visitor":
            return Page("visitor", who["name"], who["level"], button=(970, 475), gift_point=(994, 375))
        if self.place in ("bag", "selected"):
            counts = Counts(max(0, 3 - who["received"]), who["shared"])
            cards = tuple(Tile(t["x"], t["liked"], t["usable"], t["tier"])
                          for t in who["tiles"] if t["usable"] and t["owned"] > 0)
            stacks = tuple((t["x"], (t["selected"], t["owned"])) for t in who["tiles"]
                           if t["selected"] > 0)
            last = next((t for t in reversed(who["tiles"]) if t["selected"] > 0), None)
            if self.place == "bag":
                return Page("bag", who["name"], who["level"], counts, cards)
            return Page("selected", who["name"], who["level"], counts, cards, GIFT_BUTTON,
                        last["label"] if last else "", stacks=stacks)
        if self.place == "exchange":
            return Page("exchange", button=(90, 320))
        if self.place == "listing":
            return Page("listing", tiles=tuple((g["name"], g["point"]) for g in self.goods))
        if self.place == "shop":
            return Page("shop")
        if self.place == "offer":
            g = self.goods[self.good_index]
            return Page("offer", button=(1100, 650), item=g["name"], price=g["price"],
                        balance=self.coins, stock=g["owned"])
        return None

    def locked_detail(self, frame=None):
        return self.locked_text

    # ---- input -----------------------------------------------------------
    def press(self, key):
        self.actions.append(key)
        self._do_press(key)

    def move(self, x, y):
        self.actions.append(("move", x, y))

    def click(self, x, y):
        self.actions.append((x, y))
        self._do_click(x, y)

    def scroll(self, x, y, count):
        self.actions.append((x, y, count))

    def _do_press(self, key):
        p = self.place
        if key == "esc":
            self.place = {"world": "menu", "menu": "world", "profile": "menu", "visitor": "world",
                          "bag": "visitor", "shop": "menu", "exchange": "shop", "listing": "exchange",
                          "offer": "listing"}.get(p, p)
        elif key == "e" and p == "profile":
            self.current = min(self.current + 1, len(self.people) - 1)
        elif key == "q" and p == "profile":
            self.current = max(self.current - 1, 0)
        elif key == "f":
            if p == "visitor":
                raise AssertionError("Unexpected F on visitor menu")
            elif p == "talk":
                self.place = "visitor"

    def _do_click(self, x, y):
        p = self.place
        if p == "menu":
            if (x, y) == SW:
                self.place = "profile"
                self.current = self.open_index
            elif (x, y) == (979, 382):
                self.place = "exchange" if self.start == "exchange" else "listing"
        elif p == "profile":
            if (x, y) == CLICK_BAG:
                self.place = "visitor"
        elif p == "visitor":
            if (x, y) == (994, 375):
                self.place = "bag"
            elif x == 970 and y in (450, 475):
                self.place = "world"
        elif p in ("bag", "selected"):
            if p in ("bag", "selected") and x == 1231 and y == 41:
                self.place = "visitor"
            elif p == "bag" or abs(y - 594) <= 6:
                who = self.people[self.current]
                for t in who["tiles"]:
                    if abs(x - t["x"]) <= 2 and abs(y - 594) <= 6 and t["usable"] and t["selected"] < t["owned"]:
                        t["selected"] += 1
                        self.place = "selected"
            if p == "selected" and x == GIFT_BUTTON[0] and abs(y - GIFT_BUTTON[1]) <= 12:
                if self.ignore_send_once:
                    self.ignore_send_once = False
                    return
                who = self.people[self.current]
                moved = 0
                for t in who["tiles"]:
                    if t["selected"]:
                        self.sent.append((who["name"], t["label"], t["selected"]))
                        who["received"] += t["selected"]
                        moved += t["selected"]
                        t["owned"] -= t["selected"]
                        if getattr(self, "shared_inventory", False):
                            for other in self.people:
                                for stock in other["tiles"]:
                                    if other is not who and stock["label"] == t["label"]:
                                        stock["owned"] -= t["selected"]
                                        assert stock["owned"] >= 0
                        t["selected"] = 0
                for p in self.people:
                    p["shared"] = max(0, p["shared"] - moved)
                self.place = "bag"
        elif p == "exchange":
            if (x, y) == (90, 320):
                self.place = "listing"
        elif p == "listing":
            for index, g in enumerate(self.goods):
                if abs(x - g["point"][0]) <= 4 and abs(y - g["point"][1]) <= 4:
                    self.good_index = index
                    self.place = "offer"
        elif p == "offer":
            if (x, y) == (1100, 650):
                if self.ignore_buy_once:
                    self.ignore_buy_once = False
                    return
                g = self.goods[self.good_index]
                if self.coins >= g["price"]:
                    self.coins -= g["price"]
                    g["owned"] += 1
                    self.buys.append((g["name"], g["price"]))
                    # Purchases are account-wide, not tied to the last visitor.
                    for who in self.people:
                        existing = next((t for t in who["tiles"] if t["label"] == g["name"]), None)
                        if existing is None:
                            x = 73 + 64 * len(who["tiles"])
                            existing = tile(x, g["name"], liked=g["name"] in who["likes"],
                                            owned=0, tier="gold" if g["price"]==10000 else "purple")
                            who["tiles"].append(existing)
                        existing["owned"] += 1


class BonusGiftWorld(FakeGiftWorld):
    """Fake world whose live bag row shows the temporary ``(+n)`` allowance.

    The displayed numerator includes bonus chances.  The page counts go
    through the production reader rule, so the runner only ever sees actual
    remaining gifts, never the raw displayed numerator.
    """

    def __init__(self, people, *args, bonus=0, charge=None, **kwargs):
        super().__init__(people, *args, **kwargs)
        self.bonus_after_send = bonus
        self.charge = charge

    def read(self, frame=None, wanted=None):
        page = super().read(frame, wanted)
        if self.place in ("bag", "selected") and page is not None and page.counts is not None:
            from src.daily_gift_reader import parse_counts

            who = self.people[self.current]
            left = max(0, 3 - who["received"])
            bonus = who.get("bonus", 0)
            counts = parse_counts(f"{left + bonus}/3(+{bonus})", str(who["shared"]))
            page = replace(page, counts=counts)
        return page

    def _do_click(self, x, y):
        before = sum(count for _, _, count in self.sent)
        super()._do_click(x, y)
        moved = sum(count for _, _, count in self.sent) - before
        if not moved:
            return
        who = self.people[self.current]
        if self.bonus_after_send:
            who["bonus"] = who.get("bonus", 0) + self.bonus_after_send
        if self.charge is not None:
            # Undo the stub's default debit and apply the scripted shared drop.
            for member in self.people:
                member["shared"] += moved - self.charge


class TestGiftReaderFields(TestCase):
    def test_tradeport_title_tab_and_wrapped_gift(self):
        name = "科学前沿(合订本)"
        rows = [("银河商港",96,32),("内幕交换",104,51),("素材",109,99),("礼物",262,99)]
        self.assertEqual(GiftReader._shop(Words(rows), (name,)).button, (265,97))
        rows.append(("《科学前沿(合订",366,507))
        wrapped = rows[:-1]+[("《科学前沿",365,506), ("(合订本)》",362,522)]
        self.assertEqual(GiftReader._shop(Words(wrapped), (name,)).tiles, ((name,(364,410)),))
        self.assertEqual(GiftReader._shop(Words(wrapped[:-1]+[("合订本",498,522)]), (name,)).kind, "exchange")
        self.assertEqual(GiftReader._shop(Words(rows), (name,)).tiles, ((name,(364,410)),))
        detail = [("道具详情",363,193),(name,664,234),("礼物",927,239),
                  ("兑换数量:1",607,393),("2000",909,393),("限购:99/99",639,463),
                  ("取消",524,508),("确认",754,508),("6000",1220,40)]
        offer = GiftReader._gift_offer(Words(detail), (name,))
        self.assertEqual((offer.limit_left, offer.price, offer.balance), (99,2000,6000))
        for i in range(len(detail)):
            self.assertIsNone(GiftReader._gift_offer(Words(detail[:i]+detail[i+1:]), (name,)))
        self.assertIsNone(GiftReader._gift_offer(Words(detail), ("科学前沿",)))
        self.assertIsNone(GiftReader._gift_offer(Words(detail+[("充值",80,90)]), (name,)))
        w = FakeGiftWorld([person(A_FU, [])])
        w.runner._last_frame = np.zeros((720,1280,3), np.uint8)
        w.runner._stable = Mock(return_value=Page("shop_reward", button=(640,620)))
        w.runner._click = Mock()
        w.runner._see = Mock(return_value=Page("listing", balance=4000))
        w.runner._purchase_receipt(offer)
        check = w.runner._see.call_args.kwargs["predicate"]
        self.assertTrue(check(Page("listing", balance=4000)))
        self.assertFalse(check(Page("listing", balance=4001)))
        w.runner._click.assert_called_once_with(640,620)
        self.assertEqual(GiftReader._shop(Words(rows+[("4000",1106,40)]), (name,)).balance,4000)
        w.runner._stable.side_effect = RewardsError("未确认同款单件奖励")
        w.runner._click.reset_mock()
        with self.assertRaises(RewardsError):
            w.runner._purchase_receipt(offer)
        w.runner._click.assert_not_called()

    def test_batch_and_reset(self):
        from src.daily_gifts import _completed_today
        from datetime import datetime
        from types import SimpleNamespace
        s = SimpleNamespace(archives=[dict(kind="partner_gift",resolution="confirmed",
            phase="dispatched", dispatched_at="2027-01-01T02:22:39+08:00",
            detail=dict(partner=A_FU,remaining_after=0,received_today=2,count=1))])
        now = datetime.fromisoformat("2027-01-01T04:00:00+08:00").timestamp()
        self.assertEqual(_completed_today(s, now-1), {A_FU})
        self.assertFalse(_completed_today(s, now))
        runner = FakeGiftWorld([person(A_FU, [])]).runner
        p = Page("offer",item=A,price=2000,limit_left=99,balance=8000)
        runner._capture = Mock(return_value=None)
        runner.reader = Mock()
        runner.reader.read.side_effect = [p,replace(p,price=4000,amount=2)]
        runner._click = Mock()
        pages = iter([replace(p,price=4000,amount=2),replace(p,price=6000,amount=3)])
        def see(*args, predicate, **kwargs):
            page = next(pages)
            self.assertTrue(predicate(page))
            self.assertFalse(predicate(p))
            return page
        runner._see = see
        self.assertEqual(runner._set_quantity(p,3).price,6000)
        self.assertEqual(runner._click.call_count,2)

    def test_shop_reward_requires_matching_icon_and_one_unit(self):
        reader = GiftReader()
        frame = np.zeros((720,1280,3), np.uint8)
        icon = np.random.default_rng(42).integers(0,256,(96,96,3),np.uint8)
        frame[361:419,611:669] = cv2.resize(icon, (58,58), interpolation=cv2.INTER_AREA)
        labels = [("已获得",640,154), ("点击空白区域关闭",640,660)]
        for qty in ("1","2","11",""):
            reader.words = Mock(side_effect=[labels,[(qty,640,440)]])
            self.assertEqual(bool(reader.single_reward(frame, icon)), qty=="1")
        reader.words = Mock(return_value=labels)
        self.assertIsNone(reader.single_reward(frame, 255-icon))

    def test_lit_bars_of_any_hue_are_usable_and_heart_marks_preference(self):
        hsv = np.zeros((720, 1280, 3), np.uint8)
        for x, hue, light in ((73, 22, 248), (137, 132, 246), (200, 110, 245), (263, 22, 82)):
            hsv[618:620, x - 20:x + 20] = (hue, 120, light)
        hsv[575:587, 121:134] = (0, 144, 255)
        self.assertEqual(tiles(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)),
                         (Tile(73, False, True, "gold"), Tile(137, True, True, "purple"), Tile(200, False, True)))
        # The heart colour is the preference signal: move it onto the blue bar.
        hsv[575:587, 121:134] = 0
        hsv[575:587, 184:197] = (0, 144, 255)
        self.assertEqual(tiles(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)),
                         (Tile(73, False, True, "gold"), Tile(137, False, True, "purple"), Tile(200, True, True)))

    def test_shop_offer_uses_wanted_names_and_never_quality_colours(self):
        labels = ["内幕交换", A, "古董币:2010", "已拥有:0", "单价:2000", "数量:1", "合计:2000", "购买"]
        words = Words([(text, 1100, 650) for text in labels])
        self.assertEqual(GiftReader._shop(words, (A,)),
                         Page("offer", button=(1100, 650), item=A, price=2000, balance=2010, stock=0))
        # A colour label neither validates nor invalidates an offer any more.
        with_colour = Words([(text, 1100, 650) for text in labels + ["金色", "紫色"]])
        self.assertEqual(GiftReader._shop(with_colour, (A,)).item, A)
        # An offer for a gift the runner does not want is not mistaken for one.
        self.assertIsNone(GiftReader._shop(words, (B,)))
        for bad in ("数量:2", "合计:4000", "古董币:2010"):
            broken = [text for text in labels if text != bad]
            if bad not in labels:
                broken.append(bad)
            self.assertIsNone(GiftReader._shop(Words([(text, 1100, 650) for text in broken]), (A,)))
        listing = Words([(text, 1100, 650) for text in ("内幕交换", A, "其他东西")])
        self.assertEqual(GiftReader._shop(listing, (A,)), Page("listing", tiles=((A, (1100, 650)),)))


class TestGiftBagCounts(TestCase):
    """The bag row's bonus display must become usable remaining counts."""

    @staticmethod
    def _frame():
        frame = np.zeros((720, 1280, 3), np.uint8)
        gold = cv2.cvtColor(np.uint8([[[20, 120, 240]]]), cv2.COLOR_HSV2BGR)[0, 0].tolist()
        for x in (1215, 1231):
            for y in (25, 41):
                frame[y:y + 3, x:x + 16] = gold
        return frame

    @staticmethod
    def _bag(row, shared):
        words = Words([(row, 1200, 507), ("今日可赠送:" + shared, 1190, 537),
                       ("请选择要赠送的礼物", 1178, 664)])
        reader = object.__new__(GiftReader)
        found = (Tile(73, True, True, "purple"),)
        with patch("src.daily_gift_reader.tiles", return_value=found):
            return GiftReader._bag(reader, TestGiftBagCounts._frame(), words, A_FU, 2)

    def test_bonus_is_deducted_from_displayed_remaining(self):
        valid = [
            ("3/3(+0)", "12", 3),
            ("3/3（+0）", "12", 3),
            ("1/3", "12", 1),
            ("3/3(+1)", "12", 2),
            ("3/3 (+1)", "12", 2),
            ("1/3(+1)", "9", 0),
            ("1/3（+1）", "9", 0),
            ("1/3 (+1)", "9", 0),
            ("1/3 (+1)", "0", 0),
            ("3/3(+1)", "0", 2),
        ]
        for row, shared, left in valid:
            with self.subTest(row=row, shared=shared):
                counts = Counts(left, int(shared))
                tiles_left = (Tile(73, True, True, "purple"),) if counts.left and counts.shared else ()
                self.assertEqual(self._bag(row, shared),
                                 Page("bag", A_FU, 2, counts, tiles_left))

    def test_unreadable_or_out_of_range_rows_stay_unknown(self):
        unknown = [
            "4/3(+1)", "4/3(+0)", "0/3(+1)", "3/30(+0)", "1/4(+0)", "1/3(+2)",
            "1/3(+D)", "1/3(+", "1/3(", "1/3(+1", "1/3(+1))", "1/3(+1)x",
            "1/3()", "-1/3(+0)",
        ]
        for row in unknown:
            with self.subTest(row=row):
                self.assertIsNone(self._bag(row, "12"))


class ProfileOcrReader(GiftReader):
    """A scripted OCR result for profile page logic; no engine is involved."""

    def __init__(self, tokens, *, fallback=(), level=1):
        self.tokens = tuple(tokens)
        self.fallback = tuple(fallback)
        self.level = level
        self.wanted = ()

    def words(self, image, x, y, right, bottom, threshold=.83, scale=1.0):
        if (x, y, right, bottom) == (0, 0, 1280, 720):
            return list(self.tokens if threshold >= self.PROFILE_STRICT_THRESHOLD else self.fallback)
        if x == 410 and y == 194 and right == 501 and bottom == 278:
            return [] if self.level is None else [(str(self.level), 51, 40)]
        return []


def profile_tokens(*, main="咯噔队长", header="咯瞪队长", level_label="默契等级", gift="赠礼"):
    tokens = []
    if main:
        tokens.append((main, 270, 216))
    if header:
        tokens.append((header, 125, 52))
    if level_label:
        tokens.append((level_label, 454, 182))
    if gift:
        tokens.append((gift, 562, 162))
    return tokens


class TestGiftProfileRecognition(TestCase):
    def test_small_header_shape_confusion_does_not_veto_confirmed_main_name(self):
        reader = ProfileOcrReader(profile_tokens(main="咯噔队长", header="咯瞪队长"))
        self.assertEqual(reader.read(None), Page("profile", "咯噔队长", 1))

    def test_header_plainly_naming_another_partner_still_rejects_profile(self):
        reader = ProfileOcrReader(profile_tokens(main="咯噔队长", header="阿芙"))
        self.assertIsNone(reader.read(None))

    def test_missing_main_name_is_not_replaced_by_the_corner_header(self):
        reader = ProfileOcrReader(profile_tokens(main=None, header="咯噔队长"))
        self.assertIsNone(reader.read(None))

    def test_missing_level_or_level_label_rejects_profile(self):
        self.assertIsNone(ProfileOcrReader(profile_tokens(), level=None).read(None))
        self.assertIsNone(ProfileOcrReader(profile_tokens(level_label=None)).read(None))

    def test_gift_context_is_still_required_below_max_level(self):
        self.assertIsNone(ProfileOcrReader(profile_tokens(gift=None), level=1).read(None))
        self.assertEqual(ProfileOcrReader(profile_tokens(gift=None, header="咯噔队长"), level=10).read(None),
                         Page("profile", "咯噔队长", 10))


class TestGiftFlow(TestCase):
    def test_bag_close_accepts_either_reader_on_one_frame(self):
        from src.daily_rewards import RewardsError
        expected = Page("bag", A_FU, 5, Counts(0, 6))
        changed = replace(expected, level=4, counts=Counts(0, 5))
        wrong = replace(expected, name=FA_SO)
        other = Page("selected", A_FU)
        for local, full, allow in [(changed,None,True),(None,changed,True),
                                  (wrong,expected,True),(None,None,False),
                                  (wrong,wrong,False),(other,None,False)]:
            w = FakeGiftWorld([person(A_FU, [])])
            w.read_bag = Mock(return_value=local)
            w.read = Mock(return_value=full)
            w.runner._capture = Mock(return_value=w.image)
            w.runner._see = Mock(return_value=Page("world"))
            if allow:
                w.runner._leave(expected)
                self.assertEqual(w.actions,[(1231,41)])
            else:
                with self.assertRaises(RewardsError):
                    w.runner._leave(expected)
                self.assertFalse(w.actions)
            self.assertEqual(w.runner._capture.call_count, 1 if allow else 3)
            if local == changed:
                w.read.assert_not_called()
            else:
                self.assertIs(w.read.call_args.args[0], w.read_bag.call_args.args[0])

    def test_close_retries_observation_not_click(self):
        w = FakeGiftWorld([person(A_FU, [])])
        w.runner._can_close_gift = Mock(side_effect=[False, True])
        w.runner._see = Mock(return_value=Page("world"))
        w.runner._leave(Page("bag", A_FU))
        self.assertEqual(w.actions, [(1231,41)])

    def test_late_liked_stock_prevents_restock_even_when_other_gifts_allowed(self):
        from src.daily_gift_reader import GiftReader
        w = FakeGiftWorld([person(A_FU, [tile(73, A, owned=3)])])
        w.place = "bag"
        full = w.read()
        empty = replace(full, tiles=())
        runner = w.runner
        runner.value = gift_rules.normalize_config(config(**{
            gift_rules.LIKE_ONLY: False, gift_rules.BUY: True}))
        runner.reader = GiftReader(templates=Mock())
        runner.reader.read_bag = Mock(return_value=full)
        with (patch.object(runner, "_click"), patch.object(runner, "_click_gift_row"),
              patch.object(runner, "_see", side_effect=[VISITOR, empty])):
            checked = runner._enter_bag(full, A_FU)
        self.assertEqual(checked, full)
        self.assertTrue(runner._recipient(A_FU, checked).liked_owned)
        runner._verified_bag = empty
        decision, recipient, recovered = next(runner._decisions(runner.value))
        self.assertEqual(recovered, full)
        self.assertTrue(recipient.liked_owned)
        runner.reader = w
        self.assertIsNone(runner._serve(decision, recipient, runner.value, recovered))
        self.assertEqual(w.sent, [(A_FU, A, 3)])
        self.assertFalse(w.buys)

    def test_bag_observation_falls_back_both_ways(self):
        from src.daily_gift_reader import GiftReader
        w = FakeGiftWorld([person(A_FU, [])])
        reader = GiftReader(templates=Mock())
        w.runner.reader = reader
        reader.world = Mock(return_value=False)
        expected = Page("bag", A_FU, 5, Counts(0, 6))
        reader.read_bag = Mock(return_value=None)
        reader.read = Mock(return_value=expected)
        self.assertEqual(w.runner._see("bag"),expected)
        reader.read_bag.return_value = expected
        reader.read.return_value = None
        self.assertEqual(w.runner._observe_current(),expected)
        self.assertEqual(w.runner._see("bag","visitor"),expected)

    def test_return_reward_needs_verified_bag_and_never_resends(self):
        class RewardWorld(FakeGiftWorld):
            def read(self, frame=None, wanted=None):
                if self.place == "bad_counts":
                    return Page("bag", A_FU, 2, Counts(3, 12))
                if self.place == "gift_dialog":
                    return Page("gift_dialog", A_FU, 2, button=(1231, 41))
                return super().read(frame, wanted)

            def _do_click(self, x, y):
                if (x, y) == GIFT_BUTTON:
                    super()._do_click(x, y)
                    self.place = self.layers.pop(0)
                elif ((self.place == "return_reward" and (x, y) == (640, 661))
                      or (self.place == "gift_dialog" and (x, y) == (1231, 41))):
                    self.place = self.layers.pop(0)
                else:
                    super()._do_click(x, y)

        for layers in (["return_reward"], ["return_reward", "gift_dialog"],
                       ["gift_dialog", "return_reward"], ["return_reward", "return_reward"],
                       ["return_reward", "bad_counts"]):
            with self.subTest(layers=layers):
                world = RewardWorld([person(A_FU, [tile(73, A, liked=True, owned=3)])])
                failed = "bad_counts" in layers or layers.count("return_reward") > 1
                world.layers = layers + ["bag"]
                result = world.runner.run(config())
                self.assertEqual(result.success, not failed, result.report)
                self.assertEqual(world.actions.count(GIFT_BUTTON), 1)
                self.assertEqual(world.actions.count((640, 661)), 1)
                self.assertEqual(bool(world.runner.pending), failed)
                self.assertEqual(world.runner.sent, 0 if failed else 3)

    def test_ordered_only_stops_at_each_match_and_reuses_bag(self):
        names = ["摩戈", "边沁", "厄什栗", "阿芙", "汀思黎", "馨西亚二世"]
        targets = names[::2] + names[-1:]
        world = FakeGiftWorld([person(n, [tile(73, A, liked=True, owned=3)]) for n in names])
        result = world.runner.run(config(**{gift_rules.ONLY: targets, gift_rules.BUY: False}))
        self.assertTrue(result.success, result.report)
        self.assertEqual([n for n, _, _ in world.sent], targets)
        moves = [a for a in world.actions if a in (SW, CLICK_BAG, "e", "q")]
        self.assertEqual(moves, [a for i in (0, 2, 4, 5)
                                 for a in [SW, *(["e"] * i), CLICK_BAG]])

    def test_ordered_only_skips_missing_completed_and_excluded(self):
        world = FakeGiftWorld([person(A_FU, received=3, shared=9),
                               person(FA_SO, [tile(73, A, liked=True, owned=3)], shared=9)])
        result = world.runner.run(config(**{gift_rules.ONLY: [FA_SO, A_FU, "摩戈", "边沁"],
                                            gift_rules.ORDER: ["摩戈", A_FU], gift_rules.SKIP: ["边沁"],
                                            gift_rules.BUY: False}))
        self.assertTrue(result.success, result.report)
        self.assertEqual(world.sent, [(FA_SO, A, 3)])
        self.assertEqual(world.actions.count(SW), 3)
        self.assertEqual(world.actions.count(CLICK_BAG), 2)

    def test_dialogue_retry_only_on_continuous_talk(self):
        from src.daily_rewards import RewardsError
        for mode, presses in (("normal",1),("lost",2),("blocked",2),
                              ("unknown",1),("changed",1),("late",1),("focus",1)):
            with self.subTest(mode=mode):
                w = FakeGiftWorld([person(A_FU, [])])
                def read(frame):
                    n = w.actions.count("f")
                    if mode == "normal" or (mode == "lost" and n == 2) or (
                            mode == "late" and w.time >= 4):
                        return Page("visitor", A_FU, 2)
                    if w.time == 1 and mode in ("unknown","changed"):
                        return None if mode == "unknown" else Page("interact")
                    return Page("talk")
                w.read = read
                w._do_press = lambda key: None
                w.time = 0
                if mode == "focus":
                    w.foreground = lambda: w.time < 3
                if mode in ("normal","lost","late"):
                    self.assertEqual(w.runner._start_dialogue().kind,"visitor")
                else:
                    with self.assertRaises(RewardsError):
                        w.runner._start_dialogue()
                self.assertEqual(w.actions.count("f"), presses)

    def test_interact_scroll_reaches_talk_and_bag(self):
        class InteractionWorld(FakeGiftWorld):
            def read(self, frame=None, wanted=None):
                if self.place in ("interact", "talk"):
                    return Page(self.place)
                return super().read(frame, wanted)

            def _do_click(self, x, y):
                if self.place == "profile" and (x, y) == CLICK_BAG:
                    self.place = "interact"
                else:
                    super()._do_click(x, y)

            def scroll(self, x, y, count):
                super().scroll(x, y, count)
                self.place = "talk"

        world = InteractionWorld([person(A_FU, [tile(73, A, liked=True, owned=2)], shared=12)])
        result = world.runner.run(config())
        self.assertTrue(result.success, result.report)
        self.assertIn((720, 351, -1), world.actions)
        self.assertEqual(world.sent, [(A_FU, A, 2)])

    def test_owned_liked_gifts_are_sent_by_rule_and_receipt_is_checked(self):
        world = FakeGiftWorld([person(A_FU, [tile(73, A, liked=True, owned=2), tile(137, B, liked=False, owned=2)],
                                         shared=12)])
        result = world.runner.run(config())
        self.assertTrue(result.success, result.report)
        self.assertEqual(world.sent, [(A_FU, A, 2)])
        self.assertEqual(world.people[0]["shared"], 10)
        self.assertEqual(world.buys, [])
        self.assertFalse(world.ledger.snapshot().blocked)
        self.assertEqual(world.runner.sent, 2)
        self.assertEqual(world.runner.pending, "")
        self.assertEqual(world.place, "world")
        self.assertTrue(result.returned_home)

    def test_tier_never_falls_back_across_colours(self):
        for pref,expected in [("cheap",A),("affinity",B)]:
            w = FakeGiftWorld([person(A_FU,[tile(73,C,tier="unknown"),
                    tile(137,A,owned=1,tier="purple"),tile(200,B,owned=1,tier="gold")])])
            result = w.runner.run(config(**{gift_rules.PREFERENCE:pref,gift_rules.BUY:False,
                                            gift_rules.LIKE_ONLY:False}))
            self.assertTrue(result.success,result.report)
            self.assertEqual(w.sent,[(A_FU,expected,1)])
            self.assertFalse(w.buys)

    def test_daily_limit_resets_at_four_and_counts_previous_runs(self):
        from datetime import datetime
        from types import SimpleNamespace
        from src.daily_gifts import _daily_purchases
        now = datetime.fromisoformat("2026-12-30T04:30:00+08:00").timestamp()
        row = dict(kind="gift_purchase", phase="dispatched", detail=dict(price=10000,amount=1),
                   dispatched_at="2026-12-30T04:00:00+08:00")
        old = dict(row, dispatched_at="2026-12-30T03:59:59+08:00")
        snap=SimpleNamespace(archives=[old]+[row]*12)
        self.assertEqual(_daily_purchases(snap,now),12)
        self.assertEqual(_daily_purchases(snap,now+86400),0)

    def test_previous_run_does_not_reduce_current_run_coin_budget(self):
        name, label = "菲斯", "花边杂志"
        who = person(name, [tile(73, C, liked=False)])
        who["likes"].add(label)
        world = FakeGiftWorld([who], [dict(name=label, price=2000, owned=0,
                                           point=(370, 270))], coins=50000)
        record = world.ledger.begin(kind="gift_purchase", group=GIFT_GROUP,
                                    detail=dict(price=10000, amount=1))
        world.ledger.mark_dispatched(record["id"])
        world.ledger.settle(record["id"])
        result = world.runner.run(config(**{gift_rules.ONLY: [name], gift_rules.LIMIT: 4000}))
        self.assertTrue(result.success, result.report)
        self.assertEqual(world.buys, [(label, 2000)] * 2)
        self.assertEqual(world.runner.spent, 4000)

    def test_gold_only_buys_within_daily_limit(self):
        name,label="汀思黎","袖珍液银卡尺"
        who = person(name,[tile(73,A,owned=3),tile(137,label,owned=0,tier="gold")])
        w=FakeGiftWorld([who],[dict(name=label,price=10000,owned=0,point=(370,270))],coins=200000)
        for i in range(11):
            rec=w.ledger.begin(kind="gift_purchase",group=GIFT_GROUP,detail=dict(price=10000,amount=1))
            w.ledger.mark_dispatched(rec["id"])
            w.ledger.settle(rec["id"])
        result=w.runner.run(config(**{gift_rules.ONLY:[name],gift_rules.PREFERENCE:"affinity",
                                      gift_rules.LIMIT:30000}))
        self.assertTrue(result.success,result.report)
        self.assertEqual(w.buys,[(label,10000)])
        self.assertEqual(w.sent,[(name,label,1)])

    def test_empty_liked_inventory_uses_verified_exchange_candidates(self):
        for name,label in (("厄什栗","《科学前沿（合订本）》"),("汀思黎","大耳兔奶糖"),
                           ("馨西亚二世","自律机械猫咪玩偶"),("菲斯","花边杂志")):
            with self.subTest(name=name):
                who = person(name,[tile(73,C,liked=False)],received=1,shared=7)
                who["likes"].add(label)
                goods = [{"name":label,"price":2000,"owned":0,"point":(370,270)}]
                w = FakeGiftWorld([who],goods,coins=5000)
                result = w.runner.run(config(**{gift_rules.ONLY:[name],gift_rules.LIMIT:4000,
                                                gift_rules.PREFERENCE:gift_rules.PREFER_CHEAP}))
                self.assertTrue(result.success,result.report)
                self.assertEqual(w.buys,[(label,2000)]*2)
                self.assertEqual(w.sent,[(name,label,2)])
                self.assertEqual(w.coins,1000)
                self.assertFalse(w.ledger.snapshot().blocked)

    def test_empty_liked_inventory_rejects_wrong_price_name_or_permission(self):
        for label,price,buy,limit in (("花边杂志",3000,True,6000),("花边杂志",2000,False,6000),
                                     ("花边杂志",10000,True,20000),("花边杂纸",2000,True,6000)):
            w=FakeGiftWorld([person("菲斯",[tile(73,C,liked=False)])],
                            [{"name":label,"price":price,"owned":0,"point":(370,270)}])
            w.runner.run(config(**{gift_rules.ONLY:["菲斯"],gift_rules.BUY:buy,gift_rules.LIMIT:limit}))
            self.assertFalse(w.buys or w.sent)

    def test_shortfall_buys_same_kind_twice_when_cheaper_basket_wins(self):
        people = [person(A_FU, [tile(73, A, liked=True, owned=1)], shared=12)]
        goods = [{"name": A, "price": 2000, "owned": 1, "point": (370, 270)},
                 {"name": B, "price": 2000, "owned": 0, "point": (500, 270)}]
        world = FakeGiftWorld(people, goods, coins=6000)
        result = world.runner.run(config(**{gift_rules.BUY: True, gift_rules.RESERVE: 1500,
                                            gift_rules.LIMIT: 4000}))
        self.assertTrue(result.success, result.report)
        # Owned A is sent first, then two more A units are bought and sent.
        self.assertEqual(world.sent, [(A_FU, A, 1), (A_FU, A, 2)])
        self.assertEqual(world.buys, [(A, 2000), (A, 2000)])
        self.assertEqual(world.coins, 6000 - 4000)
        self.assertEqual(world.people[0]["shared"], 9)
        self.assertEqual(world.runner.spent, 4000)
        # reserve 1500 still holds, and both purchases were individually settled.
        self.assertGreaterEqual(world.coins, 1500)
        self.assertFalse(world.ledger.snapshot().blocked)

    def test_two_partners_each_send_their_own_liked_kind(self):
        people = [person(A_FU, [tile(73, A, liked=True, owned=1)], shared=12),
                  person(FA_SO, [tile(73, B, liked=True, owned=1)], shared=12)]
        goods = [{"name": A, "price": 2000, "owned": 1, "point": (370, 270)},
                 {"name": B, "price": 2000, "owned": 0, "point": (500, 270)},
                 {"name": C, "price": 10, "owned": 0, "point": (630, 270)}]
        world = FakeGiftWorld(people, goods, coins=5000)
        result = world.runner.run(config(**{gift_rules.BUY: True, gift_rules.ONLY: [],
                                            gift_rules.PEOPLE: 2, gift_rules.EACH: 1}))
        self.assertTrue(result.success, result.report)
        self.assertEqual(world.sent, [(A_FU, A, 1), (FA_SO, B, 1)])
        self.assertEqual(world.buys, [])
        self.assertEqual(world.coins, 5000)
        self.assertEqual(world.runner.spent, 0)
        self.assertEqual([p["shared"] for p in world.people], [10, 10])
        self.assertEqual(world.runner.shared_left, 10)
        self.assertFalse(world.ledger.snapshot().blocked)

    def test_budget_too_small_for_any_buy_falls_back_to_unliked_only_when_allowed(self):
        people = [person(A_FU, [tile(73, A, liked=True, owned=1), tile(137, C, liked=False, owned=3)], shared=12)]
        goods = [{"name": A, "price": 2000, "owned": 1, "point": (370, 270)}]
        world = FakeGiftWorld(people, goods, coins=1200)
        result = world.runner.run(config(**{gift_rules.LIKE_ONLY: False, gift_rules.BUY: True,
                                            gift_rules.RESERVE: 500}))
        self.assertTrue(result.success, result.report)
        self.assertEqual(world.sent, [(A_FU, A, 1), (A_FU, C, 2)])
        self.assertEqual(world.buys, [])
        self.assertGreaterEqual(world.coins, 500)
        # Same budget with the default liked-only rule sends the liked one only.
        people = [person(A_FU, [tile(73, A, liked=True, owned=1), tile(137, C, liked=False, owned=3)], shared=12)]
        strict = FakeGiftWorld(people, goods, coins=1200)
        result = strict.runner.run(config(**{gift_rules.LIKE_ONLY: True, gift_rules.BUY: True,
                                             gift_rules.RESERVE: 500}))
        self.assertTrue(result.success, result.report)
        self.assertEqual(strict.sent, [(A_FU, A, 1)])
        self.assertEqual(strict.runner.short, True)
        self.assertEqual(strict.buys, [])

    def test_purchase_without_receipt_stays_pending_and_is_not_retried(self):
        people = [person(A_FU, [tile(73, A, liked=True, owned=1)], shared=12)]
        goods = [{"name": A, "price": 2000, "owned": 1, "point": (370, 270)}]
        world = FakeGiftWorld(people, goods, coins=4000)
        world.ignore_buy_once = True
        first = world.runner.run(config(**{gift_rules.BUY: True}))
        self.assertEqual(first.status, "blocked")
        self.assertFalse(first.success)
        self.assertEqual(world.sent, [(A_FU, A, 1)])
        self.assertEqual(len(world.buys), 0)
        self.assertTrue(world.runner.pending)
        records = world.ledger.snapshot().blocking_for(GIFT_GROUP)
        self.assertEqual([(r["id"], r["kind"]) for r in records], [(world.runner.pending.strip(), "gift_purchase")])
        clicks_before = len(world.actions)
        second = world.runner.run(config(**{gift_rules.BUY: True}))
        self.assertEqual(second.status, "blocked")
        self.assertEqual(len(world.actions), clicks_before)  # fail closed before any input
        self.assertEqual(world.sent, [(A_FU, A, 1)])
        self.assertEqual(len(world.buys), 0)

    def test_gift_without_receipt_stays_pending_and_is_not_sent_again(self):
        world = FakeGiftWorld([person(A_FU, [tile(73, A, liked=True, owned=2)], shared=12)])
        world.ignore_send_once = True
        first = world.runner.run(config())
        self.assertEqual(first.status, "blocked")
        self.assertEqual(world.sent, [])
        self.assertEqual(world.people[0]["received"], 0)
        self.assertEqual(world.actions.count(GIFT_BUTTON), 1)
        self.assertEqual(world.place, "world")
        self.assertTrue(first.returned_home)
        record_id = world.runner.pending.strip()
        self.assertTrue(record_id)
        self.assertEqual([(r["id"], r["kind"]) for r in world.ledger.snapshot().blocking_for(GIFT_GROUP)],
                         [(record_id, "partner_gift")])
        clicks_before = len(world.actions)
        second = world.runner.run(config())
        self.assertEqual(second.status, "blocked")
        self.assertEqual(len(world.actions), clicks_before)
        self.assertEqual(world.sent, [])

    def test_bonus_row_settles_after_shared_drop_and_never_spends_the_bonus(self):
        world = BonusGiftWorld([person(A_FU, [tile(73, A, liked=True, owned=3)], shared=12)], bonus=1)
        result = world.runner.run(config())
        self.assertTrue(result.success, result.report)
        self.assertEqual(world.sent, [(A_FU, A, 3)])
        self.assertEqual(world.people[0]["received"], 3)
        self.assertEqual(world.people[0]["shared"], 9)
        self.assertEqual(world.people[0]["bonus"], 1)
        self.assertEqual(world.actions.count(GIFT_BUTTON), 1)
        self.assertEqual(world.runner.sent, 3)
        self.assertEqual(world.runner.pending, "")
        self.assertFalse(world.ledger.snapshot().blocked)

    def test_existing_or_new_bonus_never_increases_the_gifts_sent(self):
        cases = [
            # label, received, bonus before, shared, sent, shared after, bonus granted after send
            ("bonus already shown", 1, 1, 12, 2, 10, 0),
            ("bonus granted after send", 0, 0, 12, 3, 9, 1),
            ("shared limit below ordinary allowance", 1, 1, 1, 1, 0, 0),
        ]
        for label, received, bonus_before, shared, expected_sent, shared_after, grant in cases:
            with self.subTest(case=label):
                member = person(A_FU, [tile(73, A, liked=True, owned=3)],
                                received=received, shared=shared)
                if bonus_before:
                    member["bonus"] = bonus_before
                world = BonusGiftWorld([member], bonus=grant)
                result = world.runner.run(config())
                self.assertTrue(result.success, result.report)
                self.assertEqual(world.sent, [(A_FU, A, expected_sent)])
                self.assertEqual(world.people[0]["received"], received + expected_sent)
                self.assertEqual(world.people[0]["shared"], shared_after)
                self.assertEqual(world.people[0]["bonus"], bonus_before + grant)
                self.assertEqual(world.actions.count(GIFT_BUTTON), 1)
                self.assertEqual(world.runner.sent, expected_sent)
                self.assertEqual(world.runner.pending, "")
                self.assertFalse(world.ledger.snapshot().blocked)

    def test_bonus_row_with_unchanged_or_wrong_shared_drop_stays_pending(self):
        for label, charge in (("unchanged", 0), ("undercharged", 2), ("overcharged", 4)):
            with self.subTest(case=label):
                world = BonusGiftWorld([person(A_FU, [tile(73, A, liked=True, owned=3)], shared=12)],
                                       bonus=1, charge=charge)
                result = world.runner.run(config())
                self.assertEqual(result.status, "blocked")
                self.assertFalse(result.success)
                self.assertEqual(world.people[0]["received"], 3)
                self.assertEqual(world.people[0]["shared"], 12 - charge)
                self.assertTrue(world.runner.pending)
                self.assertEqual(world.runner.sent, 0)
                self.assertEqual(world.actions.count(GIFT_BUTTON), 1)
                records = world.ledger.snapshot().blocking_for(GIFT_GROUP)
                self.assertEqual([(r["id"], r["kind"]) for r in records],
                                 [(world.runner.pending.strip(), "partner_gift")])
                clicks_before = len(world.actions)
                again = world.runner.run(config())
                self.assertEqual(again.status, "blocked")
                self.assertEqual(len(world.actions), clicks_before)


class TestGiftCleanup(TestCase):
    def test_profile_timeout_leaves_the_open_profile_and_keeps_original_reason(self):
        class UnreadableProfile(FakeGiftWorld):
            def read(self, frame=None, wanted=None):
                if self.place == "profile":
                    return None
                return super().read(frame, wanted)

        world = UnreadableProfile([person(A_FU, [tile(73, A, liked=True, owned=2)], shared=12)])
        result = world.runner.run(config())
        self.assertEqual(result.status, "blocked")
        self.assertFalse(result.success)
        self.assertEqual(result.reasons["gifts"],
                         "未能核实页面或结果（profile / locked），已停止。")
        self.assertEqual(world.place, "menu")
        self.assertTrue(result.returned_home)
        self.assertEqual(world.actions[-1], "esc")
        self.assertEqual(world.sent, [])
        self.assertEqual(world.buys, [])
        self.assertEqual(world.runner.pending, "")
        self.assertFalse(any("清场未确认" in note for note in result.notes))

    def test_cleanup_failure_is_noted_without_replacing_the_original_error(self):
        class StuckWrongVisitor(FakeGiftWorld):
            def read(self, frame=None, wanted=None):
                page = super().read(frame, wanted)
                if self.place == "visitor":
                    return Page("visitor", FA_SO, self.people[0]["level"], button=(970, 475))
                return page

            def _do_click(self, x, y):
                if self.place == "visitor":
                    return
                super()._do_click(x, y)

        world = StuckWrongVisitor([person(A_FU, [tile(73, A, liked=True, owned=2)], shared=12)])
        result = world.runner.run(config())
        original = "访客页面与同谋档案不一致，已停止。"
        self.assertEqual(result.status, "blocked")
        self.assertFalse(result.success)
        self.assertEqual(result.reasons["gifts"], original)
        self.assertFalse(result.returned_home)
        self.assertEqual(world.place, "visitor")
        self.assertTrue(any("清场未确认" in note for note in result.notes), result.notes)
        self.assertIn(original, result.report)
        self.assertIn("清场未确认", result.report)
        self.assertEqual(world.sent, [])
        self.assertEqual(world.buys, [])
        self.assertEqual(world.runner.pending, "")
        self.assertFalse(world.ledger.snapshot().blocked)

    def test_cleanup_does_not_confirm_home_from_a_stale_observation(self):
        world = FakeGiftWorld([person(A_FU, [tile(73, A, liked=True, owned=2)], shared=12)],
                              start="world")
        runner = world.runner

        def unreadable():
            raise RewardsError("清场时未能确认当前页面。")

        original_recover = runner._recover_home
        before_cleanup = []

        def recover():
            before_cleanup.append(len(world.actions))
            return original_recover()

        runner._observe_current = unreadable
        runner._recover_home = recover
        result = world.runner.run(config())
        self.assertEqual(result.status, "completed")
        self.assertTrue(result.success)
        self.assertEqual(world.place, "world")
        self.assertFalse(result.returned_home)
        self.assertTrue(any("清场未确认" in note for note in result.notes), result.notes)
        self.assertEqual(len(before_cleanup), 1)
        self.assertEqual(len(world.actions), before_cleanup[0])

    def test_stop_and_foreground_loss_do_not_spend_or_leave_pending(self):
        class StopAfterRoster(FakeGiftWorld):
            def _do_click(self, x, y):
                super()._do_click(x, y)
                if (x, y) == SW:
                    self.stop_now = True
            stop_now = False

            def stopped(self):
                return self.stop_now

        world = StopAfterRoster([person(A_FU, [tile(73, A, liked=True, owned=2)], shared=12)])
        result = world.runner.run(config())
        self.assertEqual(result.status, "stopped")
        self.assertFalse(result.success)
        self.assertEqual(world.sent, [])
        self.assertEqual(world.runner.pending, "")
        self.assertFalse(world.ledger.snapshot().blocking_for(GIFT_GROUP))
        self.assertNotIn(CLICK_BAG, world.actions)

        class LoseFocus(FakeGiftWorld):
            def _do_click(self, x, y):
                super()._do_click(x, y)
                if (x, y) == CLICK_BAG:
                    self.focus = False
            focus = True

            def foreground(self):
                return self.focus

        world = LoseFocus([person(A_FU, [tile(73, A, liked=True, owned=2)], shared=12)])
        result = world.runner.run(config())
        self.assertEqual(result.status, "stopped")
        self.assertEqual(world.sent, [])
        self.assertEqual(world.runner.pending, "")
        self.assertFalse(world.ledger.snapshot().blocking_for(GIFT_GROUP))
        self.assertEqual(world.actions[-1], CLICK_BAG)

    def test_disabled_read_only_and_invalid_config_send_nothing(self):
        for patch, status in (({gift_rules.ENABLED: False}, "not_applicable"),
                              ({"read_only": True}, "not_applicable"),
                              ({gift_rules.PEOPLE: 9}, "blocked")):
            world = FakeGiftWorld([person(A_FU, [tile(73, A, liked=True, owned=2)], shared=12)])
            result = world.runner.run(config(**patch))
            self.assertEqual(result.status, status, result.report)
            self.assertFalse(result.success)
            self.assertEqual(world.actions, [])

    def test_order_people_quota_and_skip_choose_who_is_served(self):
        def people():
            return [person(A_FU, [tile(73, A, liked=True, owned=2)], shared=12),
                    person(FA_SO, [tile(73, B, liked=True, owned=2)], shared=12)]
        world_who = FakeGiftWorld(people(), coins=5000)
        result = world_who.runner.run(config(**{gift_rules.ONLY: [], gift_rules.PEOPLE: 1,
                                                gift_rules.ORDER: [FA_SO]}))
        self.assertTrue(result.success, result.report)
        self.assertEqual(world_who.sent, [(FA_SO, B, 2)])
        self.assertEqual(world_who.people[0]["received"], 0)
        self.assertEqual(world_who.people[1]["received"], 2)  # only two owned liked, no budget problem

        world_skip = FakeGiftWorld(people(), coins=5000)
        result = world_skip.runner.run(config(**{gift_rules.ONLY: [], gift_rules.PEOPLE: 2,
                                                 gift_rules.SKIP: [FA_SO], gift_rules.ORDER: [FA_SO, A_FU]}))
        self.assertTrue(result.success, result.report)
        self.assertTrue(all(n == A_FU for n, _, _ in world_skip.sent))
        self.assertEqual(world_skip.people[1]["received"], 0)
        self.assertFalse(any("默契已满级" in n for n in world_skip.runner.report.notes))

    def test_shared_counter_bounds_the_walk(self):
        world = FakeGiftWorld([person(A_FU, [tile(73, A, liked=True, owned=3)], shared=1)], coins=5000)
        result = world.runner.run(config())
        self.assertTrue(result.success, result.report)
        self.assertEqual(world.sent, [(A_FU, A, 1)])
        self.assertEqual(world.people[0]["shared"], 0)
        self.assertEqual(world.runner.shared_left, 0)
        self.assertEqual(world.people[0]["received"], 1)
        self.assertEqual(len(world.buys), 0)

    def test_roster_walk_recovers_order_from_a_middle_slot(self):
        ku = "库拉蒂"
        world = FakeGiftWorld([
            person(A_FU, [tile(73, A, liked=True, owned=1)], shared=12),
            person(FA_SO, [tile(73, C, liked=True, owned=1)], shared=12),
            person(ku, [tile(73, B, liked=True, owned=1)], shared=12),
        ], coins=5000, open_index=2)
        result = world.runner.run(config(**{gift_rules.ONLY: [], gift_rules.PEOPLE: 1,
                                            gift_rules.EACH: 1}))
        self.assertTrue(result.success, result.report)
        # Roster order starts at 阿芙 even though the panel opened on the last slot.
        self.assertEqual(world.sent, [(A_FU, A, 1)])
        self.assertEqual([p["received"] for p in world.people], [1, 0, 0])
        self.assertFalse(world.ledger.snapshot().blocked)

    def test_shared_reading_of_four_limits_two_partners_and_zero_blocks_all(self):
        def people(shared):
            return [person(A_FU, [tile(73, A, liked=True, owned=3)], shared=shared),
                    person(FA_SO, [tile(73, B, liked=True, owned=3)], shared=shared)]

        world = FakeGiftWorld(people(4), coins=5000)
        result = world.runner.run(config(**{gift_rules.ONLY: [], gift_rules.PEOPLE: 2,
                                            gift_rules.EACH: 3}))
        self.assertTrue(result.success, result.report)
        # Shared 4 leaves three gifts for the first partner and just one for the next.
        self.assertEqual(world.sent, [(A_FU, A, 3), (FA_SO, B, 1)])
        self.assertEqual([p["shared"] for p in world.people], [0, 0])
        self.assertEqual([p["received"] for p in world.people], [3, 1])
        self.assertEqual(world.runner.shared_left, 0)

        nobody = FakeGiftWorld(people(0), coins=5000)
        result = nobody.runner.run(config(**{gift_rules.ONLY: [], gift_rules.PEOPLE: 2,
                                             gift_rules.EACH: 3}))
        self.assertTrue(result.success, result.report)
        self.assertEqual(nobody.sent, [])
        self.assertEqual(nobody.runner.shared_left, 0)
        self.assertTrue(any("今日全员赠礼次数已用尽" in note for note in result.notes))

    def test_all_partners_have_two_disjoint_exchange_tiers(self):
        from src.daily_gifts import _EXCHANGE
        self.assertEqual(set(_EXCHANGE),set(gift_rules.NAMES))
        for purple,gold in _EXCHANGE.values():
            self.assertTrue(purple and gold)
        tiers=[{v for pair in _EXCHANGE.values() for v in pair[i]} for i in (0,1)]
        self.assertEqual([len(t) for t in tiers],[9,9])
        self.assertFalse(tiers[0] & tiers[1])

    def test_each_catalog_candidate_can_cover_one_missing_gift(self):
        from src.daily_gifts import _EXCHANGE
        for name,tiers in _EXCHANGE.items():
            for labels,tier,pref,price in zip(tiers,("purple","gold"),("cheap","affinity"),(2000,10000)):
                for label in labels:
                    with self.subTest(name=name,label=label):
                        who = person(name,[tile(73,"其他物品",liked=False,tier="unknown")],received=2,shared=1)
                        who["likes"].add(label)
                        goods=[dict(name=label,price=price,owned=0,point=(350,270))]
                        w=FakeGiftWorld([who],goods,coins=price)
                        result=w.runner.run(config(**{gift_rules.ONLY:[name],gift_rules.PREFERENCE:pref}))
                        self.assertTrue(result.success,result.report)
                        self.assertEqual(w.buys,[(label,price)])
                        self.assertEqual(w.sent,[(name,label,1)])
                        self.assertEqual(w.runner.shared_left,0)

    def test_shared_limit_after_owned_pass_cancels_earlier_gap(self):
        w=FakeGiftWorld([person(A_FU,[tile(73,A,owned=0)],shared=1),
                         person(FA_SO,[tile(73,B,owned=1)],shared=1)],
                        [dict(name="大耳兔奶糖",price=2000,owned=0,point=(310,240))])
        result=w.runner.run(config(**{gift_rules.ONLY:[A_FU,FA_SO],gift_rules.PEOPLE:2}))
        self.assertTrue(result.success,result.report)
        self.assertEqual(w.sent,[(FA_SO,B,1)])
        self.assertFalse(w.buys)
        self.assertNotIn((979,382),w.actions)

    def test_four_checked_before_one_shop_and_shared_stock_not_double_counted(self):
        names=["厄什栗","汀思黎","馨西亚二世","菲斯"]
        science,candy,mag="科学前沿(合订本)","大耳兔奶糖","花边杂志"
        labels=[science,candy,mag]
        class Batch(FakeGiftWorld):
            shared_inventory=True
            def _do_click(self,x,y):
                if self.place=="profile" and (x,y)==CLICK_BAG:
                    self.events.append(self.people[self.current]["name"])
                if self.place=="menu" and (x,y)==(979,382):
                    self.events.append("shop")
                super()._do_click(x,y)
        people=[person(name,[tile(73+64*i,label,liked=label in likes,owned=amount)
                            for i,(label,amount) in enumerate(zip(labels,[2,2,3]))])
                for name,likes in zip(names,[[science],[science,candy],[candy],[mag]])]
        goods=[dict(name=label,price=2000,owned=0,point=(310+i*100,240))
               for i,label in enumerate(labels)]
        w=Batch(people,goods,coins=30000)
        w.events=[]
        result=w.runner.run(config(**{gift_rules.ONLY:names,gift_rules.PEOPLE:4}))
        self.assertTrue(result.success,result.report)
        self.assertEqual(w.events,names+["shop"]+names[:3])
        self.assertEqual(len(w.buys),5)
        self.assertEqual([p["received"] for p in w.people],[3,3,3,3])
        self.assertEqual(w.runner.spent,10000)
        self.assertEqual(w.runner.shared_left,0)
        self.assertFalse(w.ledger.snapshot().blocked)

    def test_survey_failure_does_not_open_shop(self):
        class FailedVisit(FakeGiftWorld):
            def _do_click(self,x,y):
                if self.place=="profile" and (x,y)==CLICK_BAG and self.current==1:
                    raise RewardsError("second visit failed")
                super()._do_click(x,y)
        w=FailedVisit([person(A_FU,[tile(73,A,owned=1)]),person(FA_SO,[tile(73,B)])],
                      [dict(name=A,price=2000,owned=0,point=(310,240))])
        result=w.runner.run(config(**{gift_rules.ONLY:[A_FU,FA_SO],gift_rules.PEOPLE:2}))
        self.assertFalse(result.success)
        self.assertNotIn((979,382),w.actions)
        self.assertFalse(w.buys)

    def test_run_limit_is_shared_across_partners_and_respects_reserve(self):
        for limit, reserve, count in [(1999, 0, 0), (5999, 0, 2), (6000, 0, 3),
                                      (0, 0, 4), (8000, 8000, 1)]:
            with self.subTest(limit=limit, reserve=reserve):
                people = [person(A_FU, [tile(73, A, liked=True, owned=1)], shared=12),
                          person(FA_SO, [tile(73, B, liked=True, owned=1)], shared=12)]
                goods = [dict(name=A, price=2000, owned=1, point=(370, 270)),
                         dict(name=B, price=2000, owned=0, point=(500, 270))]
                world = FakeGiftWorld(people, goods, coins=10000)
                result = world.runner.run(config(**{
                    gift_rules.ONLY: [], gift_rules.PEOPLE: 2,
                    gift_rules.LIMIT: limit, gift_rules.RESERVE: reserve}))
                self.assertTrue(result.success, result.report)
                self.assertEqual(len(world.buys), count)
                self.assertEqual(world.coins, 10000 - 2000 * count)
                self.assertFalse(world.ledger.snapshot().blocked)

    def test_two_partners_buy_their_own_different_liked_kinds(self):
        people = [person(A_FU, [tile(73, A, liked=True, owned=1)], shared=12),
                  person(FA_SO, [tile(73, B, liked=True, owned=1)], shared=12)]
        goods = [{"name": A, "price": 2000, "owned": 1, "point": (370, 270)},
                 {"name": B, "price": 2000, "owned": 0, "point": (500, 270)},
                 {"name": C, "price": 10, "owned": 0, "point": (630, 270)}]
        world = FakeGiftWorld(people, goods, coins=10000)
        result = world.runner.run(config(**{gift_rules.BUY: True, gift_rules.ONLY: [],
                                            gift_rules.PEOPLE: 2}))
        self.assertTrue(result.success, result.report)
        self.assertEqual(world.sent, [(A_FU, A, 1), (FA_SO, B, 1), (A_FU, A, 2), (FA_SO, B, 2)])
        self.assertEqual(world.buys, [(A, 2000), (A, 2000), (B, 2000), (B, 2000)])
        self.assertEqual(world.coins, 10000 - 8000)
        self.assertEqual(world.runner.spent, 8000)
        self.assertEqual([p["shared"] for p in world.people], [6, 6])
        self.assertEqual([p["received"] for p in world.people], [3, 3])
        self.assertFalse(world.ledger.snapshot().blocked)


class TestGiftStartup(TestCase):
    """The first world check waits longer than in-flow page transitions."""

    def test_world_returning_after_ten_seconds_is_still_accepted(self):
        class SlowStartGiftWorld(FakeGiftWorld):
            def __init__(self, people, *, ready_at=12.0, **kwargs):
                super().__init__(people, **kwargs)
                self.place = "loading"
                self.ready_at = ready_at

            def sleep(self, seconds):
                super().sleep(seconds)
                if self.place == "loading" and self.time >= self.ready_at:
                    self.place = "world"

        world = SlowStartGiftWorld([person(A_FU, [tile(73, A, liked=True, owned=1)], shared=12)])
        result = world.runner.run(config())
        self.assertTrue(result.success, result.report)
        self.assertEqual(world.sent, [(A_FU, A, 1)])
        self.assertGreaterEqual(world.time, 12.0)

    def test_startup_timeout_remains_bounded_and_sends_no_input(self):
        class StuckLoadingGiftWorld(FakeGiftWorld):
            def __init__(self, people, **kwargs):
                super().__init__(people, **kwargs)
                self.place = "loading"

        world = StuckLoadingGiftWorld([person(A_FU, [tile(73, A, liked=True, owned=1)], shared=12)])
        result = world.runner.run(config())
        self.assertEqual(result.status, "blocked")
        self.assertFalse(result.success)
        self.assertEqual(result.reasons["gifts"], "未能核实页面或结果（world / menu），已停止。")
        self.assertEqual(world.actions, [])
        self.assertEqual(world.sent, [])
        self.assertFalse(world.ledger.snapshot().blocked)

    def test_already_open_menu_is_used_without_closing_it_first(self):
        world = FakeGiftWorld([person(A_FU, [tile(73, A, liked=True, owned=1)], shared=12)])
        world.place = "menu"
        result = world.runner.run(config())
        self.assertTrue(result.success, result.report)
        self.assertEqual(world.sent, [(A_FU, A, 1)])
        self.assertEqual(world.actions[0], SW)

from dataclasses import replace
NAME = A_FU
VISITOR = Page("visitor", NAME, 2, button=(970, 475))

from src.daily_gift_reader import parse_counts
class TestVisitorRecognition(TestCase):
    def test_mouse_uses_fresh_unique_label_without_keyboard_focus(self):
        from src.daily_rewards import RewardsError
        for y, exit_y in ((375, 475), (400, 450)):
            w = FakeGiftWorld([person(A_FU, [])])
            reader = w.runner.reader = GiftReader(templates=Mock())
            labels = [("默契等级", 1190, 110), (NAME, 1030, 153), ("离开", 970, exit_y)]
            if y == 375:
                labels.append(("更换访客", 980, 423))
            reader._level = Mock(return_value=2)
            gift = ("赠送礼物", 981, y + 2)
            reader.words = lambda frame, x, *args, **kw: [] if x else labels + targets
            targets = [("赠送礼物", 995, y)]
            page = reader.read(w.runner._capture(), visitor_menu=True)
            for targets in ([], [gift, gift], [("赠送礼物", 981, 430)]):
                with self.assertRaises(RewardsError):
                    w.runner._click_gift_row(page, NAME, 2)
                self.assertFalse(w.actions)
            targets = [gift]
            w.runner._click_gift_row(page, NAME, 2)
            self.assertEqual(w.actions, [(981, y + 2)])

    def test_visitor_strict_frame_key_fallback(self):
        reader = GiftReader(templates=Mock())
        frame = np.zeros((720, 1280, 3), np.uint8)
        labels = [("默契等级", 1190, 110), (NAME, 1030, 153), ("赠送礼物", 995, 375),
                  ("更换访客", 980, 423), ("离开", 970, 475)]
        key = [("F", 893, 375)]
        other = [("F", 893, 423)]

        def read(full, local, menu=labels, level=2):
            reader._level = Mock(return_value=level)
            def words(frame, x, y, right, bottom, **kw):
                if x == 865:
                    return local
                return menu + (full if kw.get("threshold") == .86 else key)
            reader.words = words
            return reader.read(frame)

        self.assertEqual(read(key, []), VISITOR)
        self.assertIsNone(read([], [("F",893,475)]))
        self.assertEqual(reader.read(frame, visitor_menu=True), replace(VISITOR,kind="visitor_menu", gift_point=(995, 375)))
        reader.words = lambda frame,x,*args,**kw: key if x == 872 else ([] if x == 865 else labels)
        self.assertEqual(reader.read(frame), VISITOR)
        self.assertEqual(read([], key), VISITOR)
        merged = labels[:-1] + [("日离开", 968, 474)]
        local_exit = [("离开", 982, 475)]
        self.assertEqual(read([], key + local_exit, merged), VISITOR)
        self.assertEqual(read(key, local_exit, labels[:-1]), VISITOR)
        self.assertIsNone(read([], local_exit, merged))
        self.assertIsNone(read(key, local_exit, labels[:3]))
        for bad in ([], [("日离开", 970, 475)], [("离开", 970, 450)], [("离开", 910, 475)]):
            self.assertIsNone(read(key, bad, merged))
        self.assertIsNone(read(key, [("离开", 970, 450)], labels))
        self.assertIsNone(read(key, local_exit * 2, merged))
        short = labels[:2] + [("赠送礼物", 995, 400), ("F", 893, 400)]
        self.assertEqual(read([], [("离开", 970, 450)], short), replace(VISITOR, button=(970, 450)))
        self.assertIsNone(read([], local_exit, short))
        self.assertIsNone(read(other, key))
        for full, local in [([], []), (other, []), (key, other), (key + other, []),
                            ([("F", 930, 375)], []), (key, key + other)]:
            self.assertIsNone(read(full, local))
        for i in range(len(labels)):
            self.assertIsNone(read(key, [], labels[:i] + labels[i+1:]))
        self.assertIsNone(read(key, [], level=None))

    def test_remaining_gifts_crop(self):
        reader = GiftReader(templates=Mock())
        frame = np.zeros((720, 1280, 3), np.uint8)
        frame[25:57, 1215:1247:6] = (105, 175, 205)
        shared = ("今日可赠送:3", 1196, 536)
        suffix = ("(+0)", 1228, 507)
        reader.words = Mock(return_value=[("0/3(+0)", 1205, 506)])
        page = reader._bag(frame, Words([shared, suffix]), "厄什栗", 4)
        self.assertEqual(page, Page("bag", "厄什栗", 4, Counts(0, 3)))
        reader.words.assert_called_once_with(frame, 1100, 490, 1260, 524, scale=3, threshold=.86)
        for n in range(4):
            reader.words.return_value = [(f"{n}/3", 1205, 506)]
            self.assertEqual(reader._gift_row(frame, Words([])), f"{n}/3")
        for bad in ([], [("2/3", 1200, 537)], [("2/3(+3)", 1200, 507)],
                    [("4/3", 1200, 507)], [("2/3", 1200, 507), ("3/3", 1200, 507)]):
            reader.words.return_value = bad
            self.assertIsNone(parse_counts(reader._gift_row(frame, Words([suffix])), "3"))
        reader.words.reset_mock()
        self.assertEqual(reader._gift_row(frame, Words([("1/3", 1200, 507)])), "1/3")
        self.assertEqual(parse_counts(reader._gift_row(frame, Words([("3/3(+1)", 1200, 507)])), "3"), Counts(2, 3))
        reader.words.assert_not_called()



    def test_split_counter_needs_matching_full_row(self):
        reader = GiftReader(templates=Mock())
        reader.words = Mock()
        for suffix, good in [("(+0)", "3/3(+0)"), ("(+1)", "3/3(+1)")]:
            original = Words([("3", 1170, 507), (suffix, 1230, 507)])
            reader.words.return_value = [(good, 1200, 507)]
            self.assertEqual(reader._gift_row(None, original), good)
            for bad in ("2/3" + suffix, "3/4" + suffix, "3/3", "3/3(+2)"):
                reader.words.return_value = [(bad, 1200, 507)]
                self.assertIsNone(reader._gift_row(None, original))
        reader.words.return_value = [("3/3(+1)", 1200, 507)]
        self.assertIsNone(reader._gift_row(None, Words([("(+0)", 1230, 507)])))

    def test_bag_fast_path_checks_overlay_and_identity(self):
        reader = GiftReader(templates=Mock())
        reader._exit_visible = Mock(return_value=True)
        reader._level = Mock(return_value=4)
        reader.read = Mock(return_value=None)
        reader._bag = Mock(return_value=Page("bag", NAME, 4, Counts(3, 12)))
        title = [("赠送礼物", 106, 43)]
        header = [("默契等级", 1190, 110), (NAME, 1038, 154)]
        reader.words = Mock(side_effect=[title, [("提示", 640, 276)]])
        self.assertIsNone(reader.read_bag(None))
        reader.words.side_effect = [title, [], header, [("其他今日可接受", 1185, 481)]]
        self.assertIsNone(reader.read_bag(None))
        reader._bag.assert_not_called()
        reader.words.side_effect = [title, [], header, [(NAME + "今日可接受", 1185, 481)]]
        self.assertEqual(reader.read_bag(None), reader._bag.return_value)

class TestMixedSelection(TestCase):
    def test_post_receipt_shared_crop_before_close(self):
        from src.daily_gift_reader import GiftReader, Words, Counts
        reader = GiftReader(templates=Mock())
        reader._exit_visible = Mock(return_value=True)
        frame = np.zeros((720,1280,3),np.uint8)
        expected = Page("bag","汀思黎",5,Counts(0,6))
        row = [("0/3(+0)",1204,507)]
        for missing in ([], [("今日可赠送:",1190,536)]):
            words = Words(row + missing)
            for crop in ([], [("今日可赠送:13",1196,537)], [("6",1196,537)],
                         [("今日可赠送:6",1196,537)] * 2, [("今日可赠送:6",1196,590)]):
                reader.words = Mock(return_value=crop)
                self.assertIsNone(reader._bag(frame,words,"汀思黎",5))
            reader.words = Mock(return_value=[("今日可赠送:6",1196,537)])
            self.assertEqual(reader._bag(frame,words,"汀思黎",5), expected)
            reader.words.assert_called_once_with(frame,1100,524,1268,553,scale=3,threshold=.86)
        reader.words = Mock(side_effect=AssertionError("must not override conflicting counts"))
        self.assertIsNone(reader._bag(frame,Words(row+[("今日可赠送:99",1190,536)]),"汀思黎",5))
        self.assertNotEqual(reader._bag(frame,Words(row+[("今日可赠送:5",1190,536)]),"汀思黎",5),expected)

    def test_selected_shared_crop(self):
        import numpy as np
        from src.daily_gift_reader import GiftReader, Words, Tile
        reader = GiftReader(templates=Mock())
        reader._exit_visible = Mock(return_value=True)
        frame = np.full((720,1280,3),255,np.uint8)
        with patch("src.daily_gift_reader.tiles",return_value=(Tile(73,True,True),)):
            for full,crop,ok in [("","9",True),("","13",False),("99","9",False),("","",False)]:
                words = Words([("+0",1232,507),("今日可赠送:"+full,1196,536),
                               ("清空选择",992,658),("赠送",1167,658)])
                reader.words = Mock(side_effect=[[("3/3(+0)",1204,507)],
                    [("今日可赠送:"+crop,1196,537)],[("1/9",85,609)]])
                page = reader._bag(frame,words,"汀思黎",0)
                if ok:
                    self.assertEqual((page.counts.shared,page.button),(9,(1168,659)))
                else:
                    self.assertIsNone(page)

    def test_missing_slash_requires_independent_stack(self):
        import numpy as np
        from src.daily_gift_reader import GiftReader, Words, Tile
        reader = GiftReader(templates=Mock())
        reader._exit_visible = Mock(return_value=True)
        words = Words([("3/3(+0)",1204,507),("今日可赠送:9",1196,536),
                       ("清空选择",992,658),("赠送",1168,658)])
        frame = np.full((720,1280,3),255,np.uint8)
        with patch("src.daily_gift_reader.tiles",return_value=(Tile(73,True,True),)):
            for retry in ("1/9","19","2/1"):
                reader.words = Mock(side_effect=[[("19",73,608)],[(retry,85,609)]])
                page = reader._bag(frame,words,"汀思黎",0)
                if retry == "1/9":
                    self.assertEqual(page.stacks,((73,(1,9)),))
                else:
                    self.assertIsNone(page)

    def test_clipped_bonus_requires_full_counter(self):
        from src.daily_gift_reader import GiftReader, Words
        reader = GiftReader(templates=Mock())
        words = Words([("+0)", 1232, 508)])
        for row in ("3/3(+0)", "3/3", "3/3(+1)", "+0)"):
            reader.words = Mock(return_value=[(row, 1204, 507)])
            self.assertEqual(reader._gift_row(None, words), row if row == "3/3(+0)" else None)

    def test_mix_two_liked_stacks(self):
        for a,b in [(2,1),(1,2),(2,5)]:
            w=FakeGiftWorld([person(A_FU,[tile(73,A,owned=a),tile(137,B,owned=b)])])
            result=w.runner.run(config())
            self.assertTrue(result.success,result.report)
            self.assertEqual(w.actions.count(("move", 640, 360)), 3)
            self.assertEqual(w.sent,[(A_FU,A,a),(A_FU,B,3-a)])
            self.assertEqual(w.actions.count(GIFT_BUTTON),1)
            self.assertFalse(w.buys)

    def test_selection_preview(self):
        for field in ("transient","name","left","shared","stack"):
            with self.subTest(field=field):
                class Preview(FakeGiftWorld):
                    frames=0
                    def read(self,*args,**kwargs):
                        p=super().read(*args,**kwargs)
                        if p.kind!="selected" or p.stacks[0][1][0]!=2:
                            return p
                        self.frames+=1
                        if field=="transient" and self.frames>2:
                            return p
                        if field=="name":
                            return replace(p,name="其他")
                        if field=="left":
                            return replace(p,counts=Counts(2,12))
                        if field=="shared":
                            return replace(p,counts=Counts(3,11))
                        if field=="stack":
                            return replace(p,stacks=((73,(1,2)),p.stacks[1])) if len(p.stacks)>1 else p
                        return replace(p,counts=Counts(3,11))
                w=Preview([person(A_FU,[tile(73,A,owned=2),tile(137,B,owned=2)])])
                result=w.runner.run(config())
                self.assertEqual(w.actions.count((73,594)),2)
                self.assertEqual(result.success,field=="transient",result.report)
                self.assertEqual(w.actions.count(GIFT_BUTTON),int(field=="transient"))
                self.assertFalse(w.ledger.snapshot().blocked or w.buys)
                if field!="transient":
                    label={"name":"同谋","left":"个人剩余","shared":"共享剩余","stack":"混选"}[field]
                    self.assertIn(label,result.report)

class TestGiftPreviewLevel(TestCase):
    def test_preview_does_not_change_selection(self):
        for preview in (5, 10, None, "animated"):
            with self.subTest(preview=preview):
                class Preview(FakeGiftWorld):
                    frames = 0
                    def read(self, *args, **kwargs):
                        page = super().read(*args, **kwargs)
                        if page.kind == "selected" and page.stacks[0][1][0] == 2:
                            self.frames += 1
                            level = 4 + self.frames % 2 if preview == "animated" else preview
                            return replace(page, level=level)
                        return page
                w = Preview([person(A_FU, [tile(73,A,owned=2), tile(137,B,owned=1)],level=4)])
                result = w.runner.run(config())
                self.assertTrue(result.success, result.report)
                self.assertGreaterEqual(w.frames, 5)
                self.assertEqual(w.sent, [(A_FU,A,2),(A_FU,B,1)])
                self.assertEqual(w.actions.count(GIFT_BUTTON),1)
                self.assertFalse(w.ledger.snapshot().blocked)

    def test_max_before_select(self):
        w = FakeGiftWorld([person(A_FU,[tile(73,A,owned=3)],level=10)])
        result = w.runner.run(config())
        self.assertTrue(result.success,result.report)
        self.assertFalse(w.sent or w.buys)
        self.assertNotIn((73,594),w.actions)

    def test_reached_max_after_first_batch(self):
        class LevelUp(FakeGiftWorld):
            def click(self,*args,**kwargs):
                result=super().click(*args,**kwargs)
                if self.sent:
                    self.people[0]["level"]=10
                return result
        w=LevelUp([person(A_FU,[tile(73,A,owned=1)],level=9)],
                  [{"name":A,"price":800,"owned":1,"point":(370,270)}])
        result=w.runner.run(config())
        self.assertTrue(result.success,result.report)
        self.assertEqual(w.sent,[(A_FU,A,1)])
        self.assertFalse(w.buys)
        self.assertEqual(w.actions.count(GIFT_BUTTON),1)

    def test_no_preview_digit_ocr(self):
        reader=GiftReader(templates=Mock())
        reader.words=Mock(return_value=[("赠送礼物",106,43),("清空选择",991,658),
                                        (A_FU,1038,154),(A_FU+"今日可接受",1185,481)])
        reader._level=Mock(side_effect=AssertionError("preview digit OCR"))
        reader._bag=Mock(return_value=Page("selected",A_FU,10,Counts(3,12)))
        self.assertEqual(reader.read(None).kind,"selected")
        reader._level.assert_not_called()
        reader._bag.return_value=Page("bag",A_FU,0,Counts(0,12))
        self.assertIsNone(reader.read(None))
