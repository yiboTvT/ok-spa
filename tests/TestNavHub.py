"""Offline tests for src.nav_hub screen classification and safe recovery."""
from __future__ import annotations

from types import SimpleNamespace
import unittest

import numpy as np

from src import nav_hub
from src.nav_hub import (
    NavHubError,
    ScreenKind,
    check_safe_before_back,
    classify_screen,
    find_omnipotent_cards,
    is_dangerous_modal,
    is_loading_frame,
    is_safe_reward_overlay,
    open_omnipotent_mode,
    recover_to_world,
)


def make_frame(height=1080, width=1920, value=90):
    rng = np.random.default_rng(7)
    base = np.full((height, width, 3), value, dtype=np.uint8)
    noise = rng.integers(-25, 26, size=(height, width, 3), dtype=np.int16)
    return np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def hub_ocr_lines(width=1920, height=1080, *, coffee_text="咖啡工坊"):
    """Build OCR dicts matching live SilverPalace Omnipotent Affairs anchors."""
    def box(text, nx, ny, nw, nh):
        return {
            "t": text,
            "cx": round((nx + nw / 2.0) * width),
            "cy": round((ny + nh / 2.0) * height),
        }

    return [
        box("城中动向", 0.057, 0.0375, 0.0383, 0.0187),
        box("万能事务", 0.0555, 0.059, 0.0539, 0.0285),
        box(coffee_text, 0.075, 0.7132, 0.0445, 0.025),
        box("皇家骑术竞技赛", 0.2125, 0.7132, 0.0816, 0.025),
        box("红藤秘弈", 0.3871, 0.7139, 0.048, 0.0236),
        box("侦破高危人员", 0.5336, 0.7132, 0.0703, 0.025),
    ]


class ScriptedSession:
    def __init__(self, frames, *, ocr_seq=None, mode="screen"):
        self.frames = list(frames)
        self.ocr_seq = list(ocr_seq) if ocr_seq is not None else []
        self.mode = mode
        self.index = 0
        self.time = 0.0
        self.actions = []
        self.logs = []

    def _current_frame(self):
        if not self.frames:
            return make_frame()
        idx = min(self.index, len(self.frames) - 1)
        return self.frames[idx]

    def screen(self):
        return self._current_frame()

    def capture(self):
        return self._current_frame()

    def ocr(self, _frame):
        if not self.ocr_seq:
            return []
        idx = min(self.index, len(self.ocr_seq) - 1)
        return self.ocr_seq[idx]

    def press(self, key):
        self.actions.append(("press", key))
        self.index += 1

    def click(self, x, y):
        self.actions.append(("click", x, y))
        self.index += 1

    def sleep(self, seconds):
        self.time += max(0.0, float(seconds))
        if len(self.frames) > 1 and self.index < len(self.frames) - 1:
            if not self.actions or is_loading_frame(self._current_frame()):
                self.index += 1

    def now(self):
        return self.time

    def log(self, message):
        self.logs.append(message)


class TestOmnipotentAnchorsAndOcr(unittest.TestCase):
    def test_four_cards_recognized_at_1920_and_2560(self):
        for width, height in ((1920, 1080), (2560, 1440)):
            with self.subTest(resolution=(width, height)):
                lines = hub_ocr_lines(width=width, height=height)
                frame = make_frame(height, width)
                cards = find_omnipotent_cards(lines, width, height)
                self.assertEqual(set(cards.keys()), {"coffee", "riding", "vine", "high_risk"})
                # Scale coordinates into 1920x1080 before calling classify_screen with a normalized frame.
                scaled = [
                    {"t": ln["t"], "cx": ln["cx"] * 1920 / width, "cy": ln["cy"] * 1080 / height}
                    for ln in lines
                ]
                state = classify_screen(frame, ocr_fn=lambda _f: scaled)
                self.assertEqual(state.kind, ScreenKind.OMNIPOTENT_HUB)
                self.assertEqual(set(state.cards.keys()), {"coffee", "riding", "vine", "high_risk"})

    def test_partial_occlusion_fuzzy_match_for_coffee_card(self):
        for occluded in ("加啡工坊", "咖非工坊", "啡工坊"):
            with self.subTest(text=occluded):
                lines = hub_ocr_lines(coffee_text=occluded)
                cards = find_omnipotent_cards(lines, 1920, 1080)
                self.assertIn("coffee", cards)
                self.assertAlmostEqual(cards["coffee"][0], 187, delta=5)

    def test_fuzzy_match_is_scoped_to_card_roi(self):
        # Unrelated text outside the coffee card ROI must not fuzzy-match as coffee.
        lines = [{"t": "加啡工坊", "cx": 960, "cy": 100}]
        self.assertEqual(find_omnipotent_cards(lines, 1920, 1080), {})

    def test_ocr_line_formats_all_supported(self):
        lines = [
            SimpleNamespace(name="城中动向", x=109, y=40, width=74, height=21),
            ("万能事务", 158, 79),
            {"t": "咖啡工坊", "cx": 187, "cy": 784},
            {"text": "侦破高危人员", "x": 1025, "y": 770, "width": 135, "height": 27},
        ]
        state = classify_screen(make_frame(), ocr_fn=lambda _f: lines)
        self.assertEqual(state.kind, ScreenKind.OMNIPOTENT_HUB)
        self.assertIn("coffee", state.cards)
        self.assertIn("high_risk", state.cards)


class TestSafetyClassification(unittest.TestCase):
    def test_loading_frame_detection(self):
        self.assertTrue(is_loading_frame(None))
        self.assertTrue(is_loading_frame(np.zeros((1080, 1920, 3), dtype=np.uint8)))
        self.assertTrue(is_loading_frame(np.full((1080, 1920, 3), 120, dtype=np.uint8)))
        self.assertFalse(is_loading_frame(make_frame()))

    def test_dangerous_modals_detected(self):
        for text in (
            "确定退出游戏吗？",
            "确认购买该礼包",
            "前往充值",
            "确认付款",
            "空闲行程补充",
            "补充体力",
            "抽卡确认",
            "确认兑换",
            "是否消耗60精力",
            "终止并结算",
            "自动续费",
            "立即抽卡",
        ):
            with self.subTest(text=text):
                self.assertIsNotNone(is_dangerous_modal([text]))

    def test_live_false_positives_suppressed_while_real_modals_preserved(self):
        # 1. exploration_hud_16x9.png: left quest tracker with no confirm/cancel/price.
        self.assertIsNone(
            is_dangerous_modal(
                [
                    {"t": "十万个为什么", "cx": 171, "cy": 254},
                    {"t": "购买雀跃苏打面包", "cx": 182, "cy": 296},
                    {"t": "460m", "cx": 117, "cy": 324},
                    {"t": "Esc", "cx": 1839, "cy": 104},
                ],
                width=1920,
            )
        )
        # Even if an unrelated confirm button existed elsewhere, left quest tracker is ignored.
        self.assertIsNone(
            is_dangerous_modal(
                [
                    {"t": "购买雀跃苏打面包", "cx": 182, "cy": 296},
                    {"t": "确认", "cx": 1350, "cy": 840},
                ],
                width=1920,
            )
        )
        # 2. training_result_single_row_double_16x9.png: passive cost badge + exit button.
        self.assertIsNone(
            is_dangerous_modal(
                [
                    {"t": "历练成功", "cx": 638, "cy": 160},
                    {"t": "消耗：30", "cx": 810, "cy": 624},
                    {"t": "退出历练", "cx": 470, "cy": 658},
                    {"t": "再来一次", "cx": 808, "cy": 658},
                ],
                width=1280,
            )
        )
        # 3. main.png: standalone HUD gacha banner entry.
        self.assertIsNone(
            is_dangerous_modal(
                [
                    {"t": "UP 招募", "cx": 1753, "cy": 612},
                    {"t": "商城", "cx": 1776, "cy": 722},
                ],
                width=1920,
            )
        )
        # 4. exit_confirm_dialog.png (true positive).
        self.assertEqual(
            is_dangerous_modal(
                [
                    {"t": "将放弃奖励并退出当前历练，是否确认？", "cx": 1144, "cy": 706},
                    {"t": "取消", "cx": 946, "cy": 841},
                    {"t": "确认", "cx": 1356, "cy": 840},
                ],
                width=2304,
            ),
            "放弃奖励",
        )
        # 5. monthly_card_shop_16x9.png (true positive via price context).
        self.assertEqual(
            is_dangerous_modal(
                [
                    {"t": "购买后可立即获得", "cx": 1581, "cy": 435},
                    {"t": "¥30.00", "cx": 1793, "cy": 878},
                    {"t": "续订", "cx": 1711, "cy": 930},
                ],
                width=1920,
            ),
            "购买",
        )
        # 6. Generic cost keyword WITH confirm+cancel buttons must still halt.
        self.assertEqual(
            is_dangerous_modal(
                [
                    {"t": "消耗：30", "cx": 960, "cy": 520},
                    {"t": "取消", "cx": 800, "cy": 680},
                    {"t": "确认", "cx": 1120, "cy": 680},
                ],
                width=1920,
            ),
            "消耗",
        )

    def test_safe_reward_overlay_vs_dangerous_overlay(self):
        self.assertTrue(is_safe_reward_overlay(["已获得", "点击空白处关闭"]))
        self.assertFalse(is_safe_reward_overlay(["已获得", "购买", "确认"]))
        self.assertFalse(is_safe_reward_overlay(["已获得", "确认", "取消"]))
        self.assertFalse(is_safe_reward_overlay(["确认退出"]))

    def test_check_safe_before_back(self):
        frame = make_frame()
        self.assertEqual(check_safe_before_back(frame, ocr_fn=lambda _f: ["退出游戏"]), "退出游戏")
        self.assertIsNone(check_safe_before_back(frame, ocr_fn=lambda _f: ["背包"]))
        self.assertIsNone(check_safe_before_back(np.zeros((1080, 1920, 3), dtype=np.uint8), ocr_fn=lambda _f: ["退出游戏"]))

    def test_in_activity_wins_before_generic_modal_words(self):
        frame = make_frame()
        state = classify_screen(
            frame,
            ocr_fn=lambda _f: ["消耗20"],
            is_in_activity=lambda _f: True,
        )
        self.assertEqual(state.kind, ScreenKind.IN_ACTIVITY)

    def test_template_hit_and_in_activity_cannot_bypass_dangerous_modal(self):
        frame = make_frame()
        danger_ocr = [{"t": "确认购买", "cx": 960, "cy": 540}, {"t": "取消", "cx": 800, "cy": 700}]

        def hit_reward(key, *_args, **_kwargs):
            if key in ("obtained", "close_text"):
                return (960, 980)
            return None

        tpl_state = classify_screen(frame, ocr_fn=lambda _f: danger_ocr, hit_fn=hit_reward)
        self.assertEqual(tpl_state.kind, ScreenKind.MODAL_CONFIRM)
        self.assertIn("购买", tpl_state.label)

        act_state = classify_screen(
            frame,
            ocr_fn=lambda _f: danger_ocr,
            is_in_activity=lambda _f: True,
        )
        self.assertEqual(act_state.kind, ScreenKind.MODAL_CONFIRM)
        self.assertIn("购买", act_state.label)

    def test_english_dangerous_modal_stops_without_input(self):
        session = ScriptedSession(
            [make_frame()],
            ocr_seq=[[{"t": "Exit Game", "cx": 960, "cy": 540}]],
        )
        with self.assertRaises(NavHubError) as caught:
            recover_to_world(session, ocr_fn=session.ocr)
        self.assertIn("退出游戏", str(caught.exception))
        self.assertEqual(session.actions, [])


class TestRecoveryAndOpenMode(unittest.TestCase):
    def test_recover_to_world_halts_immediately_on_dangerous_modal(self):
        session = ScriptedSession(
            [make_frame()],
            ocr_seq=[[{"t": "确认购买", "cx": 960, "cy": 540}, {"t": "取消", "cx": 800, "cy": 700}]],
        )
        with self.assertRaises(NavHubError) as caught:
            recover_to_world(session, ocr_fn=session.ocr)
        self.assertIn("购买", str(caught.exception))
        self.assertEqual(session.actions, [])

    def test_recover_to_world_waits_through_loading_and_dismisses_reward_overlay(self):
        loading = np.zeros((1080, 1920, 3), dtype=np.uint8)
        normal = make_frame()
        world_ocr = [{"t": "H", "cx": 335, "cy": 55}, {"t": "Esc", "cx": 1840, "cy": 100}]
        reward_ocr = [{"t": "已获得", "cx": 960, "cy": 240}, {"t": "点击空白处关闭", "cx": 960, "cy": 980}]
        todo_ocr = [{"t": "待办事项", "cx": 120, "cy": 60}]
        session = ScriptedSession(
            [loading, normal, normal, normal],
            ocr_seq=[[], reward_ocr, todo_ocr, world_ocr],
        )
        state = recover_to_world(session, ocr_fn=session.ocr, loading_timeout=10.0)
        self.assertEqual(state.kind, ScreenKind.WORLD)
        self.assertEqual(session.actions[0], ("click", 960, 980))
        self.assertEqual(session.actions[1], ("press", "esc"))

    def test_recover_to_world_caps_back_presses(self):
        session = ScriptedSession(
            [make_frame()],
            ocr_seq=[[{"t": "待办事项", "cx": 120, "cy": 60}]],
        )
        with self.assertRaises(NavHubError) as caught:
            recover_to_world(session, ocr_fn=session.ocr, max_back_presses=2)
        self.assertIn("2", str(caught.exception))
        self.assertEqual(session.actions, [("press", "esc"), ("press", "esc")])

    def test_recover_to_world_supports_capture_and_scales_click_to_1280x720(self):
        normal = make_frame()
        reward_ocr = [{"t": "已获得", "cx": 960, "cy": 240}, {"t": "点击空白处关闭", "cx": 960, "cy": 980}]
        world_ocr = [{"t": "H", "cx": 335, "cy": 55}, {"t": "Esc", "cx": 1840, "cy": 100}]

        class CaptureOnlySession:
            def __init__(self):
                self.step = 0
                self.actions = []
                self.t = 0.0

            def capture(self):
                return normal

            def click(self, x, y):
                self.actions.append(("click", x, y))
                self.step += 1

            def press(self, key):
                self.actions.append(("press", key))
                self.step += 1

            def sleep(self, s):
                self.t += s

        sess = CaptureOnlySession()
        state = recover_to_world(
            sess,
            ocr_fn=lambda _f: reward_ocr if sess.step == 0 else world_ocr,
            click_ref_size=(1280, 720),
            clock=lambda: sess.t,
        )
        self.assertEqual(state.kind, ScreenKind.WORLD)
        self.assertEqual(sess.actions, [("click", 640, 653)])

    def test_open_omnipotent_mode_for_high_risk_and_riding_without_fabricating_coords(self):
        world_ocr = [{"t": "H", "cx": 335, "cy": 55}, {"t": "Esc", "cx": 1840, "cy": 100}]
        menu_ocr = [{"t": "待办事项", "cx": 300, "cy": 300}, {"t": "背包", "cx": 300, "cy": 400}, {"t": "城中动向", "cx": 450, "cy": 600}]
        trends_ocr = [{"t": "城中动向", "cx": 150, "cy": 60}, {"t": "万能事务", "cx": 960, "cy": 400}]
        hub_ocr = hub_ocr_lines()
        high_risk_map = [{"t": "侦破高危人员", "cx": 1480, "cy": 60}, {"t": "快速移动", "cx": 1620, "cy": 985}]
        for key in ("riding", "high_risk"):
            with self.subTest(card=key):
                last_ocr = (
                    [{"t": "皇家骑术", "cx": 1480, "cy": 60}, {"t": "快速移动", "cx": 1620, "cy": 985}]
                    if key == "riding" else high_risk_map
                )
                session = ScriptedSession(
                    [make_frame()] * 5,
                    ocr_seq=[world_ocr, menu_ocr, trends_ocr, hub_ocr, last_ocr],
                )
                res = open_omnipotent_mode(key, session, ocr_fn=session.ocr)
                self.assertEqual(res.kind, ScreenKind.ACTIVITY_MAP)
                self.assertEqual(res.label, key)
                self.assertIn("暂未接入", res.reason)
                self.assertEqual(session.actions[0], ("press", "esc"))
                self.assertEqual(len(session.actions), 4)

    def test_recover_to_world_unknown_stops_without_pressing_back(self):
        session = ScriptedSession(
            [make_frame()],
            ocr_seq=[[{"t": "完全未知文本", "cx": 960, "cy": 540}]],
        )
        with self.assertRaises(NavHubError) as caught:
            recover_to_world(session, ocr_fn=session.ocr)
        self.assertIn("unknown", str(caught.exception))
        self.assertEqual(session.actions, [])

    def test_open_omnipotent_mode_caps_reward_overlay_clicks(self):
        reward_ocr = [{"t": "已获得", "cx": 960, "cy": 240}, {"t": "点击空白处关闭", "cx": 960, "cy": 980}]
        session = ScriptedSession([make_frame()], ocr_seq=[reward_ocr])
        with self.assertRaises(NavHubError) as caught:
            open_omnipotent_mode("coffee", session, ocr_fn=session.ocr)
        self.assertIn("3", str(caught.exception))
        self.assertEqual(len(session.actions), 3)
        self.assertTrue(all(a[0] == "click" for a in session.actions))

    def test_open_omnipotent_mode_resets_budget_after_recovery(self):
        todo_ocr = [{"t": "待办事项", "cx": 120, "cy": 60}]
        world_ocr = [{"t": "H", "cx": 335, "cy": 55}, {"t": "Esc", "cx": 1840, "cy": 100}]
        menu_ocr = [{"t": "待办事项", "cx": 300, "cy": 300}, {"t": "背包", "cx": 300, "cy": 400}, {"t": "城中动向", "cx": 450, "cy": 600}]
        trends_ocr = [{"t": "城中动向", "cx": 150, "cy": 60}, {"t": "万能事务", "cx": 960, "cy": 400}]
        hub_ocr = hub_ocr_lines()
        coffee_map = [{"t": "咖啡工坊", "cx": 1480, "cy": 60}, {"t": "快速移动", "cx": 1620, "cy": 985}]
        session = ScriptedSession(
            [make_frame()] * 6,
            ocr_seq=[todo_ocr, world_ocr, menu_ocr, trends_ocr, hub_ocr, coffee_map],
        )

        # Simulate recover_to_world consuming more time than outer step_timeout (0.5s).
        orig_recover = nav_hub.recover_to_world

        def slow_recover(*args, **kwargs):
            res = orig_recover(*args, **kwargs)
            session.time += 4.0
            return res

        nav_hub.recover_to_world = slow_recover
        try:
            res = open_omnipotent_mode("coffee", session, ocr_fn=session.ocr, step_timeout=3.0)
        finally:
            nav_hub.recover_to_world = orig_recover

        self.assertEqual(res.kind, ScreenKind.ACTIVITY_MAP)
        self.assertEqual(res.label, "coffee")

    def test_ocr_exception_fails_closed_without_trusting_template_or_activity(self):
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        frame[:, :960] = 60
        frame[:, 960:] = 180

        def broken_ocr(_frame):
            raise RuntimeError("ocr crash")

        state = classify_screen(
            frame,
            ocr_fn=broken_ocr,
            hit_fn=lambda *a, **kw: (960, 980),
            is_in_activity=lambda _f: True,
        )
        self.assertEqual(state.kind, ScreenKind.UNKNOWN)
        self.assertIn("OCR 失败", state.reason)


if __name__ == "__main__":
    unittest.main()
