import threading
import time
import unittest
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np
from ok import Box
from onnxocr.onnx_paddleocr import ONNXPaddleOcr

from src.estate import ASSIST, ONE_KEY, REPORT, UNKNOWN
from src.estate_reader import (ASSIST_BUTTON_OFFSET, ASSIST_BUTTON_REGION, ONE_KEY_REGION,
                               REPORT_TITLE_REGION, EstateReader, assist_prompt_button,
                               button_point, client, milestone_layout_unknown, numbers)


def box(x, y, name, width=40, height=20):
    return Box(x, y, width, height, 0.95, name)


class TestEstateReaderHelpers(unittest.TestCase):
    def test_client_normalizes_16_9_and_refuses_other_aspects(self):
        self.assertEqual(client(np.zeros((720, 1280, 3), dtype=np.uint8)).shape[:2], (1080, 1920))
        self.assertEqual(client(np.zeros((1440, 2560, 3), dtype=np.uint8)).shape[:2], (1080, 1920))
        self.assertIsNone(client(np.zeros((800, 1280, 3), dtype=np.uint8)))
        self.assertIsNone(client(None))

    def test_numbers_require_one_unambiguous_value_in_the_column(self):
        words = [box(100, 150, "33"), box(100, 150, "5")]
        self.assertIsNone(numbers(words, 78, 135, 230, 171))
        self.assertEqual(numbers([box(100, 150, "1,234")], 78, 135, 230, 171), 1234)
        self.assertIsNone(numbers([box(100, 150, "33?")], 78, 135, 230, 171))
        self.assertIsNone(numbers([box(100, 180, "33")], 78, 135, 230, 171))  # wrong row

    def test_button_point_must_be_unique_and_inside_its_region(self):
        target = (317, 96, 428, 129)
        good = box(350, 100, "当前可领取", 60, 16)
        self.assertEqual(button_point([good], "当前可领取", target), (380, 108))
        self.assertIsNone(button_point([good, box(352, 101, "当前可领取", 60, 16)],
                                       "当前可领取", target))
        self.assertIsNone(button_point([box(10, 10, "当前可领取")], "当前可领取", target))
        self.assertIsNone(button_point([good], "当前可领取收益", target))

    def test_mid_rearrange_milestone_panel_is_never_readable(self):
        self.assertTrue(milestone_layout_unknown([box(30, 250, "里程碑")]))
        self.assertFalse(milestone_layout_unknown([box(30, 250, "里程碑"), box(90, 380, "可获得奖励")]))
        self.assertFalse(milestone_layout_unknown([box(30, 250, "里程碑"), box(90, 300, "某一行")]))

    def test_assist_prompt_button_is_derived_from_its_unique_text_box(self):
        prompt = box(1572, 156, "协助完成,可领取奖励", width=204, height=25)
        expected = (round(1572 + 204 * ASSIST_BUTTON_OFFSET), round(156 + 12.5))
        self.assertEqual(assist_prompt_button([prompt]), expected)
        left, top, right, bottom = ASSIST_BUTTON_REGION
        self.assertTrue(left < expected[0] < right and top < expected[1] < bottom)
        for name in ("协助完成，可领取奖励", "协助完成可领取奖励", "协助完成, 可领取奖励"):
            with self.subTest(name=name):
                self.assertEqual(assist_prompt_button([box(1572, 156, name, 204, 25)]), expected)
        self.assertEqual(
            assist_prompt_button([box(1574, 159, "协助完成,可领取奖励", 202, 20)]),
            (1841, 169),
        )
        self.assertIsNone(assist_prompt_button([]))
        self.assertIsNone(assist_prompt_button([prompt, box(1574, 156, "协助完成,可领取奖励", 204, 25)]))
        self.assertIsNone(assist_prompt_button([box(1572, 156, "协助完成,可领取", 160, 25)]))
        self.assertIsNone(assist_prompt_button([box(1400, 156, "协助完成,可领取奖励", 204, 25)]))


class TestEstateReaderRead(unittest.TestCase):
    def test_read_keeps_geometry_after_client_normalization(self):
        class Task:
            def next_frame(self):
                return np.zeros((720, 1280, 3), dtype=np.uint8)

            def ocr(self, **kwargs):
                return []

        reader = EstateReader(Task())

        reader.read()

        self.assertEqual(reader.last_geometry.client_size, (1280, 720))
        self.assertEqual(reader.last_geometry.content_rect, (0, 0, 1280, 720))

    def test_read_waits_out_pause_longer_than_frame_timeout_then_resumes(self):
        called = []

        class PausedThenResumedTask:
            paused = True

            def next_frame(self):
                called.append(True)
                return np.zeros((720, 1280, 3), dtype=np.uint8)

            def ocr(self, **kwargs):
                return []

        task = PausedThenResumedTask()
        reader = EstateReader(task, frame_timeout=0.08)

        def _resume():
            time.sleep(0.18)
            task.paused = False

        resumer = threading.Thread(target=_resume, daemon=True)
        resumer.start()
        started = time.monotonic()
        reading = reader.read()
        elapsed = time.monotonic() - started
        resumer.join(timeout=1.0)
        self.assertNotEqual(reading.reason, "paused")
        self.assertEqual(len(called), 1)
        self.assertGreaterEqual(elapsed, 0.15)
        self.assertLess(elapsed, 1.5)
        self.assertEqual(reader.last_geometry.client_size, (1280, 720))

    def test_read_limit_zero_checks_stop_before_timeout(self):
        class StoppedTask:
            def exit_is_set(self):
                return True

            def next_frame(self):
                raise AssertionError("must not capture when stopped")

        reader = EstateReader(StoppedTask(), frame_timeout=0.0)
        self.assertEqual(reader.read().reason, "stopped")

        class ActiveTask:
            paused = True

            def next_frame(self):
                raise AssertionError("must not capture when timeout is zero")

        reader2 = EstateReader(ActiveTask(), frame_timeout=0.0)
        self.assertEqual(reader2.read().reason, "capture_timeout")

    def test_read_times_out_when_next_frame_hangs_and_avoids_thread_pileup(self):
        release = threading.Event()
        calls = []

        class HungTask:
            def next_frame(self):
                calls.append(True)
                release.wait(5.0)
                return None

            def ocr(self, **kwargs):
                return []

        reader = EstateReader(HungTask(), frame_timeout=0.08)
        try:
            started = time.monotonic()
            first = reader.read()
            second = reader.read()
            elapsed = time.monotonic() - started
            self.assertEqual(first.view.page, UNKNOWN)
            self.assertEqual(first.reason, "capture_timeout")
            self.assertEqual(second.reason, "capture_timeout")
            self.assertEqual(len(calls), 1)
            self.assertLess(elapsed, 1.0)
        finally:
            release.set()

    def test_read_aborts_immediately_when_stopped_while_paused_or_waiting(self):
        class StoppedWhilePausedTask:
            paused = True
            enabled = True

            def exit_is_set(self):
                return True

            def next_frame(self):
                raise AssertionError("must not capture when stopped")

        reader = EstateReader(StoppedWhilePausedTask(), frame_timeout=5.0)
        started = time.monotonic()
        reading = reader.read()
        self.assertEqual(reading.view.page, UNKNOWN)
        self.assertEqual(reading.reason, "stopped")
        self.assertLess(time.monotonic() - started, 0.5)

        release = threading.Event()
        flag = {"stop": False}

        class StopMidCaptureTask:
            def exit_is_set(self):
                return flag["stop"]

            def next_frame(self):
                flag["stop"] = True
                release.wait(5.0)
                return None

        reader2 = EstateReader(StopMidCaptureTask(), frame_timeout=5.0)
        try:
            started = time.monotonic()
            reading2 = reader2.read()
            self.assertEqual(reading2.reason, "stopped")
            self.assertLess(time.monotonic() - started, 1.0)
        finally:
            release.set()

    def test_read_passes_time_out_to_inherited_executor_next_frame(self):
        seen = []

        class Executor:
            paused = False

            def next_frame(self, time_out=6):
                seen.append(time_out)
                return np.zeros((720, 1280, 3), dtype=np.uint8)

        # Mimic ok.task.task.BaseTask.next_frame without importing ok BaseTask.
        class BaseLike:
            def next_frame(self):
                return self.executor.next_frame()

        BaseLike.next_frame.__module__ = "ok.task.task"

        class RealTask(BaseLike):
            def __init__(self):
                self.executor = Executor()

            def ocr(self, **kwargs):
                return []

        reader = EstateReader(RealTask(), frame_timeout=1.5)
        reading = reader.read()
        self.assertEqual(len(seen), 1)
        self.assertGreater(seen[0], 0.0)
        self.assertLessEqual(seen[0], 1.5)
        self.assertEqual(reading.reason, "page_unrecognized")

    def test_read_keeps_compatibility_with_zero_arg_task_override_and_propagates_cancel(self):
        from ok.task.exceptions import TaskDisabledException

        class CancelledTask:
            def next_frame(self):
                raise TaskDisabledException()

        reader = EstateReader(CancelledTask(), frame_timeout=1.0)
        with self.assertRaises(TaskDisabledException):
            reader.read()

    def test_auto_estate_skips_recovery_on_capture_timeout(self):
        from src.estate import EstateReading, EstateView
        from src.tasks.AutoEstateTask import AutoEstateTask, FATAL_READER_REASONS

        self.assertNotIn("paused", FATAL_READER_REASONS)
        task = AutoEstateTask(Mock(), None)
        task._enabled = True
        task.config = dict(task.default_config)
        task.sleep = lambda *_: None
        info = {}
        task.info_set = lambda k, v: info.__setitem__(k, v)
        task.log_info = lambda *a, **kw: None
        task.log_warning = lambda *a, **kw: None
        task.capture_failure = lambda *a, **kw: None
        task.send_key = lambda *a, **kw: (_ for _ in ()).throw(AssertionError("no key"))
        task.click_relative = lambda *a, **kw: (_ for _ in ()).throw(AssertionError("no click"))
        task.exit_is_set = lambda: False
        fake_reader = SimpleNamespace(
            last_geometry=None,
            read=lambda frame=None: EstateReading(EstateView(), reason="capture_timeout"),
        )
        with patch("src.tasks.AutoEstateTask.EstateReader", return_value=fake_reader), \
                patch("src.tasks.AutoEstateTask.return_home") as recover, \
                patch("src.tasks.AutoEstateTask.record_event"):
            self.assertFalse(task.run())
        recover.assert_not_called()
        self.assertIn("capture_timeout", info.get("Task Result", ""))
        self.assertIn("Skipped shared recovery", info.get("Task Result", ""))

    def test_auto_estate_raises_cancel_when_reader_returns_stopped(self):
        from ok.task.exceptions import TaskDisabledException
        from src.estate import EstateReading, EstateView
        from src.tasks.AutoEstateTask import AutoEstateTask

        task = AutoEstateTask(Mock(), None)
        task._enabled = True
        task.config = dict(task.default_config)
        task.sleep = lambda *_: None
        task.info_set = lambda *a, **kw: None
        task.log_info = lambda *a, **kw: None
        task.log_warning = lambda *a, **kw: None
        task.capture_failure = lambda *a, **kw: None
        task.exit_is_set = lambda: False
        fake_reader = SimpleNamespace(
            last_geometry=None,
            read=lambda frame=None: EstateReading(EstateView(), reason="stopped"),
        )
        with patch("src.tasks.AutoEstateTask.EstateReader", return_value=fake_reader), \
                patch("src.tasks.AutoEstateTask.return_home") as recover, \
                patch("src.tasks.AutoEstateTask.record_event"):
            with self.assertRaises(TaskDisabledException):
                task.run()
        recover.assert_not_called()

    def test_scan_raw_wallet_ignores_2d_grayscale_without_crashing(self):
        reader = EstateReader(SimpleNamespace(ocr=lambda **kw: []))
        gray_720p = np.zeros((720, 1280), dtype=np.uint8)
        self.assertEqual(reader._scan_raw_wallet(gray_720p), ())

    def test_resolve_frame_timeout_ignores_none_and_non_positive_values(self):
        from src.estate_reader import DEFAULT_FRAME_TIMEOUT
        from src.tasks.AutoEstateTask import _resolve_frame_timeout

        self.assertEqual(
            _resolve_frame_timeout({
                "Navigation Timeout (s)": None,
                "Step Timeout (s)": 0,
                "Loading Timeout (s)": -5.0,
            }),
            DEFAULT_FRAME_TIMEOUT,
        )
        self.assertEqual(
            _resolve_frame_timeout({
                "Navigation Timeout (s)": float("nan"),
                "Step Timeout (s)": 2.5,
                "Loading Timeout (s)": float("inf"),
            }),
            2.5,
        )


class StubReader(EstateReader):
    """EstateReader whose OCR results are supplied per scan region."""

    def __init__(self, scans):
        super().__init__(object())
        self.scans = scans

    def _scan(self, image, x, y, right, bottom, zoom=2, pad=False):
        return list(self.scans.get((x, y, right, bottom), []))


class TestEstateReaderAssistReport(unittest.TestCase):
    def read(self, scans):
        return StubReader(scans).read(np.zeros((1080, 1920, 3), dtype=np.uint8))

    def test_assist_report_is_recognized_with_its_unique_one_key_button(self):
        reading = self.read({
            REPORT_TITLE_REGION: [box(890, 216, "协助报告", 130, 46)],
            ONE_KEY_REGION: [box(1176, 971, "一键协助", 90, 35)],
        })
        self.assertEqual(reading.view.page, REPORT)
        self.assertEqual(reading.buttons, {ONE_KEY: (1221, 988)})
        self.assertEqual(reading.reason, "")

    def test_ambiguous_one_key_button_is_reported_as_none(self):
        reading = self.read({
            REPORT_TITLE_REGION: [box(890, 216, "协助报告", 130, 46)],
            ONE_KEY_REGION: [box(1176, 971, "一键协助", 90, 35),
                             box(1180, 971, "一键协助", 90, 35)],
        })
        self.assertEqual(reading.view.page, REPORT)
        self.assertIsNone(reading.buttons[ONE_KEY])

    def test_page_without_the_report_title_is_not_the_assist_report(self):
        reading = self.read({})
        self.assertEqual(reading.view.page, UNKNOWN)
        self.assertEqual(reading.reason, "page_unrecognized")

    def test_real_assist_reference_frames_produce_the_calibrated_points(self):
        root = Path(__file__).resolve().parents[1]
        prompt_frame = cv2.imread(str(root / "ok_templates" / "58.png"))
        report_frame = cv2.imread(str(root / "ok_templates" / "59.png"))
        if prompt_frame is None or report_frame is None:
            self.skipTest("local ok_templates/58.png and 59.png fixtures are unavailable")
        previous_disable_level = logging.root.manager.disable
        self.addCleanup(logging.disable, previous_disable_level)
        logging.disable(logging.CRITICAL)
        engine = ONNXPaddleOcr(use_angle_cls=False, logger=logging.getLogger("silent"))

        class Task:
            def ocr(self, frame=None, threshold=0.75, **kwargs):
                result = engine.ocr(frame, det=True, rec=True, cls=False)
                found = []
                for corners, (text, score) in (result[0] if result else []):
                    if score < threshold:
                        continue
                    xs = [float(point[0]) for point in corners]
                    ys = [float(point[1]) for point in corners]
                    found.append(Box(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys),
                                     float(score), str(text)))
                return found

        reader = EstateReader(Task(), 0.75)
        prompt = reader.read(prompt_frame)
        self.assertEqual(prompt.view.page, "ESTATE")
        self.assertIn(ASSIST, prompt.buttons)
        self.assertTrue(1810 < prompt.buttons[ASSIST][0] < 1870)
        self.assertTrue(150 < prompt.buttons[ASSIST][1] < 190)
        report = reader.read(report_frame)
        self.assertEqual(report.view.page, REPORT)
        self.assertIn(ONE_KEY, report.buttons)
        self.assertTrue(1176 <= report.buttons[ONE_KEY][0] <= 1262)
        self.assertTrue(971 <= report.buttons[ONE_KEY][1] <= 1005)


    def test_fill_balance_resolves_dead_zone_and_preserves_existing_values(self):
        from src.estate_reader import (
            _WALLET_FALLBACK_SLOTS,
            _WALLET_FALLBACK_Y,
            _fill_balance,
        )

        # Center x=1595 sits in the 1587..1612 dead zone of primary slots,
        # while fallback slots cover (1440..1600) and (1600..1755).
        words = [
            Box(1575, 45, 40, 24, 0.95, "12,345"),
            Box(1660, 45, 50, 24, 0.95, "67890"),
        ]
        filled = _fill_balance(
            (None, None), words, _WALLET_FALLBACK_SLOTS,
            _WALLET_FALLBACK_Y[0], _WALLET_FALLBACK_Y[1],
        )
        self.assertEqual(filled, (12345, 67890))
        # Existing left value is preserved even if new words carry a different left token.
        kept = _fill_balance(
            (999, None), words, _WALLET_FALLBACK_SLOTS,
            _WALLET_FALLBACK_Y[0], _WALLET_FALLBACK_Y[1],
        )
        self.assertEqual(kept, (999, 67890))

    def test_read_balance_retries_3x_padded_scan_when_primary_misses_one_side(self):
        calls = []

        class RetryTask:
            def ocr(self, frame=None, threshold=0.75, **kwargs):
                calls.append(frame.shape[:2])
                if len(calls) == 1:
                    # Primary 2.5x scan returns only the left balance.
                    return [Box(200, 70, 60, 25, 0.95, "5000")]
                # Second call is 3.0x padded retry: return right balance in scaled crop coords.
                # Region starts at (1420, 25); padded dx=10, dy=5; zoom=3.0.
                # Target center in 1920x1080: x=1670 -> crop x = (1670 - 1420 + 10) * 3 = 780
                # y=60 -> crop y = (60 - 25 + 5) * 3 = 120
                return [Box(750, 108, 60, 24, 0.95, "8888")]

        reader = EstateReader(RetryTask(), 0.75)
        frame = np.full((1080, 1920, 3), 200, dtype=np.uint8)
        balance = reader._read_balance(frame)
        self.assertEqual(balance, (5000, 8888))
        self.assertEqual(len(calls), 2)
        self.assertEqual(reader.last_wallet_diag, ())

    def test_read_balance_retries_1_5x_padded_scan_when_3x_also_misses(self):
        calls = []

        class Retry15xTask:
            def ocr(self, frame=None, threshold=0.75, **kwargs):
                calls.append(frame.shape[:2])
                if len(calls) == 1:
                    # Primary 2.5x scan returns only the left balance.
                    return [Box(200, 70, 60, 25, 0.95, "4000")]
                if len(calls) == 2:
                    # 3.0x padded retry still misses right side.
                    return []
                # 3rd call is 1.5x padded retry: dx=10, dy=5, zoom=1.5.
                # Target center in 1920x1080: x=1670 -> crop x = (1670 - 1420 + 10) * 1.5 = 390
                # y=60 -> crop y = (60 - 25 + 5) * 1.5 = 60
                return [Box(365, 50, 50, 20, 0.95, "7777")]

        reader = EstateReader(Retry15xTask(), 0.75)
        frame = np.full((1080, 1920, 3), 200, dtype=np.uint8)
        balance = reader._read_balance(frame)
        self.assertEqual(balance, (4000, 7777))
        self.assertEqual(len(calls), 3)
        # Region (1420,25,1740,110) is 320x85; padded (+20,+10) is 340x95.
        # Verify call 1 is 2.5x unpadded, call 2 is 3.0x padded, call 3 is 1.5x padded.
        self.assertEqual(calls[0], (round(85 * 2.5), round(320 * 2.5)))
        self.assertEqual(calls[1], (round(95 * 3.0), round(340 * 3.0)))
        self.assertEqual(calls[2], (round(95 * 1.5), round(340 * 1.5)))
        self.assertEqual(reader.last_wallet_diag, ())

    def test_scan_raw_wallet_maps_720p_coordinates_back_to_1080p_reference(self):
        class RawTask:
            def ocr(self, frame=None, threshold=0.75, **kwargs):
                # 720p sx=1280/1920=2/3, sy=720/1080=2/3.
                # x0=round(1420*2/3)=947, y0=round(25*2/3)=17, dx=10, dy=5, zoom=2.0.
                # For ref (1520, 60): raw (1013.3, 40) -> bordered (76.3, 28) -> scaled (152.7, 56).
                return [Box(132.7, 46.0, 40.0, 20.0, 0.95, "43210")]

        reader = EstateReader(RawTask(), 0.75)
        raw_720p = np.full((720, 1280, 3), 180, dtype=np.uint8)
        boxes = reader._scan_raw_wallet(raw_720p)
        self.assertEqual(len(boxes), 1)
        cx = boxes[0].x + boxes[0].width / 2
        cy = boxes[0].y + boxes[0].height / 2
        self.assertAlmostEqual(cx, 1520.0, delta=3.0)
        self.assertAlmostEqual(cy, 60.0, delta=3.0)
        self.assertEqual(boxes[0].name, "43210")

    def test_format_wallet_diag_redacts_single_and_split_box_uid(self):
        from src.estate_reader import _format_wallet_diag

        words = [
            Box(100, 1000, 140, 24, 0.95, "UID: 987654321"),
            Box(300, 1000, 50, 24, 0.95, "UID:"),
            Box(360, 1002, 110, 24, 0.95, "123456789"),
            Box(1500, 50, 60, 24, 0.95, "54321"),
        ]
        formatted = _format_wallet_diag(words)
        joined = " ".join(formatted)
        self.assertNotIn("987654321", joined)
        self.assertNotIn("123456789", joined)
        self.assertIn("UID:****", joined)
        self.assertIn("****@(415,1014)", joined)
        # Normal wallet balance far from UID label is preserved.
        self.assertIn("54321@(1530,62)", joined)


if __name__ == "__main__":
    unittest.main()
