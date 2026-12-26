"""Full-circle detection for the hotel's blind door search.

``tests/images/hotel_sweep`` is one recorded real sweep (room 3/12, 1920x1080,
1800 mouse counts per turn, a circle every 32 turns), reduced to the wall band.
"""
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

import src.hotel.engine as hotel_engine
from src.hotel.engine import HotelAction, HotelEngine
from src.hotel.sweep import SweepTracker
from tests.TestHotel import FakeSession, room_view

IMAGES = Path(__file__).parent / "images" / "hotel_sweep"
CIRCLE_TURNS = 32
ROOM = (3, 12)


def recorded(index):
    band = cv2.imread(str(IMAGES / f"turn_{index:02d}.jpg"))
    frame = np.zeros((540, 960, 3), dtype=np.uint8)
    frame[:band.shape[0]] = band
    return cv2.resize(frame, (1920, 1080))


class Camera:
    """A synthetic round room: ``gain`` is this player's pixels per count."""

    CIRCUMFERENCE = 5600

    def __init__(self, gain):
        rng = np.random.default_rng(7)
        noise = rng.integers(0, 256, (45, self.CIRCUMFERENCE // 24 + 1), np.uint8)
        self.wall = cv2.resize(
            noise, (self.CIRCUMFERENCE, 1080), interpolation=cv2.INTER_CUBIC)
        self.gain = gain
        self.x = 0.0
        self.turned = 0.0

    def turn(self, counts):
        self.x += counts * self.gain
        self.turned += counts * self.gain

    def frame(self):
        columns = (np.arange(1920) + round(self.x)) % self.CIRCUMFERENCE
        return cv2.cvtColor(self.wall[:, columns], cv2.COLOR_GRAY2BGR)


class CameraSession(FakeSession):
    def __init__(self, camera):
        super().__init__()
        self.camera = camera

    def screen(self):
        return self.camera.frame()


class TestSweepTracker(unittest.TestCase):
    def test_recorded_room_is_complete_only_after_a_full_circle(self):
        tracker = SweepTracker()
        done = None
        for index in range(36):
            self.assertTrue(tracker.observe(recorded(index), turned=1800), index)
            if tracker.complete:
                done = index
                break
        # 30 s used to allow 11 turns.  The start may be recognised a little
        # early, once it is back inside the picture.
        self.assertIsNotNone(done)
        self.assertGreaterEqual(done, CIRCLE_TURNS - 3)
        self.assertLessEqual(done, CIRCLE_TURNS + 1)

    def test_turning_back_to_the_start_is_not_a_circle(self):
        tracker = SweepTracker()
        for index in (*range(0, 13), *range(11, -1, -1)):
            self.assertTrue(tracker.observe(recorded(index)))
        self.assertFalse(tracker.complete)
        self.assertLess(abs(tracker.travel), 200)

    def test_a_skipped_part_of_the_room_restarts_the_circle(self):
        tracker = SweepTracker()
        for index in range(0, 11):
            tracker.observe(recorded(index))
        # The user throws the camera to the other side of the room.
        self.assertFalse(tracker.observe(recorded(22)))
        self.assertEqual(tracker.travel, 0)
        for index in range(23, 36):
            self.assertTrue(tracker.observe(recorded(index)))
        self.assertFalse(tracker.complete)

    def test_one_unreadable_frame_can_be_retried_without_losing_the_circle(self):
        tracker = SweepTracker()
        for index in range(3):
            tracker.observe(recorded(index))
        travel = tracker.travel
        blank = np.zeros((1080, 1920, 3), dtype=np.uint8)
        self.assertFalse(tracker.observe(blank, final=False))
        self.assertTrue(tracker.observe(recorded(3)))
        self.assertGreater(tracker.travel, travel)


class TestHotelSweep(unittest.TestCase):
    def _engine(self, session, view=None):
        engine = HotelEngine(
            session, mode="lowest",
            reader=lambda frame: view or room_view(3, 12, "I"),
            hit_factory=lambda f: None, resume=True,
        )
        engine.last_progress = ROOM
        return engine

    def _sweep_until_recovery(self, engine, turn, limit=60):
        looks = 0
        with patch.object(hotel_engine, "turn_view", side_effect=turn):
            while looks < limit:
                action = engine._search_turn_action(
                    ROOM, "寻找战斗门", engine.clock())
                if action.kind != "turn":
                    return looks, action
                looks += 1
                engine._execute(action)
                engine.session.time += 2.9  # reading the labels
        self.fail("the sweep never ended")

    def test_every_sensitivity_turns_one_full_circle(self):
        for gain in (0.06, 1.5):
            with self.subTest(gain=gain):
                camera = Camera(gain)
                engine = self._engine(CameraSession(camera))

                def turn(task, session, guard, direction, feature, step):
                    camera.turn(step)

                _looks, action = self._sweep_until_recovery(engine, turn)
                self.assertEqual(action.key, "esc")
                self.assertGreaterEqual(camera.turned, 5600 - 1000)
                self.assertLess(camera.turned, 5600 * 1.6)
                self.assertTrue(any("已转满一圈" in m for m in engine.session.logs))

    def test_thirty_seconds_without_a_circle_does_not_leave_the_room(self):
        camera = Camera(0.02)
        engine = self._engine(CameraSession(camera))

        def turn(task, session, guard, direction, feature, step):
            camera.turn(step)

        with patch.object(hotel_engine, "turn_view", side_effect=turn):
            while engine.clock() < 40:
                action = engine._search_turn_action(
                    ROOM, "寻找战斗门", engine.clock())
                self.assertEqual(action.kind, "turn")
                engine._execute(action)
                engine.session.time += 2.9
        self.assertLess(camera.turned, 5600)
        self.assertTrue(engine._sweep_unfinished(ROOM, engine.clock()))

    def test_user_throwing_the_camera_does_not_fake_a_circle(self):
        camera = Camera(0.1)
        engine = self._engine(CameraSession(camera))
        looks = []

        def turn(task, session, guard, direction, feature, step):
            camera.turn(step)

        def execute(action, original=engine._execute):
            looks.append(1)
            if len(looks) == 5:
                camera.x += 2700
                camera.turned = 0.0
            return original(action)

        with patch.object(engine, "_execute", side_effect=execute):
            self._sweep_until_recovery(engine, turn)
        # A whole circle was turned after the interruption.
        self.assertGreaterEqual(camera.turned, 5600 - 1000)

    def test_unreadable_picture_still_ends_at_the_safety_limit(self):
        engine = self._engine(FakeSession())
        with patch.object(hotel_engine, "SEARCH_RECOVERY_TIMEOUT_SECONDS", 20.0):
            _looks, action = self._sweep_until_recovery(
                engine, lambda *args, **kwargs: None)
        self.assertEqual(action.key, "esc")
        self.assertGreaterEqual(engine.clock(), 20.0)
        self.assertTrue(any("无法确认转满一圈" in m for m in engine.session.logs))

    def test_finding_a_target_forgets_the_sweep(self):
        camera = Camera(0.1)
        engine = self._engine(CameraSession(camera))
        with patch.object(hotel_engine, "turn_view",
                          side_effect=lambda *a, step, **k: camera.turn(step)):
            engine._execute(engine._search_turn_action(ROOM, "寻找战斗门", 0.0))
            self.assertIsNotNone(engine._sweep)
            engine._execute(HotelAction("turn", "对准战斗门", key="right", step=100))
        self.assertIsNone(engine._sweep)

    def test_other_no_target_timers_wait_for_the_circle(self):
        engine = self._engine(FakeSession())
        view = room_view(3, 12, "I", prompt=False)
        for unfinished, kind in ((True, "turn"), (False, "press")):
            with self.subTest(unfinished=unfinished), patch.object(
                engine, "_sweep_unfinished", return_value=unfinished,
            ):
                engine._prompt_missing_since = -100.0
                action = engine._next_action(view, None)
                self.assertEqual(action.kind, kind)

    def test_seen_shop_gets_one_more_circle_before_leaving(self):
        class CompleteSweep:
            step, travel, tracking, complete = 100, 0.0, True, False

            def observe(self, frame, **kwargs):
                self.complete = True
                return True

            def restart(self):
                self.complete = False

        engine = self._engine(FakeSession())
        engine._shop_seen_room = ROOM
        with patch.object(hotel_engine, "SweepTracker", CompleteSweep):
            looks, action = self._sweep_until_recovery(
                engine, lambda *args, **kwargs: None)
        self.assertEqual((looks, action.key), (2, "esc"))
        self.assertEqual(
            sum("寻找补给商店" in m for m in engine.session.logs), 1)


if __name__ == "__main__":
    unittest.main()
