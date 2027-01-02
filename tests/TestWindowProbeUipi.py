"""Offline unit tests for Windows UIPI / Integrity Level window probes."""

from __future__ import annotations

import os
import unittest
from src.compat.ok_script import window_probe


class TestWindowProbeUipi(unittest.TestCase):
    def test_integrity_level_names(self):
        self.assertEqual(window_probe.integrity_level_name(window_probe.IL_UNTRUSTED), "untrusted")
        self.assertEqual(window_probe.integrity_level_name(window_probe.IL_LOW), "low")
        self.assertEqual(window_probe.integrity_level_name(window_probe.IL_MEDIUM), "medium")
        self.assertEqual(window_probe.integrity_level_name(window_probe.IL_MEDIUM_PLUS), "medium_plus")
        self.assertEqual(window_probe.integrity_level_name(window_probe.IL_HIGH), "high")
        self.assertEqual(window_probe.integrity_level_name(window_probe.IL_SYSTEM), "system")
        self.assertEqual(window_probe.integrity_level_name(None), "unknown")

    def test_current_process_integrity_level_readable_on_windows(self):
        if os.name != "nt":
            self.assertIsNone(window_probe.process_integrity_level(None))
            return
        il = window_probe.process_integrity_level(None)
        self.assertIsInstance(il, int)
        self.assertIn(
            window_probe.integrity_level_name(il),
            {"low", "medium", "medium_plus", "high", "system"},
        )

    def test_probe_uipi_status_matching_and_higher_self(self):
        matched = window_probe.probe_uipi_status(
            self_il=window_probe.IL_MEDIUM,
            target_il=window_probe.IL_MEDIUM,
        )
        self.assertFalse(matched["blocked"])
        self.assertEqual(matched["reason"], "ok")

        higher = window_probe.probe_uipi_status(
            self_il=window_probe.IL_HIGH,
            target_il=window_probe.IL_MEDIUM,
        )
        self.assertFalse(higher["blocked"])
        self.assertEqual(higher["reason"], "ok")

    def test_probe_uipi_status_detects_target_higher_than_self(self):
        status = window_probe.probe_uipi_status(
            self_il=window_probe.IL_MEDIUM,
            target_il=window_probe.IL_HIGH,
        )
        self.assertTrue(status["blocked"])
        self.assertEqual(status["reason"], "uipi_il_mismatch")
        self.assertIn("UIPI", status["message_zh"])
        self.assertIn("medium", status["message_zh"])
        self.assertIn("high", status["message_zh"])
        self.assertIn("PrintWindow err=5", status["message_zh"])

    def test_probe_uipi_status_detects_print_window_err_5(self):
        status = window_probe.probe_uipi_status(
            self_il=window_probe.IL_MEDIUM,
            target_il=None,
            print_window_err=5,
        )
        self.assertTrue(status["blocked"])
        self.assertEqual(status["reason"], "print_window_access_denied")
        self.assertEqual(status["print_window_err"], 5)
        self.assertIn("err=5", status["message_zh"])
        self.assertIn("UIPI", status["message_zh"])

    def test_probe_uipi_status_unknown_target_does_not_claim_blocked(self):
        status = window_probe.probe_uipi_status(
            self_il=window_probe.IL_MEDIUM,
            target_il=None,
        )
        self.assertFalse(status["blocked"])
        self.assertEqual(status["reason"], "unknown")
        self.assertIn("无法读取", status["message_zh"])
        self.assertIn("無法讀取", status["message_zh_tw"])
        self.assertIn("unknown", status["message_en"])

    def test_diagnose_print_window_error_messages(self):
        msg5 = window_probe.diagnose_print_window_error(
            5, self_il=window_probe.IL_MEDIUM, target_il=window_probe.IL_HIGH
        )
        self.assertIn("err=5", msg5)
        self.assertIn("UIPI", msg5)
        self.assertIn("0x2000", msg5)
        self.assertIn("0x3000", msg5)
        self.assertIn("高于当前 ok-spa", msg5)

        msg5_non_higher = window_probe.diagnose_print_window_error(
            5, self_il=window_probe.IL_HIGH, target_il=window_probe.IL_MEDIUM
        )
        self.assertIn("可能由 UIPI", msg5_non_higher)
        self.assertNotIn("高于当前 ok-spa", msg5_non_higher)

        self.assertIn("err=1400", window_probe.diagnose_print_window_error(1400))
        self.assertIn("未取得", window_probe.diagnose_print_window_error(None))



if __name__ == "__main__":
    unittest.main()
