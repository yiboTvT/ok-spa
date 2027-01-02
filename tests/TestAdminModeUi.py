import os
import subprocess
import sys
import textwrap
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import src.admin_mode_ui as admin_ui
from src.admin_mode_ui import AdminModeStatus, elevated_launch_command


ROOT = Path(__file__).resolve().parents[1]


class TestAdminModeHelpers(unittest.TestCase):
    def test_elevated_launch_preserves_options_and_quotes_arguments(self):
        executable = r"C:\Program Files\ok-spa\pythonw.exe"
        original = [
            r"C:\old-target\python.exe",
            "-I",
            r"C:\Program Files\ok-spa\main.py",
            "two words",
            'a"quote',
            "",
        ]
        actual_executable, parameters = elevated_launch_command(executable, original)
        self.assertEqual(actual_executable, executable)
        self.assertEqual(parameters, subprocess.list2cmdline(original[1:]))

    def test_elevated_launch_falls_back_to_current_executable_and_argv(self):
        with patch.object(sys, "argv", [r"C:\app\main.py", "with space"]):
            executable, parameters = elevated_launch_command(r"C:\app\pythonw.exe", [])
        self.assertEqual(executable, r"C:\app\pythonw.exe")
        self.assertEqual(parameters, subprocess.list2cmdline([r"C:\app\main.py", "with space"]))

    def test_request_elevation_uses_windows_runas(self):
        calls = {}

        def shell_execute(hwnd, verb, file, parameters, directory, show):
            calls.update(
                hwnd=hwnd, verb=verb, file=file, parameters=parameters,
                directory=directory, show=show,
            )
            return 42

        fake_shell = SimpleNamespace(ShellExecuteW=shell_execute)
        with (
            patch.object(admin_ui, "IS_WINDOWS", True),
            patch.object(admin_ui.ctypes, "WinDLL", return_value=fake_shell, create=True) as win_dll,
        ):
            result = admin_ui.request_elevation(
                r"C:\app\pythonw.exe", r'"C:\app\main.py"', r"C:\app",
            )
        self.assertEqual(result, 42)
        win_dll.assert_called_once_with("shell32", use_last_error=True)
        self.assertEqual(
            calls,
            {
                "hwnd": None,
                "verb": "runas",
                "file": r"C:\app\pythonw.exe",
                "parameters": r'"C:\app\main.py"',
                "directory": r"C:\app",
                "show": 1,
            },
        )

    def test_request_elevation_is_a_noop_off_windows(self):
        with patch.object(admin_ui, "IS_WINDOWS", False):
            self.assertEqual(admin_ui.request_elevation("python", "main.py", "."), 0)

    def test_install_ignores_windows_without_kit_title_bar(self):
        with patch.object(admin_ui, "IS_WINDOWS", True):
            self.assertIsNone(admin_ui.install_admin_mode(SimpleNamespace()))
            self.assertIsNone(admin_ui.install_admin_mode(SimpleNamespace(title_bar=SimpleNamespace())))


class TestAdminModeWidgets(unittest.TestCase):
    def test_title_bar_status_and_relaunch_states(self):
        script = textwrap.dedent(
            """
            import os
            from unittest.mock import patch

            from PySide6.QtWidgets import QApplication, QVBoxLayout, QWidget

            app = QApplication.instance() or QApplication([])
            import src.admin_mode_ui as admin_ui
            from src.admin_mode_ui import AdminModeStatus, install_admin_mode
            from ok.ui.qt.kit import theme
            from ok.ui.qt.kit.window import TitleBar

            class Host(QWidget):
                def __init__(self, width=1120):
                    super().__init__()
                    self.resize(width, 92)
                    self.title_bar = TitleBar(self)
                    self.title_bar.set_title('ok-spa')
                    self.title_bar.set_badge('v1.4.2-beta.1')
                    layout = QVBoxLayout(self)
                    layout.setContentsMargins(0, 0, 0, 0)
                    layout.setSpacing(0)
                    layout.addWidget(self.title_bar)
                    layout.addStretch(1)
                    theme.install(self)

            def settle():
                for _ in range(4):
                    app.processEvents()

            def save(host, name):
                folder = os.environ.get('ADMIN_UI_SNAPSHOT_DIR')
                if folder:
                    os.makedirs(folder, exist_ok=True)
                    assert host.grab().save(os.path.join(folder, name + '.png'))

            with patch.object(admin_ui, 'IS_WINDOWS', False):
                skipped = Host()
                assert install_admin_mode(skipped) is None
                skipped.close()

            host = Host()
            events = []

            def launch():
                events.append('launch')
                return 42

            def quit_app():
                events.append('quit')

            with (
                patch.object(admin_ui, 'IS_WINDOWS', True),
                patch.object(admin_ui, 'uses_simplified_chinese_ui', return_value=True),
                patch.object(admin_ui, 'is_admin', return_value=False),
                patch.object(admin_ui, 'probe_uipi_status', return_value={'blocked': False, 'reason': 'ok'}),
                patch.object(admin_ui, '_launch_elevated_copy', side_effect=launch),
                patch.object(admin_ui, '_quit_application', side_effect=quit_app),
            ):
                status = install_admin_mode(host)
                assert status is not None
                assert status is install_admin_mode(host), 'install must be idempotent'
                assert len(host.findChildren(AdminModeStatus)) == 1
                assert status.indicator.text() == '标准权限运行'
                assert status.indicator.property('tone') == 'neutral'
                assert '仅当' in status.indicator.toolTip()
                assert status.restart_button.isHidden()
                assert not status.needs_elevation

                host.show()
                settle()
                assert status.indicator.isVisible()
                assert not status.restart_button.isVisible()
                save(host, 'standard_zh')

                status.refresh_uipi_status(uipi_status={
                    'blocked': True,
                    'reason': 'print_window_access_denied',
                    'message_zh': '检测到 PrintWindow err=5（UIPI 隔离）',
                    'message_en': 'PrintWindow err=5 (UIPI blocked)',
                })
                settle()
                assert status.needs_elevation
                assert status.indicator.text() == '权限低于游戏 (UIPI)'
                assert status.indicator.property('tone') == 'warning'
                assert 'err=5' in status.indicator.toolTip()
                assert status.restart_button.text() == '以管理员重启'
                assert status.restart_button._icon_source == 'refresh'
                assert status.restart_button.isVisible()
                assert status.restart_button._icon_label.isVisible()
                assert status.restart_button.isEnabled()
                assert host.title_bar.rect().contains(status.geometry())
                button_center = status.restart_button.mapTo(
                    host.title_bar, status.restart_button.rect().center(),
                )
                assert host.title_bar.is_drag_area(button_center) is False
                save(host, 'uipi_warning_zh')

                status.restart_button.click()
                assert events == [], 'elevation must be queued so the requesting state can paint'
                assert not status.restart_button.isEnabled()
                assert status.restart_button.text() == '正在请求…'
                assert '用户账户控制' in status.restart_button.toolTip()
                settle()
                assert events == ['launch', 'quit']
            host.close()

            admin_host = Host()
            with (
                patch.object(admin_ui, 'IS_WINDOWS', True),
                patch.object(admin_ui, 'uses_simplified_chinese_ui', return_value=True),
                patch.object(admin_ui, 'is_admin', return_value=True),
            ):
                admin_status = install_admin_mode(admin_host)
                assert admin_status.indicator.text() == '管理员模式'
                assert admin_status.indicator.property('tone') == 'success'
                assert '管理员身份' in admin_status.indicator.toolTip()
                assert admin_status.restart_button.isHidden()
                admin_host.show()
                settle()
                assert admin_status.indicator.isVisible()
                assert not admin_status.restart_button.isVisible()
                assert admin_host.title_bar.rect().contains(admin_status.geometry())
                save(admin_host, 'admin_zh')
            admin_host.close()

            english_host = Host(960)
            with (
                patch.object(admin_ui, 'IS_WINDOWS', True),
                patch.object(admin_ui, 'uses_simplified_chinese_ui', return_value=False),
                patch.object(admin_ui, 'is_admin', return_value=False),
                patch.object(admin_ui, 'probe_uipi_status', return_value={'blocked': False, 'reason': 'ok'}),
            ):
                english_status = install_admin_mode(english_host)
                assert english_status.indicator.text() == 'Standard user mode'
                assert english_status.indicator.property('tone') == 'neutral'
                assert english_status.restart_button.isHidden()
                english_status.refresh_uipi_status(uipi_status={
                    'blocked': True,
                    'reason': 'uipi_il_mismatch',
                    'message_zh': 'UIPI 失配',
                    'message_en': 'UIPI mismatch',
                })
                assert english_status.indicator.text() == 'Below game privilege (UIPI)'
                assert english_status.restart_button.text() == 'Restart as administrator'
                english_host.show()
                settle()
                assert english_status.restart_button.isVisible()
                assert english_host.title_bar.rect().contains(english_status.geometry())
                save(english_host, 'non_admin_en')
            english_host.close()

            with patch.object(admin_ui, 'uses_simplified_chinese_ui', return_value=True):
                for cancel_code in (5, 1223):
                    calls = []

                    def cancelled_launch(code=cancel_code):
                        calls.append('launch')
                        return code

                    cancelled = AdminModeStatus(
                        elevated=False, launcher=cancelled_launch,
                        quit_application=lambda: calls.append('quit'),
                    )
                    with patch.object(admin_ui, 'show_toast') as toast:
                        cancelled.restart_button.click()
                        settle()
                        assert calls == ['launch'], 'cancelling UAC must not close the running app'
                        assert toast.call_count == 0, 'cancelling UAC is not an error'
                    assert cancelled.restart_button.isEnabled()
                    assert cancelled.restart_button.text() == '以管理员重启'
                    assert '用户账户控制' in cancelled.restart_button.toolTip()
                    cancelled.deleteLater()

                calls = []
                failed = AdminModeStatus(
                    elevated=False, launcher=lambda: (calls.append('launch') or 2),
                    quit_application=lambda: calls.append('quit'),
                )
                with patch.object(admin_ui, 'show_toast') as toast:
                    failed.restart_button.click()
                    settle()
                    assert calls == ['launch']
                    toast.assert_called_once()
                    args = toast.call_args.args
                    assert args[0] is failed
                    assert '错误代码 2' in args[1] and '以管理员身份运行' in args[1]
                    assert args[2] == '无法以管理员身份重启'
                    assert args[3] == 'danger'
                    assert toast.call_args.kwargs == {'duration': 8000}
                assert failed.restart_button.isEnabled()
                assert failed.restart_button.text() == '以管理员重启'
                failed.deleteLater()

                def raise_launch_error():
                    raise OSError('shell unavailable')

                broken = AdminModeStatus(
                    elevated=False, launcher=raise_launch_error,
                    quit_application=lambda: None,
                )
                with patch.object(admin_ui, 'show_toast') as toast, \
                        patch.object(admin_ui.logger, 'exception') as logged:
                    broken.restart_button.click()
                    settle()
                    logged.assert_called_once()
                    assert toast.call_count == 1
                    assert '无法请求管理员权限' in toast.call_args.args[1]
                assert broken.restart_button.isEnabled()
                broken.deleteLater()

            with (
                patch.object(admin_ui, 'IS_WINDOWS', True),
                patch.object(admin_ui, 'uses_simplified_chinese_ui', return_value=False),
                patch.object(admin_ui, 'uses_traditional_chinese_ui', return_value=True),
                patch.object(admin_ui, 'is_admin', return_value=False),
                patch.object(admin_ui, 'probe_uipi_status', return_value={'blocked': False, 'reason': 'ok'}),
            ):
                tw_status = AdminModeStatus(elevated=False, auto_poll=False)
                assert tw_status.indicator.text() == '標準權限運行'
                tw_status.refresh_uipi_status(uipi_status={
                    'blocked': True,
                    'reason': 'uipi_il_mismatch',
                    'message_zh': '检测到 UIPI 失配',
                    'message_zh_tw': '檢測到 UIPI 失配',
                    'message_en': 'UIPI mismatch',
                })
                assert tw_status.indicator.text() == '權限低於遊戲 (UIPI)'
                assert tw_status.indicator.toolTip() == '檢測到 UIPI 失配'
                assert 'UIPI mismatch' != tw_status.indicator.toolTip()
                tw_status.refresh_uipi_status(uipi_status={
                    'blocked': True,
                    'reason': 'uipi_il_mismatch',
                    'message_zh': '简中回退提示',
                    'message_en': 'English should not appear in zh_TW',
                })
                # Missing message_zh_tw falls back to zh_TW _COPY tooltip, never Simplified or English.
                assert tw_status.indicator.toolTip() == admin_ui._COPY['zh_TW']['standard_tip']
                assert tw_status.indicator.toolTip() != '简中回退提示'
                assert tw_status.indicator.toolTip() != 'English should not appear in zh_TW'
                tw_status.deleteLater()

            poll_host = Host()
            hwnd_seq = [None, 1234, 1234, 5678]
            pid_map = {1234: 100, 5678: 200}
            probe_calls = []
            def fake_probe(hwnd, print_window_err=None):
                probe_calls.append(hwnd)
                if hwnd == 1234:
                    return {
                        'blocked': True,
                        'reason': 'uipi_il_mismatch',
                        'message_zh': 'PID 100 高权限',
                        'message_en': 'PID 100 elevated',
                    }
                return {'blocked': False, 'reason': 'ok' if hwnd else 'unknown'}
            with (
                patch.object(admin_ui, 'IS_WINDOWS', True),
                patch.object(admin_ui, 'uses_simplified_chinese_ui', return_value=True),
                patch.object(admin_ui, 'is_admin', return_value=False),
                patch.object(admin_ui, '_current_game_hwnd', side_effect=lambda: hwnd_seq.pop(0) if hwnd_seq else 5678),
                patch.object(admin_ui, 'window_process_id', side_effect=lambda h: pid_map.get(h, 0)),
                patch.object(admin_ui, 'probe_uipi_status', side_effect=fake_probe),
            ):
                polled = AdminModeStatus(poll_host, elevated=False, auto_poll=False)
                assert not polled.needs_elevation
                polled._poll_game_window()
                assert polled.needs_elevation
                assert polled.indicator.text() == '权限低于游戏 (UIPI)'
                polled._poll_game_window()
                assert len(probe_calls) == 2, 'unchanged hwnd/pid must not re-probe'
                polled._poll_game_window()
                assert not polled.needs_elevation
                assert len(probe_calls) == 3
            poll_host.close()

            print('ADMIN_MODE_UI_OK')
            """
        )
        env = os.environ.copy()
        env["QT_QPA_PLATFORM"] = "offscreen"
        env["PYTHONIOENCODING"] = "utf-8"
        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=90,
        )
        self.assertEqual(result.returncode, 0, msg=result.stdout + "\n" + result.stderr)
        self.assertIn("ADMIN_MODE_UI_OK", result.stdout)


if __name__ == "__main__":
    unittest.main()
