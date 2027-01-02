"""Title-bar indicator for Windows administrator mode and one-click relaunch.

Input injection, screen capture and window focus work most reliably when
ok-spa runs with normal user privileges.  On machines configured with UAC,
some users still need to run the app elevated; the status is therefore shown
in the title bar in both states.  A non-elevated process offers an in-app
restart that asks Windows (UAC) to elevate the same command.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
from typing import Callable, Sequence

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QHBoxLayout, QSizePolicy, QWidget

from ok import Logger
from ok.ui.qt.kit.buttons import Button
from ok.ui.qt.kit.feedback import Pill, show_toast
from ok.util.process import is_admin
from src.compat.ok_script.window_probe import probe_uipi_status, window_process_id
from src.ui_text import uses_simplified_chinese_ui, uses_traditional_chinese_ui

logger = Logger.get_logger(__name__)

IS_WINDOWS = os.name == "nt"

_SW_SHOWNORMAL = 1
# ShellExecuteW reports errors as legacy SE_* values (<= 32). 5 and 1223 are
# the usual results when the user dismisses the UAC prompt.
_CANCEL_CODES = frozenset((5, 1223))

_COPY = {
    "zh": {
        "admin_status": "管理员模式",
        "admin_tip": "ok-spa 当前以管理员身份运行。",
        "standard_status": "标准权限运行",
        "standard_tip": (
            "ok-spa 当前以普通用户权限运行，WGC 捕获与前台输入在此模式下工作最稳定。"
            "仅当游戏以管理员运行或检测到 UIPI 阻断（如 PrintWindow err=5）时才需要提权。"
        ),
        "uipi_status": "权限低于游戏 (UIPI)",
        "restart": "以管理员重启",
        "restart_tip": "以管理员身份重新启动 ok-spa；Windows 将显示用户账户控制确认。",
        "restarting": "正在请求…",
        "restarting_tip": "正在等待 Windows 用户账户控制授权…",
        "error_title": "无法以管理员身份重启",
        "error_code": "Windows 未能以管理员身份启动 ok-spa（错误代码 {code}）。请关闭本窗口后，右键 ok-spa 选择“以管理员身份运行”。",
        "error_generic": "无法请求管理员权限。请关闭本窗口后，右键 ok-spa 选择“以管理员身份运行”。",
    },
    "en": {
        "admin_status": "Administrator mode",
        "admin_tip": "ok-spa is running as administrator.",
        "standard_status": "Standard user mode",
        "standard_tip": (
            "ok-spa is running with standard user privileges, which is best for WGC capture "
            "and foreground input. Elevation is only needed when the game runs elevated or "
            "Windows UIPI blocks capture (e.g. PrintWindow err=5)."
        ),
        "uipi_status": "Below game privilege (UIPI)",
        "restart": "Restart as administrator",
        "restart_tip": "Restart ok-spa as administrator. Windows will ask for confirmation.",
        "restarting": "Requesting…",
        "restarting_tip": "Waiting for Windows User Account Control approval…",
        "error_title": "Administrator restart failed",
        "error_code": "Windows could not start ok-spa as administrator (error code {code}). Close this window, then right-click ok-spa and choose “Run as administrator”.",
        "error_generic": "Could not request administrator rights. Close this window, then right-click ok-spa and choose “Run as administrator”.",
    },
    "zh_TW": {
        'admin_status': '管理員模式',
        'admin_tip': 'ok-spa 當前以管理員身份運行。',
        'standard_status': '標準權限運行',
        'standard_tip': (
            'ok-spa 當前以普通用戶權限運行，WGC 捕獲與前台輸入在此模式下工作最穩定。'
            '僅當遊戲以管理員運行或檢測到 UIPI 阻斷（如 PrintWindow err=5）時才需要提權。'
        ),
        'uipi_status': '權限低於遊戲 (UIPI)',
        'restart': '以管理員重啟',
        'restart_tip': '以管理員身份重新啟動 ok-spa；Windows 將顯示用戶賬戶控制確認。',
        'restarting': '正在請求…',
        'restarting_tip': '正在等待 Windows 用戶賬戶控制授權…',
        'error_title': '無法以管理員身份重啟',
        'error_code': 'Windows 未能以管理員身份啟動 ok-spa（錯誤代碼 {code}）。請關閉本窗口後，右鍵 ok-spa 選擇“以管理員身份運行”。',
        'error_generic': '無法請求管理員權限。請關閉本窗口後，右鍵 ok-spa 選擇“以管理員身份運行”。',
    },
}


def _copy() -> dict[str, str]:
    """Return UI copy for the configured interface language."""
    if uses_simplified_chinese_ui():
        return _COPY["zh"]
    if uses_traditional_chinese_ui():
        return _COPY["zh_TW"]
    return _COPY["en"]


def _localized_uipi_message(status: dict) -> str:
    """Pick UIPI diagnostic text for the active UI language without cross-script fallback."""
    if uses_simplified_chinese_ui():
        return str(status.get("message_zh") or "")
    if uses_traditional_chinese_ui():
        return str(status.get("message_zh_tw") or "")
    return str(status.get("message_en") or "")


def elevated_launch_command(
    executable: str | None = None,
    original_argv: Sequence[str] | None = None,
) -> tuple[str, str]:
    """Return the executable and quoted arguments that re-run this process.

    ``sys.orig_argv`` keeps interpreter options that are absent from
    ``sys.argv``.  This is the same command convention the pyappify updater
    uses when it relaunches a running app.
    """
    executable = str(sys.executable if executable is None else executable)
    original = list(getattr(sys, "orig_argv", ()) if original_argv is None else original_argv)
    if not original:
        original = [executable, *sys.argv]
    return executable, subprocess.list2cmdline(original[1:])


def request_elevation(executable: str, parameters: str, working_directory: str) -> int:
    """Ask Windows to launch ``executable`` elevated and return ShellExecuteW's result."""
    if not IS_WINDOWS:
        return 0
    shell_execute = ctypes.WinDLL("shell32", use_last_error=True).ShellExecuteW
    shell_execute.argtypes = [
        ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_wchar_p,
        ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_int,
    ]
    shell_execute.restype = ctypes.c_void_p
    result = shell_execute(
        None, "runas", executable, parameters or None, working_directory or None, _SW_SHOWNORMAL,
    )
    return int(result or 0)


def _launch_elevated_copy() -> int:
    executable, parameters = elevated_launch_command()
    return request_elevation(executable, parameters, os.getcwd())


def _quit_application() -> None:
    from ok import og

    og.app.quit()


def _current_game_hwnd() -> int | None:
    try:
        from ok import og

        hwnd_window = getattr(getattr(og, "device_manager", None), "hwnd_window", None)
        hwnd = getattr(hwnd_window, "hwnd", None)
        if isinstance(hwnd, int) and hwnd > 0:
            return hwnd
    except Exception:
        return None
    return None


class AdminModeStatus(QWidget):
    """Title-bar pill showing elevation / UIPI state and conditional relaunch.

    Standard user mode stays neutral and hides the elevation prompt unless the
    read-only UIPI probe reports that the target game runs at a higher
    integrity level or ``PrintWindow`` failed with ``ERROR_ACCESS_DENIED (5)``.
    """

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        elevated: bool | None = None,
        uipi_status: dict | None = None,
        target_hwnd: int | None = None,
        launcher: Callable[[], int] | None = None,
        quit_application: Callable[[], None] | None = None,
        poll_interval_ms: int = 1000,
        auto_poll: bool = True,
    ):
        super().__init__(parent)
        self.setObjectName("adminModeStatus")
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        self._copy = _copy()
        self._is_elevated = bool(is_admin() if elevated is None else elevated)
        self._launcher = launcher or _launch_elevated_copy
        self._quit_application = quit_application or _quit_application
        self._restarting = False
        self._last_observed_hwnd: int | None = None
        self._last_observed_pid: int = 0
        if uipi_status is None and not self._is_elevated:
            hwnd = target_hwnd if target_hwnd is not None else _current_game_hwnd()
            self._last_observed_hwnd = hwnd
            self._last_observed_pid = window_process_id(hwnd) if hwnd else 0
            uipi_status = probe_uipi_status(hwnd) if hwnd else probe_uipi_status(None)
        elif target_hwnd is not None:
            self._last_observed_hwnd = target_hwnd
            self._last_observed_pid = window_process_id(target_hwnd) if target_hwnd else 0
        self._uipi_status = dict(uipi_status or {"blocked": False, "reason": "ok"})

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        self.indicator = Pill("", "neutral")
        self.indicator.setObjectName("adminModeIndicator")
        layout.addWidget(self.indicator, 0, Qt.AlignmentFlag.AlignVCenter)

        self.restart_button = Button(
            self._copy["restart"], "refresh", variant="tonal", size="small",
        )
        self.restart_button.setObjectName("restartAsAdminButton")
        self.restart_button.setToolTip(self._copy["restart_tip"])
        self.restart_button.setAccessibleName(self._copy["restart"])
        self.restart_button.setAccessibleDescription(self._copy["restart_tip"])
        self.restart_button.clicked.connect(self._request_restart)
        layout.addWidget(self.restart_button, 0, Qt.AlignmentFlag.AlignVCenter)
        self._apply_status_state()

        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(max(100, int(poll_interval_ms)))
        self._poll_timer.timeout.connect(self._poll_game_window)
        if auto_poll and IS_WINDOWS and not self._is_elevated:
            self._poll_timer.start()

    @property
    def is_elevated(self) -> bool:
        return self._is_elevated

    @property
    def uipi_status(self) -> dict:
        return dict(self._uipi_status)

    @property
    def needs_elevation(self) -> bool:
        return (not self._is_elevated) and bool(self._uipi_status.get("blocked"))

    def _apply_status_state(self) -> None:
        if self._is_elevated:
            label = self._copy["admin_status"]
            tip = self._copy["admin_tip"]
            tone = "success"
            show_button = False
        elif self._uipi_status.get("blocked"):
            label = self._copy["uipi_status"]
            tip = _localized_uipi_message(self._uipi_status) or self._copy["standard_tip"]
            tone = "warning"
            show_button = True
        else:
            label = self._copy["standard_status"]
            tip = (
                _localized_uipi_message(self._uipi_status)
                if self._uipi_status.get("reason") == "unknown"
                else ""
            ) or self._copy["standard_tip"]
            tone = "neutral"
            show_button = False
        self.indicator.setText(label)
        self.indicator.set_tone(tone)
        self.indicator.setToolTip(tip)
        self.indicator.setAccessibleName(label)
        self.indicator.setAccessibleDescription(tip)
        self.restart_button.setVisible(show_button)

    def closeEvent(self, event) -> None:
        if hasattr(self, "_poll_timer") and self._poll_timer.isActive():
            self._poll_timer.stop()
        super().closeEvent(event)

    def _poll_game_window(self) -> None:
        if self._is_elevated:
            self._poll_timer.stop()
            return
        hwnd = _current_game_hwnd()
        pid = window_process_id(hwnd) if hwnd else 0
        if hwnd != self._last_observed_hwnd or pid != self._last_observed_pid:
            self.refresh_uipi_status(hwnd)

    def refresh_uipi_status(
        self,
        hwnd: int | None = None,
        *,
        print_window_err: int | None = None,
        uipi_status: dict | None = None,
    ) -> dict:
        """Re-evaluate UIPI mismatch against ``hwnd`` (or an injected result)."""
        if self._is_elevated:
            self._uipi_status = {"blocked": False, "reason": "elevated"}
        elif uipi_status is not None:
            self._uipi_status = dict(uipi_status)
        else:
            target = hwnd if hwnd is not None else _current_game_hwnd()
            self._last_observed_hwnd = target
            self._last_observed_pid = window_process_id(target) if target else 0
            self._uipi_status = probe_uipi_status(target, print_window_err=print_window_err)
        self._apply_status_state()
        return self.uipi_status

    def _restore_restart_button(self) -> None:
        self.restart_button.setText(self._copy["restart"])
        self.restart_button.setToolTip(self._copy["restart_tip"])
        self.restart_button.setAccessibleName(self._copy["restart"])
        self.restart_button.setAccessibleDescription(self._copy["restart_tip"])
        self.restart_button.setEnabled(True)

    def _request_restart(self) -> None:
        if self._restarting or self._is_elevated:
            return
        self._restarting = True
        self.restart_button.setText(self._copy["restarting"])
        self.restart_button.setToolTip(self._copy["restarting_tip"])
        self.restart_button.setAccessibleName(self._copy["restarting"])
        self.restart_button.setAccessibleDescription(self._copy["restarting_tip"])
        self.restart_button.setEnabled(False)
        # Let the disabled/requesting state paint before UAC blocks this thread.
        QTimer.singleShot(0, self._launch_elevated)

    def _launch_elevated(self) -> None:
        try:
            result = int(self._launcher())
        except Exception:
            logger.exception("Could not request an elevated ok-spa process")
            self._restart_failed(None)
            return
        if result in _CANCEL_CODES:
            self._restarting = False
            self._restore_restart_button()
            return
        if result > 32:
            logger.info("Requested an elevated ok-spa process; closing this instance.")
            try:
                self._quit_application()
            except Exception:
                logger.exception("Could not close ok-spa after launching its elevated process")
                self._restart_failed(None)
            return
        self._restarting = False
        self._restore_restart_button()
        logger.error(f"ShellExecuteW(runas) failed with code {result}")
        self._restart_failed(result)

    def _restart_failed(self, code: int | None) -> None:
        self._restarting = False
        self._restore_restart_button()
        message = (
            self._copy["error_generic"] if code is None
            else self._copy["error_code"].format(code=code)
        )
        show_toast(
            self, message, self._copy["error_title"], "danger", duration=8000,
        )


def install_admin_mode(window) -> AdminModeStatus | None:
    """Install the elevation status in ``window``'s title bar, once.

    Returns ``None`` outside Windows or when the window has no kit title bar.
    """
    if not IS_WINDOWS:
        return None
    find_child = getattr(window, "findChild", None)
    if find_child is None:
        return None
    existing = find_child(AdminModeStatus, "adminModeStatus")
    if existing is not None:
        return existing
    title_bar = getattr(window, "title_bar", None)
    content = getattr(title_bar, "content", None)
    if content is None:
        return None
    status = AdminModeStatus(title_bar)
    content.addWidget(status, 0, Qt.AlignmentFlag.AlignVCenter)
    return status
