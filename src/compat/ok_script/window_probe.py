"""Read-only Win32 window probes for the foreground training click guard.

Why this adapter exists (ok-script 3.0.31)
------------------------------------------
``HwndWindow`` (``ok.device.capture_methods.hwnd_window``) publicly exposes
``hwnd``, ``visible``, ``is_foreground()`` and ``bring_to_front()``.  ok-spa
uses those directly to raise and validate the game window.  ok-script 3.0.31
has no public API for the remaining questions the safety guard needs:

* whether the window is still shown and not minimised *right now*
  (``HwndWindow.visible`` is refreshed by a 0.2 s polling thread);
* which top-level window owns a screen point, so a click can be refused when
  another window covers the recognised training target.
  ``win32gui.WindowFromPoint`` is only used internally by
  ``ok.child_session.agent_input``.

Scope, guarantees and removal
-----------------------------
``src/foreground_click.py`` (training clicks) and
``src/compat/ok_script/launcher_click.py`` (official launcher buttons) call
the hit-test/visibility functions right before a click.
``src/admin_mode_ui.py`` (title-bar elevation indicator) calls
``probe_uipi_status`` / ``window_process_id`` because ok-script 3.0.31 has no
public Integrity Level / UIPI query API on ``HwndWindow`` or ``ok.util.process``.
These functions are strictly read-only: they never send input, never read
process memory, and never change window state.  Click-guard probes fail closed
(an invalid handle, missing Win32 API or probe exception is reported as "not
safe" so the caller refuses the click); IL probes return ``None`` / ``unknown``.

Remove this adapter when ok-script ships a public hit-test/occlusion query on
``HwndWindow`` (or ``interaction.click`` itself refuses covered targets and
checks visibility) and a public IL/UIPI status helper; then call the framework
API instead.
``TestWindowProbeContract`` in ``tests/TestInputGuard.py`` pins the
ok-script 3.0.31 ``HwndWindow`` attributes the guard relies on.
"""

from __future__ import annotations

import ctypes
import os

try:
    from ctypes import wintypes
except ImportError:  # pragma: no cover - non-Windows
    wintypes = None

_GA_ROOT = 2
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_TOKEN_QUERY = 0x0008
_TOKEN_INTEGRITY_LEVEL = 25
_ERROR_ACCESS_DENIED = 5
_ERROR_INSUFFICIENT_BUFFER = 122

IL_UNTRUSTED = 0x0000
IL_LOW = 0x1000
IL_MEDIUM = 0x2000
IL_MEDIUM_PLUS = 0x2100
IL_HIGH = 0x3000
IL_SYSTEM = 0x4000

_IL_NAMES = (
    (IL_SYSTEM, "system"),
    (IL_HIGH, "high"),
    (IL_MEDIUM_PLUS, "medium_plus"),
    (IL_MEDIUM, "medium"),
    (IL_LOW, "low"),
    (IL_UNTRUSTED, "untrusted"),
)


if wintypes is not None:
    class _SID_AND_ATTRIBUTES(ctypes.Structure):
        _fields_ = [("Sid", ctypes.c_void_p), ("Attributes", wintypes.DWORD)]


    class _TOKEN_MANDATORY_LABEL(ctypes.Structure):
        _fields_ = [("Label", _SID_AND_ATTRIBUTES)]
else:  # pragma: no cover - non-Windows
    _SID_AND_ATTRIBUTES = None
    _TOKEN_MANDATORY_LABEL = None


def _win32gui():
    import win32gui

    return win32gui


def window_root(hwnd) -> int:
    """Return the top-level (root) window that owns ``hwnd`` (0 when unknown)."""
    try:
        handle = int(hwnd)
    except (TypeError, ValueError):
        return 0
    if handle <= 0:
        return 0
    try:
        root = _win32gui().GetAncestor(handle, _GA_ROOT)
    except Exception:
        root = 0
    return int(root or handle)


def is_window_shown(hwnd) -> bool:
    """Whether ``hwnd`` is a live, visible, non-minimised window right now."""
    try:
        handle = int(hwnd)
    except (TypeError, ValueError):
        return False
    if handle <= 0:
        return False
    try:
        gui = _win32gui()
        return bool(
            gui.IsWindow(handle)
            and gui.IsWindowVisible(handle)
            and not gui.IsIconic(handle)
        )
    except Exception:
        return False


def point_hits_window(root_hwnd, screen_x, screen_y) -> bool:
    """Whether the top-level window under a screen point is ``root_hwnd``.

    ``False`` means the target is covered by another window (or the probe
    failed), so the caller must not click.
    """
    try:
        root = int(root_hwnd)
        point = (int(screen_x), int(screen_y))
    except (TypeError, ValueError):
        return False
    if root <= 0:
        return False
    try:
        hit = int(_win32gui().WindowFromPoint(point) or 0)
    except Exception:
        return False
    if hit <= 0:
        return False
    return window_root(hit) == root


def integrity_level_name(rid: int | None) -> str:
    """Return a readable name for a Windows mandatory integrity level RID."""
    if rid is None:
        return "unknown"
    try:
        value = int(rid)
    except (TypeError, ValueError):
        return "unknown"
    for threshold, name in _IL_NAMES:
        if value >= threshold:
            return name
    return "unknown"


def window_process_id(hwnd) -> int:
    """Return the owning PID for ``hwnd`` (0 when invalid or unavailable)."""
    if os.name != "nt":
        return 0
    try:
        handle = int(hwnd)
    except (TypeError, ValueError):
        return 0
    if handle <= 0:
        return 0
    try:
        import win32process

        _, pid = win32process.GetWindowThreadProcessId(handle)
        return int(pid or 0)
    except Exception:
        return 0


def _sid_integrity_rid(advapi32, sid_ptr) -> int | None:
    if not sid_ptr:
        return None
    count_ptr = advapi32.GetSidSubAuthorityCount(sid_ptr)
    if not count_ptr:
        return None
    count = int(ctypes.cast(count_ptr, ctypes.POINTER(ctypes.c_ubyte)).contents.value)
    if count <= 0:
        return None
    rid_ptr = advapi32.GetSidSubAuthority(sid_ptr, count - 1)
    if not rid_ptr:
        return None
    return int(ctypes.cast(rid_ptr, ctypes.POINTER(wintypes.DWORD)).contents.value)


def process_integrity_level(pid: int | None = None) -> int | None:
    """Read-only Windows Integrity Level RID for ``pid`` (or current process).

    Uses only ``PROCESS_QUERY_LIMITED_INFORMATION`` and ``TOKEN_QUERY``.
    Never reads process memory, injects code or opens write handles.
    Returns ``None`` off Windows or when access is denied.
    """
    if os.name != "nt":
        return None
    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    except OSError:
        return None

    kernel32.GetCurrentProcess.argtypes = []
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL

    advapi32.OpenProcessToken.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE)]
    advapi32.OpenProcessToken.restype = wintypes.BOOL
    advapi32.GetTokenInformation.argtypes = [
        wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD),
    ]
    advapi32.GetTokenInformation.restype = wintypes.BOOL
    advapi32.GetSidSubAuthorityCount.argtypes = [ctypes.c_void_p]
    advapi32.GetSidSubAuthorityCount.restype = ctypes.c_void_p
    advapi32.GetSidSubAuthority.argtypes = [ctypes.c_void_p, wintypes.DWORD]
    advapi32.GetSidSubAuthority.restype = ctypes.c_void_p

    owns_proc_handle = pid is not None
    if pid is None:
        proc_handle = kernel32.GetCurrentProcess()
    else:
        try:
            target_pid = int(pid)
        except (TypeError, ValueError):
            return None
        if target_pid <= 0:
            return None
        proc_handle = kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, target_pid)
        if not proc_handle:
            return None

    token_handle = wintypes.HANDLE()
    try:
        if not advapi32.OpenProcessToken(proc_handle, _TOKEN_QUERY, ctypes.byref(token_handle)):
            return None
        size = wintypes.DWORD(0)
        advapi32.GetTokenInformation(token_handle, _TOKEN_INTEGRITY_LEVEL, None, 0, ctypes.byref(size))
        if size.value == 0:
            return None
        buf = ctypes.create_string_buffer(size.value)
        if not advapi32.GetTokenInformation(
            token_handle, _TOKEN_INTEGRITY_LEVEL, buf, size.value, ctypes.byref(size)
        ):
            return None
        label = ctypes.cast(buf, ctypes.POINTER(_TOKEN_MANDATORY_LABEL)).contents
        return _sid_integrity_rid(advapi32, label.Label.Sid)
    except Exception:
        return None
    finally:
        if token_handle:
            kernel32.CloseHandle(token_handle)
        if owns_proc_handle and proc_handle:
            kernel32.CloseHandle(proc_handle)


def window_integrity_level(hwnd) -> int | None:
    """Return the Integrity Level RID of the process owning ``hwnd``."""
    pid = window_process_id(hwnd)
    if pid <= 0:
        return None
    return process_integrity_level(pid)


def diagnose_print_window_error(
    error_code: int | None,
    *,
    self_il: int | None = None,
    target_il: int | None = None,
) -> str:
    """Return an actionable Chinese diagnostic for ``PrintWindow`` failures."""
    if error_code == _ERROR_ACCESS_DENIED:
        detail = ""
        if self_il is not None and target_il is not None:
            detail = (
                f"（当前 ok-spa: {integrity_level_name(self_il)} / 0x{self_il:X}，"
                f"目标游戏: {integrity_level_name(target_il)} / 0x{target_il:X}）"
            )
        if self_il is not None and target_il is not None and target_il > self_il:
            cause = "目标游戏窗口权限级别高于当前 ok-spa 进程，后台截图与消息输入会被系统拦截。"
        else:
            cause = "可能由 UIPI 或权限不匹配导致后台截图与消息输入被系统拦截。"
        return (
            f"检测到 PrintWindow 访问被拒绝（err=5，UIPI 隔离）{detail}："
            f"{cause}"
            "请关闭后以与游戏相同的管理员权限重启 ok-spa，或改用同权限的 WGC 捕获。"
        )
    if error_code is None:
        return "PrintWindow 调用失败（未取得 Win32 错误码）。"
    return f"PrintWindow 调用失败（err={error_code}）。"


def probe_uipi_status(
    hwnd=None,
    *,
    self_il: int | None = None,
    target_il: int | None = None,
    print_window_err: int | None = None,
) -> dict:
    """Compare current process IL with target window IL (strictly read-only).

    ``self_il``, ``target_il`` and ``print_window_err`` are injectable for
    deterministic unit tests.
    """
    resolved_self = process_integrity_level(None) if self_il is None else self_il
    target_pid = 0
    if target_il is None and hwnd is not None:
        target_pid = window_process_id(hwnd)
        resolved_target = process_integrity_level(target_pid) if target_pid > 0 else None
    else:
        resolved_target = target_il

    self_name = integrity_level_name(resolved_self)
    target_name = integrity_level_name(resolved_target)

    if print_window_err == _ERROR_ACCESS_DENIED:
        return {
            "self_il": resolved_self,
            "self_il_name": self_name,
            "target_il": resolved_target,
            "target_il_name": target_name,
            "target_pid": target_pid,
            "blocked": True,
            "reason": "print_window_access_denied",
            "print_window_err": _ERROR_ACCESS_DENIED,
            "message_zh": diagnose_print_window_error(
                _ERROR_ACCESS_DENIED, self_il=resolved_self, target_il=resolved_target
            ),
            "message_zh_tw": (
                "檢測到 PrintWindow 訪問被拒絕（err=5，UIPI 隔離）。"
                "可能由遊戲窗口權限高於 ok-spa 導致；請以與遊戲相同的管理員權限重啟 ok-spa。"
            ),
            "message_en": (
                "PrintWindow was denied by Windows UIPI (err=5). "
                "The game window may be running at a higher integrity level than ok-spa; "
                "restart ok-spa with matching administrator privileges."
            ),
        }

    if resolved_self is not None and resolved_target is not None:
        if resolved_target > resolved_self:
            return {
                "self_il": resolved_self,
                "self_il_name": self_name,
                "target_il": resolved_target,
                "target_il_name": target_name,
                "target_pid": target_pid,
                "blocked": True,
                "reason": "uipi_il_mismatch",
                "print_window_err": print_window_err,
                "message_zh": (
                    f"检测到权限级别失配（UIPI）：当前 ok-spa 为 {self_name}（0x{resolved_self:X}），"
                    f"游戏窗口为 {target_name}（0x{resolved_target:X}）。"
                    "Windows 会拦截跨完整性级别的截图（如 PrintWindow err=5）与键鼠输入，"
                    "建议点击“以管理员重启”以匹配游戏权限。"
                ),
                "message_zh_tw": (
                    f"檢測到權限級別失配（UIPI）：當前 ok-spa 為 {self_name}（0x{resolved_self:X}），"
                    f"遊戲窗口為 {target_name}（0x{resolved_target:X}）。"
                    "Windows 會攔截跨完整性級別的截圖（如 PrintWindow err=5）與鍵鼠輸入，"
                    "建議點擊「以管理員重啟」以匹配遊戲權限。"
                ),
                "message_en": (
                    f"Integrity level mismatch (UIPI): ok-spa is {self_name} (0x{resolved_self:X}) "
                    f"while the game is {target_name} (0x{resolved_target:X}). "
                    "Windows may block capture (e.g. PrintWindow err=5) and input; "
                    "restart ok-spa as administrator to match the game."
                ),
            }
        return {
            "self_il": resolved_self,
            "self_il_name": self_name,
            "target_il": resolved_target,
            "target_il_name": target_name,
            "target_pid": target_pid,
            "blocked": False,
            "reason": "ok",
            "print_window_err": print_window_err,
            "message_zh": (
                f"权限级别匹配（ok-spa: {self_name}，游戏: {target_name}），未检测到 UIPI 阻断。"
            ),
            "message_zh_tw": (
                f"權限級別匹配（ok-spa: {self_name}，遊戲: {target_name}），未檢測到 UIPI 阻斷。"
            ),
            "message_en": (
                f"Integrity levels match (ok-spa: {self_name}, game: {target_name}); no UIPI block detected."
            ),
        }

    return {
        "self_il": resolved_self,
        "self_il_name": self_name,
        "target_il": resolved_target,
        "target_il_name": target_name,
        "target_pid": target_pid,
        "blocked": False,
        "reason": "unknown",
        "print_window_err": print_window_err,
        "message_zh": (
            f"ok-spa 当前以 {self_name} 权限运行，但无法读取目标游戏窗口的权限级别，"
            "暂无法判断是否存在 UIPI 阻断。"
        ),
        "message_zh_tw": (
            f"ok-spa 當前以 {self_name} 權限運行，但無法讀取目標遊戲窗口的權限級別，"
            "暫無法判斷是否存在 UIPI 阻斷。"
        ),
        "message_en": (
            f"ok-spa is running at {self_name} integrity, but the game window's integrity "
            "level could not be read; UIPI status is unknown."
        ),
    }
