"""Daily Tasks partner-gift settings.

The dialog edits a validated :class:`GiftConfig`; saving writes only the eleven
gift keys and keeps the spending-authority switch last when turning it on.
"""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy

from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout, QGroupBox,
    QHBoxLayout, QLabel, QListWidget, QPushButton, QSpinBox, QVBoxLayout, QWidget,
)

from ok.ui.qt.kit.theme import theme

from src import gift_rules as rules
from src.ui_text import tr as _tr


def _describe(value):
    """One-line summary covering every setting in a normalized config."""
    if value.enabled:
        state = _tr("已开启", "On")
    else:
        state = _tr("已关闭", "Off")
    like = _tr("只送喜欢的赠礼", "liked gifts only") if value.like_only \
        else _tr("可送其他已有赠礼", "other owned gifts allowed")
    buy = _tr("缺少时购买", "buy missing gifts") if value.buy_missing \
        else _tr("不购买", "never buy")
    preference = _tr("好感优先·仅金色", "gold only") if value.preference == rules.PREFER_AFFINITY \
        else _tr("便宜优先·仅紫色", "purple only")
    limit = _tr("不限", "unlimited") if value.coin_limit == 0 else f"{value.coin_limit:,}"
    if _tr("是", "yes") == "是":
        text = (
            f"{state} · 每日 {value.people_per_day} 位 · 每人最多 {value.items_per_person} 份 · "
            f"{like} · {buy} · {preference} · "
            f"保留 {value.coin_reserve:,} 古币 · 单次上限 {limit}"
        )
        if value.only:
            text += " · 仅限：" + "、".join(value.only)
        if value.skip:
            text += " · 跳过：" + "、".join(value.skip)
        if value.order:
            text += " · 优先：" + "、".join(value.order)
        return text
    text = (
        f"{state} · {value.people_per_day} per day · up to {value.items_per_person} each · "
        f"{like} · {buy} · {preference} · "
        f"keep {value.coin_reserve:,} · run limit {limit}"
    )
    if value.only:
        text += " · only: " + ", ".join(value.only)
    if value.skip:
        text += " · skip: " + ", ".join(value.skip)
    if value.order:
        text += " · priority: " + ", ".join(value.order)
    return text


def _gift_values(value):
    """Canonical task-config values for a normalized GiftConfig."""
    return {
        rules.CONFIG_KEY_ENABLED: value.enabled,
        rules.CONFIG_KEY_PEOPLE: value.people_per_day,
        rules.CONFIG_KEY_EACH: value.items_per_person,
        rules.CONFIG_KEY_ONLY: list(value.only),
        rules.CONFIG_KEY_SKIP: list(value.skip),
        rules.CONFIG_KEY_LIKE_ONLY: value.like_only,
        rules.CONFIG_KEY_BUY: value.buy_missing,
        rules.CONFIG_KEY_PREFERENCE: value.preference,
        rules.CONFIG_KEY_RESERVE: value.coin_reserve,
        rules.CONFIG_KEY_LIMIT: value.coin_limit,
        rules.CONFIG_KEY_ORDER: list(value.order),
    }


def commit_gift_config(config, value):
    """Write one validated setting set; the authority switch is written last.

    Turning gifts off writes the switch first; turning them on writes every
    recipient, gift and coin limit before the switch.  ``ok-script`` persists
    each accepted config write, so an interrupted dialog cannot expose an
    enabled switch with missing limits.  Returns whether all writes took.
    """
    if not isinstance(value, rules.GiftConfig):
        raise TypeError("value must be a normalized GiftConfig")
    values = _gift_values(value)
    other_keys = [
        key for key in values if key != rules.CONFIG_KEY_ENABLED
    ]
    order = other_keys + [rules.CONFIG_KEY_ENABLED] if value.enabled \
        else [rules.CONFIG_KEY_ENABLED] + other_keys
    for key in order:
        config[key] = values[key]
    return all(config.get(key) == item for key, item in values.items())


class DailyGiftOptions(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        button = QPushButton(_tr("设置同谋与赠礼", "Configure partners and gifts"))
        button.clicked.connect(self._edit)
        layout.addWidget(button)
        self.config = {}
        self.value = None

    def set_config(self, config):
        self.config = {} if config is None else config
        value = rules.normalize_config(self.config) if self.config else rules.GiftConfig()
        self.value = value
        if value is None:
            self.summary.setText(_tr(
                "赠礼设置无效，打开配置后将使用安全的默认值。",
                "The gift settings are invalid. Editing starts from safe defaults.",
            ))
        else:
            self.summary.setText(_describe(value))

    def _edit(self):
        config = self.config
        if not self.isEnabled():
            return
        value = rules.normalize_config(config) if config else rules.GiftConfig()
        dialog = GiftDialog(value or rules.GiftConfig(), self)
        if dialog.exec() and self.isEnabled() and config is self.config \
                and dialog.value is not None:
            commit_gift_config(config, dialog.value)
            self.set_config(config)


class _NameListEditor(QWidget):
    """Editable list of partner names with optional ordering."""

    def __init__(self, names, ordered, changed, parent=None):
        super().__init__(parent)
        self.changed = changed
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        add_row = QHBoxLayout()
        layout.addLayout(add_row)
        self.choice = QComboBox()
        self.choice.setEditable(True)
        self.choice.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.choice.addItems(list(dict.fromkeys([*names, *rules.NAMES])))
        self.choice.setCurrentIndex(-1)
        self.choice.setEditText("")
        self.choice.lineEdit().setPlaceholderText(_tr("选择或输入同谋名", "Pick or type a partner"))
        add_row.addWidget(self.choice, 1)
        self.add_button = QPushButton(_tr("添加", "Add"))
        self.add_button.clicked.connect(self.add_current)
        add_row.addWidget(self.add_button)
        if self.choice.lineEdit() is not None:
            self.choice.lineEdit().returnPressed.connect(self.add_current)
        self.items = QListWidget()
        self.items.setMinimumHeight(96)
        self.items.setMaximumHeight(120)
        for name in names:
            self.items.addItem(name)
        layout.addWidget(self.items)
        actions = QHBoxLayout()
        layout.addLayout(actions)
        self.up_button = None
        self.down_button = None
        if ordered:
            self.up_button = QPushButton(_tr("上移", "Up"))
            self.down_button = QPushButton(_tr("下移", "Down"))
            self.up_button.clicked.connect(lambda: self.move_current(-1))
            self.down_button.clicked.connect(lambda: self.move_current(1))
            actions.addWidget(self.up_button)
            actions.addWidget(self.down_button)
        self.remove_button = QPushButton(_tr("移除", "Remove"))
        self.remove_button.clicked.connect(self.remove_current)
        actions.addWidget(self.remove_button)

    def names(self):
        return [self.items.item(index).text() for index in range(self.items.count())]

    def add_name(self, name):
        name = str(name or "").strip()
        if not name:
            return
        existing = self.names()
        if name in existing:
            self.items.setCurrentRow(existing.index(name))
            return
        self.items.addItem(name)
        self.items.setCurrentRow(self.items.count() - 1)
        self.changed()

    def add_current(self):
        self.add_name(self.choice.currentText())
        self.choice.setCurrentIndex(-1)
        self.choice.setEditText("")

    def remove_current(self):
        index = self.items.currentRow()
        if index < 0:
            return
        self.items.takeItem(index)
        self.changed()

    def move_current(self, delta):
        index = self.items.currentRow()
        target = index + delta
        if index < 0 or target < 0 or target >= self.items.count():
            return
        item = self.items.takeItem(index)
        self.items.insertItem(target, item)
        self.items.setCurrentRow(target)
        self.changed()


class GiftDialog(QDialog):
    def __init__(self, value, parent=None):
        super().__init__(parent)
        theme.install(self)
        if isinstance(value, rules.GiftConfig):
            normalized = value
        else:
            normalized = rules.normalize_config(value) if isinstance(value, Mapping) else None
        initial = normalized or rules.GiftConfig()
        self.value = initial
        self.setWindowTitle(_tr("同谋赠礼", "Partner gifts"))
        self.resize(940, 610)
        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        intro = QLabel(_tr(
            "按名单顺序赠礼，好感达到 10 级会跳过。旧档位计划只读保存在备份中，不会用于本次赠礼。",
            "Visit partners in list order; rapport 10 is skipped. The retired tier plan is kept "
            "read-only in the backup and is never used for gifts.",
        ))
        intro.setWordWrap(True)
        layout.addWidget(intro)

        columns = QHBoxLayout()
        layout.addLayout(columns, 1)
        left = QVBoxLayout()
        right = QVBoxLayout()
        columns.addLayout(left, 1)
        columns.addLayout(right, 1)

        general = QGroupBox(_tr("赠礼范围", "Gift scope"))
        general_form = QFormLayout(general)
        self.enabled_check = QCheckBox(_tr("启用同谋赠礼", "Enable partner gifts"))
        self.enabled_check.setChecked(initial.enabled)
        general_form.addRow(self.enabled_check)
        self.people_spin = QSpinBox()
        self.people_spin.setRange(1, rules.MAX_PEOPLE)
        self.people_spin.setValue(initial.people_per_day)
        general_form.addRow(_tr("每日同谋数", "Partners per day"), self.people_spin)
        self.each_spin = QSpinBox()
        self.each_spin.setRange(1, rules.DAILY_LIMIT)
        self.each_spin.setValue(initial.items_per_person)
        general_form.addRow(_tr("每人赠礼数", "Gifts per partner"), self.each_spin)
        left.addWidget(general)

        choice = QGroupBox(_tr("赠礼偏好", "Gift choice"))
        choice_form = QFormLayout(choice)
        self.like_only_check = QCheckBox(_tr("只送带爱心的赠礼", "Only send liked gifts"))
        self.like_only_check.setChecked(initial.like_only)
        choice_form.addRow(self.like_only_check)
        self.buy_check = QCheckBox(_tr("缺少时购买赠礼", "Buy missing gifts"))
        self.buy_check.setChecked(initial.buy_missing)
        choice_form.addRow(self.buy_check)
        self.preference_combo = QComboBox()
        self.preference_combo.addItem(_tr("好感优先（只买、只送金色）", "Affinity first (gold only)"),
                                      rules.PREFER_AFFINITY)
        self.preference_combo.addItem(_tr("便宜优先（只买、只送紫色）", "Cheapest first (purple only)"),
                                      rules.PREFER_CHEAP)
        self.preference_combo.setCurrentIndex(
            0 if initial.preference == rules.PREFER_AFFINITY else 1
        )
        choice_form.addRow(_tr("赠礼品质", "Gift tier"), self.preference_combo)
        left.addWidget(choice)

        coins = QGroupBox(_tr("古币限制", "Antique coin limits"))
        coin_form = QFormLayout(coins)
        self.reserve_spin = QSpinBox()
        self.reserve_spin.setRange(0, rules.MAX_COINS)
        self.reserve_spin.setSingleStep(1000)
        self.reserve_spin.setValue(initial.coin_reserve)
        coin_form.addRow(_tr("始终保留", "Always keep"), self.reserve_spin)
        self.limit_spin = QSpinBox()
        self.limit_spin.setRange(0, rules.MAX_COINS)
        self.limit_spin.setSingleStep(1000)
        self.limit_spin.setValue(initial.coin_limit)
        coin_form.addRow(_tr("本次最多花（0 不限）", "Run limit (0 unlimited)"), self.limit_spin)
        left.addWidget(coins)
        self.preview_label = QLabel()
        self.preview_label.setWordWrap(True)
        left.addWidget(self.preview_label)
        left.addStretch(1)

        recipients = QHBoxLayout()
        right.addLayout(recipients)
        self.only_box = QGroupBox(_tr("只送给这些同谋（按顺序）", "Only these partners (in order)"))
        only_layout = QVBoxLayout(self.only_box)
        self.only_editor = _NameListEditor(initial.only, True, self._refresh_preview, self.only_box)
        only_layout.addWidget(self.only_editor)
        recipients.addWidget(self.only_box)
        self.skip_box = QGroupBox(_tr("从不送给这些同谋", "Never send to these partners"))
        skip_layout = QVBoxLayout(self.skip_box)
        self.skip_editor = _NameListEditor(initial.skip, False, self._refresh_preview, self.skip_box)
        skip_layout.addWidget(self.skip_editor)
        recipients.addWidget(self.skip_box)

        self.order_box = QGroupBox(_tr("优先顺序（其后的同谋保持角色列表顺序）",
                                        "Priority order (the rest keep roster order)"))
        order_layout = QVBoxLayout(self.order_box)
        self.order_editor = _NameListEditor(initial.order, True, self._refresh_preview, self.order_box)
        order_layout.addWidget(self.order_editor)
        right.addWidget(self.order_box)
        right.addStretch(1)

        # Attributes kept flat for callers/tests that drive individual controls.
        self.only_list = self.only_editor.items
        self.only_choice = self.only_editor.choice
        self.skip_list = self.skip_editor.items
        self.skip_choice = self.skip_editor.choice
        self.order_list = self.order_editor.items
        self.order_choice = self.order_editor.choice

        for checkbox in (self.enabled_check, self.like_only_check, self.buy_check):
            checkbox.toggled.connect(self._refresh_preview)
        for spin in (self.people_spin, self.each_spin, self.reserve_spin, self.limit_spin):
            spin.valueChanged.connect(self._refresh_preview)
        self.preference_combo.currentIndexChanged.connect(self._refresh_preview)

        actions = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        actions.accepted.connect(self.accept)
        actions.rejected.connect(self.reject)
        actions.button(QDialogButtonBox.StandardButton.Save).setText(_tr("保存", "Save"))
        actions.button(QDialogButtonBox.StandardButton.Cancel).setText(_tr("取消", "Cancel"))
        layout.addWidget(actions)
        self._refresh_preview()

    def _read_form(self):
        preference = self.preference_combo.currentData() or rules.PREFER_AFFINITY
        return {
            rules.CONFIG_KEY_ENABLED: self.enabled_check.isChecked(),
            rules.CONFIG_KEY_PEOPLE: self.people_spin.value(),
            rules.CONFIG_KEY_EACH: self.each_spin.value(),
            rules.CONFIG_KEY_ONLY: self.only_editor.names(),
            rules.CONFIG_KEY_SKIP: self.skip_editor.names(),
            rules.CONFIG_KEY_LIKE_ONLY: self.like_only_check.isChecked(),
            rules.CONFIG_KEY_BUY: self.buy_check.isChecked(),
            rules.CONFIG_KEY_PREFERENCE: preference,
            rules.CONFIG_KEY_RESERVE: self.reserve_spin.value(),
            rules.CONFIG_KEY_LIMIT: self.limit_spin.value(),
            rules.CONFIG_KEY_ORDER: self.order_editor.names(),
        }

    def _refresh_preview(self, *_args):
        normalized = rules.normalize_config(self._read_form())
        if normalized is None:
            self.value = None
            self.preview_label.setText(_tr(
                "设置无效，请检查后重试。", "These settings are invalid; check them and try again.",
            ))
            return
        # Keep list-backed tuples copied so a later edit cannot mutate a value
        # already handed to a caller.
        self.value = normalized
        self.preview_label.setText(_describe(normalized))

    def accept(self):
        normalized = rules.normalize_config(self._read_form())
        if normalized is None:
            self._refresh_preview()
            return
        self.value = normalized
        super().accept()


__all__ = ["DailyGiftOptions", "GiftDialog", "commit_gift_config"]
