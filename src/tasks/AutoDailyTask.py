"""One-click daily routine with individually ordered, independently verified steps.

The dedicated Daily Tasks page exposes each step's switch and a reorderable
plan. The task's original settings and run options stay unchanged. City Estate,
reward pages, extra pages and the optional training module each verify their
own claim receipt. Adjacent steps handled by the same runner are sent in the
chosen order. A failed step does not end the run: later independent steps are
still attempted; each step's result stays beside its Daily Tasks row with a
compact marker and hover reason, and the final message lists them as well.
Nothing is persisted between runs, so an unconfirmed claim never locks a later run.
"""
from datetime import datetime
from pathlib import Path
import time
import uuid

from ok import Logger
from ok.task.exceptions import TaskDisabledException

from src.daily import ModuleResult, build_report, report_filename, write_report
from src.daily_extras import DailyExtrasRunner
from src.daily_estate_assist import DailyEstateAssistRunner
from src.daily_topup import DailyTopupRunner
from src.daily_plan import (
    ACTIVITY_CONFIG_KEY, DAILY_STEPS, DEFAULT_PLAN_ORDER, GROUP_BY_ID, LEGACY_MASTER_KEY, ORDER_KEY,
    PROGRESS_CURRENT_KEY, PROGRESS_DONE_KEY, PROGRESS_TOTAL_KEY,
    STEP_BY_ID, STEP_CONFIG_KEYS, VERSION_KEY, enabled_steps, execution_groups,
    migrate_plan, step_reason_key, step_state_key, upgrade_order, validate_order,
)
from src.daily_rewards import DailyRewardsRunner, TaskRewardsSession, confirm_world, report_text
from src.daily_queue import QUEUE_KEY, QUEUE_VERSION_KEY, load_rows, state_key
from src.daily_queue_runtime import ConfigOverrides, DISABLED_REASON, QueueRuntime
from src.queue_journal import QueueJournal, QueueJournalError
from src.queue_policy import (
    ALLOW_SPENDING_KEY, QUEUE_OPTION_DEFAULTS, SKIP_COFFEE_REWARD_KEY,
    SKIP_RED_VINE_LOSS_KEY, option_enabled,
)
from src.diagnostic_log import record_diagnostic
from src.event_log import record_event
from src.frame_geometry import FrameGeometryError, client_area
from src.game_close import (
    CLOSE_AFTER_DAILY_KEY, FORCE_CLOSE_AFTER_TIMEOUT_KEY, close_game_after_daily, close_message,
)
from src import gift_rules, training_options, training_queue
from src.training import (
    TrainingReport, TrainingRunner, record_training_details, training_report_text,
)
from src.task_icons import task_icon
from src.task_control import is_task_cancel, task_is_disabled
from src.task_failure_diagnostics import _recently_captured_by_task
from src.tasks.AutoEstateTask import AutoEstateTask

logger = Logger.get_logger(__name__)

DAILY_REPORTS_DIR = Path("reports") / "daily"


class AutoDailyTask(AutoEstateTask):
    """Run the daily routine from the HUD and finish only after returning home."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Kept registered as the runtime engine behind the dedicated Daily Tasks
        # page, but hidden from the manual task list so there is only one entry.
        self.visible = False
        self.icon = task_icon("daily")
        self.name = "Daily Automation"
        self.description = (
            "One-click daily routine with an independent switch for every step. Turn "
            "steps on or off and drag them into the order you want: City Estate ordinary "
            "income, optional estate assistance (claim, re-send teams, fill free estates; "
            "off by default), 城中漫游 rewards, 侦探行令 rewards, 阶段计划 rewards, the "
            "independent 开幕签到, 十四日推演 and 城区探索 activity steps, monthly card, "
            "reputation, achievement and mailbox claim-all. The activity views open with F1 from the "
            "world or 城中大事 from the menu and switch only through their calibrated side "
            "entries; each claims explicit ready rewards. Optional activity top-up runs "
            "either one Peak coffee shift or one green consumable only while activity < 100, "
            "daily energy spent < 150 and the relevant task is incomplete. A failed step "
            "does not end the run: later steps still run, and the final message lists which "
            "steps succeeded and which failed. Every claim is checked against its receipt "
            "and never buys levels, passes or bundles. The optional Run Auto Training module "
            "runs a chosen training dungeon before the daily steps. Weekly "
            "重案回顾 dungeons are also supported: they enter through the party page with the "
            "current team and always claim the single 60-stamina reward. Foreground, Simplified "
            "Chinese UI and 16:9 only."
        )
        self.default_config.update({
            step.config_key: step.default_enabled for step in DAILY_STEPS
        })
        self.default_config.update({
            LEGACY_MASTER_KEY: True,
            ORDER_KEY: list(DEFAULT_PLAN_ORDER),
            VERSION_KEY: 0,
            # Hidden migration inbox: ok-script drops saved keys absent from
            # default_config before migrate_plan() can read the old merged
            # activity switch, so keep it accepted but never use it at runtime.
            ACTIVITY_CONFIG_KEY: False,
        })
        self.default_config.update(training_options.TRAINING_DEFAULTS)
        # Partner gifts now live in eleven independent fields.  The two old
        # keys stay here only as hidden migration inboxes: ok-script's Config
        # drops every saved key that is absent from default_config before the
        # task can inspect it, so removing them would silently lose the old
        # rows/progress before they can be archived.  Nothing reads them as
        # live settings; on_create() moves them into the read-only backup.
        self.default_config.update(gift_rules.default_gift_config())
        self.default_config.update({
            gift_rules.LEGACY_PLAN_KEY: {"rows": [], "restock": False, "budget": 0},
            gift_rules.LEGACY_PROGRESS_KEY: {},
            gift_rules.GIFT_RULES_VERSION_KEY: 0,
            gift_rules.GIFT_BACKUP_KEY: {},
        })
        self.config_description.update(gift_rules.DESCRIPTIONS)
        self.config_description.update({
            gift_rules.LEGACY_PLAN_KEY: "Internal migration inbox for the retired partner gift plan. "
                                        "It is archived read-only once and never used as a setting.",
            gift_rules.LEGACY_PROGRESS_KEY: "Internal migration inbox for retired partner gift progress. "
                                            "It is archived read-only once and never used as a setting.",
            gift_rules.GIFT_RULES_VERSION_KEY: "Internal version marker for the one-time partner gift "
                                               "settings migration.",
            gift_rules.GIFT_BACKUP_KEY: "Read-only archive of the retired partner gift plan, kept after migration.",
            gift_rules.LEGACY_SWITCH_KEY: "Daily Tasks step switch for partner gifts. The retired tier-plan "
                                          "switch is archived and switched off once during migration.",
        })
        self.config_type.update({
            key: {"hidden": True}
            for key in (
                *gift_rules.FIELD_KEYS.values(), gift_rules.LEGACY_PLAN_KEY,
                gift_rules.LEGACY_PROGRESS_KEY, gift_rules.GIFT_RULES_VERSION_KEY,
                gift_rules.GIFT_BACKUP_KEY, gift_rules.LEGACY_SWITCH_KEY,
            )
        })
        # Post-daily game shutdown: graceful close is opt-in from the Daily
        # Tasks page; forcing a still-running process after the graceful
        # timeout stays a separate advanced opt-in. Both are never part of the
        # daily plan (_PLAN_KEYS) so plan resets cannot change them.
        self.default_config.update({
            CLOSE_AFTER_DAILY_KEY: False,
            FORCE_CLOSE_AFTER_TIMEOUT_KEY: False,
            QUEUE_KEY: [],
            QUEUE_VERSION_KEY: 0,
            **QUEUE_OPTION_DEFAULTS,
        })
        training_options.configure(self)
        training_queue.configure(self)
        self.config_description.update(training_options.TRAINING_ENERGY_HELP)
        self.config_description.update({
            "Claim Daily Rewards": "Legacy compatibility setting. It is applied only once "
                                   "during migration to carry an old off state into the "
                                   "individual step switches, then ignored. Use the individual "
                                   "step switches on the Daily Tasks page.",
            "Claim Roam Rewards": "Claim free 城中漫游 rewards: completed task rows and "
                                  "red-dotted 20–100 activity tiers. Requires Read Only "
                                  "(No Claim) to be off.",
            "Claim Pass Rewards": "Claim the 侦探行令 纪事 and 行录 rewards only while the red "
                                  "dot is shown. Requires Read Only (No Claim) to be off; "
                                  "never buys levels or unlocks passes.",
            "Claim Stage Plan Rewards": "Claim red-dotted 阶段计划 stage rewards. Requires "
                                        "Read Only (No Claim) to be off.",
            "Claim Activity Rewards": "Legacy compatibility inbox for the retired merged "
                                      "activity switch. Only read once during migration to "
                                      "seed the independent opening sign-in and fourteen-day "
                                      "forecast switches; never used at runtime.",
            "Claim Fourteen-day Forecast": "Claim explicit 待领取 rewards on the visible "
                                           "十四日推演 view of 城中大事 one at a time, with "
                                           "receipt or two-frame state verification.",
            "Claim Sign-in Rewards": "Claim the single explicit 待领取 day on the 开幕签到 "
                                     "view of 城中大事; day order is validated and never guessed.",
            "Claim Reputation Rewards": "Opt-in. Open 履迹 from the Esc menu and claim "
                                        "explicitly ready 领取/一键领取 rewards at the current "
                                        "or a lower inspected level, once each with verification.",
            "Claim Achievement Rewards": "Opt-in. Open the 成就 overview from the Esc menu's "
                                         "second page and click only a unique 全部领取/一键领取 "
                                         "button whose ready/grey state is confirmed.",
            "Claim Monthly Card": "Handle only a visible monthly-card popup with 剩余天数 and "
                                  "an exact 点击领取 or 点击空白区域关闭 button; never clicks "
                                  "renewal, purchase or payment controls.",
            "Run Estate Assistance": "Off by default. Claim finished assistance, use 一键协助 "
                                     "to re-send the same teams, then assign two characters to "
                                     "each free estate. Every commit click is ledgered and "
                                     "verified; 召回 is never clicked.",
            "Top Up Activity with Coffee": "Off by default. Only when activity < 100, "
                                           "daily energy spent < 150 and the idle-schedule "
                                           "task is incomplete, runs one Peak Service shift "
                                           "and verifies one claim; the idle-schedule cost is "
                                           "lowered in 2-point steps between 10 and 30 to fit "
                                           "the remaining activity and budget (default top-up "
                                           "priority: consumable → coffee → training, one use "
                                           "per path). Skips or stops without consuming when "
                                           "readings are unknown or insufficient; never "
                                           "switches to Daily Service.",
            "Top Up Activity with Consumable": "Off by default. Only when activity < 100, "
                                               "daily energy spent < 150 and 使用任意 1 个消耗品 "
                                               "is 0/1, uses one visible green-quality item and "
                                               "verifies inventory drops by one (default top-up "
                                               "priority: consumable → coffee → training, one "
                                               "use per path). Unknown readings or path limits "
                                               "stop without consuming; never buys or repeats "
                                               "confirmation.",
            "Claim Mail Rewards": "Opt-in OCR step: use only the single visible 领取全部 / "
                                  "一键领取 button. Single attachments are left alone; never "
                                  "selects, deletes, or reads mail content.",
            "Daily Plan Order": "Ordered list of all daily step ids. Edit in the task's "
                                "dedicated Daily Tasks page.",
            "Daily Plan Version": "Internal version of the migrated daily plan settings.",
            "Run Auto Training": "Opt-in training module, executed before the daily plan. "
                                 "Choose a category under Training Dungeon Category and then "
                                 "a dungeon in the second-level list. 暂未选择 is the default "
                                 "and refuses to run. Never buys stamina or changes the team; "
                                 "weekly 重案回顾 dungeons use the current team and always "
                                 "claim the single 60-stamina reward. The standalone Auto "
                                 "Training task runs the same module without the daily routine.",
            "Training Mode": "Until Stamina Runs Out spends down to the last affordable "
                             "battle. Fixed Number of Runs stops after the specified number "
                             "of battles/claims. A doubled claim is still one run. Weekly "
                             "重案回顾 dungeons always claim the single 60-stamina reward and "
                             "stop when this week's reward count is used up.",
            "Training Runs": "Target number of completed battles/claims for Fixed Number of "
                             "Runs (1–99). One battle claimed with 2x counts as one run, so "
                             "any target is valid; each battle must still have enough stamina "
                             "for the selected multiplier.",
            "Training Claim Multiplier": "Auto and 2x claim the doubled reward whenever the "
                                         "current stamina and remaining budget can pay 60; "
                                         "when only 30 can be paid they automatically fall "
                                         "back to a single claim. Explicit 1x always claims "
                                         "30. Weekly 重案回顾 dungeons always claim the "
                                         "single 60-stamina reward.",
            "Training Combat Timeout (s)": "Maximum seconds per fight before releasing the "
                                           "held mouse button and stopping (30–900).",
            training_options.DAILY_STABILIZER_LIMIT: (
                "Daily Training only. Use at most this many inventory stabilizers per day "
                "when a single run is unaffordable and the stamina objective is incomplete. "
                "0 disables use. Never buys stamina."
            ),
            "Training Reserved Stamina": "Stamina kept aside for other activities (0–240, "
                                         "default 0). When above zero, Training never uses the "
                                         "result page's Retry button: after each verified "
                                         "receipt it exits to the world HUD, re-enters the "
                                         "training list and reads the actual balance before "
                                         "another battle. A balance equal to the reserve is not "
                                         "enough to enter, and the reserve is never spent. 0 "
                                         "keeps the previous behaviour.",
            CLOSE_AFTER_DAILY_KEY: "Off by default. Turn it on with the toggle at the bottom "
                                   "of the Daily Tasks page. Only after the whole daily run is "
                                   "completed and the world HUD is confirmed, ask the game "
                                   "process started by this ok-spa run to close. Only the process "
                                   "lease recorded by the launcher is eligible: a game that was "
                                   "already running, was recovered without a lease, or was "
                                   "started by a child session is never touched.",
            FORCE_CLOSE_AFTER_TIMEOUT_KEY: "Advanced option; only takes effect together with Close Game "
                                           "After Daily Tasks. If the game has not exited "
                                           "after the graceful wait and no exit dialog is "
                                           "open, terminate only that single leased game "
                                           "process. Never acts while a dialog is present. "
                                           "Off by default.",
            QUEUE_KEY: "Internal ordered daily queue rows. Edit them on the Daily Tasks page.",
            QUEUE_VERSION_KEY: "Internal version marker for the daily task queue.",
            ALLOW_SPENDING_KEY: "Off by default. When off, queue rows either force their task's "
                                "spending switches off for that run or are skipped without input; "
                                "resuming an interrupted pass never turns it on. Set it on the "
                                "Daily Tasks page before starting a spending pass.",
            SKIP_COFFEE_REWARD_KEY: "Off by default. After a cost-free Coffee Workshop row finishes "
                                    "its configured work and another enabled row follows, click the "
                                    "verified Skip button once to leave the reward page; otherwise "
                                    "the reward is preserved and later rows wait for a manual check.",
            SKIP_RED_VINE_LOSS_KEY: "Off by default. Only after a Red Vine row failed on a verified "
                                    "failure page without a claimed reward and another enabled row "
                                    "follows, click the left Exit button once; ambiguous or "
                                    "unchanged pages keep the reward and stop without retrying.",
        })
        # Plan-internal fields stay hidden in task settings. The task itself is
        # kept in the executor for scheduling but is not shown as a manual card.
        self.config_description.update({
            step.config_key: step.help_en for step in DAILY_STEPS
            if step.config_key not in self.config_description
        })
        self.config_type.update({
            key: {"hidden": True}
            for key in (
                LEGACY_MASTER_KEY, "Run City Estate Income", ORDER_KEY, VERSION_KEY,
                ACTIVITY_CONFIG_KEY, QUEUE_KEY, QUEUE_VERSION_KEY,
            )
        })
        self.config_type.update({
            "Training Mode": {
                "options": list(training_options.TRAINING_MODES),
            },
            "Training Claim Multiplier": {
                "options": list(training_options.TRAINING_CLAIM_MULTIPLIERS),
            },
            **{key: {} for key in training_options.TRAINING_ENERGY_DEFAULTS},
        })
        # The merged standalone Auto Training task owns the visible training
        # settings. Keep their schema here for validation but never duplicate
        # the controls inside the automated Daily runner's settings.
        for key in (*training_options.SELECTION_KEYS, "Run Auto Training",
                    "Training Mode", "Training Runs", "Training Claim Multiplier",
                    training_options.TRAINING_RESERVED_STAMINA,
                    "Training Combat Timeout (s)", *training_queue.QUEUE_KEYS,
                    training_options.DAILY_STABILIZER_LIMIT, *training_options.TRAINING_ENERGY_DEFAULTS):
            self.config_type.setdefault(key, {})["hidden"] = True
        self._last_estate_run = None

    def on_create(self):
        super().on_create()
        self._migrate_gift_settings()

    def _migrate_gift_settings(self):
        """Run the one-time gift migration, then never inspect old rows again.

        ok-script calls ``on_create`` after ``load_config`` and persists every
        accepted ``config`` write, so version 1 is saved here.  Later starts
        skip the migration entirely: a user who re-enables the gifts daily step
        keeps it on, and legacy-shaped default data cannot retrigger migration.
        """
        config = self.config
        try:
            version = int(config.get(gift_rules.GIFT_RULES_VERSION_KEY, 0))
        except (TypeError, ValueError):
            version = 0
        if version >= gift_rules.GIFT_RULES_VERSION:
            return False
        result = gift_rules.migrate_gift_config(config)
        # Write spending authority last, so an interrupted migration cannot
        # leave the new switch enabled before its limits are in place.
        keys = [
            gift_rules.GIFT_BACKUP_KEY,
            gift_rules.LEGACY_SWITCH_KEY,
            *[
                key for key in gift_rules.FIELD_KEYS.values()
                if key != gift_rules.CONFIG_KEY_ENABLED
            ],
            gift_rules.CONFIG_KEY_ENABLED,
        ]
        pending = {
            key: result.config[key]
            for key in keys
            if key in result.config and config.get(key) != result.config[key]
        }
        for key, value in pending.items():
            config[key] = value
        # Never drop the old rows before their archive is durable: if the
        # backup write is refused, a retry must still see the legacy source.
        if any(config.get(key) != value for key, value in pending.items()):
            return False
        # The active old plan/progress keys are not live settings.  A plain
        # Config.pop with no replacement persists the removal; the next load
        # restores only the empty hidden inbox defaults.
        for key in (gift_rules.LEGACY_PLAN_KEY, gift_rules.LEGACY_PROGRESS_KEY):
            if key in config:
                config.pop(key, None)
        config[gift_rules.GIFT_RULES_VERSION_KEY] = result.version
        return config.get(gift_rules.GIFT_RULES_VERSION_KEY) == result.version

    def validate_config(self, key, value):
        if key == ORDER_KEY:
            return validate_order(upgrade_order(value))
        if key in (gift_rules.LEGACY_PLAN_KEY, gift_rules.LEGACY_PROGRESS_KEY):
            return None if isinstance(value, dict) else f"{key} must be an object."
        if key == gift_rules.GIFT_RULES_VERSION_KEY:
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                return f"{key} must be a non-negative integer."
            return None
        if key == gift_rules.GIFT_BACKUP_KEY:
            return None if isinstance(value, dict) else f"{key} must be an object."
        if key in gift_rules.FIELD_KEYS.values():
            probe = gift_rules.default_gift_config()
            probe[key] = value
            if gift_rules.normalize_config(probe) is None:
                return f"{key} is invalid."
            return None
        if key in {*STEP_CONFIG_KEYS, LEGACY_MASTER_KEY, ACTIVITY_CONFIG_KEY,
                   ALLOW_SPENDING_KEY, SKIP_COFFEE_REWARD_KEY, SKIP_RED_VINE_LOSS_KEY}:
            if not isinstance(value, bool):
                return f"{key} must be true or false."
            return None
        if key == QUEUE_KEY:
            return None if isinstance(value, list) else "Daily Task Queue must be a list."
        if key == QUEUE_VERSION_KEY:
            if isinstance(value, bool) or not isinstance(value, int):
                return "Daily Task Queue Version must be an integer."
            return None
        if key == VERSION_KEY:
            if isinstance(value, bool) or not isinstance(value, int):
                return f"{key} must be an integer."
            return None
        if key == "Run Auto Training":
            return None if isinstance(value, bool) else "Run Auto Training must be true or false."
        if key in training_options.TRAINING_ENERGY_DEFAULTS:
            return training_options.energy_validation_error(key, value)
        if key == "Training Mode" and value not in training_options.TRAINING_MODES:
            return "Training Mode must select a supported mode."
        if (key == "Training Claim Multiplier"
                and value not in training_options.TRAINING_CLAIM_MULTIPLIERS):
            return "Training Claim Multiplier must be Auto, 1x or 2x."
        if key in training_options.SELECTION_KEYS:
            return training_options.validation_error(key, value)
        if key == "Training Runs":
            if (isinstance(value, bool) or not isinstance(value, int)
                    or not training_options.TRAINING_RUNS_MIN
                    <= value
                    <= training_options.TRAINING_RUNS_MAX):
                return "Training Runs must be an integer from 1 to 99."
            return None
        if key == training_options.DAILY_STABILIZER_LIMIT:
            if type(value) is not int or not 0 <= value <= training_options.DAILY_STABILIZER_MAX:
                return "Daily Stabilizer Limit must be an integer from 0 to 3."
            return None
        if key == training_options.TRAINING_RESERVED_STAMINA:
            if (isinstance(value, bool) or not isinstance(value, int)
                    or not training_options.TRAINING_RESERVED_STAMINA_MIN
                    <= value
                    <= training_options.TRAINING_RESERVED_STAMINA_MAX):
                return "Training Reserved Stamina must be an integer from 0 to 240."
            return None
        if key == "Training Combat Timeout (s)":
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not training_options.TRAINING_COMBAT_TIMEOUT_MIN
                    <= value
                    <= training_options.TRAINING_COMBAT_TIMEOUT_MAX):
                return "Training Combat Timeout (s) must be between 30 and 900."
            return None
        if key in training_queue.QUEUE_KEYS:
            return training_queue.validation_error(key, value)
        return super().validate_config(key, value)

    def _report(self, run):
        """Capture the estate result; the daily task publishes one final report."""
        self._last_estate_run = run
        return run.report()

    def _wall_now(self):
        return datetime.now().astimezone()

    def _reports_dir(self):
        return DAILY_REPORTS_DIR

    def _module_result(self, estate_ok):
        run = self._last_estate_run
        if run is None:
            reason = "City Estate ended without a result; no claim was confirmed."
            return ModuleResult(
                module="city_estate",
                status="failed",
                success=False,
                outcome="error",
                report=reason,
                reasons={"estate": reason},
            )
        if run.outcome == "stopped":
            status = "stopped"
        elif not (run.succeeded and estate_ok):
            status = "failed"
        elif not run.home:
            status = "partial"
        else:
            status = "completed"
        reasons = {}
        if status != "completed":
            details = [str(note).strip() for note in run.notes if str(note).strip()]
            if not run.home:
                details.append("Main screen return was not confirmed.")
            reason = "; ".join(dict.fromkeys(details)) or run.report()
            reasons["estate"] = reason
        return ModuleResult(
            module="city_estate",
            status=status,
            success=status == "completed",
            outcome=run.outcome or ("return_unconfirmed" if not run.home else "unknown"),
            returned_home=bool(run.home),
            claim_confirmed=bool(run.confirmed),
            notes=list(run.notes),
            report=run.report(),
            reasons=reasons,
        )

    def _reward_sections(self):
        """Enabled reward sections, in the user's saved execution order."""
        return [step.id for step in enabled_steps(self.config)
                if step.group == "rewards"]

    def _extra_sections(self):
        """Enabled opt-in OCR steps, in the user's saved execution order."""
        return [step.id for step in enabled_steps(self.config)
                if step.group == "extras"]

    def _run_rewards(self, sections=None):
        selected = list(self._reward_sections() if sections is None else sections)
        runner = DailyRewardsRunner(TaskRewardsSession(self),
                                    sections=selected,
                                    report_unselected=False)
        report = runner.run()
        status = ("failed" if report.outcome == "failed"
                  else report.outcome if report.outcome in ("completed", "partial", "stopped")
                  else "failed")
        summary = "; ".join(f"{name}={value}" for name, value in report.sections.items()) or "none"
        reasons = {
            name: str(report.reasons[name])
            for name, value in report.sections.items()
            if value in ("failed", "stopped", "blocked")
            and report.reasons.get(name)
        }
        steps = self._section_steps(report.sections, selected, report.outcome)
        if report.outcome == "stopped":
            for name in selected:
                reasons.setdefault(
                    name, str(report.reason) or "The task was stopped; no further input was sent.")
        return ModuleResult(
            module="daily_rewards",
            status=status,
            success=status == "completed",
            outcome=summary,
            returned_home=bool(report.returned_home),
            claim_confirmed=bool(report.claim_confirmed),
            notes=list(report.notes),
            report=report_text(report),
            steps=steps,
            reasons=reasons,
        )

    def _run_extras(self, sections=None):
        selected = list(self._extra_sections() if sections is None else sections)
        return self._run_section_runner(
            "daily_extras",
            DailyExtrasRunner(TaskRewardsSession(self), sections=selected,
                              report_unselected=False),
            selected,
        )

    def _run_section_runner(self, module, runner, selected):
        report = runner.run()
        status = ("failed" if report.outcome == "failed"
                  else report.outcome if report.outcome in ("completed", "partial", "stopped")
                  else "failed")
        summary = "; ".join(f"{name}={value}" for name, value in report.sections.items()) or "none"
        reasons = {
            name: str(report.reasons[name])
            for name, value in report.sections.items()
            if value in ("failed", "stopped", "blocked")
            and report.reasons.get(name)
        }
        steps = self._section_steps(report.sections, selected, report.outcome)
        if report.outcome == "stopped":
            for name in selected:
                reasons.setdefault(
                    name, str(report.reason) or "The task was stopped; no further input was sent.")
        return ModuleResult(
            module=module,
            status=status,
            success=status == "completed",
            outcome=summary,
            returned_home=bool(report.returned_home),
            claim_confirmed=bool(report.claim_confirmed),
            notes=list(report.notes),
            report=report_text(report),
            steps=steps,
            reasons=reasons,
        )

    def _run_assist(self, sections=None):
        selected = list(sections or ["assist"])
        # The queue uses "estate_assist", but the runner names the section "assist".
        queue_step = selected == ["estate_assist"]
        if queue_step:
            selected = ["assist"]
        result = self._run_section_runner(
            "daily_estate_assist",
            DailyEstateAssistRunner(TaskRewardsSession(self), sections=selected,
                                    report_unselected=False),
            selected,
        )
        if queue_step:
            for values in (result.steps, result.reasons):
                if "assist" in values:
                    values["estate_assist"] = values.pop("assist")
        return result

    def _run_topup(self, sections=None):
        selected = list(sections or [step_id for step_id in ("coffee_topup", "consumable_topup")
                                     if step_id in dict(
                                         (step.id, step) for step in DAILY_STEPS)])
        return self._run_section_runner(
            "daily_topup",
            DailyTopupRunner(TaskRewardsSession(self), sections=selected,
                             report_unselected=False),
            selected,
        )

    @staticmethod
    def _section_steps(sections, selected, outcome=None):
        """Normalise runner section outcomes into final per-step states."""
        states = {}
        for name in selected:
            value = sections.get(name)
            if value is None:
                states[name] = "stopped" if outcome == "stopped" else "skipped"
            elif value in ("failed", "stopped", "blocked"):
                states[name] = value
            else:
                states[name] = "completed"
        return states

    def _profile_allows_daily_items(self):
        """Profile children additionally check their live parent and original task."""
        return True

    def _run_training(self):
        mode = (
            "fixed"
            if self.config.get(
                "Training Mode", training_options.TRAINING_DEFAULTS["Training Mode"])
            == training_options.TRAINING_MODE_FIXED
            else "until_empty"
        )
        multiplier = {"Auto": "auto", "1x": "1x", "2x": "2x"}[
            self.config.get(
                "Training Claim Multiplier",
                training_options.TRAINING_DEFAULTS["Training Claim Multiplier"],
            )]
        combat_timeout = float(self.config.get(
            "Training Combat Timeout (s)",
            training_options.TRAINING_DEFAULTS["Training Combat Timeout (s)"],
        ))
        reserve = int(self.config.get(
            training_options.TRAINING_RESERVED_STAMINA,
            training_options.TRAINING_RESERVED_STAMINA_DEFAULT,
        ))
        energy = training_options.energy_kwargs(self.config)
        if training_queue.enabled(self.config):
            try:
                items = training_queue.read(self.config)
            except training_queue.QueueError as exc:
                return TrainingReport(
                    outcome="not_applicable", mode="queue", reason=str(exc),
                ), None
            runner = training_queue.TrainingQueueRunner(
                TaskRewardsSession(self), items, multiplier=multiplier,
                combat_timeout=combat_timeout, reserve=reserve,
                total_budget=energy["total_budget"],
            )
        else:
            selection = training_options.selection(self.config)
            if selection is None:
                return TrainingReport(
                    outcome="not_applicable", mode=mode,
                    reason=("Choose a training dungeon category and a dungeon before running; "
                            "no click was sent."),
                ), None
            kind, value = selection
            dungeon, goal_material = (value, None) if kind == "dungeon" else (None, value)
            daily = {}
            key = training_options.DAILY_STABILIZER_LIMIT
            if key in self.default_config:
                # This shared entry also serves standalone training. An explicit
                # zero keeps a daily run off the generic refill path.
                source = self.config
                limit = source.get(key, 0)
                fixed = ("Training Mode", "Training Runs", "Training Claim Multiplier",
                         training_options.TRAINING_RESERVED_STAMINA)
                original = {k: source.get(k) for k in fixed}

                def authorized():
                    return (self.config is source
                            and source.get("Read Only (No Claim)") is False
                            and option_enabled(source, ALLOW_SPENDING_KEY)
                            and not training_queue.enabled(source)
                            and type(source.get(key)) is int and source.get(key) == limit and limit > 0
                            and energy["allow_energy_use"] is True and energy["stabilizer_max"] > 0
                            and self._profile_allows_daily_items()
                            and energy == training_options.energy_kwargs(source)
                            and training_options.selection(source) == selection
                            and all(type(source.get(k)) is type(v) and source.get(k) == v
                                    for k, v in original.items()))

                daily["daily_stabilizer_limit"] = limit if authorized() else 0
                daily["daily_authorized"] = authorized
            runner = TrainingRunner(
                TaskRewardsSession(self), mode=mode,
                limit_runs=int(self.config.get(
                    "Training Runs", training_options.TRAINING_DEFAULTS["Training Runs"])),
                multiplier=multiplier, dungeon=dungeon,
                combat_timeout=combat_timeout, reserve=reserve,
                goal_material=goal_material,
                total_budget=energy["total_budget"],
                allow_energy_use=energy["allow_energy_use"],
                stabilizer_max=energy["stabilizer_max"], **daily,
            )
        report = runner.run()
        record_training_details(self, report)
        if report.outcome in ("not_applicable", "skipped"):
            return report, None
        status = ("failed" if report.outcome == "failed"
                  else report.outcome if report.outcome in ("completed", "partial", "stopped", "blocked")
                  else "failed")
        reasons = ({"training": str(report.reason)}
                   if status != "completed" and report.reason else {})
        return report, ModuleResult(
            module="auto_training", status=status, success=status == "completed",
            outcome=report.outcome, returned_home=bool(report.returned_home),
            claim_confirmed=bool(report.claim_confirmed),
            notes=list(report.notes), report=training_report_text(report),
            reasons=reasons,
        )

    def _run_plan_group(self, kind, members):
        """Run one queue row through its built-in runner without retrying."""
        if kind == "estate":
            self._last_estate_run = None
            estate_ok = super().run()
            return self._module_result(bool(estate_ok))
        if kind == "rewards":
            return self._run_rewards(members)
        if kind == "assist":
            return self._run_assist(members)
        if kind == "topup":
            return self._run_topup(members)
        if kind == "gifts":
            from src.daily_gifts import GiftRunner
            # An enabled queue row is authoritative for this run.  The old
            # runner still checks legacy switches; present a read-only view
            # rather than mutating (and possibly persisting) user settings.
            overrides = {
                "Read Only (No Claim)": False,
                "Enable Partner Gifts": True,
            }
            overrides.update(getattr(self, "_queue_row_overrides", {}) or {})
            effective = ConfigOverrides(self.config, overrides)
            return GiftRunner(TaskRewardsSession(self),
                              recover_gifts=getattr(self, "_recover_gifts", False),
                              buy_after_receipt=getattr(self, "_gift_buy_after_receipt", False) is True).run(effective)
        if kind == "training":
            report, result = self._run_training()
            confirmed = getattr(report, "confirmed_runs", None)
            if isinstance(confirmed, int) and confirmed > 0:
                # The plan runs training itself, so the run statistics need
                # this hook: the nested task run never creates its own row.
                self.record_settled(confirmed, "training_reward")
            points = getattr(report, "confirmed_points", None)
            if isinstance(points, int) and points > 0:
                self.record_consumption("energy", points)
            if result is not None:
                return result
            return ModuleResult(
                module="auto_training",
                status=("not_applicable" if report.outcome in ("not_applicable", "skipped")
                        else "failed"),
                success=False, outcome=report.outcome,
                returned_home=bool(report.returned_home),
                claim_confirmed=False, notes=list(report.notes),
                report=training_report_text(report),
                reasons=({"training": str(report.reason)}
                         if report.reason else {}),
            )
        return self._run_extras(members)

    def _stopped_group_result(self, module, label, members):
        """Normalise a group interrupted by the stop button into a stopped result."""
        return ModuleResult(
            module=module,
            status="stopped",
            success=False,
            outcome="stopped",
            report=f"{label} stopped because the task was stopped.",
            reasons={step_id: "The task was stopped by the user."
                     for step_id in members},
        )

    def _publish_plan_step(self, step_id, state, reason=""):
        self.info_set(step_state_key(step_id), state)
        # Always overwrite: a new run must never inherit last run's error text.
        self.info_set(step_reason_key(step_id), str(reason or "").strip())

    # ------------------------------------------------------------------
    # Queue-driven run: ordered rows with fail-closed recovery between them.
    # ------------------------------------------------------------------
    def _queue_journal(self):
        injected = getattr(self, "_queue_journal_override", None)
        if injected is not None:
            return injected
        config_file = getattr(self.config, "config_file", None)
        if config_file:
            return QueueJournal(Path(config_file).parent / "recovery" / "daily_queue_state.json")
        return QueueJournal(None)

    def queue_recovery_state(self):
        """Return ``(state, error)`` of the durable daily-queue progress journal."""
        return self._queue_journal().load()

    def queue_has_unresolved_item(self) -> bool:
        state, error = self.queue_recovery_state()
        return bool(error or QueueJournal.active_unresolved(state))

    def has_pending_queue_progress(self) -> bool:
        state, error = self.queue_recovery_state()
        return bool(state or error)

    def confirm_and_skip_current(self) -> bool:
        """Archive the row awaiting a human check and resume from the next row."""
        from src.pending_charges import default_ledger

        if default_ledger().snapshot().blocked:
            raise QueueJournalError(
                "Resolve pending charge records before skipping the current queue item."
            )
        _, skipped = self._queue_journal().confirm_and_skip_current()
        return bool(skipped)

    def _queue_leave_page(self, target):
        """One bounded recovery attempt after a borrowed manual task has run.

        This is the single seam tests replace with an offline result.  Handoff
        facts (spending/handoff authorization, confirmed child outcome, later
        rows) travel in ``_queue_handoff_context`` while the runtime calls it.
        """
        from src.daily_queue_exit import leave_after_row

        context = getattr(self, "_queue_handoff_context", None)
        return leave_after_row(self, target, context)

    @staticmethod
    def _queue_label(record):
        if record["kind"] == "builtin":
            return STEP_BY_ID[record["target"]].title_en
        return record["target"]

    def _queue_frame_error(self):
        """Return why the current frame cannot start the daily queue, or ''.

        The queue rows are calibrated for a 16:9 client area.  Checking one
        frame before the journal begins keeps an unsuitable window (for
        example a 1600x1000 16:10 game window in a remote child session) from
        failing every row or recording an unresolved pass.  No input is sent.
        """
        try:
            frame = self.next_frame()
        except Exception as error:
            if is_task_cancel(error):
                raise
            logger.info(f"Daily queue preflight capture failed: {type(error).__name__}")
            return ("Could not capture a 16:9 game frame before starting the daily queue; "
                    "no input was sent and no queue progress was saved.")
        if frame is None or getattr(frame, "ndim", 0) != 3 or getattr(frame, "shape", (0, 0))[2] < 3:
            return ("Could not capture a 16:9 game frame before starting the daily queue; "
                    "no input was sent and no queue progress was saved.")
        try:
            client_area(frame, inset_sides=True)
        except FrameGeometryError:
            height, width = frame.shape[:2]
            return (f"The captured game client area is {width}x{height}, not a usable 16:9 frame; "
                    "the daily queue was not started, no input was sent, and no queue progress "
                    "was saved. Use a 16:9 resolution such as 1920x1080 and try again.")
        return ""

    def run(self):
        started_at = self._wall_now()
        started_clock = time.monotonic()
        self._last_estate_run = None
        self._migrate_gift_settings()
        # Keep the old order migration for installations that never saved a
        # queue version; load_rows only reads queue state from here on.
        migrate_plan(self.config)
        rows, queue_error = load_rows(self.config)
        journal = self._queue_journal()
        journal_state, journal_error = journal.load()
        resume = False
        resumed_from = ""
        effective_allow = option_enabled(self.config, ALLOW_SPENDING_KEY)
        effective_skip_coffee = option_enabled(self.config, SKIP_COFFEE_REWARD_KEY)
        effective_skip_vine = option_enabled(self.config, SKIP_RED_VINE_LOSS_KEY)
        self._recover_gifts = False
        self._gift_buy_after_receipt = False
        spending_held = False
        if not queue_error and journal_error:
            queue_error = journal_error
        elif (not queue_error and any(r["enabled"] and r["key"] == "builtin:gifts" for r in rows)
              and (not journal_state or journal_state.get("active") == "builtin:gifts")):
            from src.pending_charges import default_ledger
            from src.gift_recovery import recovery_queue

            snapshot = default_ledger().snapshot()
            if any(r["enabled"] and r["key"] == "builtin:gifts" for r in rows):
                self._recover_gifts = recovery_queue(rows, journal_state, self.config, snapshot)
            # A receipt can restrict spending, never select the next run's rows.
            if snapshot.blocked:
                spending_held = effective_allow
                self._gift_buy_after_receipt = (
                    self._recover_gifts and effective_allow
                    and self.config.get(gift_rules.CONFIG_KEY_BUY, True) is True)
                effective_allow = effective_skip_coffee = effective_skip_vine = False
        elif not queue_error and journal_state is not None:
            if QueueJournal.active_unresolved(journal_state):
                active = journal_state.get("active") or (journal_state.get("pending") or [""])[0]
                reason = journal_state.get("reason", "")
                detail = f" at {active}" if active else ""
                if reason:
                    detail += f" ({reason})"
                queue_error = (
                    "The previous daily queue pass stopped with an unresolved item"
                    f"{detail}. Confirm the game screen and pending charge ledger, then use "
                    "Confirm and Skip Current in the Daily Tasks page before running again."
                )
            else:
                from src.pending_charges import default_ledger

                if default_ledger().snapshot().blocked:
                    queue_error = (
                        "Resolve pending charge records before resuming the unfinished daily queue."
                    )
                else:
                    resume_rows = journal.resume_rows(journal_state)
                    if not resume_rows:
                        journal.clear()
                        journal_state = None
                    else:
                        rows = resume_rows
                        resume = True
                        resumed_from = str(journal_state.get("active") or "")
                        effective_allow = False
                        effective_skip_coffee = False
                        effective_skip_vine = False
        elif not queue_error and effective_allow:
            from src.pending_charges import default_ledger

            if default_ledger().snapshot().blocked:
                queue_error = (
                    "Resolve pending charge records before starting a queue pass with spending allowed."
                )
        preflight_error = ""
        if not queue_error and any(row["enabled"] for row in rows):
            preflight_error = self._queue_frame_error()
        if not queue_error and not preflight_error and not resume:
            try:
                journal_state = journal.begin(
                    rows,
                    allow_spending=effective_allow,
                    skip_coffee_reward=effective_skip_coffee,
                    skip_red_vine_loss=effective_skip_vine,
                )
            except QueueJournalError as exc:
                queue_error = str(exc)
        outcome = None
        if not queue_error and not preflight_error:
            outcome = QueueRuntime(
                self,
                allow_spending=effective_allow,
                skip_coffee_reward=effective_skip_coffee,
                skip_red_vine_loss=effective_skip_vine,
            ).run(rows)
            if journal_state is not None:
                try:
                    journal.record_run(
                        journal_state,
                        outcome.records,
                        cancelled=outcome.cancelled,
                        cleanup_failed=outcome.cleanup_failed,
                        cleanup_reason=outcome.cleanup_reason,
                    )
                except QueueJournalError as exc:
                    queue_error = str(exc)
        results = list(outcome.results) if outcome is not None else []
        records = list(outcome.records) if outcome is not None else []
        notices = list(outcome.notices) if outcome is not None else []
        if spending_held and outcome is not None:
            notices.append("启动时账本有待核记录，其他消费暂停。赠礼仅在核销后按授权补购。")
        self._gift_buy_after_receipt = False
        self._recover_gifts = False
        if resume and outcome is not None:
            notices.append("Resumed the unfinished daily queue from the next pending row with spending and reward skipping off.")
            if resumed_from:
                notices.append(f"Resumed after interrupted row: {resumed_from}.")
        cancelled = bool(outcome.cancelled) if outcome is not None else False
        if not cancelled and task_is_disabled(self):
            cancelled = True

        finished_at = self._wall_now()
        run_id = uuid.uuid4().hex[:8]
        parts = [f"Daily Automation · {{status}}"]
        if queue_error:
            parts.append(f"Daily Task Queue could not be loaded: {queue_error}")
        if preflight_error:
            parts.append(f"Daily queue was not started: {preflight_error}")
        if records:
            parts.append("Step results: " + "; ".join(
                f"{self._queue_label(record)}={record['status']}" for record in records
            ) + ".")
        for result in results:
            if result.module == "city_estate":
                parts.append(f"City Estate: {result.outcome}.")
            parts.append(result.report or f"{result.module}: {result.outcome}.")
        disabled_records = [
            record for record in records
            if record["status"] == "skipped" and record["reason"] == DISABLED_REASON
        ]
        step_order = {step.id: index for index, step in enumerate(DAILY_STEPS)}
        disabled_ids = [
            record["target"] for record in sorted(
                (item for item in disabled_records if item["kind"] == "builtin"),
                key=lambda item: step_order[item["target"]],
            )
        ] + [record["key"] for record in disabled_records if record["kind"] != "builtin"]
        if disabled_ids:
            parts.append(f"Disabled daily steps: {', '.join(disabled_ids)}.")
        if not queue_error and not preflight_error and not any(row["enabled"] for row in rows):
            parts.append("All daily steps are disabled in the daily plan.")
        parts.extend(notice for notice in notices if notice)
        report = build_report(
            run_id=run_id,
            started_at=started_at,
            finished_at=finished_at,
            duration_seconds=time.monotonic() - started_clock,
            results=results,
            message="\n".join(parts),
            cancelled=cancelled,
        )
        report["queue"] = records
        if queue_error:
            report["queue_error"] = queue_error
        if preflight_error:
            report["preflight_error"] = preflight_error
        status = report["status"]
        message = f"Daily Automation · {status}\n" + "\n".join(parts[1:])
        report["message"] = message
        success = bool(report["success"])
        if success:
            # Optional post-daily shutdown.  It runs only after the daily
            # result is final, and never changes that result.
            close_block = None
            try:
                close_block = close_game_after_daily(
                    self, report=report, world_check=lambda: confirm_world(self),
                )
            except Exception as error:
                logger.info(f"Game close after daily stopped unexpectedly ({type(error).__name__}).")
                close_block = {
                    "outcome": "skipped_internal_error",
                    "attempted": False,
                    "forced": False,
                    "pid": None,
                    "verified_exit": False,
                    "actions": [],
                    "reason": type(error).__name__,
                }
            if close_block is not None:
                report["close_game"] = close_block
                note = close_message(close_block)
                if note:
                    parts.append(note)
                    message = f"Daily Automation · {status}\n" + "\n".join(parts[1:])
                    report["message"] = message
                else:
                    logger.info(f"Game close after daily skipped: {close_block.get('outcome')}.")
        if not cancelled and task_is_disabled(self):
            cancelled = True
            report["status"] = "stopped"
            report["success"] = False
            message = "Daily Automation · stopped\n" + "\n".join(parts[1:])
            report["message"] = message
            success = False
        self.info_set("Task Result", message)
        if cancelled:
            self.log_info(message, notify=False)
        elif success:
            self.log_info(message, notify=True)
        else:
            self.log_warning(message, notify=True)
        record_event(type(self).__name__, f"daily_{report['status']}")
        record_diagnostic(
            self, "task_outcome", outcome=report["status"], result=success,
            module_outcome="; ".join(
                f"{item.module}:{item.outcome or 'unknown'}" for item in results
            ),
        )
        try:
            target = self._reports_dir() / report_filename(started_at, run_id)
            report["report_file"] = str(target)
            written = write_report(report, self._reports_dir(), filename=target.name)
            logger.info(f"Daily report saved: {written}")
        except (OSError, ValueError) as error:
            self.log_warning(f"Daily report was not saved ({type(error).__name__}).", notify=False)
        if cancelled:
            raise TaskDisabledException()
        return success
