import unittest
from datetime import datetime
from unittest.mock import Mock
from tests.TestDailyGifts import FakeGiftWorld, person, tile, config, A_FU, A, GIFT_BUTTON
from src.gift_recovery import recovery_queue, receipt_detail
from src.daily_queue import builtin_row
from src.pending_charges import PendingChargeLedger
from src.queue_journal import QueueJournal

def pending(ledger, count=3, kind="partner_gift", now=None, dispatch=True):
    detail=dict(task="AutoDailyTask", partner=A_FU, count=count, received_today=0,
                remaining_after=3-count, shared_after=12-count)
    row=ledger.begin(kind, task="AutoDailyTask", group="partner_gifts", detail=detail, now=now)
    if dispatch:
        ledger.mark_dispatched(row["id"], now=now)
    return ledger.snapshot().pending[0]

def scenario(received=3, shared=9, **kw):
    w=FakeGiftWorld([person(A_FU, [tile(73,A,owned=3)], received=received, shared=shared)])
    w.runner.recover_gifts=True
    pending(w.ledger, **kw)
    return w

class GiftRecovery(unittest.TestCase):
    def test_exact_no_resend(self):
        w=scenario()
        report=w.runner.run(config())
        self.assertTrue(report.success, report.report)
        self.assertEqual(w.ledger.snapshot().archives[0]["resolution"],"confirmed")
        self.assertFalse(w.sent or w.buys or w.ledger.snapshot().blocked)
        self.assertNotIn(GIFT_BUTTON,w.actions)

    def test_only_remaining(self):
        w=scenario(2,10,count=2)
        report=w.runner.run(config())
        self.assertTrue(report.success,report.report)
        self.assertEqual(w.runner.sent,1)
        self.assertEqual(w.people[0]["received"],3)
        self.assertEqual(w.actions.count(GIFT_BUTTON),1)
        self.assertFalse(w.buys)

    def test_wrong_counts_keep_pending(self):
        for args in [(0,12),(3,10),(2,9),(3,8)]:
            w=scenario(*args)
            self.assertFalse(w.runner.run(config()).success)
            self.assertTrue(w.ledger.snapshot().blocked)
            self.assertFalse(w.buys or w.sent)
            self.assertNotIn(GIFT_BUTTON,w.actions)

    def test_wrong_partner(self):
        w=scenario()
        w.people[0]["name"]="其他"
        w.place="bag"
        self.assertFalse(w.runner.run(config()).success)
        self.assertTrue(w.ledger.snapshot().blocked)
        self.assertFalse(w.sent or w.buys)

    def test_protected(self):
        for kw in [dict(kind="gift_purchase"),dict(dispatch=False),dict(count=4)]:
            w=scenario(**kw)
            self.assertFalse(w.runner.run(config()).success)
            self.assertTrue(w.ledger.snapshot().blocked)
            self.assertFalse(w.actions)

    def test_new_day_or_changed_record(self):
        reset=datetime.fromisoformat("2026-12-29T04:00:00+08:00").timestamp()
        ledger=PendingChargeLedger()
        row=pending(ledger,now=reset-1)
        self.assertIsNone(receipt_detail(row,reset))
        self.assertIsNone(receipt_detail(row,reset-2))
        self.assertFalse(ledger.confirm_gift_receipt(row,A_FU,0,9,now=reset))
        row["detail"]["count"]=1
        self.assertFalse(ledger.confirm_gift_receipt(row,A_FU,0,9,now=reset-1))
        self.assertTrue(ledger.snapshot().blocked)

    def test_gate(self):
        ledger=PendingChargeLedger()
        rows=[builtin_row("gifts")]
        j=QueueJournal()
        state=j.record_run(j.begin(rows),[dict(key="builtin:gifts",status="blocked")])
        def allowed(s=state,rr=rows,c=None):
            return recovery_queue(rr,s,c or config(),ledger.snapshot())
        self.assertTrue(allowed())
        self.assertFalse(allowed(None))
        self.assertFalse(allowed(c=config(read_only=True)))
        self.assertFalse(allowed(rr=[builtin_row("gifts",False)]))
        both = [builtin_row("mail"), builtin_row("gifts")]
        mixed = j.record_run(j.begin(both), [dict(key="builtin:mail", status="failed"),
                                             dict(key="builtin:gifts", status="blocked")])
        self.assertTrue(allowed(mixed, both))
        self.assertFalse(allowed(mixed, [builtin_row("mail")]))
        self.assertTrue(allowed(dict(state,pending=["builtin:gifts","builtin:mail"])))
        self.assertTrue(allowed(rr=[builtin_row("mail"),builtin_row("gifts")]))
        pending(ledger)
        self.assertTrue(allowed())
        self.assertTrue(allowed(None))
        ledger.begin("other")
        self.assertFalse(allowed())

    def test_queue_recovery_end_to_end(self):
        from tests.TestDailyQueueRuntime import TestTaskQueueIntegration
        from unittest.mock import patch
        from src.daily_gifts import GiftRunner
        from src.queue_policy import ALLOW_SPENDING_KEY
        from src import gift_rules

        for mode in ("matched", "no_click", "mismatch", "purchase", "restock", "receipt_buy", "denied", "crash", "skip"):
            with self.subTest(mode=mode):
                fixture = TestTaskQueueIntegration()
                self.addCleanup(fixture.doCleanups)
                rows = [builtin_row("training"), builtin_row("gifts")]
                task = fixture.make_task(rows)
                task.config.update(config())
                task.config[ALLOW_SPENDING_KEY] = True
                task.info_set = Mock()
                task.run_stats_store = Mock()
                task.capture_failure = Mock()
                journal = QueueJournal()
                task._queue_journal_override = journal
                state = journal.begin(rows, allow_spending=True)
                if mode != "crash":
                    journal.record_run(state, [
                        dict(key="builtin:training", status="failed" if mode == "skip" else "completed"),
                        dict(key="builtin:gifts", status="blocked")])
                    if mode == "skip":
                        journal.confirm_and_skip_current()
                if mode in ("restock", "receipt_buy", "denied"):
                    n = int(mode != "restock")
                    w = FakeGiftWorld([person(A_FU, [tile(73,A,owned=1)], received=n, shared=12-n)],
                                      [dict(name=A,price=2000,owned=1,point=(370,270))], coins=6000)
                    if n:
                        pending(w.ledger,count=n)
                    task.config[ALLOW_SPENDING_KEY] = mode != "denied"
                elif mode == "no_click":
                    w = FakeGiftWorld([person(A_FU,[tile(73,A,owned=3)])])
                elif mode == "purchase":
                    w = scenario(kind="gift_purchase")
                else:
                    w = scenario(shared=9 if mode in ("matched", "skip", "crash") else 10)
                from src.daily_queue_runtime import QueueRuntime
                run_queue = QueueRuntime.run
                def checked_run(runtime, pending_rows):
                    self.assertFalse(runtime._allow_spending)
                    self.assertEqual([row["key"] for row in pending_rows],
                                     [row["key"] for row in rows] if mode == "crash" else ["builtin:gifts"])
                    return run_queue(runtime, pending_rows)

                def make_runner(session, **kwargs):
                    self.assertEqual(kwargs["recover_gifts"], mode != "purchase")
                    return GiftRunner(w,w,ledger=w.ledger,clock=lambda:w.time,poll=.5,**kwargs)
                with patch.object(QueueRuntime, "run", checked_run), \
                        patch("src.pending_charges.default_ledger",return_value=w.ledger), \
                        patch("src.daily_gifts.GiftRunner",side_effect=make_runner), \
                        patch("src.tasks.AutoDailyTask.record_event"), \
                        patch("src.tasks.AutoDailyTask.record_diagnostic"), \
                        patch("src.tasks.AutoDailyTask.close_game_after_daily",return_value=None):
                    ok=task.run()
                self.assertEqual(ok,mode not in ("mismatch","purchase"),mode)
                self.assertEqual(journal.load()[0] is None,ok)
                bought = {"receipt_buy": 1}.get(mode, 0)
                self.assertEqual(len(w.buys), bought, mode)
                if bought:
                    self.assertEqual(w.sent, [(A_FU,A,1),(A_FU,A,bought)])
                else:
                    self.assertEqual(bool(w.sent),mode in ("no_click","denied","restock"))
                self.assertTrue(task.config[gift_rules.BUY])
                if mode=="purchase":
                    self.assertFalse(w.actions)

    def test_retry_after_unselected_bag_failure(self):
        w=FakeGiftWorld([person(A_FU,[tile(73,A,owned=3)])])
        w.place="bag"
        w.runner.recover_gifts=True
        result=w.runner.run(config())
        self.assertTrue(result.success,result.report)
        self.assertEqual(w.actions.count(GIFT_BUTTON),1)
        self.assertFalse(w.buys)

    def test_read_only_never_reconciles(self):
        w=scenario()
        w.runner.run(config(read_only=True))
        self.assertFalse(w.actions)
        self.assertTrue(w.ledger.snapshot().blocked)

    def test_recover_existing_bag(self):
        w=scenario()
        w.place="bag"
        result=w.runner.run(config())
        self.assertTrue(result.success,result.report)
        self.assertNotIn(GIFT_BUTTON,w.actions)
        self.assertFalse(w.ledger.snapshot().blocked)
