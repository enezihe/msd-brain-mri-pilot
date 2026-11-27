import unittest
from datetime import datetime, timedelta, timezone

from recovery_watch import recovery_action, training_start
from probe_watch import ArmClient, WatchPolicy


class RecoveryWatchTests(unittest.TestCase):
    def setUp(self):
        self.submitted = datetime(2026, 11, 24, 13, tzinfo=timezone.utc)
        self.started = self.submitted + timedelta(minutes=45)
        self.events = [{"event": "training_start", "attempt_number": 1,
                        "observed_utc": self.started.isoformat(), "resume_from_epoch": 0}]

    def test_cancel_is_twenty_minutes_from_training_not_submission(self):
        policy = WatchPolicy(self.submitted, execution_seconds=7200)
        self.assertEqual(recovery_action(policy, self.started, "Running", 1, 1, 1, self.events), "wait")
        self.assertEqual(recovery_action(policy, self.started + timedelta(seconds=1199),
                                        "Running", 1, 1, 1, self.events), "wait")
        self.assertEqual(recovery_action(policy, self.started + timedelta(seconds=1200),
                                        "Running", 1, 1, 1, self.events), "cancel_recovery")
        self.assertEqual(recovery_action(policy, self.started + timedelta(seconds=1200),
                                        "Running", 1, 1, 2, self.events), "wait")

    def test_missing_training_event_does_not_start_cancellation_clock(self):
        policy = WatchPolicy(self.submitted, execution_seconds=7200)
        self.assertIsNone(training_start([], 1))
        self.assertEqual(recovery_action(policy, self.started, "Running", 1, 1, 1, []), "wait")
        with self.assertRaises(ValueError):
            training_start(self.events * 2, 1)
        with self.assertRaises(ValueError):
            training_start([{**self.events[0], "resume_from_epoch": 3}], 1)
        with self.assertRaises(ValueError):
            ArmClient("00000000-0000-0000-0000-000000000000", job="msd-pilot-recovery-003")

    def test_terminal_and_queue_guards_remain_effective(self):
        policy = WatchPolicy(self.submitted, execution_seconds=7200)
        self.assertEqual(recovery_action(policy, self.submitted, "Queued", 0, 0, 1, []), "wait")
        self.assertEqual(recovery_action(policy, self.submitted + timedelta(minutes=30),
                                        "Queued", 0, 0, 1, []), "cancel_scheduling")
        self.assertEqual(recovery_action(policy, self.started + timedelta(hours=1),
                                        "Failed", 0, 0, 1, self.events), "terminal")


if __name__ == "__main__":
    unittest.main()
