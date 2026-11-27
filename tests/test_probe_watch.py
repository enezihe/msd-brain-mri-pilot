import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import patch

from probe_watch import ArmClient, WatchPolicy, smoke_scope


class WatchPolicyTests(unittest.TestCase):
    def test_cancel_uses_sdk_supported_api_without_changing_read_api(self):
        client = ArmClient.__new__(ArmClient)
        client.job_name = "msd-pilot-recovery-002"
        client.base = "https://management.azure.com/synthetic-workspace"
        client.token = SimpleNamespace(expires_on=float("inf"), token="synthetic-test-token")
        with patch("probe_watch.urlopen") as transport:
            response = transport.return_value.__enter__.return_value
            response.read.side_effect = [b"{}", b""]
            response.status = 202
            self.assertEqual(client.job(), {})
            self.assertEqual(client.cancel(), {"http_status": 202})
        read, cancel = [call.args[0] for call in transport.call_args_list]
        self.assertEqual(read.method, "GET")
        self.assertTrue(read.full_url.endswith("/jobs/msd-pilot-recovery-002?api-version=2024-04-01"))
        self.assertEqual(cancel.method, "POST")
        self.assertTrue(cancel.full_url.endswith(
            "/jobs/msd-pilot-recovery-002/cancel?api-version=2023-04-01-preview"))
        self.assertEqual(cancel.data, b"")

    def test_only_explicitly_approved_smoke_attempts_have_monitor_scope(self):
        self.assertEqual(smoke_scope(1), ("smoke_001", "msd-pilot-smoke-001"))
        self.assertEqual(smoke_scope(2), ("smoke_002", "msd-pilot-smoke-002"))
        for value in (0, 3, True, "2"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                smoke_scope(value)
        with self.assertRaises(ValueError):
            ArmClient("00000000-0000-0000-0000-000000000000", job="msd-pilot-smoke-003")

    def setUp(self):
        self.start = datetime(2026, 11, 23, 20, tzinfo=timezone.utc)
        self.policy = WatchPolicy(self.start)

    def test_only_three_new_approved_prediction_jobs_are_monitorable(self):
        for mode in ("predict", "dice", "replay"):
            job = f"msd-pilot-{mode}-001"
            self.assertEqual(ArmClient("00000000-0000-0000-0000-000000000000", job=job).job_name, job)
        with self.assertRaises(ValueError):
            ArmClient("00000000-0000-0000-0000-000000000000", job="msd-pilot-replay-002")

    def test_cpu_queue_has_conservative_one_hour_bound_without_changing_gpu_default(self):
        policy = WatchPolicy(self.start, queue_window_seconds=3600)
        self.assertEqual(policy.observe(self.start, "Queued", 0, 1), "wait")
        self.assertEqual(policy.observe(self.start + timedelta(seconds=3600), "Queued", 0, 1),
                         "cancel_queue_timeout")
        self.assertEqual(self.policy.queue_window_seconds, 43200)
        with self.assertRaises(ValueError):
            WatchPolicy(self.start, queue_window_seconds=86400)

    def observe(self, seconds, status="Queued", current=0, target=0):
        return self.policy.observe(
            self.start + timedelta(seconds=seconds), status, current, target
        )

    def test_zero_target_cancels_at_thirty_minutes_not_before(self):
        self.assertEqual(self.observe(0), "wait")
        self.assertEqual(self.observe(600), "wait")
        self.assertEqual(self.observe(1200), "wait")
        self.assertEqual(self.observe(1799), "wait")
        self.assertEqual(self.observe(1800), "cancel_scheduling")

    def test_target_one_resets_continuous_zero_timer(self):
        self.observe(0)
        self.assertEqual(self.observe(600, target=1), "wait")
        self.assertIsNone(self.policy.zero_target_since)
        self.observe(1200)
        self.assertEqual(self.observe(2400), "wait")
        self.assertEqual(self.observe(3000), "cancel_scheduling")

    def test_capacity_wait_is_allowed_until_twelve_hour_queue_boundary(self):
        self.assertEqual(self.observe(0, target=1), "wait")
        self.assertEqual(self.observe(43199, target=1), "wait")
        self.assertEqual(self.observe(43200, target=1), "cancel_queue_timeout")

    def test_running_job_is_not_canceled_by_zero_target_timer(self):
        self.observe(0)
        self.assertEqual(self.observe(1800, "Running", current=1), "wait")
        self.assertIsNone(self.policy.zero_target_since)

    def test_execution_has_a_separate_one_hour_backstop_after_capacity_wait(self):
        self.assertEqual(self.observe(43100, "Running", current=1, target=1), "wait")
        self.assertEqual(self.observe(43200, "Running", current=1, target=1), "wait")
        self.assertEqual(self.observe(46699, "Running", current=1, target=1), "wait")
        self.assertEqual(self.observe(46700, "Running", current=1, target=1), "cancel_run_timeout")

    def test_terminal_status_takes_precedence_over_expired_timers(self):
        self.observe(0)
        for status in ("Completed", "Canceled", "Failed"):
            with self.subTest(status=status):
                self.assertEqual(self.observe(50000, status), "terminal")

    def test_smoke_has_two_hour_execution_backstop_without_changing_probe_default(self):
        policy = WatchPolicy(self.start, execution_seconds=7200)
        self.assertEqual(policy.observe(self.start, "Running", 1, 1), "wait")
        self.assertEqual(policy.observe(self.start + timedelta(seconds=3600), "Running", 1, 1), "wait")
        self.assertEqual(policy.observe(self.start + timedelta(seconds=7200), "Running", 1, 1),
                         "cancel_run_timeout")
        with self.assertRaises(ValueError):
            WatchPolicy(self.start, execution_seconds=86400)

    def test_invalid_node_counts_and_backdated_observations_are_rejected(self):
        for current, target in ((-1, 0), (0, 2), (True, 1)):
            with self.subTest(current=current, target=target):
                with self.assertRaises(ValueError):
                    self.observe(0, current=current, target=target)
        with self.assertRaises(ValueError):
            self.observe(-1)

    def test_unknown_status_does_not_silently_count_as_capacity_wait(self):
        with self.assertRaises(ValueError):
            self.observe(0, "UnexpectedServiceState", target=1)


if __name__ == "__main__":
    unittest.main()
