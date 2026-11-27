import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from quota_requests import main, request_body, response_record


class QuotaRequestTests(unittest.TestCase):
    def test_spot_request_preserves_region_resource_semantics(self):
        entry = {"properties": {
            "name": {"value": "TotalLowPriorityCores"}, "unit": "Count",
            "isQuotaApplicable": True, "limit": {"value": 0},
        }}
        body = request_body(entry, 24)
        self.assertEqual(body["properties"]["resourceType"], "lowPriority")
        self.assertEqual(body["properties"]["limit"]["value"], 24)

    def test_unapproved_family_or_limit_is_rejected(self):
        for name, limit in (("standardNCADSH100v5Family", 8), ("standardDDSv5Family", 16)):
            with self.assertRaises(ValueError):
                request_body({"properties": {"name": {"value": name}}}, limit)

    def test_nonapplicable_quota_requires_support_instead_of_put(self):
        with self.assertRaisesRegex(ValueError, "support"):
            request_body({"properties": {
                "name": {"value": "TotalDedicatedCores"}, "isQuotaApplicable": False,
            }}, 40)

    def test_rejected_http_request_is_not_marked_submitted(self):
        result = response_record("TotalLowPriorityCores", 24, 400, {
            "x-ms-request-id": "transport-id",
        }, {"error": {"code": "QuotaNotAvailable"}})
        self.assertEqual(result["status"], "rejected")
        self.assertIsNone(result["quota_request_id"])

    def test_accepted_response_keeps_only_opaque_quota_request_id(self):
        result = response_record("TotalLowPriorityCores", 24, 202, {
            "Location": "https://management.azure.com/subscriptions/private-scope/providers/Microsoft.Quota/operationsStatus/operation-123?api-version=2025-09-01",
        }, {})
        self.assertEqual(result["status"], "submitted")
        self.assertEqual(result["quota_request_id"], "operation-123")
        self.assertNotIn("private-scope", str(result))

    def test_resource_location_is_not_a_quota_request_id(self):
        result = response_record("TotalLowPriorityCores", 24, 200, {
            "Location": "https://management.azure.com/providers/Microsoft.Quota/quotas/TotalLowPriorityCores",
        }, {})
        self.assertEqual(result["status"], "accepted_untracked")
        self.assertIsNone(result["quota_request_id"])

    def test_attempt_without_receipt_blocks_resubmission(self):
        with TemporaryDirectory() as directory:
            (Path(directory) / "quota_attempts.jsonl").write_text("{}\n")
            identity = {"name": "2025-Project", "id": "fixture", "user": {"name": "fixture@example.invalid"}}
            argv = ["quota_requests.py", "--owner", "fixture@example.invalid", "--evidence-dir", directory]
            with patch("sys.argv", argv), patch("quota_requests.cli_json", return_value=identity), \
                    patch("quota_requests.AzureCliCredential") as credential, \
                    patch("quota_requests.requests.Session") as session:
                credential.return_value.get_token.return_value = SimpleNamespace(token="fixture")
                session.return_value.get.return_value.json.return_value = {"value": []}
                with self.assertRaisesRegex(RuntimeError, "resubmission"):
                    main()
                credential.assert_not_called()


if __name__ == "__main__":
    unittest.main()
