import hashlib
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

from transfer import (
    ARCHIVE_SHA256, IntegrityError, build_inventory,
    clients, initialize_containers, validate_remote_inventory, verify_local, verify_stream,
)


class TransferTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.raw = self.root / "Raw" / "Task01_BrainTumour"
        records = []
        for name, data in {
            "dataset.json": b'{"name":"BRATS"}',
            "imagesTr/BRATS_001.nii.gz": b"training-image",
            "labelsTr/BRATS_001.nii.gz": b"reference-mask",
            "imagesTs/BRATS_485.nii.gz": b"test-image",
            "imagesTr/._BRATS_001.nii.gz": b"Mac-metadata",
        }.items():
            path = self.raw / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            records.append({
                "path": "Task01_BrainTumour/" + name,
                "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
            })
        self.records = records
        self.write_manifest()
        (self.root / "download_provenance.json").write_text(
            json.dumps({"archive_sha256_measured": ARCHIVE_SHA256}), encoding="utf-8"
        )
        analysis = self.root / "Analysis"
        analysis.mkdir()
        for name in (
            "dataset_summary.json", "Dataset_Analysis_2026-11-22.md",
            "image_inventory.csv", "channel_statistics.csv",
            "label_region_statistics.csv", "quality_flags.csv", "mri_label_preview.png",
        ):
            (analysis / name).write_bytes(b"supporting evidence")
        self.counts = {"imagesTr": 1, "labelsTr": 1, "imagesTs": 1}

    def write_manifest(self):
        (self.root / "download_files.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in self.records), encoding="utf-8"
        )

    def inventory(self):
        return build_inventory(self.root, expected_counts=self.counts)

    def test_excludes_appledouble_and_preserves_release_support_separation(self):
        items = self.inventory()
        self.assertEqual(sum(item.kind == "release" for item in items), 4)
        self.assertEqual(sum(item.kind == "support" for item in items), 9)
        self.assertFalse(any("._" in item.blob for item in items))
        self.assertTrue(all(item.download_sha256 == item.sha256 for item in items if item.kind == "release"))
        self.assertTrue(all(item.download_sha256 is None for item in items if item.kind == "support"))

    def test_same_size_local_corruption_stops_preflight(self):
        image = self.raw / "imagesTr" / "BRATS_001.nii.gz"
        image.write_bytes(b"X" + image.read_bytes()[1:])
        with self.assertRaisesRegex(IntegrityError, "checksum"):
            self.inventory()

    def test_manifest_traversal_is_rejected(self):
        self.records[0]["path"] = "Task01_BrainTumour/../outside"
        self.write_manifest()
        with self.assertRaisesRegex(IntegrityError, "path"):
            self.inventory()

    def test_unmanifested_source_file_stops_preflight(self):
        (self.raw / "extra.json").write_bytes(b"unexpected")
        with self.assertRaisesRegex(IntegrityError, "inventory"):
            self.inventory()

    def test_duplicate_manifest_path_is_rejected(self):
        self.records.append(self.records[0])
        self.write_manifest()
        with self.assertRaisesRegex(IntegrityError, "Duplicate"):
            self.inventory()

    def test_local_change_after_inventory_stops_transfer(self):
        item = next(item for item in self.inventory() if item.kind == "release")
        item.local.write_bytes(b"X" + item.local.read_bytes()[1:])
        with self.assertRaisesRegex(IntegrityError, "checksum"):
            verify_local(item)

    def test_remote_chunks_match_both_reference_hashes(self):
        item = next(item for item in self.inventory() if item.kind == "release")
        payload = item.local.read_bytes()
        digest = verify_stream(item, (payload[i:i + 2] for i in range(0, len(payload), 2)))
        self.assertEqual(digest, item.sha256)
        self.assertEqual(digest, item.download_sha256)

    def test_remote_same_length_corruption_is_rejected(self):
        item = next(item for item in self.inventory() if item.kind == "release")
        payload = item.local.read_bytes()
        with self.assertRaisesRegex(IntegrityError, "checksum"):
            verify_stream(item, [b"X" + payload[1:]])

    def test_remote_truncation_is_rejected(self):
        item = next(item for item in self.inventory() if item.kind == "release")
        with self.assertRaisesRegex(IntegrityError, "size"):
            verify_stream(item, [item.local.read_bytes()[:-1]])

    def test_download_manifest_hash_is_checked_independently(self):
        item = next(item for item in self.inventory() if item.kind == "release")
        item = replace(item, download_sha256="0" * 64)
        with self.assertRaisesRegex(IntegrityError, "checksum"):
            verify_stream(item, [item.local.read_bytes()])

    def test_remote_extra_file_is_rejected(self):
        items = self.inventory()
        actual = {
            item.blob: SimpleNamespace(content_length=item.size, permissions="rw-------")
            for item in items
        }
        actual["unexpected"] = SimpleNamespace(content_length=0, permissions="rw-------")
        with self.assertRaisesRegex(IntegrityError, "inventory"):
            validate_remote_inventory(items, actual)

    def test_remote_group_or_other_access_is_rejected(self):
        items = self.inventory()
        actual = {
            item.blob: SimpleNamespace(content_length=item.size, permissions="rw-------")
            for item in items
        }
        actual[items[0].blob].permissions = "rw-r-----"
        with self.assertRaisesRegex(IntegrityError, "ACL"):
            validate_remote_inventory(items, actual)

    def test_cli_credential_uses_subscription_not_conflicting_tenant_option(self):
        identity = {
            "user": {"name": "steward@example.invalid"}, "name": "2025-Project",
            "id": "fixture-subscription", "tenantId": "fixture-tenant",
        }
        with (
            patch("transfer.cli_json", return_value=identity),
            patch("azure.identity.AzureCliCredential") as credential,
            patch("azure.storage.blob.BlobServiceClient"),
            patch("azure.storage.filedatalake.DataLakeServiceClient"),
        ):
            clients("fixtureaccount", "steward@example.invalid")
            credential.assert_called_once_with(subscription="fixture-subscription", process_timeout=60)

    def test_filesystem_root_uses_nonempty_slash_path(self):
        blob = MagicMock()
        blob.list_containers.return_value = []
        lake = MagicMock()
        directory = lake.create_file_system.return_value.get_directory_client.return_value
        directory.get_access_control.return_value = {
            "owner": "fixture-id",
            "acl": "user::rwx,group::---,other::---,default:user::rwx,default:group::---,default:other::---",
        }
        with patch("transfer.clients", return_value=(blob, lake)), patch("transfer.cli_json", return_value={"id": "fixture-id"}):
            initialize_containers("fixtureaccount", "steward@example.invalid")
        self.assertEqual(
            lake.create_file_system.return_value.get_directory_client.call_args_list,
            [call("/")] * 4,
        )

    def test_partial_container_completion_rejects_existing_data(self):
        blob = MagicMock()
        blob.list_containers.return_value = [SimpleNamespace(name="raw")]
        lake = MagicMock()
        lake.get_file_system_client.return_value.get_paths.return_value = [SimpleNamespace(name="existing-file")]
        with patch("transfer.clients", return_value=(blob, lake)), patch("transfer.cli_json", return_value={"id": "fixture-id"}):
            with self.assertRaisesRegex(IntegrityError, "empty"):
                initialize_containers("fixtureaccount", "steward@example.invalid", complete_empty=True)

    def test_partial_container_completion_rejects_unexpected_names(self):
        blob = MagicMock()
        blob.list_containers.return_value = [SimpleNamespace(name="unrelated")]
        lake = MagicMock()
        with patch("transfer.clients", return_value=(blob, lake)), patch("transfer.cli_json", return_value={"id": "fixture-id"}):
            with self.assertRaisesRegex(IntegrityError, "Unexpected"):
                initialize_containers("fixtureaccount", "steward@example.invalid", complete_empty=True)


if __name__ == "__main__":
    unittest.main()
