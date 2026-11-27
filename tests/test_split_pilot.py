import hashlib
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import MagicMock, patch

import split_pilot as split
from transfer import IntegrityError


def fixture_cases():
    cases = []
    for number in range(1, 485):
        case_id = f"BRATS_{number:03}"
        cases.append({
            "case_id": case_id, "WT_ml": float(number),
            "ET_voxels": 0 if number % 40 == 0 else number,
            "image": {"sha256": hashlib.sha256(f"image{number}".encode()).hexdigest(),
                      "bytes": len(f"image{number}"), "relative_path": f"imagesTr/{case_id}.nii.gz"},
            "mask": {"sha256": hashlib.sha256(f"mask{number}".encode()).hexdigest(),
                     "bytes": len(f"mask{number}"), "relative_path": f"labelsTr/{case_id}.nii.gz"},
        })
    return cases


class SplitTests(unittest.TestCase):
    def test_exact_stratified_reproducible_split_and_pilot_without_holdout_leakage(self):
        cases = fixture_cases()
        record, pilot = split.make_split(cases)
        self.assertEqual((record, pilot), split.make_split(list(reversed(cases))))
        self.assertEqual(Counter(row["partition"] for row in record["cases"]),
                         {"train": 339, "dev_validation": 73, "locked_test": 72})
        self.assertEqual(Counter(row["partition"] for row in record["cases"]
                                 if row["ET_voxels"] == 0),
                         {"train": 8, "dev_validation": 2, "locked_test": 2})
        self.assertEqual(len(record["stratum_counts"]), 6)
        for stratum, counts in record["stratum_counts"].items():
            members = [r for r in record["cases"] if r["stratum"] == stratum]
            self.assertEqual(counts, {p: sum(r["partition"] == p for r in members)
                                     for p in split.PARTITIONS})
            ordered = sorted(members, key=lambda r: hashlib.sha256(
                f'20261121{r["case_id"]}'.encode("ascii")).hexdigest())
            expected = (["train"] * counts["train"] +
                        ["dev_validation"] * counts["dev_validation"] +
                        ["locked_test"] * counts["locked_test"])
            self.assertEqual([r["partition"] for r in ordered], expected)
        full = {row["case_id"]: row for row in record["cases"]}
        self.assertEqual(Counter(row["partition"] for row in pilot["cases"]),
                         {"train": 16, "dev_validation": 4})
        for partition in ("train", "dev_validation"):
            chosen = [full[row["case_id"]] for row in pilot["cases"]
                      if row["partition"] == partition]
            self.assertTrue(any(row["ET_voxels"] == 0 for row in chosen))
            self.assertEqual(min(row["WT_ml"] for row in chosen),
                             min(row["WT_ml"] for row in full.values()
                                 if row["partition"] == partition))
        pilot_json = json.dumps(pilot)
        for row in record["cases"]:
            if row["partition"] == "locked_test":
                self.assertNotIn(row["case_id"], pilot_json)
        for field in ("WT_ml", "ET_voxels", "stratum", "tertile"):
            self.assertNotIn(field, pilot_json)

    def test_ineligible_duplicate_and_nonfinite_audit_inputs_are_rejected(self):
        for mutate in (
            lambda c: c[0].update(case_id="BRATS_485"),
            lambda c: c[0].update(WT_ml=float("nan")),
            lambda c: c[0].update(ET_voxels=-1),
            lambda c: c[0].update(ET_voxels=0),
            lambda c: c[0]["image"].update(sha256=c[1]["image"]["sha256"]),
        ):
            with self.subTest(mutate=mutate):
                cases = fixture_cases()
                mutate(cases)
                with self.assertRaises(IntegrityError):
                    split.make_split(cases)

    def test_tied_volumes_stay_in_same_tertile_without_losing_exact_totals(self):
        cases = fixture_cases()
        for row in cases:
            row["WT_ml"] = 1.0
        record, _ = split.make_split(cases)
        self.assertEqual(Counter(row["partition"] for row in record["cases"]),
                         {"train": 339, "dev_validation": 73, "locked_test": 72})
        self.assertEqual(len({row["stratum"].split(":")[1] for row in record["cases"]}), 1)

    def test_freeze_is_create_only_hash_bound_and_detects_tampering(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp) / "split-v1"
            record, pilot = split.make_split(fixture_cases())
            split.freeze(directory, record, pilot, {"audit_sha256": "a" * 64})
            loaded = split.load_frozen(directory)
            self.assertEqual(loaded["split_manifest.json"], record)
            with self.assertRaises(FileExistsError):
                split.freeze(directory, record, pilot, {})
            path = directory / "pilot_manifest.json"
            path.write_bytes(path.read_bytes() + b" ")
            with self.assertRaises(IntegrityError):
                split.load_frozen(directory)

    def test_publication_plan_keeps_full_record_out_of_dev(self):
        record, pilot = split.make_split(fixture_cases())
        payloads = split.manifest_payloads(record, pilot)
        plan = split.publication_plan(record, pilot, payloads)
        self.assertEqual(sum(row["kind"] == "image" and row["container"] == "sealed"
                             for row in plan), 72)
        self.assertEqual(sum(row["kind"] == "image" and row["container"] == "dev"
                             for row in plan), 20)
        self.assertEqual({row["container"] for row in plan}, {"dev", "sealed"})
        for item in plan:
            if item["container"] == "dev" and "data" in item:
                body = item["data"].decode("utf-8")
                for row in record["cases"]:
                    if row["partition"] == "locked_test":
                        self.assertNotIn(row["case_id"], body)

    def test_publication_refuses_any_existing_target_before_upload(self):
        blob = MagicMock()
        blob.get_container_client.return_value.list_blobs.return_value = [object()]
        with self.assertRaises(IntegrityError):
            split.assert_empty_targets(blob)
        blob.get_blob_client.assert_not_called()

    def test_frozen_hash_cannot_be_bypassed_by_editing_only_manifest_hash_sidecar(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp) / "split-v1"
            record, pilot = split.make_split(fixture_cases())
            split.freeze(directory, record, pilot, {})
            path = directory / "pilot_manifest.json"
            path.write_bytes(path.read_bytes() + b" ")
            path.with_suffix(".json.sha256").write_text(
                hashlib.sha256(path.read_bytes()).hexdigest() + "\n")
            with self.assertRaises(IntegrityError):
                split.load_frozen(directory)

    def test_publication_checksum_failure_stops_without_retry_or_success_receipt(self):
        cases = fixture_cases()
        record, pilot = split.make_split(cases)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            directory = root / "split-v1"
            digest = split.freeze(directory, record, pilot, {})
            selected = {row["case_id"] for row in pilot["cases"]}
            selected.update(row["case_id"] for row in record["cases"]
                            if row["partition"] == "locked_test")
            for row in cases:
                if row["case_id"] not in selected:
                    continue
                number = int(row["case_id"].split("_")[1])
                for kind in ("image", "mask"):
                    path = root / "Raw" / "Task01_BrainTumour" / row[kind]["relative_path"]
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(f"{kind}{number}".encode())
            blob, lake = MagicMock(), MagicMock()
            blob.get_container_client.return_value.list_blobs.return_value = []
            blob.get_blob_client.return_value.upload_blob.return_value = {"etag": '"version"'}
            blob.get_blob_client.return_value.download_blob.return_value.chunks.return_value = [b"corrupt"]
            lake.get_file_system_client.return_value.get_directory_client.return_value.get_access_control.return_value = {
                "acl": "user::rwx,group::---,other::---,default:user::rwx,default:group::---,default:other::---"
            }
            evidence = root / "evidence"
            with patch.object(split, "read_cases", return_value=(cases, {})), \
                    patch.object(split, "clients", return_value=(blob, lake)):
                with self.assertRaisesRegex(IntegrityError, "checksum mismatch"):
                    split.publish(root, directory, root / "inventory.json", digest, evidence)
            blob.get_blob_client.assert_called_once()
            self.assertEqual(blob.get_blob_client.call_args.args[0], "dev")
            uploader = blob.get_blob_client.return_value.upload_blob
            uploader.assert_called_once()
            self.assertIs(uploader.call_args.kwargs["overwrite"], False)
            self.assertFalse((evidence / "publication_verification.json").exists())
