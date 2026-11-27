import argparse
import bisect
import copy
import csv
import hashlib
import io
import json
import math
import re
import statistics
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from transfer import (
    ARCHIVE_SHA256, IntegrityError, clients, hash_chunks, local_digest, same_etag,
)


PARTITIONS = ("train", "dev_validation", "locked_test")
SEED = 20261121
ACCOUNT = "stmsdbrainpilotcc01"
BASE = "task01/release-v1/split-v1"
TARGETS = {"dev": BASE + "/pilot-20", "sealed": BASE + "/locked-test"}
DATA_CONTRACT = {
    "version": "1", "dataset": "MSD Task01 BrainTumour",
    "shape": [240, 240, 155, 4], "image_dtype": "float32",
    "mask_dtype": "uint8", "orientation": "RAS", "spacing_mm": [1, 1, 1],
    "channels": ["FLAIR", "T1w", "T1gd", "T2w"],
    "labels": {"0": "background", "1": "edema",
               "2": "non-enhancing tumour", "3": "enhancing tumour"},
    "regions": {"WT": [1, 2, 3], "TC": [2, 3], "ET": [3]},
    "volume_ml": "voxel_count * abs(det(affine[:3,:3])) / 1000",
    "use": "Research pipeline pilot only; no accuracy or clinical claims",
}


def json_bytes(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def ordering(row):
    return sha(f'{SEED}{row["case_id"]}'.encode("ascii"))


def apportion(sizes, target):
    """Hamilton allocation; exact integer arithmetic, lower tertile wins ties."""
    total = sum(sizes)
    if not 0 <= target <= total:
        raise IntegrityError("Allocation exceeds the available stratum sizes.")
    if total == 0:
        return [0] * len(sizes)
    counts = [size * target // total for size in sizes]
    ranks = sorted(range(len(sizes)), key=lambda i: (-(sizes[i] * target % total), i))
    for index in ranks[:target - sum(counts)]:
        counts[index] += 1
    return counts


def make_split(cases):
    cases = copy.deepcopy(cases)
    expected = {f"BRATS_{number:03}" for number in range(1, 485)}
    if len(cases) != 484 or {row["case_id"] for row in cases} != expected:
        raise IntegrityError("Split requires exactly the 484 unique labelled case IDs.")
    for row in cases:
        if (not math.isfinite(row["WT_ml"]) or row["WT_ml"] <= 0
                or not isinstance(row["ET_voxels"], int) or row["ET_voxels"] < 0):
            raise IntegrityError("Invalid allocation-only volume data.")
        for key, folder in (("image", "imagesTr"), ("mask", "labelsTr")):
            item = row[key]
            if (item["relative_path"] != f'{folder}/{row["case_id"]}.nii.gz'
                    or not re.fullmatch(r"[a-f0-9]{64}", item["sha256"])
                    or not isinstance(item["bytes"], int) or item["bytes"] <= 0):
                raise IntegrityError("Invalid labelled source object.")
    if len({row["image"]["sha256"] for row in cases}) != 484:
        raise IntegrityError("Duplicate labelled images require grouping before freezing.")
    if sum(row["ET_voxels"] == 0 for row in cases) != 12:
        raise IntegrityError("ET-empty count differs from the approved audited cohort.")
    cutpoints = statistics.quantiles([row["WT_ml"] for row in cases], n=3, method="inclusive")
    strata = {f"{status}:T{tertile}": [] for status in ("empty", "nonempty")
              for tertile in (1, 2, 3)}
    for row in cases:
        tertile = bisect.bisect_left(cutpoints, row["WT_ml"]) + 1
        status = "empty" if row["ET_voxels"] == 0 else "nonempty"
        row["stratum"] = f"{status}:T{tertile}"
        strata[row["stratum"]].append(row)
    counts = {}
    for status, targets in (("empty", (8, 2, 2)), ("nonempty", (331, 71, 70))):
        names = [f"{status}:T{i}" for i in (1, 2, 3)]
        sizes = [len(strata[name]) for name in names]
        train = apportion(sizes, targets[0])
        remaining = [size - count for size, count in zip(sizes, train)]
        validation = apportion(remaining, targets[1])
        for index, name in enumerate(names):
            allocation = (train[index], validation[index], remaining[index] - validation[index])
            counts[name] = dict(zip(PARTITIONS, allocation))
            ordered = sorted(strata[name], key=ordering)
            offset = 0
            for partition, count in zip(PARTITIONS, allocation):
                for row in ordered[offset:offset + count]:
                    row["partition"] = partition
                offset += count
    pilot_rows = []
    selection = {}
    for partition, count in (("train", 16), ("dev_validation", 4)):
        candidates = sorted((row for row in cases if row["partition"] == partition), key=ordering)
        edge = next(row for row in candidates if row["ET_voxels"] == 0)
        small = min(candidates, key=lambda row: (row["WT_ml"], ordering(row)))
        selected = {edge["case_id"], small["case_id"]}
        for row in candidates:
            if len(selected) == count:
                break
            selected.add(row["case_id"])
        selection[partition] = {"ET_empty": edge["case_id"], "small_WT": small["case_id"]}
        pilot_rows.extend({key: row[key] for key in ("case_id", "partition", "image", "mask")}
                          for row in candidates if row["case_id"] in selected)
    record = {
        "version": "split-v1", "seed": SEED, "archive_sha256": ARCHIVE_SHA256,
        "method": {
            "WT_tertiles": "Global steward audit; inclusive linear quantiles at 1/3 and 2/3",
            "tertile_boundary": "Values equal to a cutpoint stay in the lower tertile",
            "cutpoints_ml": cutpoints,
            "allocation": "Within each ET group: Hamilton train, then Hamilton validation "
                          "on remaining sizes; locked gets remainder; lower tertile breaks ties",
            "ordering": "sha256(ASCII(str(seed) + case_id)), ascending within each stratum",
            "assignment": list(PARTITIONS),
            "audit_use": "WT tertiles and ET-empty status used only for split allocation",
        },
        "independence": "Case-level only; patient/site/longitudinal provenance unverified",
        "stratum_counts": counts, "pilot_selection": selection,
        "cases": sorted(cases, key=lambda row: row["case_id"]),
    }
    pilot = {
        "version": "pilot-20-v1", "split_manifest_sha256": sha(json_bytes(record)),
        "use": "Pipeline correctness only; never full training or model accuracy",
        "cases": sorted(pilot_rows, key=lambda row: row["case_id"]),
    }
    return record, pilot


def read_cases(data_root, inventory_path):
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    verified = {row["blob"]: row for row in inventory["files"]}
    input_hashes = {"inventory_sha256": local_digest(inventory_path)[1]}
    rows_by_file = {}
    for name in ("image_inventory.csv", "label_region_statistics.csv"):
        path = data_root / "Analysis" / name
        size, digest = local_digest(path)
        expected = verified[f"task01/source-d4239113/analysis/{name}"]
        if size != expected["bytes"] or digest != expected["sha256"]:
            raise IntegrityError("Audit differs from the verified steward snapshot.")
        input_hashes[name + "_sha256"] = digest
        with path.open(newline="", encoding="utf-8") as stream:
            rows_by_file[name] = list(csv.DictReader(stream))
    images = [row for row in rows_by_file["image_inventory.csv"] if row["split"] == "training"]
    masks = rows_by_file["label_region_statistics.csv"]
    image_by_id = {row["case_id"]: row for row in images}
    if len(images) != 484 or len(image_by_id) != 484 or len(masks) != 484:
        raise IntegrityError("Audit has missing or repeated labelled cases.")
    cases = []
    for mask in masks:
        image = image_by_id[mask["case_id"]]
        objects = {}
        for key, row, shape, dtype in (
            ("image", image, [240, 240, 155, 4], "float32"),
            ("mask", mask, [240, 240, 155], "uint8"),
        ):
            if (json.loads(row["shape"]) != shape or row["dtype"] != dtype
                    or row["spatial_units"] != "mm" or row["orientation"] != "RAS"
                    or float(row["qform_sform_max_delta"]) != 0
                    or int(row["trailing_uncompressed_bytes"]) != 0):
                raise IntegrityError("Case fails the audited Task01 geometry/type contract.")
            relative = row["file"].replace("\\", "/")
            source = verified["task01/source-d4239113/Task01_BrainTumour/" + relative]
            if (int(row["compressed_bytes"]) != source["bytes"]
                    or source["sha256"] != source["download_manifest_sha256"]
                    or (key == "image" and row["compressed_sha256"] != source["sha256"])):
                raise IntegrityError("Audit object differs from the verified source hashes.")
            objects[key] = {"relative_path": relative, "bytes": source["bytes"],
                            "sha256": source["sha256"]}
        if (mask["geometry_matches_image"] != "True"
                or int(mask["nonfinite_voxels"]) or int(mask["noninteger_voxels"])
                or sum(int(mask[f"label_{i}_voxels"]) for i in range(4)) != 240 * 240 * 155):
            raise IntegrityError("Mask fails the audited label contract.")
        cases.append({
            "case_id": mask["case_id"], "WT_ml": float(mask["WT_ml"]),
            "ET_voxels": int(mask["ET_voxels"]), **objects,
        })
    return cases, input_hashes


def manifest_payloads(record, pilot):
    return {
        "split_manifest.json": json_bytes(record),
        "pilot_manifest.json": json_bytes(pilot),
        "sealed_manifest.json": json_bytes({
            "version": "locked-test-v1", "split_manifest_sha256": sha(json_bytes(record)),
            "cases": [{key: row[key] for key in ("case_id", "image", "mask")}
                      for row in record["cases"] if row["partition"] == "locked_test"],
        }),
        "data_contract.json": json_bytes(DATA_CONTRACT),
    }


def freeze(directory, record, pilot, inputs):
    payloads = manifest_payloads(record, pilot)
    freeze_record = {
        "version": "1", "inputs": inputs,
        "files": {name: sha(data) for name, data in payloads.items()},
    }
    payloads["freeze_record.json"] = json_bytes(freeze_record)
    directory.mkdir(parents=True, exist_ok=False)
    for name, data in payloads.items():
        with (directory / name).open("xb") as stream:
            stream.write(data)
        with (directory / (name + ".sha256")).open("x", encoding="ascii") as stream:
            stream.write(sha(data) + "\n")
    return sha(payloads["freeze_record.json"])


def load_frozen(directory, expected_sha=None):
    freeze_path = directory / "freeze_record.json"
    root_hash = local_digest(freeze_path)[1]
    if root_hash != freeze_path.with_suffix(".json.sha256").read_text().strip():
        raise IntegrityError("Freeze record hash mismatch.")
    if expected_sha is not None and root_hash != expected_sha:
        raise IntegrityError("Freeze record differs from the separately pinned hash.")
    receipt = json.loads(freeze_path.read_bytes())
    loaded = {}
    for name in ("split_manifest.json", "pilot_manifest.json", "sealed_manifest.json",
                 "data_contract.json"):
        data = (directory / name).read_bytes()
        if sha(data) != receipt["files"][name]:
            raise IntegrityError(f"Frozen manifest hash mismatch: {name}")
        if sha(data) != (directory / (name + ".sha256")).read_text().strip():
            raise IntegrityError(f"Manifest sidecar hash mismatch: {name}")
        loaded[name] = json.loads(data)
    record = loaded["split_manifest.json"]
    cases = [{key: row[key] for key in ("case_id", "WT_ml", "ET_voxels", "image", "mask")}
             for row in record["cases"]]
    regenerated, pilot = make_split(cases)
    if regenerated != record or pilot != loaded["pilot_manifest.json"]:
        raise IntegrityError("Frozen split cannot be reproduced from the approved allocation rule.")
    for name, data in manifest_payloads(record, pilot).items():
        if sha(data) != receipt["files"][name]:
            raise IntegrityError("Frozen derived manifest is inconsistent.")
    loaded["freeze_record.json"] = receipt
    return loaded


def publication_plan(record, pilot, payloads):
    plan = []
    for container, cases in (
        ("dev", pilot["cases"]),
        ("sealed", [row for row in record["cases"] if row["partition"] == "locked_test"]),
    ):
        for row in cases:
            for kind in ("image", "mask"):
                item = row[kind]
                plan.append({
                    "container": container,
                    "blob": TARGETS[container] + "/" + item["relative_path"],
                    "relative_path": item["relative_path"], "kind": kind,
                    "bytes": item["bytes"], "sha256": item["sha256"],
                })
        names = (("pilot_manifest.json", "data_contract.json") if container == "dev"
                 else ("sealed_manifest.json", "split_manifest.json", "freeze_record.json"))
        for name in names:
            if name not in payloads:
                if name == "freeze_record.json":
                    continue
                raise IntegrityError("Missing publication manifest.")
            for filename, data in (
                (name, payloads[name]), (name + ".sha256", (sha(payloads[name]) + "\n").encode("ascii"))
            ):
                plan.append({
                    "container": container, "blob": TARGETS[container] + "/" + filename,
                    "kind": "manifest", "data": data, "bytes": len(data), "sha256": sha(data),
                })
    return plan


def assert_empty_targets(blob):
    for container, prefix in TARGETS.items():
        if any(blob.get_container_client(container).list_blobs(name_starts_with=prefix)):
            raise IntegrityError(f"Existing {container} target; no overwrite, resume or automatic retry.")


def publish(data_root, directory, inventory_path, expected_sha, evidence):
    from azure.core import MatchConditions

    frozen = load_frozen(directory, expected_sha)
    cases, inputs = read_cases(data_root, inventory_path)
    record, pilot = make_split(cases)
    if (record != frozen["split_manifest.json"]
            or inputs != frozen["freeze_record.json"]["inputs"]):
        raise IntegrityError("Steward audit/source snapshot changed after freezing.")
    payloads = {name: (directory / name).read_bytes() for name in frozen}
    plan = publication_plan(record, pilot, payloads)
    raw = data_root / "Raw" / "Task01_BrainTumour"
    for item in plan:
        if "relative_path" in item:
            path = raw.joinpath(*item["relative_path"].split("/"))
            if local_digest(path) != (item["bytes"], item["sha256"]):
                raise IntegrityError("Selected local source hash mismatch; no publication started.")
    if evidence.exists():
        raise FileExistsError("Publication evidence already exists; no implicit restart.")
    blob, lake = clients(ACCOUNT, "otekin@tbconsulting.ca")
    assert_empty_targets(blob)
    for container in TARGETS:
        acl = lake.get_file_system_client(container).get_directory_client("/").get_access_control()["acl"]
        if set(acl.split(",")) != {
            "user::rwx", "group::---", "other::---",
            "default:user::rwx", "default:group::---", "default:other::---",
        }:
            raise IntegrityError("Destination root/default ACL changed; stop for review.")
    evidence.mkdir(parents=True, exist_ok=False)
    entries = []
    with (evidence / "publication_events.jsonl").open("x", encoding="utf-8") as journal:
        for index, item in enumerate(plan, start=1):
            client = blob.get_blob_client(item["container"], item["blob"])
            stream = (raw.joinpath(*item["relative_path"].split("/")).open("rb")
                      if "relative_path" in item else io.BytesIO(item["data"]))
            with stream:
                response = client.upload_blob(stream, length=item["bytes"], overwrite=False,
                                              max_concurrency=1)
            measured = hash_chunks(client.download_blob(
                etag=response["etag"], match_condition=MatchConditions.IfNotModified,
                max_concurrency=1,
            ).chunks())
            if measured != (item["bytes"], item["sha256"]):
                raise IntegrityError("Published checksum mismatch; stop without rewriting.")
            entry = {key: item[key] for key in ("container", "blob", "kind", "bytes", "sha256")}
            entry["etag"] = response["etag"]
            entries.append(entry)
            journal.write(json.dumps(entry) + "\n")
            journal.flush()
            print(f"Published and streamed-verified {index}/{len(plan)} objects", flush=True)
    for container, prefix in TARGETS.items():
        paths = {p.name: p for p in lake.get_file_system_client(container).get_paths(path=prefix)
                 if not p.is_directory}
        expected = {row["blob"]: row for row in entries if row["container"] == container}
        if set(paths) != set(expected):
            raise IntegrityError("Published file set differs from the frozen plan.")
        for name, item in expected.items():
            if (paths[name].content_length != item["bytes"]
                    or not same_etag(paths[name].etag, item["etag"])):
                raise IntegrityError("Published object changed after streamed verification.")
    report = {
        "status": "verified", "verified_utc": datetime.now(timezone.utc).isoformat(),
        "freeze_record_sha256": expected_sha,
        "counts": dict(Counter(item["container"] for item in entries)),
        "verified_files": len(entries), "verified_bytes": sum(item["bytes"] for item in entries),
        "overwrites": 0, "automatic_retries": 0, "raw_modified": False,
        "files": entries,
    }
    with (evidence / "publication_verification.json").open("xb") as stream:
        stream.write(json_bytes(report))
    print(json.dumps({key: value for key, value in report.items() if key != "files"}, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("freeze", "publish", "verify-local"))
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--freeze-sha256")
    parser.add_argument("--evidence", type=Path)
    args = parser.parse_args()
    if args.action == "freeze":
        cases, inputs = read_cases(args.data_root, args.inventory)
        record, pilot = make_split(cases)
        digest = freeze(args.split_dir, record, pilot, inputs)
        load_frozen(args.split_dir, digest)
        print(json.dumps({
            "freeze_record_sha256": digest,
            "split_manifest_sha256": sha(json_bytes(record)),
            "pilot_manifest_sha256": sha(json_bytes(pilot)),
            "stratum_counts": record["stratum_counts"],
        }, indent=2))
    elif args.action == "verify-local":
        load_frozen(args.split_dir, args.freeze_sha256)
        print("Frozen split reproduced; all manifest hashes verified.")
    else:
        if not args.freeze_sha256 or not args.evidence:
            parser.error("Publishing requires --freeze-sha256 and --evidence.")
        publish(args.data_root, args.split_dir, args.inventory, args.freeze_sha256, args.evidence)


if __name__ == "__main__":
    main()
