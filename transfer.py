import argparse
import hashlib
import json
import shutil
import subprocess
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath


ARCHIVE_SHA256 = "d423911308d2ae5396d9c6bf4fad2b68cfde2dd09044269da9c0d639c22753c4"
PREFIX = "task01/source-d4239113"
CHUNK = 4 * 1024 * 1024
EXPECTED_COUNTS = {"imagesTr": 484, "labelsTr": 484, "imagesTs": 266}
AUDIT_FILES = (
    "dataset_summary.json", "Dataset_Analysis_2026-11-22.md",
    "image_inventory.csv", "channel_statistics.csv",
    "label_region_statistics.csv", "quality_flags.csv", "mri_label_preview.png",
)


class IntegrityError(RuntimeError):
    pass


@dataclass(frozen=True)
class Item:
    local: Path
    blob: str
    size: int
    sha256: str
    download_sha256: str | None
    kind: str

    def record(self):
        return {
            "blob": self.blob, "bytes": self.size, "sha256": self.sha256,
            "download_manifest_sha256": self.download_sha256, "kind": self.kind,
        }


def hash_chunks(chunks):
    digest = hashlib.sha256()
    size = 0
    for chunk in chunks:
        digest.update(chunk)
        size += len(chunk)
    return size, digest.hexdigest()


def local_digest(path):
    with path.open("rb") as stream:
        return hash_chunks(iter(lambda: stream.read(CHUNK), b""))


def verify_local(item):
    size, digest = local_digest(item.local)
    if size != item.size:
        raise IntegrityError(f"Local size mismatch: {item.blob}")
    if digest != item.sha256 or (
        item.download_sha256 is not None and digest != item.download_sha256
    ):
        raise IntegrityError(f"Local checksum mismatch: {item.blob}")
    return digest


def verify_stream(item, chunks):
    size, digest = hash_chunks(chunks)
    if size != item.size:
        raise IntegrityError(f"Remote size mismatch: {item.blob}")
    if digest != item.sha256 or (
        item.download_sha256 is not None and digest != item.download_sha256
    ):
        raise IntegrityError(f"Remote checksum mismatch: {item.blob}")
    return digest


def build_inventory(root, expected_counts=EXPECTED_COUNTS):
    root = root.resolve()
    provenance = json.loads((root / "download_provenance.json").read_text(encoding="utf-8"))
    if provenance.get("archive_sha256_measured") != ARCHIVE_SHA256:
        raise IntegrityError("Source archive checksum does not match approved provenance.")
    records = {}
    for line in (root / "download_files.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        path = PurePosixPath(row["path"])
        if (
            path.is_absolute() or ".." in path.parts or "\\" in row["path"]
            or not path.parts or path.parts[0] != "Task01_BrainTumour"
            or ":" in row["path"]
        ):
            raise IntegrityError("Invalid source manifest path.")
        if row["path"] in records:
            raise IntegrityError("Duplicate source manifest path.")
        records[row["path"]] = row
    raw = root / "Raw" / "Task01_BrainTumour"
    real_files = [
        path for path in raw.rglob("*") if path.is_file()
        and not any(part.startswith("._") for part in path.relative_to(raw).parts)
    ]
    expected_paths = {
        path for path in records
        if not any(part.startswith("._") for part in PurePosixPath(path).parts)
    }
    actual_paths = {"Task01_BrainTumour/" + path.relative_to(raw).as_posix() for path in real_files}
    if actual_paths != expected_paths:
        raise IntegrityError("Raw inventory differs from the download manifest.")
    counts = {
        folder: sum(path.relative_to(raw).parts[0] == folder for path in real_files)
        for folder in expected_counts
    }
    if counts != expected_counts or len(real_files) != sum(expected_counts.values()) + 1:
        raise IntegrityError("Release inventory counts do not match the admitted dataset.")
    items = []
    for path in sorted(real_files):
        if not path.resolve().is_relative_to(root):
            raise IntegrityError("Source file path escapes the approved data root.")
        key = "Task01_BrainTumour/" + path.relative_to(raw).as_posix()
        row = records[key]
        item = Item(path, PREFIX + "/" + key, int(row["bytes"]), row["sha256"], row["sha256"], "release")
        verify_local(item)
        items.append(item)
    support = [
        (root / name, "provenance/" + name)
        for name in ("download_provenance.json", "download_files.jsonl")
    ] + [(root / "Analysis" / name, "analysis/" + name) for name in AUDIT_FILES]
    for path, name in support:
        if not path.resolve().is_relative_to(root):
            raise IntegrityError("Supporting file path escapes the data root.")
        size, digest = local_digest(path)
        items.append(Item(path, PREFIX + "/" + name, size, digest, None, "support"))
    return items


def cli_json(arguments):
    az = shutil.which("az")
    if az is None:
        raise RuntimeError("Azure CLI is unavailable.")
    result = subprocess.run(
        [az, *arguments, "--output", "json", "--only-show-errors"],
        capture_output=True, text=True, check=True,
    )
    return json.loads(result.stdout)


def clients(account, owner):
    from azure.identity import AzureCliCredential
    from azure.storage.blob import BlobServiceClient
    from azure.storage.filedatalake import DataLakeServiceClient

    identity = cli_json(["account", "show"])
    if identity["user"]["name"].casefold() != owner.casefold() or identity["name"] != "2025-Project":
        raise RuntimeError("Active Azure scope differs from approved owner/subscription.")
    credential = AzureCliCredential(
        subscription=identity["id"], process_timeout=60
    )
    options = {"credential": credential, "retry_total": 0}
    blob = BlobServiceClient(
        f"https://{account}.blob.core.windows.net", **options,
        max_block_size=CHUNK, max_single_put_size=CHUNK,
        max_single_get_size=CHUNK, max_chunk_get_size=CHUNK,
    )
    lake = DataLakeServiceClient(f"https://{account}.dfs.core.windows.net", **options)
    return blob, lake


def initialize_containers(account, owner, complete_empty=False):
    from azure.core.exceptions import HttpResponseError

    blob, lake = clients(account, owner)
    principal = cli_json(["ad", "signed-in-user", "show"])["id"]
    for attempt in range(20):
        try:
            existing = list(blob.list_containers())
            break
        except HttpResponseError as error:
            if error.status_code != 403 or attempt == 19:
                raise
            print("Waiting for approved steward role propagation.", flush=True)
            time.sleep(15)
    if existing and not complete_empty:
        raise IntegrityError("New account already contains filesystems; no automatic changes allowed.")
    names = ("raw", "dev", "sealed", "outputs")
    existing_names = {item.name for item in existing}
    if existing_names - set(names):
        raise IntegrityError("Unexpected filesystem names in the project account.")
    for name in existing_names:
        if list(lake.get_file_system_client(name).get_paths(recursive=True)):
            raise IntegrityError("Existing filesystem is not empty; no automatic completion.")
    acl = "user::rwx,group::---,other::---,default:user::rwx,default:group::---,default:other::---"
    for name in names:
        fs = lake.get_file_system_client(name) if name in existing_names else lake.create_file_system(name)
        directory = fs.get_directory_client("/")
        properties = directory.get_access_control()
        if properties["owner"].casefold() != principal.casefold():
            raise IntegrityError("New filesystem is not owned by the authenticated steward.")
        directory.set_access_control(acl=acl)
        verified = directory.get_access_control()
        if set(verified["acl"].split(",")) != set(acl.split(",")):
            raise IntegrityError("Filesystem owner-only ACL verification failed.")
        print(f"Created and verified owner-only filesystem: {name}", flush=True)


def load_plan(root, record_dir):
    plan = json.loads((record_dir / "inventory.json").read_text(encoding="utf-8"))
    fresh = build_inventory(root)
    if [item.record() for item in fresh] != plan["files"]:
        raise IntegrityError("Source inventory changed since preflight.")
    return fresh, plan


def list_files(lake, prefix):
    return {
        item.name: item for item in lake.get_file_system_client("raw").get_paths(
            path=prefix, recursive=True
        ) if not item.is_directory
    }


def validate_remote_inventory(items, actual):
    expected = {item.blob: item for item in items}
    if set(actual) != set(expected):
        raise IntegrityError("Remote inventory mismatch; no automatic correction.")
    for item in items:
        entry = actual[item.blob]
        if entry.content_length != item.size:
            raise IntegrityError(f"Remote listed size mismatch: {item.blob}")
        if not entry.permissions or entry.permissions[3:] != "------":
            raise IntegrityError(f"Remote ACL exposes group/other access: {item.blob}")
    return expected


def same_etag(left, right):
    return isinstance(left, str) and isinstance(right, str) and left.strip('"') == right.strip('"')


def upload(root, account, owner, record_dir):
    items, plan = load_plan(root, record_dir)
    blob, lake = clients(account, owner)
    if list(lake.get_file_system_client("raw").get_paths(recursive=True)):
        raise IntegrityError("Raw filesystem is not empty; no automatic re-upload or overwrite.")
    journal = record_dir / "upload_events.jsonl"
    for index, item in enumerate(items, 1):
        verify_local(item)
        client = blob.get_blob_client("raw", item.blob)
        with item.local.open("rb") as stream:
            receipt = client.upload_blob(
                stream, length=item.size, overwrite=False,
                max_concurrency=1, validate_content=True,
            )
        event = {
            "transfer_id": plan["transfer_id"], "blob": item.blob,
            "bytes": item.size, "etag": receipt["etag"],
            "utc": datetime.now(timezone.utc).isoformat(),
        }
        with journal.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event) + "\n")
        if index % 25 == 0 or index == len(items):
            print(f"Uploaded {index}/{len(items)} files.", flush=True)
    print("Upload finished; full remote verification is still required.", flush=True)


def verify_remote(root, account, owner, record_dir):
    from azure.core import MatchConditions

    items, plan = load_plan(root, record_dir)
    blob, lake = clients(account, owner)
    actual = list_files(lake, PREFIX)
    expected = validate_remote_inventory(items, actual)
    for name in ("dev", "sealed", "outputs"):
        if list(lake.get_file_system_client(name).get_paths(recursive=True)):
            raise IntegrityError("A non-raw filesystem unexpectedly contains data.")
    verified_files = []
    for index, item in enumerate(items, 1):
        verify_local(item)
        client = blob.get_blob_client("raw", item.blob)
        properties = client.get_blob_properties()
        if properties.size != item.size:
            raise IntegrityError(f"Remote property size mismatch: {item.blob}")
        downloader = client.download_blob(
            etag=properties.etag, match_condition=MatchConditions.IfNotModified,
            max_concurrency=1,
        )
        digest = verify_stream(item, downloader.chunks())
        verified_files.append({**item.record(), "remote_sha256": digest, "etag": properties.etag})
        if index % 25 == 0 or index == len(items):
            print(f"SHA-256 verified {index}/{len(items)} files.", flush=True)
    final_snapshot = list_files(lake, PREFIX)
    validate_remote_inventory(items, final_snapshot)
    if any(not same_etag(final_snapshot[row["blob"]].etag, row["etag"]) for row in verified_files):
        raise IntegrityError("Remote file version changed during verification.")
    record = {
        "transfer_id": plan["transfer_id"], "verified_utc": datetime.now(timezone.utc).isoformat(),
        "account": account, "container": "raw", "prefix": PREFIX,
        "archive_sha256": ARCHIVE_SHA256, "verification": "passed",
        "release_files_verified_against_local_and_download_manifest": sum(item.kind == "release" for item in items),
        "support_files_verified_against_local_transfer_inventory": sum(item.kind == "support" for item in items),
        "total_files_verified": len(items), "total_bytes_verified": sum(item.size for item in items),
        "local_originals_retained": True, "automatic_reupload": False,
        "files": verified_files,
    }
    payload = (json.dumps(record, indent=2) + "\n").encode("utf-8")
    record_file = record_dir / "upload_record.json"
    record_file.write_bytes(payload)
    client = blob.get_blob_client("raw", PREFIX + "/provenance/upload_record.json")
    receipt = client.upload_blob(payload, overwrite=False, max_concurrency=1)
    record_item = Item(record_file, client.blob_name, len(payload), hashlib.sha256(payload).hexdigest(), None, "record")
    remote_digest = verify_stream(
        record_item,
        client.download_blob(
            etag=receipt["etag"], match_condition=MatchConditions.IfNotModified, max_concurrency=1
        ).chunks(),
    )
    summary = {
        "status": "verified", "account": account, "container": "raw", "prefix": PREFIX,
        "release_files": sum(item.kind == "release" for item in items),
        "support_files": sum(item.kind == "support" for item in items),
        "verified_data_bytes": sum(item.size for item in items),
        "verification_record_sha256": remote_digest, "total_stored_files_including_record": len(items) + 1,
        "local_originals_retained": True, "dev_sealed_outputs_empty": True,
        "verified_utc": record["verified_utc"],
    }
    final_files = list_files(lake, PREFIX)
    if set(final_files) != set(expected) | {record_item.blob}:
        raise IntegrityError("Final remote inventory mismatch.")
    validate_remote_inventory(items + [record_item], final_files)
    if any(not same_etag(final_files[row["blob"]].etag, row["etag"]) for row in verified_files):
        raise IntegrityError("A verified remote file changed before completion.")
    if not same_etag(final_files[record_item.blob].etag, receipt["etag"]):
        raise IntegrityError("Verification record changed before completion.")
    (record_dir / "verification_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("preflight", "init-containers", "upload", "verify"))
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--record-dir", type=Path)
    parser.add_argument("--account")
    parser.add_argument("--owner")
    parser.add_argument("--complete-empty-containers", action="store_true")
    args = parser.parse_args()
    if args.action == "init-containers":
        if not args.account or not args.owner:
            parser.error("--account and --owner are required")
        initialize_containers(args.account, args.owner, complete_empty=args.complete_empty_containers)
        return
    if args.data_root is None or args.record_dir is None:
        parser.error("--data-root and --record-dir are required")
    args.record_dir.mkdir(parents=True, exist_ok=True)
    if args.action == "preflight":
        target = args.record_dir / "inventory.json"
        if target.exists():
            raise IntegrityError("A preflight record already exists; no automatic replacement.")
        items = build_inventory(args.data_root)
        plan = {
            "transfer_id": str(uuid.uuid4()), "created_utc": datetime.now(timezone.utc).isoformat(),
            "files": [item.record() for item in items],
            "release_files": sum(item.kind == "release" for item in items),
            "support_files": sum(item.kind == "support" for item in items),
            "bytes": sum(item.size for item in items),
        }
        target.write_text(json.dumps(plan, indent=2), encoding="utf-8")
        print(json.dumps({key: value for key, value in plan.items() if key != "files"}, indent=2))
    else:
        if not args.account or not args.owner:
            parser.error("--account and --owner are required")
        if args.action == "upload":
            upload(args.data_root, args.account, args.owner, args.record_dir)
        else:
            verify_remote(args.data_root, args.account, args.owner, args.record_dir)


if __name__ == "__main__":
    main()
