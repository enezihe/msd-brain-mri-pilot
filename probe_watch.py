import argparse
import json
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from uuid import UUID


TERMINAL = {"Completed", "Canceled", "Failed"}
ACTIVE = {
    "NotStarted", "Starting", "Provisioning", "Preparing", "Queued",
    "Running", "Finalizing", "CancelRequested", "NotResponding", "Paused",
}
JOB = "msd-pilot-gpu-probe-002"
WORKSPACE = "mlw-msdbrain-pilot-cc-01"
GROUP = "rg-msd-brain-pilot"
API_VERSION = "2024-04-01"

def smoke_scope(attempt):
    if type(attempt) is not int or attempt not in (1, 2):
        raise ValueError("Only smoke attempts 001 and 002 have explicit approval.")
    return f"smoke_{attempt:03}", f"msd-pilot-smoke-{attempt:03}"


@dataclass
class WatchPolicy:
    submitted_at: datetime
    zero_target_since: datetime | None = None
    first_running_since: datetime | None = None
    execution_seconds: int = 3600
    queue_window_seconds: int = 43200

    def __post_init__(self):
        if type(self.execution_seconds) is not int or self.execution_seconds not in (3600, 7200):
            raise ValueError("Only the approved probe or smoke execution limits are supported.")
        if type(self.queue_window_seconds) is not int or self.queue_window_seconds not in (3600, 43200):
            raise ValueError("Only bounded one-hour CPU or twelve-hour GPU queues are supported.")

    def observe(self, now, status, current, target):
        if (now.tzinfo is None or self.submitted_at.tzinfo is None
                or now < self.submitted_at
                or type(current) is not int or type(target) is not int
                or current not in (0, 1) or target not in (0, 1)):
            raise ValueError("Invalid timestamp or node count for the approved 0-1 cluster.")
        if status in TERMINAL:
            return "terminal"
        if status not in ACTIVE:
            raise ValueError(f"Unknown job status: {status}")
        if status == "Running" and self.first_running_since is None:
            self.first_running_since = now
        if (self.first_running_since is not None
                and now >= self.first_running_since + timedelta(seconds=self.execution_seconds)):
            return "cancel_run_timeout"
        if status in {"Running", "Finalizing"}:
            self.zero_target_since = None
            return "wait"
        if now >= self.submitted_at + timedelta(seconds=self.queue_window_seconds):
            return "cancel_queue_timeout"
        if target == 0:
            if self.zero_target_since is None:
                self.zero_target_since = now
            if now - self.zero_target_since >= timedelta(minutes=30):
                return "cancel_scheduling"
        else:
            self.zero_target_since = None
        return "wait"


class ArmClient:
    def __init__(self, subscription, job=JOB):
        from azure.core.exceptions import AzureError
        from azure.identity import AzureCliCredential

        if job not in {JOB, "msd-pilot-smoke-001", "msd-pilot-smoke-002",
                       "msd-pilot-recovery-001", "msd-pilot-recovery-002",
                       "msd-pilot-predict-001", "msd-pilot-dice-001", "msd-pilot-replay-001"}:
            raise ValueError("Job is outside the explicitly approved monitor scope.")
        self.job_name = job
        self.credential = AzureCliCredential(subscription=subscription, process_timeout=60)
        self.azure_error = AzureError
        self.token = None
        self.base = (
            f"https://management.azure.com/subscriptions/{UUID(subscription)}"
            f"/resourceGroups/{GROUP}/providers/Microsoft.MachineLearningServices"
            f"/workspaces/{WORKSPACE}"
        )

    def request(self, relative, method="GET", *, api_version=API_VERSION):
        if self.token is None or self.token.expires_on <= time.time() + 300:
            try:
                self.token = self.credential.get_token("https://management.azure.com/.default")
            except self.azure_error as error:
                raise RuntimeError(f"ARM authentication failed: {error}") from error
        request = Request(
            self.base + relative + "?api-version=" + api_version,
            data=b"" if method == "POST" else None, method=method,
            headers={"Authorization": "Bearer " + self.token.token},
        )
        try:
            with urlopen(request, timeout=60) as response:
                body = response.read()
                if body:
                    return json.loads(body)
                if method == "POST":
                    return {"http_status": response.status}
                raise RuntimeError("ARM GET returned an empty body.")
        except HTTPError as error:
            detail = error.read(8192).decode("utf-8", errors="replace")
            raise RuntimeError(f"ARM {method} failed HTTP {error.code}: {detail}") from error
        except URLError as error:
            raise RuntimeError(f"ARM {method} failed: {error.reason}") from error

    def job(self):
        return self.request("/jobs/" + self.job_name)

    def compute(self, name):
        if name not in {"cpu-dev", "gpu-spot"}:
            raise ValueError("Compute is outside this pilot's read-only monitor scope.")
        return self.request("/computes/" + name)["properties"]["properties"]

    def cancel(self):
        # Match the ML SDK's cancellation API; the ARM read API is not supported here.
        return self.request("/jobs/" + self.job_name + "/cancel", method="POST",
                            api_version="2023-04-01-preview")


def utcnow():
    return datetime.now(timezone.utc)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def monitor(evidence, smoke=False, smoke_attempt=1):
    if not smoke and smoke_attempt != 1:
        raise ValueError("A smoke attempt requires explicit smoke monitor mode.")
    prefix, job_name = smoke_scope(smoke_attempt) if smoke else ("gpu_002", JOB)
    execution_seconds = 7200 if smoke else 3600
    submission = json.loads((evidence / (prefix + "_submission_confirmation.json")).read_text(encoding="utf-8-sig"))
    account_path = prefix + "_account.json" if smoke else "gpu_001_account.json"
    account = json.loads((evidence / account_path).read_text(encoding="utf-8-sig"))
    if (submission["name"] != job_name or submission["timeout_seconds"] != execution_seconds
            or submission["compute"] != "azureml:gpu-spot"
            or account["name"] != "2025-Project" or account["user"]["name"] != "otekin@tbconsulting.ca"):
        raise ValueError("Submission/account is not the single approved retry.")
    policy = WatchPolicy(datetime.fromisoformat(submission["accepted_utc"].replace("Z", "+00:00")),
                         execution_seconds=execution_seconds)
    api = ArmClient(account["id"], job=job_name)
    log_path = evidence / (prefix + "_polls.jsonl")
    if log_path.exists():
        raise FileExistsError("Monitor log exists; do not overwrite or reset the scheduling timer.")
    with log_path.open("x", encoding="utf-8", buffering=1) as log:
        def record(event, **fields):
            row = {"observed_utc": utcnow().isoformat(), "event": event, **fields}
            line = json.dumps(row)
            log.write(line + "\n")
            log.flush()
            print(line, flush=True)

        cancel_requested = False
        try:
            next_poll = utcnow()
            while True:
                time.sleep(max(0, (next_poll - utcnow()).total_seconds()))
                observed = utcnow()
                job = api.job()
                compute = api.compute("gpu-spot")
                status = job["properties"]["status"]
                current, target = compute["currentNodeCount"], compute["targetNodeCount"]
                action = policy.observe(observed, status, current, target)
                record(
                    "poll", job_status=status, current_nodes=current, target_nodes=target,
                    allocation_state=compute["allocationState"], compute_errors=compute.get("errors"),
                    status_message=job["properties"].get("statusMessage"),
                    status_details=job["properties"].get("statusDetails"),
                    job_error=job["properties"].get("error"),
                    zero_target_since_utc=policy.zero_target_since.isoformat() if policy.zero_target_since else None,
                    first_running_since_utc=policy.first_running_since.isoformat() if policy.first_running_since else None,
                    decision=action,
                )
                if action == "terminal":
                    break
                if action.startswith("cancel_"):
                    receipt = api.cancel()
                    cancel_requested = True
                    record("cancel_requested", reason=action, receipt=receipt)
                    cancel_deadline = utcnow() + timedelta(minutes=5)
                    while True:
                        job = api.job()
                        status = job["properties"]["status"]
                        record("cancel_status", job_status=status)
                        if status in TERMINAL:
                            break
                        if utcnow() >= cancel_deadline:
                            raise RuntimeError("Cancellation not terminal after five minutes; inspect this job.")
                        time.sleep(15)
                    break
                next_poll += timedelta(minutes=10)
                if policy.zero_target_since is not None:
                    next_poll = min(next_poll, policy.zero_target_since + timedelta(minutes=30))
                if status not in {"Running", "Finalizing"}:
                    next_poll = min(next_poll, policy.submitted_at + timedelta(hours=12))
                if policy.first_running_since is not None:
                    next_poll = min(next_poll, policy.first_running_since + timedelta(seconds=execution_seconds))
            write_json(evidence / (prefix + "_terminal_arm.json"), job)
            zero_deadline = utcnow() + timedelta(minutes=15)
            while True:
                counts = {
                    name: {key: value[key] for key in ("currentNodeCount", "targetNodeCount", "allocationState")}
                    for name in ("cpu-dev", "gpu-spot")
                    for value in (api.compute(name),)
                }
                record("post_job_nodes", computes=counts)
                if all(row["currentNodeCount"] == row["targetNodeCount"] == 0 for row in counts.values()):
                    break
                if utcnow() >= zero_deadline:
                    raise RuntimeError("Clusters have not returned to zero after fifteen minutes.")
                time.sleep(30)
            outcome = {
                "observed_utc": utcnow().isoformat(), "job": job_name, "terminal_status": status,
                "cancel_requested": cancel_requested, "both_clusters_zero": True,
                "compute_readbacks": counts, "probe_success_requires_report_verification": status == "Completed",
                "training_authorized": smoke, "additional_job_authorized": False,
            }
            write_json(evidence / (prefix + "_monitor_outcome.json"), outcome)
            record("monitor_finished", **outcome)
            return 0 if status == "Completed" else 2
        except (OSError, ValueError, KeyError, RuntimeError) as error:
            record("monitor_error", error_type=type(error).__name__, message=str(error))
            if not cancel_requested:
                try:
                    job = api.job()
                    if job["properties"]["status"] not in TERMINAL:
                        receipt = api.cancel()
                        record("fail_closed_cancel_requested", receipt=receipt)
                except (OSError, ValueError, KeyError, RuntimeError) as cancel_error:
                    record("fail_closed_cancel_failed", message=str(cancel_error))
            raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence-dir", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-attempt", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    return monitor(args.evidence_dir, smoke=args.smoke, smoke_attempt=args.smoke_attempt)


if __name__ == "__main__":
    raise SystemExit(main())
