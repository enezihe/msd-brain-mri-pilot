import argparse
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from probe_watch import ArmClient, TERMINAL, WatchPolicy, utcnow, write_json
from smoke_train import CheckpointStore, run_settings


def training_start(events, attempt):
    rows = [row for row in events if row["event"] == "training_start" and row["attempt_number"] == attempt]
    starts = [row for row in events if row["event"] == "started" and row["attempt_number"] == attempt]
    if len(rows) > 1 or len(starts) > 1:
        raise ValueError("An unexpected process restart would invalidate the two-attempt recovery test.")
    if not rows:
        return None
    row = rows[0]
    if (attempt == 1 and row["resume_from_epoch"] != 0
            or attempt == 2 and not 1 <= row["resume_from_epoch"] < 10):
        raise ValueError("Training did not start at the expected fresh/resumed epoch.")
    observed = datetime.fromisoformat(row["observed_utc"])
    if observed.tzinfo is None:
        raise ValueError("Training-start timestamp is not timezone-aware.")
    return observed


def recovery_action(policy, now, status, current, target, attempt, events):
    if type(attempt) is not int or attempt not in (1, 2):
        raise ValueError("Only the two approved recovery jobs may be monitored.")
    action = policy.observe(now, status, current, target)
    if action != "wait":
        return action
    started = training_start(events, attempt)
    if started is not None and not policy.submitted_at <= started <= now:
        raise ValueError("Training-start timestamp is outside this job's observed lifetime.")
    if attempt == 1 and started is not None and now >= started + timedelta(seconds=1200):
        return "cancel_recovery"
    return "wait"


def monitor(evidence, attempt):
    from azure.core.exceptions import AzureError
    from azure.identity import AzureCliCredential
    from azure.storage.blob import BlobServiceClient

    settings = run_settings(attempt)
    prefix = f"recovery_{attempt:03}"
    receipt = json.loads((evidence / (prefix + "_submission_confirmation.json")).read_text())
    account = json.loads((evidence / (prefix + "_account.json")).read_text())
    if (receipt["name"] != settings["job_name"] or receipt["timeout_seconds"] != 7200
            or receipt["compute"] != "azureml:gpu-spot"
            or account["name"] != "2025-Project" or account["user"]["name"] != "otekin@tbconsulting.ca"):
        raise ValueError("Receipt/account does not identify this approved recovery attempt.")
    policy = WatchPolicy(datetime.fromisoformat(receipt["accepted_utc"].replace("Z", "+00:00")),
                         execution_seconds=7200)
    api = ArmClient(account["id"], job=settings["job_name"])
    credential = AzureCliCredential(subscription=account["id"], process_timeout=60)
    service = BlobServiceClient(
        "https://stmsdbrainpilotcc01.blob.core.windows.net", credential=credential,
        retry_total=0, retry_connect=0, retry_read=0, retry_status=0,
        connection_timeout=15, read_timeout=30,
    )
    store = CheckpointStore(service.get_container_client("outputs"), run_id=settings["run_id"],
                            attempt_number=attempt, contract=settings["contract"])
    log_path = evidence / (prefix + "_polls.jsonl")
    cancel_requested, cancel_reason, started = False, None, None
    with log_path.open("x", encoding="utf-8", buffering=1) as log:
        def record(event, **fields):
            line = json.dumps({"observed_utc": utcnow().isoformat(), "event": event, **fields})
            log.write(line + "\n")
            log.flush()
            print(line, flush=True)

        try:
            while True:
                job = api.job()
                compute = api.compute("gpu-spot")
                now, status = utcnow(), job["properties"]["status"]
                events = store.read_events() if started or status in {"Running", "Finalizing"} else []
                if started and not events:
                    raise RuntimeError("Training-start evidence disappeared from the recovery ledger.")
                if events:
                    started = training_start(events, attempt)
                action = recovery_action(policy, now, status, compute["currentNodeCount"],
                                         compute["targetNodeCount"], attempt, events)
                record("poll", job_status=status, current_nodes=compute["currentNodeCount"],
                       target_nodes=compute["targetNodeCount"], compute_errors=compute.get("errors"),
                       allocation_state=compute["allocationState"], decision=action,
                       training_started_utc=started.isoformat() if started else None,
                       elapsed_training_seconds=(now - started).total_seconds() if started else None,
                       job_error=job["properties"].get("error"),
                       status_message=job["properties"].get("statusMessage"))
                if action == "terminal":
                    break
                if action.startswith("cancel_"):
                    if action == "cancel_recovery":
                        manifests = store.manifests(settings["contract"])
                        write_json(evidence / (prefix + "_manifests_at_cancel.json"),
                                   [row for _, row in manifests])
                    record("cancel_issued", reason=action)
                    response = api.cancel()
                    cancel_requested, cancel_reason = True, action
                    record("cancel_requested", reason=action, receipt=response)
                    deadline = utcnow() + timedelta(minutes=10)
                    while True:
                        job = api.job()
                        status = job["properties"]["status"]
                        record("cancel_status", job_status=status)
                        if status in TERMINAL:
                            break
                        if utcnow() >= deadline:
                            raise RuntimeError("Recovery cancellation not terminal within ten minutes.")
                        time.sleep(15)
                    break
                deadline = now + timedelta(seconds=60 if status == "Running" and started is None else 600)
                if attempt == 1 and started:
                    deadline = min(deadline, started + timedelta(seconds=1200))
                if policy.zero_target_since:
                    deadline = min(deadline, policy.zero_target_since + timedelta(minutes=30))
                if policy.first_running_since:
                    deadline = min(deadline, policy.first_running_since + timedelta(seconds=7200))
                if status not in {"Running", "Finalizing"}:
                    deadline = min(deadline, policy.submitted_at + timedelta(hours=12))
                time.sleep(max(0, (deadline - utcnow()).total_seconds()))
            write_json(evidence / (prefix + "_terminal_arm.json"), job)
            deadline = utcnow() + timedelta(minutes=15)
            while True:
                counts = {name: {key: value for key, value in api.compute(name).items()
                                 if key in {"currentNodeCount", "targetNodeCount", "allocationState"}}
                          for name in ("cpu-dev", "gpu-spot")}
                record("post_job_nodes", computes=counts)
                if all(row["currentNodeCount"] == row["targetNodeCount"] == 0 for row in counts.values()):
                    break
                if utcnow() >= deadline:
                    raise RuntimeError("Recovery clusters did not return to zero within fifteen minutes.")
                time.sleep(30)
            manifests = store.manifests(settings["contract"])
            latest = max((row for _, row in manifests), key=lambda row: (row["epoch"], row["final"]),
                         default=None)
            controlled = attempt == 1 and status == "Canceled" and cancel_reason == "cancel_recovery"
            eligible = controlled and latest is not None and 1 <= latest["epoch"] < 10
            outcome = {
                "observed_utc": utcnow().isoformat(), "job": settings["job_name"], "attempt": attempt,
                "terminal_status": status, "cancel_requested": cancel_requested, "cancel_reason": cancel_reason,
                "training_started_utc": started.isoformat() if started else None,
                "both_clusters_zero": True, "compute_readbacks": counts,
                "latest_complete_manifest": latest, "controlled_cancel_verified": controlled,
                "eligible_for_single_resume": eligible, "additional_job_authorized": False,
            }
            write_json(evidence / (prefix + "_monitor_outcome.json"), outcome)
            record("monitor_finished", **outcome)
            return 0 if eligible or (attempt == 2 and status == "Completed") else 2
        except (OSError, ValueError, KeyError, RuntimeError, AzureError) as error:
            record("monitor_error", error_type=type(error).__name__, message=str(error))
            if not cancel_requested:
                try:
                    if api.job()["properties"]["status"] not in TERMINAL:
                        record("fail_closed_cancel_requested", receipt=api.cancel())
                except (OSError, ValueError, KeyError, RuntimeError, AzureError) as cancel_error:
                    record("fail_closed_cancel_failed", message=str(cancel_error))
            raise
        finally:
            service.close()
            credential.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence-dir", type=Path, required=True)
    parser.add_argument("--attempt", type=int, choices=(1, 2), required=True)
    args = parser.parse_args()
    return monitor(args.evidence_dir, args.attempt)


if __name__ == "__main__":
    raise SystemExit(main())
