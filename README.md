# MSD Brain MRI Pilot: Deployment Tracking

Private, research-only infrastructure and transfer tracking. MRI data, expert masks,
audit CSVs, credentials, subscription/tenant/principal IDs and local transfer inventories
must not be committed here.

## Isolated prediction gate

The user approved exactly `msd-pilot-predict-001`, the separate CPU
`msd-pilot-dice-001`, and one `msd-pilot-replay-001`. Each has a one-hour
run timeout. GPU queues are bounded at twelve hours, with the existing
continuous thirty-minute zero-target scheduling guard; the CPU queue is
conservatively bounded at one hour. No retry, training or image rebuild
is authorized.

`prediction.py` pins the **smoke** final checkpoint, plans, dataset and
fold-0 split. Prediction receives four individual validation image files
and a synthetic three-channel fixture, never reference masks or prepared
NPZ/folder inputs. Test-time mirroring is **off**, Gaussian weighting and
tile step 0.5 are fixed, and network inference runs on T4 with CPU logits
accumulation. Each case has a fresh worker/model and two full predictions
for cold/warm timing. Exports are checked against the source grid and
labels 0/1/2/3 before WT/TC/ET measurements are published.

The separate CPU job alone receives the four original dev references.
Dice is informational: both-empty regions score 1, only-one-empty score 0;
ET-empty cases are reported separately. Replay uses BRATS_029, chosen
before reference evaluation, and compares voxel/file hashes and volumes.
`prediction_jobs.py` builds the individually scoped definitions and
monitors only the three named jobs. Concrete contracts/definitions and
cloud evidence remain outside Git. Synthetic unit checks run locally,
not inside the GPU jobs; those jobs do not generate reference fixtures.

Local implementation gates passed: 95 permanent tests, real nnU-Net CPU
preprocess/inference/restoration with a synthetic project-format checkpoint,
unchanged installed sources, and actual-SDK validation of all three
definitions with exactly fourteen admitted runtime/schema/test files.
Read-only cloud preflight on 2026-11-24 confirmed both clusters at zero
and reported cumulative RG spend CAD1.361499427470212, subject to billing
lag. The separately verified outcomes are recorded below.

### Verified prediction, CPU Dice and replay outcome

The three single-use jobs completed and their accepted inputs/limits were
reconciled. All used the same fourteen runtime/schema/test files; no
reference masks or prepared NPZs were inputs to either GPU job.
Four validation masks passed native-grid/label/region checks. The broken
three-channel fixture abstained with null measurements/hashes and no mask.

| Case | WT / TC / ET mL | Cold / warm seconds | Informational WT / TC / ET Dice |
|---|---|---|---|
| BRATS_029 | 90.963 / 7.848 / 3.476 | 8.617 / 1.741 | 0.280 / 0.000 / 0.000 |
| BRATS_146 | 72.752 / 22.837 / 0.011 | 8.015 / 1.723 | 0.894 / 0.675 / 0.000 |
| BRATS_334 | 152.821 / 45.123 / 22.819 | 8.068 / 1.758 | 0.913 / 0.941 / 0.843 |
| BRATS_455 | 150.629 / 33.562 / 18.286 | 7.994 / 1.709 | 0.945 / 0.769 / 0.914 |

The independent CPU job verified the four original dev reference hashes
and uploaded predicted-mask hashes before scoring. Mean Dice was
WT 0.758124 / TC 0.596183 / ET 0.439335, descriptive only.
BRATS_029 has an empty ET reference but nonempty predicted ET, so its ET
Dice is 0 under the approved empty-region rules, not 1.

One BRATS_029 replay reproduced the source/model digests, native grid,
voxel SHA-256, compressed-file SHA-256 and all three volumes exactly.
Replay cold/warm timings were 8.836 / 1.915 seconds.
Cold timing excludes interpreter startup, source hashing and channel
conversion; warm timing is a second full pass in the same worker.

Final ARM current/target counts were zero for both clusters, with
independent empty CLI node inventories, by 2026-11-25T00:35:20Z
(November 24, 19:35 EST). The budget capture at 00:34:55Z reported
cumulative RG actual CAD1.404923579959462, subject to billing lag;
per-job actual cost remains unavailable. Only JSON metadata was
downloaded to the desktop. No further jobs were submitted.
The inference/replay engineering gate passed; clinical performance and
the required viewer/overlay review are not established by these results.
The dated v5/v6 plan snapshots remain unchanged.

## Approved storage scope

- Existing resource group: `rg-msd-brain-pilot`, Canada Central.
- Project account candidate: `stmsdbrainpilotcc01`; suffix 02 only if 01 is unavailable.
- ADLS Gen2 / HNS ON, Standard LRS, Hot, HTTPS/TLS 1.2.
- Authenticated public endpoint, no anonymous access and no shared-key authorization.
- Four containers: `raw`, `dev`, `sealed`, `outputs`.
- `raw` is steward-only. Engineer/training identities receive no raw permissions.
- Original release: 1,235 MRI/descriptor files, excluding 39 AppleDouble files.
- Nine supporting provenance/audit files go into the same protected raw boundary.
- Seven-day blob/container soft delete; versioning/change feed/PITR disabled.
- `expiryDate=2027-02-14` is a review date, not automatic deletion.
- No workspace, compute, policy assignment, lifecycle tiering or local deletion in this stage.
- Future datastores use `azure_data_lake_gen2`, not the old HNS-OFF design.

The signed-in steward has an approved Storage Blob Data Contributor assignment on
this dedicated project account. Filesystems are created using the steward's Entra
identity, with owner-only access/default ACLs. Unexpected inherited data-access
assignments or ownership/ACL problems stop deployment; no roles are revoked automatically.
Privileged subscription administrators remain a documented trust boundary.

## Verification

`transfer.py` verifies release files against both local bytes and the unchanged
`download_files.jsonl`. Later audit/provenance files are absent from that original
manifest and are checked against local SHA-256 captured in a separate transfer inventory.
Remote bytes are read in bounded memory chunks, never cached as local dataset copies.

Every upload is create-only (`overwrite=False`); SDK retries are disabled.
Any inventory, size, SHA-256, source-change or ACL mismatch stops the process.
Partial transfers are retained and reported. The tool never automatically re-uploads,
overwrites, resumes or deletes a blob.

The upload record and full per-file inventory remain outside Git and in protected raw.
Only sanitized deployment/aggregate verification status is committed.

## Local commands

For the complete permanent suite, use an existing Python 3.10 interpreter
and a project-local CPU environment (no global installs):

```powershell
python -m venv .venv-smoke-cpu
.\.venv-smoke-cpu\Scripts\python.exe -m pip install -r requirements-smoke-cpu.txt
.\.venv-smoke-cpu\Scripts\python.exe -m unittest discover -s tests -v
```

`requirements.txt` remains the lighter transfer/infrastructure environment;
it cannot run the real Torch/nnU-Net CPU regression.

Use `deploy_storage.ps1` only with explicit deployment approval and owner identity.
Run `transfer.py --help` for preflight, container initialization, upload and verification.
Uploads and streamed readback incur storage operations/network charges; storage capacity
alone is not a complete project budget. No model training or clinical use is claimed.

Container initialization is fresh-only by default. After a documented pre-data
provisioning failure, `init-containers --complete-empty-containers` may be invoked
explicitly: it rejects unrelated names, existing data and non-steward ownership.
It is not an upload-resume or overwrite option.

## Approved workspace stage

Install ML extension 2.44.1 in an isolated directory, submit Canada Central quota
requests first, then create only the five named dependencies and workspace.
Only credentialless `msd_dev` and `msd_outputs` may be registered. The initial
workspace-only approval excluded compute and jobs; later pilot approvals are
recorded below. Engineer access, raw/sealed access, H100 substitution and
unrelated-resource changes remain excluded. The A100 request was refused;
the pilot remains T4-only.

`azureml/quota_status.json` contains opaque quota request IDs and actual states,
not subscription IDs or contact details. The user deferred the regional dedicated
support ticket and authorized creation after submission, without waiting for approval.
No contact details were submitted. Spot 24 and DDSv5 8 were approved; dedicated
T4 and A100 were refused. The current regional dedicated limit is 28.

The installed wheel's METADATA and official SHA-256 verify ML 2.44.1; Azure CLI
2.84.0 reports its version as `Unknown`. The installed schema supports
`system_datastores_auth_mode`; the created workspace uses identity successfully,
with shared keys disabled on both storage accounts. No authentication fallback was used.

The five dependencies and plain workspace are created with the approved tags,
tiers and network profile. Workspace data access is Reader at dev/outputs container
scopes only. No raw/sealed datastore, compute, job, private endpoint or engineer
assignment was created in that stage. Signed-in dev listing succeeded;
the user subsequently confirmed Studio browsing.

`azureml/dependencies.json` deploys dependencies in the specified order.
`workspace_setup.py` renders workspace/datastore YAML-compatible JSON outside Git.
Use the CLI's default workspace kind; passing `--kind default` with a file triggers
an installed-schema error. Omit `enablePurgeProtection` when creating the vault:
Azure rejects an explicit false, and omission was verified to leave it disabled.
Merge and verify workspace tags after creation because the installed toolkit omitted
the tags supplied in the workspace file. Do not grant workspace identity roles at
resource-group scope.

The release now has 484 training images, 484 masks, 266 challenge-test images
and dataset.json, with no AppleDouble blobs. All 1,244 data/support files passed
size and streamed SHA-256 checks. The verified upload record is in
`raw/task01/source-d4239113/provenance/upload_record.json` (1,245 stored files total).
Local originals are retained. The subsequent protected split publication is
described below; the original raw release was not modified.

## Pilot execution gates

The CAD 100 resource-group budget `msdbrain-pilot-cad100` is verified in CAD.
Its approved non-resetting window is 2026-11-01T00:00:00Z through
2026-12-22T00:00:00Z, using Quarterly grain. The user explicitly waived the
one-month lifetime restriction to cover the four-week pilot across November
and December. Actual alerts trigger at 50/75/90 percent, forecast at 100 percent.
Alerts notify only: they do not stop compute, and reported costs may lag.
Stop submitting jobs at CAD 90 actual cumulative spend.

Studio browsing of `msd_dev` was confirmed by the user on 23 November.
The approved 339/73/72 split and 16/4 pilot are frozen and hash-verified.
The split is case-level only; patient/site/longitudinal independence is unverified.

`split_pilot.py` crosses ET-empty status with global WT-volume tertiles from the
steward audit, used only for allocation. Inclusive linear quantiles determine
tertiles; equal boundary values stay in the lower tertile. Hamilton allocation
within each ET group assigns train counts, then validation from remaining counts,
with lower-tertile tie-breaking and locked-test remainders. Within each stratum,
ascending SHA-256 of ASCII `str(20261121) + case_id` determines membership.
ET-empty totals are 8/2/2. Pilot selection includes an ET-empty case and the
smallest WT case within each development partition, then fills by hash order.
The six-stratum allocation table and full case records remain steward-side.

Frozen manifests and their sidecars are under the steward's local
`Data\Splits\split-v1`, outside Git. Their SHA-256 values are:

| Artifact | SHA-256 |
|---|---|
| Freeze record | `ebbac3a67ff59c9ce1106630e4fcf012721a2f74c1dc5b6c6aac04bbf81e9add` |
| Full split | `6b977984f92dc8d159f3b4a1463f04c8bb53eaa31c383961d362a5231b009430` |
| Pilot | `4d8e79117ec79c8e25e502fc2acaf3a23da55fae87f002db4610fba2db54a5fc` |

Create-only publication copied 72 locked image/mask pairs to
`sealed/task01/release-v1/split-v1/locked-test/` and only 20 pilot pairs to
`dev/task01/release-v1/split-v1/pilot-20/`. All 194 files, including manifests
and hash sidecars, passed streamed SHA-256 verification (908,327,784 bytes).
Dev contains no locked-test membership, full audit statistics or allocation
cutpoints. Raw and sealed remain outside the workspace's datastores.
Hashes and a create-only publication policy do not enable storage-level immutability.

The free synthetic tests cover channel order, label mapping, asymmetric
source-grid geometry, absolute-affine-determinant volumes, ET-empty cases,
failure/abstention results and JSON schema validation. `mri_contract.py` reopens
converted NIfTI files and compares their voxels and affines. Result
`mask_sha256` hashes uint8 C-order voxels for compression-independent replay;
`mask_file_sha256` separately records exact compressed-file integrity.
This does not replace imaging-reviewer inspection in 3D Slicer, cloud validation
or the later Spot recovery test.

On 23 November the user approved creating only `cpu-dev` and `gpu-spot` from
`azureml\compute\`: dedicated D4ds_v5 and low-priority NC8as_T4_v3, respectively.
Both require system-assigned identity, no SSH, minimum 0 / maximum 1 node and
120-second idle scale-down. Each receives only explicitly scoped project
assignments: Storage Blob Data Reader on dev, Storage Blob Data Contributor
on outputs and AcrPull on the registry.

Both clusters are now provisioned successfully with those exact settings and
zero nodes. Each identity has exactly the three listed role assignments,
with none on raw, sealed or the project account as a whole. Azure created the
exact registry-scoped AcrPull assignment automatically; it was verified and
reused, not duplicated. No jobs or pilot environment builds were submitted
during cluster provisioning.
The environment listing exposes Azure-provided `AzureML-` entries; an inspected
entry was created by Microsoft in 2023, not built by this pilot.

Final cluster verification was recorded at 2026-11-23T14:23:39Z.
The pre-creation budget read reported CAD 0 at 14:10:42Z, subject to billing lag.
A later read failed with HTTP 401 because the account-admin cost policy disabled
budget experiences for subscription users. Actual spend was temporarily unavailable.
No sign-in changes, account-policy changes or alternative cost-API bypass were
attempted. The user subsequently restored access: budget readback succeeded,
reporting CAD 0.108966 at 2026-11-23T15:09:53Z, subject to billing lag.

## Authorized runtime and CPU preparation

The user approved one pinned Basic ACR runtime build and CPU preparation on
`cpu-dev`, with a 10,800-second job timeout. A subsequent approval allows exactly
the single GPU probe described below; **stop before smoke training**.
No date changes were authorized:
the budget still ends 2026-12-22 and expiryDate stays 2027-02-14.

`azureml\environment\Dockerfile` pins the official curated image by digest.
Its upstream display name contains PyTorch 2.2/CUDA 12.1, but the inspected
version-38 binary metadata actually uses the newer PyTorch 2.7.1/CUDA 11.8
runtime. Do not infer runtime versions from the curated display name.
An isolated Python 3.10 environment installs 142 exact, hashed packages,
including PyTorch 2.7.1+cu118, nnU-Net 2.5.1, nibabel 5.3.2, SimpleITK 2.4.0,
MLflow 2.22.0 and azureml-mlflow 1.60.0. nibabel 5.5 requires Python 3.11;
the Linux runtime therefore deliberately uses 5.3.2. The same geometry tests
run inside the CPU job before processing data. GPU compatibility remains
unmeasured until the separately approved probe.

`cpu_prepare.py` admits only the hash-locked pilot manifest and its 44 exact
source/support files. It converts and reopens the 16 training cases first,
then runs the standard nnU-Net planning/preprocessing CLI with one process.
Only after fingerprint and plans are hashed does it convert/preprocess the
four validation cases using the pinned preprocessor API. It checks those
planning hashes remain unchanged and writes the exact 16/4 `splits_final.json`.
Final dataset metadata lists all 20 preprocessed development cases, while the
planning provenance retains numTraining=16. No validation cases fit planning
or dataset-level normalization statistics. The output inventory records every
derived artifact's hash; JSON reports runtime, timing, disk and explicitly
qualified single-process RSS. There is no model training or accuracy claim.

Build from the directory containing the Dockerfile; ACR resolves `--file`
relative to the current directory, not automatically to the context:

```powershell
Set-Location .\azureml\environment
az acr build --registry crmsdbrainpilotcc01 --image msd-brain-runtime:1 `
  --file .\Dockerfile --platform linux/amd64 --timeout 3600 --no-logs .
```

Do not rebuild or overwrite an existing published version. `.amlignore`
limits the CPU job snapshot to the required code, schema and synthetic tests;
it excludes the virtual environment, Git state and all MRI data.

Whitelist exceptions must be root-anchored. Re-including a directory without
re-excluding its contents admits unrelated files; an unanchored `!tests/`
also admits dependency test directories inside `.venv`. Before a submission,
run `tests\check_aml_snapshot.py --sdk-dir <isolated-ML-extension-directory>`
with the Azure CLI's bundled Python. It uses the actual installed SDK upload
filter, requires exactly 10 approved files, and checks nested exclusions.
This explicit SDK check is separate from the local 51-test unit suite.

ACR run `cx1` succeeded at 2026-11-23T15:36:29Z. The published image digest is
`sha256:71775764eac24ae384697e6cc2fa21cbecb95b3f8b055501084ca909013b1126`.
`azureml\environment\runtime.yml` registers `msd-brain-runtime:1` using that
digest only, without a conda file or implicit build. Registration readback
passed at 15:44:29Z. The single CPU job `msd-pilot-cpu-prepare-001` was
submitted at 15:46:52Z with its 10,800-second timeout,
one CPU instance, managed identity, CUDA disabled and exact dev/output paths.
The SDK readback calls the declared `managed` identity `managed_identity`;
no identity or permission setting was changed.

That CPU job failed in synthetic preflight discovery. All 15 intended runtime
tests passed, but the original upload filter also admitted infrastructure tests
without `quota_requests`, `workspace_setup` or the transfer-only
`azure.storage.filedatalake` dependency. The `&&` guard prevented the real
MRI preparation command from running. The root-anchored snapshot fix passes
two actual-SDK regression checks locally; no runtime rebuild or dependency
addition is needed. No retry or GPU job has been submitted. Both clusters
were verified at zero nodes at 16:09:11Z. A new CPU attempt needs approval
before the already-authorized single GPU probe can proceed.

The user subsequently approved exactly one fresh CPU retry:
`msd-pilot-cpu-prepare-002`, with output `prepared/pilot-prepare-002/`,
the existing runtime and unchanged roles/10,800-second timeout. Record its
source Git commit and exact SDK-selected snapshot file list before submission.
`attempts.jsonl` records the failed job and cost evidence. The failed job's
individual cost is unavailable, not zero; reported cumulative RG spend is
explicitly distinguished from per-attempt attribution. No further CPU retry
is authorized. Before the single GPU probe, verify actual MRI round trips,
frozen 16/4 split IDs, patch/batch, uploaded output size and zero CPU nodes.

Retry 002 was accepted at 16:56:12Z from clean source commit
`1311954ed9f4d048ef8e4a055ac156b30fc820b5`; Azure's readback confirms that
commit and `azureml.git.dirty=False`. The actual SDK-selected snapshot is
10 files / 93,329 bytes, with no MRI data, credentials or audit CSVs.
The exact file list, sizes, hashes and source commit are in `attempts.jsonl`.
Both compute identities still have exactly their original three scoped roles;
the immutable runtime is reused without a rebuild.

Retry 002 completed successfully. Actual MRI round trips passed for all 20
cases; `splits_final.json` has the exact frozen 16 training / 4 validation IDs
(SHA-256 `13505b030abe7126f1b64aa25b4de6ab8dbdb65674816b91ebe00f10c1cbe6a0`).
Training-only plans select `3d_fullres`, patch 128 x 128 x 128, batch 2.
Preprocessed artifacts occupy 222,479,947 bytes; all preparation artifacts
occupy 421,920,593 bytes. Verification admitted exactly 169 uploaded files
and 9 expected zero-byte HNS directory entries with `hdi_isfolder=true`,
checked file sizes, metadata/planning hashes and stable ETags, and retained
the on-node data-hash inventory. No MRI/NPZ was downloaded locally.
CPU preparation took 301.82 seconds excluding provisioning and transfer.
Both clusters were verified at zero nodes at 17:17:24Z. All prerequisites for
the already-approved single GPU probe have passed; smoke training remains
unapproved.

A one-time-intent check is scheduled for 2026-12-15 at 09:00 Eastern (schedule 1)
for the user's conditional follow-on budget. No follow-on budget exists now.
If the pilot is incomplete, use verified cumulative actual spend to determine
the remaining CAD100 allowance. Validate Azure's first-of-month start-date
restriction and Quarterly reset behavior before attempting the requested
December22-January31 window; unsupported dates require a human decision,
not a silently shifted or resetting budget. Stop the schedule after that check.

The single GPU probe `msd-pilot-gpu-probe-001` was accepted at 17:28:17Z
from clean source commit `913c000d3f73133e2684e627584818effd91455e`.
Its ten-file, 93,329-byte snapshot is unchanged from the audited CPU retry.
Readback verifies the one-hour timeout, T4 Spot target, managed identity,
unchanged pinned runtime and exact accepted CPU input hashes. A bounded
watcher guarded the submission's one-hour wall deadline as well. The job was
still `Queued` at the safety check and was canceled before that deadline;
terminal `Canceled` was confirmed at 18:28:38Z. No probe output was produced,
so CUDA, tensor operation, VRAM, RAM, temporary disk and planned model timing
remain unverified. The underlying queue/capacity cause is unconfirmed:
post-cancel ARM compute errors and provisioning errors were null.

Both clusters were verified at zero nodes at 18:29Z. A subsequent ARM read
also showed GPU allocation `Steady`, current nodes 0 and target nodes 0.
Reported cumulative RG cost at 18:29:46Z remained CAD0.10896606876324995,
subject to billing lag; per-attempt attribution is unavailable, not zero.
No retry, alternate SKU/region, dedicated fallback or smoke training ran.
The single GPU submission allowance is consumed; another GPU job and smoke
training each require fresh approval.

## Authorized probe retry and scheduling guard

On November 23 at 14:06 Eastern, the user approved exactly one more execution
of the same one-hour probe if read-only checks revealed no blocking cause.
The prior job is `Canceled`, with no status message or error in CLI/ARM.
Studio Overview could not be visually inspected through the available tools.
The actual workspace-quota API reports T4 dedicated quota 0 but no
low-priority workspace override. Regional low-priority usage is 0 of 24
vCPUs; low-priority quota is regional across VM families. The probe requests
`azureml:gpu-spot`, one instance and `shm_size: 2g`; no blocker was found.

The authorized retry is `msd-pilot-gpu-probe-002`, with a fresh
`probes/pilot-gpu-probe-002/` output, unchanged ten-file runtime snapshot,
inputs, image and model geometry. `probe_watch.py` stays outside the AML
snapshot and logs job status, current nodes and target nodes every ten
minutes. Continuous target 0 for thirty minutes triggers scheduling
cancellation; target 1 with no allocated node may wait up to twelve hours.
The native run timeout stays 3,600 seconds, with a separate controller
backstop from the first observed Running state. The watcher cancels only
this retry, then checks both clusters return to zero. No further retry,
fallback or smoke training is authorized. The two-working-day stop remains.

Retry 002 was accepted at 19:19:59Z from clean source
`305f9b8a816f5d62540933508738d4d7f1307d03`. Its first logged observation at
19:20:23Z was Queued, current nodes 0, target nodes 0, allocation Steady,
with no status/error message. At 19:30:18Z, target became 1 while current
remained 0, exposing the genuine `OutOfCapacity` error: insufficient
low-priority capacity for `STANDARD_NC8AS_T4_V3` in this region. The watcher
correctly reset its zero-target timer and retained the approved capacity
wait. Thirteen samples recorded that error; Running was first observed at
21:40:18Z. All sixteen ten-minute job observations and post-job scale-down
checks are retained in private `gpu_002_polls.jsonl` evidence.

Retry 002 completed and its two JSON reports passed independent acceptance.
The actual Tesla T4 reports 16,384 MiB VRAM, driver 550.163.01 and Torch CUDA
11.8. The CUDA tensor operation passed, and the selected training NPZ's
SHA-256 matched the accepted CPU inventory. The planned 128 x 128 x 128,
batch 2 model completed one forward/backward in 0.784752232 seconds.
Peak CUDA allocated/reserved memory was 4,980,066,304 / 6,832,521,216 bytes.
Container-visible temporary disk free space was 351,327,113,216 bytes;
RAM total/available was 57,589,920 / 55,131,180 KiB before the pass.
Gradients were finite/nonzero and weights/buffers unchanged, with zero
optimizer steps, training or checkpoints. This is a cold float16-autocast
surrogate-loss probe, not training throughput or optimizer-inclusive memory.

Both clusters were independently listed at zero nodes by 21:54:11Z. Current
and target counts were also zero in the watcher's terminal readbacks.
Reported cumulative RG cost at 21:54:19Z was CAD0.1390747869502499, subject
to billing lag; per-attempt actual cost remains unavailable. Only the two
small reports, 12,510 bytes total, were downloaded; no MRI/NPZ/model files.
The watcher has exited and the approved retry is consumed. Stop before
smoke training or any additional GPU job.

## Authorized single GPU probe

The user approved one 3,600-second job on `gpu-spot` after runtime and CPU
preparation verification. `gpu_probe.py` admits one prepared training NPZ,
the plans and dataset metadata only after checking CPU report and artifact
hashes. It uses image-only center cropping/zero padding and repeats that
case to the exact planned `3d_fullres` patch and batch size. It never uses a
reference mask to select a crop.

The probe checks CUDA with one tensor operation, captures `nvidia-smi`/VRAM,
container-visible free temporary disk, node memory and any exposed cgroup
limits, then performs exactly one eager float16-autocast forward/backward
pass with a clearly labelled surrogate output loss and deep supervision.
It constructs the network directly without initializing a trainer or optimizer.
The pinned nnU-Net 2.5.1 factory copies architecture kwargs before applying
its deep-supervision flag; the probe therefore passes that flag in a copied
kwargs dictionary and verifies multiscale outputs, without changing plans.
Weight/buffer hashes must remain unchanged, gradients finite and nonzero,
and optimizer steps zero. No epochs, checkpoints or accuracy claims.

The measured first-model-pass latency is not steady-state training throughput;
CUDA is already initialized by the tensor test, and optimizer, data augmentation
and actual segmentation-loss costs are absent. An OOM or Spot failure must not
silently trigger a smaller patch/batch, another job or a dedicated fallback.
After termination, verify both clusters return to zero nodes, then stop for
explicit smoke-training approval.

## Approved smoke training, before the recovery gate

The user subsequently approved **one** job, `msd-pilot-smoke-001`, on the
unchanged T4 Spot cluster and immutable runtime. It uses fold 0 of the frozen
16/4 split, 128 x 128 x 128 patches, batch 2 and a ten-epoch trainer variant.
The standard 250 training and 50 validation iterations per epoch are retained.
The run timeout is 7,200 seconds; the queue window is at most 43,200 seconds.
The existing ten-minute watcher and continuous-zero-target 30-minute
scheduling guard remain. No automatic job resubmission is authorized.

`smoke_train.py` verifies all prepared artifact hashes before copying the
preprocessed dataset to scratch. Frozen inputs are never unpacked in place.
The source allowlist adds only this runner and its focused tests: twelve
files total, with infrastructure, datasets and credentials still excluded.
The pinned nnU-Net factory workaround preserves deep supervision without
changing the accepted plans. Two augmentation workers and two compute threads
are used; compilation is disabled.

Pass means finite training/validation losses at **every** epoch, epoch-10
training loss strictly below epoch-1 (including more-negative losses),
changed model parameters and a fully reloadable checkpoint. Validation loss
trend and nnU-Net patch-based pseudo-Dice are informational only, not gates
or clinical accuracy claims. Train and validation timings are separate,
CUDA-synchronized, include batch fetching and the applicable optimizer work,
and exclude the first five iterations per phase per attempt from warm
statistics. Per-epoch logs include those individual warm iteration times,
losses, pseudo-Dice, cumulative peak VRAM, checkpoint write time, upload
duration and bytes.

The approved persistence approach uses only the existing system-managed
identity and outputs-container role, without keys/SAS, rebuilds or role
changes. Writes are restricted to `outputs/runs/pilot-smoke-001/`.
Each content-addressed checkpoint is uploaded, fully streamed back for
SHA-256 verification, and only then given a completion manifest. Failed
uploads get at most three retries (four total attempts), then fail the job.
Resume admits only a matching complete pair with the exact frozen contract.
Only the latest two complete epoch pairs plus the final pair are retained;
older complete pairs are deleted within that prefix only. Account soft-delete
may retain their bytes for seven days.

Checkpoint state includes weights, optimizer, scaler, scheduler, logger,
next-epoch number and main-process RNG. Augmentation-worker RNG is not
restored, so resume is not claimed to be bitwise replay. The final checkpoint
is downloaded on the GPU node and loaded into a fresh trainer; complete
training-state and parameter hashes must match. Only small JSON evidence is
downloaded to the desktop. `attempts.jsonl` under the run prefix records
execution and epoch events; the repository ledger records submission and
terminal outcomes separately.

**Stop after this one job and verify both clusters return to zero nodes.
The intentional cancel/resume recovery test requires new approval.**

Smoke 001 was accepted on November 23 at 23:36:48Z from clean source
`89a12a0c0012907218381b4c8077eaa3b1d30bae`. Its actual-SDK-selected source
contains twelve files, 134,605 bytes, and no MRI, credentials or audit CSVs.
Accepted-job readback confirms the approved compute, identity, timeout,
immutable environment and fixed input/output paths. Both clusters were
zero before submission. The fresh budget read reports cumulative RG actual
CAD0.1526591455009999, subject to billing lag; per-attempt cost is unknown.
The attached bounded watcher records `smoke_001_polls.jsonl` privately.
The job failed during trainer initialization, before the first epoch or any
optimizer step. The pinned nnU-Net 2.5.1 `PolyLRScheduler` passes a third
positional `verbose=False` argument to Torch 2.7.1's scheduler constructor,
which no longer accepts it:
`TypeError: LRScheduler.__init__() takes from 2 to 3 positional arguments but 4 were given`.
This is a runtime compatibility failure, not a Spot/quota failure. The earlier
probe intentionally created no optimizer, so it did not exercise this path.

The remote ledger contains `started` at 23:47:54Z and `failed` at 23:47:58Z.
Only `attempts.jsonl` and `system_before.json` exist in the fixed run prefix:
no epoch, checkpoint, completion manifest or acceptance report was produced.
The watcher observed Failed and both clusters at current/target zero at
23:57:09Z. Independent ARM and CLI node-list checks confirmed both empty by
23:58:20Z. The reported cumulative RG spend remained CAD0.1526591455009999
at that check, with billing lag; this is not a zero-cost or per-job claim.
Default artifact log download was denied with `AuthorizationPermissionMismatch`.
No role or authentication changes were attempted; the authorized AML
job-stream error and outputs-container ledger establish the root cause.

A trainer-local compatibility adapter is now prepared. It retains nnU-Net's
inherited polynomial `step()`, exponent 0.9 and unchanged SGD parameters,
but initializes the scheduler using Torch's current two-argument API.
A regression reproduced the exact constructor failure before the fix and
checks the learning-rate curve and restored scheduler state afterward.
The local suite has 71 passing tests and the actual-SDK snapshot checks have
two passing tests. This patch is **not GPU-runtime-verified**: no rebuild,
retry, recovery test or additional cloud job had run at that checkpoint.
The consumed 001 Azure identity must never be resubmitted.

### Approved compatibility retry and real CPU gate

The user approved exactly one retry, `msd-pilot-smoke-002`, with unchanged
logical run `pilot-smoke-001`, fixed output prefix and training settings.
Azure job names follow `msd-pilot-<step>-<nnn>` with an advancing attempt
number; tags on the retry include `run_id=pilot-smoke-001` and `attempt=2`.
The original audit ledger and hardware snapshot must be retained, and
there must be zero checkpoints and completion manifests before submission.
The original snapshot remains untouched and is also archived under
`attempt-001/`; retry snapshots use unique paths under `attempt-002/`.
Remote execution/epoch events retain the logical run, job and attempt number.

The permanent real CPU gate passed on November 24 at 00:47:12Z, using
isolated Python 3.10, PyTorch **2.7.1+cpu** and nnU-Net **2.5.1**.
It built the actual project trainer on a synthetic batch of shape
2 x 4 x 16 x 16 x 16 and completed exactly two optimizer steps.
The finite losses were 1.39170754 and 1.38593090; parameters changed.
The polynomial scheduler stepped to 0.009095325760829623, and checkpoint
save/reload into a fresh trainer preserved the full training-state hash
and exactly reproduced predictions. Installed trainer/scheduler files
were unchanged. The full suite passed 74 tests, dependency consistency
passed, and the actual installed AML SDK passed two snapshot-scope checks.

Only the project subclass is patched; no installed nnU-Net edit or image
rebuild occurs. The Azure runtime remains PyTorch **2.7.1+cu118** and
nnU-Net **2.5.1**. The model card records this distinction and the fix.
CPU proof is held privately in `smoke_002_real_cpu_gate.json` and its actual
command log. The admitted runtime source still contains twelve files;
the local CPU environment, CPU-only test/dependencies and model card
are excluded from the Azure snapshot.

GPU acceptance was still pending at submission. If retry 002 failed for any reason,
stop and report without another retry. The intentional recovery test
remains unapproved; both clusters must return to zero after this attempt.

Retry 002 was submitted exactly once and accepted on November 24 at
00:56:52Z from clean source `c03014249a9e3fb0fe2fca9a740ea18982f5c95c`.
Its actual-SDK source snapshot has twelve files and 142,489 bytes.
Admission confirmed unchanged inputs/runtime/settings, both clusters zero,
the original two audit files intact and zero checkpoints/manifests.
Reported cumulative RG actual was CAD0.1526591455009999, subject to billing
lag; per-attempt actual remains unknown. Accepted-job readback confirms
the logical-run and attempt-2 tags. At the first bounded-watch observation,
00:57:20Z, the job was Queued, current nodes 0 / target 1, Resizing,
with no allocation/status error. Final acceptance and post-job zero nodes
were pending at that observation; both Azure smoke job names are now consumed.

### Smoke 002 verified outcome

**Passed** the approved smoke gate, without a second retry, intentional
interruption or recovery test. AML recorded start/end at 01:12:02Z /
01:52:04Z on November 24. Submission to recorded start was 15m 09.78s;
that interval has no separate allocation/preparation breakdown. AML runtime
was 40m 02s; the measured ten-epoch training loop was 30m 25.69s, and the
runner's `started` to `finished` interval was 30m 48.47s.
These are not a measured billable-instance duration.

One queued observation exposed genuine `OutOfCapacity`; the approved
target-1 capacity wait continued. Seven job-status observations and the
subsequent scale-down records remain in private `smoke_002_polls.jsonl`.
The run started fresh at epoch 0 and completed 2,500 training / 500
validation iterations. All twenty epoch losses were finite, epoch-10
training loss was lower than epoch-1, and model parameters changed.
The final remote checkpoint was SHA-256 verified and reloaded into a
fresh trainer on the GPU node. The full training-state hash matched:
`5b7ab888e90427e27da2717c5d15ddced63f106f66ade173c8e80a8388fd2c07`.
Validation trend and patch pseudo-Dice remain informational only.

| Epoch | Train loss | Validation loss | Warm train s | Warm validation s | Checkpoint MB | Write s | Upload + verify s |
|---|---|---|---|---|---|---|---|
| 1 | -0.231915 | -0.434337 | 0.596589 | 0.202816 | 249.730127 | 0.836 | 11.766 |
| 2 | -0.539581 | -0.488602 | 0.611685 | 0.203684 | 249.734159 | 0.900 | 11.033 |
| 3 | -0.582897 | -0.496325 | 0.616331 | 0.204113 | 249.737935 | 0.924 | 11.669 |
| 4 | -0.616838 | -0.465242 | 0.611737 | 0.202639 | 249.741711 | 0.903 | 11.820 |
| 5 | -0.644094 | -0.506756 | 0.610732 | 0.204069 | 249.745487 | 0.914 | 10.528 |
| 6 | -0.667702 | -0.452334 | 0.610516 | 0.204433 | 249.749327 | 0.895 | 10.639 |
| 7 | -0.672287 | -0.458030 | 0.613022 | 0.204837 | 249.753103 | 0.902 | 10.864 |
| 8 | -0.679670 | -0.399362 | 0.614229 | 0.205329 | 249.756879 | 0.825 | 10.425 |
| 9 | -0.694307 | -0.468069 | 0.615627 | 0.204506 | 249.760655 | 0.818 | 11.382 |
| 10 | -0.703634 | -0.425200 | 0.613847 | 0.204524 | 249.764495 | 0.865 | 11.132 |

MB is decimal. Every epoch publication succeeded on its first attempt.
Upload time includes full remote SHA-256 readback and manifest commit;
retention deletion occurs afterward. The final checkpoint is 249,764,751
bytes. Exactly three complete pairs remain: epochs 9 and 10 plus final.
Independent desktop metadata reconciliation checked both reports, retained
manifests, sizes and source provenance; checkpoint bodies stayed in Azure.
The original attempt-1 ledger is a byte-identical prefix of the current
ledger. Its original hardware snapshot and matching `attempt-001/` archive
are intact; the retry has its own execution-specific `attempt-002/` snapshot.

Pooled warm means are **0.61146133 s/train step** and
**0.20410810 s/validation step**, over 2,495 / 495 samples respectively.
Peak Torch allocated/reserved VRAM was 5,116,388,352 / 6,840,909,824 bytes
(4.765 / 6.371 GiB). Mean epoch checkpoint write time was 0.8782 seconds;
mean upload/verification time was 11.1261 seconds.

The 0.69-second training-only threshold is met, but **a full run below
48 hours is not demonstrated**. For 1,000 epochs x 250 train / 50 validation
iterations, the measured warm-step projection is 42.46h training + 2.83h
validation = 45.30h. Adding the measured write/upload components under
unchanged every-epoch persistence gives 48.63h, still excluding other
overhead. Scaling the actual ten-epoch loop, which also includes base-trainer
writes, plotting, retention and startup/teardown, gives **50.71h**.
These are linear scenarios, not measured full runs or confidence intervals;
they exclude queueing, Spot interruptions/recovery and final publication/reload
outside the timed loop. No full run or checkpoint-policy change is approved.

The watcher confirmed both clusters at current/target zero at 01:57:55Z.
Independent CLI node lists were empty at 01:58:48Z (`cpu-dev`) and 01:59:11Z
(`gpu-spot`). The budget read at 01:59:20Z still reported cumulative RG
actual CAD0.1526591455009999, subject to billing lag; actual job cost is
unavailable, not zero. Later management rechecks encountered network
disconnects and WinError10054/10060. Storage reconciliation then succeeded
through the CLI using the same Entra identity; no role, credential or TLS
settings changed. The evidence explicitly preserves the earlier successful
post-terminal management capture times rather than claiming a fresh read.

Private proof is in `smoke_002_completion_verification.json`,
`smoke_002_timing_analysis.json` and the actual command logs.
At that checkpoint, work stopped before recovery pending separate approval.

## Approved bounded recovery test

The subsequent approval authorizes exactly two jobs for a new logical run
`pilot-recovery-001`, writing only under `runs/pilot-recovery-001/`:
`msd-pilot-recovery-001`, canceled about 1,200 seconds after its recorded
`training_start`, then `msd-pilot-recovery-002` submitted once to resume.
Both retain the ten-epoch trainer, frozen 16/4 split, fold 0, 128-cubed
patches, batch 2, immutable runtime, every-epoch publishing, two-hour run
timeout and twelve-hour queue window. No third recovery job, additional
smoke retry, image rebuild or full training run is authorized.

Before any recovery submission, all 80 permanent local tests passed,
including real CPU checkpoint restoration of model/optimizer/scheduler state,
an identical next optimization step and rejection of altered optimizer
state. Both actual-SDK upload-isolation tests and both job definitions
passed validation. The selected runtime snapshot remains twelve files.
Installed nnU-Net source and the pinned image were not changed.

Recovery manifests bind serialized full-state, optimizer and scheduler
hashes to each complete checkpoint. Resume must match those hashes before
training, continue epoch numbering, and preserve one ledger event per
completed epoch. A cancellation between manifest commit and ledger append
is reconciled from committed checkpoint metrics; unknown upload timing is
explicitly unavailable, never invented. Unmanifested partial uploads are
not resume candidates. Augmentation-worker RNG is not restored: this is
epoch-boundary recovery, not bitwise augmentation replay.

The read-only admission at 2026-11-24T13:13:02Z confirmed both clusters at
current/target zero, unchanged accepted preparation, an empty new output
prefix, and cumulative RG actual CAD1.3189277403504616, subject to billing
lag. This is not a per-job cost. The expiry tag remains 2027-02-14 and the
budget end remains 2026-12-22; neither date was changed. A fresh clean-source
admission is required immediately before each submission.

Recovery attempt 1 was accepted at 13:17:17Z and began training at
14:07:19.608522Z. The monitor reached its cancellation deadline, but raw
ARM POST rejected API version 2024-04-01 (`UnsupportedApiVersion`). The
supported Azure ML CLI canceled the same job; its cancellation was issued
at 14:28:07.404173Z, **20 minutes 47.8 seconds** after training started.
The CLI returned exit 0 with a non-JSON response, causing the private
receipt parser to fail; independent reads confirmed `Canceled`, not a
failed or replacement training job. Epoch 6 is the last complete pair.
Both clusters reached current/target zero at 14:34:16Z; independent CLI
node lists and the epoch-6 manifest/ledger were reconciled at 14:37:25Z.

The host-only cancellation helper now uses the same 2023-04-01-preview
API as the installed ML SDK. A permanent regression test first reproduced
the bad API version, then all **81** local tests passed. Neither the twelve
uploaded runtime files nor the immutable environment changed. The single
approved resume subsequently completed.

### Verified recovery outcome

**Recovery passed.** Attempt 2 selected the last complete epoch-6 pair,
matched serialized/manifest/restored full, optimizer and scheduler hashes
before resumed training, then completed epochs 7 through 10. The persistent
ledger has exactly two execution attempts and sixteen events; completed
epochs are exactly 1 through 10 with no duplicates. Canceled partial-epoch
work is discarded, not counted as another completed epoch.

All twenty train/validation epoch losses are finite. Training loss decreased
from -0.235681 to -0.704331. Across the resume boundary, epoch-6/7 training
loss was -0.653820 / -0.671672 (change -0.017853), and validation loss was
-0.450478 / -0.480658 (change -0.030180). These changes are consistent with
the preceding observed progression/fluctuation range, with no apparent
reset. This is a descriptive continuity review, not a predeclared
statistical smoothness test, clinical validation or bitwise replay claim.

The final checkpoint is 249,808,143 bytes and reloaded exactly. Full-state
SHA-256: `670efb3af8d26d85081bb7171f771599c0ae41def326a450a111b08d78074158`.
Retained complete pairs are epochs 9 and 10 plus final, with no unmanifested
checkpoint objects. No crash-window ledger repair or orphan cleanup was
needed in this cloud test. Original smoke objects and ETags are unchanged;
no MRI, NPZ or checkpoint bodies were downloaded to the desktop.

| Job | Terminal status | Submission to AML recorded start | AML recorded runtime |
| --- | --- | --- | --- |
| `msd-pilot-recovery-001` | Canceled | 2,375.699 s | 1,896 s |
| `msd-pilot-recovery-002` | Completed | 8,167.502 s | 1,250 s |

The start-delay column includes allocation/preparation boundaries that were
not separately measured; it is not an exact billable-duration measurement.
The resumed four-epoch training loop took 766.431 seconds.
Pooled completed-epoch warm means are 0.631192 s/train step and
0.207338 s/validation step (2,490 / 490 samples; five warm-up iterations
excluded per phase per attempt). Peak completed-epoch allocated/reserved
VRAM was 4.765 / 6.492 GiB. Mean checkpoint write and
upload/SHA-256/manifest times were 1.4491 / 10.6977 seconds; all ten epoch
uploads succeeded on their first attempt. These recovery measurements do
not establish the previously unmet 48-hour full-run target.

Independent post-terminal reads confirmed both clusters at current/target
zero, with empty CLI node lists at 17:26:22Z (`cpu-dev`) and 17:26:47Z
(`gpu-spot`). The budget read at 17:26:53Z reported cumulative RG actual
CAD1.361499427470212, subject to billing lag. Per-attempt actual cost and
exact billable compute duration remain unavailable, not zero.

Private proof: `recovery_completion.json`, `recovery_final_verification.json`,
`recovery_retained_manifest_capture.json`, raw reports/manifests and actual
command logs. **Stopped: both recovery approvals are consumed. No additional
job, inference run, full training run or runtime rebuild is authorized.**

## Dataset attribution

Medical Segmentation Decathlon Task01 BrainTumour, derived from BraTS.
Dataset release license: CC-BY-SA 4.0. Source: https://registry.opendata.aws/msd/
Locally measured archive SHA-256:
`d423911308d2ae5396d9c6bf4fad2b68cfde2dd09044269da9c0d639c22753c4`.
Hashes establish consistency, not independent publisher authentication.

