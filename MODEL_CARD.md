# MSD Brain MRI pilot smoke model card

## Status and intended use

Research-only pipeline smoke test. Not a diagnostic product, clinical decision
support system, validated disease detector or released foundation model.
Attempt 001 failed before epoch 1. Attempt 002 completed on 2026-11-24
and **passed the ten-epoch pipeline smoke acceptance**, after the permanent
local CPU gate passed. Both clusters returned to current/target zero;
independent CLI node lists were empty by 01:59:11Z.
The separately approved cancel/resume recovery outcome is recorded below.

## Data and model

MSD Task01 BrainTumour, derived from BraTS, CC-BY-SA 4.0. Four MRI channels:
FLAIR, T1w, T1gd and T2w. Labels: 0 background, 1 edema, 2 non-enhancing
tumour, 3 enhancing tumour. WT={1,2,3}, TC={2,3}, ET={3}.

The frozen pilot has 16 training and 4 development-validation cases, fold 0.
Patient/site/longitudinal independence is unverified. The locked holdout and
challenge-test cases are not used. Plans/fingerprint were fitted to training
cases only; preparation and split hashes are recorded in the run contract.

The model is nnU-Net `3d_fullres`, planned patch 128 x 128 x 128, batch 2,
with deep supervision. Smoke settings are ten epochs, 250 training and 50
validation iterations per epoch. Validation uses sampled patches, not a
full-volume clinical evaluation.

## Separately approved image-only inference

The prediction/replay gate uses the original smoke final checkpoint SHA-256
`734e3fc13617ec276dccfc0c52287f6826f370c249cffc906a46d18df4da37b5`,
not the separately recovered model. Plans, dataset.json and fold-0 metadata
are hash-pinned. Test-time mirroring is off; tile step 0.5 and Gaussian
weighting are on. CUDA network inference uses CPU logits accumulation.
Deep supervision is disabled for inference without modifying trained
weights, installed nnU-Net or the immutable runtime image.

Four development-validation images are inferred without reference masks.
The broken synthetic three-channel fixture must abstain before model
initialization, with null volumes/hashes and no mask. Each valid case uses
a fresh worker/model and two complete preprocess/infer/restore passes.
Cold timing includes model initialization and the first pass but excludes
interpreter startup, source hashing and channel conversion; warm timing
is the second complete pass. Exported masks must preserve source shape
and affine, have integer labels 0/1/2/3, and satisfy ET subset TC subset WT.

Only the separate CPU Dice job receives the four original dev references.
Both-empty Dice is 1; only-one-empty Dice is 0. ET-empty cases are reported
separately. These four development cases cannot establish clinical accuracy.
One BRATS_029 replay compares deterministic voxel/file hashes and volumes.
All three jobs have one-hour run limits and single-use names; no retries
or other jobs are authorized.

Permanent synthetic CPU inference and source-grid tests pass, including
loading a deep-supervision training-format checkpoint through actual
nnU-Net manual initialization without installed custom-trainer lookup.
The local suite has 95 passing tests and the actual SDK admits fourteen
runtime/schema/test files. Cloud prediction/Dice/replay completed and were
verified by 2026-11-25T00:35:20Z (November 24, 19:35 EST).

Four native-grid validation predictions succeeded; the malformed fixture
abstained with null measurements and no mask. Independent CPU Dice means
were WT 0.758124, TC 0.596183 and ET 0.439335. BRATS_029 has an empty ET
reference but nonempty predicted ET, yielding ET Dice 0. These results are
descriptive, not accuracy acceptance or clinical evidence.

The single BRATS_029 replay reproduced both mask hashes, the source/model
digests, source grid and WT/TC/ET volumes exactly (90.963 / 7.848 / 3.476 mL).
Both clusters returned to current/target zero and independent CLI node
lists were empty. Cumulative RG actual was CAD1.404923579959462 at
00:34:55Z, subject to billing lag; per-job actual cost is unknown.
No MRI/reference/model bodies were downloaded to the desktop.
No further jobs are authorized; viewer/overlay review remains unevidenced.

## Software and project-local compatibility change

The unchanged Azure image `msd-brain-runtime:1` uses Python 3.10,
**PyTorch 2.7.1+cu118** and **nnU-Net 2.5.1**.
The image digest is
`sha256:71775764eac24ae384697e6cc2fa21cbecb95b3f8b055501084ca909013b1126`.

The project subclass `nnUNetTrainerPilotSmoke10` adapts only the polynomial
scheduler constructor: it omits nnU-Net 2.5.1's obsolete `verbose=False`
positional argument when calling Torch's scheduler base. The inherited
polynomial `step()` and exponent 0.9 are unchanged. SGD retains initial
learning rate 0.01, momentum 0.99, Nesterov and weight decay 0.00003.
No installed nnU-Net file is edited and no image rebuild is performed.

CPU checkpoints have no AMP scaler. The project checkpoint hooks explicitly
handle that state and reject an incompatible scaler/device checkpoint.
The pinned network-factory deep-supervision workaround is also confined
to the project subclass; frozen plans are not modified.

## Validation and release gates

The permanent local test is `tests/test_smoke_cpu_runtime.py`. It must build
the real patched trainer on CPU, run two optimizer steps on a tiny synthetic
four-channel batch, step the scheduler, save/reload the complete checkpoint,
compare training state and predictions, and verify installed nnU-Net source
hashes are unchanged. Local CPU wheels are **PyTorch 2.7.1+cpu** and
**nnU-Net 2.5.1**, isolated in `.venv-smoke-cpu` under existing Python 3.10.
This tests runtime compatibility, not MRI accuracy or CUDA throughput.
Local CPU gate: **passed 2026-11-24 at 00:47:12Z**. The real trainer completed
exactly two optimizer steps; synthetic losses were 1.39170754 and 1.38593090.
The scheduler stepped to 0.009095325760829623. A fresh CPU trainer restored
the complete checkpoint state and produced exactly matching predictions.
Both installed nnU-Net source hashes were unchanged. The full permanent
local suite passed 74 tests, with two additional actual-SDK snapshot checks.
This CPU check alone is not evidence of GPU smoke acceptance.

The real GPU smoke passes only if every epoch's train/validation loss is
finite, epoch-10 training loss is below epoch-1 (including more-negative
loss), parameters change, and the final full training checkpoint reloads.
Validation loss trend and nnU-Net pseudo-Dice are informational only.
There are no accuracy, fairness, calibration or clinical-safety claims.

### Verified GPU smoke outcome

Attempt 002 completed one fresh execution, starting from epoch 0, with
2,500 training and 500 validation iterations. All twenty epoch losses were
finite. Training loss decreased from -0.23191538 to -0.70363379.
Validation loss was -0.43433744 initially and -0.42520002 finally; its trend
is informational, not a pass gate. Model parameter hashes changed, and the
remote final checkpoint reloaded into a fresh GPU trainer with an identical
full training-state hash:
`5b7ab888e90427e27da2717c5d15ddced63f106f66ade173c8e80a8388fd2c07`.

Pooled warm train/validation means were 0.61146133 / 0.20410810 seconds,
using 2,495 / 495 samples. Peak Torch allocated/reserved memory was
5,116,388,352 / 6,840,909,824 bytes (4.765 / 6.371 GiB).
Epoch checkpoint size ranged from 249,730,127 to 249,764,495 bytes;
the final checkpoint was 249,764,751 bytes. Mean measured epoch checkpoint
write time was 0.8782 seconds, and upload plus SHA-256 verification/manifest
commit averaged 11.1261 seconds. All epoch uploads succeeded on the first
attempt. The README contains the per-epoch loss/timing/checkpoint table.

The training loop took 1,825.6929 seconds; AML recorded 2,402 seconds of
runtime. Submission to AML's recorded start was 909.7826 seconds, without
a separate allocation/preparation breakdown. A linear 1,000-epoch scenario
with unchanged every-epoch persistence gives approximately **50.71 hours**
from observed loop time, excluding queueing and Spot interruptions.
The training-step mean is below 0.69 seconds, but this does not demonstrate
an end-to-end run below 48 hours.

## Provenance and persistence

Logical run: `pilot-smoke-001`; fixed output:
`outputs/runs/pilot-smoke-001/`. Azure job names are single-use:
`msd-pilot-<step>-<nnn>`, with successive attempt numbers. Attempt 1 is
`msd-pilot-smoke-001`; the one approved retry is `msd-pilot-smoke-002`.
Tags include `run_id=pilot-smoke-001` and the numeric attempt.

Before retry, there must be zero checkpoints and completion manifests.
The existing append-only ledger is retained. Attempt-1 hardware evidence
is preserved under `attempt-001/`; new hardware snapshots use distinct
execution-specific paths under `attempt-002/`, never overwriting attempt 1.

Epoch checkpoints are uploaded using the existing compute identity,
streamed back for SHA-256 verification, then committed by a completion
manifest. Keep the latest two complete epoch pairs plus final.
Resume is epoch-boundary state restoration, not bitwise augmentation replay.
The final readback confirmed exactly epoch-9, epoch-10 and final complete
pairs, matching reports/manifests and remote sizes. Full SHA-256 checkpoint
readback and fresh-trainer reload ran on the GPU node; no MRI/NPZ/model
files were downloaded to the desktop. Attempt-1 ledger bytes and original
hardware evidence were preserved exactly, with a matching archive.

The cumulative RG budget read at 01:59:20Z reported CAD0.1526591455009999,
subject to billing lag; per-attempt actual cost is unavailable, not zero.
Subsequent management rechecks hit connection resets/timeouts
(WinError10054/10060). Final storage reconciliation succeeded through the
CLI with the same Entra identity and no role/TLS changes; it retains the
earlier independent post-terminal zero-node and budget capture times,
without claiming a newer live management read.

The one smoke retry is consumed; no third smoke attempt is authorized.

## Separately approved recovery test

The subsequent approval permits exactly `msd-pilot-recovery-001` and
`msd-pilot-recovery-002`, under the new logical run `pilot-recovery-001`.
The first is intentionally canceled about twenty minutes after recorded
training start; the second resumes once from the last complete checkpoint
and manifest pair. The ten-epoch trainer, frozen 16/4 split, every-epoch
publishing, two-hour run timeout and twelve-hour queue window are unchanged.
No other jobs or runtime rebuild are authorized.

Before submission, all 80 permanent local tests passed, including real
CPU full/optimizer/scheduler-state restoration, identical next-step
continuation and tampered optimizer-state rejection. The project trainer
adds recovery evidence without editing installed nnU-Net 2.5.1; the runtime
remains Torch 2.7.1+cu118, with Torch 2.7.1+cpu used for the local check.
Actual-SDK snapshot isolation and both new job definitions also passed.

Cloud recovery subsequently passed: exact pre-step restored-state hashes,
continuous epoch numbering and loss inspection across the boundary,
exactly two execution attempts without double-counted completed epochs,
final checkpoint reload and both clusters back at zero were verified.
Cancellation-window ledger reconciliation explicitly marks
unavailable upload telemetry. Unmanifested uploads are ignored for resume.
Augmentation-worker RNG is not restored, so no bitwise replay is claimed.
This recovery exercise establishes no diagnostic or clinical performance.

Attempt 1 was intentionally canceled after 20 minutes 47.8 seconds of
training, leaving epoch 6 as the latest complete checkpoint/manifest pair.
The raw ARM cancellation API rejected its version; the supported ML CLI
canceled the same job. Its exit-0 non-JSON response caused a receipt-parser
error, but independent reads confirmed `Canceled` and both clusters at
zero. The host-only API-version fix passed a new regression test and all
81 local tests. Uploaded trainer bytes and the pinned image are unchanged.
The single approved resume completed from epoch 6 through epochs 7-10.
The uploaded runtime snapshot is byte-identical between attempts.

The final persistent ledger has two execution attempts and completed epochs
exactly 1-10. All train/validation epoch losses are finite. Training loss
decreased from -0.235681 to -0.704331; at the epoch-6/7 boundary it decreased
from -0.653820 to -0.671672. Validation changed from -0.450478 to -0.480658
at that boundary, within the preceding fluctuation range. Descriptive
review found no apparent reset; no statistical smoothness threshold or
clinical performance claim is implied.

The 249,808,143-byte final checkpoint reloaded exactly, with full-state
SHA-256 `670efb3af8d26d85081bb7171f771599c0ae41def326a450a111b08d78074158`.
Exactly epoch-9, epoch-10 and final complete pairs remain; no unmanifested
checkpoint objects or cloud ledger repairs were present. Canceled
partial-epoch work is discarded, not double-counted. Prior smoke objects
and ETags were preserved; model and MRI bodies remained in Azure.

Independent post-terminal empty node-list captures were at 17:26:22Z
(`cpu-dev`) and 17:26:47Z (`gpu-spot`), with both current/target zero.
Cumulative RG actual at 17:26:53Z was CAD1.361499427470212, subject to
billing lag; per-attempt actual cost is unavailable. Both approvals are
consumed; no further job or inference is authorized.
