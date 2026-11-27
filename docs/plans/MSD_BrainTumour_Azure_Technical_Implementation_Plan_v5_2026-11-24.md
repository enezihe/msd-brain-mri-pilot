**v5 changelog | November 24, 2026**

v5 adds GC adoption gates (20.8), measured T4 compatibility (20.4), GC status (21.2), schedule and verification updates. No budget, data contract or evaluation change.

**Sections changed:** 16 (verification matrix); 18 (weeks 4 and 11); 20.4 (measured pilot compatibility); 20.8 (new adoption timeline and gates); 21.2 (support/community status).

**Preservation note:** The original v4 version/date banner, historical authority boundary and budget text remain verbatim. The new dated pilot evidence and GC status are additions, not revisions to those historical statements.

---

# MSD BrainTumour: Detailed Azure Technical Implementation Plan

**Version 4 | November 22, 2026 | Locally audited Task01 contracts, scratch sizing and revised conditional budget; not deployment**

**Recommended implementation:** Azure ML v2 command jobs on one approved GPU at a time, credentialless Blob datastores, a pinned private container, explicit nnU-Net development splits, source-geometry prediction/export, and MLflow tracking. Complete the four-week vertical slice first; admit the larger benchmark, MONAI comparator and managed batch deployment only after their gates pass.

**Current budget decision:** **Conditional private-Azure allocation: CAD 1,250 for the four-week pilot; CAD 4,000 for all twelve weeks, including the pilot.** Release only the pilot initially; the remaining CAD 2,750 requires B3 approval. The same-A100-SKU adverse-price/rework envelope remains **CAD 5,500 total**, not an additional allocation or a universal hardware-fallback allowance. All forecasts include 30% contingency once and exclude taxes, staff/reviewer time, paid support and institutional overhead. The revised base is CAD 739.39 / 2,513.88. See `MSD_BrainTumour_Spot_Budget_Addendum_v2_2026-11-22.md` and `MSD_BrainTumour_Spot_Cost_Model_v2_2026-11-22.json`. A100 capacity and full-training duration are unverified; the same-hours H100 stress is CAD 8,132.61 total. No sponsorship deduction, GPU purchase or security downgrade is assumed.

**Review outcome:** retain Azure as the core research platform; strengthen typed case contracts, offline inference packaging, independent scoring and state-safe replay using sections 20-21. Optional Grand Challenge hosting is limited to approved public/development fixtures after package stability and written access/GPU terms. The AWS sponsor logo is not a project grant or unrestricted GPU entitlement.

This runbook implements the design in `MSD_BrainTumour_Capability_Review_and_Test_Plan_v1_2026-11-21.md`. It preserves that protocol, `Plan.docx`, the Master's v2 and the Hippocampus plan.

**Authority boundary:** the public dataset has been downloaded and its headers/voxel payloads audited locally. No Azure/AWS account inspection, cloud provisioning, GPU rental, training, inference benchmark or cloud expenditure was performed by this revision. All cloud commands remain future execution instructions. Example YAML describes files/resources/jobs to implement; the named application modules/repository do not yet exist. Dataset integrity does not demonstrate anatomical validity, training feasibility, clinical readiness or available GPU capacity.

## 1. Implementation scope and decisions

The first deliverable is one approved development-validation case moving through:

```text
MSD four-channel NIfTI
  -> verified channels, labels and physical geometry
  -> nnU-Net v2 development-only training and inference
  -> source-aligned predicted mask
  -> WT / TC / ET predicted volumes and qualified JSON
  -> 3D Slicer overlay
  -> reproducible Azure job and complete artifact chain
```

Do not add PACS, Azure Health Data Services, Azure OpenAI, online endpoints, AKS, enterprise feature stores, Fabric/Synapse or an application backend to the core pilot. They are unnecessary to demonstrate the selected capabilities.

| Decision | Proposed implementation | Execution condition |
|---|---|---|
| Dataset | Locally downloaded/audited Task01; labeled release only for internal benchmark | Steward approval, provenance verification, grouping and visual/adapter review remain |
| ML service | Azure Machine Learning CLI/SDK v2 | Pin a supported client version and matching schemas |
| Training | One nnU-Net 3D configuration; one fold initially | Measured probe fits approved GPU/disk/runtime allowance |
| Comparator | One MONAI SegResNet pipeline | B3 extension approval; matched real cases and test cohort |
| Storage | Blob objects and Azure ML `uri_folder`/`uri_file` assets | Separate development and sealed evaluation access |
| Container | Azure ML-compatible Linux/PyTorch image in ACR, pinned by digest | CPU/GPU/import/identity/network tests pass |
| Inference | Command/pipeline batch jobs first | Valid source reconstruction and export contract |
| Reusable endpoint | Pipeline-component batch deployment, optional | Need for stable invocation demonstrated; not an online service |
| Network | Existing approved private landing zone; restricted outbound design | Network owner approves topology, costs, DNS and connectivity |

The proposed private network profile is a design recommendation, not an institutional approval or healthcare-compliance certification. A public-data-only alternative requires a separate explicit network decision; never silently open access to bypass failed connectivity.

## 2. Required inputs and stop conditions

Before any create/upload/submit operation, obtain a signed execution parameter record. Identifiers below are configuration values, not secrets.

| Required input | Responsible owner | Why it blocks execution |
|---|---|---|
| Tenant/subscription and approved resource groups | Azure owner | Defines authority, billing and blast radius |
| Region and data-residency decision | PI/data steward + Azure owner | GPU/service availability and transfer boundary |
| Existing workspace/dependent-resource IDs or new-resource approval | Azure/platform owner | Prevents accidental duplication or changes to shared systems |
| Client VNet, VPN/ExpressRoute/approved runner, private DNS ownership | Network owner | A private workspace is unusable from an unconnected workstation |
| Exact GPU/CPU SKU, quota and permitted node count | Azure owner | Quota is not physical capacity; VRAM and local disk differ by SKU |
| Currency, rate source, pilot allowance and extension allowance | Budget owner | CAD scenario forecast is in section 15; sign execution limits after checking actual rates, capacity and network inventory |
| Approved cloud-use source/license and archival policy | Data steward | Local public download is complete; cloud partitioning/upload and redistribution still require approval |
| Named reviewers and evaluation operator | PI | Locks cannot be replaced by informal promises |
| Repository location, visibility and CI authority | Engineering owner | Prevents accidental data/code publication |
| Retention, failure notification and incident contacts | PI + Azure owner | Required for operational closeout |

Canada Central (`canadacentral`) is the user-selected region for the whole priced PoC, subject to institutional residency approval. Public rates establish neither GPU quota nor available Azure ML capacity. Confirm the region/SKU pair before provisioning; no cross-region fallback without approval.

At execution, record versions of Azure CLI, `ml` extension, Python client SDK, container runtime and the schema snapshots used. Do not mix SDK v1 `azureml.core` code with this v2 design.

## 3. Physical architecture and resource inventory

### Development and evaluation separation

```text
Approved operator / private-network CI runner
  -> client VNet + private DNS + workspace private endpoint
  -> development Azure ML workspace
       CPU cluster: audit / convert / preprocess
       GPU cluster: train / development inference
       workspace default storage + registry + monitoring

Data steward staging
  -> quarantine storage: original approved package
  -> development-only storage: train + validation objects
  -> sealed storage: internal-test images + reference masks

Conditional independent evaluation workspace / approved runner
  -> separate evaluation identity and GPU access
  -> frozen model package + sealed test
  -> controlled results release after experiment freeze
```

For the full extension, prefer a separate evaluation workspace with access restricted to the evaluation operator. Training users must not be able to submit arbitrary jobs using its evaluation identity. An approved institutional evaluation runner is an alternative if it enforces the same separation.

Creating a second datastore or a second cluster in the same broadly writable workspace is not, by itself, a sealed evaluation boundary. Privileged administrators can bypass controls; document dual approval, audit access and these residual trust assumptions.

| Resource | Role | Initial sizing/design | Important constraint |
|---|---|---|---|
| Development resource group | Scope approved pilot resources | One dedicated group or approved existing project scope | Never alter unrelated shared resources |
| Azure ML development workspace | Jobs, data/environment/model assets | One workspace | Reuse only if its existing network and access profile is suitable |
| Default workspace Storage account | Azure ML artifacts and service dependencies | Standard general-purpose account | Default workspace storage cannot be premium or HNS-enabled |
| Project development Blob storage | Immutable prepared data and accepted outputs | Measure archive, expanded and preprocessing footprints | Training identity has no sealed-test access |
| Quarantine/sealed storage | Steward acquisition and protected holdout | Separate access boundary from development | Folder naming alone is not RBAC isolation |
| ACR | Pinned runtime image | Existing compatible registry preferred | Private Link support/tier and image-build route must be approved |
| Key Vault | Workspace service secrets/key configuration | Approved existing or dedicated vault | Do not put storage keys into project YAML |
| Application Insights/diagnostics | Platform events and job operations | Approved retention and ingestion limits | Exclude raw image/report content |
| CPU AmlCompute | QC/conversion/preprocessing | D4ds_v5 pilot; D8ds_v5 extension candidate, 0-1 nodes | B3 approves separate full target; verify workers/RAM/scratch and AmlCompute support |
| GPU AmlCompute | nnU-Net/MONAI/inference | One CUDA GPU; target at least about 24 GB VRAM initially | Candidate only; measured feasibility governs |
| Evaluation workspace/compute | Locked analysis | Provision only after B3 if selected boundary | No simultaneous extra GPU assumed |
| Batch endpoint | Stable asynchronous invocation | Optional after valid pipeline replay | Registration is not proof of a working deployment |
| Private access/DNS runner VM(s), conditional | Private operator access, submission and client DNS forwarding | D2as_v5; separate development/evaluation VMs; evaluation only after B3 | No public VM IP/SSH; scoped Run Command and denied development access to evaluator |
| Runner NAT Gateway, conditional | Explicit approved control-plane egress | One gateway and retained public IP; calendar billed | NAT is not a firewall; required inspection/egress approval remains a gate |

Size working disk from admitted source data, measured preprocessing/unpacked copies, checkpoints, reconstruction and upload duplication. Section 15 and the revised budget give explicit full-grid scratch references; actual peaks remain unmeasured. Blob capacity does not solve an undersized local disk. A100's 64 GiB temporary disk is distinct from advertised NVMe; verify the writable mount and free bytes visible inside AmlCompute before a preprocessing/training download.

The conditional price reference is one `Standard_NC24ads_A100_v4` node: one 80 GB A100, 24 vCPU and 220 GiB RAM. Microsoft states net-new NC capacity is deployed on NCads_H100_v5, so the A100 price does not establish available capacity. Record allocation, usable scratch and unchanged-plan throughput before selecting it. No automatic H100/T4, multi-GPU, Spot, larger-SKU or cross-region substitution; every change requires a complete revised forecast and approval.

## 4. Identity, RBAC and network implementation

### Identity matrix

Use distinct identities for provisioning, data stewardship, image building, development jobs and evaluation. Prefer system-assigned compute identities for the initial pilot unless user-assigned identities are required by institutional policy.

| Principal | Required capability | Scope and prohibition |
|---|---|---|
| Platform provisioning operator | Create approved resources and assign approved roles | Approved resource groups only; elevated role assignment authority separate from routine training |
| Data steward | Import/quarantine, approve package, materialize partitions | Can create sealed partition; not a default training credential |
| Development engineer | Submit/read development jobs and manage approved project assets | No evaluation-workspace job submission or sealed storage access |
| Development compute MI | Read development Blob data; write allowed run outputs | Container/resource scopes only; no quarantine or sealed references |
| Image-build identity | Read approved build inputs; publish image | Registry-appropriate push role; no medical data required |
| Evaluation operator/compute MI | Read frozen models and sealed cohort; write evaluation results | Separate boundary; no unfrozen model tuning |
| Workspace MI | Service integration, private endpoint approvals where required | Preserve required dependent-resource permissions; not interchangeable with compute MI |
| Reviewer | Read released masks/metrics/notes | No automatic training or model promotion authority |
| Private runner operator, conditional | Start/stop and execute approved submission/metadata scripts on the named VM | Development cannot administer the evaluator VM, borrow evaluation identity or return secrets/images through Run Command |

Use `Storage Blob Data Reader` for project input containers and `Storage Blob Data Contributor` for approved output containers. Control-plane `Reader` does not grant Blob reads. Registry pull/push roles depend on whether ACR uses classic RBAC or repository ABAC; verify its mode rather than assuming `AcrPull` is universally applicable.

A credentialless datastore stores the connection description, not an authorization grant. Verify both the submitting user's needed service permissions and the compute identity's data-plane rights. Inventory inherited grants: an account-level read role can defeat container-level isolation.

Azure ML default storage can require service-specific Blob/File and workspace-MI permissions. Apply the official dependent-resource guidance rather than removing working shared permissions to fit a simplified role table.

### Network tasks and checks

1. Inspect the existing workspace before planning any network change. Enabling managed networking on an existing workspace can require removing its compute resources; do not perform this in a shared environment. Use a compatible existing profile or approve a new dedicated workspace.
2. Design inbound private workspace access in the client VNet, with approved DNS zones/resolution and the operator/CI runner's network route.
3. Design outbound isolation with Azure ML managed network `allow_only_approved_outbound`. Microsoft's current guidance recommends managed network kind v1, not preview v2; verify the effective ARM configuration.
4. Add approved private connectivity for custom development/evaluation storage and required service dependencies. Workspace outbound isolation does not establish client inbound connectivity.
5. Approve private endpoint connections and allow RBAC propagation. Additional target resources can require the scoped Azure AI Enterprise Network Connection Approver role; ACR also has resource-group Reader requirements in current guidance.
6. Provide the client route to Blob/File endpoints needed by Azure ML Studio and artifact handling. A browser can access the workspace while failing storage access.
7. Prepare packages/images in an approved build route; do not add broad GitHub/PyPI/internet exceptions to training jobs. FQDN outbound rules can introduce Azure Firewall charges.
8. For a restricted default Key Vault, current Azure ML guidance requires trusted Microsoft services bypass for service-side secret access even with private endpoints. Authentication/authorization still apply; document the exception.

Test DNS, private endpoint approval state, positive development reads, explicit denial of sealed reads, output writes, image pull and MLflow connectivity from the actual job. An ARM deployment or a successful `az ml workspace show` is not a data-plane connectivity test.

## 5. Repository, infrastructure and execution parameters

Proposed repository structure; these are files to implement, not files created by this planning task:

```text
msd-brain-azure-poc\
  infra\                 approved Bicep modules / parameter records
  azureml\
    compute\             cpu.yml / gpu.yml
    datastores\          development.yml / outputs.yml
    data\                dev-raw.yml / dev-preprocessed.yml
    environments\        runtime.yml
    jobs\                audit.yml / smoke.yml / predict.yml
    components\          validate / preprocess / train / predict / evaluate
    pipelines\           development.yml / inference.yml
  mri_poc\
    cli\                 executable module entry points
    data\                contracts, inventory, splitting, geometry
    models\              nnU-Net / MONAI adapters
    evaluation\          metrics, paired analysis, error accounting
    export\              mask, JSON, schema and volume validation
  tests\                 synthetic geometry / invalid-input / replay tests
  containers\            Dockerfile / requirements.lock / wheelhouse manifest
  .amlignore
  README.md
```

Implement Bicep modules for approved resource groups, workspace dependencies, client private connectivity, identities/roles, monitoring and conditional evaluation resources. Require an infrastructure `what-if` review, tagged inventory and explicit approval before apply. Do not generate an unreviewed all-services deployment or accept automatic deletion/replacement of shared resources.

Every resource/job must carry project, environment, owner, cost-centre and retention/expiry tags as applicable. Record Git commit, parameter-record hash, image digest and data hashes in each run.

`.amlignore` must exclude local MRI data, exports, credentials, virtual environments, caches, large checkpoints and session artifacts. CI checks the actual upload bundle. Do not use the surrounding `.MRI\Research` directory as `code`; create a dedicated implementation repository.

Example workspace YAML for a **new approved** workspace, after dependency IDs are resolved:

```yaml
$schema: https://azuremlschemas.azureedge.net/latest/workspace.schema.json
name: mlw-msd-brain-dev
resource_group: rg-msd-brain-dev
location: canadacentral
storage_account: APPROVED_DEFAULT_STORAGE_RESOURCE_ID
container_registry: APPROVED_ACR_RESOURCE_ID
key_vault: APPROVED_KEY_VAULT_RESOURCE_ID
application_insights: APPROVED_APP_INSIGHTS_RESOURCE_ID
public_network_access: Disabled
managed_network:
  isolation_mode: allow_only_approved_outbound
tags:
  project: msd-brain-poc
  environment: development
```

This YAML does not provision the client VNet, private DNS, private endpoint approvals or all custom outbound rules. Those remain infrastructure work packages. The implementation preflight rejects every unresolved `APPROVED_*` token before applying any configuration.

Use Windows PowerShell for the operator runbook. No persistent Azure defaults or blanket subscription switches are assumed. After authorized authentication, inspect the selected context and use explicit scopes:

```powershell
$SubscriptionId = '<approved-subscription-id>'
$ResourceGroup = '<approved-development-resource-group>'
$Workspace = '<approved-development-workspace>'
$Location = 'canadacentral'
az account show --query '{id:id,tenantId:tenantId}' --output json
az ml workspace show --subscription $SubscriptionId `
  --resource-group $ResourceGroup --name $Workspace
az ml compute list-sizes --subscription $SubscriptionId `
  --resource-group $ResourceGroup --workspace-name $Workspace `
  --location $Location
```

These read operations still require authorized credentials and have not been run. Before execution, install/update only missing or deliberately changed client tooling in the approved operator environment; pin the validated version rather than updating it mid-experiment.

## 6. Compute and container build plan

Example GPU cluster configuration for the priced candidate; execution approval, Azure ML availability and quota/capacity remain blockers:

```yaml
$schema: https://azuremlschemas.azureedge.net/latest/amlCompute.schema.json
name: gpu-dev
type: amlcompute
size: Standard_NC24ads_A100_v4
tier: dedicated
min_instances: 0
max_instances: 1
idle_time_before_scale_down: 120
ssh_public_access_enabled: false
identity:
  type: system_assigned
```

Create the pilot `cpu-dev` definition with approved `Standard_D4ds_v5` (not diskless D4s_v5). After B3, the priced extension candidate is a separately approved `cpu-dev-full` using `Standard_D8ds_v5`. Rebind implemented full-preprocessing job/component compute references to that target; the examples below remain pilot definitions, not a promise that a live cluster's VM size can be edited in place. Verify pilot outputs are durable before any authorized target retirement. After creation, obtain each principal ID, assign approved data roles and wait for propagation before a data smoke test.

`max_instances: 1` is per cluster, not a project-wide GPU limit. Serialize development/evaluation workloads through the approved submission queue; do not create an inference cluster that doubles the permitted concurrent GPU allocation.

### Runtime lock and build sequence

Choose a compatible Linux base image, Python candidate version and CUDA/PyTorch combination. Python 3.11 is a candidate, not a proven lock. Resolve the exact nnU-Net v2, MONAI and scientific-package versions in an isolated build/probe, then pin all direct/transitive packages and the resulting image digest.

The runtime includes PyTorch, nnunetv2, MONAI, nibabel, SimpleITK, numpy/scipy, pandas, the chosen metric libraries, `mlflow`, `azureml-mlflow` and contract validation libraries. The submission environment separately includes Azure CLI/`ml` or `azure-ai-ml`/`azure-identity`.

Build from an approved mirror/wheelhouse or a preassembled compatible image. Private ACR environment builds may require an approved image-build compute or connected CI runner. An environment asset referencing an image is not an image-build permission grant.

Illustrative Dockerfile structure:

```dockerfile
ARG BASE_IMAGE
FROM ${BASE_IMAGE}
COPY requirements.lock /opt/poc/requirements.lock
COPY wheelhouse /opt/poc/wheelhouse
RUN python -m pip install --no-index \
    --find-links=/opt/poc/wheelhouse \
    -r /opt/poc/requirements.lock
```

The Linux build syntax above is not a Windows shell command. The base must already be Azure ML-compatible and the offline wheelhouse complete for its Python/platform. Record package hashes, image scan results, CUDA requirements and build provenance.

Example environment asset after the image exists:

```yaml
$schema: https://azuremlschemas.azureedge.net/latest/environment.schema.json
name: msd-brain-runtime
version: '1'
image: APPROVED_ACR_IMAGE_DIGEST
os_type: linux
description: Pinned and smoke-tested MSD brain research runtime
```

Replace the image placeholder with the actual registry image reference pinned by `sha256` digest. No `latest` labels in primary experiment inputs. Validate CPU imports, CUDA visibility, one tensor operation, image/mask load, output write and MLflow before training.

## 7. Data acquisition, contracts and protected partitioning

### 7.1 Completed local evidence and scope

The pinned public Task01 release is downloaded under `Data\Raw\Task01_BrainTumour`.
The full local audit read all 750 images and 484 masks, including gzip EOF checks, and produced
`Data\Analysis\dataset_summary.json`, four CSVs, a detailed report and a reviewer preview.
No payload read failure, non-finite voxel, unsupported label or image-mask geometry mismatch was flagged.
All headers are RAS with 1 mm isotropic spacing; header agreement alone does not prove anatomical alignment.
The approximately 30.5-minute local audit is not nnU-Net preprocessing, training or inference timing.

| Verified release property | Actual value | Engineering consequence |
|---|---|---|
| Counts | 484 labeled training images/masks; 266 challenge-test images; 1,234 NIfTI files | Test references are absent; internal holdout comes from labeled release |
| Images | All (240, 240, 155, 4), float32 | Fourth axis is modalities, not time; convert explicitly |
| Masks | All (240, 240, 155), uint8; values 0/1/2/3 | Discrete labels, not ordinal intensities or channel indexes |
| Geometry | RAS headers; 1 mm spacing; matching image/mask affines | Validate world coordinates and anatomy again after conversion |
| Source stream | 7,608,266,240 archive bytes; 7,607,281,948 extracted bytes | Original archive was not retained; do not require an unpriced second full local copy |
| In-memory voxels | 111,457,152,000 total decoded payload bytes | Compressed download is not RAM/preprocessed footprint |
| One image tensor | 142,848,000 bytes / 136.2305 MiB at float32 | NiBabel get_fdata defaults to float64 unless explicitly controlled |
| Exact duplicates | Three pairs inside challenge-test images only; no exact train/test pair | Record groups; do not delete source files or count repeats as independent evidence |
| ET absence | 12 of 484 masks have no label 3 | Explicit empty-region metrics/false-positive-volume policy required |
| Complete-grid foreground | 1.157%, including outside-brain background | Not prevalence; background voxel accuracy is unsuitable |

Source: https://msd-for-monai.s3.us-west-2.amazonaws.com/Task01_BrainTumour.tar
with version `GGb3au0oJ_TTvN7jw0HE17RKvzVTFj0R`.
Local complete-stream SHA-256:
`d423911308d2ae5396d9c6bf4fad2b68cfde2dd09044269da9c0d639c22753c4`.
The multipart ETag is not MD5 and no independently published publisher SHA-256 was verified.
Keep the descriptor, pinned source/version, acquisition record and per-file hashes; local hashes establish consistency, not publisher authenticity.
CC-BY-SA 4.0 is the downloaded descriptor/registry license; review attribution/share-alike implications before redistribution.
Metadata/AppleDouble files remain preserved but excluded from image counts.

The acquisition used checked archive members and streamed extraction without retaining another full archive.
If institutional archival policy requires the original archive, approve reacquisition/storage separately.
Current C: free space was approximately 3.27 GB after acquisition; this shared machine is not suitable for a full local decoded/prepared copy.
Do not redownload, create an unbounded cache, remove unrelated files or stage the whole release as a training input.

### 7.2 Authoritative release-specific contracts

| Contract | Verified Task01 definition | Implementation check |
|---|---|---|
| Channel order | 0 FLAIR, 1 T1w, 2 t1gd/contrast-enhanced T1, 3 T2w | Reconcile dataset.json, fourth axis and converted suffixes |
| Integer labels | 0 background, 1 edema, 2 non-enhancing tumor, 3 enhancing tumor | Reject unexpected values; do not import another BraTS release's mapping |
| Regions | WT = 1/2/3; TC = 2/3; ET = 3 | Unit-test label 2 excluded from ET and label 3 included; verify hierarchy |
| Geometry/units | Native (240,240,155), matching affine, spatial units mm | Preserve source-world coordinates; invalid units block qualified mL |
| Eligibility | Four supported sequences, finite data, valid labels/geometry | Frozen accepted/excluded ledger; no silent repairs |
| Tensor adapter | NIfTI (X,Y,Z,C) to framework-declared (N,C,D,H,W) | Record axis permutation; no blind reshape or affine loss |

The critical label-2/3 reversal in prior plans is corrected here and in section 20.3.
This source contract takes precedence over generic BraTS conventions.
It does not authorize a silent remap of previously generated outputs.

### 7.3 Protected split, duplicates and clinical limits

The inventory records case ID, verified group ID if available, channel/source/mask hashes, dimensions,
affine/units, label values, QC state/reasons and partition. Do not infer patients from filenames.
No split is frozen yet. Proposed targets remain 339 train / 73 development-validation / 72 internal-test;
grouping and exclusions override counts. The cost model's 412 development case-equivalents are a planning quantity.
If patient provenance remains unverified, qualify all results as case-level and do not claim patient-independent validation.
Near-duplicate, longitudinal and site leakage remain unresolved despite the exact-hash check.

Materialize only admitted development objects for training/fingerprinting. Quarantine and sealed references remain steward/evaluator-only.
The probe uses about 16 train and 4 development-validation cases from frozen partitions, never the locked holdout.
Challenge-test QC does not authorize model selection, normalization fitting or tuning on those images.
Duplicate pairs are BRATS_549/550, BRATS_639/642 and BRATS_663/666; they were not removed.
If challenge-test images later support replay/description, group exact repeats and disclose the denominator.

All 484 labeled cases contain WT tumor. This is a segmentation/volume benchmark,
not evidence for general-population screening specificity, triage, normal-vs-abnormal performance or autonomous diagnosis.
Connected components, if later analyzed, are image-mask components, not automatically distinct lesions or patients.
No radiology reports or report-generation training pairs exist in this release.

### 7.4 Normalization, visualization and measurement gates

WT median volume is 94.2215 mL (range 7.285-318.345); TC 31.985 (0.094-133.750);
ET 14.9215 (0-116.726). These distributions and modality intensity summaries are already in the audit:
do not characterize them as missing or recalculate without a new question.
The full-grid zero fraction is about 83.9%; arbitrary MRI intensity means are not standardized physical units.

Freeze the pinned nnU-Net MRI normalization, nonzero-mask/cropping convention and inference transforms after the development probe.
For MONAI, specify the foreground/nonzero normalization mask and handling of zero variance before its run.
Any dataset-level statistics are fitted on training only; per-case image-only normalization may follow the frozen inference procedure.
Do not use reference tumor masks for inference cropping, intensity normalization or missing-sequence synthesis.
Percentile versus z-score decisions must be justified with development evidence, not test feedback.
Modality ablation/connected-component studies are optional later work, not added runs in this core budget.

After conversion, reopen each modality/mask and compare voxels/affines to the source; verify suffix ordering.
Inspect at least 20 representative admitted development cases in 3D Slicer with an imaging reviewer,
including small WT/TC, ET-empty and unusual-intensity cases. The existing preview is helpful but does not complete this gate.
Test inverse transforms using asymmetric synthetic objects and preserve source-grid labels/units.
Deterministic masks -> region volumes -> qualified structured JSON come first;
clinical-style report generation is outside this budget and requires a separate evidence/protocol decision.

## 8. Blob layout and Azure ML data assets

Keep versioned paths immutable by policy and hashes; registering an Azure ML asset does not make mutable Blob contents immutable. Changes produce a new object path, manifest and asset version.

```text
Quarantine boundary:
  task01\source-hash\extracted-release + descriptor + acquisition-record

Development boundary:
  task01\release-v1\split-v1\source-development
  task01\release-v1\split-v1\nnunet-development
  task01\release-v1\split-v1\preprocessed-v1
  manifests\contract-v1 + development-splits + QC-ledger
  runs\unique-run-id\checkpoint-package + outputs + resource-ledger

Evaluation boundary:
  task01\release-v1\split-v1\sealed-images-and-references
  freeze\approved-package-hashes
  results\evaluation-id\full-accounting + released-review-package
```

The tree uses Windows-style visual separators; actual Blob keys and Azure data URIs use the service's path syntax shown below. `release-v1` is a project acquisition version, not a claim about the publisher's release numbering. Store the complete-stream/per-file/plan hashes in its manifests and create new versioned paths for changes. Do not use account-level training grants that include quarantine/sealed objects.

Example credentialless development datastore:

```yaml
$schema: https://azuremlschemas.azureedge.net/latest/azureBlob.schema.json
name: msd_dev
type: azure_blob
account_name: APPROVED_DEVELOPMENT_STORAGE_ACCOUNT
container_name: development
description: Development-only MRI objects; no sealed references
```

Register an equivalent approved output datastore `msd_outputs`. Neither example includes account keys or SAS tokens. Test identity access before registering job inputs.

Example versioned data asset:

```yaml
$schema: https://azuremlschemas.azureedge.net/latest/data.schema.json
name: msd-brain-dev-preprocessed
version: '1'
type: uri_folder
path: azureml://datastores/msd_dev/paths/task01/release-v1/split-v1/preprocessed-v1/
description: Development-only preprocessed data and frozen split/plans
```

Use `uri_file` for a single contract/manifest JSON and `uri_folder` for a data tree. Prefer `download` to fast node-local storage for repeated nnU-Net training reads, subject to the disk probe. A `ro_mount` is useful for small checks but is not automatically optimal for repeated random-access training.

Avoid `direct` unless the implementation deliberately supplies identity-based access itself; it passes a URI, not local files. Raw MRI data is never uploaded by setting a local dataset path inside the code bundle.

## 9. Implementable component contracts

Build small CLI modules first, test locally on synthetic fixtures, then bind them to Azure command components. Each component has a documented schema, named output paths, explicit process exit behavior and an idempotency policy.

| Planned module | Input | Output and completion condition |
|---|---|---|
| `mri_poc.cli.audit` | Approved partition input and contract | Inventory, QC ledger, valid-case list; fatal contract errors stop the component |
| `mri_poc.cli.convert_msd` | Development 4D NIfTI and release labels | nnU-Net per-channel files/descriptor; source-equivalence checks pass |
| `mri_poc.cli.preprocess` | Development-only converted data, split | Frozen fingerprint, plans, preprocessed data, explicit split and preprocessing manifest |
| `mri_poc.cli.train_nnunet` | Preprocessed development asset, run config | Model package, learning evidence, metrics and resource ledger |
| `mri_poc.cli.train_monai` | Same real development cases, MONAI config | Comparator package and equivalent output contract; conditional |
| `mri_poc.cli.predict` | Cases without reference masks, pinned model/contract | Source-aligned masks, per-case JSON/status, timings; no test references needed |
| `mri_poc.cli.evaluate` | Frozen predictions plus references, only in evaluation boundary | All-accepted-case results, intervals, error ledger and analysis record |
| `mri_poc.cli.package_model` | Frozen model, plans, transforms, approval record | Hash-verified research model package ready for registration |
| `mri_poc.cli.reconcile` | Run/job/artifact and authorized billing records | Completion/resource ledger, residuals and retention inventory |

Case-level invalid input produces `abstained` or `failed` with a specific reason and null measurements. Infrastructure failures, inability to write the final ledger, invalid model package or dataset-wide contract violations cause a nonzero component exit and failed Azure job.

Do not broadly catch all exceptions and return success. A partially completed batch must disclose all expected case IDs and its failure count; pipeline success is not itself proof that every case succeeded.

Every job writes to a unique run/evaluation output prefix. At retry, compare prior completion manifests and hashes; never overwrite a sealed result or count a repeated successful export twice.

## 10. nnU-Net planning, training and checkpoint handling

Use a project dataset ID outside the reserved MSD IDs, for example `Dataset501_BrainTumourDev`. The original data remains Task01; the ID names the prepared internal development dataset.

The CPU preprocessing component prepares only development data:

1. Set `nnUNet_raw`, `nnUNet_preprocessed` and `nnUNet_results` within its job-specific writable working/output directories.
2. Verify the converted dataset and run fingerprint/planning for the admitted configuration.
3. Persist the selected plan and image/label contracts.
4. Write the approved `splits_final.json` into the prepared nnU-Net dataset output; record its hash.
5. Package the preprocessed arrays, required ground-truth validation assets, plans/fingerprint and split in one development-only versioned output.

Exclude all sealed images/references before fingerprinting or learning preprocessing statistics. Any validation data used during automatic planning is development data, not independent test evidence.

The trainer adapter materializes required data into node-local writable scratch; read-only mounted assets cannot be used as directories into which nnU-Net writes splits/caches. Avoid unbounded data duplication and measure unpacked-array/copy overhead before full runs.

The adapter invokes the pinned nnU-Net CLI using `subprocess.run(..., check=True)` or its tested API, propagates failures, and verifies the intended fold/configuration. The one-fold prototype requires explicit inference fold selection; default five-fold ensembling must not be requested.

Implement a separately named, versioned smoke trainer with deliberately few epochs/iterations and a validation-case cap. Record those reductions. It proves finite losses/weight changes and integration, not a completed standard nnU-Net training run. Full training uses the subsequently approved configuration and allowance.

Smoke mode must load the recorded 16-training/4-validation development subset manifest and verify its IDs against the frozen development partitions. It must not silently select the full cohort or sample new cases on every invocation.

Do not promise training convergence within a two-hour smoke timeout. Full-run timeout is derived from measured development timing and the approved envelope.

### Azure GPU smoke job example

The following assumes the planned adapter and versioned data/environment already exist:

```yaml
$schema: https://azuremlschemas.azureedge.net/latest/commandJob.schema.json
type: command
display_name: msd-brain-nnunet-smoke
experiment_name: msd-brain-capability
code: '..\..'
compute: azureml:gpu-dev
environment: azureml:msd-brain-runtime:1
identity:
  type: managed
limits:
  timeout: 7200
resources:
  instance_count: 1
  shm_size: 8g
inputs:
  data:
    type: uri_folder
    path: azureml:msd-brain-dev-preprocessed:1
    mode: download
outputs:
  model:
    type: uri_folder
    mode: rw_mount
command: >-
  python -m mri_poc.cli.train_nnunet
  --data "${{inputs.data}}" --output "${{outputs.model}}"
  --dataset-id 501 --configuration 3d_fullres --fold 0
  --mode smoke --seed 20261121
tags:
  project: msd-brain-poc
  gate: B2
```

The `code` path is relative to the proposed `azureml\jobs` YAML location on the Windows operator machine. Azure runs the command in a Linux container; input/output paths are resolved by Azure expressions, not Windows drive paths. Shared-memory size is a probe setting, not a substitute for node RAM.

The adapter writes checkpoints locally and publishes durable, hash-verified snapshots to the mounted output at declared intervals. Avoid training directly on a Blob-mounted checkpoint file. An `upload` output is delivered at job end and is not a guarantee that intermediate snapshots survive cancellation.

The standalone job examples omit explicit output paths, so Azure generates them in default workspace storage. Grant and test the required compute write access there and record those outputs in the resource inventory. The pipeline example explicitly uses `msd_outputs`; moving standalone outputs there requires an approved unique per-run path, not a reused fixed folder.

Test checkpoint restart on development data: architecture/configuration match, optimizer/scheduler state restoration where supported, split identity, new run identity and no duplicate progress accounting. Spot training is not admitted until this test passes.

The model package includes actual pinned-version checkpoint files, dataset/plan JSON, fold information, preprocessing/inverse-transform config, channel/label contract, runtime/image manifest, checksums and model card. A checkpoint alone is not deployable nnU-Net inference.

## 11. Pipeline wiring and experiment tracking

Build the project components as versioned command components with typed inputs/outputs and nonzero failure semantics. Registered component versions and their runtime dependencies must be fixed.

The development DAG is:

```text
audit -> convert -> preprocess -> train
                              -> development predict -> export/replay

Separate frozen evaluation DAG:
verified frozen models + sealed images -> predict
predictions + sealed references -> evaluate -> controlled release
```

Do not put the locked evaluation into an automatically rerunning development pipeline. Reference masks must never be an input to `predict`.

Use Azure pipeline `continue_on_step_failure: false` and express actual input/output dependencies. Set `force_rerun: true` for training or replay when the intent is to measure an actual execution rather than return cached output. Deterministic CPU preprocessing may be reused only with recorded hashes and reuse evidence.

Example two-step pipeline fragment referencing components that must first be implemented/registered:

```yaml
$schema: https://azuremlschemas.azureedge.net/latest/pipelineJob.schema.json
type: pipeline
display_name: msd-brain-development
experiment_name: msd-brain-capability
settings:
  continue_on_step_failure: false
  force_rerun: true
  default_datastore: azureml:msd_outputs
inputs:
  development:
    type: uri_folder
    path: azureml:msd-brain-dev-source:1
    mode: download
jobs:
  prepare:
    type: command
    component: azureml:msd-brain-prepare:1
    compute: azureml:cpu-dev
    identity:
      type: managed
    inputs:
      data: ${{parent.inputs.development}}
  train:
    type: command
    component: azureml:msd-brain-train-smoke:1
    compute: azureml:gpu-dev
    identity:
      type: managed
    inputs:
      data: ${{parent.jobs.prepare.outputs.preprocessed}}
```

Each child job fixes its identity and approved runtime limits; its registered component fixes the command, environment and declared ports. A `prepare` failure blocks `train` through the data dependency. This abbreviated pipeline does not silently register/evaluate/promote a model.

### MLflow fields

Azure command jobs automatically establish their tracking run. Use `mlflow` with `azureml-mlflow` to log into that run; do not inadvertently create unrelated nested runs or reset the injected tracking URI.

Log dataset/manifest/split hashes, Git commit, environment/image version, exact trainer/configuration, seed/fold, preprocessing/patch parameters, loss/validation curves, resource measurements, checkpoint hashes and output completion status.

Label patch-based training Dice separately from complete-case validation Dice. It is not the locked-test primary endpoint. Stream small metrics/manifests; retain large image/mask/checkpoint files in approved Blob outputs rather than duplicating the whole dataset as MLflow artifacts.

For MONAI, preserve the same cases and split but disclose differences in architecture, normalization, losses and region heads. Use a frozen hierarchy/reconstruction rule. This is a complete-pipeline comparison, not an architecture-only causal experiment.

## 12. Locked evaluation implementation

At B3, establish the independent evaluation boundary. Before its first invocation, the ML lead/evaluation owner approve the frozen data, model, environment, postprocessing, analysis and code hashes for both admitted arms.

The evaluator verifies the freeze record and denies arbitrary model/code substitutions. Evaluation-workspace job rights are withheld from training developers. A registry tag reading `approved` is descriptive metadata, not an authorization mechanism.

The prediction step receives sealed images, but not masks. The evaluation step separately receives predictions and references. It checks expected IDs, missing outputs, geometry, units and denominators before computing scores.

Primary accounting remains the reviewed protocol: per-subject mean WT Dice; MONAI minus nnU-Net contrast; 2,000 paired subject-clustered bootstrap replicates when grouping is verified. Case-level alternatives are explicitly qualified. One seed per arm does not characterize training-seed variability.

Prespecify region-level empty handling before freeze: reference/prediction both empty gives Dice 1; exactly one empty gives Dice 0. Report reference-empty and reference-nonempty ET strata separately and absent-reference false-positive volume; aggregate ET Dice alone can reward empty outputs. All 12 source ET-empty cases must be represented in the frozen eligibility/split ledger, not silently excluded. Surface distances are undefined when either surface is empty: record null plus explicit reason and denominators, and do not silently drop those cases into a success-shaped summary. Pin HD95/surface-Dice implementation, mm units and the approved NSD tolerance before B4; do not claim a single universal MSD/BraTS metric implementation. Accepted nonempty-WT execution failures remain WT Dice 0 in primary accounting.

Record a single authorized evaluation ID and release complete results, including negative outcomes. Retries for infrastructure errors are logged with exact scope and reason; they do not authorize model tuning or repeatedly peeking at test results.

B4 retains the proposed engineering screen: at least 95% accepted-case completion, no silent geometry errors and an owner-approved mean WT Dice target of 0.80, with uncertainty and secondary failures disclosed. These are not diagnostic or regulatory thresholds.

## 13. Prediction, measurement and batch service implementation

### Case contract and geometry restoration

For normal public-data replay, use a case folder/manifest containing original four-channel NIfTI plus channel/source metadata, without reference masks. Validate before segmentation. Reconstruct the output to the original source grid after all normalization, cropping, resampling and orientation transforms.

The adapter must test asymmetric synthetic objects to catch left/right reversal, source-world-coordinate shifts and failed crop inversion. Use nearest-neighbor interpolation for discrete masks; if inverse-transforming probabilities, freeze the probability interpolation and subsequent discretization.

Validate source shape, affine/units, integer map and `ET subset TC subset WT`. Compute mL only after these checks, using region voxels multiplied by the absolute determinant of the source affine's spatial 3x3 block, divided by 1000 when units are mm.

An empty predicted region is not an assertion that disease is absent. Unverifiable channel metadata, invalid geometry and output-write failures produce an explicit status with unavailable measurements.

### Prediction command-job example

```yaml
$schema: https://azuremlschemas.azureedge.net/latest/commandJob.schema.json
type: command
display_name: msd-brain-development-replay
code: '..\..'
compute: azureml:gpu-dev
environment: azureml:msd-brain-runtime:1
identity:
  type: managed
limits:
  timeout: 3600
inputs:
  cases:
    type: uri_folder
    path: azureml:msd-brain-dev-replay:1
    mode: download
  model:
    type: custom_model
    path: azureml:msd-brain-nnunet-research:1
outputs:
  results:
    type: uri_folder
    mode: rw_mount
command: >-
  python -m mri_poc.cli.predict
  --cases "${{inputs.cases}}" --model "${{inputs.model}}"
  --output "${{outputs.results}}" --research-only
```

Declare both cold job duration and warm model processing time. Start with serial cases and one loaded model to avoid doubling VRAM use with multiple GPU worker processes. On a repeated invocation, generate a new output prefix and reconcile case/hash identity.

Outputs are source-aligned masks, geometry records, per-case qualified JSON, a complete ledger and reviewer montages. Fields include schema/status, case/source hash, model/environment/freeze hashes, artifact references, predicted WT/TC/ET volumes, QC reasons and timings.

### Optional endpoint implementation

Once command/pipeline replay is reproducible, wrap the **inference-only** validate/predict/export DAG as a versioned pipeline component. Deploy it as a pipeline-component batch deployment under an Entra-authenticated batch endpoint. Fix the model version in the approved inference component/deployment; do not accept arbitrary model/artifact URIs from callers.

The endpoint is asynchronous: invocation returns a job, not a completed mask. The caller must track the job to terminal state and verify the output ledger. Constrain input datastore/path/model versions in the calling application.

Use the official batch-pipeline deployment pattern to register the component, create the endpoint, deploy the component with approved default compute, and invoke a valid case plus an invalid fixture. Inspect deployment version, identities, logs and result artifacts; `endpoint show` alone does not pass B5.

Prefer this pipeline approach to a raw file-level scoring deployment. If a model batch deployment is chosen later, package one complete case as a single supported input item; four independent modality files must not be treated as four patients. Its `init`/`run`, output artifacts, concurrency and retry semantics require separate testing.

No inference pipeline trains a model, reads test references, generates a diagnosis or triggers report generation.

## 14. Research registration, CI/CD and rollback

Register the frozen package as `custom_model` unless a genuine validated MLflow-model flavor is implemented. MLflow tracking does not automatically make arbitrary nnU-Net checkpoints an MLflow deployable model.

Capture the returned Azure model version and artifact URI. Keep development candidates, frozen evaluated models and research-approved deployment records distinct. Promotion requires an approval record and hash verification, not a mutable tag alone.

CI sequence:

1. Test synthetic data contracts, geometry, invalid-input handling, volumes/hierarchy and JSON schema.
2. Scan the source upload bundle for forbidden data/credentials and unresolved placeholders.
3. Parse YAML against pinned Azure schemas; verify project port bindings and asset references.
4. Build/scan/publish the approved runtime; capture image digest.
5. Run bounded CPU/data and GPU smoke jobs through an authorized private-network runner.
6. Compare replay artifacts against declared exact/numerical tolerances; require approval for promotion.

Use federated CI credentials where approved, not stored long-lived client secrets. A public hosted runner cannot be assumed to reach a private workspace/storage network. Use an approved connected runner and keep data outside GitHub.

Serialize actual GPU job lifetimes, not merely submission commands. A CI concurrency group that releases immediately after `job create` does not prevent Azure jobs overlapping. Wait for terminal job status before releasing the project submission slot.

Rollback means route subsequent research batch calls to a previously approved, pinned deployment/package, or disable invocation if none qualifies. Do not overwrite a model version or delete evidence. Pipeline predictions remain provisional and research-only.

## 15. Observability, cost controls and failure recovery

Monitor platform job states separately from case success. The operational ledger includes expected cases, final statuses, attempts/retries, model/source hashes, preprocessing/inference durations, artifacts and manual interventions.

Track node allocation duration, VRAM/RAM, local disk peak, output bytes, CPU time, uploaded checkpoints and network transfers. Azure billing can lag; compare available cost records to allocated resource measurements and disclose residuals.

| Failure | Required response | Retry/promotion boundary |
|---|---|---|
| Private DNS, endpoint approval or identity denial | Capture specific service/error; repair authorized connectivity/RBAC | Never enable public access or add storage keys as an automatic fallback |
| CUDA/runtime import failure | Fail probe; repair pinned image on development fixture | No full training before a passing replacement-image probe |
| OOM or local disk full | Stop; inspect batch/cache/worker/copy settings | Revised hardware or allowance requires approval |
| Corrupt/misaligned/missing channel | Abstain/fail with recorded case reason | No synthetic missing-channel fill for the primary protocol |
| Timeout/canceled training | Inspect durable checkpoint completeness and state | Resume only verified development run; no implicit extra budget |
| Output ledger/upload missing | Azure job fails qualification; preserve attempt record | Do not register/promote partial output as complete |
| Test-related model repair | Label post-test work exploratory | New independent evidence needed before confirmatory claims |

Define the initial allowance in billed **node-hours**, not only productive GPU hours. A VM can contain multiple GPUs; do not multiply a node-hour price by GPU count again. Include CPU jobs, probes, retries, allocated idle time, storage/disks, ACR, logs, private endpoints, firewall and network charges.

Do not reuse the Hippocampus plan's 20 GPU-node-hours as a Task01 full-training quote. Set the pilot allowance before B0 and the extension envelope only after measured timing. The example 7200/3600-second job timeouts bound those individual jobs, not the total project bill.

Use owner-approved alerts, for example at 75%, 90% and 100% of the allowance, together with bounded submissions, timeouts and a human stop decision. Alerts do not stop Azure consumption; charging can continue during cancellation/scale-down and for retained resources.

Publish three separate views: Azure cash estimate/available billing, measured training/development resource consumption, and batch cost per valid export including failures/retries. If valid-export count is zero, the unit cost is undefined. Report labor separately or within a declared fully loaded boundary.

No automatic GPU escalation, spot-to-dedicated fallback, cross-region move, commitment purchase or budget increase.

### 15.1 Downloaded-data budget and current approval boundary

**Conditional private-Azure allocation: CAD 1,250 for the four-week pilot; CAD 4,000 for all twelve weeks, including the pilot.** Release only the pilot initially; the remaining CAD 2,750 requires B3 approval. The same-A100-SKU adverse-price/rework envelope remains **CAD 5,500 total**, not an additional allocation or a universal hardware-fallback allowance. All forecasts include 30% contingency once and exclude taxes, staff/reviewer time, paid support and institutional overhead.

The revised private base is **CAD 739.39 pilot / CAD 2,513.88 total**.
High forecasts are **CAD 1,038.07 / CAD 3,745.63**.
The full same-A100-SKU adverse-price/high-rework result is **CAD 5,476.80**.
Reserves therefore remain unchanged, but that last scenario leaves only
**CAD 23.20** below its rounded envelope.
These are scenarios, not actual spend or confidence intervals. A CPU-disk correction offsets most storage savings.

**Boundary:** incremental Azure cash forecast in CAD, Canada Central, 28/84 calendar days. The total includes the pilot once.
Local download/audit is already complete and outside this incremental cloud forecast; this is not a zero labor/electricity/opportunity-cost claim.
No unawarded sponsorship, free tier, discount or credit is deducted. All prior plans and ledgers remain unchanged.
The controlling arithmetic and source records are in `MSD_BrainTumour_Spot_Cost_Model_v2_2026-11-22.json`.

### Evidence and corrected assumptions

| Evidence status | Known or assumed | Decision consequence |
|---|---|---|
| Measured locally | 750 images, 484 masks; 7,607,281,948 extracted bytes; 111,457,152,000 decoded voxel bytes | Raw download size is not RAM or prepared storage |
| Measured locally | Geometry/read checks passed; 3 test duplicate pairs; 12 ET-empty masks | Prespecify duplicate and absent-region accounting |
| Reference price | 34 previous Azure rates refreshed unchanged on 2026-11-22; two disk-equipped CPU meters added | Not a contract, quote, capacity or invoice |
| Planning assumption | 20 pilot / 412 development case-equivalents; prepared versions, checkpoints and output buffers | Replace with actual split and pipeline footprints at B1/B3 |
| Planning assumption | Pilot 20 / total 128 original base GPU-hours, plus explicit Spot rework/recovery | No runtime savings inferred from compressed input size |
| Unknown | Actual GPU allocation, scratch mount, peak RAM/VRAM, full-run time and segmentation quality | Training execution remains conditional |
| Unknown | Patient/site groups, near duplicates, private inventory/customer terms and billing units | No patient-independent or actual-cost claim |

| Meter / candidate | CAD reference rate | Interpretation |
|---|---|---|
| A100 NC24ads_A100_v4 dedicated | 6.1877 / node-hour | Capacity and AmlCompute scratch unverified |
| A100 Spot | 1.1435 / node-hour | Variable price/availability; restart qualification required |
| D4ds_v5 pilot CPU | 0.3537 / node-hour | 4 vCPU, 16 GiB RAM, 150 GiB temporary disk |
| D8ds_v5 extension CPU | 0.7075 / node-hour | 8 vCPU, 32 GiB RAM, 300 GiB temporary disk |
| NC8 T4 dedicated / Spot | 1.1707 / 0.3486 | 16 GB VRAM; unchanged-plan probe before any selection |
| NC40ads_H100_v5 dedicated | 12.0582 / node-hour | Counterfactual stress, not an approved substitute |
| Hot LRS Blob capacity | 0.0281 / GB-month | Retained capacity, not input transfer size |

The old D4s_v5 CPU price (CAD 0.3004/hour) described a VM **without local temporary storage**.
Price pilot preprocessing at D4ds_v5 and the post-B3 extension at D8ds_v5, retaining the original CPU-hour counts.
For the base total: `32 x 0.3537 + (128 - 32) x 0.7075 = CAD 79.2384`.
This includes pilot CPU once; it does not assume the larger CPU halves preprocessing time.
Both CPU choices remain subject to quota, AmlCompute support, observed memory and available scratch.

### Data-aware retained storage and scratch

The measured compressed labeled release is **4,767,585,290 bytes**, including masks.
The full release is **7.607281948 decimal GB**; the archive stream was **7,608,266,240 bytes** and was not retained as another local copy.
No automatic second-archive charge is inserted. Retaining/reacquiring an archive requires an explicit policy and incremental storage/transfer update.

A full-grid prepared-case reference is `240 x 240 x 155 x (4 x 4 + 2) = 160,704,000 bytes`:
four float32 modalities plus an int16 target allowance.
Actual nnU-Net data after cropping, padding, dtype selection, compression and unpacking is **not yet measured**.
The 20/412 case-equivalent references are **3.21408 / 66.210048 GB**, not outputs observed from a preprocessing job.

| Retained capacity allowance, decimal GB | Pilot base | Twelve-week base |
|---|---|---|
| Quarantine source, measured extracted bytes | 7.607 | 7.607 |
| Partition source bytes, conservative cohort bound | 0.269 | 4.768 |
| Converted lossless-channel copies, unmeasured allowance | 0.538 | 9.535 |
| Prepared-data full-grid equivalents, unmeasured allowance | 6.428 | 132.420 |
| Baseline checkpoint and model versions, distinct from Spot extras | 25.000 | 50.000 |
| Masks, montages and qualified metadata allowance | 2.000 | 10.000 |
| Baseline allowance before Spot extras | 41.843 | 214.330 |
| Distinct incremental Spot checkpoint allowance | 50.000 | 100.000 |
| Combined retained-capacity allowance | 91.843 | 314.330 |

Quarantine retains the full public source under steward-only access. The full partition/converted-source bound reserves labeled-source bytes
even though only the admitted development split is materialized for training. It does not authorize sealed-data access.
Pilot source copies use 20 times the maximum compressed training-image plus maximum-mask bound.
Low/base/high converted-copy factors are 1/2/3; prepared full-grid equivalents are 1/2/4.
Baseline model/checkpoint allowances are 10/25/50 GB pilot and 25/50/100 GB total; output allowances are 1/2/5 and 5/10/20 GB.
The separate Spot allowance is 25/50/100 and 50/100/200 GB, **beyond** baseline retained generations; it is not the same checkpoint charged twice.
These are conservative capacity allowances retained throughout each forecast period, not measured averages or a claim that all copies sit on node-local disk together.
Any realized compression/lifecycle credit needs measured bytes, retention dates and owner approval.

Capacity arithmetic uses `bytes / 1e9` GB conservatively against the published GB meter; physical filesystem sizing uses `bytes / 2^30` GiB.
Confirm the account's billing-unit convention before invoice reconciliation.
Blob cost is `retained capacity x (days x 24 / 730) x 0.0281`.
Changing the raw-input size does not establish transaction, checkpoint-traffic or log volume, so those conservative allowances remain unchanged.

| Working-set reference, not a measurement | Pilot GB | Extension GB |
|---|---|---|
| One prepared full-grid equivalent | 3.214 | 66.210 |
| CPU scratch with 25% headroom | 41.562 | 277.797 |
| GPU scratch incl. 50 GB workspace and 25% headroom | 104.062 | 340.297 |

Scratch reference: `(3 x prepared full-grid bytes + full-source byte allowance + 16 GB other work) x 1.25`;
GPU adds 50 GB checkpoint/reconstruction/upload workspace before headroom.
Using the full-source byte count is a **capacity bound only**, never permission to stage quarantine/sealed data on a training node.
These are probe starting floors, not guaranteed peak working sets or RAM requirements.
The A100 documentation distinguishes **64 GiB temporary disk** from separate NVMe capacity.
Do not assume `/tmp` uses the advertised NVMe. Verify an approved writable mount, filesystem free bytes, container visibility,
peak simultaneous copies, output upload duplication and durable checkpoint paths.
Do not format/attach disks from a training container or invent unsupported AmlCompute settings.
If an adequate scratch path is unavailable, **STOP and reprice** the supported design.
The miscellaneous platform buffer is not an itemized compute OS/managed-disk quote; inventory those costs before B0 and reprice uncovered charges.

### Reconciled component forecast

| Base component, CAD | Four-week private pilot | Total twelve-week private |
|---|---|---|
| GPU: protected work, Spot rework and recovery | 98.06 | 385.67 |
| Staged disk-equipped CPU | 11.32 | 79.24 |
| Blob capacity and operations, including Spot extras | 3.29 | 31.10 |
| Logs and retention, including access/recovery | 36.26 | 95.47 |
| Phase-staged private endpoints | 112.90 | 489.22 |
| Private data traffic and paid internet egress | 12.06 | 40.21 |
| Private DNS, scheduled VPN and retained VPN IP | 108.98 | 227.87 |
| Premium registry | 65.51 | 196.52 |
| Private access VMs/disks and NAT/retained IP/traffic | 70.39 | 238.47 |
| Disk/build/vault/diagnostics buffer, not disk inventory | 50.00 | 150.00 |
| Subtotal | 568.76 | 1,933.75 |
| 30% contingency, once | 170.63 | 580.13 |
| Total including contingency | 739.39 | 2,513.88 |

| Change versus prior Spot base, CAD | Pilot | Twelve weeks |
|---|---|---|
| Previous base forecast | 742.49 | 2,479.58 |
| Disk-equipped CPU change, before contingency | 1.71 | 40.79 |
| Retained-capacity change, before contingency | -4.09 | -14.41 |
| Net change, including contingency | -3.10 | 34.29 |
| Revised base forecast | 739.39 | 2,513.88 |

Rounded rows may differ by one cent from the unrounded totals. The JSON preserves Decimal values and a disclosed sub-cent
arithmetic carry residual when bridging the prior ledger; it is not an unexplained billing residual.
Thirty percent contingency is added once after component reconciliation.
GPU node prices already include their host CPU/RAM: do not charge those CPU cores a second time.
Premium ACR included image storage is not charged again.

### Comparable network profiles

**Four-week pilot**

| Cost boundary | Low CAD | Base CAD | High CAD | Spot reserve | A100 adverse envelope |
|---|---|---|---|---|---|
| Compatible funded private infrastructure | 172.07 | 314.48 | 593.05 | 750 | 1,000 |
| New managed-DNS private design | 926.14 | 1,068.55 | 1,347.13 | 1,500 | 1,750 |
| Private VM/DNS, continuous VPN | 713.93 | 868.16 | 1,166.84 | 1,250 | 1,500 |
| Private VM/DNS, scheduled VPN | 585.16 | 739.39 | 1,038.07 | 1,250 | 1,250 |
| Public-data-only, separate approval | 127.25 | 264.59 | 527.85 | 750 | 750 |

**Total twelve weeks, including pilot**

| Cost boundary | Low CAD | Base CAD | High CAD | Spot reserve | A100 adverse envelope |
|---|---|---|---|---|---|
| Compatible funded private infrastructure | 718.68 | 1,237.81 | 2,404.02 | 2,500 | 4,500 |
| New managed-DNS private design | 3,078.74 | 3,597.87 | 4,764.09 | 5,000 | 6,500 |
| Private VM/DNS, continuous VPN | 2,473.63 | 3,028.95 | 4,260.70 | 4,500 | 6,000 |
| Private VM/DNS, scheduled VPN | 1,958.55 | 2,513.88 | 3,745.63 | 4,000 | 5,500 |
| Public-data-only, separate approval | 484.98 | 977.12 | 2,069.99 | 2,500 | 4,000 |

The public profile changes the approved network boundary; it is **not** private-security-equivalent or adopted automatically.
Funded shared infrastructure is not free in a fully loaded allocation.
All five profiles retain the same scientific workload and data controls.
Pilot reserves round the high forecast to CAD 250; total reserves to CAD 500.

**No-Spot-experiment dedicated alternatives**, with the corrected CPU/storage quantities and original dedicated GPU-hour assumptions:

| Cost boundary, no previous Spot expenditure | Pilot reserve CAD | Twelve-week reserve CAD |
|---|---|---|
| Compatible funded private infrastructure | 750 | 3,500 |
| New managed-DNS private design | 1,500 | 6,000 |
| Private VM/DNS, continuous VPN | 1,250 | 5,500 |
| Private VM/DNS, scheduled VPN | 1,250 | 5,000 |
| Public-data-only, separate approval | 750 | 3,500 |

These compare a decision taken **before** any Spot spending. If a recovery test/Spot attempt already occurred,
preserve its sunk charges and recalculate remaining work; do not pretend a switch erases them.
The selected private dedicated reserve is CAD 1,250 /
CAD 5,000, not an automatic fallback.

### GPU runtime, capacity and substitution risk

The original base pilot still assumes 4 probe + 8 smoke + 4 validation/replay + 4 retry/idle hours.
The base full workload is that 20-hour pilot + 48 nnU-Net + 32 MONAI + 12 evaluation/replay + 16 additional retry/idle.
Spot moves 8 pilot smoke hours and 80 full-run training hours: **88 productive hours total**,
with 25% rework making 110 billed Spot hours, plus 40 protected dedicated hours and **one** additional 2-hour recovery-test allocation.
Low/base/high rework stays 10%/25%/50%; deliberate recovery-test allowances stay 1/2/4 hours, included once across the total.
No five-fold CV, sweep, extra seed or additional full run per arm is included.

| Full-run runtime multiplier, not a benchmark | Spot billed training h incl. pilot/rework | Private total CAD |
|---|---|---|
| 1x | 110 | 2,513.88 |
| 2x | 210 | 2,662.53 |
| 4x | 410 | 2,959.84 |

This sensitivity scales only the admitted nnU-Net/MONAI full-training durations, holding CPU, storage, access calendar,
evaluation, logs and price assumptions fixed. It is not a complete upper bound if those quantities also grow.
The 1/2/4x rows retain one full run per arm, not 1/2/4 repeated studies.
Capacity waits and interruption wall time may invalidate the calendar even if estimated cash fits.
The base 4x training-only scenario bills 410 Spot hours; a longer/high-rework path needs a separate deadline check.

The current nnU-Net trainer source exposes defaults of **1,000 epochs, 250 training and 50 validation iterations per epoch**.
If that pinned configuration is retained, the assumed 48-hour nnU-Net run requires an average below
**0.6912 seconds per training iteration before validation, loading, checkpoints, startup and all other work**.
This is a feasibility ceiling, **not a measured throughput result**. Benchmark representative timed steps and extrapolate the complete run before B3.
If reduced training exposure is proposed, version and justify it as a different experiment; never relabel a smoke trainer as full convergence.

Azure's A100 page states net-new NC capacity is deployed for the **NCads_H100_v5** series.
An A100 rate therefore does not demonstrate available capacity or quota.
Holding the high scenario's billed hours/rework constant but charging **dedicated H100** gives
**CAD 8,132.61 total**,
rounded to a **CAD 8,500 scenario envelope**.
The analogous pilot stress is CAD 1,592.29.
This is neither a speed claim, an H100 Spot quote nor an approved purchase.
The CAD 5,500 envelope covers the same-A100-SKU stress only. New hardware, storage attachment, region or security topology needs a fresh quote, unchanged-plan probe and approval.

### Access lifetimes, controls and authorization

Private lifetimes remain: 12 endpoints in days 1-28 and 20 in days 29-84; VPN provisioned 14 pilot/28 total days;
NAT, retained IPs and Premium ACR remain calendar-billed across 28/84 days.
Runner CPU, retained OS disks, DNS, audit logs, operations and bidirectional processing allowances remain itemized in the ledger.
A disconnected VPN is still billed; scheduled savings require approved deletion/recreation of the specifically named dedicated gateway.
NAT is not a firewall. Managed outbound isolation is not workstation inbound connectivity.
An approved new Standard Firewall adds the existing separate **CAD 1,750 pilot / CAD 5,000 total** allowance:
the operating private-Azure reserve becomes **CAD 3,000 / CAD 9,000**, not CAD 4,000 with free inspection.
Any multiple/new inspection/routing resources need separate pricing. Basic Firewall is a different approval-gated architecture, not an automatic cheaper substitution.

B0: verify actual inventory, customer rates, quota/capacity, residency, access owner and approved budget.
B1/week 3: measure converted/prepared storage, workers/RAM, scratch mount and peak, GPU VRAM and complete throughput.
B2/week 4: demonstrate source-grid mask/measurement JSON and explicit failures; qualify interruption/recovery if Spot is proposed.
B3: approve the remaining CAD 2,750 only after measured remaining-work and calendar/cost checks; otherwise close the pilot.
No upload, rental, account inspection, provisioning, external hosting or GPU job is authorized by this document.
Budget alerts are not hard caps; enforce owner-approved bounded submissions, global GPU serialization, attempt ledger, timeout and human stop decisions.
After day 84, retained disks/Blob/registry/endpoints/NAT/IP/logs still need an approved retention allowance.
Cost per successful export remains **undefined** until accepted exports exist; no clinical value or actual savings have been measured.

### 15.5 Comprehensive practical optimization inventory

The following 36 methods cover the relevant cost surface; this is not a claim that every conceivable optimization has been proven. "Already controlled" means its avoided cost is **not a new deduction** from v1. "Benchmark" has no guaranteed savings in the revised reserve.

| ID | Network/platform method | Evidence, acceptance and tradeoff | Budget treatment |
|---|---|---|---|
| O01 | Reuse approved landing zone, VPN, private DNS and Premium ACR | Confirm capacity, roles, residency and incremental/allocated cost boundary | Existing profile; already a v1 alternative |
| O02 | Replace dedicated client Private Resolver with private VM forwarding | Microsoft documents both patterns; name a patch/DNS owner and test real client resolution | Modeled, conditional |
| O03 | Provision VPN only for research access windows | Gateway billing follows provisioning, not connected minutes; rebuild only a dedicated named gateway | Modeled, conditional; no continuous workstation access |
| O04 | Stage evaluation resources after B3 | Preserve protected roles; no evaluation job submission from development | Modeled phase correction |
| O05 | Remove duplicate endpoints/zones only after topology audit | Required managed/client endpoints and reachable DNS records are not duplicates | No assumed extra count reduction |
| O06 | Use pinned/offline artifacts instead of new broad outbound FQDN rules | FQDN rules create a paid Azure ML Firewall; retain required egress/security controls | Already assumed in v1; no second saving |
| O07 | Basic versus Standard Firewall if a new firewall is necessary | Network owner must approve inspection/features; data-processing rates differ | Separate conditional adder, not primary saving |
| O08 | Right-size VPN/Bastion/runner connectivity to operator need | Check authentication, supported SKU, client routes, availability and service lifetimes | Benchmark/approval; no unverified free Bastion assumption |
| O09 | Reuse approved egress/DNS proxy where reachable | A managed-ML firewall is not automatically reachable from the client VNet; NAT is not a security policy | No duplicate egress charge; verify before credit |

| ID | Compute/runtime method | Evidence, acceptance and tradeoff | Budget treatment |
|---|---|---|---|
| O10 | Right-size training to NC8/NC16 T4 instead of A100 | Same frozen plan, cases, updates and quality; measure memory, scratch and cost per accepted run | Benchmark; no primary GPU discount |
| O11 | Use Spot for restartable training only | Current Azure ML low_priority uses Spot, not legacy fixed discounts; rate/capacity can change | Snapshot scenario only |
| O12 | Zero minimum nodes and tuned idle delay | Include cold starts; original 0-1 clusters and 120-second idle setting already control idle allocation | Already controlled; no repeated credit |
| O13 | Serverless per-job compute where compatible | Microsoft states same billing/quota model as AmlCompute; specify SKU/count to prevent auto-selection/concurrency surprises | Operational alternative, not inherently cheaper |
| O14 | CPU/small T4 for QC, reconstruction or frozen inference | Verify memory, device support, runtime, output tolerance and source geometry; never run CPU-heavy setup on paid A100 by default | Benchmark; CPU preprocessing already priced |
| O15 | Mixed precision and Tensor Core-compatible execution | PyTorch documents AMP; nnU-Net may already use it. T4 lacks some A100 capabilities | Check pinned implementation; no generic 2-3x credit |
| O16 | Tune augmentation workers, prefetch, pinned memory and cache | Profile GPU starvation and CPU/RAM; match worker counts to host, not an A100 recipe on NC8 | Benchmark end-to-end |
| O17 | Compilation, kernels, channels-last and inference batching | Include compile/warmup and verify numeric/geometry tolerances; batching must not exceed memory | Benchmark; no synthetic throughput claim |
| O18 | Parallelism, multi-GPU, MIG or GPU sharing | Communication/interference and isolation can defeat savings; one-GPU protocol is unchanged | Not adopted; requires separate scope/capacity approval |

| ID | Data/experiment method | Evidence, acceptance and tradeoff | Budget treatment |
|---|---|---|---|
| O19 | Cache deterministic conversion/preprocessing by content/config hash | Reuse only matching inputs/environment; never replace a required clean replay or mix protected data | Benchmark; no optimistic hour deduction |
| O20 | Use measured local SSD/NVMe or bounded Blob caches | Count bytes, unpacking, checkpoints and upload duplication; protect durable outputs | Benchmark I/O and fit |
| O21 | Lossless compression and bounded output retention | Preserve NIfTI affine/units, label integers, evidence and approved safety copies | No lossy image/label compression |
| O22 | Keep active training data Hot; tier only genuinely cold retained objects | Cool minimum 30 days, Cold 90, Archive 180 plus retrieval/early-deletion fees | Tier savings not assumed for active pilot data |
| O23 | Avoid redundant full softmax arrays/copies where protocol permits | Required reconstruction/evaluation artifacts must remain; quantify reads/writes and safety-copy growth | Benchmark output footprint |
| O24 | Freeze one configuration/seed and use prespecified development stopping | Do not stop based on locked-test results, remove required training exposure or claim early smoke as full validation | One run/arm already assumed; no sweep savings double-count |

| ID | Observability/operations method | Evidence, acceptance and tradeoff | Budget treatment |
|---|---|---|---|
| O25 | Send required detailed experiment records to durable artifacts, not duplicated high-volume Analytics logs | Preserve security, failure, access and provenance logs; use measured billable volumes | No audit suppression |
| O26 | Right-size log table plans, collection rules and retention | Basic/Auxiliary plans have query/alert tradeoffs; do not shorten institutional retention without approval | Benchmark; retain conservative paid Analytics forecast |
| O27 | Deduplicate retries and validate checkpoint/resume | Fail explicitly; immutable published snapshots include optimizer/scaler/RNG state as applicable | Generic retries already modeled; Spot adds separate rework |
| O28 | Scoped admission, timeout, ownership and resource-expiry checks | Alerts/one node are not monetary caps; failed deployments and retained disks/endpoints still bill | Already controlled; verify enforcement and cleanup |

| ID | Commercial/placement method | Evidence, acceptance and tradeoff | Budget treatment |
|---|---|---|---|
| O29 | Research/student/nonprofit credits or approved agreements | Obtain eligibility, permitted GPU SKUs, quota, expiry and actual CAD credit balance | Zero credit assumed; reduces cash, not workload economics |
| O30 | Existing reservations/savings-plan benefits | Allocate actual eligible shared benefit; new one/three-year commitments mismatch a twelve-week PoC | Do not buy a new commitment for this pilot |
| O31 | Basic/shared registry or curated environment | Private Link requires Premium ACR; curated/public images need approved egress and reproducible versions | Basic only in separately approved public profile |
| O32 | Same-region placement and minimal transfers | Canada Central is already selected; USD/US-region headline prices are not equivalent Canadian private deployment | Already controlled; no unapproved regional move |

| ID | Scope/alternative method | Evidence, acceptance and tradeoff | Budget treatment |
|---|---|---|---|
| O33 | Stop at the vertical slice if B3 fails | Publish negative outcomes and retain evidence; do not spend the extension merely to meet the calendar | Staged release, not a promised full-study discount |
| O34 | Public-data-only network for this dataset | Formal security/network approval; never reuse automatically for hospital data | Separate current Spot CAD 750 / 2,500; no-Spot CAD 750 / 3,500 alternative |
| O35 | Existing on-premises GPU, hybrid training or external free GPU services | Include equipment/opportunity/operations cost, governance and changed Azure capability claim | Different execution scope; no primary cloud credit |
| O36 | Pretrained/distilled/quantized model, LoRA or smaller cohort/task | Pretraining may contain BraTS/MSD cases; changed architecture/cohort/clinical claim requires a separate study | Not a free optimization of the current baseline; LLM token caching/RAG not applicable |

### 15.6 GPU and recovery qualification

Use the same frozen plan/cases/batches for any hardware comparison.
Record at least two cold/warm timing repeats, allocated duration, peak VRAM/RAM/disk, loader stalls,
startup, checkpoint uploads and inference source-geometry tolerance.
Compare end-to-end cost per accepted run at the same quality/exposure/deadline, not hourly rate alone.
T4/H100 and third-party rates remain benchmark candidates, not budget deductions.

Microsoft's Azure ML low-priority/Spot transition documented in v3 remains the execution reference;
refresh applicable Spot semantics and regional meters before any job.
Do not use a legacy Low Priority price, promise a Batch maximum-price cap or assume future capacity.
Before admission, deliberately interrupt one development job and verify checkpoint optimizer/scaler/RNG state as applicable,
resume latency, last published-step loss, failed upload/write behavior and complete attempt accounting.
Publish durable snapshots atomically; temporary/NVMe disk is not checkpoint durability.
Keep reference access and locked evaluation dedicated unless separately validated/approved.
No automatic Spot-to-dedicated fallback or unlimited retries; price/rework/deadline changes require a stop/reapproval.

### 15.7 Spending and fully loaded decision controls

Actual allocation, failed attempts, cancellation lag and retained-resource charges remain observable after a job ends.
Apply one project-wide admission ledger across pilot/full/evaluation clusters and workspaces:
one authorized GPU allocation at a time, bounded node-hours/attempts/timeouts, owner alerts and explicit stop decisions.
Maximum scenario hours are not spending authorization.
Only the signed B0/B3 record selects a profile, actual GPU/CPU and monetary allowance.

The private-runner/DNS option adds administration/rebuild/patch/security work.
Compare its fully loaded labor/opportunity cost with managed DNS and existing institutional services;
a lower Azure bill is not automatically lower total project cost.
No concrete staff rate or labor saving is claimed.
At day 84 verify zero allocated nodes and explicitly list retained Blob/disks/registry/endpoints/NAT/IP/logs.
Close only specifically authorized project resources; never remove shared resources or required evidence.

## 16. Verification matrix and evidence package

| Verification | Required evidence | Capability it establishes |
|---|---|---|
| Workspace/data-plane access | Actual job can read approved dev input, write output, pull image and log metrics | Authorized Azure execution path |
| Holdout isolation | Dev identity/submitter denied sealed reads/evaluation invocation | Tested boundary, subject to privileged-admin trust assumptions |
| Channel/label conversion | Descriptor plus source-to-split voxel/geometry checks | Correct Task01 representation |
| Training smoke | Finite loss, changed weights, checkpoint reload and logs | Training code executes; not generalization |
| Inverse transforms | Asymmetric fixture world-coordinate and source-grid checks | Export geometry correctness for tested transforms |
| Qualified export | Schema, mask-derived volume/hierarchy and complete failure ledger | Stable research output contract |
| Frozen comparison | Approved hashes, same test IDs, full failures and paired analysis | Exploratory internal benchmark evidence |
| Clean replay | Actual rerun, not cached output; declared artifact tolerance | Reproducibility for the tested package |
| Batch endpoint, if admitted | Invocation/job completion for valid and invalid fixtures | Managed asynchronous deployment works for tested cases |
| GC hosted inference (optional) | Valid + invalid fixture invocations on GC with complete outputs and explicit failure; output matches Azure replay within declared tolerance | Portability outside Azure for tested cases; not clinical or benchmark evidence |
| Closeout | Zero allocated compute verified; retained-resource and billing records | Operational closure, not zero remaining storage/platform charges |

Retain an execution parameter record, approved infrastructure inventory, role/network evidence, data/label/split manifests, image/environment lock, job commands/IDs, checkpoints, full metric/error ledgers, masks/JSON fixtures, model card, approvals and cost/retention record.

Classify results separately as engineering demonstrated/not demonstrated, benchmark target met/not met, Azure replay demonstrated/not demonstrated, and clinical/local transfer not evaluated.

## 17. Operator execution sequence

Run only after files/modules, approved inputs and named authorities exist. Every `create`, `upload`, `invoke`, `cancel` or role change is an explicit operational action, not part of this document-writing task.

1. Complete B0: resolve parameters, approve package/network/budget, inspect any existing shared resources.
2. Apply reviewed infrastructure with a scoped plan; establish inbound DNS/connectivity and approved outbound/identity access.
3. Verify the existing local provenance/hashes, complete steward visual/group/split review, and materialize only authorized development/sealed objects; do not repeat the download by default.
4. Build the pinned runtime and register approved datastores, compute and versioned data/environment assets.
5. Execute CPU conversion/preprocessing and GPU smoke; stop on contract/resource errors.
6. Execute the development-case predict/export/Slicer demonstration; decide B3 before larger training.
7. Train admitted pipelines, freeze both packages/analysis and run the controlled evaluation.
8. Register the accepted research package, reproduce the batch job and optionally deploy the inference-only endpoint.
9. Reconcile resources/evidence; verify scale-down and approved retention.

After approved compute and identity/network setup, register implemented datastore/environment/data definitions with explicit scope:

```powershell
$Scope = @('--subscription', $SubscriptionId,
  '--resource-group', $ResourceGroup, '--workspace-name', $Workspace)
az ml datastore create --file '.\azureml\datastores\development.yml' @Scope
if ($LASTEXITCODE -ne 0) { throw 'Datastore registration failed.' }
az ml environment create --file '.\azureml\environments\runtime.yml' @Scope
if ($LASTEXITCODE -ne 0) { throw 'Environment registration failed.' }
az ml data create --file '.\azureml\data\dev-preprocessed.yml' @Scope
if ($LASTEXITCODE -ne 0) { throw 'Data registration failed.' }
```

Register other declared assets/components the same way after their files and output contracts exist. An asset registration must not be treated as evidence that its paths are reachable from compute.

For a verified, approved local model package obtained through the authorized artifact route:

```powershell
az ml model create --name msd-brain-nnunet-research --version 1 `
  --type custom_model --path '.\approved-model-package' @Scope
if ($LASTEXITCODE -ne 0) { throw 'Model registration failed.' }
```

The example version is illustrative: use a new version for each frozen package and never overwrite an existing evaluated version. Record the returned artifact/model identity and the package hashes.

Example future job submission/inspection/cancellation, with explicit workspace scope:

```powershell
$JobId = az ml job create --file '.\azureml\jobs\smoke.yml' `
  --subscription $SubscriptionId --resource-group $ResourceGroup `
  --workspace-name $Workspace --query name --output tsv
if ($LASTEXITCODE -ne 0) { throw 'Azure job submission failed.' }
az ml job show --name $JobId --subscription $SubscriptionId `
  --resource-group $ResourceGroup --workspace-name $Workspace
az ml job stream --name $JobId --subscription $SubscriptionId `
  --resource-group $ResourceGroup --workspace-name $Workspace
```

Inspect the final job state and output completion manifest; streaming logs alone does not prove successful export. Record a returned job ID before retrying a submission with an uncertain outcome.

If an authorized operator needs to cancel that specific job:

```powershell
az ml job cancel --name $JobId --subscription $SubscriptionId `
  --resource-group $ResourceGroup --workspace-name $Workspace
```

Cancellation is not immediate deallocation or a billing cap. Inspect terminal state, durable checkpoint/output state and the actual cluster allocation afterward.

## 18. Complete 12-week schedule

This is the reviewed relative schedule with Azure-specific work packages. Dates begin only after access, staff and pilot approval; delayed private connectivity or GPU availability moves the schedule.

| Week | Technical work | Exit evidence / gate | Owner |
|---|---|---|---|
| 1 | Parameters, resource/network design, scoped identity and budget approval | B0 execution record and infrastructure approval | Azure owner + PI |
| 2 | Private/data-plane checks, verify local provenance, grouped split and conversion | B1 manifests, sealed boundary and visual/geometry tests | Data engineer + network owner |
| 3 | Runtime build/lock, CPU plans, GPU probes and portable case contracts | Working image, split/plans, measured probe, offline contract tests | ML engineer |
| 4 | Development case inference, source mask/JSON/Slicer and optional Spot recovery qualification; optional GC-1 plumbing test, only if GC terms received | B2 vertical slice; B3 extension and recovery admission | ML lead + Azure owner |
| 5 | Admitted nnU-Net training and durable checkpoint publication | Versioned run/checkpoints; no locked feedback | ML engineer |
| 6 | Development validation, baseline freeze, MONAI adapter | Baseline package and comparator specification | ML lead |
| 7 | Conditional MONAI training/selection within allowance | Comparator and resource ledger | ML engineer |
| 8 | Freeze model/image pair, code/data/analysis and isolated scorer; authorize evaluator | Signed freeze, reference isolation and evaluation permissions | Evaluation owner |
| 9 | Separate frozen prediction/evaluation and complete release | B4 full results, intervals and failures | Evaluation owner |
| 10 | Descriptive error review, volumes/schema/model-card checks | Qualified review/export package | Imaging reviewer + engineer |
| 11 | Clean Azure replay; optional endpoint or approved public-fixture GC adapter; GC-3 private algorithm + collaborator viewer review | B5 actual replay; external access only if separately approved | MLOps engineer |
| 12 | Usage reconciliation, allocated-node check, archive/retention | Capability decision and operational closeout | Azure owner + PI |

If B3 is declined, close out after the core demonstration with explicit capability limits. Do not compress evaluation or use private data to compensate for a failed public-data benchmark.

## 19. Closeout and next-programme boundary

Inspect specific project jobs/clusters and halt only authorized project activity. Never delete a shared workspace/resource group or broadly purge storage as a cost-control shortcut.

Verify cluster minimums/allocation, cancel remaining approved project submissions, remove only specifically approved disposable resources, and record retained storage, registry, private endpoints, logs and associated continuing charges.

Set explicit retention/lifecycle policies after the steward's approval. Retain evidence even if the model fails; archive/deleting an Azure asset record is not proof its underlying blobs were deleted.

Local DICOM work requires a separate protocol: ethics/privacy authorization, series selection, de-identification, registration/conversion, PACS coordinate validation, local expert masks and report references, and independent local evaluation. This public runbook does not authorize any of it or demonstrate clinical readiness.

## 20. Grand Challenge-informed portable inference and evaluation

### 20.1 Review outcome: reuse patterns, not the entire platform

The reviewed repository is `DIAGNijmegen/rse-grand-challenge`, main commit **9d6895e6480637eefb55404504086b78990909a8**, dated November 19, 2026; the repository was not archived when checked November 21. Its Apache-2.0 license covers the platform code, not every model, dataset, viewer dependency or hosted-service arrangement.

Canonical files inspected include `README.md`, `app/docs/architecture.rst`, `app/docs/evaluation.rst`, `app/grandchallenge/components/models.py` and `docker-compose.yml`. The README distinguishes Archives, Reader Studies, Challenges and Algorithms. Architecture documentation describes a Django monolith with independently scalable asynchronous processing; component source validates typed interfaces/relative paths and records per-invocation time, GPU and main-memory requirements.

The root Compose file is a **development/test environment**, with local service endpoints, debugging, ephemeral database storage and an I/O-copy test executor. It is not a production Azure deployment or an operational medical-inference template. Do not copy it into our private landing zone. Self-hosting the full application would add web/database/queue/storage/viewer operations and a separate cost/security programme.

Our minimum implementation remains Azure ML command jobs, Blob storage, pinned models and local Slicer review. Adopt the following engineering patterns without adding a Django portal, Kubernetes, paid challenge or online diagnostic service.

| Verified Grand Challenge pattern | Improvement to this runbook | Scope decision |
|---|---|---|
| Typed input/output sockets and validated relative paths | Explicit case schemas, unique modality paths and checked output contracts | Core Azure engineering |
| Isolated algorithm runtime with model package separated from image | Shared inference core, immutable image/model pair and offline compatibility tests | Core packaging; hosted adapter optional |
| Separate evaluation container and protected reference data | Independently built scorer with a sealed reference mount and controlled results release | Strengthens sections 12 and 14 |
| Per-invocation resource limits, statuses and runtime metrics | Readiness, admission, completion and release recorded separately | Core operational ledger |
| Regular versus educational Reader Studies | Keep blinded reference annotation separate from training-feedback interfaces | Future institutional programme |
| New invoke/batch mode and manual submission review | Optional model reuse only after state-isolation tests; explicit job admission | No automatic cost or scope expansion |

### 20.2 One inference implementation, two adapters

Refactor the proposed `mri_poc.cli.predict` implementation around a backend-neutral inference core, not two independent pipelines:

```text
Approved raw case -> validated case contract -> frozen inference core
    -> preprocessing -> selected nnU-Net fold or admitted MONAI package
    -> inverse transforms -> source-grid segmentation + measurements + status

Azure adapter:
    declared Azure ML inputs/outputs -> same core -> artifact qualification
    -> platform-managed upload + external tracking/reconciliation

Optional Grand Challenge adapter:
    /health + /invoke -> socket/inputs.json mapping -> same core
    -> /output -> platform-controlled results collection

Separate scorer:
    qualified prediction artifacts + sealed references
    -> frozen metrics + complete failure ledger -> approved results release
```

Proposed additional files in the future implementation repository are `src\mri_poc\inference\core.py`, `src\mri_poc\inference\contracts.py`, `src\mri_poc\adapters\grand_challenge.py`, `containers\inference.Dockerfile`, `containers\evaluation.Dockerfile` and focused contract tests. These are specifications, not code created or executed by this document revision.

The core must not access Azure/AWS APIs, MLflow servers, PACS, reports or the network. Azure inputs are staged through declared job assets, and platform/artifact tracking remains outside the core. **Do not require nested Docker or a host Docker socket inside an Azure ML job.** A locally tested network-disabled container and the hosted Grand Challenge runtime are separate from Azure's approved service-connectivity requirements; local offline tests do not prove equivalent Azure network isolation.

Keep the training image separate where appropriate: inference must not train, tune, download weights, install packages or discover a new model version. Track an immutable pairing of image digest, model-package digest, contract version, source commit and runtime compatibility record.

### 20.3 Case, socket and geometry contract

Retain the verified Task01 source contract: **FLAIR, T1w, t1gd/contrast-enhanced T1, T2w** and labels **0 background, 1 edema, 2 non-enhancing tumor, 3 enhancing tumor**. **WT = 1|2|3, TC = 2|3, ET = 3**. The external adapter must test both label-2 and label-3 fixtures; no implicit BraTS2021 remapping or metadata-only relabeling.

The canonical internal case manifest records case ID, input hashes, modality identity/order, source shape, spatial affine and units, source filenames, conversion/inverse-transform history and contract version. It contains no report, reference mask or patient identifier.

For an optional Grand Challenge integration, propose four distinct image sockets with paths such as `images/brain-flair`, `images/brain-t1w`, `images/brain-t1gd` and `images/brain-t2w`. These names are **proposals**, not claims that those sockets already exist on the platform. Request task-appropriate sockets or adapt to the approved phase's actual starter kit.

Within the hosted Linux container, inputs are under `/input`, model artifacts under `/opt/ml/model`, scratch under `/tmp`, and outputs under `/output`. Local repository/operator paths remain Windows-style. Select exactly one supported image per required socket, handle platform-generated filenames, and reject missing/duplicate/unknown inputs. Do not use a hard-coded filename or silently choose the first of several files.

If the platform represents input images as MHA, split the source 4D NIfTI into verified 3D modalities and preserve source metadata in the approved contract. Test NIfTI RAS versus ITK LPS conventions, spacing/origin/direction, asymmetric landmarks and conversion round trips. **Do not substitute identity geometry, interpolate labels unnecessarily or describe conversion as registration.**

Outputs are a source-aligned integer segmentation and structured measurements/status, using unique approved output sockets. Geometry must be validated before volume calculation using the source affine determinant and verified millimeter units. A successful image import or rendered overlay is not proof of geometric fidelity.

For invalid input, the core reports `abstained` or `failed` with a specific reason and null measurements. If a hosted interface requires a segmentation, abstention is a failed invocation rather than a successful zero-valued mask. Emit an explicit API failure/nonzero CLI outcome; never convert missing data into a "normal" result.

### 20.4 Container qualification and current invoke protocol

Current Grand Challenge build/test documentation specifies a container-local HTTP lifecycle: `GET /health` returns 200 only after initialization, and `POST /invoke` returns 201 after processing the staged inputs. The image carries `org.grand-challenge.api-method="invoke"`. This is an internal hosted-runtime protocol, **not** a proposal for a public Azure online endpoint.

The model is loaded once by `init_model()`; `run(model)` processes each admitted case. The starter kit's `inputs.json` describes the active sockets. Azure may continue using the CLI wrapper around the same core. Use the current phase-specific starter kit rather than transplanting an unrelated example.

Grand Challenge runtime documentation requires a non-root user, no network access, read-only `/input`, writable `/tmp` and `/output`, and no persistent resources preinstalled into `/tmp`. Its documented GPU choices are T4 with 16 GB VRAM or A10G with 24 GB VRAM; GPU access must be enabled for the organization/challenge. System-memory reservations and shared-memory limits also apply.

The site currently documents host NVIDIA driver 570 and CUDA 12.8. A build tutorial gives a particular PyTorch/CUDA image example. Treat these as time-sensitive compatibility inputs, **not permission to overwrite our pinned training environment or assume that a host kernel driver is bundled in the image**. Qualify the exact container CUDA/runtime combination on the actual target.

Our initial 80 GB A100 plan cannot be assumed to fit the hosted GPUs. Test the frozen inference configuration's VRAM, main memory, scratch size and runtime on a qualified smaller GPU. If it does not fit, stop the hosted integration or approve a separately scoped change; do not silently shrink resolution, patch coverage, ensemble policy or model.

Separate model weights from the runtime where useful. Record both immutable hashes, require matching plans/fold/transform files, and reject partial packages. A model update still requires a new freeze/approval record even when it does not rebuild the image.

#### Measured compatibility evidence (pilot, 2026-11-23/24)

- Tesla T4, CUDA 11.8; `3d_fullres` patch 128³, batch 2.
- Peak VRAM: 4.765 GiB allocated / 6.371 GiB reserved, within the documented GC T4 (16 GB) and A10G (24 GB) VRAM capacities. This is Azure pilot evidence, not GC-hosted qualification or a confirmed GPU allocation.
- Training step: 0.611 s warm (Azure T4 Spot). GC inference time per case is **NOT yet measured**; take the pilot predict job's per-case timings when available as an Azure baseline, not a GC-hosted measurement.
- The PyTorch 2.7.1 scheduler fix lives in the project trainer subclass, not installed nnU-Net; record it in the GC image manifest/model card.

### 20.5 Independent evaluator and publication limits

Create an inference image with **no test reference masks** and a separate scorer image whose dependencies, metrics code and analysis configuration are frozen. On Azure, prefer sealed reference data mounted only for the evaluation identity; do not put references into a widely pullable shared registry image.

The legacy repository evaluation documentation describes `/input` predictions and `/output/metrics.json`, with per-case and aggregate results. Current hosted documentation also allows separately uploaded references at `/opt/ml/input/data/ground_truth`. Follow the current starter-kit contract for a hosted phase; these paths are not interchangeable Azure asset bindings.

The scorer validates expected IDs, duplicate/missing predictions, source geometry and label contract before scoring. Preserve section 12's primary endpoint, failure-as-zero accounting for accepted nonempty-WT cases, paired comparison and 2,000 clustered bootstrap replicates when grouping is verified. Report every admitted case, status, metric eligibility and aggregate denominator. Nonfinite JSON values are not valid results.

Grand Challenge explicitly says challenge ground truth belongs with the evaluation method, **not in an Archive**. Do not publish sealed references, evaluator image layers, raw logs or detailed test feedback to developers. A hosting provider's ability to run private data is not a substitute for the project's authorized evaluation boundary.

MSD's labeled release is public. An internal held-out partition supports our controlled research protocol, but its masks are not genuinely secret from public challenge participants. Do not present a new MSD-based leaderboard as an unseen, cheating-resistant clinical benchmark. A competitive hidden-test challenge requires a separately governed reference dataset and protocol.

Reference annotation for a later local MRI programme uses a blinded Regular Reader Study, independent annotation and adjudication with versioned exports. Educational studies intentionally reveal feedback and should not supply the locked reference-standard workflow. Reader-study software does not establish diagnostic truth or clinical effectiveness.

### 20.6 Reuse, batching and admission are explicit gates

The general algorithm tutorial still describes one case per invocation. The November 13, 2026 cycle report introduces **challenge batch mode**, with multiple cases sharing one initialized process, requiring closed logs and support enablement. These are different scopes, not permission to assume all algorithms now accept arbitrary batches.

Start with one case per invocation. Before model reuse or hosted batch mode, test A-B-A repetitions, reversed case order, scratch/output cleanup, immutable model state, absence of per-case adaptive updates, and equivalence to isolated invocation within prespecified tolerances. Measure cold-start/model-load overhead and peak memory. No batch savings are deducted from the budget until measured.

The same cycle report adds manual challenge submission admission; auto-evaluation is on by default. For any approved challenge, turn automatic evaluation off when a human budget/quality gate is required, and reject with a recorded reason. In our Azure design, retain the independent submission queue and one-GPU lifetime lock; a UI permission, HTTP acceptance or job ID is not completed inference.

Use an idempotency key over contract, model/image pair, input hashes, case ID and evaluation phase. Separate admitted, queued, running, terminal process outcome, validated artifacts and released results. Successful process exit or HTTP 201 without the required qualified artifacts cannot be promoted.

### 20.7 Added acceptance tests and calendar alignment

These tests strengthen the existing CI sequence; they do not substitute for real training, clinical validation or Azure replay:

| Check | Required observation | Owner |
|---|---|---|
| One valid asymmetric four-channel fixture | Correct modality mapping and source-grid restoration; known measurement/hierarchy | Imaging/ML engineer |
| Missing/duplicate channel and unexpected interface | Explicit failed/abstained status; no synthetic channel fill or successful empty mask | ML engineer |
| Unknown model hash, absent plans/fold or incomplete package | Initialization fails; no readiness or alternative-model fallback | MLOps engineer |
| Offline, non-root and read-only-input test | No download/runtime network dependence; only declared outputs/scratch written | Platform engineer |
| Randomized socket filenames and MHA/NIfTI round trip | Correct source mapping without hard-coded IDs or RAS/LPS reversal | Imaging engineer |
| Scorer fixtures with missing/failed cases | Prespecified denominators and failure accounting, valid finite metrics JSON | Evaluation owner |
| A-B-A and reversed-order replay | No cross-case state contamination or stale output | ML engineer |
| Approval/identity tests | Development cannot obtain references or invoke arbitrary evaluator identity | Platform/evaluation owners |
| Completed job with absent/corrupt output | Fails qualification; no promotion, normal claim or duplicated success | MLOps engineer |

Section 18 remains the **controlling scientific calendar**: runtime/contracts in week 3, vertical slice and optional Spot recovery admission in week 4, freeze in week 8, locked evaluation in week 9, descriptive review in week 10, and replay in week 11. The Spot addendum's grouped cost/recovery schedule does not authorize moving or repeating locked evaluation in weeks 10-11.

Optional Grand Challenge demonstration is considered only after a stable, approved package, using a small approved **development/public fixture subset**, never the sealed test cohort. Optional hosting effort and charges are not a new deduction from existing Azure forecasts; obtain a separate allowance or prove it fits the already approved replay budget.

### 20.8 Grand Challenge adoption timeline and gates

GC hosting, algorithm-creation permission, credits and GPU access remain unconfirmed until a written GC support reply exists. Community registration alone does not authorize an upload or establish verified-user credit eligibility. GC-1 and GC-3 require written algorithm-creation permission, GPU enablement and credit terms before external use.

| Gate | Earliest timing | Use | Entry conditions |
|---|---|---|---|
| GC-0 | Now | Community membership; read current starter kit; track support reply | No uploads |
| GC-1 (optional) | After pilot B2 passes (end of week 4) | Plumbing test: pilot model on 1–2 public dev-validation cases | Written GC reply granting algorithm-creation permission and GPU enablement, with credit terms; GC-ready container passes section 20.7 tests offline |
| GC-2 | Week 8 freeze | None (evaluation stays in Azure) | — |
| GC-3 (main) | Week 11 | Private algorithm for the frozen model; collaborator review in the viewer | B4 complete; frozen model/image pair; container passes 20.7; licence review done |

- **Data:** Only public MSD dev/train fixtures. Never sealed locked-test cases, never `imagesTs` used for tuning, never local/hospital data. CC-BY-SA attribution/share-alike must be reviewed before upload.
- **Evaluation:** Azure remains the authoritative evaluator; GC outputs are descriptive review only.
- **Credits:** Published baseline: 1,000/month for verified users, ≥20 per invocation → at most ~50 invocations/month; MRI jobs may cost more. Credits are platform units, not CAD or GPU-hours. Project eligibility, allocation and resource-specific credit terms remain unconfirmed pending the written GC reply.
- **Budget:** No GC credit, sponsorship or AWS amount is deducted from the Azure forecast.
- **Stop rule:** If GC permission/GPU terms are not received in writing by week 10, drop GC-3 and record it as not demonstrated.

## 21. Grand Challenge access and AWS sponsorship decision path

### 21.1 Three distinct funding/access routes

The Grand Challenge homepage explicitly identifies AWS as a platform sponsor. This establishes sponsorship **of Grand Challenge**, not an award, free AWS account balance, unlimited training capacity or grant entitlement for our project.

| Route | Verified published position | Decision for this project |
|---|---|---|
| Hosted algorithm creation and try-out | FAQ says free, with algorithm-creation permission through an organization or support | Worth requesting for a small frozen inference demonstration |
| Hosted algorithm invocation credits | Verified users receive 1,000 credits/month; each outside-challenge invocation costs at least 20 | Capacity is limited and resource-dependent; GPU enablement separate |
| Reader Study | Users outside an organization need a quote based on storage/readers/cases/time | Optional later; no assumption that algorithm credits pay reader-study costs |
| Organize a new Grand Challenge | EUR 6,000 non-refundable base contribution, including at most EUR 1,000 compute/storage | Do not add to this low-cost pilot without distinct funding |
| Academic platform partnership | Hosting page invites discussion with institutions/research groups | Negotiation opportunity, not a documented waiver or award |
| AWS Cloud Credit for Research | Eligible graduate students can request up to the published $5,000 cap; faculty/staff awards uncapped | Best documented route for training compute in an eligible AWS account |

The invocation credits are platform units, **not dollars or GPU-hours**. At the minimum 20-credit rate, 1,000 credits permits at most 50 invocations in a month; a resource-heavy MRI job permits fewer. Do not assume rollover, particular GPU availability or a fixed runtime from that arithmetic.

Free algorithm hosting/try-out does not demonstrate an unrestricted service for multi-hour foundation-model or nnU-Net training. Ask support about our exact use and limits; keep training on approved Azure or separately priced AWS jobs unless written terms permit an alternative.

Hosting a challenge requires an algorithm-based final phase and on-platform evaluation. The base fee applies per edition; additional compute/storage capacity is agreed separately, actual charges are rounded to EUR 250 increments, and invoice budgets default to five-year expiry. These organizational costs are not paid automatically by AWS sponsorship of the platform. Do not assume personal AWS promotional credits can pay a third-party EUR hosting invoice.

### 21.2 Grand Challenge inquiry sent; response/access unconfirmed

Support inquiry sent; user registered as community member on 2026-11-24; no written reply on algorithm permission, GPU enablement or credits yet. That user-reported correspondence does not establish a support reply, institutional affiliation verification, algorithm permission, GPU enablement, credits or sponsorship award. No account change, hosted upload or publication was performed by this revision. Track the written response and verify terms before external use; do not resend automatically.

Provide a prospective description: a research-only, reproducible MSD Task01 segmentation inference package, with a small approved public development subset, no patient reports, no clinical decisions and no claim of a working trained model before validation. Explain that full-platform challenge hosting is not the initial request.

Ask for written answers about:

1. Eligibility for organization membership or standalone algorithm-creation permission.
2. T4/A10G enablement, available RAM/scratch, per-case timeout and startup limits.
3. Exact invocation-credit consumption for our measured resource profile and monthly replenishment/expiry.
4. Whether an academic partnership can support bounded inference/evaluation, and which charges remain payable.
5. Image/model size limits, supported image formats, socket approval and current invoke starter kit.
6. Data location, processing agreement, retention/deletion, private access and publication/default visibility.

Do not infer Canadian residency, HIPAA/PHIPA approval or independent security certification from an AWS logo or the platform's self-reported security measures. Uploaded data must be anonymous under the site's stated policy, and license/institutional approval remains our responsibility. Local clinical data stays out of the optional hosted demonstration.

### 21.3 Direct AWS research-credit route

The official programme supports finite cloud proof-of-concept/benchmark projects, repeatable shareable solutions and workshops. It excludes general lab operations and ongoing research funding. Eligibility includes full-time faculty/research staff or graduate/postgraduate/PhD students at accredited research institutions; an institution-issued email is required. Our eligibility has **not** been verified.

Having an AWS account, as the user reported, satisfies only one prerequisite. Confirm its billing-plan eligibility, approved ownership and institution authorization. The application page states that Free Tier accounts are ineligible for promotional credits from February 16, 2026; do not upgrade a plan or submit account details without approval.

The student cap is advertised as **$5,000 in AWS promotional credit**; do not equate it to CAD 5,000 or promise an award. Confirm the award currency, service eligibility and account application. The programme supports credited EC2 on-demand and Spot usage. Credit is valid for one year after application to the account or until consumed; upfront fees are excluded by the published application terms.

Published review estimates conflict: programme page **90-120 days**, application page **30-60 days**. Plan for the longer period and confirm with **aws-research-credit@amazon.com**. The twelve-week technical schedule must not depend on a rapid award.

Prepare, but do not submit without PI approval, this evidence packet:

| Packet item | Required contents / owner |
|---|---|
| Finite research question | Matched, reproducible public-MRI segmentation and checkpoint/recovery benchmark; PI |
| Approved public data | MSD source/license, exact cohort/grouping/partition and no-report scope; data steward |
| AWS workload and account eligibility | Region, actual quota, instance/AZ candidates, checkpoint storage and controls; AWS owner |
| Complete requested-service budget | EC2 or SageMaker rate channel, CPU, S3/EBS, registry, logs, network, retries and contingency; budget owner |
| Milestones and measurable output | Baseline, matched quality/geometry evidence, recovery audit and negative-results reporting; ML lead |
| Sharing plan | Approved code, portable containers, schemas, model card and tutorial; no sealed references or unauthorized weights/data |
| Award conditions and fallback | Currency, expiry, covered services, net cash exposure and no-award/delay path; PI/budget owner |

Describe Grand Challenge compatibility as a reusable dissemination/evaluation output, not evidence that Grand Challenge or AWS has endorsed the project. Obtain permission before naming a partner relationship.

The previously calculated AWS figures are raw EC2 training-only sensitivity scenarios. They are not a complete sponsorship request or SageMaker managed-training budget. Price the full approved AWS design before choosing a requested credit amount.

### 21.4 Budget and execution decision

The controlling revision is `MSD_BrainTumour_Spot_Budget_Addendum_v2_2026-11-22.md` and `MSD_BrainTumour_Spot_Cost_Model_v2_2026-11-22.json`.
Private Azure remains CAD 1,250 pilot / CAD 4,000 total operating reserve;
the CAD 5,500 same-A100-SKU stress envelope is not an H100 fallback guarantee.
No-Spot dedicated reserves are CAD 1,250 / CAD 5,000 if selected before any Spot experiment.
Retain sunk charges when changing execution path. A required new Standard Firewall adds CAD 1,750 / CAD 5,000.
No Grand Challenge credits, AWS grant or free third-party GPU allocation is deducted.

The support inquiry is already sent. Complete the local/Azure package, obtain written external terms if useful,
prepare an eligible AWS request only after a complete matched AWS budget, and benchmark before any approved change.
If terms/funding/capacity are unavailable, report the limitation and close within the approved stage.
No cloud provisioning, sponsorship acceptance, account-plan change, upload or clinical deployment is authorized here.

## 22. Official references and verification status

Microsoft documentation inspected November 21, 2026. The live `latest` schemas are design references; snapshot matching schemas and the exact client versions at execution. Existing official Task01/nnU-Net/MONAI sources and methodology are listed in the controlling capability plan.

1. Microsoft. *Workspace YAML schema*. https://learn.microsoft.com/en-us/azure/machine-learning/reference-yaml-workspace?view=azureml-api-2
2. Microsoft. *Managed virtual network isolation*. https://learn.microsoft.com/en-us/azure/machine-learning/how-to-managed-network?view=azureml-api-2
3. Microsoft. *Compute cluster YAML schema*. https://learn.microsoft.com/en-us/azure/machine-learning/reference-yaml-compute-aml?view=azureml-api-2
4. Microsoft. *Use datastores*. https://learn.microsoft.com/en-us/azure/machine-learning/how-to-datastore?view=azureml-api-2
5. Microsoft. *Data YAML schema*. https://learn.microsoft.com/en-us/azure/machine-learning/reference-yaml-data?view=azureml-api-2
6. Microsoft. *Environment YAML schema*. https://learn.microsoft.com/en-us/azure/machine-learning/reference-yaml-environment?view=azureml-api-2
7. Microsoft. *Command job YAML schema*. https://learn.microsoft.com/en-us/azure/machine-learning/reference-yaml-job-command?view=azureml-api-2
8. Microsoft. *Pipeline job YAML schema*. https://learn.microsoft.com/en-us/azure/machine-learning/reference-yaml-job-pipeline?view=azureml-api-2
9. Microsoft. *Log metrics, parameters, and files with MLflow*. https://learn.microsoft.com/en-us/azure/machine-learning/how-to-log-view-metrics?view=azureml-api-2
10. Microsoft. *Model YAML schema*. https://learn.microsoft.com/en-us/azure/machine-learning/reference-yaml-model?view=azureml-api-2
11. Microsoft. *Deploy pipelines with batch endpoints*. https://learn.microsoft.com/en-us/azure/machine-learning/how-to-use-batch-pipeline-deployments?view=azureml-api-2
12. Microsoft. *Deploy models for scoring in batch endpoints*. https://learn.microsoft.com/en-us/azure/machine-learning/how-to-use-batch-model-deployments?view=azureml-api-2
13. Microsoft. *Create and manage budgets*. https://learn.microsoft.com/en-us/azure/cost-management-billing/costs/tutorial-acm-create-budgets
14. Microsoft. *Azure Retail Prices overview*. https://learn.microsoft.com/en-us/rest/api/cost-management/retail-prices/azure-retail-prices
15. Microsoft. *Azure Retail Prices API*, queried with CAD and Consumption filters. https://prices.azure.com/api/retail/prices
16. Microsoft. *NC_A100_v4 size series*. https://learn.microsoft.com/en-us/azure/virtual-machines/sizes/gpu-accelerated/nca100v4-series
17. Microsoft. *Azure Private Link pricing*. https://azure.microsoft.com/en-us/pricing/details/private-link/
18. Microsoft. *Azure DNS pricing*. https://azure.microsoft.com/en-us/pricing/details/dns/
19. Microsoft. *Azure Container Registry pricing*. https://azure.microsoft.com/en-us/pricing/details/container-registry/
20. Microsoft. *Azure Firewall pricing*. https://azure.microsoft.com/en-us/pricing/details/azure-firewall/
21. Microsoft. *Manage and optimize costs for Azure Machine Learning*. https://learn.microsoft.com/en-us/azure/machine-learning/how-to-manage-optimize-cost?view=azureml-api-2
22. Microsoft. *Private Endpoint DNS integration scenarios*. https://learn.microsoft.com/en-us/azure/private-link/private-endpoint-dns-integration
23. Microsoft. *Run scripts in a Linux VM using action Run Commands*. https://learn.microsoft.com/en-us/azure/virtual-machines/linux/run-command
24. Microsoft. *Default outbound access in Azure*. https://learn.microsoft.com/en-us/azure/virtual-network/ip-services/default-outbound-access
25. Microsoft. *Azure NAT Gateway pricing*. https://azure.microsoft.com/en-us/pricing/details/azure-nat-gateway/
26. Microsoft. *NCasT4_v3 size series*. https://learn.microsoft.com/en-us/azure/virtual-machines/sizes/gpu-accelerated/ncast4v3-series
27. MIC-DKFZ. *nnU-Net installation instructions and hardware requirements*. https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/installation_instructions.md
28. MIC-DKFZ. *nnU-Net consolidated installation and setup*. https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/getting-started/installation-and-setup.md
29. PyTorch. *Automatic Mixed Precision recipe*. https://docs.pytorch.org/tutorials/recipes/recipes/amp_recipe.html
30. Microsoft. *Blob access tiers*. https://learn.microsoft.com/en-us/azure/storage/blobs/access-tiers-overview
31. Microsoft. *Azure Monitor Logs cost calculations and options*. https://learn.microsoft.com/en-us/azure/azure-monitor/logs/cost-logs
32. Microsoft. *Set up Private Link for Azure Container Registry*. https://learn.microsoft.com/en-us/azure/container-registry/container-registry-private-endpoints
33. Microsoft. *What are savings plans?* https://learn.microsoft.com/en-us/azure/cost-management-billing/savings-plan/savings-plan-overview
34. Microsoft. *Model training on serverless compute*. https://learn.microsoft.com/en-us/azure/machine-learning/how-to-use-serverless-compute?view=azureml-api-2
35. Microsoft. *VPN Gateway pricing*. https://azure.microsoft.com/en-us/pricing/details/vpn-gateway/
36. Microsoft. *NVadsA10_v5 size series*. https://learn.microsoft.com/en-us/azure/virtual-machines/sizes/gpu-accelerated/nvadsa10v5-series

**Known:** locally measured release counts, geometry/voxel integrity, source hashes, labels, duplicates, ET absence, volume/intensity distributions, and refreshed CAD rates with deterministic forecasts. **Unknown:** patient/site/longitudinal grouping, clinical annotation validity, approved cloud inventory/customer terms, allocatable GPU, visible scratch mount/peak, preprocessing and training runtime, inference VRAM, segmentation quality and actual billing. Local audit is not cloud execution, clinical validation or measured GPU performance.


### Additional official sources inspected November 21, 2026

**Repository.** https://github.com/DIAGNijmegen/rse-grand-challenge

**Readme.** https://github.com/DIAGNijmegen/rse-grand-challenge/blob/9d6895e6480637eefb55404504086b78990909a8/README.md

**Architecture.** https://github.com/DIAGNijmegen/rse-grand-challenge/blob/9d6895e6480637eefb55404504086b78990909a8/app/docs/architecture.rst

**Component Models.** https://github.com/DIAGNijmegen/rse-grand-challenge/blob/9d6895e6480637eefb55404504086b78990909a8/app/grandchallenge/components/models.py

**Legacy Evaluation.** https://github.com/DIAGNijmegen/rse-grand-challenge/blob/9d6895e6480637eefb55404504086b78990909a8/app/docs/evaluation.rst

**Development Compose.** https://github.com/DIAGNijmegen/rse-grand-challenge/blob/9d6895e6480637eefb55404504086b78990909a8/docker-compose.yml

**Homepage Sponsor.** https://grand-challenge.org/

**Algorithms Credits.** https://grand-challenge.org/documentation/algorithms/

**Algorithm Access.** https://grand-challenge.org/documentation/faq-algorithms-costs-upload/

**Runtime.** https://grand-challenge.org/documentation/runtime-environment/

**Sockets.** https://grand-challenge.org/documentation/choose-input-and-output-interfaces/

**Invoke Template.** https://grand-challenge.org/documentation/building-and-testing-the-container/

**Model Package.** https://grand-challenge.org/documentation/upload-the-model-weights-separately/

**Current Evaluation.** https://grand-challenge.org/documentation/automated-evaluation/

**Hidden Reference.** https://grand-challenge.org/documentation/faq-challenges-where-ground-truth/

**Reader Studies.** https://grand-challenge.org/documentation/reader-studies/

**Reader Study Quote.** https://grand-challenge.org/documentation/faq-reader-studies-costs-usage/

**Challenge Pricing.** https://grand-challenge.org/challenge-pricing-and-hosting-requirements/

**New Batch And Admission.** https://grand-challenge.org/blogs/november-2026-cycle-report/

**Anonymous Upload Policy.** https://grand-challenge.org/documentation/faq-data-before-uploading/

**Aws Research.** https://aws.amazon.com/government-education/research-and-technical-computing/cloud-credit-for-research/

**Aws Application.** https://pages.awscloud.com/aws-cloud-credit-for-research.html

**Aws Eligibility Faq.** https://aws.amazon.com/government-education/research-and-technical-computing/cloud-credit-for-research/faqs/

**Version 3 evidence boundary:** repository behavior and hosted-service terms are source-grounded design inputs. No complete platform deployment, trained MRI algorithm, hosted invocation, sponsorship award, external agreement or clinical effectiveness has been demonstrated. The current hosted invoke documentation takes precedence over legacy container examples; batch mode is an optional, support-enabled challenge feature, not a universal default.


### Additional sources and measured evidence inspected November 22, 2026

1. Local release descriptor, provenance, complete-stream/per-file hashes and full audit: `Data\Raw\Task01_BrainTumour\dataset.json`, `Data\download_provenance.json`, `Data\Analysis\dataset_summary.json`.
2. Measured engineering summary: `MSD_BrainTumour_Dataset_Summary_2026-11-22.md`.
3. Microsoft Dsv5 (no local temporary storage): https://learn.microsoft.com/en-us/azure/virtual-machines/sizes/general-purpose/dsv5-series
4. Microsoft Ddv5 sizing: https://learn.microsoft.com/en-us/azure/virtual-machines/sizes/general-purpose/ddv5-series
5. Current nnU-Net trainer defaults: https://raw.githubusercontent.com/MIC-DKFZ/nnUNet/master/nnunetv2/training/nnUNetTrainer/nnUNetTrainer.py
6. New cost ledger contains the November 22 Retail Prices API snapshot, meter IDs/effective dates and source hashes.

**Version 4 precedence:** this complete plan controls the corrected Task01 label/ET and measured-data implementation contracts.
The original capability plan's scientific question and protected evaluation still apply where compatible;
any older label-2/3 reversal is superseded explicitly. The new budget addendum/ledger control cost arithmetic.
Versions 1-3 and earlier Azure/Spot budgets are retained as historical evidence, not current competing numerical recommendations.
No dataset redownload, model training, cloud expenditure, provider selection or clinical deployment was performed by this revision.
