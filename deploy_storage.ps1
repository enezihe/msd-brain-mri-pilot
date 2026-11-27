param(
    [Parameter(Mandatory=$true)][string]$OwnerUPN,
    [Parameter(Mandatory=$true)][string]$CostCentre,
    [Parameter(Mandatory=$true)][string]$EvidenceDirectory
)
$ErrorActionPreference = 'Stop'
$Rg = 'rg-msd-brain-pilot'
$Names = @('stmsdbrainpilotcc01','stmsdbrainpilotcc02')
$Python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $Python)) { throw 'Project-local transfer environment is missing.' }

function Invoke-AzJson {
    param([string[]]$Arguments)
    $output = & az @Arguments --output json --only-show-errors
    if ($LASTEXITCODE -ne 0) { throw ('Azure command failed: ' + ($Arguments[0..1] -join ' ')) }
    if ($output) { return (($output -join "`n") | ConvertFrom-Json) }
}

$Account = Invoke-AzJson -Arguments @('account','show')
if ($Account.user.name -ine $OwnerUPN -or $Account.name -ne '2025-Project' -or $Account.state -ne 'Enabled') {
    throw 'Active Azure identity/subscription is outside the approved deployment scope.'
}
$Subscription = $Account.id
$Me = Invoke-AzJson -Arguments @('ad','signed-in-user','show')
if ($Me.userPrincipalName -ine $OwnerUPN) { throw 'Steward identity lookup does not match the approved owner.' }
$Group = Invoke-AzJson -Arguments @('group','show','--name',$Rg,'--subscription',$Subscription)
if ($Group.location -ne 'canadacentral') { throw 'Resource group is not in Canada Central.' }
$existing = @(Invoke-AzJson -Arguments @('storage','account','list','--resource-group',$Rg,'--subscription',$Subscription))
if (@($existing | Where-Object { $_.name -in $Names }).Count -gt 0) {
    throw 'A candidate project account already exists. No automatic overwrite or reuse.'
}

function Assert-NoUnexpectedDataRoles {
    param([string]$Scope)
    $roles = @(Invoke-AzJson -Arguments @('role','assignment','list','--scope',$Scope,'--include-inherited','--subscription',$Subscription))
    foreach ($role in $roles) {
        if ($role.principalId -ieq $Me.id) { continue }
        $definitionId = ($role.roleDefinitionId -split '/')[-1]
        $definitions = @(Invoke-AzJson -Arguments @('role','definition','list','--name',$definitionId,'--subscription',$Subscription))
        foreach ($definition in $definitions) {
            foreach ($permission in $definition.permissions) {
                foreach ($action in $permission.dataActions) {
                    if ($action -eq '*' -or $action -like 'Microsoft.Storage/*') {
                        throw 'Unexpected inherited storage-data access exists. Stop; do not revoke shared roles.'
                    }
                }
            }
        }
    }
}
Assert-NoUnexpectedDataRoles -Scope $Group.id
$Sa = $null
foreach ($candidate in $Names) {
    $availability = Invoke-AzJson -Arguments @('storage','account','check-name','--name',$candidate,'--subscription',$Subscription)
    if ($availability.nameAvailable) { $Sa = $candidate; break }
}
if (-not $Sa) { throw 'Neither approved account suffix is available.' }
$Tags = @(
    'project=msd-brain-poc','environment=pilot',('owner=' + $OwnerUPN),
    ('costCentre=' + $CostCentre),'dataClassification=public-research',
    'dataSource=msd-task01','gate=B0','expiryDate=2027-02-14'
)
$created = Invoke-AzJson -Arguments (@(
    'storage','account','create','--name',$Sa,'--resource-group',$Rg,
    '--subscription',$Subscription,'--location','canadacentral',
    '--sku','Standard_LRS','--kind','StorageV2','--access-tier','Hot',
    '--https-only','true','--min-tls-version','TLS1_2',
    '--allow-blob-public-access','false','--allow-shared-key-access','false',
    '--allow-cross-tenant-replication','false','--enable-hierarchical-namespace','true',
    '--enable-sftp','false','--enable-nfs-v3','false',
    '--public-network-access','Enabled','--default-action','Allow','--tags'
) + $Tags)
$SaId = $created.id
Write-Output ('Created HNS project account: ' + $Sa)
$provider = Invoke-AzJson -Arguments @('provider','show','--namespace','Microsoft.Storage','--subscription',$Subscription)
$versions = ($provider.resourceTypes | Where-Object { $_.resourceType -eq 'storageAccounts' }).apiVersions
if ('2023-05-01' -in $versions) { $Api = '2023-05-01' }
else { $Api = @($versions | Where-Object { $_ -notmatch 'preview' })[0] }
if (-not $Api) { throw 'Cannot select a supported stable storage API.' }
$Uri = 'https://management.azure.com{0}?api-version={1}' -f $SaId,$Api
$patched = Invoke-AzJson -Arguments @('rest','--method','patch','--uri',$Uri,'--body',('@' + (Join-Path $PSScriptRoot 'storage_oauth.json')))
$protection = Invoke-AzJson -Arguments @(
    'storage','account','blob-service-properties','update',
    '--account-name',$Sa,'--resource-group',$Rg,'--subscription',$Subscription,
    '--enable-delete-retention','true','--delete-retention-days','7',
    '--enable-container-delete-retention','true','--container-delete-retention-days','7',
    '--enable-versioning','false','--enable-change-feed','false','--enable-restore-policy','false'
)
$tagged = Invoke-AzJson -Arguments (@('tag','update','--resource-id',$Group.id,'--operation','Merge','--subscription',$Subscription,'--tags') + $Tags)
Assert-NoUnexpectedDataRoles -Scope $SaId
$assignment = Invoke-AzJson -Arguments @(
    'role','assignment','create','--assignee-object-id',$Me.id,
    '--assignee-principal-type','User','--role','Storage Blob Data Contributor',
    '--scope',$SaId,'--subscription',$Subscription
)
$verified = Invoke-AzJson -Arguments @('rest','--method','get','--uri',$Uri)
$p = $verified.properties
if (
    $verified.location -ne 'canadacentral' -or $verified.kind -ne 'StorageV2' -or
    $verified.sku.name -ne 'Standard_LRS' -or $p.provisioningState -ne 'Succeeded' -or
    $p.isHnsEnabled -ne $true -or $p.supportsHttpsTrafficOnly -ne $true -or
    $p.minimumTlsVersion -ne 'TLS1_2' -or $p.allowBlobPublicAccess -ne $false -or
    $p.allowSharedKeyAccess -ne $false -or $p.defaultToOAuthAuthentication -ne $true -or
    $p.allowCrossTenantReplication -ne $false -or $p.isSftpEnabled -ne $false -or
    $p.isNfsV3Enabled -ne $false -or $p.publicNetworkAccess -ne 'Enabled' -or
    $p.networkAcls.defaultAction -ne 'Allow' -or $p.accessTier -ne 'Hot' -or
    $p.encryption.keySource -ne 'Microsoft.Storage'
) { throw 'Storage security/configuration verification failed.' }
if (
    $protection.deleteRetentionPolicy.enabled -ne $true -or $protection.deleteRetentionPolicy.days -ne 7 -or
    $protection.containerDeleteRetentionPolicy.enabled -ne $true -or $protection.containerDeleteRetentionPolicy.days -ne 7 -or
    $protection.isVersioningEnabled -eq $true -or $protection.changeFeed.enabled -eq $true -or
    $protection.restorePolicy.enabled -eq $true
) { throw 'Blob/container data-protection verification failed.' }
foreach ($tag in $Tags) {
    $pair = $tag -split '=',2
    if ($verified.tags.($pair[0]) -ne $pair[1] -or $tagged.properties.tags.($pair[0]) -ne $pair[1]) {
        throw ('Required tag did not verify: ' + $pair[0])
    }
}
& $Python (Join-Path $PSScriptRoot 'transfer.py') init-containers --account $Sa --owner $OwnerUPN
if ($LASTEXITCODE -ne 0) { throw 'Filesystem creation/owner-only ACL verification failed.' }
$summary = [pscustomobject]@{
    status='verified';account=$Sa;resource_group=$Rg;location='canadacentral';
    hns_enabled=$true;shared_keys_disabled=$true;anonymous_access_disabled=$true;
    authenticated_public_endpoint=$true;soft_delete_days=7;
    raw_access='steward_only';raw_owner_default_acl_verified=$true;
    unexpected_inherited_data_roles=0;containers=@('raw','dev','sealed','outputs');
    review_date='2027-02-14';workspace_created=$false;compute_created=$false;
    verified_utc=[DateTime]::UtcNow.ToString('o')
}
$summary | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath (Join-Path $EvidenceDirectory 'storage_verification.json') -Encoding utf8
$summary | ConvertTo-Json -Depth 4
