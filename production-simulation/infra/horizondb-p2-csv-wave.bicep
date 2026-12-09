targetScope = 'subscription'

@description('Source for the two independent lanes. CSV is the original default.')
@allowed(['csv', 'postgresql', 'neo4j44', 'neo4j526', 'cosmos', 'gremlin'])
param source string = 'csv'

@description('Exact wave ID from the reviewed lease, in YYYYMMDD-wNN format. Keep the default for the original CSV lanes.')
@minLength(12)
@maxLength(12)
param wave string = '20261123-w01'

@description('PG17 lease ID from the reviewed immutable Automation guard configuration.')
@minLength(36)
@maxLength(36)
param pg17LeaseId string

@description('PG18 lease ID from the reviewed immutable Automation guard configuration.')
@minLength(36)
@maxLength(36)
param pg18LeaseId string

@description('Approved loader SSH public key. No private key is used by the deployment.')
param sshPublicKey string

@description('Local Linux account for Azure VM provisioning. Password authentication is disabled.')
param administratorUsername string = 'azureuser'

@description('Fallback VM shutdown time in UTC (HHmm). This does not replace the lease guard.')
@minLength(4)
@maxLength(4)
param fallbackShutdownTime string

@description('Enroll, stage workers, provision writers, or reconcile only missing writer children.')
@allowed(['enroll', 'workers', 'writers', 'writerPools'])
param stage string = 'enroll'

@description('Explicitly enable the previously approved, single existing NAT address on the new writers.')
param allowApprovedNatFallback bool = false

@description('Apply the approved auto-stop exception only to newly enrolled PostgreSQL lane groups. The lease guard and VM shutdown schedules remain active.')
param postgresqlAutoStopException bool = false

var location = 'japaneast'
var lanes = [
  { major: '17', leaseId: pg17LeaseId }
  { major: '18', leaseId: pg18LeaseId }
]
var groupNames = [for lane in lanes: 'rg-agefreighter-horizon-p2-${wave}-${source}-pg${lane.major}']

resource groups 'Microsoft.Resources/resourceGroups@2025-04-01' = [for (lane, i) in lanes: if (stage == 'enroll') {
  name: groupNames[i]
  location: location
  tags: union({
    application: 'agefreighter'
    campaign: 'afhs-20261118'
    phase: 'p2'
    source: source
    targetMajor: lane.major
    waveId: wave
    qualificationLease: lane.leaseId
  }, (source == 'postgresql' || source == 'cosmos' || source == 'gremlin' || source == 'neo4j44' || source == 'neo4j526') && postgresqlAutoStopException ? { CostControl: 'Ignore' } : {})
}]

module laneResources 'horizondb-p2-csv-lane.bicep' = [for (lane, i) in lanes: {
  name: 'p2-${wave}-${source}-pg${lane.major}-${stage}'
  scope: resourceGroup(groupNames[i])
  params: {
    source: source
    wave: wave
    major: lane.major
    leaseId: lane.leaseId
    sshPublicKey: sshPublicKey
    administratorUsername: administratorUsername
    fallbackShutdownTime: fallbackShutdownTime
    stage: stage
    allowApprovedNatFallback: allowApprovedNatFallback
  }
  dependsOn: [groups]
}]

output groupIds array = [for groupName in groupNames: subscriptionResourceId('Microsoft.Resources/resourceGroups', groupName)]
