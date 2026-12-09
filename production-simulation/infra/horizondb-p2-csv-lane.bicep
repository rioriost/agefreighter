targetScope = 'resourceGroup'

@description('Source for this isolated migration lane.')
@allowed(['csv', 'postgresql', 'neo4j44', 'neo4j526', 'cosmos', 'gremlin'])
param source string

@description('Exact wave ID from the reviewed lease, in YYYYMMDD-wNN format.')
@minLength(12)
@maxLength(12)
param wave string = '20261123-w01'

@description('PostgreSQL major version for the dedicated HorizonDB writer.')
@allowed(['17', '18'])
param major string

@description('Exact lease tag also present on the disposable resource group.')
param leaseId string

@description('Approved SSH public key; the NIC remains private and the subnet denies inbound traffic.')
param sshPublicKey string

@description('Local Linux account for Azure VM provisioning. Password authentication is disabled.')
param administratorUsername string

@description('Fallback daily VM auto-shutdown time in UTC (HHmm).')
param fallbackShutdownTime string

@description('Create the guard assignment, private worker, writer, or only missing writer children.')
@allowed(['enroll', 'workers', 'writers', 'writerPools'])
param stage string

@description('Previously approved single-IP HorizonDB fallback. False leaves public access disabled.')
param allowApprovedNatFallback bool

var location = 'japaneast'
var name = 'afhp2-${wave}-${source}-pg${major}'
var retained = 'rg-agefreighter-horizon-tiny-20261118'
var natIPv4 = '52.253.108.80'
var deployWorker = stage == 'workers'
var isCosmos = source == 'cosmos' || source == 'gremlin'
var stageSourceDisk = source == 'postgresql' || source == 'neo4j44' || source == 'neo4j526'
var deployWriter = stage == 'writers'
var deployPool = deployWriter || stage == 'writerPools'
var tags = union({
  application: 'agefreighter'
  campaign: 'afhs-20261118'
  phase: 'p2'
  source: source
  targetMajor: major
  waveId: wave
  qualificationLease: leaseId
}, (source == 'neo4j44' || source == 'neo4j526') ? { CostControl: 'Ignore' } : {})

resource vnet 'Microsoft.Network/virtualNetworks@2024-07-01' existing = {
  scope: resourceGroup(retained)
  name: 'afht-20261118-vnet'
}
resource subnet 'Microsoft.Network/virtualNetworks/subnets@2024-07-01' existing = {
  parent: vnet
  name: 'tiny'
}
resource automation 'Microsoft.Automation/automationAccounts@2024-10-23' existing = {
  scope: resourceGroup(retained)
  name: 'afhs-20261119-guard'
}
resource guard 'Microsoft.Authorization/roleAssignments@2022-04-01' = if (stage == 'enroll') {
  name: guid(resourceGroup().id, automation.id, 'horizon-p2-lease-guard')
  properties: {
    principalId: automation.identity.principalId!
    principalType: 'ServicePrincipal'
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', 'b24988ac-6180-42a0-ab88-20f7382dd24c')
  }
}

resource identity 'Microsoft.ManagedIdentity/userAssignedIdentities@2024-11-30' = if (deployWorker) {
  name: name
  location: location
  tags: tags
}
resource nic 'Microsoft.Network/networkInterfaces@2024-07-01' = if (deployWorker) {
  name: '${name}-nic'
  location: location
  tags: tags
  properties: {
    enableAcceleratedNetworking: true
    ipConfigurations: [
      {
        name: 'private'
        properties: {
          privateIPAllocationMethod: 'Dynamic'
          subnet: { id: subnet.id }
        }
      }
    ]
  }
}
resource fixtures 'Microsoft.Compute/disks@2026-03-02' = if (deployWorker) {
  name: '${name}-fixture'
  location: location
  zones: stageSourceDisk ? ['1'] : null
  tags: tags
  sku: { name: 'Premium_LRS' }
  properties: {
    creationData: { createOption: 'Empty' }
    diskSizeGB: 256
    encryption: { type: 'EncryptionAtRestWithPlatformKey' }
    networkAccessPolicy: 'DenyAll'
    publicNetworkAccess: 'Disabled'
  }
}
resource sourceData 'Microsoft.Compute/disks@2026-03-02' = if (deployWorker && stageSourceDisk) {
  name: '${name}-source-data'
  location: location
  zones: ['1']
  tags: tags
  sku: { name: 'PremiumV2_LRS' }
  properties: {
    creationData: { createOption: 'Empty' }
    diskSizeGB: 1024
    diskIOPSReadWrite: 10000
    diskMBpsReadWrite: 750
    encryption: { type: 'EncryptionAtRestWithPlatformKey' }
    networkAccessPolicy: 'DenyAll'
    publicNetworkAccess: 'Disabled'
  }
}
resource vm 'Microsoft.Compute/virtualMachines@2026-04-01' = if (deployWorker) {
  name: name
  location: location
  zones: stageSourceDisk ? ['1'] : null
  tags: tags
  identity: {
    type: isCosmos ? 'SystemAssigned, UserAssigned' : 'UserAssigned'
    userAssignedIdentities: { '${identity!.id}': {} }
  }
  properties: {
    hardwareProfile: { vmSize: 'Standard_D8ds_v5' }
    securityProfile: {
      securityType: 'TrustedLaunch'
      encryptionAtHost: true
      uefiSettings: {
        secureBootEnabled: true
        vTpmEnabled: true
      }
    }
    storageProfile: {
      diskControllerType: (source == 'neo4j44' || source == 'neo4j526') ? 'SCSI' : null
      imageReference: {
        publisher: 'Canonical'
        offer: 'ubuntu-24_04-lts'
        sku: 'server'
        version: '24.04.202610250'
      }
      osDisk: {
        name: '${name}-os'
        createOption: 'FromImage'
        diskSizeGB: 128
        managedDisk: { storageAccountType: 'Premium_LRS' }
        caching: 'ReadWrite'
        deleteOption: 'Delete'
      }
      dataDisks: concat([
        {
          lun: 0
          name: fixtures!.name
          createOption: 'Attach'
          managedDisk: { id: fixtures!.id }
          caching: 'None'
          deleteOption: 'Delete'
        }
      ], stageSourceDisk ? [
        {
          lun: 1
          name: sourceData!.name
          createOption: 'Attach'
          managedDisk: { id: sourceData!.id }
          caching: 'None'
          deleteOption: 'Detach'
        }
      ] : [])
    }
    osProfile: {
      computerName: name
      adminUsername: administratorUsername
      allowExtensionOperations: true
      linuxConfiguration: {
        disablePasswordAuthentication: true
        provisionVMAgent: true
        ssh: {
          publicKeys: [{ path: '/home/${administratorUsername}/.ssh/authorized_keys', keyData: sshPublicKey }]
        }
      }
    }
    networkProfile: {
      networkInterfaces: [{ id: nic!.id }]
    }
  }
}
resource shutdown 'Microsoft.DevTestLab/schedules@2018-09-15' = if (deployWorker) {
  name: 'shutdown-computevm-${name}'
  location: location
  tags: tags
  properties: {
    status: 'Enabled'
    taskType: 'ComputeVmShutdownTask'
    targetResourceId: vm!.id
    timeZoneId: 'UTC'
    dailyRecurrence: { time: fallbackShutdownTime }
    notificationSettings: { status: 'Disabled' }
  }
}

resource cluster 'Microsoft.HorizonDb/clusters@2026-10-01-preview' = if (deployWriter) {
  name: name
  location: location
  tags: tags
  properties: {
    postgreSqlVersion: major
    network: { publicAccess: allowApprovedNatFallback ? 'Enabled' : 'Disabled' }
    backup: { geoRedundancy: 'Disabled', retentionDays: 7 }
  }
}
resource age 'Microsoft.HorizonDb/parameterGroups@2026-10-01-preview' = if (deployWriter) {
  name: '${name}-age'
  location: location
  tags: tags
  properties: {
    postgreSqlVersion: major
    description: 'Apache AGE configuration for the disposable P2 ${toUpper(source)} lane.'
    parameters: [
      { name: 'azure.extensions', value: 'age' }
      { name: 'shared_preload_libraries', value: 'age' }
    ]
  }
}
resource writerCluster 'Microsoft.HorizonDb/clusters@2026-10-01-preview' existing = {
  name: name
}
resource pool 'Microsoft.HorizonDb/clusters/pools@2026-10-01-preview' = if (deployPool) {
  parent: writerCluster
  name: 'writer'
  properties: {
    computeModel: {
      type: 'Provisioned'
      computeProcessor: 'Intel'
      computeGeneration: 1
      vCores: 8
    }
    nodeCount: 1
    highAvailability: { mode: 'Disabled' }
    parameterGroup: {
      parameterGroupResourceId: subscriptionResourceId('Microsoft.HorizonDb/locations/parameterGroups', location, 'default_pg${major}')
      applyMethod: 'Immediate'
    }
  }
  dependsOn: [cluster]
}
resource firewall 'Microsoft.HorizonDb/clusters/pools/firewallRules@2026-10-01-preview' = if (deployPool && allowApprovedNatFallback) {
  parent: pool
  name: 'approved-runner-nat-only'
  properties: { startIpAddress: natIPv4, endIpAddress: natIPv4 }
}
resource auth 'Microsoft.HorizonDb/clusters/authentications@2026-10-01-preview' = if (deployPool) {
  parent: writerCluster
  name: 'microsoftEntra'
  properties: { state: 'Enabled' }
  dependsOn: [pool, firewall]
}
resource password 'Microsoft.HorizonDb/clusters/authentications@2026-10-01-preview' = if (deployPool) {
  parent: writerCluster
  name: 'passwordMethod'
  properties: { state: 'Disabled' }
  dependsOn: [auth]
}
resource stagedIdentity 'Microsoft.ManagedIdentity/userAssignedIdentities@2024-11-30' existing = {
  name: name
}
resource metrics 'Microsoft.Authorization/roleAssignments@2022-04-01' = if (deployWriter) {
  scope: cluster
  name: guid(cluster!.id, stagedIdentity.id, 'horizon-p2-monitoring-reader')
  properties: {
    principalId: stagedIdentity.properties.principalId
    principalType: 'ServicePrincipal'
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', '43d0d8ad-25c7-4714-9337-8ba259a9fe05')
  }
}
