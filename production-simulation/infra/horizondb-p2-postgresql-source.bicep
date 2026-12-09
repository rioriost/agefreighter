targetScope = 'resourceGroup'

@description('HorizonDB destination major for this isolated source.')
@allowed(['17', '18'])
param major string

@description('Approved stateful source backed by the lane loader-staged disk.')
@allowed(['postgresql', 'neo4j44'])
param source string = 'postgresql'

@description('Exact wave ID from the reviewed lease, in YYYYMMDD-wNN format.')
@minLength(12)
@maxLength(12)
param wave string = '20261123-w01'

@description('Lease ID of this already enrolled disposable resource group.')
param leaseId string

@description('Verified private IPv4 address of this lane loader in the tiny subnet, without /32.')
@minLength(8)
@maxLength(15)
param loaderIpv4 string

@description('Reviewed credential-free cloud-init payload for the pre-staged source disk.')
@minLength(1)
@maxLength(32000)
param bootstrapCloudInit string

@description('Approved SSH public key; the source NSG does not allow SSH.')
param sshPublicKey string

@description('Local Linux account for provisioning. Password authentication is disabled.')
param administratorUsername string

@description('Fallback VM shutdown time in UTC (HHmm).')
@minLength(4)
@maxLength(4)
param fallbackShutdownTime string

@description('Reuse the original source NIC and NSG when recreating the source VM and its shutdown schedule.')
param reuseExistingSourceResources bool = false

var baseName = 'afhp2-${wave}-${source}-pg${major}'
var name = '${baseName}-source'
var location = 'japaneast'
var isPostgres = source == 'postgresql'
var subnetSource = isPostgres ? 'postgres' : 'neo4j44'
var sourceIp = isPostgres ? (major == '17' ? '10.86.2.4' : '10.86.2.20') : (major == '17' ? '10.86.2.36' : '10.86.2.52')
var sourcePort = isPostgres ? '5432' : '7687'
var sourceSize = isPostgres ? 'Standard_E16bds_v5' : 'Standard_E8bds_v5'
var tags = {
  application: 'agefreighter'
  campaign: 'afhs-20261118'
  phase: 'p2'
  source: source
  targetMajor: major
  waveId: wave
  qualificationLease: leaseId
}

resource vnet 'Microsoft.Network/virtualNetworks@2024-07-01' existing = {
  scope: resourceGroup('rg-agefreighter-horizon-tiny-20261118')
  name: 'afht-20261118-vnet'
}
resource subnet 'Microsoft.Network/virtualNetworks/subnets@2024-07-01' existing = {
  parent: vnet
  name: 'p2-${subnetSource}-pg${major}'
}
resource data 'Microsoft.Compute/disks@2026-03-02' existing = {
  name: '${baseName}-source-data'
}
resource nsg 'Microsoft.Network/networkSecurityGroups@2024-07-01' = if (!reuseExistingSourceResources) {
  name: '${name}-nsg'
  location: location
  tags: tags
  properties: {
    securityRules: [
      {
        name: 'lane-loader-${source}-only'
        properties: {
          priority: 100
          direction: 'Inbound'
          access: 'Allow'
          protocol: 'Tcp'
          sourcePortRange: '*'
          sourceAddressPrefix: '${loaderIpv4}/32'
          destinationAddressPrefix: '${sourceIp}/32'
          destinationPortRange: sourcePort
        }
      }
      {
        name: 'deny-other-inbound'
        properties: {
          priority: 110
          direction: 'Inbound'
          access: 'Deny'
          protocol: '*'
          sourcePortRange: '*'
          sourceAddressPrefix: '*'
          destinationAddressPrefix: '*'
          destinationPortRange: '*'
        }
      }
      {
        name: 'deny-internet-outbound'
        properties: {
          priority: 100
          direction: 'Outbound'
          access: 'Deny'
          protocol: '*'
          sourcePortRange: '*'
          sourceAddressPrefix: '*'
          destinationAddressPrefix: 'Internet'
          destinationPortRange: '*'
        }
      }
    ]
  }
}
resource nic 'Microsoft.Network/networkInterfaces@2024-07-01' = if (!reuseExistingSourceResources) {
  name: '${name}-nic'
  location: location
  tags: tags
  properties: {
    enableAcceleratedNetworking: true
    networkSecurityGroup: { id: nsg.id }
    ipConfigurations: [
      {
        name: 'private'
        properties: {
          privateIPAllocationMethod: 'Static'
          privateIPAddress: sourceIp
          subnet: { id: subnet.id }
        }
      }
    ]
  }
}
resource vm 'Microsoft.Compute/virtualMachines@2026-04-01' = {
  name: name
  location: location
  zones: ['1']
  tags: tags
  properties: {
    hardwareProfile: { vmSize: sourceSize }
    diagnosticsProfile: {
      bootDiagnostics: { enabled: true }
    }
    securityProfile: {
      securityType: 'TrustedLaunch'
      encryptionAtHost: true
      uefiSettings: {
        secureBootEnabled: true
        vTpmEnabled: true
      }
    }
    storageProfile: {
      diskControllerType: 'SCSI'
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
      dataDisks: [
        {
          lun: 0
          name: data.name
          createOption: 'Attach'
          managedDisk: { id: data.id }
          caching: 'None'
          deleteOption: 'Detach'
        }
      ]
    }
    osProfile: {
      computerName: name
      adminUsername: administratorUsername
      customData: base64(bootstrapCloudInit)
      allowExtensionOperations: false
      linuxConfiguration: {
        disablePasswordAuthentication: true
        provisionVMAgent: false
        ssh: {
          publicKeys: [{ path: '/home/${administratorUsername}/.ssh/authorized_keys', keyData: sshPublicKey }]
        }
      }
    }
    networkProfile: {
      networkInterfaces: [
        {
          id: nic.id
          properties: { deleteOption: 'Detach' }
        }
      ]
    }
  }
}
resource shutdown 'Microsoft.DevTestLab/schedules@2018-09-15' = {
  name: 'shutdown-computevm-${name}'
  location: location
  tags: tags
  properties: {
    status: 'Enabled'
    taskType: 'ComputeVmShutdownTask'
    targetResourceId: vm.id
    timeZoneId: 'UTC'
    dailyRecurrence: { time: fallbackShutdownTime }
    notificationSettings: { status: 'Disabled' }
  }
}

output sourceIpv4 string = sourceIp
