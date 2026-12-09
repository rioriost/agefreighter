targetScope = 'resourceGroup'

@description('Exact wave ID from the reviewed lease, in YYYYMMDD-wNN format.')
@minLength(12)
@maxLength(12)
param wave string

@description('Source engine staged onto the detached data disk.')
@allowed(['neo4j44', 'neo4j526'])
param source string

@description('PostgreSQL major version for the paired HorizonDB writer lane.')
@allowed([17, 18])
param targetMajor int

@description('Exact lease tag also present on the disposable resource group.')
param leaseId string

@description('Approved SSH public key; the source NIC remains private and has no outbound path.')
param sshPublicKey string

@description('Local Linux account for Azure VM provisioning. Password authentication is disabled.')
param administratorUsername string = 'azureuser'

@description('Fallback daily VM auto-shutdown time in UTC (HHmm).')
param fallbackShutdownTime string

@description('Cloud-init payload that verifies and mounts the pre-seeded data disk.')
@secure()
param customDataBase64 string

var location = 'japaneast'
var major = string(targetMajor)
var workerName = 'afhp2-${wave}-${source}-pg${major}'
var sourceName = '${workerName}-source'
var retained = 'rg-agefreighter-horizon-tiny-20261118'
var subnetPrefix = source == 'neo4j44'
  ? (targetMajor == 17 ? '10.86.2.32/28' : '10.86.2.48/28')
  : (targetMajor == 17 ? '10.86.2.64/28' : '10.86.2.80/28')
var sourcePrivateIP = source == 'neo4j44'
  ? (targetMajor == 17 ? '10.86.2.36' : '10.86.2.52')
  : (targetMajor == 17 ? '10.86.2.68' : '10.86.2.84')
var vmSize = source == 'neo4j44' ? 'Standard_E8bds_v5' : 'Standard_E16bds_v5'
var tags = {
  application: 'agefreighter'
  campaign: 'afhs-20261118'
  phase: 'p2'
  source: source
  targetMajor: major
  waveId: wave
  qualificationLease: leaseId
  CostControl: 'Ignore'
}

resource vnet 'Microsoft.Network/virtualNetworks@2024-07-01' existing = {
  scope: resourceGroup(retained)
  name: 'afht-20261118-vnet'
}
resource sourceSubnet 'Microsoft.Network/virtualNetworks/subnets@2024-07-01' existing = {
  parent: vnet
  name: sourceName
}
resource sourceData 'Microsoft.Compute/disks@2026-03-02' existing = {
  name: '${workerName}-source-data'
}

resource nsg 'Microsoft.Network/networkSecurityGroups@2024-07-01' = {
  name: '${sourceName}-nsg'
  location: location
  tags: tags
  properties: {
    securityRules: [
      {
        name: 'AllowVnetSourcePort'
        properties: {
          access: 'Allow'
          direction: 'Inbound'
          priority: 100
          protocol: 'Tcp'
          sourceAddressPrefix: 'VirtualNetwork'
          sourcePortRange: '*'
          destinationAddressPrefix: sourcePrivateIP
          destinationPortRanges: ['22', '7687']
        }
      }
      {
        name: 'DenyAllInbound'
        properties: {
          access: 'Deny'
          direction: 'Inbound'
          priority: 200
          protocol: '*'
          sourceAddressPrefix: '*'
          sourcePortRange: '*'
          destinationAddressPrefix: '*'
          destinationPortRange: '*'
        }
      }
      {
        name: 'DenyInternetOutbound'
        properties: {
          access: 'Deny'
          direction: 'Outbound'
          priority: 100
          protocol: '*'
          sourceAddressPrefix: '*'
          sourcePortRange: '*'
          destinationAddressPrefix: 'Internet'
          destinationPortRange: '*'
        }
      }
    ]
  }
}

resource nic 'Microsoft.Network/networkInterfaces@2024-07-01' = {
  name: '${sourceName}-nic'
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
          privateIPAddress: sourcePrivateIP
          subnet: { id: sourceSubnet.id }
        }
      }
    ]
  }
}

resource sourceVm 'Microsoft.Compute/virtualMachines@2026-04-01' = {
  name: sourceName
  location: location
  zones: ['1']
  tags: tags
  properties: {
    hardwareProfile: { vmSize: vmSize }
    diagnosticsProfile: {
      bootDiagnostics: { enabled: true }
    }
    networkProfile: { networkInterfaces: [{ id: nic.id }] }
    osProfile: {
      adminUsername: administratorUsername
      computerName: sourceName
      customData: customDataBase64
      allowExtensionOperations: false
      linuxConfiguration: {
        disablePasswordAuthentication: true
        provisionVMAgent: false
        ssh: {
          publicKeys: [
            {
              keyData: sshPublicKey
              path: '/home/${administratorUsername}/.ssh/authorized_keys'
            }
          ]
        }
      }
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
      osDisk: {
        name: '${sourceName}-os'
        caching: 'ReadWrite'
        createOption: 'FromImage'
        deleteOption: 'Delete'
        diskSizeGB: 128
        managedDisk: { storageAccountType: 'Premium_LRS' }
      }
      dataDisks: [
        {
          lun: 0
          name: sourceData.name
          caching: 'None'
          createOption: 'Attach'
          deleteOption: 'Detach'
          managedDisk: { id: sourceData.id }
        }
      ]
      imageReference: {
        publisher: 'Canonical'
        offer: 'ubuntu-24_04-lts'
        sku: 'server'
        version: '24.04.202610250'
      }
    }
  }
}

resource shutdown 'Microsoft.DevTestLab/schedules@2018-09-15' = {
  name: 'shutdown-computevm-${sourceName}'
  location: location
  tags: tags
  properties: {
    status: 'Enabled'
    taskType: 'ComputeVmShutdownTask'
    dailyRecurrence: { time: fallbackShutdownTime }
    timeZoneId: 'UTC'
    targetResourceId: sourceVm.id
    notificationSettings: { status: 'Disabled' }
  }
}

output sourceVmResourceId string = sourceVm.id
output sourceSubnetPrefix string = subnetPrefix
output sourcePrivateIp string = sourcePrivateIP
