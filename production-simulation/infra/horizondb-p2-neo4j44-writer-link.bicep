targetScope = 'resourceGroup'

@allowed(['17', '18'])
param major string

@minLength(36)
@maxLength(36)
param leaseId string

@minLength(12)
@maxLength(12)
param wave string = '20261202-w01'

@allowed(['neo4j44', 'neo4j526', 'cosmos', 'gremlin'])
param source string = 'neo4j44'
var writerName = 'afhp2-${wave}-${source}-pg${major}'

resource vnet 'Microsoft.Network/virtualNetworks@2024-07-01' existing = {
  scope: resourceGroup('rg-agefreighter-horizon-tiny-20261118')
  name: 'afht-20261118-vnet'
}
resource subnet 'Microsoft.Network/virtualNetworks/subnets@2024-07-01' existing = {
  parent: vnet
  name: 'tiny'
}
resource writer 'Microsoft.HorizonDb/clusters@2026-10-01-preview' existing = {
  name: writerName
}

resource link 'Microsoft.Network/privateEndpoints@2024-07-01' = {
  name: '${writerName}-pe'
  location: 'japaneast'
  tags: {
    application: 'agefreighter'
    campaign: 'afhs-20261118'
    phase: 'p2'
    source: source
    targetMajor: major
    waveId: wave
    qualificationLease: leaseId
  }
  properties: {
    customNetworkInterfaceName: '${writerName}-pe-nic'
    subnet: { id: subnet.id }
    privateLinkServiceConnections: [
      {
        name: 'writer'
        properties: {
          privateLinkServiceId: writer.id
          groupIds: [writer.name]
        }
      }
    ]
  }
}
