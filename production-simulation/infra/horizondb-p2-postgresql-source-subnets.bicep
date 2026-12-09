targetScope = 'resourceGroup'

@description('Only the dedicated source subnets for the reviewed P2 pair.')
@allowed(['postgresql', 'neo4j44'])
param source string = 'postgresql'

resource vnet 'Microsoft.Network/virtualNetworks@2024-07-01' existing = {
  name: 'afht-20261118-vnet'
}

var sourceSubnets = source == 'postgresql' ? [
  { name: 'p2-postgres-pg17', prefix: '10.86.2.0/28' }
  { name: 'p2-postgres-pg18', prefix: '10.86.2.16/28' }
] : [
  { name: 'p2-neo4j44-pg17', prefix: '10.86.2.32/28' }
  { name: 'p2-neo4j44-pg18', prefix: '10.86.2.48/28' }
]

// Serialize writes to children of the same VNet.
@batchSize(1)
resource sourceSubnet 'Microsoft.Network/virtualNetworks/subnets@2024-07-01' = [for subnet in sourceSubnets: {
  parent: vnet
  name: subnet.name
  properties: {
    addressPrefix: subnet.prefix
    defaultOutboundAccess: false
    privateEndpointNetworkPolicies: 'Enabled'
  }
}]

output sourceSubnetIds array = [for (subnet, i) in sourceSubnets: sourceSubnet[i].id]
