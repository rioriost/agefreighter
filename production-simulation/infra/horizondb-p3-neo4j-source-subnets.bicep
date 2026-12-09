targetScope = 'resourceGroup'

@description('Neo4j source variant for the four-lane P3 wave.')
@allowed(['neo4j44', 'neo4j526'])
param source string

@description('Exact wave ID from the reviewed lease, in YYYYMMDD-wNN format.')
@minLength(12)
@maxLength(12)
param wave string

resource vnet 'Microsoft.Network/virtualNetworks@2024-07-01' existing = {
  name: 'afht-20261118-vnet'
}

@batchSize(1)
resource sourceSubnets 'Microsoft.Network/virtualNetworks/subnets@2024-07-01' = [for major in [17, 18]: {
  parent: vnet
  name: 'afhp2-${wave}-${source}-pg${major}-source'
  properties: {
    addressPrefix: source == 'neo4j44'
      ? (major == 17 ? '10.86.2.32/28' : '10.86.2.48/28')
      : (major == 17 ? '10.86.2.64/28' : '10.86.2.80/28')
    defaultOutboundAccess: false
    privateEndpointNetworkPolicies: 'Enabled'
    privateLinkServiceNetworkPolicies: 'Disabled'
  }
}]
