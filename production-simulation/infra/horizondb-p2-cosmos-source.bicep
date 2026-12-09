targetScope = 'resourceGroup'

@minLength(12)
@maxLength(12)
param wave string

@allowed(['cosmos', 'gremlin'])
param source string

@minLength(6)
@maxLength(44)
param accountName string

@minLength(36)
@maxLength(36)
param leaseId string

param runnerSubnetId string
param cosmosPrivateDnsZoneId string

var retained = 'rg-agefreighter-horizon-tiny-20261118'
var location = 'japaneast'
var tags = {
  application: 'agefreighter'
  campaign: 'afhs-20261118'
  phase: 'p2'
  source: source
  waveId: wave
  qualificationLease: leaseId
}

resource automation 'Microsoft.Automation/automationAccounts@2024-10-23' existing = {
  scope: resourceGroup(retained)
  name: 'afhs-20261119-guard'
}

resource guard 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(resourceGroup().id, automation.id, 'horizon-p2-lease-guard')
  properties: {
    principalId: automation.identity.principalId!
    principalType: 'ServicePrincipal'
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', 'b24988ac-6180-42a0-ab88-20f7382dd24c')
  }
}

resource seederIdentity 'Microsoft.ManagedIdentity/userAssignedIdentities@2024-11-30' = {
  name: '${accountName}-seeder'
  location: location
  tags: tags
}

resource account 'Microsoft.DocumentDB/databaseAccounts@2025-04-15' = {
  name: accountName
  location: location
  kind: 'GlobalDocumentDB'
  tags: tags
  properties: {
    databaseAccountOfferType: 'Standard'
    consistencyPolicy: { defaultConsistencyLevel: 'Session' }
    disableLocalAuth: true
    enableAutomaticFailover: false
    enableMultipleWriteLocations: false
    locations: [
      {
        locationName: location
        failoverPriority: 0
        isZoneRedundant: false
      }
    ]
    minimalTlsVersion: 'Tls12'
    networkAclBypass: 'None'
    publicNetworkAccess: 'Disabled'
  }
}

resource database 'Microsoft.DocumentDB/databaseAccounts/sqlDatabases@2025-04-15' = {
  parent: account
  name: 'agefreighter'
  properties: {
    resource: { id: 'agefreighter' }
    options: { throughput: 60000 }
  }
}

resource containers 'Microsoft.DocumentDB/databaseAccounts/sqlDatabases/containers@2025-04-15' = [for dataset in ['base', 'append', 'upsert']: {
  parent: database
  name: dataset
  properties: {
    resource: {
      id: dataset
      partitionKey: {
        paths: ['/partitionKey']
        kind: 'Hash'
        version: 2
      }
    }
    options: {}
  }
}]

resource privateEndpoint 'Microsoft.Network/privateEndpoints@2024-07-01' = {
  name: '${accountName}-pe'
  location: location
  tags: tags
  properties: {
    subnet: { id: runnerSubnetId }
    privateLinkServiceConnections: [
      {
        name: 'cosmos'
        properties: {
          privateLinkServiceId: account.id
          groupIds: ['Sql']
        }
      }
    ]
  }
}

resource privateDns 'Microsoft.Network/privateEndpoints/privateDnsZoneGroups@2024-07-01' = {
  parent: privateEndpoint
  name: 'cosmos'
  properties: {
    privateDnsZoneConfigs: [
      {
        name: 'cosmos'
        properties: { privateDnsZoneId: cosmosPrivateDnsZoneId }
      }
    ]
  }
}

output accountId string = account.id
output seederIdentityId string = seederIdentity.id
output seederPrincipalId string = seederIdentity.properties.principalId
output seederClientId string = seederIdentity.properties.clientId
