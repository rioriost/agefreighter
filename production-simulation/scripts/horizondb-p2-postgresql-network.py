"""Verify the exact source subnet and its optional retained Azure Policy NSG."""

NETWORK = "2024-07-01"
PREFIXES = {17: "10.86.2.0/28", 18: "10.86.2.16/28"}
NEO4J44_PREFIXES = {17: "10.86.2.32/28", 18: "10.86.2.48/28"}
VNET_NAME = "afht-20261118-vnet"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def network_base(retained):
    return retained + "/providers/Microsoft.Network"


def policy_nsg(vnet, major, *, source="postgres"):
    require(source in ("postgres", "neo4j44"), "Unsupported source subnet")
    return vnet.rsplit("/virtualNetworks/", 1)[0] + f"/networkSecurityGroups/{VNET_NAME}-p2-{source}-pg{major}-nsg-japaneast"


def check_subnet(get, vnet, major, *, empty, source="postgres"):
    require(source in ("postgres", "neo4j44"), "Unsupported source subnet")
    subnet = vnet + f"/subnets/p2-{source}-pg{major}"
    row = get(subnet)
    props = row["properties"]
    prefixes = NEO4J44_PREFIXES if source == "neo4j44" else PREFIXES
    require(props["addressPrefix"] == prefixes[major] and props["defaultOutboundAccess"] is False
            and props["provisioningState"] == "Succeeded" and props["privateEndpointNetworkPolicies"] == "Enabled"
            and not any(props.get(k) for k in ("natGateway", "routeTable", "addressPrefixes"))
            and not any(isinstance(v, list) and v for k, v in props.items() if not (k == "ipConfigurations" and not empty)),
            f"PG{major}: source subnet is not isolated or has unexpected consumers")
    attached = props.get("networkSecurityGroup")
    if attached is not None:
        expected = policy_nsg(vnet, major, source=source)
        require(attached["id"].lower() == expected.lower(), f"PG{major}: foreign source subnet NSG")
        nsg = get(expected)
        p = nsg["properties"]
        require(nsg["location"] == "japaneast" and p["provisioningState"] == "Succeeded" and p["securityRules"] == []
                and not p.get("networkInterfaces")
                and all(v["id"].lower() == subnet.lower() for v in p.get("subnets", ())),
                f"PG{major}: retained policy NSG has custom rules or foreign consumers")
    return row
