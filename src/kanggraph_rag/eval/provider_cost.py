"""Retain provider charges; convert only under an explicit currency policy."""

import math

POLICIES = {"unknown", "usd_assumed", "usd_verified"}


def cost_policy(value):
    if value not in POLICIES:
        raise ValueError("reported_cost_policy must be unknown, usd_assumed or usd_verified")
    return value


def provider_cost_fields(value, policy):
    cost_policy(policy)
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        return {}
    result = {"reported_cost": float(value)}
    if policy != "unknown":
        result.update(
            cost_usd=float(value),
            cost_basis="provider_usd_assumed" if policy == "usd_assumed" else "provider_usd",
            status="estimated" if policy == "usd_assumed" else "reported",
        )
    return result
