"""Retain provider charges; convert only under an explicit currency policy."""

import math

POLICIES = {"unknown", "usd_assumed", "usd_verified"}


def cost_policy(value):
    if not isinstance(value, str) or value not in POLICIES:
        raise ValueError("reported_cost_policy must be unknown, usd_assumed or usd_verified")
    return value


def valid_reported_cost(value):
    if type(value) not in (int, float):
        return None
    try:
        amount = float(value)
    except OverflowError:
        return None
    if not math.isfinite(amount) or amount < 0:
        return None
    return amount


def provider_cost_fields(value, policy):
    cost_policy(policy)
    amount = valid_reported_cost(value)
    if amount is None:
        return {}
    result = {"reported_cost": amount}
    if policy != "unknown":
        result.update(
            cost_usd=amount,
            cost_basis="provider_usd_assumed" if policy == "usd_assumed" else "provider_usd",
            status="estimated" if policy == "usd_assumed" else "reported",
        )
    return result
