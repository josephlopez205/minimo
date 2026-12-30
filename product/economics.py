"""Data volume and business-case arithmetic (sections 6 and 7 of Product_Plan.md).

The dashboard repeats these formulas in web/dashboard.js; tests/test_site.py and the
browser check compare the two.
"""
BYTES_PER_VALUE = 4
WINDOWS_PER_HOUR = 3600 / 1.28          # a new window starts every 1.28 s

# Cautious starting inputs. Prices: see business-case.md for sources and dates.
DEFAULTS = {
    "users": 1000,
    "hours_per_day": 8,
    "months_kept": 12,
    "transfer_price": 0.0,              # USD per GB into the cloud
    "storage_price": 0.023,             # USD per GB-month
    "running_cost": 30.51,              # USD per month, one t3.medium: 0.0418 x 730 h
    "cost_per_wrong_window": 0.0001,    # USD; an assumption, not a measurement
}


def windows_per_month(hours_per_day):
    return WINDOWS_PER_HOUR * hours_per_day * 30


def gb_per_month(values, hours_per_day):
    return values * BYTES_PER_VALUE * windows_per_month(hours_per_day) / 1e9


def net_value(d, loss, **inputs):
    """Monthly figures in USD for all users.

    loss is the cross-validated macro-F1 loss at d. It stands in for the share of
    windows that become wrong, because cross-validation scores exist for every d.
    """
    p = {**DEFAULTS, **inputs}
    saved = gb_per_month(561, p["hours_per_day"]) - gb_per_month(d, p["hours_per_day"])
    saving = p["users"] * saved * (p["transfer_price"] + p["storage_price"] * p["months_kept"])
    wrong = p["users"] * windows_per_month(p["hours_per_day"]) * max(loss, 0)
    return {"gb_saved_per_user": saved, "saving": saving, "running_cost": p["running_cost"],
            "extra_wrong_windows": wrong, "error_cost": wrong * p["cost_per_wrong_window"],
            "net": saving - p["running_cost"] - wrong * p["cost_per_wrong_window"],
            "break_even_error_cost": (saving - p["running_cost"]) / wrong if wrong > 0 else None}
