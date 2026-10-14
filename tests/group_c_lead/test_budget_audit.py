import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "group_c_audit", Path(__file__).parents[2] / "scripts/group_c_audit.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_settlement_is_delta_and_unresolved_reservation_counts():
    rows = [
        {"tag": "s3-gc-models", "status": "reserved", "request_id": "a", "cost_usd": .5},
        {"tag": "s3-gc-models", "status": "settled", "request_id": "a", "cost_usd": -.4},
        {"tag": "s3-gc-speed", "status": "reserved", "request_id": "b", "cost_usd": .2},
        {"tag": "other", "cost_usd": 100},
    ]
    result = module.budget_report(rows)
    assert result["accounted_usd_including_unresolved_reservations"] == .3
    assert result["unresolved_reservations"] == 1
    assert result["within_caps"]


def test_tag_cap_and_unknown_tag_fail_closed():
    assert not module.budget_report([
        {"tag": "s3-gc-safety", "cost_usd": 1.01}])["within_caps"]
    with pytest.raises(ValueError):
        module.budget_report([{"tag": "s3-gc-extra", "cost_usd": 0}])


@pytest.mark.parametrize("amount", ["nan", "Infinity", "-0.1"])
def test_invalid_accounting_is_rejected(amount):
    with pytest.raises(ValueError):
        module.budget_report([{"tag": "s3-gc-models", "cost_usd": amount}])
