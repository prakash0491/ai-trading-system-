import pytest
from app.economics import Fees, money


def test_minimum_makes_example_infeasible():
    f = Fees()
    assert f.charge(100, 8, "BUY") > 5
    assert f.charge(100, 8, "SELL") > f.charge(100, 8, "BUY")
    assert f.quantity(100, 99, 100.5, 1000, 2.5, 8) == 0
    assert f.quantity(100, 99, 100.5, 1000, 100, 8) == 0
    assert f.quantity(100, 99, 120, 1000, 2.5, 8) == 0


def test_forward_tariff_and_decimal_slippage():
    fees = Fees.forward()
    assert fees.ipft == 0.0000001
    # INR 10,000 turnover: brokerage 10, transaction/SEBI/IPFT 0.317,
    # GST 1.85706 and stamp duty 0.30 or sell STT 2.50.
    assert fees.charge(500,20,"BUY") == 12.47
    assert fees.charge(500,20,"SELL") == 14.67
    assert fees.fill(90, "BUY") == 90.05
    assert fees.fill(90, "SELL") == 89.96


def test_tariff_and_rounding():
    f = Fees(stt=0, exchange_charges=0, stamp_duty=0, gst=0, regulatory=0)
    assert [f.charge(p, 10, "BUY") for p in (100, 1000, 3000)] == [5, 10, 20]
    assert money(1.005) == 1.01
    assert f.fill(100, "BUY") == 100.05
    assert f.fill(100, "SELL") == 99.95


@pytest.mark.parametrize("budget", [1, 10, 25, 60, 1000])
def test_affordable_and_within_budget(budget):
    f = Fees()
    qty = f.quantity(100, 98, 105, 1000, budget, 20)
    feasible = [0]
    for n in range(1, 21):
        cost = 100*n + f.charge(100, n, "BUY")
        worst = f.fill(98*.999, "SELL")
        goal = f.fill(105, "SELL")
        if (cost <= 1000 and cost - worst*n + f.charge(worst, n, "SELL") <= budget
                and goal*n - f.charge(goal, n, "SELL") > cost):
            feasible.append(n)
    assert qty == max(feasible)


@pytest.mark.parametrize("price", [0, -1, float("nan"), float("inf")])
def test_invalid(price):
    assert Fees().quantity(price, 99, 110, 1000, 100, 10) == 0
    with pytest.raises(ValueError):
        Fees().charge(price, 1, "BUY")
    with pytest.raises(ValueError):
        Fees(stt=-1)
