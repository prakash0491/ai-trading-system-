"""Cash equity paper estimates in rupees. Rates are assumptions, not contract notes."""
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from math import isfinite

D = Decimal


def money(value):
    return float(D(str(value)).quantize(D(".01"), rounding=ROUND_HALF_UP))


@dataclass(frozen=True)
class Fees:
    # Percent of turnover, except the rupee minimum and maximum.
    brokerage: float = 0.1
    minimum: float = 5
    maximum: float = 20
    stt: float = 0.025
    exchange_charges: float = 0.0030699
    gst: float = 18
    stamp_duty: float = 0.003
    regulatory: float = 0.0001
    slippage_percent: float = 0.05
    ipft: float = 0.0  # Legacy historical schedule omitted the NSE investor protection charge.

    @classmethod
    def forward(cls):
        """NSE equity intraday paper tariff, charged per simulated side."""
        return cls(ipft=0.0000001)

    def __post_init__(self):
        if not all(isfinite(v) and v >= 0 for v in vars(self).values()):
            raise ValueError("Invalid fee")
        if self.minimum > self.maximum or self.slippage_percent >= 100:
            raise ValueError("Invalid tariff")

    @classmethod
    def zero(cls):
        return cls(**dict.fromkeys(cls.__dataclass_fields__, 0))

    def charge(self, price, qty, side):
        if side not in ("BUY", "SELL") or not isinstance(qty, int) or qty < 1:
            raise ValueError("Invalid execution")
        if not isfinite(price) or price <= 0:
            raise ValueError("Invalid price")
        unit = D(str(price)) * qty / 100
        brokerage = min(D(str(self.maximum)), max(D(str(self.minimum)), unit * D(str(self.brokerage))))
        taxable = brokerage + unit * (D(str(self.exchange_charges)) + D(str(self.regulatory))
                                      + D(str(self.ipft)))
        levy = self.stamp_duty if side == "BUY" else self.stt
        return money(taxable * (1 + D(str(self.gst))/100) + unit * D(str(levy)))

    def fill(self, price, side):
        if side not in ("BUY", "SELL"):
            raise ValueError("Invalid side")
        offset = D(str(self.slippage_percent)) / 100
        return money(D(str(price)) * (1 + offset if side == "BUY" else 1 - offset))

    def quantity(self, entry, stop, target, cash, budget, limit, gap_percent=0.1):
        """Largest feasible whole quantity at an already slipped entry. Long only."""
        if not all(isfinite(x) for x in (entry, stop, target, cash, budget, gap_percent)):
            return 0
        if not 0 < stop < entry < target or min(cash, budget, limit) <= 0 or not 0 <= gap_percent < 100:
            return 0
        worst = self.fill(stop * (1-gap_percent/100), "SELL")
        goal = self.fill(target, "SELL")
        if worst <= 0 or goal <= entry:
            return 0
        upper = min(limit, int(cash / entry), int(budget / (entry - worst)) + 1)
        for qty in range(upper, 0, -1):
            outlay = money(entry * qty + self.charge(entry, qty, "BUY"))
            loss = money(outlay - worst * qty + self.charge(worst, qty, "SELL"))
            gain = money(goal * qty - self.charge(goal, qty, "SELL") - outlay)
            if outlay <= cash and loss <= budget and gain > 0:
                return qty
        return 0
