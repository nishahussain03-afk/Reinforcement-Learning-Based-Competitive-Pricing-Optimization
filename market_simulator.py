"""Market simulation: customer allocation, revenue, and operating profit."""
import numpy as np
from .environment import TOTAL_CUSTOMERS, OPERATING_COST_PER_ORDER, DEMAND_SENSITIVITY
from .demand_model import demand_probabilities

class MarketSimulator:
    def __init__(self, seed=42):
        self.rng = np.random.default_rng(seed)

    def step(self, fee_a, fee_b):
        p_a, p_b = demand_probabilities(fee_a, fee_b, DEMAND_SENSITIVITY)
        # Each customer chooses one of the two platforms.
        orders_a = int(self.rng.binomial(TOTAL_CUSTOMERS, p_a))
        orders_b = TOTAL_CUSTOMERS - orders_a
        revenue_a, revenue_b = fee_a * orders_a, fee_b * orders_b
        profit_a = (fee_a - OPERATING_COST_PER_ORDER) * orders_a
        profit_b = (fee_b - OPERATING_COST_PER_ORDER) * orders_b
        return {
            "fee_a": fee_a, "fee_b": fee_b,
            "orders_a": orders_a, "orders_b": orders_b,
            "revenue_a": revenue_a, "revenue_b": revenue_b,
            "profit_a": profit_a, "profit_b": profit_b,
            "probability_a": p_a, "probability_b": p_b
        }
