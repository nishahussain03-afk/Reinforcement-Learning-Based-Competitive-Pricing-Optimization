"""Training and baseline evaluation for the two pricing agents."""
import numpy as np
import pandas as pd
from .environment import DELIVERY_FEES
from .market_simulator import MarketSimulator
from .q_learning import QLearningAgent

N_ACTIONS = len(DELIVERY_FEES)
N_STATES = N_ACTIONS * N_ACTIONS

def encode_state(previous_action_a, previous_action_b):
    return previous_action_a * N_ACTIONS + previous_action_b

def train_agents(episodes=10000, seed=42):
    market = MarketSimulator(seed=seed)
    agent_a = QLearningAgent(N_STATES, N_ACTIONS, seed=seed+1)
    agent_b = QLearningAgent(N_STATES, N_ACTIONS, seed=seed+2)
    rows = []
    state = encode_state(2, 2)

    for episode in range(episodes):
        action_a = agent_a.choose_action(state)
        action_b = agent_b.choose_action(state)
        result = market.step(DELIVERY_FEES[action_a], DELIVERY_FEES[action_b])
        next_state = encode_state(action_a, action_b)

        # Scale rewards to keep Q-values numerically manageable.
        agent_a.update(state, action_a, result["profit_a"] / 10000, next_state)
        agent_b.update(state, action_b, result["profit_b"] / 10000, next_state)

        rows.append({
            "episode": episode + 1,
            "action_a": action_a, "action_b": action_b,
            **result
        })
        state = next_state
        agent_a.decay_exploration()
        agent_b.decay_exploration()

    return pd.DataFrame(rows), agent_a, agent_b

def evaluate_fixed_pricing(fee_a=30, fee_b=30, rounds=1000, seed=2026):
    market = MarketSimulator(seed=seed)
    rows = [market.step(fee_a, fee_b) for _ in range(rounds)]
    return pd.DataFrame(rows)
