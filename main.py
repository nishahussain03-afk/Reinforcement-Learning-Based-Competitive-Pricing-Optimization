"""Run the competitive pricing reinforcement-learning experiment."""
import os
import sys
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from src.evaluation import train_agents, evaluate_fixed_pricing
from src.environment import DELIVERY_FEES
from src.visualization import create_charts

def main():
    results_dir = os.path.join(ROOT, "results")
    data_dir = os.path.join(ROOT, "data")
    models_dir = os.path.join(ROOT, "models")
    for folder in (results_dir, data_dir, models_dir):
        os.makedirs(folder, exist_ok=True)

    episodes = 10000
    training, agent_a, agent_b = train_agents(episodes=episodes)
    training.to_csv(os.path.join(data_dir, "training_results.csv"), index=False)
    create_charts(training, results_dir)

    # Save learned Q-tables for later inspection/reuse.
    pd.DataFrame(agent_a.q).to_csv(os.path.join(models_dir, "foodexpress_q_table.csv"), index=False)
    pd.DataFrame(agent_b.q).to_csv(os.path.join(models_dir, "quickbite_q_table.csv"), index=False)

    baseline = evaluate_fixed_pricing()
    baseline.to_csv(os.path.join(results_dir, "fixed_price_baseline.csv"), index=False)

    recent = training.tail(episodes // 10)
    print("\\nTRAINING SUMMARY (last 10% of episodes)")
    print(f"FoodExpress average profit: ₹{recent['profit_a'].mean():,.2f}")
    print(f"QuickBite average profit:   ₹{recent['profit_b'].mean():,.2f}")
    print(f"FoodExpress average fee:     ₹{recent['fee_a'].mean():.2f}")
    print(f"QuickBite average fee:       ₹{recent['fee_b'].mean():.2f}")
    print("\\nFIXED PRICING BASELINE (₹30 each)")
    print(f"FoodExpress average profit: ₹{baseline['profit_a'].mean():,.2f}")
    print(f"QuickBite average profit:   ₹{baseline['profit_b'].mean():,.2f}")
    print("\\nFiles saved in data/, models/, and results/.")

if __name__ == "__main__":
    main()
