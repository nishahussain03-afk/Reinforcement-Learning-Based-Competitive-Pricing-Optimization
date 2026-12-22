"""Create training and profit comparison charts."""
import os
import matplotlib.pyplot as plt
import pandas as pd

def create_charts(training, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    window = max(1, min(200, len(training)//50))
    smooth = training.set_index("episode")[["profit_a", "profit_b"]].rolling(window).mean()

    plt.figure(figsize=(10, 5))
    plt.plot(smooth.index, smooth["profit_a"], label="FoodExpress")
    plt.plot(smooth.index, smooth["profit_b"], label="QuickBite")
    plt.title(f"Moving Average Profit (window={window})")
    plt.xlabel("Episode")
    plt.ylabel("Profit (₹)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "profit_learning.png"), dpi=150)
    plt.close()

    plt.figure(figsize=(10, 5))
    plt.plot(training["episode"], training["fee_a"], alpha=0.65, label="FoodExpress")
    plt.plot(training["episode"], training["fee_b"], alpha=0.65, label="QuickBite")
    plt.title("Delivery Fee Choices During Training")
    plt.xlabel("Episode")
    plt.ylabel("Delivery fee (₹)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "pricing_strategy.png"), dpi=150)
    plt.close()

    tail = training.tail(max(1, len(training)//10))
    plt.figure(figsize=(8, 5))
    plt.bar(["FoodExpress", "QuickBite"],
            [tail["profit_a"].mean(), tail["profit_b"].mean()])
    plt.title("Average Profit in Final 10% of Training")
    plt.ylabel("Average profit per round (₹)")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "final_profit_comparison.png"), dpi=150)
    plt.close()
