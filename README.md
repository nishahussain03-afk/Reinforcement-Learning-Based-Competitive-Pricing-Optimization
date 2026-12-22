
# Reinforcement Learning-Based Competitive Pricing Optimization

## Project Overview

This project implements a Reinforcement Learning-based competitive pricing system for two competing food delivery platforms: **FoodExpress** and **QuickBite**.

Both platforms learn to optimize their delivery fees through repeated interactions in a simulated market. Q-Learning is used to identify pricing strategies that improve their profits while considering customer demand and competitor pricing.

## Objectives

- Define two competing food delivery platforms.
- Identify possible delivery fee actions for both platforms.
- Model customer demand based on delivery fees.
- Simulate market demand, revenue, and profit.
- Implement Reinforcement Learning using Q-Learning.
- Evaluate learning performance and compare pricing strategies.
- Identify profitable pricing decisions through repeated interactions.

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Reinforcement Learning
- Q-Learning

## Project Structure

```text
Reinforcement_Learning_Competitive_Pricing/
│
├── data/
│   └── README.txt
│
├── models/
│   └── README.txt
│
├── results/
│   └── README.txt
│
├── src/
│   ├── __init__.py
│   ├── environment.py
│   ├── demand_model.py
│   ├── market_simulator.py
│   ├── q_learning.py
│   ├── evaluation.py
│   └── visualization.py
│
├── main.py
├── requirements.txt
└── README.md
```

## Market Environment

The simulation considers two competing food delivery platforms:

1. **FoodExpress**
2. **QuickBite**

### Simulation Parameters

| Parameter | Value |
|---|---:|
| Number of platforms | 2 |
| Potential customers per round | 1,000 |
| Delivery fee options | ₹10, ₹20, ₹30, ₹40, ₹50 |
| Operating cost per order | ₹20 |
| Demand sensitivity | 0.05 |
| Training episodes | 10,000 |
| Learning algorithm | Q-Learning |

## Demand Model

Customer demand is influenced by the delivery fees charged by both platforms.

The probability of customers choosing FoodExpress is calculated as:

\[
P_A = \frac{e^{-kF_A}}{e^{-kF_A}+e^{-kF_B}}
\]

The probability of choosing QuickBite is:

\[
P_B = 1-P_A
\]

Where:

- \(F_A\) = FoodExpress delivery fee
- \(F_B\) = QuickBite delivery fee
- \(k\) = Demand sensitivity
- \(P_A\) and \(P_B\) = Customer choice probabilities

## Revenue and Profit Calculation

**Revenue:**

\[
Revenue = Delivery\ Fee \times Number\ of\ Orders
\]

**Profit:**

\[
Profit = (Delivery\ Fee - Operating\ Cost) \times Number\ of\ Orders
\]

---

<img width="694" height="179" alt="image" src="https://github.com/user-attachments/assets/76b119d1-f826-4ecd-83d0-2d0ae425c628" />

---

## Reinforcement Learning

The project uses **Q-Learning**, a model-free Reinforcement Learning algorithm.

Both platforms independently learn their pricing strategies by interacting with the simulated market.

### Learning Process

1. Observe the current market state.
2. Select a delivery fee.
3. Calculate customer demand and profit.
4. Receive a reward based on the profit earned.
5. Update the Q-table.
6. Repeat the process to improve pricing decisions.

### Q-Learning Formula

\[
Q(s,a) \leftarrow Q(s,a) + \alpha [r + \gamma \max Q(s',a') - Q(s,a)]
\]

Where:

- \(Q(s,a)\) = Current Q-value
- \(\alpha\) = Learning rate
- \(r\) = Reward
- \(\gamma\) = Discount factor
- \(s'\) = Next state

## Installation and Execution

### Step 1: Clone the Repository

Replace `YOUR-USERNAME` with your GitHub username.

```bash
git clone https://github.com/YOUR-USERNAME/Reinforcement-Learning-Based-Competitive-Pricing-Optimization.git
```

### Step 2: Open the Project Folder

```bash
cd Reinforcement-Learning-Based-Competitive-Pricing-Optimization
```

### Step 3: Install Required Libraries

```bash
python -m pip install -r requirements.txt
```

### Step 4: Run the Project

```bash
python main.py
```

## Expected Outputs

After successful execution, the project generates the following outputs:

### 1. Training Results

- Customer demand for both platforms.
- Selected delivery fees.
- Revenue and profit values.
- Learning rewards across training episodes.

### 2. Q-Tables

The learned Q-values for both FoodExpress and QuickBite are saved in the `models/` folder.

### 3. Visualizations

The `results/` folder contains:

- `profit_learning.png` – Profit learning performance.
- `pricing_strategy.png` – Delivery fee selection during training.
- `final_profit_comparison.png` – Final profit comparison between platforms.
- `fixed_price_baseline.csv` – Results from the fixed-price comparison.

### 4. CSV Results

The `data/` folder stores training results in CSV format for further analysis.

## Evaluation

The learned pricing strategies are evaluated by comparing the platforms' profits with a fixed delivery fee baseline of ₹30.

This comparison helps understand how Reinforcement Learning changes pricing decisions and affects platform profitability.

## Conclusion

This project demonstrates how Reinforcement Learning can be applied to competitive pricing optimization in a food delivery market.

Through Q-Learning, two competing platforms learn delivery fee strategies based on customer demand, competitor pricing, and profit rewards.

The simulation provides an understanding of how intelligent pricing strategies can support better business decisions in competitive environments.

## Future Enhancements

- Introduce more competing platforms.
- Include changing customer preferences.
- Consider promotional discounts and delivery costs.
- Implement advanced algorithms such as Deep Q-Networks (DQN).
- Test the model using real-world pricing and demand data.

## Author

**Afreen Nisha M.**

## Project Type

Machine Learning / Reinforcement Learning Assignment

**Topic:** Reinforcement Learning-Based Competitive Pricing Optimization
