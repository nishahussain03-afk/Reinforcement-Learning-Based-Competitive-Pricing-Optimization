"""Independent tabular Q-learning agents for two competing platforms."""
import numpy as np

class QLearningAgent:
    def __init__(self, n_states, n_actions, learning_rate=0.12,
                 discount_factor=0.90, epsilon=1.0, epsilon_min=0.03,
                 epsilon_decay=0.9995, seed=0):
        self.q = np.zeros((n_states, n_actions), dtype=float)
        self.alpha = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.rng = np.random.default_rng(seed)

    def choose_action(self, state):
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.q.shape[1]))
        return int(np.argmax(self.q[state]))

    def update(self, state, action, reward, next_state):
        old_value = self.q[state, action]
        target = reward + self.gamma * np.max(self.q[next_state])
        self.q[state, action] = old_value + self.alpha * (target - old_value)

    def decay_exploration(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
