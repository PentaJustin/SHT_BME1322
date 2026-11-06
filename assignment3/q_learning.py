"""Ordered offline Q-learning and epsilon-greedy online exploration."""

import math
import random


class QLearningAgent:
    def __init__(self, states, actions, gamma: float = 0.9, alpha: float = 0.5,
                 epsilon: float = 0.3, epsilon_decay: float = 0.995,
                 epsilon_min: float = 0.05, seed=None):
        self.states = list(states)
        self.actions = list(actions)
        if not self.states or len(set(self.states)) != len(self.states):
            raise ValueError("states must be nonempty and unique")
        if not self.actions or len(set(self.actions)) != len(self.actions):
            raise ValueError("actions must be nonempty and unique")
        parameters = [gamma, alpha, epsilon, epsilon_decay, epsilon_min]
        if not all(math.isfinite(x) for x in parameters):
            raise ValueError("parameters must be finite")
        if not 0 <= gamma < 1 or not 0 < alpha <= 1:
            raise ValueError("require 0 <= gamma < 1 and 0 < alpha <= 1")
        if not 0 <= epsilon_min <= epsilon <= 1 or not 0 < epsilon_decay <= 1:
            raise ValueError("invalid exploration parameters")
        self.gamma = float(gamma)
        self.alpha = float(alpha)
        self.epsilon = float(epsilon)
        self.epsilon_decay = float(epsilon_decay)
        self.epsilon_min = float(epsilon_min)
        self.rng = random.Random(seed)
        self.q = {(s, a): 0.0 for s in self.states for a in self.actions}
        self.update_counts = dict.fromkeys(self.q, 0)

    def learn(self, episodes: list, mode: str = "fixed"):
        """Process every transition once in its supplied order.

        mode is retained for the course protocol; neither action sampling nor
        exploration-rate decay occurs in offline learning, for any mode.
        """
        for episode in episodes:
            for transition in episode:
                self.update(*transition)

    def update(self, state, action, reward, next_state, done: bool):
        target = float(reward)
        if not done:
            target += self.gamma * max(self.q[(next_state, a)]
                                       for a in self.actions)
        pair = (state, action)
        self.q[pair] += self.alpha * (target - self.q[pair])
        self.update_counts[pair] += 1

    def get_q_value(self, state, action) -> float:
        return float(self.q[(state, action)])

    def get_policy(self, state):
        return max(self.actions, key=lambda a: self.q[(state, a)])

    def select_action(self, state):
        """Used only by the additional online experiment."""
        if self.rng.random() < self.epsilon:
            return self.rng.choice(self.actions)
        return self.get_policy(state)

    def decay_epsilon(self):
        """Apply once after an online episode for the decaying schedule."""
        self.epsilon = max(self.epsilon_min,
                           self.epsilon * self.epsilon_decay)
