"""Empirical model estimation and synchronous value iteration (Protocol v1)."""

import math


class ModelBasedAgent:
    def __init__(self, states, actions, gamma: float = 0.9, seed=None):
        self.states = list(states)
        self.actions = list(actions)
        if not self.states or len(set(self.states)) != len(self.states):
            raise ValueError("states must be nonempty and unique")
        if not self.actions or len(set(self.actions)) != len(self.actions):
            raise ValueError("actions must be nonempty and unique")
        if not math.isfinite(gamma) or not 0 <= gamma < 1:
            raise ValueError("gamma must be in [0, 1)")
        self.gamma = float(gamma)
        self.seed = seed  # Estimation and planning are deterministic.
        self._reset_model()

    def _reset_model(self):
        pairs = [(s, a) for s in self.states for a in self.actions]
        self.counts = {pair: 0 for pair in pairs}
        self.transition_counts = {
            pair: dict.fromkeys(self.states, 0) for pair in pairs
        }
        self.reward_sums = dict.fromkeys(pairs, 0.0)
        self.transitions = {
            pair: dict.fromkeys(self.states, 1.0 / len(self.states))
            for pair in pairs
        }
        self.rewards = dict.fromkeys(pairs, 0.0)
        self.values = dict.fromkeys(self.states, 0.0)
        self.iterations = 0
        self.delta = 0.0
        self.converged = False

    def learn_model(self, episodes: list):
        """Replace the model with count/mean estimates from these episodes.

        Protocol v1 defines a P/R model: done delimits the supplied episodes,
        but is not an extra factor in its prescribed Bellman equation.
        """
        self._reset_model()
        for episode in episodes:
            for state, action, reward, next_state, _done in episode:
                pair = (state, action)
                self.transition_counts[pair][next_state] += 1
                self.counts[pair] += 1
                self.reward_sums[pair] += float(reward)
        for pair, count in self.counts.items():
            if count:
                self.transitions[pair] = {
                    ns: n / count
                    for ns, n in self.transition_counts[pair].items()
                }
                self.rewards[pair] = self.reward_sums[pair] / count

    def _action_value(self, state, action, values):
        pair = (state, action)
        continuation = sum(
            probability * values[ns]
            for ns, probability in self.transitions[pair].items()
        )
        return self.rewards[pair] + self.gamma * continuation

    def run_value_iteration(self, theta: float = 1e-4,
                            max_iterations: int = 1000):
        if not math.isfinite(theta) or theta <= 0:
            raise ValueError("theta must be positive and finite")
        if not isinstance(max_iterations, int) or max_iterations < 1:
            raise ValueError("max_iterations must be a positive integer")
        self.values = dict.fromkeys(self.states, 0.0)
        self.converged = False
        for iteration in range(1, max_iterations + 1):
            old_values = self.values
            # Every state reads the same previous sweep, never partial updates.
            new_values = {
                state: max(self._action_value(state, action, old_values)
                           for action in self.actions)
                for state in self.states
            }
            self.delta = max(abs(new_values[s] - old_values[s])
                             for s in self.states)
            self.values = new_values
            self.iterations = iteration
            if self.delta < theta:
                self.converged = True
                break

    def get_transition(self, state, action) -> dict:
        return dict(self.transitions[(state, action)])

    def get_reward(self, state, action) -> float:
        return float(self.rewards[(state, action)])

    def get_value(self, state) -> float:
        return float(self.values[state])

    def get_policy(self, state):
        # max returns the first maximum, preserving the given action order.
        return max(self.actions,
                   key=lambda a: self._action_value(state, a, self.values))
