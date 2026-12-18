import pickle
import numpy as np


class QLearningAgent:
    """Agente Q-Learning tabular implementado desde cero usando un diccionario."""

    def __init__(self, n_actions: int, cfg: dict, seed: int = 42):
        self.n_actions = int(n_actions)
        self.alpha = float(cfg.get("alpha", 0.2))
        self.gamma = float(cfg.get("gamma", 0.99))
        self.eps_start = float(cfg.get("eps_start", 1.0))
        self.eps_end = float(cfg.get("eps_end", 0.05))
        self.eps_decay_steps = int(cfg.get("eps_decay_steps", 15000))

        self.total_steps = 0
        self.rng = np.random.default_rng(seed)
        self.q_table: dict[tuple, np.ndarray] = {}

    def get_epsilon(self) -> float:
        frac = min(1.0, self.total_steps / max(1, self.eps_decay_steps))
        return self.eps_start + frac * (self.eps_end - self.eps_start)

    def select_action(self, state: tuple, eval_mode: bool = False) -> int:
        if not eval_mode:
            eps = self.get_epsilon()
            self.total_steps += 1
            if self.rng.random() < eps:
                return int(self.rng.integers(0, self.n_actions))

        q_vals = self.q_table.get(state)
        if q_vals is None:
            return int(self.rng.integers(0, self.n_actions))

        max_q = float(np.max(q_vals))
        best_actions = np.flatnonzero(q_vals == max_q)
        return int(self.rng.choice(best_actions))

    def update(
        self,
        state: tuple,
        action: int,
        reward: float,
        next_state: tuple,
        terminated: float,
    ) -> float:
        if state not in self.q_table:
            self.q_table[state] = np.zeros(self.n_actions, dtype=np.float32)

        next_q_vals = self.q_table.get(next_state)
        max_next_q = float(np.max(next_q_vals)) if next_q_vals is not None else 0.0

        target = float(reward) + self.gamma * max_next_q * (1.0 - float(terminated))
        td_error = target - float(self.q_table[state][action])
        self.q_table[state][action] += self.alpha * td_error
        return abs(td_error)

    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump(self.q_table, f)

    def load(self, path: str):
        with open(path, "rb") as f:
            self.q_table = pickle.load(f)
