"""Agen Tabular Q-Learning murni (tanpa aturan strategi manual).

Rumus update Q-Learning:
    Q(s, a) <- Q(s, a) + alpha * [reward + gamma * max_{a'} Q(s', a') - Q(s, a)]
"""

from __future__ import annotations

import random
from typing import Dict, List, Optional


class QLearningAgent:
    """Agen Q-Learning dengan Q-Table berbasis dictionary."""

    def __init__(self, marker: str, rng: Optional[random.Random] = None) -> None:
        if marker not in ("X", "O"):
            raise ValueError("Marker harus 'X' atau 'O'.")
        self.marker = marker
        self.rng = rng or random.Random()
        # Struktur: q_table[state_str][action_int] = q_value_float
        self.q_table: Dict[str, Dict[int, float]] = {}

    def get_q(self, state: str, action: int) -> float:
        """Ambil Q(s, a); default 0.0 jika belum pernah dikunjungi."""
        state_actions = self.q_table.get(state)
        if state_actions is None:
            return 0.0
        return state_actions.get(action, 0.0)

    def get_action_values(self, state: str, valid_actions: List[int]) -> Dict[int, float]:
        """Ambil seluruh nilai Q untuk aksi valid pada suatu state."""
        state_actions = self.q_table.get(state)
        if state_actions is None:
            return {a: 0.0 for a in valid_actions}
        return {a: state_actions.get(a, 0.0) for a in valid_actions}

    def choose_action(
        self,
        state: str,
        valid_actions: List[int],
        epsilon: float = 0.0,
        deterministic: bool = False,
    ) -> int:
        """Pilih aksi menggunakan kebijakan epsilon-greedy.

        - Dengan probabilitas `epsilon`: eksplorasi (pilih aksi valid acak).
        - Selain itu: eksploitasi (pilih aksi dengan Q-value tertinggi).
        """
        if not valid_actions:
            raise ValueError("Tidak ada aksi valid yang tersisa.")

        if epsilon > 0.0 and self.rng.random() < epsilon:
            return self.rng.choice(valid_actions)

        state_actions = self.q_table.get(state)
        if not state_actions:
            return valid_actions[0] if deterministic else self.rng.choice(valid_actions)

        best_q = -float("inf")
        best_actions: List[int] = []
        for a in valid_actions:
            q_val = state_actions.get(a, 0.0)
            if q_val > best_q + 1e-12:
                best_q = q_val
                best_actions = [a]
            elif abs(q_val - best_q) <= 1e-12:
                best_actions.append(a)

        return best_actions[0] if deterministic else self.rng.choice(best_actions)

    def update(
        self,
        state: str,
        action: int,
        reward: float,
        next_state: Optional[str],
        next_valid_actions: List[int],
        done: bool,
        alpha: float,
        gamma: float,
    ) -> float:
        """Perbarui Q(s, a) menggunakan persamaan Q-Learning."""
        state_actions = self.q_table.get(state)
        if state_actions is None:
            state_actions = {}
            self.q_table[state] = state_actions

        old_q = state_actions.get(action, 0.0)

        if done or next_state is None or not next_valid_actions:
            max_next_q = 0.0
        else:
            next_actions = self.q_table.get(next_state)
            if next_actions is None:
                max_next_q = 0.0
            else:
                max_next_q = max(next_actions.get(a, 0.0) for a in next_valid_actions)

        td_target = reward + gamma * max_next_q
        new_q = old_q + alpha * (td_target - old_q)
        state_actions[action] = new_q
        return new_q

    def export_q_table(self, decimals: int = 4) -> Dict[str, Dict[str, float]]:
        """Ekspor Q-Table ke format JSON-friendly (key aksi berupa string)."""
        exported: Dict[str, Dict[str, float]] = {}
        for state in sorted(self.q_table.keys()):
            actions = self.q_table[state]
            exported[state] = {
                str(action): round(val, decimals)
                for action, val in sorted(actions.items())
            }
        return exported

    def load_q_table(self, raw_table: Dict[str, Dict[str, float]]) -> None:
        """Muat Q-Table dari hasil ekspor JSON."""
        self.q_table = {
            state: {int(action): float(val) for action, val in actions.items()}
            for state, actions in raw_table.items()
        }
