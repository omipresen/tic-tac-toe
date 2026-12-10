"""Evaluator independen untuk mengukur kemampuan AI hasil Q-Learning.

CATATAN PENTING:
Lawan-lawan di file ini (Random, Heuristic 1-step, dan Optimal Minimax)
HANYA dipakai untuk EVALUASI/PENGUJIAN, sama sekali TIDAK dipakai untuk
melatih AI atau menyisipkan aturan ke agen Q-Learning.
"""

from __future__ import annotations

import random
from functools import lru_cache
from typing import Callable, Dict, List, Tuple

from env import (
    TicTacToeEnv,
    check_winner_state,
    valid_actions_from_state,
)
from q_agent import QLearningAgent

PolicyFn = Callable[[str, List[int]], int]


def make_random_policy(rng: random.Random) -> PolicyFn:
    """Lawan acak: memilih kotak kosong secara seragam."""

    def policy(state: str, valid_actions: List[int]) -> int:
        return rng.choice(valid_actions)

    return policy


def make_heuristic_policy(marker: str, rng: random.Random) -> PolicyFn:
    """Lawan kasual (1-step lookahead): langsung menang jika bisa, langsung blok jika terancam, sisanya acak."""
    opponent = "O" if marker == "X" else "X"

    def policy(state: str, valid_actions: List[int]) -> int:
        # 1. Cek apakah bisa menang dalam 1 langkah
        for a in valid_actions:
            nxt = state[:a] + marker + state[a + 1 :]
            if check_winner_state(nxt) == marker:
                return a
        # 2. Cek apakah harus blok lawan yang 1 langkah lagi menang
        for a in valid_actions:
            nxt = state[:a] + opponent + state[a + 1 :]
            if check_winner_state(nxt) == opponent:
                return a
        return rng.choice(valid_actions)

    return policy


@lru_cache(maxsize=None)
def _minimax_value(state: str, turn: str) -> int:
    """Nilai minimax dari sudut pandang X (+1 X menang, -1 O menang, 0 seri)."""
    result = check_winner_state(state)
    if result == "X":
        return 1
    if result == "O":
        return -1
    if result == "tie":
        return 0

    actions = valid_actions_from_state(state)
    if turn == "X":
        best = -2
        for a in actions:
            nxt = state[:a] + "X" + state[a + 1 :]
            val = _minimax_value(nxt, "O")
            if val > best:
                best = val
                if best == 1:
                    break
        return best
    else:
        best = 2
        for a in actions:
            nxt = state[:a] + "O" + state[a + 1 :]
            val = _minimax_value(nxt, "X")
            if val < best:
                best = val
                if best == -1:
                    break
        return best


def make_optimal_minimax_policy(marker: str, rng: random.Random) -> PolicyFn:
    """Lawan sempurna (Minimax) untuk uji batas optimalitas teoritis."""

    def policy(state: str, valid_actions: List[int]) -> int:
        next_turn = "O" if marker == "X" else "X"
        best_score = -2 if marker == "X" else 2
        best_actions: List[int] = []

        for a in valid_actions:
            nxt = state[:a] + marker + state[a + 1 :]
            score = _minimax_value(nxt, next_turn)
            if marker == "X":
                if score > best_score:
                    best_score = score
                    best_actions = [a]
                elif score == best_score:
                    best_actions.append(a)
            else:
                if score < best_score:
                    best_score = score
                    best_actions = [a]
                elif score == best_score:
                    best_actions.append(a)

        return rng.choice(best_actions)

    return policy


def count_all_reachable_states() -> Tuple[int, int]:
    """Hitung jumlah total state non-terminal yang bisa dicapai untuk X dan O."""
    visited_x = set()
    visited_o = set()

    def dfs(state: str, turn: str) -> None:
        if check_winner_state(state) is not None:
            return
        target = visited_x if turn == "X" else visited_o
        if state in target:
            return
        target.add(state)
        next_turn = "O" if turn == "X" else "X"
        for a in valid_actions_from_state(state):
            dfs(state[:a] + turn + state[a + 1 :], next_turn)

    dfs("_________", "X")
    return len(visited_x), len(visited_o)


def evaluate_matchup(
    agent: QLearningAgent,
    opponent_policy: PolicyFn,
    num_games: int,
) -> Dict[str, float]:
    """Uji agen (greedy, epsilon=0) melawan suatu kebijakan lawan."""
    env = TicTacToeEnv()
    wins = 0
    draws = 0
    losses = 0

    for _ in range(num_games):
        state = env.reset()
        while not env.done:
            valid = env.valid_actions()
            if env.current_player == agent.marker:
                action = agent.choose_action(state, valid, epsilon=0.0)
            else:
                action = opponent_policy(state, valid)
            state, status, _ = env.step(action)

        if status == agent.marker:
            wins += 1
        elif status == "tie":
            draws += 1
        else:
            losses += 1

    return {
        "games": num_games,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "win_rate": round(100.0 * wins / num_games, 2),
        "draw_rate": round(100.0 * draws / num_games, 2),
        "loss_rate": round(100.0 * losses / num_games, 2),
    }


def evaluate_agents(
    agent_x: QLearningAgent,
    agent_o: QLearningAgent,
    games_random: int = 400,
    games_heuristic: int = 200,
    games_minimax: int = 100,
    seed: int = 12345,
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Evaluasi lengkap untuk agen X dan agen O terhadap 3 tingkat lawan."""
    rng = random.Random(seed)
    return {
        "X": {
            "vs_random": evaluate_matchup(agent_x, make_random_policy(rng), games_random),
            "vs_heuristic": evaluate_matchup(agent_x, make_heuristic_policy("O", rng), games_heuristic),
            "vs_minimax": evaluate_matchup(agent_x, make_optimal_minimax_policy("O", rng), games_minimax),
        },
        "O": {
            "vs_random": evaluate_matchup(agent_o, make_random_policy(rng), games_random),
            "vs_heuristic": evaluate_matchup(agent_o, make_heuristic_policy("X", rng), games_heuristic),
            "vs_minimax": evaluate_matchup(agent_o, make_optimal_minimax_policy("X", rng), games_minimax),
        },
    }


def exhaustive_unbeatable_check(agent: QLearningAgent) -> Dict[str, int]:
    """Uji menyeluruh (DFS) terhadap SELURUH kemungkinan urutan langkah lawan.

    Mengembalikan jumlah jalur terminal yang berakhir menang, seri, dan kalah
    saat agen bermain full-greedy (epsilon=0, deterministic=True).
    """
    counts = {"wins": 0, "draws": 0, "losses": 0}

    def dfs(state: str, turn: str) -> None:
        result = check_winner_state(state)
        if result is not None:
            if result == agent.marker:
                counts["wins"] += 1
            elif result == "tie":
                counts["draws"] += 1
            else:
                counts["losses"] += 1
            return

        valid = valid_actions_from_state(state)
        next_turn = "O" if turn == "X" else "X"
        if turn == agent.marker:
            action = agent.choose_action(state, valid, epsilon=0.0, deterministic=True)
            dfs(state[:action] + turn + state[action + 1 :], next_turn)
        else:
            for action in valid:
                dfs(state[:action] + turn + state[action + 1 :], next_turn)

    dfs("_________", "X")
    return counts


def inspect_key_scenarios(agent_x: QLearningAgent, agent_o: QLearningAgent) -> List[Dict[str, object]]:
    """Inspeksi Q-value pada skenario kunci (membuktikan AI belajar menang & blok secara mandiri)."""
    scenarios = [
        {
            "name": "Papan kosong (langkah pertama X)",
            "agent": agent_x,
            "state": "_________",
            "expected_note": "Sudut (0,2,6,8) atau tengah (4) optimal untuk X",
        },
        {
            "name": "X punya peluang langsung menang di kotak 2 (baris atas: X X _)",
            "agent": agent_x,
            "state": "XX_OO____",
            "expected_note": "Kotak 2 harus punya Q-value tertinggi (~ +10)",
        },
        {
            "name": "O wajib blok X di kotak 2 (baris atas: X X _)",
            "agent": agent_o,
            "state": "XX__O____",
            "expected_note": "Kotak 2 harus punya Q-value tertinggi untuk mencegah kalah (-10)",
        },
        {
            "name": "O merespons pembukaan sudut X di kotak 0",
            "agent": agent_o,
            "state": "X________",
            "expected_note": "Secara teori game, hanya tengah (kotak 4) yang menjamin O tidak kalah",
        },
        {
            "name": "O wajib blok diagonal X di kotak 8 (X di 0 & 4)",
            "agent": agent_o,
            "state": "X_O_X____",
            "expected_note": "Kotak 8 harus dipilih untuk memblok diagonal X",
        },
    ]

    results: List[Dict[str, object]] = []
    for item in scenarios:
        agent: QLearningAgent = item["agent"]  # type: ignore[assignment]
        state: str = item["state"]  # type: ignore[assignment]
        valid = valid_actions_from_state(state)
        q_vals = agent.get_action_values(state, valid)
        sorted_q = sorted(q_vals.items(), key=lambda kv: kv[1], reverse=True)
        best_action, best_q = sorted_q[0]
        results.append(
            {
                "name": item["name"],
                "marker": agent.marker,
                "state": state,
                "best_action": best_action,
                "best_q": round(best_q, 4),
                "top_3": [(a, round(q, 4)) for a, q in sorted_q[:3]],
                "expected_note": item["expected_note"],
            }
        )
    return results
