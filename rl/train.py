"""Skrip Training Q-Learning Self-Play untuk Tic-Tac-Toe.

Melatih dua agen (X dan O) secara mandiri melalui Self-Play tanpa aturan
strategi manual, mengevaluasi perkembangan di tiap checkpoint episode, lalu
menyimpan Q-Table ke JSON agar siap dipakai oleh game web Tic-Tac-Toe.

Contoh menjalankan:
    python rl/train.py
    python rl/train.py --preset aggressive --episodes 200000
    python rl/train.py --win 10 --loss -10 --tie 0 --step -0.05
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Pastikan folder rl/ ada di sys.path saat dijalankan dari root workspace
RL_DIR = Path(__file__).resolve().parent
if str(RL_DIR) not in sys.path:
    sys.path.insert(0, str(RL_DIR))

from config import ACTIVE_PRESET, REWARD_CONFIG, REWARD_PRESETS, TRAINING_CONFIG
from env import TicTacToeEnv
from evaluate import (
    count_all_reachable_states,
    evaluate_agents,
    exhaustive_unbeatable_check,
    inspect_key_scenarios,
)
from q_agent import QLearningAgent


def run_self_play_episode(
    env: TicTacToeEnv,
    agent_x: QLearningAgent,
    agent_o: QLearningAgent,
    rewards: Dict[str, float],
    alpha: float,
    gamma: float,
    eps_x: float,
    eps_o: float,
) -> str:
    """Jalankan 1 episode self-play penuh (X vs O) dan update kedua Q-Table."""
    state = env.reset()
    last_transition: Dict[str, Optional[Tuple[str, int]]] = {"X": None, "O": None}
    agents = {"X": agent_x, "O": agent_o}
    epsilons = {"X": eps_x, "O": eps_o}

    while not env.done:
        turn = env.current_player
        other = "O" if turn == "X" else "X"
        agent = agents[turn]
        valid = env.valid_actions()

        # Update langkah sebelumnya milik agen ini setelah lawan membalas
        prev = last_transition[turn]
        if prev is not None:
            prev_state, prev_action = prev
            agent.update(
                state=prev_state,
                action=prev_action,
                reward=rewards["step"],
                next_state=state,
                next_valid_actions=valid,
                done=False,
                alpha=alpha,
                gamma=gamma,
            )

        action = agent.choose_action(state, valid, epsilon=epsilons[turn])
        next_state, status, done = env.step(action)

        if done:
            if status == turn:
                agent.update(state, action, rewards["win"], None, [], True, alpha, gamma)
                other_prev = last_transition[other]
                if other_prev is not None:
                    agents[other].update(
                        other_prev[0],
                        other_prev[1],
                        rewards["loss"],
                        None,
                        [],
                        True,
                        alpha,
                        gamma,
                    )
            elif status == "tie":
                agent.update(state, action, rewards["tie"], None, [], True, alpha, gamma)
                other_prev = last_transition[other]
                if other_prev is not None:
                    agents[other].update(
                        other_prev[0],
                        other_prev[1],
                        rewards["tie"],
                        None,
                        [],
                        True,
                        alpha,
                        gamma,
                    )
            return status

        last_transition[turn] = (state, action)
        state = next_state

    return env.winner or "tie"


def linear_decay(start: float, end: float, progress: float) -> float:
    """Interpolasi linier dari `start` ke `end` berdasarkan progres [0, 1]."""
    clamped = min(max(progress, 0.0), 1.0)
    return start + (end - start) * clamped


def train(
    rewards: Dict[str, float],
    preset_name: str,
    config: Dict[str, Any],
    output_q_path: Path,
    output_report_path: Path,
    output_js_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Jalankan proses training Q-Learning self-play lengkap dan ekspor hasilnya."""
    seed = int(config["seed"])
    rng = random.Random(seed)
    env = TicTacToeEnv()
    agent_x = QLearningAgent("X", rng=random.Random(seed + 1))
    agent_o = QLearningAgent("O", rng=random.Random(seed + 2))

    total_episodes = int(config["episodes"])
    alpha_start = float(config["alpha_start"])
    alpha_min = float(config["alpha_min"])
    gamma = float(config["gamma"])
    eps_start = float(config["epsilon_start"])
    eps_min = float(config["epsilon_min"])
    asym_prob = float(config["asymmetric_prob"])
    asym_explore = float(config["asymmetric_explore_eps"])
    asym_greedy = float(config["asymmetric_greedy_eps"])

    checkpoints = sorted({c for c in config["checkpoints"] if c <= total_episodes} | {total_episodes})
    checkpoint_set = set(checkpoints)

    total_reachable_x, total_reachable_o = count_all_reachable_states()

    self_play_counts = {"X": 0, "O": 0, "tie": 0}
    checkpoint_logs: List[Dict[str, Any]] = []

    print("=" * 78)
    print("TRAINING Q-LEARNING SELF-PLAY - TIC-TAC-TOE")
    print("=" * 78)
    print(f"Preset Reward : {preset_name}")
    print(
        f"Custom Reward : win={rewards['win']}, loss={rewards['loss']}, "
        f"tie={rewards['tie']}, step={rewards['step']}"
    )
    print(
        f"Hyperparameter: episodes={total_episodes:,}, alpha={alpha_start}->{alpha_min}, "
        f"gamma={gamma}, epsilon={eps_start}->{eps_min}, seed={seed}"
    )
    print(
        f"Total State Teoritis: X={total_reachable_x:,}, O={total_reachable_o:,} "
        f"(Total={total_reachable_x + total_reachable_o:,})"
    )
    print("-" * 78)
    print(
        f"{'Episode':>9} | {'Eps':>5} | {'States(X/O)':>13} | "
        f"{'X vs Rnd (W/D/L%)':>19} | {'O vs Rnd (W/D/L%)':>19} | {'Loss vs MM (X/O)':>16}"
    )
    print("-" * 78)

    t0 = time.perf_counter()

    for episode in range(1, total_episodes + 1):
        progress = episode / total_episodes
        # Decay epsilon selesai di 85% training, 15% akhir untuk pemantapan nilai Q
        eps_base = linear_decay(eps_start, eps_min, progress / 0.85)
        alpha = linear_decay(alpha_start, alpha_min, progress)

        # Campuran self-play simetris dan asimetris agar state off-main-line tetap terlatih
        roll = rng.random()
        if roll < asym_prob * 0.5:
            # X eksplorasi luas menghadapi O yang hampir greedy
            eps_x = max(asym_explore, eps_base)
            eps_o = min(asym_greedy, eps_base)
        elif roll < asym_prob:
            # O eksplorasi luas menghadapi X yang hampir greedy
            eps_x = min(asym_greedy, eps_base)
            eps_o = max(asym_explore, eps_base)
        else:
            eps_x = eps_base
            eps_o = eps_base

        winner = run_self_play_episode(
            env=env,
            agent_x=agent_x,
            agent_o=agent_o,
            rewards=rewards,
            alpha=alpha,
            gamma=gamma,
            eps_x=eps_x,
            eps_o=eps_o,
        )
        self_play_counts[winner] += 1

        if episode in checkpoint_set:
            eval_res = evaluate_agents(
                agent_x,
                agent_o,
                games_random=int(config["eval_games_random"]),
                games_heuristic=int(config["eval_games_heuristic"]),
                games_minimax=int(config["eval_games_minimax"]),
                seed=seed + episode,
            )
            states_x = len(agent_x.q_table)
            states_o = len(agent_o.q_table)

            xr = eval_res["X"]["vs_random"]
            or_ = eval_res["O"]["vs_random"]
            xm = eval_res["X"]["vs_minimax"]
            om = eval_res["O"]["vs_minimax"]

            print(
                f"{episode:>9,} | {eps_base:>5.2f} | {states_x:>5}/{states_o:<7} | "
                f"{xr['win_rate']:>5.1f}/{xr['draw_rate']:>4.1f}/{xr['loss_rate']:>4.1f}   | "
                f"{or_['win_rate']:>5.1f}/{or_['draw_rate']:>4.1f}/{or_['loss_rate']:>4.1f}   | "
                f"{xm['loss_rate']:>5.1f}% / {om['loss_rate']:>5.1f}%"
            )

            checkpoint_logs.append(
                {
                    "episode": episode,
                    "epsilon": round(eps_base, 4),
                    "alpha": round(alpha, 4),
                    "states_learned": {
                        "X": states_x,
                        "O": states_o,
                        "coverage_x_pct": round(100.0 * states_x / total_reachable_x, 2),
                        "coverage_o_pct": round(100.0 * states_o / total_reachable_o, 2),
                    },
                    "evaluation": eval_res,
                }
            )

    elapsed = round(time.perf_counter() - t0, 2)
    print("-" * 78)
    print(f"Training selesai dalam {elapsed:.2f} detik.")

    # Evaluasi akhir lebih besar (1000 game random, 500 heuristic, 200 minimax)
    final_eval = evaluate_agents(
        agent_x,
        agent_o,
        games_random=1000,
        games_heuristic=500,
        games_minimax=200,
        seed=seed + 999_999,
    )
    exhaustive_eval = {
        "X": exhaustive_unbeatable_check(agent_x),
        "O": exhaustive_unbeatable_check(agent_o),
    }
    key_scenarios = inspect_key_scenarios(agent_x, agent_o)

    print("\n=== EVALUASI AKHIR (EPSILON = 0 / FULL GREEDY) ===")
    for marker in ("X", "O"):
        print(f"\nAgen {marker}:")
        for opp_name, label in (
            ("vs_random", "vs Random (1000 game)   "),
            ("vs_heuristic", "vs Heuristic (500 game) "),
            ("vs_minimax", "vs Minimax (200 game)   "),
        ):
            m = final_eval[marker][opp_name]
            print(
                f"  {label}: Win {m['win_rate']:>5.1f}% | "
                f"Draw {m['draw_rate']:>5.1f}% | Loss {m['loss_rate']:>5.1f}%"
            )
        ex = exhaustive_eval[marker]
        print(
            f"  Uji Menyeluruh Semua Jalur: "
            f"Win={ex['wins']} | Draw={ex['draws']} | Loss={ex['losses']}"
        )

    print("\n=== INSPEKSI Q-VALUE SKENARIO KUNCI (BUKTI BELAJAR MANDIRI) ===")
    for sc in key_scenarios:
        print(f"- {sc['name']}")
        print(
            f"  State: '{sc['state']}' | Pilihan AI ({sc['marker']}): kotak {sc['best_action']} "
            f"(Q={sc['best_q']}) | Top-3: {sc['top_3']}"
        )

    # Ekspor Q-Table JSON siap dipakai web game
    q_table_payload = {
        "metadata": {
            "algorithm": "Tabular Q-Learning (Self-Play)",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "preset": preset_name,
            "reward_config": rewards,
            "hyperparameters": {
                "episodes": total_episodes,
                "alpha_start": alpha_start,
                "alpha_min": alpha_min,
                "gamma": gamma,
                "epsilon_start": eps_start,
                "epsilon_min": eps_min,
                "asymmetric_prob": asym_prob,
                "seed": seed,
            },
            "state_encoding": {
                "format": "9-char row-major string (idx = row * 3 + col)",
                "symbols": {"empty": "_", "player1": "X", "player2": "O"},
                "action_range": "0..8",
            },
            "training_seconds": elapsed,
            "states_learned": {
                "X": len(agent_x.q_table),
                "O": len(agent_o.q_table),
                "total_reachable_X": total_reachable_x,
                "total_reachable_O": total_reachable_o,
            },
            "final_evaluation": final_eval,
            "exhaustive_check": exhaustive_eval,
        },
        "q_table": {
            "X": agent_x.export_q_table(decimals=4),
            "O": agent_o.export_q_table(decimals=4),
        },
    }

    output_q_path.parent.mkdir(parents=True, exist_ok=True)
    json_compact = json.dumps(q_table_payload, separators=(",", ":"))
    with output_q_path.open("w", encoding="utf-8") as f:
        f.write(json_compact)

    if output_js_path is not None:
        output_js_path.parent.mkdir(parents=True, exist_ok=True)
        with output_js_path.open("w", encoding="utf-8") as f:
            f.write(
                "// Auto-generated by rl/train.py — fallback bundle agar web game jalan juga via file://\n"
                f"window.Q_TABLE_DATA = {json_compact};\n"
            )

    report_payload = {
        "metadata": q_table_payload["metadata"],
        "self_play_summary": self_play_counts,
        "checkpoints": checkpoint_logs,
        "final_evaluation": final_eval,
        "exhaustive_check": exhaustive_eval,
        "key_scenarios": key_scenarios,
    }
    with output_report_path.open("w", encoding="utf-8") as f:
        json.dump(report_payload, f, indent=2)

    size_kb = output_q_path.stat().st_size / 1024.0
    print(f"\nQ-Table JSON disimpan ke : {output_q_path} ({size_kb:.1f} KB)")
    if output_js_path is not None:
        print(f"Q-Table JS disimpan ke   : {output_js_path}")
    print(f"Laporan disimpan ke      : {output_report_path}")
    return report_payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Latih AI Tic-Tac-Toe dengan Q-Learning Self-Play.")
    parser.add_argument(
        "--preset",
        choices=list(REWARD_PRESETS.keys()),
        default=ACTIVE_PRESET,
        help="Pilih preset custom reward (default: balanced).",
    )
    parser.add_argument("--win", type=float, default=None, help="Override reward menang.")
    parser.add_argument("--loss", type=float, default=None, help="Override punishment kalah.")
    parser.add_argument("--tie", type=float, default=None, help="Override reward/punishment seri.")
    parser.add_argument("--step", type=float, default=None, help="Override reward/punishment per langkah.")
    parser.add_argument("--episodes", type=int, default=TRAINING_CONFIG["episodes"], help="Total episode self-play.")
    parser.add_argument("--alpha", type=float, default=TRAINING_CONFIG["alpha_start"], help="Learning rate awal.")
    parser.add_argument("--gamma", type=float, default=TRAINING_CONFIG["gamma"], help="Discount factor.")
    parser.add_argument("--seed", type=int, default=TRAINING_CONFIG["seed"], help="Random seed.")
    parser.add_argument(
        "--output",
        type=Path,
        default=RL_DIR / "q_table.json",
        help="Path file JSON output Q-Table.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=RL_DIR / "training_report.json",
        help="Path file JSON laporan evaluasi.",
    )
    parser.add_argument(
        "--js-output",
        type=Path,
        default=RL_DIR.parent / "js" / "q-table-data.js",
        help="Path bundle JS untuk web game (agar jalan juga via file://).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rewards = dict(REWARD_PRESETS[args.preset])
    custom_overrides = False
    if args.win is not None:
        rewards["win"] = args.win
        custom_overrides = True
    if args.loss is not None:
        rewards["loss"] = args.loss
        custom_overrides = True
    if args.tie is not None:
        rewards["tie"] = args.tie
        custom_overrides = True
    if args.step is not None:
        rewards["step"] = args.step
        custom_overrides = True

    preset_label = f"{args.preset} (custom)" if custom_overrides else args.preset

    config = dict(TRAINING_CONFIG)
    config["episodes"] = args.episodes
    config["alpha_start"] = args.alpha
    config["gamma"] = args.gamma
    config["seed"] = args.seed

    train(
        rewards=rewards,
        preset_name=preset_label,
        config=config,
        output_q_path=args.output,
        output_report_path=args.report,
        output_js_path=args.js_output,
    )


if __name__ == "__main__":
    main()
