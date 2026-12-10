"""Skrip interaktif di terminal untuk mencoba & membandingkan AI:
1. Sebelum Dilatih — Random AI (0 episode, Q-Table kosong, semua Q = 0.00)
2. Sesudah Dilatih — Trained Q-Learning AI (200.000 episode dari rl/q_table.json)

Jalankan:
    python rl/play_cli.py
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

RL_DIR = Path(__file__).resolve().parent
if str(RL_DIR) not in sys.path:
    sys.path.insert(0, str(RL_DIR))

from env import TicTacToeEnv, format_board
from q_agent import QLearningAgent


def main() -> None:
    print("=== UJI TANDING TIC-TAC-TOE AI (BEFORE vs AFTER TRAINING) ===")
    print("Pilih versi AI yang ingin dilawan:")
    print("  1. Sebelum Dilatih — Random AI (0 episode, Q-Table kosong)")
    print("  2. Sesudah Dilatih — Q-Learning AI (200.000 episode)")
    stage_input = input("Pilih [1/2] (default 2): ").strip()
    is_untrained = stage_input == "1"

    choice = input("Kamu mau main sebagai X (jalan duluan) atau O (jalan kedua)? [X/O]: ").strip().upper()
    human_marker = "O" if choice == "O" else "X"
    ai_marker = "O" if human_marker == "X" else "X"

    if is_untrained:
        ai_agent = QLearningAgent(ai_marker, rng=random.Random())
        ai_label = "Random AI (Sebelum Dilatih • 0 ep)"
    else:
        q_path = RL_DIR / "q_table.json"
        if not q_path.exists():
            print("File rl/q_table.json belum ada. Jalankan `python rl/train.py` terlebih dahulu.")
            return
        with q_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        ai_agent = QLearningAgent(ai_marker, rng=random.Random())
        ai_agent.load_q_table(payload["q_table"][ai_marker])
        ai_label = "Q-Learning AI (Sesudah Dilatih • 200k ep)"

    print(f"\nMode aktif: Kamu ({human_marker}) vs {ai_label} ({ai_marker})")

    env = TicTacToeEnv()
    state = env.reset()

    while not env.done:
        print("\n" + format_board(state))
        valid = env.valid_actions()
        if env.current_player == human_marker:
            while True:
                raw = input(f"Giliran kamu ({human_marker}), pilih kotak {valid}: ").strip()
                if raw.isdigit() and int(raw) in valid:
                    action = int(raw)
                    break
                print("Pilihan tidak valid, coba lagi.")
        else:
            if is_untrained:
                action = ai_agent.choose_action(state, valid, epsilon=1.0)
                print(
                    f"[Sebelum Dilatih] AI ({ai_marker}) memilih ACAK kotak {action}  "
                    f"[Q-Table kosong: semua aksi Q = 0.00]"
                )
            else:
                q_vals = ai_agent.get_action_values(state, valid)
                action = ai_agent.choose_action(state, valid, epsilon=0.0, deterministic=True)
                top_info = ", ".join(
                    f"{a}:{q:+.2f}" for a, q in sorted(q_vals.items(), key=lambda kv: kv[1], reverse=True)[:3]
                )
                print(f"[Sesudah Dilatih] AI ({ai_marker}) memilih kotak {action}  [Top Q: {top_info}]")

        state, status, _ = env.step(action)

    print("\n" + format_board(state))
    if status == "tie":
        print("\nHasil: SERI (Tie)!")
    elif status == human_marker:
        print("\nHasil: Kamu MENANG!")
    else:
        print(f"\nHasil: {ai_label} MENANG!")


if __name__ == "__main__":
    main()
