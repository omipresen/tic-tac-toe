"""Konfigurasi Custom Reward dan Hyperparameter untuk Q-Learning Tic-Tac-Toe.

Ubah nilai pada REWARD_CONFIG (atau pilih preset via CLI --preset) untuk
bereksperimen dengan gaya bermain AI tanpa menulis aturan strategi manual.
"""

from __future__ import annotations

from typing import Dict, Any

# =============================================================================
# 1. CUSTOM REWARD PRESETS
# =============================================================================
# Sesuai konsep Reinforcement Learning (Reward, Punishment, Netral):
# - win  : reward saat AI berhasil menyusun 3 simbol sejajar
# - loss : punishment saat lawan berhasil menang
# - tie  : konsekuensi saat papan penuh tanpa pemenang (seri)
# - step : konsekuensi tiap langkah non-terminal (nilai negatif kecil mendorong
#          AI mencari kemenangan tercepat; 0 berarti netral)
REWARD_PRESETS: Dict[str, Dict[str, float]] = {
    "balanced": {
        "win": 10.0,
        "loss": -10.0,
        "tie": 2.0,
        "step": -0.1,
    },
    "sparse": {
        "win": 1.0,
        "loss": -1.0,
        "tie": 0.0,
        "step": 0.0,
    },
    "aggressive": {
        "win": 10.0,
        "loss": -10.0,
        "tie": -2.0,
        "step": -0.2,
    },
}

# Preset aktif default sesuai pilihan user: Balanced
ACTIVE_PRESET: str = "balanced"
REWARD_CONFIG: Dict[str, float] = dict(REWARD_PRESETS[ACTIVE_PRESET])

# =============================================================================
# 2. HYPERPARAMETER Q-LEARNING & SELF-PLAY
# =============================================================================
TRAINING_CONFIG: Dict[str, Any] = {
    # Total episode self-play (1 episode = 1 game penuh X vs O)
    "episodes": 200_000,
    # Learning rate (alpha): seberapa cepat Q-value diperbarui dari pengalaman baru
    # Mulai 0.30 lalu turun bertahap ke 0.05 agar cepat belajar di awal dan stabil di akhir
    "alpha_start": 0.30,
    "alpha_min": 0.05,
    # Discount factor (gamma): bobot nilai reward masa depan (sesuai slide: 0.9)
    "gamma": 0.90,
    # Epsilon-greedy exploration: mulai tinggi (eksplorasi luas) lalu decay
    "epsilon_start": 1.00,
    "epsilon_min": 0.05,
    # Peluang episode eksplorasi asimetris (salah satu agen mengeksplorasi lebih
    # sering sementara lawannya greedy) agar state di luar jalur utama ikut terlatih
    "asymmetric_prob": 0.50,
    "asymmetric_explore_eps": 0.50,
    "asymmetric_greedy_eps": 0.02,
    # Checkpoint evaluasi seperti tabel eksperimen di slide (10x, 100x, 1000x, ...)
    "checkpoints": [10, 100, 1_000, 10_000, 50_000, 100_000, 200_000],
    # Jumlah game uji per lawan saat evaluasi checkpoint
    "eval_games_random": 400,
    "eval_games_heuristic": 200,
    "eval_games_minimax": 100,
    # Seed acak agar hasil training reproducible
    "seed": 42,
}
