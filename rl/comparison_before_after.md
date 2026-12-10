# Perbandingan Performa AI Tic-Tac-Toe: Sebelum vs Sesudah Dilatih (Q-Learning)

Dokumen ini membandingkan agen **Sebelum Dilatih** (0 episode, Q-Table kosong, langkah acak murni) dengan agen **Sesudah Dilatih** menggunakan **Tabular Q-Learning Self-Play** tanpa aturan strategi manual.

## 1. Ringkasan Konfigurasi
- **Sebelum Dilatih:** `0` episode, `0` state tersimpan, seluruh nilai `Q(s, a) = 0.00` (kebijakan acak murni).
- **Sesudah Dilatih:** `200,000` episode self-play, `4,520` state dipelajari (`100%` ruang state Tic-Tac-Toe).
- **Custom Reward (`balanced`):** Menang `10.0`, Kalah `-10.0`, Seri `2.0`, Per langkah `-0.1`.

## 2. Perbandingan Performa Agen X (Player 1 — Jalan Duluan)

| Lawan Uji | Sebelum Dilatih (Win / Draw / Loss) | Sesudah Dilatih (Win / Draw / Loss) | Perubahan Loss Rate |
| :--- | :---: | :---: | :---: |
| Random Bot (1.000 game) | 63.7% / 11.4% / 24.9% | **98.6% / 1.4% / 0.0%** | 24.9% -> **0.0%** |
| Heuristic 1-Step / Kasual (500 game) | 5.4% / 26.0% / 68.6% | **90.6% / 9.4% / 0.0%** | 68.6% -> **0.0%** |
| Optimal Minimax (200 game) | 0.0% / 22.0% / 78.0% | **0.0% / 100.0% / 0.0%** | 78.0% -> **0.0%** |

## 3. Perbandingan Performa Agen O (Player 2 — Jalan Kedua)

| Lawan Uji | Sebelum Dilatih (Win / Draw / Loss) | Sesudah Dilatih (Win / Draw / Loss) | Perubahan Loss Rate |
| :--- | :---: | :---: | :---: |
| Random Bot (1.000 game) | 27.8% / 13.5% / 58.7% | **92.0% / 8.0% / 0.0%** | 58.7% -> **0.0%** |
| Heuristic 1-Step / Kasual (500 game) | 1.4% / 10.0% / 88.6% | **7.4% / 92.6% / 0.0%** | 88.6% -> **0.0%** |
| Optimal Minimax (200 game) | 0.0% / 3.5% / 96.5% | **0.0% / 100.0% / 0.0%** | 96.5% -> **0.0%** |

## 4. Adu Langsung (Head-to-Head: Trained AI vs Untrained AI — 1.000 Game)

| Pertandingan | Menang Trained AI | Seri | Menang Untrained AI |
| :--- | :---: | :---: | :---: |
| Trained AI (X) vs Untrained AI (O) | **98.8%** (988) | 1.2% (12) | **0.0%** (0) |
| Untrained AI (X) vs Trained AI (O) | **92.4%** (924) | 7.6% (76) | **0.0%** (0) |

## 5. Perbandingan Pengambilan Keputusan (Q-Value Skenario Kunci)

| Skenario Papan | State | Sebelum Dilatih (0 ep) | Sesudah Dilatih (200k ep) |
| :--- | :---: | :--- | :--- |
| Papan kosong (langkah pertama X) | `_________` | Semua kotak `Q = 0.00` (pilih acak) | Pilih **kotak 2** (`Q = +3.30`) • Top-3: kotak 2 (+3.30), kotak 6 (+1.86), kotak 3 (+1.85) |
| X punya peluang langsung menang di kotak 2 (baris atas: X X _) | `XX_OO____` | Semua kotak `Q = 0.00` (pilih acak) | Pilih **kotak 2** (`Q = +10.00`) • Top-3: kotak 2 (+10.00), kotak 5 (+3.90), kotak 7 (+1.78) |
| O wajib blok X di kotak 2 (baris atas: X X _) | `XX__O____` | Semua kotak `Q = 0.00` (pilih acak) | Pilih **kotak 2** (`Q = +5.61`) • Top-3: kotak 2 (+5.61), kotak 7 (-7.69), kotak 6 (-8.05) |
| O merespons pembukaan sudut X di kotak 0 | `X________` | Semua kotak `Q = 0.00` (pilih acak) | Pilih **kotak 4** (`Q = +4.33`) • Top-3: kotak 4 (+4.33), kotak 1 (-4.83), kotak 2 (-5.55) |
| O wajib blok diagonal X di kotak 8 (X di 0 & 4) | `X_O_X____` | Semua kotak `Q = 0.00` (pilih acak) | Pilih **kotak 8** (`Q = +4.42`) • Top-3: kotak 8 (+4.42), kotak 5 (-8.61), kotak 7 (-9.57) |

## 6. Kesimpulan
- **Sebelum dilatih**, AI tidak memiliki pengetahuan mengenai menang, kalah, maupun memblokir lawan (seluruh nilai `Q(s, a) = 0.00`). Akibatnya AI sangat mudah dikalahkan oleh lawan kasual maupun Minimax (`75%–98%` kalah).
- **Sesudah dilatih** dengan Q-Learning self-play tanpa aturan manual, tingkat kekalahan turun menjadi **`0.0%`** di seluruh pengujian (termasuk vs Optimal Minimax dan Head-to-Head melawan versi belum dilatih).
