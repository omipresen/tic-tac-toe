# Tic-Tac-Toe AI — Reinforcement Learning (Tabular Q-Learning Self-Play)

Proyek implementasi **Reinforcement Learning (Tabular Q-Learning)** menggunakan game web **Tic-Tac-Toe 3×3** sebagai arena latihan. AI dilatih secara mandiri melalui **Self-Play** (`200.000` episode) **tanpa menulis satu pun aturan strategi manual** (*hardcoded rules*), lalu Q-Table hasil latihannya diintegrasikan langsung ke antarmuka web agar dapat dimainkan dan dibandingkan dengan versi **belum dilatih (Random, 0 episode)**.

<p align="center">
  <img src="docs/charts/01_state_and_selfplay_flow.png" alt="Pemetaan State dan Siklus Self-Play Q-Learning" width="880">
</p>

---

## Fitur Utama

### 1. Game Web Interaktif (`index.html`)
- **Mode `vs Q-Learning AI` (Before vs After Training):**
  - **Before Training (`Random • 0 ep`):** Q-Table kosong (`0 states`, seluruh `Q = 0.00`), AI melangkah acak murni — cocok untuk demo pembanding sebelum dilatih.
  - **After Training (`Q-Learning • 200k ep`):** Menggunakan Q-Table hasil self-play (`4.520 states`, `0.0%` kekalahan secara matematis).
- **Pilih Sisi Bermain:** Main sebagai **X (jalan duluan)** melawan AI O, atau **O (jalan kedua)** di mana AI X mengambil langkah pembuka otomatis.
- **Mode `2 Players`:** Tetap mendukung permainan 2 pemain bergantian di satu layar.
- **Inspeksi Q-Table Langsung (`Show Q / Hide Q`):** Menampilkan nilai `Q(s, a)` langsung pada setiap kotak kosong di papan (kotak dengan nilai Q tertinggi di-highlight) disertai **Q-Learning Log** keputusan terakhir AI.
- **Zero-Setup di Browser:** Jalan langsung dengan klik dua kali `index.html` (via `js/q-table-data.js`) maupun lewat local server / GitHub Pages (via `fetch('./rl/q_table.json')`).

### 2. Pipeline Training & Evaluasi Python (`rl/`)
- **Pure Python Standard Library** untuk training & evaluasi (`train.py`, `evaluate.py`, `compare_before_after.py`, `play_cli.py`).
- **Custom Reward Fleksibel** lewat konfigurasi `rl/config.py` atau argumen CLI.
- **Evaluasi Independen + Uji Menyeluruh (*Exhaustive DFS*):** Menguji Q-Table terhadap Random Bot, Heuristic 1-Step, Optimal Minimax, serta seluruh cabang legal pohon permainan.
- **Dokumentasi Komputasi Lengkap:** Tersedia dokumen Word siap pakai di [`docs/Dokumentasi_Komputasi_QLearning_TicTacToe.docx`](docs/Dokumentasi_Komputasi_QLearning_TicTacToe.docx) dan laporan Markdown di [`rl/comparison_before_after.md`](rl/comparison_before_after.md).

---

## Metode Q-Learning & Custom Reward

Setiap langkah agen memperbarui Q-Table menggunakan persamaan Q-Learning:

```text
Q(s, a) <- Q(s, a) + alpha * [ reward + gamma * max_{a'} Q(s', a') - Q(s, a) ]
```

### Skema Custom Reward Aktif (`balanced`)

| Kondisi / Kejadian | Nilai Reward | Efek ke Perilaku AI |
| :--- | :---: | :--- |
| **Menang (`win`)** | `+10.0` | Memperkuat rangkaian langkah yang berujung kemenangan. |
| **Kalah (`loss`)** | `-10.0` | Menghukum kelalaian yang membuka kekalahan — AI **otomatis belajar nge-blok** tanpa di-hardcode. |
| **Seri (`tie`)** | `+2.0` | Mendorong permainan solid (seri jauh lebih baik daripada kalah). |
| **Langkah biasa (`step`)** | `-0.1` | *Step penalty* kecil agar AI memilih jalur kemenangan tercepat. |

**Hyperparameter default:** `episodes = 200.000`, `alpha = 0.30 -> 0.05`, `gamma = 0.90`, `epsilon = 1.00 -> 0.05`, dengan campuran *symmetric* & *asymmetric self-play* agar state di luar jalur utama ikut terlatih 100%.

---

## Hasil Training & Evaluasi

### 1. Progres Konvergensi per Checkpoint

Total state non-terminal teoritis di Tic-Tac-Toe: **X = 2.423**, **O = 2.097** (Total **4.520** state).

| Episode | Epsilon | State Dipelajari (X / O) | X vs Random (W/D/L %) | O vs Random (W/D/L %) | Loss vs Minimax (X / O) |
| ---: | :---: | :---: | :---: | :---: | :---: |
| 10 | 1.00 | 29 / 27 | 58.2 / 11.8 / 30.0 | 28.0 / 13.8 / 58.2 | 72.0% / 97.0% |
| 100 | 1.00 | 264 / 227 | 50.5 / 11.8 / 37.8 | 28.0 / 14.8 / 57.2 | 70.0% / 97.0% |
| 1.000 | 0.99 | 1.407 / 1.232 | 82.2 / 5.0 / 12.8 | 36.5 / 17.0 / 46.5 | 79.0% / 95.0% |
| 10.000 | 0.94 | 2.386 / 2.089 | 98.5 / 1.5 / 0.0 | 83.2 / 8.0 / 8.8 | 0.0% / 85.0% |
| 50.000 | 0.72 | **2.423 / 2.097 (100%)** | 98.8 / 1.2 / 0.0 | 94.2 / 5.0 / 0.8 | 0.0% / 7.0% |
| 100.000 | 0.44 | **2.423 / 2.097 (100%)** | 99.2 / 0.8 / 0.0 | 92.2 / 7.8 / 0.0 | **0.0% / 0.0%** |
| 200.000 | 0.05 | **2.423 / 2.097 (100%)** | 98.5 / 1.5 / 0.0 | 91.8 / 8.2 / 0.0 | **0.0% / 0.0%** |

<p align="center">
  <img src="docs/charts/02_training_progress.png" alt="Grafik Progres Training Q-Learning" width="860">
</p>

### 2. Perbandingan Sebelum Dilatih (0 ep) vs Sesudah Dilatih (200k ep)

| Agen & Lawan Uji | Sebelum Dilatih (W / D / L) | Sesudah Dilatih (W / D / L) |
| :--- | :---: | :---: |
| **Agen X** vs Random (1.000 game) | 63.7% / 11.4% / 24.9% | **98.6% / 1.4% / 0.0%** |
| **Agen X** vs Heuristic 1-Step (500 game) | 5.4% / 26.0% / 68.6% | **90.6% / 9.4% / 0.0%** |
| **Agen X** vs Optimal Minimax (200 game) | 0.0% / 22.0% / 78.0% | **0.0% / 100.0% / 0.0%** |
| **Agen O** vs Random (1.000 game) | 27.8% / 13.5% / 58.7% | **92.0% / 8.0% / 0.0%** |
| **Agen O** vs Heuristic 1-Step (500 game) | 1.4% / 10.0% / 88.6% | **7.4% / 92.6% / 0.0%** |
| **Agen O** vs Optimal Minimax (200 game) | 0.0% / 3.5% / 96.5% | **0.0% / 100.0% / 0.0%** |
| **Head-to-Head:** Trained X vs Untrained O (1.000 game) | Untrained O menang `0.0%` | **Trained X menang `98.8%` (Seri `1.2%`)** |
| **Head-to-Head:** Untrained X vs Trained O (1.000 game) | Untrained X menang `0.0%` | **Trained O menang `92.4%` (Seri `7.6%`)** |

- **Uji Menyeluruh Semua Jalur Permainan (*Exhaustive DFS*):**
  - **Agen X:** `89` Menang | `4` Seri | **`0` Kalah**
  - **Agen O:** `400` Menang | `79` Seri | **`0` Kalah**

<p align="center">
  <img src="docs/charts/03_before_vs_after_loss.png" alt="Perbandingan Loss Rate Sebelum vs Sesudah Dilatih" width="820">
</p>

<p align="center">
  <img src="docs/charts/04_qvalue_board_heatmaps.png" alt="Visualisasi Q-Table pada Skenario Kunci" width="860">
</p>

---

## Struktur Proyek

```text
tic-tac-toe-web/
├── index.html                           # Halaman utama web game (vs AI Before/After & 2P)
├── css/
│   ├── normalize.css                    # Reset CSS dasar
│   └── style.css                        # Styling board, dialog mode, dan badge Q-Value
├── js/
│   ├── q-table-data.js                  # Bundle Q-Table untuk browser (mendukung file://)
│   ├── ai-player.js                     # Modul inferensi murni Q-Table & Random AI (0 ep)
│   └── tic-tac-toe.js                   # GameController & UIController (board, skor, Show Q)
├── rl/
│   ├── config.py                        # Konfigurasi Custom Reward & Hyperparameter
│   ├── env.py                           # Environment Tic-Tac-Toe 3x3
│   ├── q_agent.py                       # Implementasi Tabular Q-Learning
│   ├── evaluate.py                      # Evaluator (Random, Heuristic, Minimax, Exhaustive)
│   ├── train.py                         # Skrip training self-play & ekspor JSON/JS
│   ├── compare_before_after.py          # Benchmark otomatis Sebelum vs Sesudah Dilatih
│   ├── play_cli.py                      # Uji tanding AI langsung di terminal
│   ├── generate_word_doc.py             # Generator dokumen Word (.docx) & grafik
│   ├── q_table.json                     # Q-Table final (4.520 state)
│   ├── training_report.json             # Log checkpoint & evaluasi training
│   ├── comparison_before_after.md       # Laporan perbandingan dalam Markdown
│   └── comparison_before_after.json     # Data mentah perbandingan
└── docs/
    ├── Dokumentasi_Komputasi_QLearning_TicTacToe.docx  # Dokumentasi lengkap format Word
    └── charts/                                         # 4 grafik & diagram resolusi tinggi
```

---

## Cara Menjalankan

### 1. Bermain di Web Browser
- **Langsung tanpa server:** klik dua kali file `index.html` di File Explorer.
- **Atau lewat local server:**
  ```powershell
  python -m http.server 8000
  ```
  Lalu buka `http://localhost:8000` di browser (tekan `Ctrl + C` di terminal saat selesai).

### 2. Melatih Ulang AI / Eksperimen Custom Reward
Training hanya memerlukan Python standar (tanpa library tambahan) dan otomatis memperbarui `rl/q_table.json` serta `js/q-table-data.js`:

```powershell
# Latih dengan preset default (Balanced: +10 / -10 / +2 / -0.1)
python rl/train.py

# Coba preset lain (sparse / aggressive)
python rl/train.py --preset aggressive

# Custom angka reward sendiri
python rl/train.py --win 10 --loss -10 --tie 0 --step -0.05 --episodes 200000
```

### 3. Uji Tanding di Terminal & Benchmark Pembanding
```powershell
# Main lawan AI Sebelum Dilatih (0 ep) atau Sesudah Dilatih (200k ep) di terminal
python rl/play_cli.py

# Jalankan ulang benchmark pembanding Sebelum vs Sesudah Dilatih
python rl/compare_before_after.py
```

### 4. Regenerasi Dokumen Word (`.docx`)
*(Membutuhkan `python-docx` dan `matplotlib`: `pip install python-docx matplotlib`)*
```powershell
python rl/generate_word_doc.py
```

---

## Kredit & Lisensi
- Antarmuka dasar papan Tic-Tac-Toe diadaptasi dari proyek statis [soikat27/tic-tac-toe-web](https://github.com/soikat27/tic-tac-toe-web), kemudian dikembangkan dengan modul Reinforcement Learning (Tabular Q-Learning Self-Play), mode pembanding Before/After Training, visualisasi Q-Table di papan, serta dokumentasi komputasi.
- Berlisensi [MIT License](LICENSE).
