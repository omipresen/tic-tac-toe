"""Environment Tic-Tac-Toe 3x3 (murni aturan papan, tanpa heuristik AI).

Representasi papan dibuat 1-to-1 dengan `js/tic-tac-toe.js`:
- Papan 3x3 disimpan sebagai list panjang 9 (row-major: idx = row * 3 + col)
- State string panjang 9 karakter menggunakan 'X', 'O', dan '_' untuk kosong
- Player 1 selalu 'X' (jalan duluan), Player 2 selalu 'O'
"""

from __future__ import annotations

from typing import List, Optional, Tuple

WIN_LINES: Tuple[Tuple[int, int, int], ...] = (
    # Baris
    (0, 1, 2),
    (3, 4, 5),
    (6, 7, 8),
    # Kolom
    (0, 3, 6),
    (1, 4, 7),
    (2, 5, 8),
    # Diagonal
    (0, 4, 8),
    (2, 4, 6),
)


def action_to_row_col(action: int) -> Tuple[int, int]:
    """Konversi indeks aksi 0..8 ke (row, col) untuk kompatibilitas web JS."""
    return action // 3, action % 3


def row_col_to_action(row: int, col: int) -> int:
    """Konversi (row, col) ke indeks aksi 0..8."""
    return row * 3 + col


def check_winner_state(state: str) -> Optional[str]:
    """Mengembalikan 'X', 'O', 'tie', atau None jika game masih aktif."""
    for a, b, c in WIN_LINES:
        token = state[a]
        if token != "_" and token == state[b] == state[c]:
            return token
    if "_" not in state:
        return "tie"
    return None


def valid_actions_from_state(state: str) -> List[int]:
    """Daftar indeks kotak kosong (0..8) dari state string."""
    return [i for i, ch in enumerate(state) if ch == "_"]


def format_board(state: str) -> str:
    """Format papan 3x3 yang mudah dibaca di terminal."""
    cells = [ch if ch != "_" else str(i) for i, ch in enumerate(state)]
    rows = [
        f" {cells[0]} | {cells[1]} | {cells[2]} ",
        "---+---+---",
        f" {cells[3]} | {cells[4]} | {cells[5]} ",
        "---+---+---",
        f" {cells[6]} | {cells[7]} | {cells[8]} ",
    ]
    return "\n".join(rows)


class TicTacToeEnv:
    """Environment interaksi untuk Reinforcement Learning Tic-Tac-Toe."""

    def __init__(self) -> None:
        self.board: List[str] = ["_"] * 9
        self.current_player: str = "X"
        self.winner: Optional[str] = None
        self.done: bool = False

    def reset(self) -> str:
        """Reset papan ke kondisi awal dan kembalikan state awal."""
        self.board = ["_"] * 9
        self.current_player = "X"
        self.winner = None
        self.done = False
        return self.get_state()

    def get_state(self) -> str:
        """Representasi state papan sebagai string 9 karakter."""
        return "".join(self.board)

    def valid_actions(self) -> List[int]:
        """Daftar aksi valid (indeks kotak kosong 0..8)."""
        return [i for i, cell in enumerate(self.board) if cell == "_"]

    def step(self, action: int) -> Tuple[str, str, bool]:
        """Jalankan satu langkah untuk `current_player`.

        Returns:
            (next_state, status, done)
            status bernilai 'active', 'X', 'O', atau 'tie'.
        """
        if self.done:
            raise ValueError("Game sudah selesai; panggil reset() terlebih dahulu.")
        if not (0 <= action < 9) or self.board[action] != "_":
            raise ValueError(f"Aksi tidak valid: {action} pada state {self.get_state()}")

        marker = self.current_player
        self.board[action] = marker

        result = self._check_result(marker)
        if result is not None:
            self.winner = result
            self.done = True
            return self.get_state(), result, True

        self.current_player = "O" if marker == "X" else "X"
        return self.get_state(), "active", False

    def _check_result(self, marker: str) -> Optional[str]:
        b = self.board
        for i, j, k in WIN_LINES:
            if b[i] == marker and b[j] == marker and b[k] == marker:
                return marker
        if "_" not in b:
            return "tie"
        return None
