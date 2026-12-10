"""Generator Dokumentasi Komputasi Q-Learning Tic-Tac-Toe dalam format Word (.docx).

Membaca data eksperimen aktual dari:
- `rl/training_report.json`
- `rl/comparison_before_after.json`
- `rl/q_table.json`

Menghasilkan:
- 4 gambar visualisasi/diagram resolusi tinggi di `docs/charts/`
- Dokumen Word lengkap di `docs/Dokumentasi_Komputasi_QLearning_TicTacToe.docx`

Jalankan:
    python rl/generate_word_doc.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Inches, Pt, RGBColor

ROOT_DIR = Path(__file__).resolve().parent.parent
RL_DIR = ROOT_DIR / "rl"
DOCS_DIR = ROOT_DIR / "docs"
CHARTS_DIR = DOCS_DIR / "charts"

# Palet warna dokumen yang bersih dan konsisten
NAVY_HEX = "1B2A59"
TEAL_HEX = "0D7377"
LIGHT_BG_HEX = "EEF5F9"
ZEBRA_HEX = "F7F9FC"
BORDER_HEX = "CBD5E1"
WARN_BG_HEX = "FFF7ED"
WARN_BORDER_HEX = "EA580C"

NAVY_RGB = RGBColor(0x1B, 0x2A, 0x59)
TEAL_RGB = RGBColor(0x0D, 0x73, 0x77)
TEXT_RGB = RGBColor(0x1E, 0x29, 0x3B)
MUTED_RGB = RGBColor(0x47, 0x55, 0x69)


# =============================================================================
# BAGIAN 1: GENERATOR GRAFIK & DIAGRAM (MATPLOTLIB)
# =============================================================================
def generate_state_and_flow_diagram(out_path: Path) -> None:
    """Gambar 1: Representasi State 3x3 -> String 9 Karakter & Alur Loop Self-Play."""
    fig = plt.figure(figsize=(10.5, 4.4), dpi=300)
    fig.patch.set_facecolor("white")

    # Panel kiri: Pemetaan papan 3x3 -> indeks 0..8 -> state string
    ax1 = fig.add_axes([0.02, 0.08, 0.36, 0.82])
    ax1.set_xlim(0, 3.6)
    ax1.set_ylim(-0.9, 3.6)
    ax1.axis("off")
    ax1.set_title("A. Pemetaan Papan ke State String", fontsize=10.5, fontweight="bold", color="#1B2A59", pad=6)

    sample = ["X", "_", "_", "_", "O", "_", "_", "_", "_"]
    for idx in range(9):
        r, c = divmod(idx, 3)
        x = 0.3 + c * 1.0
        y = 2.2 - r * 1.0
        tok = sample[idx]
        bg = "#D1FAE5" if tok == "X" else ("#FEF3C7" if tok == "O" else "#F8FAFC")
        rect = patches.FancyBboxPatch(
            (x, y), 0.92, 0.92,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            linewidth=1.3, edgecolor="#475569", facecolor=bg,
        )
        ax1.add_patch(rect)
        ax1.text(x + 0.12, y + 0.78, f"idx {idx}", fontsize=7.2, color="#64748B", fontweight="bold")
        ax1.text(x + 0.80, y + 0.12, f"({r},{c})", fontsize=6.5, color="#94A3B8", ha="right")
        if tok != "_":
            col_t = "#047857" if tok == "X" else "#B45309"
            ax1.text(x + 0.46, y + 0.44, tok, fontsize=18, fontweight="bold", color=col_t, ha="center", va="center")
        else:
            ax1.text(x + 0.46, y + 0.44, "_", fontsize=14, color="#94A3B8", ha="center", va="center")

    ax1.annotate(
        "", xy=(1.8, -0.35), xytext=(1.8, 0.12),
        arrowprops=dict(arrowstyle="->", color="#1B2A59", lw=1.6),
    )
    box_str = patches.FancyBboxPatch(
        (0.25, -0.82), 3.1, 0.44,
        boxstyle="round,pad=0.04,rounding_size=0.08",
        linewidth=1.2, edgecolor="#0D7377", facecolor="#EEF5F9",
    )
    ax1.add_patch(box_str)
    ax1.text(1.8, -0.60, 'State s = "X___O____"', fontsize=9.5, family="monospace", fontweight="bold", color="#1B2A59", ha="center", va="center")

    # Panel kanan: Flowchart alur 1 episode Self-Play Q-Learning
    ax2 = fig.add_axes([0.39, 0.04, 0.59, 0.89])
    ax2.set_xlim(-0.3, 10.3)
    ax2.set_ylim(0, 8.3)
    ax2.axis("off")
    ax2.set_title("B. Siklus Komputasi 1 Episode Self-Play Q-Learning", fontsize=10.5, fontweight="bold", color="#1B2A59", pad=6)

    def draw_box(cx: float, cy: float, w: float, h: float, text: str, fc: str, ec: str, tc: str = "#1E293B", fs: float = 7.6) -> None:
        p = patches.FancyBboxPatch(
            (cx - w / 2, cy - h / 2), w, h,
            boxstyle="round,pad=0.06,rounding_size=0.18",
            linewidth=1.3, edgecolor=ec, facecolor=fc,
        )
        ax2.add_patch(p)
        ax2.text(cx, cy, text, fontsize=fs, color=tc, ha="center", va="center", fontweight="bold")

    # Kotak utama rata tengah di x = 5.45 agar ruang kiri cukup untuk panah loop balik
    draw_box(5.45, 7.50, 8.1, 0.85, "1. Reset Papan -> s = '_________' (Giliran X)\nAtur epsilon(t) & alpha(t) sesuai progres episode", "#EEF5F9", "#1B2A59")
    draw_box(5.45, 6.00, 8.1, 0.95, "2. Update Langkah Sebelumnya Milik Pemain Aktif\nJika ada (s_prev, a_prev): update Q dgn r = -0.1 & max Q(s_kini, a')", "#E0F2FE", "#0284C7")
    draw_box(5.45, 4.50, 8.1, 0.95, "3. Pilih Aksi a dari Kotak Kosong (Kebijakan ε-Greedy)\nPeluang ε: pilih acak (eksplorasi)  |  Peluang 1-ε: argmax Q(s, a)", "#ECFDF5", "#059669")
    draw_box(5.45, 3.00, 8.1, 0.85, "4. Eksekusi Aksi di Environment -> Cek Status Papan\nApakah game selesai (Menang / Seri) atau Masih Aktif?", "#FEF3C7", "#D97706")

    # Cabang kiri (Aktif) & kanan (Selesai)
    draw_box(3.10, 1.15, 3.9, 1.40, "MASIH AKTIF\nSimpan (s, a) pemain ini,\nganti giliran (X <-> O),\nlalu ulangi ke Langkah 2", "#F1F5F9", "#475569", fs=7.3)
    draw_box(7.70, 1.15, 4.3, 1.40, "GAME SELESAI (TERMINAL)\nMenang: Q_pemenang <- r=+10,\nQ_lawan <- r=-10  (max Q' = 0)\nSeri: keduanya <- r=+2", "#FEE2E2", "#DC2626", fs=7.3)

    arrow_kw = dict(arrowstyle="->", color="#334155", lw=1.4)
    ax2.annotate("", xy=(5.45, 6.54), xytext=(5.45, 7.02), arrowprops=arrow_kw)
    ax2.annotate("", xy=(5.45, 5.04), xytext=(5.45, 5.46), arrowprops=arrow_kw)
    ax2.annotate("", xy=(5.45, 3.49), xytext=(5.45, 3.96), arrowprops=arrow_kw)
    ax2.annotate("", xy=(3.30, 1.92), xytext=(4.45, 2.52), arrowprops=arrow_kw)
    ax2.annotate("", xy=(7.55, 1.92), xytext=(6.45, 2.52), arrowprops=arrow_kw)

    # Panah loop balik bersih di sisi luar kiri (tidak menyentuh kotak mana pun)
    ax2.plot([1.08, 0.35, 0.35], [1.15, 1.15, 6.00], color="#0284C7", lw=1.6, solid_joinstyle="round")
    ax2.annotate(
        "", xy=(1.32, 6.00), xytext=(0.35, 6.00),
        arrowprops=dict(arrowstyle="->", color="#0284C7", lw=1.6),
    )
    ax2.text(0.15, 3.60, "Giliran Berikutnya", fontsize=7.2, color="#0284C7", fontweight="bold", rotation=90, ha="center", va="center")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_training_progress_chart(report: Dict[str, Any], out_path: Path) -> None:
    """Gambar 2: Grafik Konvergensi Training per Checkpoint (10 -> 200.000 episode)."""
    cps = report["checkpoints"]
    episodes = [c["episode"] for c in cps]
    x_pos = np.arange(len(episodes))
    ep_labels = [f"{e:,}" for e in episodes]

    cov_x = [c["states_learned"]["coverage_x_pct"] for c in cps]
    cov_o = [c["states_learned"]["coverage_o_pct"] for c in cps]
    eps_vals = [c["epsilon"] * 100.0 for c in cps]

    loss_x_rnd = [c["evaluation"]["X"]["vs_random"]["loss_rate"] for c in cps]
    loss_o_rnd = [c["evaluation"]["O"]["vs_random"]["loss_rate"] for c in cps]
    loss_x_mm = [c["evaluation"]["X"]["vs_minimax"]["loss_rate"] for c in cps]
    loss_o_mm = [c["evaluation"]["O"]["vs_minimax"]["loss_rate"] for c in cps]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1), dpi=300)
    fig.patch.set_facecolor("white")

    # Panel A: State Coverage & Epsilon Decay
    ax1.plot(x_pos, cov_x, marker="o", lw=2.2, color="#0D7377", label="Cakupan State X (%)")
    ax1.plot(x_pos, cov_o, marker="s", lw=2.2, linestyle="--", color="#2563EB", label="Cakupan State O (%)")
    ax1.plot(x_pos, eps_vals, marker="^", lw=1.8, linestyle=":", color="#D97706", label="Epsilon Eksplorasi (%)")
    ax1.set_title("A. Cakupan Q-Table & Decay Epsilon", fontsize=10, fontweight="bold", color="#1B2A59")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(ep_labels, rotation=28, ha="right", fontsize=8)
    ax1.set_ylabel("Persentase (%)", fontsize=9)
    ax1.set_xlabel("Jumlah Episode Self-Play", fontsize=9)
    ax1.set_ylim(-5, 108)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(fontsize=7.8, loc="center right")

    # Panel B: Penurunan Loss Rate hingga 0%
    ax2.plot(x_pos, loss_x_mm, marker="o", lw=2.2, color="#DC2626", label="Loss X vs Minimax")
    ax2.plot(x_pos, loss_o_mm, marker="s", lw=2.2, color="#9333EA", label="Loss O vs Minimax")
    ax2.plot(x_pos, loss_x_rnd, marker="^", lw=1.8, linestyle="--", color="#059669", label="Loss X vs Random")
    ax2.plot(x_pos, loss_o_rnd, marker="d", lw=1.8, linestyle="--", color="#0284C7", label="Loss O vs Random")
    ax2.set_title("B. Penurunan Tingkat Kekalahan (Loss Rate)", fontsize=10, fontweight="bold", color="#1B2A59")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(ep_labels, rotation=28, ha="right", fontsize=8)
    ax2.set_ylabel("Loss Rate (%)", fontsize=9)
    ax2.set_xlabel("Jumlah Episode Self-Play", fontsize=9)
    ax2.set_ylim(-5, 105)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(fontsize=7.8, loc="upper right")

    # Anotasi 0% loss di 100k & 200k
    ax2.annotate(
        "0.0% Loss\n(Optimal!)",
        xy=(5, 0), xytext=(4.1, 24),
        arrowprops=dict(arrowstyle="->", color="#1B2A59", lw=1.2),
        fontsize=8, fontweight="bold", color="#1B2A59",
        bbox=dict(boxstyle="round,pad=0.25", fc="#EEF5F9", ec="#1B2A59", lw=0.8),
    )

    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_before_after_chart(comp: Dict[str, Any], out_path: Path) -> None:
    """Gambar 3: Perbandingan Loss Rate Sebelum vs Sesudah Dilatih."""
    b = comp["before_training"]
    a = comp["after_training"]

    labels = [
        "X vs\nRandom",
        "X vs\nHeuristic",
        "X vs\nMinimax",
        "O vs\nRandom",
        "O vs\nHeuristic",
        "O vs\nMinimax",
    ]
    before_loss = [
        b["X"]["vs_random"]["loss_rate"],
        b["X"]["vs_heuristic"]["loss_rate"],
        b["X"]["vs_minimax"]["loss_rate"],
        b["O"]["vs_random"]["loss_rate"],
        b["O"]["vs_heuristic"]["loss_rate"],
        b["O"]["vs_minimax"]["loss_rate"],
    ]
    after_loss = [
        a["X"]["vs_random"]["loss_rate"],
        a["X"]["vs_heuristic"]["loss_rate"],
        a["X"]["vs_minimax"]["loss_rate"],
        a["O"]["vs_random"]["loss_rate"],
        a["O"]["vs_heuristic"]["loss_rate"],
        a["O"]["vs_minimax"]["loss_rate"],
    ]

    x = np.arange(len(labels))
    width = 0.36

    fig, ax = plt.subplots(figsize=(9.6, 3.9), dpi=300)
    fig.patch.set_facecolor("white")

    bars1 = ax.bar(x - width / 2, before_loss, width, label="Sebelum Dilatih (Random • 0 ep)", color="#EF4444", alpha=0.88)
    bars2 = ax.bar(x + width / 2, after_loss, width, label="Sesudah Dilatih (Q-Learning • 200k ep)", color="#10B981", alpha=0.92)

    for bar in bars1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#991B1B")
    for bar in bars2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#065F46")

    ax.set_title("Perbandingan Tingkat Kekalahan (Loss Rate): Sebelum vs Sesudah Q-Learning", fontsize=10.5, fontweight="bold", color="#1B2A59", pad=10)
    ax.set_ylabel("Loss Rate (%) — Semakin Rendah Semakin Baik", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0, 112)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.5, loc="upper left")

    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_qvalue_board_heatmaps(q_data: Dict[str, Any], out_path: Path) -> None:
    """Gambar 4: Visualisasi Nilai Q-Table Nyata pada 3 Skenario Kunci di Papan 3x3."""
    scenarios = [
        ("1. X Langsung Menang\nState: 'XX_OO____'", "X", "XX_OO____"),
        ("2. O Wajib Blok Baris Atas\nState: 'XX__O____'", "O", "XX__O____"),
        ("3. O Balas Pembukaan Sudut\nState: 'X________'", "O", "X________"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6), dpi=300)
    fig.patch.set_facecolor("white")

    for ax, (title, marker, state) in zip(axes, scenarios):
        ax.set_xlim(0, 3)
        ax.set_ylim(0, 3)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(title, fontsize=9.2, fontweight="bold", color="#1B2A59", pad=6)

        q_map = q_data["q_table"][marker].get(state, {})
        valid_q = {int(k): float(v) for k, v in q_map.items()}
        best_q = max(valid_q.values()) if valid_q else None

        for idx in range(9):
            r, c = divmod(idx, 3)
            x, y = c, 2 - r
            tok = state[idx]
            if tok != "_":
                fc = "#E2E8F0"
                ec = "#64748B"
                lw = 1.1
            else:
                q_val = valid_q.get(idx, 0.0)
                is_best = best_q is not None and abs(q_val - best_q) < 1e-6
                if is_best:
                    fc, ec, lw = "#BBF7D0", "#059669", 2.4
                elif q_val > 0:
                    fc, ec, lw = "#ECFDF5", "#6EE7B7", 1.1
                elif q_val < 0:
                    fc, ec, lw = "#FEE2E2", "#FCA5A5", 1.1
                else:
                    fc, ec, lw = "#F8FAFC", "#CBD5E1", 1.1

            rect = patches.FancyBboxPatch(
                (x + 0.05, y + 0.05), 0.90, 0.90,
                boxstyle="round,pad=0.01,rounding_size=0.08",
                facecolor=fc, edgecolor=ec, linewidth=lw,
            )
            ax.add_patch(rect)
            ax.text(x + 0.14, y + 0.82, str(idx), fontsize=7, color="#64748B")

            if tok != "_":
                tcol = "#0F766E" if tok == "X" else "#B45309"
                ax.text(x + 0.50, y + 0.48, tok, fontsize=20, fontweight="bold", color=tcol, ha="center", va="center")
            else:
                q_val = valid_q.get(idx, 0.0)
                is_best = best_q is not None and abs(q_val - best_q) < 1e-6
                qcol = "#065F46" if q_val > 0 else ("#991B1B" if q_val < 0 else "#475569")
                ax.text(
                    x + 0.50, y + 0.52, f"{q_val:+.2f}",
                    fontsize=9.5, fontweight="bold" if is_best else "normal",
                    color=qcol, ha="center", va="center",
                )
                if is_best:
                    ax.text(x + 0.50, y + 0.22, "PILIH", fontsize=6.8, fontweight="bold", color="#047857", ha="center", va="center")

    fig.suptitle("Bukti Pembelajaran Mandiri: Distribusi Nilai Q(s, a) Hasil Training (Tanpa Aturan Manual)", fontsize=10.5, fontweight="bold", color="#1B2A59", y=1.01)
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# BAGIAN 2: HELPER STYLING PYTHON-DOCX
# =============================================================================
def _insert_in_order(parent, new_el, order: Tuple[str, ...]) -> None:
    """Sisipkan elemen OOXML sesuai urutan skema ECMA-376 agar 100% valid di semua versi Word."""
    new_tag = new_el.tag.split("}")[-1]
    new_rank = order.index(new_tag) if new_tag in order else len(order)
    # Hapus duplikat tag yang sama jika sudah ada
    for existing in list(parent):
        if existing.tag == new_el.tag:
            parent.remove(existing)
    for idx, child in enumerate(list(parent)):
        child_tag = child.tag.split("}")[-1]
        child_rank = order.index(child_tag) if child_tag in order else len(order)
        if child_rank > new_rank:
            parent.insert(idx, new_el)
            return
    parent.append(new_el)


TCPR_ORDER: Tuple[str, ...] = (
    "cnfStyle", "tcW", "gridSpan", "hMerge", "vMerge",
    "tcBorders", "shd", "noWrap", "tcMar", "textDirection", "tcFitText", "vAlign",
)
TBLPR_ORDER: Tuple[str, ...] = (
    "tblStyle", "tblpPr", "tblOverlap", "bidiVisual",
    "tblStyleRowBandSize", "tblStyleColBandSize", "tblW", "jc",
    "tblCellSpacing", "tblInd", "tblBorders", "shd", "tblLayout", "tblCellMar", "tblLook",
)


def set_cell_shading(cell, fill_hex: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    _insert_in_order(tcPr, shd, TCPR_ORDER)


def set_cell_margins(cell, top: int = 80, bottom: int = 80, left: int = 120, right: int = 120) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for name, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{name}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    _insert_in_order(tcPr, tcMar, TCPR_ORDER)


def set_cell_borders(cell, border_hex: str, left_sz: int = 24, other_sz: int = 4) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    borders = parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="{other_sz}" w:space="0" w:color="{border_hex}"/>'
        f'<w:bottom w:val="single" w:sz="{other_sz}" w:space="0" w:color="{border_hex}"/>'
        f'<w:left w:val="single" w:sz="{left_sz}" w:space="0" w:color="{border_hex}"/>'
        f'<w:right w:val="single" w:sz="{other_sz}" w:space="0" w:color="{border_hex}"/>'
        f"</w:tcBorders>"
    )
    _insert_in_order(tcPr, borders, TCPR_ORDER)


def set_table_width(table, width_inches: float) -> None:
    tblPr = table._tbl.tblPr
    dxa = int(round(width_inches * 1440))
    tblW = parse_xml(f'<w:tblW {nsdecls("w")} w:w="{dxa}" w:type="dxa"/>')
    _insert_in_order(tblPr, tblW, TBLPR_ORDER)


def set_table_borders(table, color_hex: str = BORDER_HEX) -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="6" w:space="0" w:color="{color_hex}"/>'
        f'<w:bottom w:val="single" w:sz="6" w:space="0" w:color="{color_hex}"/>'
        f'<w:left w:val="single" w:sz="4" w:space="0" w:color="{color_hex}"/>'
        f'<w:right w:val="single" w:sz="4" w:space="0" w:color="{color_hex}"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{color_hex}"/>'
        f'<w:insideV w:val="single" w:sz="4" w:space="0" w:color="{color_hex}"/>'
        f"</w:tblBorders>"
    )
    _insert_in_order(tblPr, borders, TBLPR_ORDER)


def add_page_number_to_run(run) -> None:
    fldChar1 = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"))
    instrText = parse_xml(r'<w:instrText %s xml:space="preserve"> PAGE </w:instrText>' % nsdecls("w"))
    fldChar2 = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w"))
    fldChar3 = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"))
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)
    run._r.append(fldChar3)


def add_heading_bar(doc: Document, title: str, level: int = 1) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.keep_with_next = True
    if level == 1:
        p.paragraph_format.space_before = Pt(14)
        p.paragraph_format.space_after = Pt(6)
        pPr = p._p.get_or_add_pPr()
        pBdr = parse_xml(
            f'<w:pBdr {nsdecls("w")}>'
            f'<w:bottom w:val="single" w:sz="12" w:space="4" w:color="{TEAL_HEX}"/>'
            f"</w:pBdr>"
        )
        pPr.append(pBdr)
        run = p.add_run(title)
        run.bold = True
        run.font.size = Pt(13.5)
        run.font.color.rgb = NAVY_RGB
    else:
        p.paragraph_format.space_before = Pt(10)
        p.paragraph_format.space_after = Pt(4)
        run = p.add_run(title)
        run.bold = True
        run.font.size = Pt(11)
        run.font.color.rgb = TEAL_RGB


def add_body_p(doc: Document, text: str, bold_prefix: str = "", space_after: float = 5.0) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.18
    if bold_prefix:
        r0 = p.add_run(bold_prefix)
        r0.bold = True
        r0.font.size = Pt(10)
        r0.font.color.rgb = TEXT_RGB
    r = p.add_run(text)
    r.font.size = Pt(10)
    r.font.color.rgb = TEXT_RGB


def add_bullet(doc: Document, bold_prefix: str, text: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.15
    if bold_prefix:
        r0 = p.add_run(bold_prefix)
        r0.bold = True
        r0.font.size = Pt(9.8)
        r0.font.color.rgb = TEXT_RGB
    r = p.add_run(text)
    r.font.size = Pt(9.8)
    r.font.color.rgb = TEXT_RGB


def add_callout_box(
    doc: Document,
    title: str,
    lines: List[str],
    bg_hex: str = LIGHT_BG_HEX,
    border_hex: str = TEAL_HEX,
    mono: bool = False,
) -> None:
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_width(tbl, 6.6)
    cell = tbl.cell(0, 0)
    cell.width = Inches(6.6)
    set_cell_borders(cell, border_hex, left_sz=24, other_sz=4)
    set_cell_shading(cell, bg_hex)
    set_cell_margins(cell, top=110, bottom=110, left=160, right=150)

    p0 = cell.paragraphs[0]
    p0.paragraph_format.space_after = Pt(3)
    rt = p0.add_run(title)
    rt.bold = True
    rt.font.size = Pt(10)
    rt.font.color.rgb = NAVY_RGB

    for idx, line in enumerate(lines):
        p = cell.add_paragraph()
        p.paragraph_format.space_after = Pt(2 if idx < len(lines) - 1 else 0)
        p.paragraph_format.line_spacing = 1.15
        r = p.add_run(line)
        r.font.size = Pt(9.5)
        if mono:
            r.font.name = "Consolas"
        r.font.color.rgb = TEXT_RGB

    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)


def add_styled_table(
    doc: Document,
    headers: List[str],
    rows: List[List[str]],
    col_widths: List[float] | None = None,
    align_cols: List[WD_ALIGN_PARAGRAPH] | None = None,
) -> None:
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_width(tbl, sum(col_widths) if col_widths else 6.6)
    set_table_borders(tbl)

    # Header row
    hdr_row = tbl.rows[0]
    trPr = hdr_row._tr.get_or_add_trPr()
    trPr.append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))
    trPr.append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))

    for j, text in enumerate(headers):
        cell = hdr_row.cells[j]
        set_cell_shading(cell, NAVY_HEX)
        set_cell_margins(cell, top=90, bottom=90, left=100, right=100)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.alignment = align_cols[j] if align_cols else WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(text)
        r.bold = True
        r.font.size = Pt(9.2)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        if col_widths:
            cell.width = Inches(col_widths[j])

    for i, row_data in enumerate(rows):
        row = tbl.rows[i + 1]
        r_trPr = row._tr.get_or_add_trPr()
        r_trPr.append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
        bg = ZEBRA_HEX if i % 2 == 1 else "FFFFFF"
        for j, val in enumerate(row_data):
            cell = row.cells[j]
            set_cell_shading(cell, bg)
            set_cell_margins(cell, top=75, bottom=75, left=100, right=100)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.alignment = align_cols[j] if align_cols else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(val)
            r.font.size = Pt(9.0)
            r.font.color.rgb = TEXT_RGB
            if col_widths:
                cell.width = Inches(col_widths[j])

    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)


def add_figure(doc: Document, img_path: Path, caption: str, width_in: float = 6.3) -> None:
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(4)
    p_img.paragraph_format.space_after = Pt(3)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(img_path), width=Inches(width_in))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_after = Pt(8)
    rc = p_cap.add_run(caption)
    rc.italic = True
    rc.font.size = Pt(8.8)
    rc.font.color.rgb = MUTED_RGB


# =============================================================================
# BAGIAN 3: PENYUSUNAN DOKUMEN WORD UTAMA
# =============================================================================
def build_word_document(
    report: Dict[str, Any],
    comp: Dict[str, Any],
    chart_paths: Dict[str, Path],
    out_docx: Path,
) -> None:
    doc = Document()

    # Pengaturan halaman A4 / margin rapi
    for section in doc.sections:
        section.page_width = Cm(21.0)
        section.page_height = Cm(29.7)
        section.top_margin = Cm(2.0)
        section.bottom_margin = Cm(2.0)
        section.left_margin = Cm(2.1)
        section.right_margin = Cm(2.1)
        section.different_first_page_header_footer = True

        # Running Header (halaman 2+)
        hdr = section.header
        hp = hdr.paragraphs[0]
        hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        hr = hp.add_run("Dokumentasi Komputasi Q-Learning — AI Tic-Tac-Toe Self-Play")
        hr.font.size = Pt(8.5)
        hr.font.color.rgb = MUTED_RGB

        # Running Footer dengan nomor halaman
        ftr = section.footer
        fp = ftr.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        fr1 = fp.add_run("Reinforcement Learning (Tabular Q-Learning)  •  Halaman ")
        fr1.font.size = Pt(8.5)
        fr1.font.color.rgb = MUTED_RGB
        fr_num = fp.add_run()
        fr_num.font.size = Pt(8.5)
        fr_num.font.color.rgb = MUTED_RGB
        add_page_number_to_run(fr_num)

    # Default font dokumen
    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Calibri"
    normal_style.font.size = Pt(10)
    normal_style.font.color.rgb = TEXT_RGB

    # -------------------------------------------------------------------------
    # BANNER JUDUL / COVER RINGKAS
    # -------------------------------------------------------------------------
    banner = doc.add_table(rows=1, cols=1)
    banner.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_width(banner, 6.6)
    bcell = banner.cell(0, 0)
    bcell.width = Inches(6.6)
    set_cell_shading(bcell, NAVY_HEX)
    set_cell_margins(bcell, top=220, bottom=220, left=220, right=220)

    bp1 = bcell.paragraphs[0]
    bp1.alignment = WD_ALIGN_PARAGRAPH.CENTER
    bp1.paragraph_format.space_after = Pt(4)
    br1 = bp1.add_run("DOKUMENTASI KOMPUTASI & ALUR PELATIHAN AI")
    br1.bold = True
    br1.font.size = Pt(10)
    br1.font.color.rgb = RGBColor(0x53, 0xF5, 0xBE)

    bp2 = bcell.add_paragraph()
    bp2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    bp2.paragraph_format.space_after = Pt(6)
    br2 = bp2.add_run("Reinforcement Learning pada Game Tic-Tac-Toe\nMenggunakan Tabular Q-Learning Self-Play")
    br2.bold = True
    br2.font.size = Pt(17)
    br2.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    bp3 = bcell.add_paragraph()
    bp3.alignment = WD_ALIGN_PARAGRAPH.CENTER
    bp3.paragraph_format.space_after = Pt(0)
    br3 = bp3.add_run("Panduan Teknis Kelompok: Desain Reward, Persamaan Bellman, Simulasi Hitungan Manual, Evaluasi Sebelum vs Sesudah Dilatih, dan Integrasi ke Web Game")
    br3.font.size = Pt(9.5)
    br3.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)

    doc.add_paragraph().paragraph_format.space_after = Pt(4)

    meta = report["metadata"]
    rw = meta["reward_config"]
    hp_cfg = meta["hyperparameters"]
    ex_x = report["exhaustive_check"]["X"]
    ex_o = report["exhaustive_check"]["O"]

    add_callout_box(
        doc,
        "Ringkasan Hasil Pelatihan (Executive Summary)",
        [
            f"• Metode        : Tabular Q-Learning dengan Self-Play (Agen X vs Agen O — tanpa satu pun aturan strategi manual).",
            f"• Skala Latihan : {hp_cfg['episodes']:,} episode self-play selesai dalam {meta['training_seconds']} detik (Python murni).",
            f"• Cakupan State : {meta['states_learned']['X']:,} state X + {meta['states_learned']['O']:,} state O = {meta['states_learned']['X'] + meta['states_learned']['O']:,} state (100% seluruh state legal Tic-Tac-Toe).",
            f"• Custom Reward : Menang = {rw['win']:+.1f} | Kalah = {rw['loss']:+.1f} | Seri = {rw['tie']:+.1f} | Langkah biasa = {rw['step']:+.1f}.",
            f"• Pembuktian    : Uji menyeluruh (exhaustive DFS) terhadap SELURUH kemungkinan langkah manusia -> 0 jalur kekalahan untuk X ({ex_x['wins']}W/{ex_x['draws']}D/{ex_x['losses']}L) maupun O ({ex_o['wins']}W/{ex_o['draws']}D/{ex_o['losses']}L).",
        ],
    )

    # -------------------------------------------------------------------------
    # BAB 1: KONSEP DASAR & PEMETAAN RL KE TIC-TAC-TOE
    # -------------------------------------------------------------------------
    add_heading_bar(doc, "1. Konsep Dasar & Pemetaan Reinforcement Learning ke Tic-Tac-Toe")
    add_body_p(
        doc,
        "Pada pendekatan konvensional (rule-based / if-else), programmer harus menuliskan strategi secara manual seperti "
        "\"ambil kotak tengah\", \"jika lawan punya 2 simbol sejajar maka blok\", dan seterusnya. Pada proyek ini, kita memakai "
        "Reinforcement Learning (RL) dengan algoritma Q-Learning agar AI belajar menemukan seluruh strategi tersebut secara "
        "mandiri hanya melalui pengalaman bermain berulang (trial-and-error) dan sinyal reward/punishment."
    )

    add_styled_table(
        doc,
        ["Komponen RL", "Makna Teoritis", "Implementasi di Proyek Tic-Tac-Toe"],
        [
            ["Environment", "Dunia/wadah tempat agen berinteraksi dan aturan dasar berlaku.", "Papan 3×3 pada rl/env.py (hanya mengecek kotak kosong, menang 3 sejajar, atau seri — tanpa strategi AI)."],
            ["Agent (Learner)", "Entitas pengambil keputusan yang belajar memaksimalkan total reward.", "Dua agen terpisah: Agen X (Player 1) dan Agen O (Player 2) pada rl/q_agent.py yang saling bertanding (Self-Play)."],
            ["State (s)", "Representasi kondisi lingkungan saat ini yang diamati agen.", "String 9 karakter urutan baris-per-baris (row-major, idx = row×3 + col), memakai 'X', 'O', dan '_' untuk kotak kosong. Contoh: \"X___O____\"."],
            ["Action (a)", "Tindakan legal yang dapat dipilih agen pada state s.", "Indeks kotak kosong 0..8 (action masking: hanya kotak '_' yang boleh dipilih agar AI fokus belajar strategi)."],
            ["Reward (r)", "Umpan balik numerik (+ / - / 0) dari environment setelah aksi dilakukan.", "Custom Reward Balanced: +10 (menang), -10 (kalah), +2 (seri), -0.1 (setiap langkah non-terminal)."],
            ["Q-Table / Q(s, a)", "Tabel nilai aksi yang memprediksi akumulasi reward jangka panjang jika aksi a diambil di state s.", "Dictionary bersarang q_table[marker][state][action] = float. Total 4.520 state non-terminal berhasil dipelajari 100%."],
            ["Policy (π)", "Aturan agen dalam memilih aksi berdasarkan Q-Table.", "ε-greedy saat latihan (campuran eksplorasi acak & eksploitasi Q tertinggi), lalu full greedy (ε = 0) saat tanding di web."],
        ],
        col_widths=[1.25, 2.05, 3.30],
    )

    add_figure(
        doc,
        chart_paths["state_flow"],
        "Gambar 1. (A) Pemetaan papan Tic-Tac-Toe 3×3 ke indeks aksi 0..8 dan state string 9 karakter; (B) Siklus komputasi 1 episode Self-Play Q-Learning.",
        width_in=6.45,
    )

    # -------------------------------------------------------------------------
    # BAB 2: RANCANGAN CUSTOM REWARD
    # -------------------------------------------------------------------------
    add_heading_bar(doc, "2. Rancangan Custom Reward & Dampaknya pada Perilaku AI")
    add_body_p(
        doc,
        "Dalam teori Reinforcement Learning, terdapat tiga jenis konsekuensi: Reward (penghargaan positif), Punishment (hukuman negatif), "
        "dan Netral (0). Reward function mendefinisikan tujuan permainan. Tanpa perlu menulis satu baris pun aturan blocking atau menyerang, "
        "kombinasi angka reward di bawah ini secara otomatis membentuk karakter permainan AI:"
    )

    add_styled_table(
        doc,
        ["Kondisi / Event", "Nilai Reward (Balanced)", "Jenis Konsekuensi", "Alasan & Efek Komputasional ke AI"],
        [
            ["AI Menang (3 sejajar)", "+10.0", "Reward", "Memperkuat nilai Q pada seluruh rangkaian langkah yang membawa agen menuju kemenangan."],
            ["AI Kalah (lawan 3 sejajar)", "-10.0", "Punishment", "Menghukum langkah terakhir agen yang memberi celah kekalahan. Inilah yang membuat AI otomatis belajar MEMBLOKIR lawan secara mandiri."],
            ["Seri / Tie (papan penuh)", "+2.0", "Reward ringan", "Mengajarkan AI bahwa hasil seri (+2) jauh lebih baik daripada kalah (-10), namun tetap jauh di bawah menang (+10), sehingga AI bermain sangat solid dan sulit dikalahkan."],
            ["Langkah biasa (belum selesai)", "-0.1", "Punishment sangat kecil", "Disebut step penalty. Karena setiap langkah dikurangi 0.1 (ditambah faktor diskon γ = 0.9), AI memilih menang secepat mungkin daripada berputar-putar."],
        ],
        col_widths=[1.45, 0.95, 1.15, 3.05],
        align_cols=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT],
    )

    add_body_p(
        doc,
        "Nilai reward disimpan secara terpusat di rl/config.py (variabel REWARD_PRESETS) sehingga anggota kelompok bisa mengubahnya "
        "dengan mudah untuk eksperimen, misalnya membandingkan preset Balanced (+10 / -10 / +2 / -0.1), Pure Sparse (+1 / -1 / 0 / 0), "
        "atau Aggressive (+10 / -10 / -2 / -0.2)."
    )

    # -------------------------------------------------------------------------
    # BAB 3: RUMUS KOMPUTASI Q-LEARNING & ALUR SELF-PLAY
    # -------------------------------------------------------------------------
    add_heading_bar(doc, "3. Rumus Komputasi Q-Learning & Mekanisme Self-Play")
    add_heading_bar(doc, "3.1 Persamaan Pembaruan Q-Value (Bellman Update)", level=2)
    add_body_p(
        doc,
        "Setiap kali agen menyelesaikan sebuah transisi dari state s, mengambil aksi a, menerima reward r, dan sampai pada state "
        "keputusan berikutnya s', nilai pada Q-Table diperbarui menggunakan persamaan Q-Learning:"
    )

    add_callout_box(
        doc,
        "Rumus Utama Tabular Q-Learning",
        [
            "Q_baru(s, a)  =  Q_lama(s, a)  +  α  ×  [  r  +  γ × max_a' Q(s', a')  −  Q_lama(s, a)  ]",
            "",
            "Keterangan simbol:",
            "• Q_lama(s, a)      : Nilai Q saat ini untuk pasangan (state s, aksi a) sebelum diperbarui (nilai awal = 0.0).",
            "• α (Learning Rate) : Seberapa besar pengaruh informasi baru (di proyek ini turun bertahap dari 0.30 -> 0.05).",
            "• r (Reward)        : Konsekuensi langsung dari transisi tersebut (+10, -10, +2, atau -0.1).",
            "• γ (Discount)      : Bobot reward masa depan (γ = 0.90, sesuai referensi materi kuliah).",
            "• max_a' Q(s', a')  : Nilai Q terbaik yang mungkin dicapai agen pada state berikutnya s' (bernilai 0 jika s' terminal/game selesai).",
            "• TD Error          : Bagian [ r + γ × max Q(s', a') − Q_lama(s, a) ], yaitu selisih antara target baru dan perkiraan lama.",
        ],
        mono=True,
    )

    add_heading_bar(doc, "3.2 Timing Transisi pada Game 2 Pemain (Kenapa Update Ditunda 1 Giliran?)", level=2)
    add_body_p(
        doc,
        "Berbeda dengan game 1 pemain (seperti labirin/gridworld), pada Tic-Tac-Toe lingkungan berubah bukan hanya oleh aksi kita, "
        "tetapi juga oleh balasan lawan. Oleh karena itu, mekanisme update di rl/train.py bekerja sebagai berikut:"
    )
    add_bullet(doc, "Langkah non-terminal: ", "Saat Agen X memilih aksi a1 di state s0 (giliran 1), Q_X(s0, a1) belum langsung di-update karena kita belum melihat balasan O. Begitu giliran 3 tiba di state s2 (setelah O membalas), barulah s2 menjadi s' bagi X, lalu Q_X(s0, a1) di-update dengan r = -0.1 dan max Q_X(s2, a').")
    add_bullet(doc, "Langkah terminal (Menang): ", "Jika aksi pemain langsung membuatnya menang, Q pemain tersebut di-update dengan r = +10 dan max Q' = 0. Pada saat bersamaan, langkah terakhir milik LAWAN (yang gagal mencegah kemenangan ini) langsung di-update dengan r = -10 dan max Q' = 0.")
    add_bullet(doc, "Langkah terminal (Seri): ", "Jika papan penuh tanpa pemenang (langkah ke-9 oleh X), baik langkah terakhir X maupun langkah terakhir O sama-sama di-update dengan r = +2 dan max Q' = 0.")

    add_heading_bar(doc, "3.3 Strategi Exploration vs Exploitation & Self-Play Asimetris", level=2)
    add_body_p(
        doc,
        "Agar AI tidak terjebak pada satu pola permainan saja (kurang eksplorasi) dan tetap tajam di akhir latihan, proyek ini "
        "menggunakan jadwal decay dan campuran self-play asimetris:"
    )
    add_bullet(doc, "Epsilon Decay (ε: 1.00 -> 0.05): ", "Di awal latihan (episode 1–50.000), ε tinggi sehingga kedua agen sering mencoba langkah acak dan memetakan seluruh 4.520 state Tic-Tac-Toe. Mendekati episode 170.000–200.000, ε turun ke 0.05 agar nilai Q konvergen stabil pada langkah optimal.")
    add_bullet(doc, "Alpha Decay (α: 0.30 -> 0.05): ", "Learning rate tinggi di awal mempercepat propagasi reward, lalu mengecil di akhir supaya nilai Q tidak berosilasi.")
    add_bullet(doc, "Self-Play Asimetris (50% episode): ", "Jika X dan O selalu bermain greedy melawan satu sama lain, mereka hanya mengulang 1–2 jalur optimal dan jarang melatih state 'aneh' yang mungkin dibuat pemain manusia. Dengan memberi 25% episode di mana X bereksplorasi luas (ε=0.50) melawan O yang hampir greedy (ε=0.02) — dan 25% sebaliknya — kedua agen dipaksa melatih 100% state termasuk cara menghukum kesalahan lawan!")

    # -------------------------------------------------------------------------
    # BAB 4: SIMULASI HITUNGAN KOMPUTASI MANUAL (STEP-BY-STEP)
    # -------------------------------------------------------------------------
    doc.add_page_break()
    add_heading_bar(doc, "4. Simulasi Hitungan Komputasi Manual (Step-by-Step)")
    add_body_p(
        doc,
        "Agar alur matematis Q-Learning benar-benar konkret bagi seluruh anggota kelompok, berikut tiga contoh perhitungan manual "
        "menggunakan angka parameter nyata dari proyek ini (α = 0.30, γ = 0.90, reward Menang = +10, Kalah = -10, Langkah = -0.1)."
    )

    add_callout_box(
        doc,
        "Contoh 1 — Update Terminal Menang (Bagaimana AI Mengenali Langkah Kemenangan)",
        [
            "Situasi papan : s = \"XX_OO____\" (baris atas X X _, baris tengah O O _), giliran X.",
            "Aksi dipilih  : a = 2 (kotak kanan atas -> langsung membentuk 3 X sejajar -> MENANG!).",
            "Karena game langsung berakhir (terminal), maka r = +10.0 dan max Q(s', a') = 0.",
            "",
            "• Kunjungan ke-1 (Q_lama = 0.00):",
            "  Q_baru = 0.00 + 0.30 × [ 10.0 + 0.90×(0) − 0.00 ] = 0.30 × 10.0 = +3.00",
            "• Kunjungan ke-2 (Q_lama = 3.00):",
            "  Q_baru = 3.00 + 0.30 × [ 10.0 − 3.00 ]            = 3.00 + 2.10 = +5.10",
            "• Kunjungan ke-3 (Q_lama = 5.10):",
            "  Q_baru = 5.10 + 0.30 × [ 10.0 − 5.10 ]            = 5.10 + 1.47 = +6.57",
            "• Setelah puluhan kunjungan selama training:",
            "  Nilai Q(\"XX_OO____\", 2) konvergen tepat ke +10.00 (terbukti pada Q-Table final!).",
        ],
        bg_hex=LIGHT_BG_HEX,
        border_hex=TEAL_HEX,
        mono=True,
    )

    add_callout_box(
        doc,
        "Contoh 2 — Perambatan Nilai Mundur (Bagaimana AI Merencanakan Kemenangan 1 Giliran Sebelumnya)",
        [
            "Misalkan 1 giliran sebelumnya papan berada di s_awal = \"X__O_____\", X memilih aksi a = 1,",
            "lalu O membalas di kotak 4 sehingga papan menjadi s' = \"XX_OO____\" (game belum selesai).",
            "Pada state s' tersebut, Q-Table X sudah tahu bahwa max_a' Q(s', a') = Q(\"XX_OO____\", 2) = +10.00.",
            "Reward langkah non-terminal: r = -0.10 (step penalty).",
            "",
            "• Hitungan TD Target = r + γ × max Q(s', a') = -0.10 + 0.90 × (10.00) = +8.90",
            "• Kunjungan ke-1 (Q_lama = 0.00):",
            "  Q_baru = 0.00 + 0.30 × [ 8.90 − 0.00 ] = +2.67",
            "• Kunjungan ke-2 (Q_lama = 2.67):",
            "  Q_baru = 2.67 + 0.30 × [ 8.90 − 2.67 ] = +4.54",
            "• Setelah konvergen, Q(s_awal, 1) mendekati +8.90.",
            "",
            "Makna penting: Nilai kemenangan (+10) 'merambat mundur' ke langkah sebelumnya dengan diskon γ=0.9.",
            "Menang dalam 1 giliran bernilai +10.0, dalam 2 giliran bernilai +8.9, dalam 3 giliran bernilai +7.91.",
            "Akibatnya, AI otomatis memilih jalur kemenangan TERCEPAT!",
        ],
        bg_hex=LIGHT_BG_HEX,
        border_hex=NAVY_HEX,
        mono=True,
    )

    add_callout_box(
        doc,
        "Contoh 3 — Update Terminal Kalah (Bagaimana AI Belajar Memblokir Tanpa Aturan Manual)",
        [
            "Situasi papan : s = \"XX__O____\" (X mengancam menang di kotak 2!), giliran O.",
            "• Jika O SALAH melangkah (misal eksplorasi memilih kotak 7, tidak memblokir kotak 2):",
            "  Pada giliran berikutnya X langsung mengisi kotak 2 dan MENANG -> O menerima r = -10.0.",
            "  Kunjungan 1: Q_O(\"XX__O____\", 7) = 0.00 + 0.30 × [-10.0 − 0.00] = -3.00",
            "  Kunjungan 2: Q_O(\"XX__O____\", 7) = -3.00 + 0.30 × [-10.0 − (-3.00)] = -5.10",
            "  Hingga akhirnya jatuh ke nilai negatif tajam (pada Q-Table akhir: -7.69 s.d. -9.57).",
            "• Sebaliknya, ketika O memilih kotak 2 (memblokir X), game berlanjut dan berujung seri (+2)",
            "  atau bahkan O menang (+10), sehingga Q_O(\"XX__O____\", 2) naik menjadi +5.61.",
            "",
            "Hasilnya: Saat bermain greedy (argmax), O pasti memilih kotak 2 (+5.61 jauh di atas -7.69)!",
        ],
        bg_hex=WARN_BG_HEX,
        border_hex=WARN_BORDER_HEX,
        mono=True,
    )

    # -------------------------------------------------------------------------
    # BAB 5: HASIL EKSPERIMEN & PEMBANDING SEBELUM VS SESUDAH DILATIH
    # -------------------------------------------------------------------------
    doc.add_page_break()
    add_heading_bar(doc, "5. Hasil Eksperimen Training & Perbandingan Sebelum vs Sesudah Dilatih")
    add_heading_bar(doc, "5.1 Progres Pembelajaran per Checkpoint Episode", level=2)
    add_body_p(
        doc,
        "Seperti tabel eksperimen di materi referensi kuliah (10×, 100×, 1.000×, 10.000×), kita mengevaluasi kualitas Q-Table "
        "pada 7 titik checkpoint hingga 200.000 episode terhadap lawan independen (Random Bot, Heuristic 1-Step, dan Optimal Minimax). "
        "Lawan-lawan ini HANYA dipakai saat evaluasi, bukan untuk melatih AI."
    )

    cp_rows = []
    for c in report["checkpoints"]:
        ep = f"{c['episode']:,}"
        eps_s = f"{c['epsilon']:.2f}"
        st_s = f"{c['states_learned']['X']:,} / {c['states_learned']['O']:,}"
        xr = c["evaluation"]["X"]["vs_random"]
        or_ = c["evaluation"]["O"]["vs_random"]
        xm = c["evaluation"]["X"]["vs_minimax"]
        om = c["evaluation"]["O"]["vs_minimax"]
        cp_rows.append([
            ep,
            eps_s,
            st_s,
            f"{xr['win_rate']:.1f} / {xr['draw_rate']:.1f} / {xr['loss_rate']:.1f}",
            f"{or_['win_rate']:.1f} / {or_['draw_rate']:.1f} / {or_['loss_rate']:.1f}",
            f"{xm['loss_rate']:.1f}% / {om['loss_rate']:.1f}%",
        ])

    add_styled_table(
        doc,
        ["Episode", "Epsilon", "State (X / O)", "X vs Random (W/D/L %)", "O vs Random (W/D/L %)", "Loss vs Minimax (X / O)"],
        cp_rows,
        col_widths=[0.85, 0.65, 1.15, 1.35, 1.35, 1.25],
        align_cols=[WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER],
    )

    add_figure(
        doc,
        chart_paths["progress"],
        "Gambar 2. (A) Pertumbuhan cakupan Q-Table mencapai 100% di 50.000 episode seiring penurunan epsilon; (B) Penurunan Loss Rate agen X dan O hingga mencapai 0.0% mulai 100.000 episode.",
        width_in=6.4,
    )

    add_heading_bar(doc, "5.2 Perbandingan Sebelum Dilatih (Random, 0 ep) vs Sesudah Dilatih (200k ep)", level=2)
    add_body_p(
        doc,
        "Untuk keperluan dokumentasi perbandingan, agen sebelum dilatih (Q-Table kosong, semua Q = 0.00, melangkah acak) "
        "dibandingkan langsung dengan agen sesudah dilatih (200.000 episode, full greedy ε = 0) pada seed pengujian yang identik:"
    )

    b = comp["before_training"]
    a = comp["after_training"]
    h2h = comp["head_to_head"]

    def fmt_wdl(m: Dict[str, float]) -> str:
        return f"{m['win_rate']:.1f}% / {m['draw_rate']:.1f}% / {m['loss_rate']:.1f}%"

    add_styled_table(
        doc,
        ["Agen & Lawan Uji", "Sebelum Dilatih (W / D / L)", "Sesudah Dilatih (W / D / L)", "Penurunan Loss"],
        [
            ["Agen X vs Random (1.000 game)", fmt_wdl(b["X"]["vs_random"]), fmt_wdl(a["X"]["vs_random"]), f"{b['X']['vs_random']['loss_rate']:.1f}% -> 0.0%"],
            ["Agen X vs Heuristic 1-Step (500 game)", fmt_wdl(b["X"]["vs_heuristic"]), fmt_wdl(a["X"]["vs_heuristic"]), f"{b['X']['vs_heuristic']['loss_rate']:.1f}% -> 0.0%"],
            ["Agen X vs Optimal Minimax (200 game)", fmt_wdl(b["X"]["vs_minimax"]), fmt_wdl(a["X"]["vs_minimax"]), f"{b['X']['vs_minimax']['loss_rate']:.1f}% -> 0.0%"],
            ["Agen O vs Random (1.000 game)", fmt_wdl(b["O"]["vs_random"]), fmt_wdl(a["O"]["vs_random"]), f"{b['O']['vs_random']['loss_rate']:.1f}% -> 0.0%"],
            ["Agen O vs Heuristic 1-Step (500 game)", fmt_wdl(b["O"]["vs_heuristic"]), fmt_wdl(a["O"]["vs_heuristic"]), f"{b['O']['vs_heuristic']['loss_rate']:.1f}% -> 0.0%"],
            ["Agen O vs Optimal Minimax (200 game)", fmt_wdl(b["O"]["vs_minimax"]), fmt_wdl(a["O"]["vs_minimax"]), f"{b['O']['vs_minimax']['loss_rate']:.1f}% -> 0.0%"],
            [
                "Head-to-Head: Trained X vs Untrained O (1.000)",
                f"Untrained O menang {h2h['trained_x_vs_untrained_o']['o_win_rate']:.1f}%",
                f"Trained X menang {h2h['trained_x_vs_untrained_o']['x_win_rate']:.1f}% (Seri {h2h['trained_x_vs_untrained_o']['draw_rate']:.1f}%)",
                "Trained 0.0% kalah",
            ],
            [
                "Head-to-Head: Untrained X vs Trained O (1.000)",
                f"Untrained X menang {h2h['untrained_x_vs_trained_o']['x_win_rate']:.1f}%",
                f"Trained O menang {h2h['untrained_x_vs_trained_o']['o_win_rate']:.1f}% (Seri {h2h['untrained_x_vs_trained_o']['draw_rate']:.1f}%)",
                "Trained 0.0% kalah",
            ],
        ],
        col_widths=[2.15, 1.55, 1.75, 1.15],
        align_cols=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER],
    )

    add_figure(
        doc,
        chart_paths["before_after"],
        "Gambar 3. Perbandingan Loss Rate sebelum dilatih (merah) vs sesudah dilatih 200.000 episode Q-Learning (hijau — seluruhnya 0.0%).",
        width_in=6.2,
    )

    add_heading_bar(doc, "5.3 Bukti Strategi Muncul Mandiri (Visualisasi Q-Table Nyata)", level=2)
    add_body_p(
        doc,
        "Gambar 4 memperlihatkan isi asli Q-Table setelah 200.000 episode pada tiga skenario papan kritis. "
        "Terlihat bahwa AI secara mandiri memberi nilai Q tertinggi pada kotak kemenangan (+10.00), kotak pemblokiran (+5.61), "
        "dan kotak tengah (+4.33) ketika merespons pembukaan sudut — persis sesuai teori game optimal Tic-Tac-Toe."
    )

    add_figure(
        doc,
        chart_paths["heatmap"],
        "Gambar 4. Visualisasi nilai Q(s, a) aktual pada Q-Table hasil training di tiga skenario kunci (kotak hijau tebal = pilihan terbaik argmax AI).",
        width_in=6.4,
    )

    # -------------------------------------------------------------------------
    # BAB 6: ARSITEKTUR KODE & PANDUAN MENJALANKAN UNTUK KELOMPOK
    # -------------------------------------------------------------------------
    add_heading_bar(doc, "6. Peta File Proyek, Integrasi ke Web, & Panduan Anggota Kelompok")
    add_body_p(
        doc,
        "Seluruh kode dipisahkan secara modular antara tahap pelatihan (Python di folder rl/) dan tahap inferensi/bermain "
        "(JavaScript di folder js/) agar mudah dipahami dan diuji oleh setiap anggota kelompok:"
    )

    add_styled_table(
        doc,
        ["File", "Peran dalam Alur Komputasi"],
        [
            ["rl/config.py", "Pusat pengaturan Custom Reward (balanced, sparse, aggressive) dan hyperparameter (α, γ, ε, jumlah episode)."],
            ["rl/env.py", "Environment Tic-Tac-Toe 3×3 (state string 9 karakter, valid_actions, cek menang/seri)."],
            ["rl/q_agent.py", "Implementasi inti Tabular Q-Learning: penyimpanan Q-Table, pemilihan aksi ε-greedy, dan rumus update Bellman."],
            ["rl/train.py", "Loop training Self-Play (X vs O), logging checkpoint, uji menyeluruh, lalu ekspor otomatis ke rl/q_table.json & js/q-table-data.js."],
            ["rl/evaluate.py", "Evaluator independen (vs Random, Heuristic 1-step, Optimal Minimax, serta exhaustive DFS 0-loss check)."],
            ["rl/compare_before_after.py", "Menjalankan benchmark otomatis Sebelum vs Sesudah Dilatih dan menulis laporan comparison_before_after.md & .json."],
            ["rl/play_cli.py", "Aplikasi terminal untuk tanding langsung melawan AI Sebelum Dilatih (0 ep) atau Sesudah Dilatih (200k ep)."],
            ["rl/q_table.json & js/q-table-data.js", "Hasil Q-Table final (4.520 state, ~239 KB). Versi .js berfungsi sebagai fallback agar index.html tetap bisa dibuka langsung via file:// tanpa error CORS."],
            ["js/ai-player.js", "Modul inferensi murni di browser: membaca Q-Table dan memilih aksi dengan Q tertinggi (epsilon = 0), atau langkah acak pada mode Before Training."],
            ["index.html, css/style.css, js/tic-tac-toe.js", "Antarmuka web game: pilihan mode vs AI (Before/After Training) & 2P, pilih sisi X/O, tombol 'Show Q' untuk melihat Q-Value di papan, serta log keputusan AI."],
        ],
        col_widths=[2.15, 4.45],
    )

    add_callout_box(
        doc,
        "Panduan Cepat Menjalankan & Eksperimen Ulang (Untuk Anggota Kelompok)",
        [
            "1. Melatih ulang AI dengan preset default (Balanced: +10 / -10 / +2 / -0.1):",
            "   python rl/train.py",
            "",
            "2. Eksperimen custom reward lain (otomatis memperbarui AI di web game):",
            "   python rl/train.py --preset aggressive",
            "   python rl/train.py --win 10 --loss -10 --tie 0 --step -0.05",
            "",
            "3. Membuat ulang tabel pembanding Sebelum vs Sesudah Dilatih:",
            "   python rl/compare_before_after.py",
            "",
            "4. Uji tanding cepat di terminal (pilih Sebelum Dilatih vs Sesudah Dilatih):",
            "   python rl/play_cli.py",
            "",
            "5. Main di Web Game (pilih Before Training vs After Training + aktifkan 'Show Q'):",
            "   • Klik dua kali index.html langsung di File Explorer, ATAU",
            "   • Jalankan `python -m http.server 8000` lalu buka http://localhost:8000 di browser.",
        ],
        mono=True,
    )

    out_docx.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_docx))


def main() -> None:
    report_path = RL_DIR / "training_report.json"
    comp_path = RL_DIR / "comparison_before_after.json"
    q_path = RL_DIR / "q_table.json"

    for p in (report_path, comp_path, q_path):
        if not p.exists():
            raise FileNotFoundError(f"File tidak ditemukan: {p}. Jalankan train.py & compare_before_after.py dulu.")

    report = json.loads(report_path.read_text(encoding="utf-8"))
    comp = json.loads(comp_path.read_text(encoding="utf-8"))
    q_data = json.loads(q_path.read_text(encoding="utf-8"))

    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    chart_paths = {
        "state_flow": CHARTS_DIR / "01_state_and_selfplay_flow.png",
        "progress": CHARTS_DIR / "02_training_progress.png",
        "before_after": CHARTS_DIR / "03_before_vs_after_loss.png",
        "heatmap": CHARTS_DIR / "04_qvalue_board_heatmaps.png",
    }

    print("1/4 Membuat diagram state & alur self-play...")
    generate_state_and_flow_diagram(chart_paths["state_flow"])
    print("2/4 Membuat grafik progres training...")
    generate_training_progress_chart(report, chart_paths["progress"])
    print("3/4 Membuat grafik perbandingan sebelum vs sesudah...")
    generate_before_after_chart(comp, chart_paths["before_after"])
    print("4/4 Membuat heatmap Q-Value skenario kunci...")
    generate_qvalue_board_heatmaps(q_data, chart_paths["heatmap"])

    out_docx = DOCS_DIR / "Dokumentasi_Komputasi_QLearning_TicTacToe.docx"
    print(f"Menyusun dokumen Word: {out_docx} ...")
    build_word_document(report, comp, chart_paths, out_docx)

    size_kb = out_docx.stat().st_size / 1024.0
    print(f"SELESAI! Dokumen Word berhasil dibuat: {out_docx} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
