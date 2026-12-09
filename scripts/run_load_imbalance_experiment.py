"""Thí nghiệm chuyên sâu trả lời trực tiếp câu hỏi nghiên cứu Nhóm N09:
So sánh 3 kịch bản phân bố phụ tải (Đều vs. Lệch vừa vs. Dồn cực đoan về BUS3)
trên lưới phân phối hạ thế 50 Hz khép vòng 6 thanh cái (04_grid_50hz_distribution.json).
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import tempfile

REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = str(REPO_ROOT / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import matplotlib.pyplot as plt
import numpy as np

from ac_analyzer.analysis import compute_branch_power, verify_tellegen
from ac_analyzer.mna import build_mna, freq_to_omega
from ac_analyzer.solver import solve_mna
from ac_analyzer.topology import parse_netlist, validate_topology

GRID_JSON = REPO_ROOT / "benchmarks" / "04_grid_50hz_distribution.json"
OUT_DIR = REPO_ROOT / "outputs" / "final_demo"
LATEX_FIGS = REPO_ROOT / "docs" / "latex_report" / "figures"

LINE_IDS = ["R_L01", "R_L12", "R_L23", "R_L14", "R_L45", "R_L35"]
BUS_NODES = ["BUS0", "BUS1", "BUS2", "BUS3", "BUS4", "BUS5"]


def _set_loads(base_data: dict, weights: dict[str, float], g_total: float, inv_l_total: float) -> dict:
    """Điều chỉnh R_load2..5 và L_load2..5 theo tỷ trọng phụ tải (giữ nguyên tổng điện dẫn)."""
    data = copy.deepcopy(base_data)
    for comp in data["components"]:
        cid = comp["id"]
        for bus_num in ("2", "3", "4", "5"):
            w = weights[f"BUS{bus_num}"]
            if cid == f"R_load{bus_num}":
                comp["value"] = round(1.0 / (g_total * w), 4)
            elif cid == f"L_load{bus_num}":
                comp["value"] = round(1.0 / (inv_l_total * w), 6)
    return data


def _load_circuit_from_dict(data: dict):
    with tempfile.NamedTemporaryFile("w", suffix=".json", encoding="utf-8", delete=False) as tf:
        json.dump(data, tf, ensure_ascii=False)
        tmp_path = Path(tf.name)
    try:
        circuit, _ = parse_netlist(tmp_path)
        return circuit
    finally:
        tmp_path.unlink(missing_ok=True)


def run_experiment() -> dict:
    base_data = json.loads(GRID_JSON.read_text(encoding="utf-8"))

    # Tổng điện dẫn R và 1/L gốc của 4 cụm phụ tải BUS2..BUS5
    g_total = 1 / 30.0 + 1 / 22.0 + 1 / 35.0 + 1 / 26.0
    inv_l_total = 1 / 0.10 + 1 / 0.065 + 1 / 0.12 + 1 / 0.08

    scenarios = [
        (
            "balanced",
            "Kịch bản 1: Phụ tải đều (25% / nút)",
            _set_loads(base_data, {"BUS2": 0.25, "BUS3": 0.25, "BUS4": 0.25, "BUS5": 0.25}, g_total, inv_l_total),
        ),
        (
            "moderate_skew",
            "Kịch bản 2: Lệch vừa (Chuẩn lưới 50 Hz)",
            base_data,
        ),
        (
            "severe_skew",
            "Kịch bản 3: Dồn cực đoan về BUS3 (65%)",
            _set_loads(base_data, {"BUS2": 0.12, "BUS3": 0.65, "BUS4": 0.11, "BUS5": 0.12}, g_total, inv_l_total),
        ),
    ]

    results = []
    for key, label, data in scenarios:
        circuit = _load_circuit_from_dict(data)
        validate_topology(circuit)
        omega = freq_to_omega(circuit.frequency_hz)
        mna_sys = build_mna(circuit, omega=omega, sparse=True)
        sol = solve_mna(mna_sys, circuit, method="sparse", use_scaling=False)
        power = compute_branch_power(circuit, sol)
        tel = verify_tellegen(power)

        bus_v = {b: float(abs(sol.node_voltages[b])) for b in BUS_NODES}
        v_min_bus = min(BUS_NODES[1:], key=lambda b: bus_v[b])
        v_min = bus_v[v_min_bus]
        v_drop_pct = (220.0 - v_min) / 220.0 * 100.0

        line_currents = {}
        line_losses = {}
        for bp in power.branches:
            if bp.component_id in LINE_IDS:
                line_currents[bp.component_id] = float(abs(bp.current))
                line_losses[bp.component_id] = float(bp.active_power_w)

        max_line = max(line_currents, key=line_currents.get)
        total_line_loss = float(sum(line_losses.values()))

        results.append(
            {
                "key": key,
                "label": label,
                "bus_voltages_v": bus_v,
                "min_voltage_bus": v_min_bus,
                "min_voltage_v": v_min,
                "max_voltage_drop_pct": v_drop_pct,
                "max_line_branch": max_line,
                "max_line_current_a": line_currents[max_line],
                "branch_R_L23_current_a": line_currents["R_L23"],
                "branch_R_L23_loss_w": line_losses["R_L23"],
                "total_line_loss_w": total_line_loss,
                "condition_number": float(sol.condition_number),
                "tellegen_abs_error_va": float(tel["abs_error"]),
            }
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    LATEX_FIGS.mkdir(parents=True, exist_ok=True)

    # Xuất JSON
    out_json = OUT_DIR / "load_imbalance_comparison.json"
    out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    # Xuất bảng Markdown
    md_lines = [
        "# Thí nghiệm Trả lời Câu hỏi N09: Phụ tải Đều vs. Phụ tải Lệch (Lưới 50 Hz)",
        "",
        "Giữ nguyên tổng điện dẫn tải $G_{\\text{tổng}}$ và tổng độ cảm nghịch đảo $\\sum 1/L_k$ trên cả 3 kịch bản:",
        "",
        "| Kịch bản | Nút áp thấp nhất | $|V_{\\min}|$ (V) | Sụt áp $\\Delta U_{\\max}$ (%) | Dòng $R_{L23}$ (A) | Tổn thất $R_{L23}$ (W) | Tổng tổn thất dây (W) | $\\kappa(M)$ | Tellegen (VA) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        md_lines.append(
            f"| {r['label']} | `{r['min_voltage_bus']}` | `{r['min_voltage_v']:.2f}` | "
            f"`{r['max_voltage_drop_pct']:.2f}%` | `{r['branch_R_L23_current_a']:.2f}` | "
            f"`{r['branch_R_L23_loss_w']:.2f}` | `{r['total_line_loss_w']:.2f}` | "
            f"`{r['condition_number']:.2f}` | `{r['tellegen_abs_error_va']:.2e}` |"
        )
    (OUT_DIR / "load_imbalance_comparison.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Vẽ biểu đồ so sánh 2 khung (Điện áp các thanh cái & Tổn thất đường dây)
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=220)
    fig.patch.set_facecolor("#FAF8F5")

    colors = ["#A68A72", "#6E523D", "#2C241E"]
    markers = ["o", "s", "^"]
    ax1.set_facecolor("#FAF8F5")
    x_bus = np.arange(len(BUS_NODES))
    for r, col, mk in zip(results, colors, markers):
        ys = [r["bus_voltages_v"][b] for b in BUS_NODES]
        ax1.plot(x_bus, ys, marker=mk, lw=2.2, color=col, label=r["label"])
    ax1.axhline(198.0, color="#8C3B2B", ls="--", lw=1.2, label="Ngưỡng sụt áp -10% (198 V)")
    ax1.set_xticks(x_bus)
    ax1.set_xticklabels(BUS_NODES, fontsize=9)
    ax1.set_ylabel("Biên độ điện áp RMS (V)", fontsize=10)
    ax1.set_title("Hồ sơ điện áp trên 6 thanh cái (50 Hz)", fontsize=11, fontweight="bold")
    ax1.grid(True, ls=":", color="#D6CEC4")
    ax1.legend(fontsize=8, frameon=False)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax2.set_facecolor("#FAF8F5")
    short_labels = ["Phụ tải đều\n(25%/nút)", "Lệch vừa\n(Chuẩn lưới)", "Dồn về BUS3\n(65% tải)"]
    x_sc = np.arange(len(results))
    w = 0.34
    loss_l23 = [r["branch_R_L23_loss_w"] for r in results]
    loss_tot = [r["total_line_loss_w"] for r in results]
    b1 = ax2.bar(x_sc - w / 2, loss_l23, w, label="Tổn thất nhánh R_L23 (W)", color="#A68A72", edgecolor="#231F1D", lw=0.8)
    b2 = ax2.bar(x_sc + w / 2, loss_tot, w, label="Tổng tổn thất toàn lưới (W)", color="#3B2E26", edgecolor="#231F1D", lw=0.8)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 6, f"{h:.1f}W", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(x_sc)
    ax2.set_xticklabels(short_labels, fontsize=9)
    ax2.set_ylabel("Công suất tổn thất nhiệt (W)", fontsize=10)
    ax2.set_title("So sánh tổn thất đường dây theo mức lệch tải", fontsize=11, fontweight="bold")
    ax2.set_ylim(0, max(loss_tot) * 1.18)
    ax2.grid(axis="y", ls=":", color="#D6CEC4")
    ax2.set_axisbelow(True)
    ax2.legend(fontsize=8.5, frameon=False)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(pad=0.8)
    fig_out = OUT_DIR / "load_imbalance_comparison.png"
    fig.savefig(fig_out, facecolor="#FAF8F5")
    fig.savefig(LATEX_FIGS / "load_imbalance_comparison.png", facecolor="#FAF8F5")
    plt.close(fig)

    print("Saved:", out_json)
    print("Saved:", fig_out)
    return {"scenarios": results}


if __name__ == "__main__":
    run_experiment()
