r"""[TV5] Trực quan hóa Bản đồ Nhiệt Sụt áp Lưới Phân phối Điện (Grid Voltage Drop Heatmap).

Kết hợp biểu đồ cột phân loại ngưỡng chất lượng điện áp ($\Delta U < 5\%$, $5\text{–}10\%$, $\ge 10\%$)
và đồ thị tô-pô mạng thanh cái ``networkx`` tự động rút gọn các nút nối tiếp trung gian.
"""

from collections import deque
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import matplotlib

matplotlib.use("Agg")
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from ac_analyzer.models import CircuitGraph, SolutionState
from ac_analyzer.topology.incidence import is_physical_branch


def _configure_scientific_rc() -> None:
    matplotlib.rcParams["font.family"] = "sans-serif"
    matplotlib.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Liberation Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False


def _natural_sort_key(text: str) -> List[Any]:
    """Khóa sắp xếp tự nhiên để ``BUS2`` đứng trước ``BUS10``."""
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", text)]


def _build_reduced_bus_graph(circuit: CircuitGraph, selected_buses: List[str]) -> nx.Graph:
    """Dựng đồ thị vô hướng giữa các thanh cái và rút gọn mọi nút nối tiếp trung gian (như ``Mxx``)."""
    ref = circuit.reference_node
    bus_set: Set[str] = set(selected_buses)

    full_adj: Dict[str, Set[str]] = {
        node: set() for node in circuit.node_to_idx if node != ref
    }
    for comp in circuit.components:
        if not is_physical_branch(comp):
            continue
        if comp.n_pos == ref or comp.n_neg == ref:
            continue
        if comp.n_pos in full_adj and comp.n_neg in full_adj and comp.n_pos != comp.n_neg:
            full_adj[comp.n_pos].add(comp.n_neg)
            full_adj[comp.n_neg].add(comp.n_pos)

    g_bus = nx.Graph()
    for bus in selected_buses:
        g_bus.add_node(bus)

    # Cạnh nối trực tiếp giữa 2 thanh cái
    for bus in selected_buses:
        for nbr in full_adj.get(bus, set()):
            if nbr in bus_set and nbr != bus:
                g_bus.add_edge(bus, nbr)

    # Rút gọn các thành phần liên thông của nút trung gian không thuộc bus_set (ví dụ M01, M12...)
    visited_mid: Set[str] = set()
    for node in full_adj:
        if node in bus_set or node in visited_mid:
            continue

        touched_buses: Set[str] = set()
        queue: deque[str] = deque([node])
        visited_mid.add(node)

        while queue:
            curr = queue.popleft()
            for nbr in full_adj[curr]:
                if nbr in bus_set:
                    touched_buses.add(nbr)
                elif nbr not in visited_mid:
                    visited_mid.add(nbr)
                    queue.append(nbr)

        touched_sorted = sorted(touched_buses, key=_natural_sort_key)
        for i in range(len(touched_sorted)):
            for j in range(i + 1, len(touched_sorted)):
                g_bus.add_edge(touched_sorted[i], touched_sorted[j])

    return g_bus


def _drop_bar_color(drop_pct: float) -> str:
    """Mã màu cảnh báo chất lượng điện năng theo độ sụt áp ΔU (%)."""
    if drop_pct < 5.0:
        return "#27ae60"  # Xanh lục: an toàn (< 5%)
    if drop_pct < 10.0:
        return "#f39c12"  # Vàng cam: cảnh báo (5% - 10%)
    return "#c0392b"      # Đỏ: vi phạm ngưỡng sụt áp (>= 10%)


def plot_grid_voltage_heatmap(
    circuit: CircuitGraph,
    sol: SolutionState,
    nominal_voltage_v: float = 220.0,
    bus_nodes: Optional[List[str]] = None,
    save_path: Optional[Union[str, Path]] = None,
    title: Optional[str] = None,
    dpi: int = 300,
) -> Figure:
    r"""Vẽ hồ sơ cột sụt áp thanh cái và bản đồ nhiệt tô-pô mạng lưới điện phân phối (`1 x 2`).

    Args:
        circuit: Đồ thị mạng điện ``CircuitGraph``.
        sol: Nghiệm thế nút phức ``SolutionState``.
        nominal_voltage_v: Điện áp định mức lưới $V_{\text{nom}} > 0$ (mặc định ``220.0`` V).
        bus_nodes: Danh sách nút hiển thị (mặc định tự lọc các nút ``BUS*``, hoặc toàn bộ nút khác ``GND``).
        save_path: Đường dẫn lưu ảnh (nếu có).
        title: Tiêu đề chung của biểu đồ.
        dpi: Độ phân giải ảnh xuất (mặc định ``300``).

    Returns:
        Đối tượng ``matplotlib.figure.Figure``.
    """
    _configure_scientific_rc()

    if nominal_voltage_v <= 0.0:
        raise ValueError(f"Điện áp định mức nominal_voltage_v phải > 0, nhận: {nominal_voltage_v}.")

    non_ref_nodes = [n for n in circuit.node_to_idx if n != circuit.reference_node]
    if bus_nodes is not None:
        selected_buses = [n for n in bus_nodes if n in sol.node_voltages]
    else:
        bus_prefixed = [n for n in non_ref_nodes if n.upper().startswith("BUS")]
        candidates = bus_prefixed if len(bus_prefixed) > 0 else non_ref_nodes
        selected_buses = sorted(candidates, key=_natural_sort_key)

    if not selected_buses:
        raise ValueError("Không có nút thanh cái nào hợp lệ để vẽ bản đồ sụt áp.")

    magnitudes = np.array(
        [abs(sol.node_voltages[b]) for b in selected_buses],
        dtype=np.float64,
    )
    drops_pct = ((nominal_voltage_v - magnitudes) / nominal_voltage_v) * 100.0

    fig, (ax_bar, ax_net) = plt.subplots(
        1,
        2,
        figsize=(14.2, 5.8),
        gridspec_kw={"width_ratios": [1.08, 1.12], "wspace": 0.22},
    )

    # Khung trái: Biểu đồ cột phần trăm sụt áp thanh cái kèm ngưỡng cảnh báo 5% & 10%
    x_pos = np.arange(len(selected_buses))
    bar_colors = [_drop_bar_color(float(d)) for d in drops_pct]
    bars = ax_bar.bar(x_pos, drops_pct, color=bar_colors, edgecolor="#2c3e50", linewidth=0.9, width=0.58)

    ax_bar.axhline(5.0, color="#e67e22", linestyle="--", linewidth=1.3, label="Ngưỡng cảnh báo 5%")
    ax_bar.axhline(10.0, color="#c0392b", linestyle="--", linewidth=1.4, label="Ngưỡng giới hạn 10%")

    y_max = max(12.5, float(np.max(drops_pct)) * 1.24)
    y_min = min(0.0, float(np.min(drops_pct)) * 1.15)
    ax_bar.set_ylim(y_min, y_max)
    ax_bar.set_xticks(x_pos)
    ax_bar.set_xticklabels(selected_buses, fontsize=9.8, fontweight="bold")
    ax_bar.set_ylabel("Tỷ lệ sụt áp ΔU (%)", fontsize=10.5, fontweight="bold")
    ax_bar.set_title("Hồ sơ Sụt áp Thanh cái so với Định mức", fontsize=11.2, fontweight="bold")
    ax_bar.grid(True, axis="y", linestyle="--", linewidth=0.6, alpha=0.55)
    ax_bar.legend(loc="upper left", fontsize=8.6, framealpha=0.92)

    for rect, v_mag, d_pct in zip(bars, magnitudes, drops_pct):
        y_text = max(0.0, float(d_pct)) + 0.025 * (y_max - y_min)
        ax_bar.text(
            rect.get_x() + rect.get_width() / 2.0,
            y_text,
            f"{v_mag:.2f} V\n({d_pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
        )

    # Khung phải: Bản đồ nhiệt tô-pô mạng lưới thanh cái (networkx)
    g_bus = _build_reduced_bus_graph(circuit, selected_buses)
    if g_bus.number_of_edges() > 0 and g_bus.number_of_nodes() > 2:
        pos: Dict[str, Any] = nx.kamada_kawai_layout(g_bus)
    else:
        pos = nx.spring_layout(g_bus, seed=42)

    vmin = min(0.0, float(np.min(drops_pct)))
    vmax = max(11.0, float(np.max(drops_pct)) * 1.05)
    norm = Normalize(vmin=vmin, vmax=vmax)
    cmap = plt.get_cmap("RdYlGn_r")
    node_rgba = [cmap(norm(float(d))) for d in drops_pct]

    nx.draw_networkx_edges(
        g_bus,
        pos=pos,
        ax=ax_net,
        width=2.2,
        edge_color="#5d6d7e",
        alpha=0.85,
    )
    nx.draw_networkx_nodes(
        g_bus,
        pos=pos,
        nodelist=selected_buses,
        node_color=node_rgba,
        node_size=1450,
        edgecolors="#1b2631",
        linewidths=1.4,
        ax=ax_net,
    )

    node_labels = {
        bus: f"{bus}\n{mag:.1f}V\n{dp:.1f}%"
        for bus, mag, dp in zip(selected_buses, magnitudes, drops_pct)
    }
    nx.draw_networkx_labels(
        g_bus,
        pos=pos,
        labels=node_labels,
        font_size=7.8,
        font_weight="bold",
        font_color="#111111",
        ax=ax_net,
    )

    ax_net.set_title("Bản đồ Nhiệt Tô-pô Mạng Thanh cái", fontsize=11.2, fontweight="bold")
    ax_net.margins(0.18)
    ax_net.set_axis_off()

    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax_net, fraction=0.046, pad=0.03)
    cbar.set_label("Sụt áp ΔU (%)", fontsize=9.8, fontweight="bold")

    chart_title = (
        title
        if title
        else f"Phân tích Phân bố Điện áp & Sụt áp Lưới Phân phối ($V_{{\\mathrm{{nom}}}}$ = {nominal_voltage_v:.0f} V)"
    )
    fig.suptitle(chart_title, fontsize=12.6, fontweight="bold", y=0.99)

    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.close(fig)

    return fig


__all__ = ["plot_grid_voltage_heatmap"]
