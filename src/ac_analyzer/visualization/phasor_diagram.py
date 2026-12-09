r"""[TV5] Trực quan hóa Giản đồ Vector Pha (Fresnel Phasor Diagram) trên Hệ Tọa độ Cực.

Biểu diễn trực quan độ lớn hiệu dụng (RMS) và độ lệch pha của điện thế các nút (Volt)
cùng dòng điện nhánh mở rộng (Ampere) tại một tần số hoạt động xác lập.
"""

import math
from pathlib import Path
from typing import List, Optional, Tuple, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from ac_analyzer.models import SolutionState
from ac_analyzer.mna import phasor_to_polar

MAX_AUTO_PHASOR_NODES: int = 12


def _configure_scientific_rc() -> None:
    matplotlib.rcParams["font.family"] = "sans-serif"
    matplotlib.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Liberation Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False


def _draw_polar_vectors(
    ax: plt.Axes,
    items: List[Tuple[str, complex]],
    unit: str,
    subtitle: str,
) -> None:
    """Vẽ tập vector phức lên một trục tọa độ cực kèm bảng chú giải ngoài khung."""
    ax.set_theta_zero_location("E")
    ax.set_theta_direction(1)
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.6)

    cmap = plt.get_cmap("tab10" if len(items) <= 10 else "tab20")
    max_mag = max((abs(val) for _, val in items), default=1.0)
    max_mag = max(max_mag, 1e-9)
    ax.set_ylim(0.0, max_mag * 1.16)

    for idx, (label, c_val) in enumerate(items):
        mag, deg = phasor_to_polar(c_val)
        rad = math.radians(deg)
        color = cmap(idx % cmap.N)
        legend_text = f"{label}: {mag:.2f} {unit} \u2220 {deg:+.2f}\u00b0"

        ax.plot([0.0, rad], [0.0, mag], color=color, linewidth=2.0, label=legend_text)
        ax.annotate(
            "",
            xy=(rad, mag),
            xytext=(rad, max(0.0, mag * 0.02)),
            arrowprops={"arrowstyle": "-|>", "color": color, "lw": 2.0, "mutation_scale": 13},
        )

    ax.set_title(subtitle, fontsize=11.0, fontweight="bold", pad=16)
    if items:
        ax.legend(
            loc="upper left",
            bbox_to_anchor=(1.08, 1.05),
            fontsize=8.6,
            framealpha=0.93,
            borderaxespad=0.0,
        )


def plot_phasor(
    sol: SolutionState,
    save_path: Optional[Union[str, Path]] = None,
    nodes: Optional[List[str]] = None,
    title: Optional[str] = None,
    include_branch_currents: bool = False,
    dpi: int = 300,
) -> Figure:
    """Vẽ giản đồ vector pha Fresnel cho thế nút (và tùy chọn dòng nhánh mở rộng).

    Args:
        sol: Trạng thái nghiệm phức ``SolutionState`` tại tần số góc ``sol.omega``.
        save_path: Đường dẫn xuất tệp ảnh (tự tạo thư mục cha và đóng hình sau khi lưu).
        nodes: Danh sách tên nút cần vẽ (mặc định lấy tối đa 12 nút có biên độ $> 10^{-12}$ V).
        title: Tiêu đề chung của giản đồ.
        include_branch_currents: Nếu ``True`` và có dữ liệu ``sol.branch_currents``, vẽ thêm
            khung cực thứ hai bên cạnh dành riêng cho dòng điện (Ampere).
        dpi: Độ phân giải ảnh xuất (mặc định ``300``).

    Returns:
        Đối tượng ``matplotlib.figure.Figure``.
    """
    _configure_scientific_rc()

    if nodes is not None:
        selected_voltages: List[Tuple[str, complex]] = [
            (n, sol.node_voltages[n]) for n in nodes if n in sol.node_voltages
        ]
    else:
        non_zero = [
            (n, val)
            for n, val in sol.node_voltages.items()
            if abs(val) > 1e-12
        ]
        selected_voltages = non_zero[:MAX_AUTO_PHASOR_NODES]

    has_currents = bool(include_branch_currents and len(sol.branch_currents) > 0)

    if has_currents:
        fig, (ax_v, ax_i) = plt.subplots(
            1,
            2,
            figsize=(14.0, 5.8),
            subplot_kw={"projection": "polar"},
        )
        fig.subplots_adjust(wspace=0.72)
        _draw_polar_vectors(ax_v, selected_voltages, unit="V", subtitle="Phasor Điện áp Nút (RMS)")
        current_items = list(sol.branch_currents.items())[:MAX_AUTO_PHASOR_NODES]
        _draw_polar_vectors(ax_i, current_items, unit="A", subtitle="Phasor Dòng điện Nhánh (RMS)")
    else:
        fig, ax_v = plt.subplots(
            1,
            1,
            figsize=(8.2, 5.8),
            subplot_kw={"projection": "polar"},
        )
        _draw_polar_vectors(ax_v, selected_voltages, unit="V", subtitle="Phasor Điện áp Nút (RMS)")

    freq_hz = sol.omega / (2.0 * np.pi)
    chart_title = (
        title
        if title
        else f"Giản đồ Vector Pha Fresnel tại f = {freq_hz:.2f} Hz"
    )
    fig.suptitle(chart_title, fontsize=12.5, fontweight="bold", y=1.02)

    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.close(fig)

    return fig


__all__ = ["MAX_AUTO_PHASOR_NODES", "plot_phasor"]
