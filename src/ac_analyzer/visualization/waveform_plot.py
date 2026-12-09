r"""[TV5] Khôi phục và Trực quan hóa Sóng Điều hòa Tức thời Miền Thời gian $x(t)$.

Chuyển đổi ngược từ nghiệm Phasor hiệu dụng (RMS) $\dot{X} = |\dot{X}| e^{j\varphi}$ tại tần số góc $\omega$
sang hàm thời gian thực:

.. math::
    x(t) = \sqrt{2}\,|\dot{X}|\,\cos(\omega t + \varphi)
"""

import math
from pathlib import Path
from typing import Dict, List, Optional, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from ac_analyzer.analysis.power import recover_branch_current
from ac_analyzer.models import CircuitGraph, Component, SolutionState


def _configure_scientific_rc() -> None:
    matplotlib.rcParams["font.family"] = "sans-serif"
    matplotlib.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Liberation Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False


def reconstruct_waveform(phasor_rms: complex, omega: float, t: np.ndarray) -> np.ndarray:
    r"""Khôi phục mảng tín hiệu tức thời $x(t) = \sqrt{2}|\dot{X}|\cos(\omega t + \arg(\dot{X}))$.

    Args:
        phasor_rms: Số phức Phasor biểu diễn theo giá trị hiệu dụng (RMS).
        omega: Tần số góc $\omega > 0$ (rad/s).
        t: Mảng thời điểm cần tính $t$ (giây).

    Returns:
        Mảng ``np.ndarray`` thực (``np.float64``) cùng kích thước với ``t``.

    Raises:
        ValueError: Nếu ``omega <= 0`` hoặc không hữu hạn.
    """
    if not math.isfinite(float(omega)) or float(omega) <= 0.0:
        raise ValueError(f"Tần số góc omega phải hữu hạn và > 0 rad/s, nhận: {omega!r}.")

    t_arr = np.asarray(t, dtype=np.float64)
    c_val = np.complex128(phasor_rms)
    peak_amplitude = math.sqrt(2.0) * float(np.abs(c_val))
    phase_rad = float(np.angle(c_val))

    return np.asarray(peak_amplitude * np.cos(float(omega) * t_arr + phase_rad), dtype=np.float64)


def plot_waveforms(
    circuit: CircuitGraph,
    sol: SolutionState,
    save_path: Optional[Union[str, Path]] = None,
    voltage_nodes: Optional[List[str]] = None,
    current_branches: Optional[List[str]] = None,
    num_cycles: float = 2.0,
    num_points: int = 600,
    title: Optional[str] = None,
    dpi: int = 300,
) -> Figure:
    r"""Vẽ đồ thị sóng tức thời $u(t)$ và $i(t)$ trên miền thời gian trong ``num_cycles`` chu kỳ.

    Args:
        circuit: Đồ thị mạng điện ``CircuitGraph``.
        sol: Nghiệm xác lập ``SolutionState`` tại tần số góc ``sol.omega``.
        save_path: Đường dẫn xuất tệp ảnh (nếu có).
        voltage_nodes: Danh sách nút cần vẽ điện áp (mặc định lấy tối đa 4 nút khác ``GND`` đầu tiên).
        current_branches: Danh sách mã nhánh cần vẽ dòng điện (mặc định lấy nguồn ``VAC`` đầu tiên).
        num_cycles: Số chu kỳ sóng hiển thị (mặc định ``2.0``).
        num_points: Số điểm rời rạc hóa trục thời gian (mặc định ``600``).
        title: Tiêu đề đồ thị.
        dpi: Độ phân giải ảnh xuất (mặc định ``300``).

    Returns:
        Đối tượng ``matplotlib.figure.Figure``.
    """
    _configure_scientific_rc()

    if num_cycles <= 0.0 or num_points < 10:
        raise ValueError("Tham số num_cycles phải > 0 và num_points phải >= 10.")

    omega = float(sol.omega)
    period_s = (2.0 * math.pi) / omega
    t_sec = np.linspace(0.0, num_cycles * period_s, num=num_points, dtype=np.float64)

    if period_s >= 1e-3:
        t_scaled = t_sec * 1e3
        t_unit = "ms"
    else:
        t_scaled = t_sec * 1e6
        t_unit = "\u03bcs"

    if voltage_nodes is None:
        v_nodes = [n for n in sol.node_voltages if n != circuit.reference_node][:4]
    else:
        v_nodes = [n for n in voltage_nodes if n in sol.node_voltages]

    comp_map: Dict[str, Component] = {c.id: c for c in circuit.components if c.type != "M"}
    if current_branches is None:
        first_vac = next((c.id for c in circuit.components if c.type == "VAC"), None)
        i_branches = [first_vac] if first_vac is not None else []
    else:
        i_branches = [cid for cid in current_branches if cid in comp_map]

    has_v = len(v_nodes) > 0
    has_i = len(i_branches) > 0

    if has_v and has_i:
        fig, (ax_v, ax_i) = plt.subplots(
            2,
            1,
            figsize=(9.5, 6.4),
            sharex=True,
            gridspec_kw={"height_ratios": [1.15, 1.0], "hspace": 0.14},
        )
    elif has_v:
        fig, ax_v = plt.subplots(1, 1, figsize=(9.5, 4.2))
        ax_i = None
    else:
        fig, ax_i = plt.subplots(1, 1, figsize=(9.5, 4.2))
        ax_v = None

    cmap = plt.get_cmap("tab10")

    if ax_v is not None and has_v:
        for idx, node in enumerate(v_nodes):
            v_phasor = sol.node_voltages[node]
            u_t = reconstruct_waveform(v_phasor, omega, t_sec)
            u_peak = math.sqrt(2.0) * abs(v_phasor)
            deg = math.degrees(math.atan2(v_phasor.imag, v_phasor.real))
            ax_v.plot(
                t_scaled,
                u_t,
                linestyle="-",
                linewidth=1.9,
                color=cmap(idx % 10),
                label=f"$u_{{{node}}}(t)$ ($U_{{\\max}}$ = {u_peak:.2f} V, $\\varphi$ = {deg:+.1f}\u00b0)",
            )
        ax_v.axhline(0.0, color="#7f8c8d", linewidth=0.8, alpha=0.7)
        ax_v.set_ylabel("Điện áp tức thời u(t) [V]", fontsize=10.5, fontweight="bold")
        ax_v.grid(True, linestyle="--", linewidth=0.6, alpha=0.55)
        ax_v.legend(loc="upper right", fontsize=8.6, framealpha=0.92)

    if ax_i is not None and has_i:
        for idx, cid in enumerate(i_branches):
            comp = comp_map[cid]
            i_phasor = recover_branch_current(comp, circuit, sol)
            i_t = reconstruct_waveform(i_phasor, omega, t_sec)
            i_peak = math.sqrt(2.0) * abs(i_phasor)
            deg = math.degrees(math.atan2(i_phasor.imag, i_phasor.real))
            ax_i.plot(
                t_scaled,
                i_t,
                linestyle="--",
                linewidth=1.9,
                color=cmap((idx + 4) % 10),
                label=f"$i_{{{cid}}}(t)$ ($I_{{\\max}}$ = {i_peak:.2f} A, $\\varphi$ = {deg:+.1f}\u00b0)",
            )
        ax_i.axhline(0.0, color="#7f8c8d", linewidth=0.8, alpha=0.7)
        ax_i.set_ylabel("Dòng điện tức thời i(t) [A]", fontsize=10.5, fontweight="bold")
        ax_i.grid(True, linestyle="--", linewidth=0.6, alpha=0.55)
        ax_i.legend(loc="upper right", fontsize=8.6, framealpha=0.92)

    bottom_ax = ax_i if (ax_i is not None and has_i) else ax_v
    assert bottom_ax is not None
    bottom_ax.set_xlabel(f"Thời gian t ({t_unit})", fontsize=10.5, fontweight="bold")

    freq_hz = omega / (2.0 * math.pi)
    chart_title = (
        title
        if title
        else f"Dạng Sóng Tức thời Miền Thời gian tại f = {freq_hz:.2f} Hz ($U_{{\\max}} = \\sqrt{{2}} U_{{\\mathrm{{rms}}}}$)"
    )
    fig.suptitle(chart_title, fontsize=12.2, fontweight="bold", y=0.98)

    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.close(fig)

    return fig


__all__ = ["reconstruct_waveform", "plot_waveforms"]
