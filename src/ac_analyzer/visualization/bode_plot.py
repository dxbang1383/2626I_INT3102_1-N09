r"""[TV5] Trực quan hóa Biểu đồ Bode (Biên độ dB, Pha mở gói) và Số điều kiện $\kappa(M(j\omega))$.

Hỗ trợ tự động chú thích các tham số cộng hưởng (đỉnh $f_0$, ngưỡng $-3\text{ dB}$, dải thông BW,
hệ số phẩm chất $Q$) và xuất tệp ảnh khoa học độ phân giải cao trong môi trường headless.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from ac_analyzer.models import SweepResult


def _configure_scientific_rc() -> None:
    """Thiết lập phông chữ DejaVu Sans hỗ trợ đầy đủ tiếng Việt có dấu và dấu trừ chuẩn."""
    matplotlib.rcParams["font.family"] = "sans-serif"
    matplotlib.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Liberation Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False


def plot_bode(
    sweep: SweepResult,
    save_path: Optional[Union[str, Path]] = None,
    title: Optional[str] = None,
    metrics: Optional[Dict[str, Any]] = None,
    show_condition_number: bool = False,
    dpi: int = 300,
) -> Figure:
    r"""Vẽ biểu đồ Bode đáp ứng tần số $H(j\omega) = \dot{V}_{\text{out}} / \dot{V}_{\text{in}}$.

    Args:
        sweep: Kết quả quét tần số ``SweepResult``.
        save_path: Đường dẫn lưu tệp ảnh (``.png`` / ``.svg`` / ``.pdf``). Nếu khác ``None``,
            tự động tạo thư mục cha, ghi tệp và giải phóng ``plt.close(fig)``.
        title: Tiêu đề biểu đồ (mặc định tự sinh từ cặp nút vào/ra).
        metrics: Từ điển tham số từ ``extract_resonance_metrics`` để đánh dấu đỉnh và băng thông $-3\text{ dB}$.
        show_condition_number: Nếu ``True``, thêm khung thứ 3 hiển thị $\log_{10} \kappa(M(j\omega))$.
        dpi: Độ phân giải điểm ảnh trên inch (mặc định ``300``).

    Returns:
        Đối tượng ``matplotlib.figure.Figure``.
    """
    _configure_scientific_rc()

    n_panels = 3 if show_condition_number else 2
    height_ratios = [1.25, 1.0, 0.9] if show_condition_number else [1.2, 1.0]
    fig_height = 8.4 if show_condition_number else 6.2

    fig, axes = plt.subplots(
        n_panels,
        1,
        figsize=(9.5, fig_height),
        sharex=True,
        gridspec_kw={"height_ratios": height_ratios, "hspace": 0.14},
    )
    ax_mag = axes[0]
    ax_phase = axes[1]

    freqs = np.asarray(sweep.frequencies_hz, dtype=np.float64)
    gains = np.asarray(sweep.gain_db, dtype=np.float64)
    phases = np.asarray(sweep.phase_deg_unwrapped, dtype=np.float64)

    # Khung 1: Độ lợi biên độ (dB)
    ax_mag.semilogx(freqs, gains, color="#1f5aa6", linewidth=2.0, label=r"$|H(j\omega)|$ (dB)")
    ax_mag.set_ylabel("Độ lợi biên độ (dB)", fontsize=10.5, fontweight="bold")
    ax_mag.grid(True, which="both", linestyle="--", linewidth=0.6, alpha=0.55)

    if metrics is not None:
        f_peak = metrics.get("f_peak_hz")
        g_peak = metrics.get("peak_gain_db")
        f_low = metrics.get("f_low_3db_hz")
        f_high = metrics.get("f_high_3db_hz")
        bw = metrics.get("bandwidth_hz")
        q_val = metrics.get("q_factor")
        f_type = metrics.get("filter_type", "unknown")

        if f_peak is not None and g_peak is not None:
            ax_mag.plot(
                [f_peak],
                [g_peak],
                marker="o",
                markersize=6.5,
                color="#d62728",
                label=f"Đỉnh: {g_peak:.2f} dB @ {f_peak:.2f} Hz",
            )
            cutoff_db = float(g_peak) - 3.0
            ax_mag.axhline(
                cutoff_db,
                color="#ff7f0e",
                linestyle=":",
                linewidth=1.2,
                label=f"Mức -3 dB ({cutoff_db:.2f} dB)",
            )

        if f_low is not None:
            ax_mag.axvline(f_low, color="#2ca02c", linestyle="-.", linewidth=1.1, alpha=0.85)
        if f_high is not None:
            ax_mag.axvline(
                f_high,
                color="#2ca02c",
                linestyle="-.",
                linewidth=1.1,
                alpha=0.85,
                label="Tần số cắt -3 dB",
            )

        info_lines: List[str] = [f"Loại lọc: {f_type}"]
        if f_peak is not None:
            info_lines.append(f"$f_{{\\mathrm{{peak}}}}$ = {f_peak:.2f} Hz")
        if bw is not None:
            info_lines.append(f"BW (-3 dB) = {bw:.2f} Hz")
        if q_val is not None:
            info_lines.append(f"Phẩm chất $Q$ = {q_val:.3f}")

        ax_mag.text(
            0.02,
            0.06,
            "\n".join(info_lines),
            transform=ax_mag.transAxes,
            fontsize=8.8,
            verticalalignment="bottom",
            bbox={"boxstyle": "round,pad=0.4", "facecolor": "#f8f9fa", "edgecolor": "#adb5bd", "alpha": 0.92},
        )

    ax_mag.legend(loc="upper right", fontsize=8.8, framealpha=0.92)

    # Khung 2: Góc pha mở gói (độ)
    ax_phase.semilogx(
        freqs,
        phases,
        color="#c0392b",
        linewidth=1.8,
        label=r"$\angle H(j\omega)$ mở gói (deg)",
    )
    ax_phase.set_ylabel("Góc pha (độ)", fontsize=10.5, fontweight="bold")
    ax_phase.grid(True, which="both", linestyle="--", linewidth=0.6, alpha=0.55)
    ax_phase.legend(loc="upper right", fontsize=8.8, framealpha=0.92)

    # Khung 3 (tùy chọn): Số điều kiện log10 κ(M(jω))
    if show_condition_number:
        ax_cond = axes[2]
        conds = np.maximum(np.asarray(sweep.condition_numbers, dtype=np.float64), 1.0)
        log_conds = np.log10(conds)
        ax_cond.semilogx(
            freqs,
            log_conds,
            color="#6c3483",
            linewidth=1.7,
            label=r"$\log_{10}\kappa(M(j\omega))$",
        )
        ax_cond.set_ylabel(r"$\log_{10}\kappa(M)$", fontsize=10.5, fontweight="bold")
        ax_cond.set_xlabel("Tần số f (Hz)", fontsize=10.5, fontweight="bold")
        ax_cond.grid(True, which="both", linestyle="--", linewidth=0.6, alpha=0.55)
        ax_cond.legend(loc="upper right", fontsize=8.8, framealpha=0.92)
    else:
        ax_phase.set_xlabel("Tần số f (Hz)", fontsize=10.5, fontweight="bold")

    chart_title = (
        title
        if title
        else f"Biểu đồ Đáp ứng Tần số Bode ({sweep.input_node} → {sweep.output_node})"
    )
    fig.suptitle(chart_title, fontsize=12.5, fontweight="bold", y=0.98)

    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.close(fig)

    return fig


__all__ = ["plot_bode"]
