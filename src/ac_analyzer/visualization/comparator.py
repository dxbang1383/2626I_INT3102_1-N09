r"""[TV5] Bộ Xuất SPICE Netlist (``.cir``) và Đối chứng Độc lập với Phần mềm Chuẩn Công nghiệp LTspice.

Hỗ trợ trọn vẹn chu trình kiểm định chéo (Cross-Verification):
1. Chuyển đổi ``CircuitGraph`` + ``SweepConfig`` sang tệp SPICE netlist chuẩn ``.cir``.
2. Đọc linh hoạt 3 định dạng xuất AC của LTspice (Polar dB/deg ``.txt``, Cartesian ``.txt``, và ``.csv``).
3. Nội suy căn chỉnh lưới tần số, định lượng sai số tương đối biên độ (%) & khoảng cách góc ngắn nhất (°).
4. Vẽ biểu đồ chồng khít nghiệm + sai số và kết xuất bảng LaTeX phục vụ báo cáo khoa học.
"""

import csv
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Union

import matplotlib

matplotlib.use("Agg")
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import numpy as np

from ac_analyzer.models import CircuitGraph, Component, SweepConfig

_FLOAT_RE = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_LTSPICE_POLAR_LINE_RE = re.compile(
    rf"^\s*({_FLOAT_RE})\s+\(\s*({_FLOAT_RE})\s*(?:dB|db|DB)?\s*,\s*({_FLOAT_RE})\s*(?:\u00b0|deg|DEG)?\s*\)\s*$"
)
_LTSPICE_CARTESIAN_LINE_RE = re.compile(
    rf"^\s*({_FLOAT_RE})\s+({_FLOAT_RE})\s*,\s*({_FLOAT_RE})\s*$"
)

_SPICE_PREFIX_BY_TYPE: Dict[str, str] = {
    "R": "R",
    "L": "L",
    "C": "C",
    "VAC": "V",
    "IAC": "I",
    "VCVS": "E",
    "VCCS": "G",
    "CCCS": "F",
    "CCVS": "H",
    "M": "K",
}


def _configure_scientific_rc() -> None:
    matplotlib.rcParams["font.family"] = "sans-serif"
    matplotlib.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Liberation Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False


def _spice_node(node_name: str, reference_node: str) -> str:
    """Ánh xạ nút gốc tham chiếu thành nút ``0`` chuẩn SPICE."""
    return "0" if node_name == reference_node else node_name


def _spice_card_name(comp_id: str, comp_type: str) -> str:
    """Đảm bảo mã định danh dòng lệnh SPICE bắt đầu bằng ký tự loại linh kiện chuẩn."""
    prefix = _SPICE_PREFIX_BY_TYPE[comp_type]
    if comp_id.upper().startswith(prefix):
        return comp_id
    return f"{prefix}_{comp_id}"


def export_to_spice_netlist(
    circuit: CircuitGraph,
    filepath: Union[str, Path],
    sweep_cfg: Optional[SweepConfig] = None,
) -> str:
    """Xuất đồ thị mạch ``CircuitGraph`` sang tệp SPICE netlist chuẩn ``.cir`` (tương thích LTspice).

    Args:
        circuit: Đồ thị mạng điện ``CircuitGraph``.
        filepath: Đường dẫn lưu tệp ``.cir`` (mã hóa UTF-8).
        sweep_cfg: Cấu hình quét tần số ``SweepConfig`` (nếu có sẽ sinh chỉ thị ``.ac dec`` hoặc ``.ac lin``).

    Returns:
        Chuỗi nội dung toàn bộ tệp SPICE netlist đã xuất.
    """
    ref = circuit.reference_node
    comp_map: Dict[str, Component] = {c.id: c for c in circuit.components}
    spice_name_map: Dict[str, str] = {
        c.id: _spice_card_name(c.id, c.type) for c in circuit.components
    }

    lines: List[str] = [f"* SPICE Netlist exported by ac_analyzer: {circuit.name}"]

    for comp in circuit.components:
        card = spice_name_map[comp.id]
        if comp.type in {"R", "L", "C"}:
            n1 = _spice_node(comp.n_pos, ref)
            n2 = _spice_node(comp.n_neg, ref)
            lines.append(f"{card} {n1} {n2} {comp.value:.12g}")

        elif comp.type in {"VAC", "IAC"}:
            n1 = _spice_node(comp.n_pos, ref)
            n2 = _spice_node(comp.n_neg, ref)
            lines.append(f"{card} {n1} {n2} AC {comp.magnitude:.12g} {comp.phase_deg:.12g}")

        elif comp.type in {"VCVS", "VCCS"}:
            if not comp.ctrl_pos or not comp.ctrl_neg:
                raise ValueError(f"Nguồn '{comp.id}' ({comp.type}) thiếu nút điều khiển khi xuất SPICE.")
            n1 = _spice_node(comp.n_pos, ref)
            n2 = _spice_node(comp.n_neg, ref)
            nc1 = _spice_node(comp.ctrl_pos, ref)
            nc2 = _spice_node(comp.ctrl_neg, ref)
            lines.append(f"{card} {n1} {n2} {nc1} {nc2} {comp.value:.12g}")

        elif comp.type in {"CCCS", "CCVS"}:
            if not comp.ctrl_branch or comp.ctrl_branch not in spice_name_map:
                raise ValueError(
                    f"Nguồn '{comp.id}' ({comp.type}) có ctrl_branch không hợp lệ khi xuất SPICE."
                )
            n1 = _spice_node(comp.n_pos, ref)
            n2 = _spice_node(comp.n_neg, ref)
            ctrl_card = spice_name_map[comp.ctrl_branch]
            lines.append(f"{card} {n1} {n2} {ctrl_card} {comp.value:.12g}")

        elif comp.type == "M":
            if (
                not comp.ctrl_branch
                or not comp.coupled_branch
                or comp.ctrl_branch not in comp_map
                or comp.coupled_branch not in comp_map
            ):
                raise ValueError(f"Phần tử hỗ cảm '{comp.id}' thiếu cặp cuộn cảm hợp lệ khi xuất SPICE.")
            l1 = comp_map[comp.ctrl_branch]
            l2 = comp_map[comp.coupled_branch]
            k_factor = comp.value / math.sqrt(l1.value * l2.value)
            lines.append(
                f"{card} {spice_name_map[l1.id]} {spice_name_map[l2.id]} {k_factor:.12g}"
            )

        else:
            raise ValueError(f"Không hỗ trợ xuất SPICE cho phần tử loại '{comp.type}'.")

    if sweep_cfg is not None:
        if sweep_cfg.scale.strip().lower() == "log":
            decades = math.log10(sweep_cfg.f_stop_hz / sweep_cfg.f_start_hz)
            pts_per_decade = max(1, int(round((sweep_cfg.points - 1) / max(decades, 1e-9))))
            lines.append(
                f".ac dec {pts_per_decade} {sweep_cfg.f_start_hz:.12g} {sweep_cfg.f_stop_hz:.12g}"
            )
        else:
            lines.append(
                f".ac lin {sweep_cfg.points} {sweep_cfg.f_start_hz:.12g} {sweep_cfg.f_stop_hz:.12g}"
            )
    else:
        lines.append(f".ac lin 1 {circuit.frequency_hz:.12g} {circuit.frequency_hz:.12g}")

    lines.append(".end")
    content = "\n".join(lines) + "\n"

    out_path = Path(filepath)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(content, encoding="utf-8")
    return content


def _read_text_flexible_encoding(path: Path) -> str:
    """Đọc tệp văn bản LTspice an toàn với cả UTF-8 và CP1252/Latin-1 (ký hiệu độ ° của Windows)."""
    raw_bytes = path.read_bytes()
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return raw_bytes.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("latin-1", errors="replace")


def parse_ltspice_ac_export(filepath: Union[str, Path]) -> Dict[str, Any]:
    r"""Đọc dữ liệu tham chiếu AC từ tệp xuất LTspice (Polar ``.txt``, Cartesian ``.txt`` hoặc ``.csv``).

    Hỗ trợ tự động nhận diện 3 định dạng:
    1. **LTspice Polar ``.txt``:** ``5.000000e+01\t(-2.061634e+00dB,-2.970570e+01°)``
    2. **LTspice Cartesian ``.txt``:** ``5.000000e+01\t1.507083e+02,-8.598245e+01``
    3. **CSV chuẩn (``.csv``):** header ``freq_hz,real,imag``, ``freq_hz,mag,phase_deg`` hoặc ``freq_hz,gain_db,phase_deg``.

    Args:
        filepath: Đường dẫn tới tệp dữ liệu tham chiếu.

    Returns:
        Từ điển ``{"frequencies_hz": np.ndarray, "values_complex": np.ndarray,
        "signal_name": str, "format_detected": str}``.
    """
    path = Path(filepath)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp dữ liệu tham chiếu LTspice: {path}")

    text = _read_text_flexible_encoding(path)
    non_empty_lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip() and not line.lstrip().startswith(("#", "*"))
    ]
    if not non_empty_lines:
        raise ValueError(f"Tệp tham chiếu '{path}' rỗng.")

    header_first = non_empty_lines[0]

    # Kiểm tra định dạng CSV chuẩn có dấu phẩy ở dòng tiêu đề
    if path.suffix.lower() == ".csv" or (
        "," in header_first and "freq" in header_first.lower() and "\t" not in header_first
    ):
        return _parse_csv_reference(non_empty_lines, path)

    # Định dạng văn bản xuất từ LTspice (.txt)
    signal_name = "unknown_signal"
    start_idx = 0
    header_tokens = header_first.split()
    if header_tokens and header_tokens[0].lower().startswith("freq"):
        signal_name = header_tokens[1] if len(header_tokens) > 1 else "V_out"
        start_idx = 1

    freqs: List[float] = []
    vals: List[complex] = []
    detected_format: Optional[str] = None

    for line_no, line in enumerate(non_empty_lines[start_idx:], start=start_idx + 1):
        m_polar = _LTSPICE_POLAR_LINE_RE.match(line)
        if m_polar:
            if detected_format not in (None, "ltspice_polar"):
                raise ValueError(f"Định dạng dòng không đồng nhất tại dòng {line_no} trong '{path}'.")
            detected_format = "ltspice_polar"
            f_hz = float(m_polar.group(1))
            db_val = float(m_polar.group(2))
            deg_val = float(m_polar.group(3))
            mag = 10.0 ** (db_val / 20.0)
            c_val = complex(mag * np.exp(1j * np.deg2rad(deg_val)))
            freqs.append(f_hz)
            vals.append(c_val)
            continue

        m_cart = _LTSPICE_CARTESIAN_LINE_RE.match(line)
        if m_cart:
            if detected_format not in (None, "ltspice_cartesian"):
                raise ValueError(f"Định dạng dòng không đồng nhất tại dòng {line_no} trong '{path}'.")
            detected_format = "ltspice_cartesian"
            f_hz = float(m_cart.group(1))
            re_val = float(m_cart.group(2))
            im_val = float(m_cart.group(3))
            freqs.append(f_hz)
            vals.append(complex(re_val, im_val))
            continue

        raise ValueError(
            f"Không thể phân tích cú pháp dữ liệu LTspice tại dòng {line_no} của '{path}': {line!r}"
        )

    if not freqs or detected_format is None:
        raise ValueError(f"Tệp tham chiếu LTspice '{path}' không chứa dòng dữ liệu số nào.")

    return {
        "frequencies_hz": np.asarray(freqs, dtype=np.float64),
        "values_complex": np.asarray(vals, dtype=np.complex128),
        "signal_name": signal_name,
        "format_detected": detected_format,
    }


def _parse_csv_reference(lines: List[str], path: Path) -> Dict[str, Any]:
    """Đọc tệp tham chiếu CSV với 3 biến thể cột (real/imag, mag/phase_deg, gain_db/phase_deg)."""
    reader = csv.DictReader(lines)
    if reader.fieldnames is None:
        raise ValueError(f"Tệp CSV '{path}' thiếu dòng tiêu đề cột.")

    norm_fields = {name.strip().lower(): name for name in reader.fieldnames}
    if "freq_hz" not in norm_fields:
        raise ValueError(f"Tệp CSV '{path}' bắt buộc có cột 'freq_hz', nhận: {reader.fieldnames}.")

    f_col = norm_fields["freq_hz"]
    if "real" in norm_fields and "imag" in norm_fields:
        mode = "csv_cartesian"
        c1, c2 = norm_fields["real"], norm_fields["imag"]
    elif "mag" in norm_fields and "phase_deg" in norm_fields:
        mode = "csv_polar_linear"
        c1, c2 = norm_fields["mag"], norm_fields["phase_deg"]
    elif "gain_db" in norm_fields and "phase_deg" in norm_fields:
        mode = "csv_polar_db"
        c1, c2 = norm_fields["gain_db"], norm_fields["phase_deg"]
    else:
        raise ValueError(
            f"Tệp CSV '{path}' phải có cặp cột (real, imag), (mag, phase_deg) hoặc (gain_db, phase_deg)."
        )

    freqs: List[float] = []
    vals: List[complex] = []
    for row in reader:
        f_hz = float(row[f_col])
        v1 = float(row[c1])
        v2 = float(row[c2])
        if mode == "csv_cartesian":
            c_val = complex(v1, v2)
        elif mode == "csv_polar_linear":
            c_val = complex(v1 * np.exp(1j * np.deg2rad(v2)))
        else:
            mag = 10.0 ** (v1 / 20.0)
            c_val = complex(mag * np.exp(1j * np.deg2rad(v2)))
        freqs.append(f_hz)
        vals.append(c_val)

    if not freqs:
        raise ValueError(f"Tệp CSV '{path}' không có dòng dữ liệu nào.")

    return {
        "frequencies_hz": np.asarray(freqs, dtype=np.float64),
        "values_complex": np.asarray(vals, dtype=np.complex128),
        "signal_name": path.stem,
        "format_detected": mode,
    }


def compare_with_reference(
    sim_freqs_hz: np.ndarray,
    sim_complex: np.ndarray,
    ref_freqs_hz: np.ndarray,
    ref_complex: np.ndarray,
    tolerance_pct: float = 0.01,
) -> Dict[str, Any]:
    r"""Định lượng sai số biên độ và góc pha giữa nghiệm mô phỏng của Nhóm và dữ liệu tham chiếu LTspice.

    Args:
        sim_freqs_hz: Mảng tần số mô phỏng (Hz).
        sim_complex: Mảng số phức mô phỏng tương ứng.
        ref_freqs_hz: Mảng tần số tham chiếu (Hz).
        ref_complex: Mảng số phức tham chiếu tương ứng.
        tolerance_pct: Ngưỡng sai số tương đối biên độ tối đa (%) để đánh giá ``passed`` (mặc định ``0.01%``).

    Returns:
        Từ điển chứa ``passed``, ``max_rel_mag_error_pct``, ``mean_rel_mag_error_pct``, ``mag_rmse``,
        ``max_phase_error_deg``, ``phase_rmse_deg`` và các mảng chi tiết theo tần số.
    """
    f_sim = np.asarray(sim_freqs_hz, dtype=np.float64).ravel()
    x_sim = np.asarray(sim_complex, dtype=np.complex128).ravel()
    f_ref = np.asarray(ref_freqs_hz, dtype=np.float64).ravel()
    x_ref = np.asarray(ref_complex, dtype=np.complex128).ravel()

    if f_sim.size == 0 or f_ref.size == 0 or f_sim.size != x_sim.size or f_ref.size != x_ref.size:
        raise ValueError("Mảng tần số và mảng phức trong compare_with_reference không hợp lệ hoặc rỗng.")

    # Đảm bảo thứ tự tần số tăng dần
    if f_sim.size > 1 and np.any(np.diff(f_sim) < 0):
        order_sim = np.argsort(f_sim)
        f_sim, x_sim = f_sim[order_sim], x_sim[order_sim]
    if f_ref.size > 1 and np.any(np.diff(f_ref) < 0):
        order_ref = np.argsort(f_ref)
        f_ref, x_ref = f_ref[order_ref], x_ref[order_ref]

    same_grid = (f_sim.shape == f_ref.shape) and np.allclose(f_sim, f_ref, rtol=1e-12, atol=1e-12)
    if same_grid:
        eval_freqs = f_ref.copy()
        sim_aligned = x_sim.copy()
        ref_aligned = x_ref.copy()
    else:
        if f_sim.size == 1:
            raise ValueError("Lưới tần số khác nhau nhưng dữ liệu mô phỏng chỉ có 1 điểm tần số.")
        f_min = f_sim[0] * (1.0 - 1e-12)
        f_max = f_sim[-1] * (1.0 + 1e-12)
        overlap_mask = (f_ref >= f_min) & (f_ref <= f_max)
        if not np.any(overlap_mask):
            raise ValueError("Dải tần số mô phỏng và tham chiếu không có miền giao nhau.")

        eval_freqs = f_ref[overlap_mask]
        ref_aligned = x_ref[overlap_mask]

        if np.all(f_sim > 0.0) and np.all(eval_freqs > 0.0):
            x_axis_sim = np.log10(f_sim)
            x_axis_eval = np.log10(eval_freqs)
        else:
            x_axis_sim = f_sim
            x_axis_eval = eval_freqs

        re_interp = np.interp(x_axis_eval, x_axis_sim, x_sim.real)
        im_interp = np.interp(x_axis_eval, x_axis_sim, x_sim.imag)
        sim_aligned = re_interp + 1j * im_interp

    mag_sim = np.abs(sim_aligned)
    mag_ref = np.abs(ref_aligned)
    rel_mag_error_pct = (np.abs(mag_sim - mag_ref) / np.maximum(mag_ref, 1e-15)) * 100.0

    max_rel_mag_error_pct = float(np.max(rel_mag_error_pct))
    mean_rel_mag_error_pct = float(np.mean(rel_mag_error_pct))
    mag_rmse = float(np.sqrt(np.mean((mag_sim - mag_ref) ** 2)))

    phase_sim_deg = np.rad2deg(np.angle(sim_aligned))
    phase_ref_deg = np.rad2deg(np.angle(ref_aligned))
    raw_phase_diff = phase_sim_deg - phase_ref_deg

    # Khoảng cách góc ngắn nhất trên đường tròn (-180°, 180°]
    wrapped_diff = ((raw_phase_diff + 180.0) % 360.0) - 180.0
    wrapped_diff = np.where(wrapped_diff == -180.0, 180.0, wrapped_diff)
    tiny_signal = (mag_ref < 1e-15) & (mag_sim < 1e-15)
    phase_error_deg = np.where(tiny_signal, 0.0, wrapped_diff)

    max_phase_error_deg = float(np.max(np.abs(phase_error_deg)))
    phase_rmse_deg = float(np.sqrt(np.mean(phase_error_deg**2)))

    passed = bool((max_rel_mag_error_pct < tolerance_pct) and (max_phase_error_deg < 0.05))

    return {
        "passed": passed,
        "tolerance_pct": float(tolerance_pct),
        "num_points_compared": int(eval_freqs.size),
        "max_rel_mag_error_pct": max_rel_mag_error_pct,
        "mean_rel_mag_error_pct": mean_rel_mag_error_pct,
        "mag_rmse": mag_rmse,
        "max_phase_error_deg": max_phase_error_deg,
        "phase_rmse_deg": phase_rmse_deg,
        "frequencies_hz": eval_freqs,
        "sim_complex": sim_aligned,
        "ref_complex": ref_aligned,
        "rel_mag_error_pct": rel_mag_error_pct,
        "phase_error_deg": phase_error_deg,
    }


def plot_comparison_error(
    comp_result: Dict[str, Any],
    save_path: Optional[Union[str, Path]] = None,
    title: Optional[str] = None,
    dpi: int = 300,
) -> Figure:
    """Vẽ biểu đồ 2 tầng đối chiếu chồng khít nghiệm Bộ giải Nhóm vs LTspice và sai số tương đối (%)."""
    _configure_scientific_rc()

    freqs = np.asarray(comp_result["frequencies_hz"], dtype=np.float64)
    sim_mag = np.abs(np.asarray(comp_result["sim_complex"], dtype=np.complex128))
    ref_mag = np.abs(np.asarray(comp_result["ref_complex"], dtype=np.complex128))
    rel_err = np.asarray(comp_result["rel_mag_error_pct"], dtype=np.float64)

    fig, (ax_top, ax_bot) = plt.subplots(
        2,
        1,
        figsize=(9.4, 6.2),
        sharex=True,
        gridspec_kw={"height_ratios": [1.3, 0.9], "hspace": 0.14},
    )

    use_log_x = freqs.size > 1 and np.all(freqs > 0.0) and (freqs[-1] / freqs[0] >= 10.0)
    stride = max(1, freqs.size // 35)

    if use_log_x:
        ax_top.semilogx(freqs, sim_mag, color="#1f5aa6", linewidth=2.0, label="Bộ giải Complex MNA (Nhóm)")
        ax_top.semilogx(
            freqs[::stride],
            ref_mag[::stride],
            linestyle="None",
            marker="o",
            markersize=4.8,
            markerfacecolor="none",
            markeredgecolor="#d62728",
            markeredgewidth=1.3,
            label="Tham chiếu LTspice",
        )
        ax_bot.semilogx(freqs, rel_err, color="#27ae60", linewidth=1.7, label="Sai số biên độ tương đối (%)")
    else:
        ax_top.plot(freqs, sim_mag, color="#1f5aa6", linewidth=2.0, label="Bộ giải Complex MNA (Nhóm)")
        ax_top.plot(
            freqs[::stride],
            ref_mag[::stride],
            linestyle="None",
            marker="o",
            markersize=5.2,
            markerfacecolor="none",
            markeredgecolor="#d62728",
            markeredgewidth=1.3,
            label="Tham chiếu LTspice",
        )
        ax_bot.plot(freqs, rel_err, color="#27ae60", linewidth=1.7, label="Sai số biên độ tương đối (%)")

    ax_top.set_ylabel("Biên độ |X(jω)|", fontsize=10.5, fontweight="bold")
    ax_top.grid(True, which="both", linestyle="--", linewidth=0.6, alpha=0.55)
    ax_top.legend(loc="best", fontsize=8.8, framealpha=0.92)

    ax_bot.set_ylabel("Sai số (%)", fontsize=10.5, fontweight="bold")
    ax_bot.set_xlabel("Tần số f (Hz)", fontsize=10.5, fontweight="bold")
    ax_bot.grid(True, which="both", linestyle="--", linewidth=0.6, alpha=0.55)
    ax_bot.legend(loc="best", fontsize=8.8, framealpha=0.92)

    chart_title = (
        title
        if title
        else (
            f"Đối chứng Kết quả với LTspice "
            f"(Max Err = {comp_result['max_rel_mag_error_pct']:.4e}%, "
            f"Max Δφ = {comp_result['max_phase_error_deg']:.4e}\u00b0)"
        )
    )
    fig.suptitle(chart_title, fontsize=12.0, fontweight="bold", y=0.98)

    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.close(fig)

    return fig


def format_comparison_latex_table(results_by_benchmark: Dict[str, Dict[str, Any]]) -> str:
    """Sinh mã nguồn bảng LaTeX tổng hợp kết quả kiểm định chéo LTspice cho nhiều mạch chuẩn."""
    lines: List[str] = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Kết quả kiểm định chéo giữa Bộ giải Complex MNA và LTspice}",
        r"\label{tab:ltspice_verification}",
        r"\begin{tabular}{lcccc}",
        r"\hline",
        r"Mạch kiểm thử & Sai số biên độ cực đại (\%) & RMSE biên độ & Sai số pha cực đại ($^\circ$) & Đánh giá \\",
        r"\hline",
    ]

    for bench_name, res in results_by_benchmark.items():
        safe_name = bench_name.replace("_", r"\_")
        max_mag = float(res["max_rel_mag_error_pct"])
        rmse_mag = float(res["mag_rmse"])
        max_deg = float(res["max_phase_error_deg"])
        verdict = "Đạt" if res.get("passed", False) else "Không đạt"
        lines.append(
            f"{safe_name} & {max_mag:.3e} & {rmse_mag:.3e} & {max_deg:.3e} & {verdict} \\\\"
        )

    lines.extend(
        [
            r"\hline",
            r"\end{tabular}",
            r"\end{table}",
        ]
    )
    return "\n".join(lines)


__all__ = [
    "export_to_spice_netlist",
    "parse_ltspice_ac_export",
    "compare_with_reference",
    "plot_comparison_error",
    "format_comparison_latex_table",
]
