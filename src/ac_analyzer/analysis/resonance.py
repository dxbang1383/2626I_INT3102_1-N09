r"""[TV4] Phân tích Cộng hưởng, Dải thông $-3\text{ dB}$, Hệ số Phẩm chất $Q$ và Cảnh báo Quá áp.

Cung cấp bộ công cụ chẩn đoán đặc tính chọn lọc tần số và ứng suất điện áp linh kiện:
- Phân loại tự động mạch lọc (``lowpass``, ``highpass``, ``bandpass``, ``bandstop``, ``allpass_or_flat``).
- Nội suy tuyến tính tần số cắt dưới $f_L$ và tần số cắt trên $f_H$ tại ngưỡng $G_{\max} - 3\text{ dB}$,
  tính dải thông $\text{BW} = f_H - f_L$ và hệ số phẩm chất $Q = f_0 / \text{BW}$.
- Đánh giá rủi ro đánh thủng cách điện do quá áp cộng hưởng ($|\dot{V}_L|, |\dot{V}_C| \approx Q |\dot{V}_{\text{in}}|$).
"""

from typing import Any, Dict, List, Optional

import numpy as np

from ac_analyzer.analysis.power import recover_branch_current
from ac_analyzer.models import CircuitGraph, SweepResult
from ac_analyzer.mna import build_mna, freq_to_omega
from ac_analyzer.solver import solve_mna


def classify_filter_response(sweep: SweepResult, edge_drop_db: float = 3.0) -> str:
    """Phân loại tự động dạng đáp ứng biên độ của mạch lọc từ kết quả ``SweepResult``.

    Args:
        sweep: Kết quả quét tần số ``SweepResult``.
        edge_drop_db: Độ suy giảm ngưỡng (dB) để nhận diện dải chắn so với dải thông (mặc định ``3.0``).

    Returns:
        Một trong 5 nhãn chuẩn: ``"lowpass"``, ``"highpass"``, ``"bandpass"``, ``"bandstop"``,
        hoặc ``"allpass_or_flat"``.
    """
    if edge_drop_db <= 0.0:
        raise ValueError(f"Ngưỡng edge_drop_db phải > 0, nhận: {edge_drop_db}.")

    gains = np.asarray(sweep.gain_db, dtype=np.float64)
    if gains.size < 2 or not np.all(np.isfinite(gains)):
        raise ValueError("Mảng gain_db trong SweepResult phải hữu hạn và có ít nhất 2 điểm.")

    g_low = float(gains[0])
    g_high = float(gains[-1])
    g_max = float(np.max(gains))
    g_min = float(np.min(gains))
    idx_min = int(np.argmin(gains))

    if (g_max - g_min) < edge_drop_db:
        return "allpass_or_flat"

    # Hõm triệt dải (notch / bandstop): cả hai biên đều cao hơn đáy hõm ít nhất edge_drop_db
    if (
        0 < idx_min < (gains.size - 1)
        and (g_low - g_min) >= edge_drop_db
        and (g_high - g_min) >= edge_drop_db
        and (g_max - min(g_low, g_high)) < edge_drop_db
    ):
        return "bandstop"

    # Đỉnh cộng hưởng thông dải: cả biên thấp lẫn biên cao đều suy giảm >= edge_drop_db so với đỉnh
    if (g_max - g_low) >= edge_drop_db and (g_max - g_high) >= edge_drop_db:
        return "bandpass"

    if (g_max - g_high) >= edge_drop_db:
        return "lowpass"

    if (g_max - g_low) >= edge_drop_db:
        return "highpass"

    return "lowpass" if g_low >= g_high else "highpass"


def _interpolate_crossing_freq(
    f1: float,
    g1: float,
    f2: float,
    g2: float,
    target_db: float,
) -> float:
    """Nội suy tuyến tính tần số tại mức độ lợi ``target_db`` nằm giữa hai điểm kề nhau."""
    if abs(g2 - g1) < 1e-15:
        return float(0.5 * (f1 + f2))
    ratio = (target_db - g1) / (g2 - g1)
    return float(f1 + ratio * (f2 - f1))


def extract_resonance_metrics(sweep: SweepResult) -> Dict[str, Any]:
    r"""Trích xuất tần số đỉnh $f_0$, điểm cắt $-3\text{ dB}$, dải thông $\text{BW}$, hệ số $Q$ và đỉnh $\kappa(M)$.

    Args:
        sweep: Kết quả quét tần số ``SweepResult``.

    Returns:
        Từ điển chứa ``filter_type``, ``f_peak_hz``, ``omega_peak_rad_s``, ``peak_gain_db``,
        ``peak_gain_linear``, ``f_low_3db_hz``, ``f_high_3db_hz``, ``bandwidth_hz``, ``q_factor``,
        ``max_condition_number`` và ``f_max_condition_hz``.
    """
    freqs = np.asarray(sweep.frequencies_hz, dtype=np.float64)
    gains = np.asarray(sweep.gain_db, dtype=np.float64)
    h_vals = np.asarray(sweep.transfer_function, dtype=np.complex128)
    conds = np.asarray(sweep.condition_numbers, dtype=np.float64)

    filter_type = classify_filter_response(sweep)

    idx_max = int(np.argmax(gains))
    f_peak_hz = float(freqs[idx_max])
    omega_peak_rad_s = float(2.0 * np.pi * f_peak_hz)
    peak_gain_db = float(gains[idx_max])
    peak_gain_linear = float(abs(h_vals[idx_max]))

    cutoff_level_db = peak_gain_db - 3.0

    # Dò ngược về phía tần số thấp từ idx_max để tìm điểm cắt dưới f_L (-3 dB)
    f_low_3db_hz: Optional[float] = None
    for i in range(idx_max - 1, -1, -1):
        if gains[i] <= cutoff_level_db:
            f_low_3db_hz = _interpolate_crossing_freq(
                float(freqs[i]),
                float(gains[i]),
                float(freqs[i + 1]),
                float(gains[i + 1]),
                cutoff_level_db,
            )
            break

    # Dò xuôi về phía tần số cao từ idx_max để tìm điểm cắt trên f_H (-3 dB)
    f_high_3db_hz: Optional[float] = None
    for i in range(idx_max + 1, gains.size):
        if gains[i] <= cutoff_level_db:
            f_high_3db_hz = _interpolate_crossing_freq(
                float(freqs[i - 1]),
                float(gains[i - 1]),
                float(freqs[i]),
                float(gains[i]),
                cutoff_level_db,
            )
            break

    bandwidth_hz: Optional[float]
    q_factor: Optional[float]
    if f_low_3db_hz is not None and f_high_3db_hz is not None:
        bandwidth_hz = float(f_high_3db_hz - f_low_3db_hz)
        q_factor = float(f_peak_hz / bandwidth_hz) if bandwidth_hz > 0.0 else None
    elif f_low_3db_hz is None and f_high_3db_hz is not None:
        bandwidth_hz = float(f_high_3db_hz)
        q_factor = None
    else:
        bandwidth_hz = None
        q_factor = None

    idx_cond = int(np.argmax(conds))
    max_cond = float(conds[idx_cond])
    f_max_cond_hz = float(freqs[idx_cond])

    return {
        "filter_type": filter_type,
        "f_peak_hz": f_peak_hz,
        "omega_peak_rad_s": omega_peak_rad_s,
        "peak_gain_db": peak_gain_db,
        "peak_gain_linear": peak_gain_linear,
        "f_low_3db_hz": f_low_3db_hz,
        "f_high_3db_hz": f_high_3db_hz,
        "bandwidth_hz": bandwidth_hz,
        "q_factor": q_factor,
        "max_condition_number": max_cond,
        "f_max_condition_hz": f_max_cond_hz,
    }


def analyze_resonance_stress(
    circuit: CircuitGraph,
    frequency_hz: float,
    reference_source_id: Optional[str] = None,
    overvoltage_ratio_threshold: float = 1.5,
    solver_mode: str = "sparse",
) -> Dict[str, Any]:
    r"""Phân tích ứng suất điện áp / dòng điện trên các phần tử thụ động tại tần số cộng hưởng.

    Trong cộng hưởng nối tiếp $RLC$ có hệ số phẩm chất $Q > 1.5$, điện áp rơi trên cuộn cảm và tụ điện
    vượt xa điện áp nguồn cấp ($|\dot{V}_L| \approx |\dot{V}_C| \approx Q |\dot{V}_{\text{in}}|$), tiềm ẩn
    nguy cơ đánh thủng điện môi tụ điện hoặc cách điện cuộn dây.

    Args:
        circuit: Đồ thị mạng điện ``CircuitGraph``.
        frequency_hz: Tần số cần kiểm tra ứng suất (Hz, thường là $f_0$).
        reference_source_id: Mã nguồn tham chiếu để chuẩn hóa tỷ số quá áp (mặc định lấy ``VAC`` đầu tiên).
        overvoltage_ratio_threshold: Ngưỡng cảnh báo quá áp $|\dot{V}_k| / V_{\text{ref}}$ (mặc định ``1.5``).
        solver_mode: Chế độ giải MNA (``"sparse"`` hoặc ``"custom_lu"``).

    Returns:
        Từ điển chứa ``frequency_hz``, ``reference_voltage_v``, ``component_stresses``,
        ``max_voltage_ratio``, ``overvoltage_warnings`` và ``has_overvoltage_risk``.
    """
    if overvoltage_ratio_threshold <= 0.0:
        raise ValueError(
            f"Ngưỡng overvoltage_ratio_threshold phải > 0, nhận: {overvoltage_ratio_threshold}."
        )

    omega = freq_to_omega(frequency_hz)
    use_sparse = solver_mode.strip().lower() == "sparse"
    mna = build_mna(circuit, omega=omega, sparse=use_sparse)
    sol = solve_mna(mna, circuit, method=solver_mode)

    if reference_source_id is not None:
        ref_comp = next((c for c in circuit.components if c.id == reference_source_id), None)
        if ref_comp is None:
            raise ValueError(
                f"Không tìm thấy nguồn tham chiếu '{reference_source_id}' trong danh sách linh kiện."
            )
    else:
        ref_comp = next((c for c in circuit.components if c.type == "VAC"), None)

    if ref_comp is not None:
        v_ref = float(
            abs(sol.node_voltages[ref_comp.n_pos] - sol.node_voltages[ref_comp.n_neg])
        )
        if v_ref <= 1e-15 and ref_comp.type == "VAC":
            v_ref = float(abs(ref_comp.phasor))
    else:
        v_ref = max((float(abs(v)) for v in sol.node_voltages.values()), default=0.0)

    if v_ref <= 1e-15:
        raise ValueError(
            "Điện áp nguồn tham chiếu bằng 0 nên không thể đánh giá tỷ số quá áp cộng hưởng."
        )

    component_stresses: Dict[str, Dict[str, float]] = {}
    overvoltage_warnings: List[Dict[str, Any]] = []
    max_ratio: float = 0.0

    for comp in circuit.components:
        if comp.type not in {"R", "L", "C"}:
            continue

        v_comp = sol.node_voltages[comp.n_pos] - sol.node_voltages[comp.n_neg]
        i_comp = recover_branch_current(comp, circuit, sol)

        v_rms = float(abs(v_comp))
        i_rms = float(abs(i_comp))
        v_ratio = float(v_rms / v_ref)
        max_ratio = max(max_ratio, v_ratio)

        stress_entry = {
            "voltage_rms": v_rms,
            "current_rms": i_rms,
            "voltage_ratio": v_ratio,
        }
        component_stresses[comp.id] = stress_entry

        if v_ratio >= overvoltage_ratio_threshold:
            overvoltage_warnings.append(
                {
                    "component_id": comp.id,
                    "component_type": comp.type,
                    "voltage_rms": v_rms,
                    "current_rms": i_rms,
                    "voltage_ratio": v_ratio,
                    "message": (
                        f"Cảnh báo quá áp trên '{comp.id}' ({comp.type}): "
                        f"|V| = {v_rms:.3f} V ({v_ratio:.3f}x V_ref = {v_ref:.3f} V)."
                    ),
                }
            )

    return {
        "frequency_hz": float(frequency_hz),
        "reference_voltage_v": v_ref,
        "component_stresses": component_stresses,
        "max_voltage_ratio": max_ratio,
        "overvoltage_warnings": overvoltage_warnings,
        "has_overvoltage_risk": len(overvoltage_warnings) > 0,
    }


__all__ = [
    "classify_filter_response",
    "extract_resonance_metrics",
    "analyze_resonance_stress",
]
