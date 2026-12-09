r"""[TV4] Quét Đáp ứng Tần số (AC Frequency Sweep) và Trích xuất Hàm Truyền đạt $H(j\omega)$.

Thực hiện giải lặp hệ phương trình Complex MNA $M(j\omega_i)\mathbf{x}_i = \mathbf{b}(j\omega_i)$
trên lưới tần số tuyến tính hoặc logarit:

.. math::
    H(j\omega) = \frac{\dot{V}_{\text{out}}(j\omega)}{\dot{V}_{\text{in}}(j\omega)}, \qquad
    G_{\text{dB}}(\omega) = 20 \log_{10} \max(|H(j\omega)|, 10^{-15}), \qquad
    \varphi(\omega) = \operatorname{unwrap}(\arg H(j\omega))
"""

import math
from typing import List, Tuple, Union

import numpy as np

from ac_analyzer.models import (
     VALID_SWEEP_SCALES,
    CircuitGraph,
    SolutionState,
    SweepConfig,
    SweepResult,
)
from ac_analyzer.mna import build_mna
from ac_analyzer.solver import solve_mna

MIN_GAIN_MAGNITUDE: float = 1e-15


def generate_frequency_grid(sweep_cfg: SweepConfig) -> np.ndarray:
    r"""Sinh mảng tần số quét $f_1, f_2, \dots, f_K$ (Hz) theo thang ``"log"`` hoặc ``"linear"``.

    Args:
        sweep_cfg: Cấu hình quét ``SweepConfig``.

    Returns:
        Mảng 1 chiều ``np.ndarray`` kiểu ``np.float64`` kích thước ``(points,)``.

    Raises:
        ValueError: Nếu ``f_start_hz <= 0``, ``f_stop_hz <= f_start_hz``, ``points < 2`` hoặc
            ``scale`` không nằm trong ``{"log", "linear"}``.
    """
    f_start = float(sweep_cfg.f_start_hz)
    f_stop = float(sweep_cfg.f_stop_hz)
    points = sweep_cfg.points
    scale = str(sweep_cfg.scale).strip().lower()

    if not math.isfinite(f_start) or not math.isfinite(f_stop) or f_start <= 0.0:
        raise ValueError(
            f"Tần số bắt đầu f_start_hz phải hữu hạn và > 0 Hz, nhận: {sweep_cfg.f_start_hz!r}."
        )
    if f_stop <= f_start:
        raise ValueError(
            f"f_stop_hz ({f_stop}) bắt buộc lớn hơn nghiêm ngặt f_start_hz ({f_start})."
        )
    if isinstance(points, bool) or not isinstance(points, int) or points < 2:
        raise ValueError(f"Số điểm quét 'points' phải là số nguyên >= 2, nhận: {points!r}.")
    if scale not in VALID_SWEEP_SCALES:
        raise ValueError(
            f"Thang quét 'scale' không hợp lệ ('{sweep_cfg.scale}'). "
            f"Chỉ hỗ trợ: {sorted(VALID_SWEEP_SCALES)}."
        )

    if scale == "log":
        return np.logspace(np.log10(f_start), np.log10(f_stop), num=points, dtype=np.float64)
    return np.linspace(f_start, f_stop, num=points, dtype=np.float64)


def run_ac_sweep(
    circuit: CircuitGraph,
    sweep_cfg: SweepConfig,
    solver_mode: str = "sparse",
    use_scaling: bool = False,
    store_solutions: bool = False,
) -> Union[SweepResult, Tuple[SweepResult, List[SolutionState]]]:
    r"""Thực thi quét tần số AC Sweep và trích xuất đáp ứng biên độ, pha mở trải và $\kappa(M(j\omega))$.

    Args:
        circuit: Đồ thị mạng điện ``CircuitGraph``.
        sweep_cfg: Cấu hình dải tần và cặp nút ``input_node`` / ``output_node``.
        solver_mode: Phương pháp giải hệ tuyến tính (``"sparse"`` hoặc ``"custom_lu"``).
        use_scaling: Bật/tắt cân bằng tỷ lệ lặp Ruiz tại mỗi điểm tần số.
        store_solutions: Nếu ``True``, trả về kèm danh sách ``List[SolutionState]`` tại mọi tần số.

    Returns:
        ``SweepResult`` (nếu ``store_solutions=False``) hoặc ``(SweepResult, List[SolutionState])``
        (nếu ``store_solutions=True``).

    Raises:
        ValueError: Nếu ``input_node`` hoặc ``output_node`` không tồn tại trong ``circuit.node_to_idx``.
    """
    if sweep_cfg.input_node not in circuit.node_to_idx:
        raise ValueError(
            f"Nút đầu vào 'input_node' ('{sweep_cfg.input_node}') không tồn tại trong mạch."
        )
    if sweep_cfg.output_node not in circuit.node_to_idx:
        raise ValueError(
            f"Nút đầu ra 'output_node' ('{sweep_cfg.output_node}') không tồn tại trong mạch."
        )

    frequencies_hz = generate_frequency_grid(sweep_cfg)
    omega_rad_s = 2.0 * np.pi * frequencies_hz
    num_pts = frequencies_hz.shape[0]

    transfer_fn = np.empty(num_pts, dtype=np.complex128)
    condition_numbers = np.empty(num_pts, dtype=np.float64)
    solutions: List[SolutionState] = []

    use_sparse_matrix = solver_mode.strip().lower() == "sparse"

    for idx, omega in enumerate(omega_rad_s):
        mna = build_mna(circuit, omega=float(omega), sparse=use_sparse_matrix)
        sol = solve_mna(mna, circuit, method=solver_mode, use_scaling=use_scaling)

        v_in = sol.node_voltages[sweep_cfg.input_node]
        v_out = sol.node_voltages[sweep_cfg.output_node]

        if abs(v_in) < MIN_GAIN_MAGNITUDE:
            transfer_fn[idx] = complex(np.nan, 0.0)
        else:
            transfer_fn[idx] = np.complex128(v_out) / np.complex128(v_in)

        condition_numbers[idx] = sol.condition_number
        if store_solutions:
            solutions.append(sol)

    finite_mask = np.isfinite(transfer_fn)
    gain_db = np.full(num_pts, np.nan, dtype=np.float64)
    phase_deg_unwrapped = np.full(num_pts, np.nan, dtype=np.float64)

    if np.any(finite_mask):
        h_valid = transfer_fn[finite_mask]
        gain_db[finite_mask] = 20.0 * np.log10(np.maximum(np.abs(h_valid), MIN_GAIN_MAGNITUDE))
        phase_rad_unwrapped = np.unwrap(np.angle(h_valid))
        phase_deg_unwrapped[finite_mask] = np.rad2deg(phase_rad_unwrapped)

    result = SweepResult(
        frequencies_hz=frequencies_hz,
        omega_rad_s=omega_rad_s,
        transfer_function=transfer_fn,
        gain_db=gain_db,
        phase_deg_unwrapped=phase_deg_unwrapped,
        condition_numbers=condition_numbers,
        input_node=sweep_cfg.input_node,
        output_node=sweep_cfg.output_node,
    )

    if store_solutions:
        return result, solutions
    return result


__all__ = [
    "MIN_GAIN_MAGNITUDE",
    "generate_frequency_grid",
    "run_ac_sweep",
]
