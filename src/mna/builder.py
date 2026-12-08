"""[TV2] Đóng dấu (Complex Stamping) và lắp ráp hệ phương trình Complex MNA."""

import math

import numpy as np
from scipy.sparse import coo_matrix, csc_matrix

from src.topology.models import CircuitGraph

from .phasor import component_admittance, to_phasor


def build_mna(
    circuit: CircuitGraph,
    omega: float,
    sparse: bool = False,
) -> tuple[np.ndarray | csc_matrix, np.ndarray]:
    """Lắp ráp ma trận hệ thống phức M(jω) và vector kích thích b(jω).

    Quy ước thời gian exp(jωt), phasor dùng biên độ cực đại, omega > 0
    tính bằng rad/s. CircuitGraph phải có chỉ số nút liên tục, GND = 0.
    Vector ẩn x = [V_1, ..., V_n, I_V1, ..., I_Vm], nguồn áp giữ thứ tự
    xuất hiện trong circuit.components. Điện áp và dòng nhánh đều theo
    node_pos -> node_neg: V_pos - V_neg = E cho nguồn áp, dòng nguồn áp
    dương từ cực pos sang neg. Nguồn dòng I đóng dấu -I tại pos, +I tại neg.

    Hệ M = [[Y, B], [B.T, 0]] dùng chuyển vị thường, không liên hợp.
    Trả về (M, b) có dtype np.complex128; M dạng ndarray hoặc CSC nếu
    sparse=True, b luôn là ndarray 1D. Chỉ lắp hệ, không giải hay bảo đảm
    hệ khả nghịch; không xử lý DC, quá độ hoặc nguồn phụ thuộc.
    """
    if not math.isfinite(omega) or omega <= 0:
        raise ValueError("Phân tích AC yêu cầu omega hữu hạn và lớn hơn 0.")

    n = circuit.num_unknown_nodes
    size = n + len(circuit.voltage_sources)
    b = np.zeros(size, dtype=np.complex128)
    rows: list[int] = []
    cols: list[int] = []
    values: list[complex] = []

    def stamp(row: int, col: int, value: complex) -> None:
        rows.append(row)
        cols.append(col)
        values.append(value)

    source_index = n
    for comp in circuit.components:
        if comp.type not in ("R", "L", "C", "V", "I"):
            raise ValueError(f"Loại linh kiện không được hỗ trợ: {comp.type}")
        for node in (comp.node_pos, comp.node_neg):
            if not 0 <= node < circuit.num_nodes:
                raise ValueError(f"Chỉ số nút không hợp lệ ở linh kiện '{comp.id}': {node}")

        terminals = [(comp.node_pos - 1, 1), (comp.node_neg - 1, -1)]
        if comp.type in ("R", "L", "C"):
            admittance = component_admittance(comp, omega)
            for row, row_sign in terminals:
                for col, col_sign in terminals:
                    if row >= 0 and col >= 0:
                        stamp(row, col, row_sign * col_sign * admittance)
        elif comp.type == "I":
            current = to_phasor(comp.amplitude, comp.phase_deg)
            for row, sign in terminals:
                if row >= 0:
                    b[row] -= sign * current
        else:
            for row, sign in terminals:
                if row >= 0:
                    stamp(row, source_index, sign)
                    stamp(source_index, row, sign)
            b[source_index] = to_phasor(comp.amplitude, comp.phase_deg)
            source_index += 1

    if sparse:
        M = coo_matrix(
            (values, (rows, cols)), shape=(size, size), dtype=np.complex128
        ).tocsc()
    else:
        M = np.zeros((size, size), dtype=np.complex128)
        for row, col, value in zip(rows, cols, values):
            M[row, col] += value
    return M, b
