r"""[TV4] Khôi phục dòng điện nhánh và tính toán phân bố công suất phức mạng điện xoay chiều.

Tuân thủ **Quy ước Dấu Thụ động (Passive Sign Convention)** với đại lượng hiệu dụng (RMS):
- Dòng nhánh $\dot{I}_k$ hướng từ ``n_pos`` sang ``n_neg``, điện áp nhánh $\dot{V}_k = \dot{V}_{n_{\text{pos}}} - \dot{V}_{n_{\text{neg}}}$.
- Công suất phức hấp thụ trên nhánh $k$:

.. math::
    \dot{S}_k = \dot{V}_k \dot{I}_k^* = P_k + j Q_k

  + $P_k > 0$: nhánh tiêu thụ công suất tác dụng (tải điện trở); $P_k < 0$: nhánh phát công suất tác dụng (nguồn).
  + $Q_k > 0$: nhánh tiêu thụ công suất phản kháng (tính cảm); $Q_k < 0$: nhánh phát công suất phản kháng (tính dung).
"""

import math
from typing import List

import numpy as np

from ac_analyzer.models import (
    BranchPower,
    CircuitGraph,
    Component,
    PowerReport,
    SolutionState,
)
from ac_analyzer.mna import component_admittance

APPARENT_POWER_ZERO_TOL: float = 1e-15


def recover_branch_current(
    comp: Component,
    circuit: CircuitGraph,
    sol: SolutionState,
) -> complex:
    r"""Khôi phục dòng điện phức hiệu dụng $\dot{I}_k$ chảy qua phần tử nhánh ``comp`` từ ``n_pos`` sang ``n_neg``.

    Thứ tự ưu tiên khôi phục:
    1. Nếu phần tử đã có biến dòng mở rộng ``I_<comp.id>`` trong ``sol.branch_currents``
       (bao gồm ``VAC``, ``VCVS``, ``CCVS``, cuộn cảm ``L`` ghép hỗ cảm ``M`` và các nhánh thụ động
       được nâng cấp làm cảm biến dòng ``ctrl_branch``), trả về trực tiếp giá trị từ nghiệm MNA.
    2. Nhánh thụ động ``R, L, C`` thường: $\dot{I}_k = Y_k(j\omega) (\dot{V}_{n_{\text{pos}}} - \dot{V}_{n_{\text{neg}}})$.
    3. Nguồn dòng độc lập ``IAC``: $\dot{I}_k = \dot{I}_{\text{phasor}}$.
    4. Nguồn dòng phụ thuộc áp ``VCCS``: $\dot{I}_k = g_m (\dot{V}_{\text{ctrl\_pos}} - \dot{V}_{\text{ctrl\_neg}})$.
    5. Nguồn dòng phụ thuộc dòng ``CCCS``: $\dot{I}_k = \beta \dot{I}_{\text{ctrl\_branch}}$.

    Args:
        comp: Phần tử nhánh vật lý cần khôi phục dòng điện.
        circuit: Đồ thị mạch điện ``CircuitGraph``.
        sol: Trạng thái nghiệm phức ``SolutionState`` tại tần số góc $\omega$.

    Returns:
        Dòng điện phức hiệu dụng $\dot{I}_k \in \mathbb{C}$ (Ampere RMS).

    Raises:
        ValueError: Nếu gọi trực tiếp cho phần tử ghép từ thuần túy ``type == "M"`` hoặc cấu hình
            nhánh điều khiển không hợp lệ.
    """
    if comp.type == "M":
        raise ValueError(
            f"Phần tử hỗ cảm '{comp.id}' (type='M') không phải là nhánh dòng vật lý độc lập."
        )

    ext_var_name = f"I_{comp.id}"
    if ext_var_name in sol.branch_currents:
        return complex(sol.branch_currents[ext_var_name])

    if comp.type in {"R", "L", "C"}:
        v_branch = sol.node_voltages[comp.n_pos] - sol.node_voltages[comp.n_neg]
        y_val = component_admittance(comp, sol.omega)
        return complex(y_val * v_branch)

    if comp.type == "IAC":
        return complex(comp.phasor)

    if comp.type == "VCCS":
        if not comp.ctrl_pos or not comp.ctrl_neg:
            raise ValueError(
                f"Nguồn VCCS '{comp.id}' thiếu nút điều khiển 'ctrl_pos' hoặc 'ctrl_neg'."
            )
        v_ctrl = sol.node_voltages[comp.ctrl_pos] - sol.node_voltages[comp.ctrl_neg]
        return complex(comp.value * v_ctrl)

    if comp.type == "CCCS":
        if not comp.ctrl_branch:
            raise ValueError(f"Nguồn CCCS '{comp.id}' thiếu nhánh điều khiển 'ctrl_branch'.")
        ctrl_key = f"I_{comp.ctrl_branch}"
        if ctrl_key in sol.branch_currents:
            i_ctrl = sol.branch_currents[ctrl_key]
        else:
            ctrl_comp = next(
                (c for c in circuit.components if c.id == comp.ctrl_branch),
                None,
            )
            if ctrl_comp is None:
                raise ValueError(
                    f"Nguồn CCCS '{comp.id}' tham chiếu 'ctrl_branch' không tồn tại: '{comp.ctrl_branch}'."
                )
            if ctrl_comp.id == comp.id:
                raise ValueError(f"Nguồn CCCS '{comp.id}' không thể tự tham chiếu chính nó.")
            i_ctrl = recover_branch_current(ctrl_comp, circuit, sol)
        return complex(comp.value * i_ctrl)

    raise ValueError(
        f"Không tìm thấy biến dòng mở rộng '{ext_var_name}' trong SolutionState cho phần tử "
        f"'{comp.id}' loại '{comp.type}'."
    )


def compute_branch_power(circuit: CircuitGraph, sol: SolutionState) -> PowerReport:
    r"""Tính toán bảng phân bố công suất phức trên toàn bộ nhánh vật lý và tổng hợp cân bằng toàn mạch.

    Lưu ý đối với phần tử hỗ cảm ``type == "M"``: công suất từ trường trao đổi qua hỗ cảm giữa hai cuộn
    cảm $L_1, L_2$ đã được bao hàm trọn vẹn trong $\dot{V}_{L_1}\dot{I}_{L_1}^* + \dot{V}_{L_2}\dot{I}_{L_2}^*$
    do $\dot{V}_{L_1} = j\omega L_1 \dot{I}_{L_1} + j\omega M \dot{I}_{L_2}$ và tương tự cho $L_2$. Vì vậy
    không cộng lặp phần tử ``"M"`` khi duyệt danh sách nhánh vật lý.

    Args:
        circuit: Đồ thị mạng điện ``CircuitGraph``.
        sol: Trạng thái nghiệm phức ``SolutionState``.

    Returns:
        Báo cáo công suất ``PowerReport`` chứa thông số từng nhánh và sai số bảo toàn Tellegen.
    """
    branch_powers: List[BranchPower] = []
    total_consumed_w: float = 0.0
    total_generated_w: float = 0.0
    total_complex_sum: complex = 0.0 + 0.0j

    for comp in circuit.components:
        if comp.type == "M":
            continue

        v_branch = complex(sol.node_voltages[comp.n_pos] - sol.node_voltages[comp.n_neg])
        i_branch = recover_branch_current(comp, circuit, sol)
        s_complex = complex(np.complex128(v_branch) * np.conj(np.complex128(i_branch)))

        p_w = float(s_complex.real)
        q_var = float(s_complex.imag)
        s_va = float(abs(s_complex))
        pf = float(p_w / s_va) if s_va > APPARENT_POWER_ZERO_TOL else 0.0

        if p_w > 0.0:
            total_consumed_w += p_w
        elif p_w < 0.0:
            total_generated_w += abs(p_w)

        total_complex_sum += s_complex

        branch_powers.append(
            BranchPower(
                component_id=comp.id,
                component_type=comp.type,
                voltage=v_branch,
                current=i_branch,
                complex_power=s_complex,
                active_power_w=p_w,
                reactive_power_var=q_var,
                apparent_power_va=s_va,
                power_factor=pf,
            )
        )

    frequency_hz = float(sol.omega / (2.0 * math.pi))
    tellegen_error = float(abs(total_complex_sum))

    return PowerReport(
        frequency_hz=frequency_hz,
        branches=branch_powers,
        total_active_generated_w=float(total_generated_w),
        total_active_consumed_w=float(total_consumed_w),
        total_complex_sum=complex(total_complex_sum),
        tellegen_error=tellegen_error,
    )


__all__ = [
    "APPARENT_POWER_ZERO_TOL",
    "recover_branch_current",
    "compute_branch_power",
]
