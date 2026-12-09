r"""[TV4] Thiết kế và Mô phỏng Bù Công suất Phản kháng Tối ưu cho Mạng Phân phối Xoay chiều.

Xác định điện dung tụ bù ngang $C_{\text{bù}}$ để nâng hệ số công suất của phụ tải cảm tính từ
$\cos\varphi_1$ lên $\cos\varphi_{\text{target}}$:

.. math::
    Q_C = P \left( \tan\varphi_1 - \tan\varphi_{\text{target}} \right), \qquad
    C_{\text{bù}} = \frac{Q_C}{2\pi f V_{\text{rms}}^2}

và tái mô phỏng toàn mạch để định lượng mức giảm dòng truyền tải, giảm tổn thất $\Delta P = I^2 R_{\text{line}}$
và cải thiện sụt áp nút phụ tải.
"""

import math
from typing import Any, Dict, List

from ac_analyzer.analysis.power import compute_branch_power
from ac_analyzer.analysis.tellegen import verify_tellegen
from ac_analyzer.models import CircuitGraph, Component
from ac_analyzer.mna import build_mna, freq_to_omega
from ac_analyzer.solver import solve_mna
from ac_analyzer.topology import build_incidence_matrix


def calculate_compensation_capacitor(
    active_power_w: float,
    reactive_power_var: float,
    voltage_rms: float,
    frequency_hz: float,
    target_pf: float = 0.95,
) -> Dict[str, Any]:
    r"""Tính dung lượng phản kháng $Q_C$ và điện dung tụ bù $C_{\text{bù}}$ nâng hệ số công suất lên ``target_pf``.

    Args:
        active_power_w: Công suất tác dụng của cụm tải $P > 0$ (W).
        reactive_power_var: Công suất phản kháng ban đầu của cụm tải $Q_1$ (VAr; $> 0$ là cảm tính).
        voltage_rms: Điện áp hiệu dụng đặt lên cụm tải $V_{\text{rms}} > 0$ (V).
        frequency_hz: Tần số lưới điện $f > 0$ (Hz).
        target_pf: Hệ số công suất mục tiêu $\cos\varphi_{\text{target}} \in (0, 1]$ (mặc định ``0.95``).

    Returns:
        Từ điển chứa ``needed``, ``pf_initial``, ``pf_target``, ``q_initial_var``, ``q_target_var``,
        ``q_comp_var``, ``c_comp_f`` và ``c_comp_uf``.

    Raises:
        ValueError: Nếu ``active_power_w <= 0``, ``voltage_rms <= 0``, ``frequency_hz <= 0`` hoặc
            ``target_pf`` nằm ngoài ``(0, 1]``.
    """
    p_w = float(active_power_w)
    q1_var = float(reactive_power_var)
    v_rms = float(voltage_rms)
    f_hz = float(frequency_hz)
    pf_tgt = float(target_pf)

    if not math.isfinite(p_w) or p_w <= 0.0:
        raise ValueError(f"Công suất tác dụng active_power_w phải > 0 W, nhận: {active_power_w!r}.")
    if not math.isfinite(q1_var):
        raise ValueError(f"Công suất phản kháng reactive_power_var không hữu hạn: {reactive_power_var!r}.")
    if not math.isfinite(v_rms) or v_rms <= 0.0:
        raise ValueError(f"Điện áp hiệu dụng voltage_rms phải > 0 V, nhận: {voltage_rms!r}.")
    if not math.isfinite(f_hz) or f_hz <= 0.0:
        raise ValueError(f"Tần số frequency_hz phải > 0 Hz, nhận: {frequency_hz!r}.")
    if not math.isfinite(pf_tgt) or pf_tgt <= 0.0 or pf_tgt > 1.0:
        raise ValueError(f"Hệ số công suất mục tiêu target_pf phải thuộc (0, 1], nhận: {target_pf!r}.")

    s_initial = math.hypot(p_w, q1_var)
    pf_initial = float(p_w / s_initial)

    # Tải dung tính (Q1 <= 0) hoặc đã đạt/vượt hệ số công suất mục tiêu -> không cần bù tụ
    if q1_var <= 0.0 or pf_initial >= pf_tgt - 1e-12:
        return {
            "needed": False,
            "pf_initial": pf_initial,
            "pf_target": pf_tgt,
            "q_initial_var": q1_var,
            "q_target_var": q1_var,
            "q_comp_var": 0.0,
            "c_comp_f": 0.0,
            "c_comp_uf": 0.0,
        }

    tan_phi_1 = q1_var / p_w
    phi_target = math.acos(pf_tgt)
    tan_phi_target = math.tan(phi_target)

    q_target_var = float(p_w * tan_phi_target)
    q_comp_var = float(p_w * (tan_phi_1 - tan_phi_target))
    omega = 2.0 * math.pi * f_hz
    c_comp_f = float(q_comp_var / (omega * (v_rms**2)))
    c_comp_uf = float(c_comp_f * 1e6)

    return {
        "needed": True,
        "pf_initial": pf_initial,
        "pf_target": pf_tgt,
        "q_initial_var": q1_var,
        "q_target_var": q_target_var,
        "q_comp_var": q_comp_var,
        "c_comp_f": c_comp_f,
        "c_comp_uf": c_comp_uf,
    }


def simulate_reactive_compensation(
    circuit: CircuitGraph,
    load_pos: str,
    load_neg: str,
    load_component_ids: List[str],
    line_component_id: str,
    target_pf: float = 0.95,
    solver_mode: str = "sparse",
) -> Dict[str, Any]:
    r"""Mô phỏng khép kín Trước bù vs Sau bù công suất phản kháng trên mạng lưới phân phối điện.

    Quy trình 4 bước:
    1. Giải mạng điện gốc trước bù, đo điện áp tải, dòng đường dây, tổn thất đường dây và hệ số công suất tải.
    2. Thiết kế giá trị tụ bù $C_{\text{bù}}$ tại điện áp nút tải thực tế.
    3. Tự động đấu song song phần tử ``C_comp_auto`` vào cặp nút ``(load_pos, load_neg)``, cập nhật
       ma trận liên thuộc $A$ và tái giải hệ Complex MNA + kiểm định Định lý Tellegen.
    4. Tổng hợp bảng chỉ số kinh tế – kỹ thuật trước và sau khi bù.

    Args:
        circuit: Đồ thị mạch điện gốc ``CircuitGraph``.
        load_pos: Tên nút dương nơi đấu cụm tải và tụ bù.
        load_neg: Tên nút âm nơi đấu cụm tải và tụ bù (thường là ``"GND"``).
        load_component_ids: Danh sách mã ``id`` các nhánh thuộc cụm phụ tải cần bù.
        line_component_id: Mã ``id`` nhánh đường dây truyền tải để theo dõi dòng và tổn thất công suất.
        target_pf: Hệ số công suất mục tiêu sau bù (mặc định ``0.95``).
        solver_mode: Phương pháp giải hệ MNA (``"sparse"`` hoặc ``"custom_lu"``).

    Returns:
        Từ điển báo cáo đối chứng trước/sau bù, thông số tụ bù và kết quả kiểm định Tellegen.
    """
    if load_pos not in circuit.node_to_idx or load_neg not in circuit.node_to_idx:
        raise ValueError(
            f"Cặp nút đấu tụ bù ('{load_pos}', '{load_neg}') phải tồn tại trong đồ thị mạch."
        )
    if not load_component_ids:
        raise ValueError("Danh sách 'load_component_ids' không được rỗng.")

    existing_ids = {c.id for c in circuit.components}
    missing_loads = [cid for cid in load_component_ids if cid not in existing_ids]
    if missing_loads:
        raise ValueError(f"Các phần tử tải không tồn tại trong mạch: {missing_loads}.")
    if line_component_id not in existing_ids:
        raise ValueError(f"Phần tử đường dây '{line_component_id}' không tồn tại trong mạch.")

    omega = freq_to_omega(circuit.frequency_hz)
    use_sparse = solver_mode.strip().lower() == "sparse"

    # Bước 1: Giải mạch gốc (Trước khi bù)
    mna_before = build_mna(circuit, omega=omega, sparse=use_sparse)
    sol_before = solve_mna(mna_before, circuit, method=solver_mode)
    report_before = compute_branch_power(circuit, sol_before)
    tellegen_before = verify_tellegen(report_before, raise_on_fail=True)

    bp_before = {b.component_id: b for b in report_before.branches}
    p_load_before = float(sum(bp_before[cid].active_power_w for cid in load_component_ids))
    q_load_before = float(sum(bp_before[cid].reactive_power_var for cid in load_component_ids))
    s_load_before = math.hypot(p_load_before, q_load_before)
    pf_before = float(p_load_before / s_load_before) if s_load_before > 1e-15 else 1.0

    v_load_before = float(abs(sol_before.node_voltages[load_pos] - sol_before.node_voltages[load_neg]))
    i_line_before = float(abs(bp_before[line_component_id].current))
    p_loss_before = float(bp_before[line_component_id].active_power_w)

    # Bước 2: Tính toán tụ bù tối ưu tại điện áp nút tải thực tế
    cap_design = calculate_compensation_capacitor(
        active_power_w=p_load_before,
        reactive_power_var=q_load_before,
        voltage_rms=v_load_before,
        frequency_hz=circuit.frequency_hz,
        target_pf=target_pf,
    )

    # Bước 3: Đấu tụ bù song song và tái mô phỏng toàn mạch (Sau khi bù)
    comp_cap_id = "C_comp_auto"
    if cap_design["needed"] and cap_design["c_comp_f"] > 0.0:
        if comp_cap_id in existing_ids:
            comp_cap_id = "C_comp_auto_ext"
        comp_capacitor = Component(
            id=comp_cap_id,
            type="C",
            n_pos=load_pos,
            n_neg=load_neg,
            value=float(cap_design["c_comp_f"]),
        )
        new_components = list(circuit.components) + [comp_capacitor]
        new_incidence = build_incidence_matrix(new_components, circuit.node_to_idx)
        circuit_after = CircuitGraph(
            name=f"{circuit.name}_compensated",
            frequency_hz=circuit.frequency_hz,
            reference_node=circuit.reference_node,
            components=new_components,
            node_to_idx=dict(circuit.node_to_idx),
            idx_to_node=dict(circuit.idx_to_node),
            incidence_matrix=new_incidence,
        )

        mna_after = build_mna(circuit_after, omega=omega, sparse=use_sparse)
        sol_after = solve_mna(mna_after, circuit_after, method=solver_mode)
        report_after = compute_branch_power(circuit_after, sol_after)
        tellegen_after = verify_tellegen(report_after, raise_on_fail=True)
        compensated_load_ids = list(load_component_ids) + [comp_cap_id]
    else:
        circuit_after = circuit
        sol_after = sol_before
        report_after = report_before
        tellegen_after = tellegen_before
        compensated_load_ids = list(load_component_ids)

    # Bước 4: Đo lường các chỉ số sau bù và định lượng hiệu quả giảm tổn thất
    bp_after = {b.component_id: b for b in report_after.branches}
    p_load_after = float(sum(bp_after[cid].active_power_w for cid in compensated_load_ids))
    q_load_after = float(sum(bp_after[cid].reactive_power_var for cid in compensated_load_ids))
    s_load_after = math.hypot(p_load_after, q_load_after)
    pf_after = float(p_load_after / s_load_after) if s_load_after > 1e-15 else 1.0

    v_load_after = float(abs(sol_after.node_voltages[load_pos] - sol_after.node_voltages[load_neg]))
    i_line_after = float(abs(bp_after[line_component_id].current))
    p_loss_after = float(bp_after[line_component_id].active_power_w)

    current_reduction_pct = (
        float((1.0 - i_line_after / i_line_before) * 100.0) if i_line_before > 1e-15 else 0.0
    )
    loss_reduction_pct = (
        float((1.0 - p_loss_after / p_loss_before) * 100.0) if p_loss_before > 1e-15 else 0.0
    )

    return {
        "capacitor_design": cap_design,
        "capacitor_component_id": comp_cap_id if cap_design["needed"] else None,
        "before": {
            "v_load_rms": v_load_before,
            "i_line_rms": i_line_before,
            "p_line_loss_w": p_loss_before,
            "p_load_w": p_load_before,
            "q_load_var": q_load_before,
            "pf_load": pf_before,
            "tellegen": tellegen_before,
            "power_report": report_before,
        },
        "after": {
            "v_load_rms": v_load_after,
            "i_line_rms": i_line_after,
            "p_line_loss_w": p_loss_after,
            "p_load_w": p_load_after,
            "q_load_var": q_load_after,
            "pf_load": pf_after,
            "tellegen": tellegen_after,
            "power_report": report_after,
        },
        "v_load_improvement_v": float(v_load_after - v_load_before),
        "current_reduction_pct": current_reduction_pct,
        "loss_reduction_pct": loss_reduction_pct,
        "compensated_circuit": circuit_after,
    }


__all__ = [
    "calculate_compensation_capacitor",
    "simulate_reactive_compensation",
]
