"""[TV2] Bộ kiểm thử đơn vị toàn diện cho Tầng Đại số Phức & Complex MNA (ac_analyzer.mna)."""

from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import csc_matrix

from ac_analyzer.models import Component
from ac_analyzer.mna import (
    analyze_mna_properties,
    build_mna,
    component_admittance,
    component_impedance,
    freq_to_omega,
    phasor_from_polar,
    phasor_to_polar,
    validate_mutual_coupling,
)
from ac_analyzer.topology import parse_circuit_dict, parse_netlist

BENCHMARK_RLC_4NODE = Path(__file__).resolve().parents[1] / "benchmarks" / "01_rlc_4node.json"


# 1. Kiểm tra tổng trở / tổng dẫn phức Z(jω), Y(jω), tính nghịch đảo Z * Y = 1 và lỗi biên ω <= 0
def test_01_impedance_admittance_reciprocity_and_omega_errors() -> None:
    omega = freq_to_omega(50.0)
    assert np.isclose(omega, 100.0 * np.pi, atol=1e-12)

    phasor = phasor_from_polar(220.0, -30.0)
    mag, phase = phasor_to_polar(phasor)
    assert np.isclose(mag, 220.0, atol=1e-12)
    assert np.isclose(phase, -30.0, atol=1e-12)

    r_comp = Component(id="R1", type="R", n_pos="N1", n_neg="GND", value=10.0)
    l_comp = Component(id="L1", type="L", n_pos="N1", n_neg="GND", value=0.05)
    c_comp = Component(id="C1", type="C", n_pos="N1", n_neg="GND", value=100e-6)

    for comp in (r_comp, l_comp, c_comp):
        z_val = component_impedance(comp, omega)
        y_val = component_admittance(comp, omega)
        assert np.isclose(z_val * y_val, 1.0 + 0.0j, atol=1e-13)

    assert np.isclose(component_impedance(r_comp, omega), 10.0 + 0.0j)
    assert np.isclose(component_impedance(l_comp, omega), 1j * 5.0 * np.pi)
    assert np.isclose(component_admittance(c_comp, omega), 1j * 0.01 * np.pi)

    for bad_omega in (0.0, -50.0):
        with pytest.raises(ValueError):
            component_impedance(r_comp, bad_omega)
        with pytest.raises(ValueError):
            component_admittance(c_comp, bad_omega)

    v_comp = Component(id="V1", type="VAC", n_pos="N1", n_neg="GND", magnitude=220.0)
    with pytest.raises(ValueError):
        component_impedance(v_comp, omega)
    with pytest.raises(ValueError):
        component_admittance(v_comp, omega)


# 2. Kiểm chứng giải tay tuyệt đối ma trận M(jω) 4x4 và vector b trên benchmarks/01_rlc_4node.json
def test_02_exact_hand_calculated_mna_on_rlc_4node_benchmark() -> None:
    circuit, _ = parse_netlist(BENCHMARK_RLC_4NODE)
    omega = freq_to_omega(circuit.frequency_hz)
    mna = build_mna(circuit, omega=omega, sparse=False)

    assert mna.num_nodes == 3
    assert mna.branch_var_names == ["I_V1"]
    assert isinstance(mna.matrix, np.ndarray)
    assert mna.matrix.dtype == np.complex128
    assert mna.rhs.dtype == np.complex128
    assert mna.matrix.shape == (4, 4)
    assert mna.rhs.shape == (4,)

    y_r1 = 1.0 / 10.0
    y_l1 = 1.0 / (1j * omega * 0.05)
    y_c1 = 1j * omega * 100e-6
    y_r2 = 1.0 / 50.0

    expected_M = np.array(
        [
            [y_r1, -y_r1, 0.0, 1.0],
            [-y_r1, y_r1 + y_l1 + y_c1, -y_l1, 0.0],
            [0.0, -y_l1, y_l1 + y_r2, 0.0],
            [1.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.complex128,
    )
    expected_b = np.array([0.0, 0.0, 0.0, 220.0 + 0.0j], dtype=np.complex128)

    assert np.allclose(mna.matrix, expected_M, atol=1e-12, rtol=0.0)
    assert np.allclose(mna.rhs, expected_b, atol=1e-12, rtol=0.0)


# 3. Kiểm chứng đẳng thức Đồ thị Laplacian Phức Y_bus = A * diag(Y_b) * A^T cho mạng thuần thụ động + IAC
def test_03_complex_graph_laplacian_identity_A_Yb_AT() -> None:
    data = {
        "name": "passive_laplacian_check",
        "default_frequency_hz": 60.0,
        "reference_node": "GND",
        "components": [
            {"id": "I1", "type": "IAC", "n_pos": "GND", "n_neg": "N1", "magnitude": 2.5, "phase_deg": 20.0},
            {"id": "R1", "type": "R", "n_pos": "N1", "n_neg": "N2", "value": 15.0},
            {"id": "L1", "type": "L", "n_pos": "N2", "n_neg": "N3", "value": 0.04},
            {"id": "C1", "type": "C", "n_pos": "N1", "n_neg": "N3", "value": 47e-6},
            {"id": "C2", "type": "C", "n_pos": "N2", "n_neg": "GND", "value": 100e-6},
            {"id": "R2", "type": "R", "n_pos": "N3", "n_neg": "GND", "value": 40.0},
        ],
    }
    circuit, _ = parse_circuit_dict(data)
    omega = freq_to_omega(circuit.frequency_hz)
    mna = build_mna(circuit, omega=omega, sparse=False)

    assert mna.branch_var_names == []
    assert mna.matrix.shape == (3, 3)

    # Nguồn dòng lý tưởng IAC có tổng dẫn nội Y = 0
    y_branches = np.array(
        [
            0.0 + 0.0j if comp.type == "IAC" else component_admittance(comp, omega)
            for comp in circuit.components
        ],
        dtype=np.complex128,
    )
    A = circuit.incidence_matrix
    y_bus_laplacian = A @ np.diag(y_branches) @ A.T

    max_diff = float(np.max(np.abs(mna.matrix - y_bus_laplacian)))
    assert max_diff < 1e-13


# 4. Kiểm chứng tính Đối xứng Phức (M^T = M) vs Phi-Hermitian (M^H != M) và đường chéo 0 trong khối D
def test_04_complex_symmetric_vs_non_hermitian_properties() -> None:
    circuit, _ = parse_netlist(BENCHMARK_RLC_4NODE)
    mna = build_mna(circuit, omega=freq_to_omega(50.0), sparse=False)
    props = analyze_mna_properties(mna, tol=1e-12)

    assert props["shape"] == (4, 4)
    assert props["nnz"] == 9
    assert np.isclose(props["sparsity_ratio"], 1.0 - 9.0 / 16.0)
    assert props["is_complex_symmetric"] is True
    assert props["symmetry_error"] <= 1e-12
    assert props["is_hermitian"] is False
    assert props["hermitian_error"] > 0.0
    assert props["has_zero_diagonal_in_D"] is True


# 5. Kiểm chứng đồng nhất tuyệt đối giữa chế độ Dense (np.ndarray) và Sparse (scipy.sparse.csc_matrix)
def test_05_dense_and_sparse_csc_equivalence() -> None:
    circuit, _ = parse_netlist(BENCHMARK_RLC_4NODE)
    omega = freq_to_omega(50.0)

    mna_dense = build_mna(circuit, omega=omega, sparse=False)
    mna_sparse = build_mna(circuit, omega=omega, sparse=True)

    assert isinstance(mna_sparse.matrix, csc_matrix)
    assert mna_sparse.matrix.dtype == np.complex128
    np.testing.assert_allclose(mna_sparse.matrix.toarray(), mna_dense.matrix, atol=1e-15, rtol=0.0)
    np.testing.assert_allclose(mna_sparse.rhs, mna_dense.rhs, atol=1e-15, rtol=0.0)


# 6. Kiểm chứng nguồn dòng IAC trên mạch cầu phân dòng R-C lệch pha 30 độ: V = I_s / (Y_R + Y_C)
def test_06_iac_current_divider_rc_phasor_ohm_law() -> None:
    data = {
        "name": "rc_current_divider",
        "default_frequency_hz": 50.0,
        "reference_node": "GND",
        "components": [
            # Dòng I_s chảy từ GND sang N1 (bơm dòng vào nút N1)
            {"id": "Is", "type": "IAC", "n_pos": "GND", "n_neg": "N1", "magnitude": 5.0, "phase_deg": 30.0},
            {"id": "R1", "type": "R", "n_pos": "N1", "n_neg": "GND", "value": 20.0},
            {"id": "C1", "type": "C", "n_pos": "N1", "n_neg": "GND", "value": 50e-6},
        ],
    }
    circuit, _ = parse_circuit_dict(data)
    omega = freq_to_omega(circuit.frequency_hz)
    mna = build_mna(circuit, omega=omega, sparse=False)

    x = np.linalg.solve(mna.matrix, mna.rhs)
    v_n1 = x[0]

    i_s = phasor_from_polar(5.0, 30.0)
    y_total = (1.0 / 20.0) + 1j * omega * 50e-6
    expected_v = i_s / y_total

    assert np.isclose(v_n1, expected_v, atol=1e-12, rtol=1e-12)


# 7. Kiểm chứng nguồn phụ thuộc áp VCVS (V_out = 5 * V_in) và VCCS phá vỡ tính đối xứng M^T != M
def test_07_vcvs_and_vccs_controlled_sources_break_symmetry() -> None:
    data = {
        "name": "vcvs_vccs_amplifier",
        "default_frequency_hz": 100.0,
        "reference_node": "GND",
        "components": [
            {"id": "Vin", "type": "VAC", "n_pos": "N_in", "n_neg": "GND", "magnitude": 10.0, "phase_deg": 15.0},
            {"id": "Rin", "type": "R", "n_pos": "N_in", "n_neg": "GND", "value": 1000.0},
            {
                "id": "E1",
                "type": "VCVS",
                "n_pos": "N_out",
                "n_neg": "GND",
                "ctrl_pos": "N_in",
                "ctrl_neg": "GND",
                "value": 5.0,
            },
            {"id": "Rload1", "type": "R", "n_pos": "N_out", "n_neg": "GND", "value": 50.0},
            {
                "id": "G1",
                "type": "VCCS",
                "n_pos": "GND",
                "n_neg": "N_gm",
                "ctrl_pos": "N_in",
                "ctrl_neg": "GND",
                "value": 0.02,
            },
            {"id": "Rload2", "type": "R", "n_pos": "N_gm", "n_neg": "GND", "value": 100.0},
        ],
    }
    circuit, _ = parse_circuit_dict(data)
    mna = build_mna(circuit, omega=freq_to_omega(100.0), sparse=False)
    props = analyze_mna_properties(mna)

    assert props["is_complex_symmetric"] is False
    assert props["symmetry_error"] > 1.0

    x = np.linalg.solve(mna.matrix, mna.rhs)
    v_in = x[circuit.node_to_idx["N_in"] - 1]
    v_out = x[circuit.node_to_idx["N_out"] - 1]
    v_gm = x[circuit.node_to_idx["N_gm"] - 1]

    assert np.isclose(v_out, 5.0 * v_in, atol=1e-12)
    assert np.isclose(v_gm, (0.02 * v_in) * 100.0, atol=1e-12)


# 8. Kiểm chứng CCCS và CCVS tự động nâng cấp điện trở R_sense thành biến dòng nhánh mở rộng
def test_08_cccs_and_ccvs_auto_promote_passive_sense_branch() -> None:
    data = {
        "name": "cccs_ccvs_current_sensing",
        "default_frequency_hz": 50.0,
        "reference_node": "GND",
        "components": [
            {"id": "Vs", "type": "VAC", "n_pos": "N1", "n_neg": "GND", "magnitude": 20.0, "phase_deg": 0.0},
            {"id": "R_sense", "type": "R", "n_pos": "N1", "n_neg": "GND", "value": 10.0},
            # CCCS: bơm dòng beta * I(R_sense) từ GND vào N2 (qua R_load = 25 Ohm)
            {
                "id": "F1",
                "type": "CCCS",
                "n_pos": "GND",
                "n_neg": "N2",
                "ctrl_branch": "R_sense",
                "value": 3.5,
            },
            {"id": "R_load", "type": "R", "n_pos": "N2", "n_neg": "GND", "value": 25.0},
            # CCVS: tạo áp r_m * I(R_sense) tại N3 với r_m = 15 Ohm
            {
                "id": "H1",
                "type": "CCVS",
                "n_pos": "N3",
                "n_neg": "GND",
                "ctrl_branch": "R_sense",
                "value": 15.0,
            },
            {"id": "R3", "type": "R", "n_pos": "N3", "n_neg": "GND", "value": 100.0},
        ],
    }
    circuit, _ = parse_circuit_dict(data)
    mna = build_mna(circuit, omega=freq_to_omega(50.0), sparse=False)

    assert "I_R_sense" in mna.branch_var_names
    assert "I_H1" in mna.branch_var_names

    x = np.linalg.solve(mna.matrix, mna.rhs)
    idx_sense = mna.num_nodes + mna.branch_var_names.index("I_R_sense")
    i_sense = x[idx_sense]
    v_n2 = x[circuit.node_to_idx["N2"] - 1]
    v_n3 = x[circuit.node_to_idx["N3"] - 1]

    i_load = v_n2 / 25.0
    assert np.isclose(i_sense, 2.0 + 0.0j, atol=1e-12)
    assert np.isclose(i_load, 3.5 * i_sense, atol=1e-12)
    assert np.isclose(v_n3, 15.0 * i_sense, atol=1e-12)


# 9. Kiểm chứng Máy biến áp Ghép Hỗ cảm lý tưởng (k = 1, M = sqrt(L1 * L2)): khả nghịch, M^T = M, V2/V1 = 2.0
def test_09_ideal_coupled_transformer_k_equals_1() -> None:
    l1, l2 = 0.1, 0.4
    m_ideal = 0.2  # sqrt(0.1 * 0.4) = 0.2 => k = 1.0
    k_coeff = validate_mutual_coupling(l1, l2, m_ideal)
    assert np.isclose(k_coeff, 1.0, atol=1e-12)

    data = {
        "name": "ideal_coupled_transformer",
        "default_frequency_hz": 50.0,
        "reference_node": "GND",
        "components": [
            {"id": "V1", "type": "VAC", "n_pos": "N_pri", "n_neg": "GND", "magnitude": 100.0, "phase_deg": 0.0},
            {"id": "L1", "type": "L", "n_pos": "N_pri", "n_neg": "GND", "value": l1},
            {"id": "L2", "type": "L", "n_pos": "N_sec", "n_neg": "GND", "value": l2},
            {"id": "R_load", "type": "R", "n_pos": "N_sec", "n_neg": "GND", "value": 100.0},
            {"id": "M12", "type": "M", "ctrl_branch": "L1", "coupled_branch": "L2", "value": m_ideal},
        ],
    }
    circuit, _ = parse_circuit_dict(data)
    mna = build_mna(circuit, omega=freq_to_omega(50.0), sparse=False)
    props = analyze_mna_properties(mna)

    assert "I_L1" in mna.branch_var_names and "I_L2" in mna.branch_var_names
    assert props["is_complex_symmetric"] is True

    x = np.linalg.solve(mna.matrix, mna.rhs)
    v_pri = x[circuit.node_to_idx["N_pri"] - 1]
    v_sec = x[circuit.node_to_idx["N_sec"] - 1]

    turns_ratio = np.sqrt(l2 / l1)  # 2.0
    assert np.isclose(v_sec / v_pri, turns_ratio, atol=1e-12, rtol=1e-12)


# 10. Kiểm chứng ngoại lệ vật lý khi |M| > sqrt(L1 * L2) hoặc ctrl_branch không tồn tại
def test_10_unphysical_mutual_inductance_and_invalid_ctrl_branch_errors() -> None:
    with pytest.raises(ValueError, match="k"):
        validate_mutual_coupling(0.1, 0.4, 0.25)

    unphysical_m_data = {
        "name": "overcoupled_transformer",
        "default_frequency_hz": 50.0,
        "reference_node": "GND",
        "components": [
            {"id": "V1", "type": "VAC", "n_pos": "N1", "n_neg": "GND", "magnitude": 100.0},
            {"id": "L1", "type": "L", "n_pos": "N1", "n_neg": "GND", "value": 0.1},
            {"id": "L2", "type": "L", "n_pos": "N2", "n_neg": "GND", "value": 0.4},
            {"id": "R2", "type": "R", "n_pos": "N2", "n_neg": "GND", "value": 50.0},
            {"id": "M_bad", "type": "M", "ctrl_branch": "L1", "coupled_branch": "L2", "value": 0.21},
        ],
    }
    circuit_m, _ = parse_circuit_dict(unphysical_m_data)
    with pytest.raises(ValueError):
        build_mna(circuit_m, omega=freq_to_omega(50.0))

    missing_ctrl_data = {
        "name": "missing_ctrl_branch",
        "default_frequency_hz": 50.0,
        "reference_node": "GND",
        "components": [
            {"id": "V1", "type": "VAC", "n_pos": "N1", "n_neg": "GND", "magnitude": 10.0},
            {"id": "R1", "type": "R", "n_pos": "N1", "n_neg": "GND", "value": 10.0},
            {"id": "F_bad", "type": "CCCS", "n_pos": "N2", "n_neg": "GND", "ctrl_branch": "R_GHOST", "value": 2.0},
            {"id": "R2", "type": "R", "n_pos": "N2", "n_neg": "GND", "value": 10.0},
        ],
    }
    circuit_ctrl, _ = parse_circuit_dict(missing_ctrl_data)
    with pytest.raises(ValueError, match="R_GHOST"):
        build_mna(circuit_ctrl, omega=freq_to_omega(50.0))
