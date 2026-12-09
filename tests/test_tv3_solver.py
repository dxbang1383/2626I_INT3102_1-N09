"""[TV3] Bộ kiểm thử đơn vị toàn diện cho Tầng Giải tích Số & Bộ giải Phức (ac_analyzer.solver)."""

from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import csc_matrix

from ac_analyzer.models import MNASystem
from ac_analyzer.mna import build_mna, freq_to_omega, phasor_to_polar
from ac_analyzer.solver import (
    SingularMatrixError,
    benchmark_scaling_complexity,
    build_synthetic_rlc_ladder,
    compute_condition_number,
    custom_complex_lu_solve,
    equilibrate_matrix,
    lu_factorize_complex,
    solve_mna,
    sparse_ac_solve,
)
from ac_analyzer.topology import parse_circuit_dict, parse_netlist, validate_topology

BENCHMARK_RLC_4NODE = Path(__file__).resolve().parents[1] / "benchmarks" / "01_rlc_4node.json"


# 1. Kiểm chứng định lý P * M = L * U của hàm LU phức viết tay trên ma trận điểm yên ngựa phi-Hermitian
def test_01_handwritten_complex_lu_factorization_theorem() -> None:
    M = np.array(
        [
            [0.0 + 0.0j, 2.0 - 1.0j, -1.0 + 0.5j, 0.0 + 0.0j, 1.0 + 0.0j],
            [-2.0 + 1.0j, 0.5 - 3.0j, 0.0 + 2.0j, 1.0 + 0.0j, 0.0 + 0.0j],
            [1.0 - 0.5j, 0.0 + 2.0j, 0.0 + 0.0j, -1.0 + 1.5j, 0.0 + 0.0j],
            [0.0 + 0.0j, 1.0 + 0.0j, -1.0 - 0.5j, 0.0 + 0.0j, 0.2 - 0.8j],
            [1.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j, -0.2 + 0.8j, 0.0 + 0.0j],
        ],
        dtype=np.complex128,
    )
    M_backup = M.copy()

    piv, L, U = lu_factorize_complex(M)

    # Đầu vào không bị biến đổi tại chỗ
    np.testing.assert_array_equal(M, M_backup)

    # Khẳng định M[piv, :] == L @ U
    assert np.allclose(M[piv, :], L @ U, atol=1e-12, rtol=0.0)

    # L là ma trận tam giác dưới đơn vị với |l_ij| <= 1 nhờ chọn trụ từng phần
    assert np.allclose(np.diag(L), np.ones(5, dtype=np.complex128), atol=1e-15)
    assert np.allclose(np.triu(L, k=1), 0.0 + 0.0j, atol=1e-15)
    assert np.all(np.abs(L) <= 1.0 + 1e-12)

    # U là ma trận tam giác trên
    assert np.allclose(np.tril(U, k=-1), 0.0 + 0.0j, atol=1e-15)


# 2. Đối chiếu 3 chiều (custom_lu, sparse_ac_solve, np.linalg.solve) trên benchmarks/01_rlc_4node.json
def test_02_three_way_benchmark_rlc_4node_50hz() -> None:
    circuit, _ = parse_netlist(BENCHMARK_RLC_4NODE)
    omega = freq_to_omega(circuit.frequency_hz)

    mna_dense = build_mna(circuit, omega=omega, sparse=False)
    mna_sparse = build_mna(circuit, omega=omega, sparse=True)

    sol_custom = custom_complex_lu_solve(mna_dense, circuit)
    sol_sparse = sparse_ac_solve(mna_sparse, circuit)
    x_numpy = np.linalg.solve(mna_dense.matrix, mna_dense.rhs)

    assert np.allclose(sol_custom.raw_solution, x_numpy, atol=1e-12, rtol=0.0)
    assert np.allclose(sol_sparse.raw_solution, x_numpy, atol=1e-12, rtol=0.0)
    assert np.allclose(sol_custom.raw_solution, sol_sparse.raw_solution, atol=1e-12, rtol=0.0)

    assert sol_custom.node_voltages["GND"] == 0.0 + 0.0j
    assert sol_sparse.node_voltages["GND"] == 0.0 + 0.0j
    assert sol_custom.relative_residual < 1e-14
    assert sol_sparse.relative_residual < 1e-14

    mag_n1, deg_n1 = phasor_to_polar(sol_custom.node_voltages["N1"])
    mag_n2, deg_n2 = phasor_to_polar(sol_custom.node_voltages["N2"])
    mag_n3, deg_n3 = phasor_to_polar(sol_custom.node_voltages["N3"])
    i_v1 = sol_custom.branch_currents["I_V1"]

    assert mag_n1 == pytest.approx(220.0, abs=1e-6)
    assert deg_n1 == pytest.approx(0.0, abs=1e-6)
    assert mag_n2 == pytest.approx(181.8717, abs=1e-3)
    assert deg_n2 == pytest.approx(-12.2651, abs=1e-3)
    assert mag_n3 == pytest.approx(173.5107, abs=1e-3)
    assert deg_n3 == pytest.approx(-29.7057, abs=1e-3)
    assert np.isclose(i_v1, -4.227953 - 3.863604j, atol=1e-5)


# 3. Kiểm chứng phát hiện ma trận suy biến (SingularMatrixError) cho cả hai bộ giải
def test_03_singular_matrix_detection_both_solvers() -> None:
    circuit, _ = parse_netlist(BENCHMARK_RLC_4NODE)
    singular_dense = np.array(
        [
            [1.0 + 2.0j, -1.0 + 0.5j, 0.0 + 1.0j, 1.0 + 0.0j],
            [2.0 + 4.0j, -2.0 + 1.0j, 0.0 + 2.0j, 2.0 + 0.0j],  # Hàng 1 = 2 * Hàng 0
            [0.0 + 0.0j, 1.0 - 1.0j, 3.0 + 0.0j, 0.0 + 0.0j],
            [1.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j],
        ],
        dtype=np.complex128,
    )
    rhs = np.array([1.0, 2.0, 0.0, 10.0], dtype=np.complex128)

    mna_bad_dense = MNASystem(
        omega=314.159,
        matrix=singular_dense,
        rhs=rhs,
        num_nodes=3,
        branch_var_names=["I_V1"],
    )
    mna_bad_sparse = MNASystem(
        omega=314.159,
        matrix=csc_matrix(singular_dense),
        rhs=rhs,
        num_nodes=3,
        branch_var_names=["I_V1"],
    )

    with pytest.raises(SingularMatrixError):
        custom_complex_lu_solve(mna_bad_dense, circuit)

    with pytest.raises(SingularMatrixError):
        sparse_ac_solve(mna_bad_sparse, circuit)

    assert np.isinf(compute_condition_number(singular_dense))


# 4. Kiểm chứng hiệu quả Cân bằng Tỷ lệ Ruiz trên mạch chênh lệch cực lớn (1e-4 Ω <-> 1e7 Ω, L = 1e-6 H)
def test_04_ruiz_equilibration_extreme_scale_circuit() -> None:
    r1, r2, r3, l1 = 1e-4, 1e7, 1e7, 1e-6
    data = {
        "name": "extreme_scale_divider",
        "default_frequency_hz": 50.0,
        "reference_node": "GND",
        "components": [
            {"id": "V1", "type": "VAC", "n_pos": "N1", "n_neg": "GND", "magnitude": 100.0, "phase_deg": 0.0},
            {"id": "R1", "type": "R", "n_pos": "N1", "n_neg": "N2", "value": r1},
            {"id": "R2", "type": "R", "n_pos": "N2", "n_neg": "N3", "value": r2},
            {"id": "R3", "type": "R", "n_pos": "N3", "n_neg": "GND", "value": r3},
            {"id": "L1", "type": "L", "n_pos": "N1", "n_neg": "GND", "value": l1},
        ],
    }
    circuit, _ = parse_circuit_dict(data)
    omega = freq_to_omega(50.0)
    mna_dense = build_mna(circuit, omega=omega, sparse=False)
    mna_sparse = build_mna(circuit, omega=omega, sparse=True)

    cond_orig = compute_condition_number(mna_dense.matrix)
    m_scaled, _, _, _ = equilibrate_matrix(mna_dense.matrix, mna_dense.rhs)
    cond_scaled = compute_condition_number(m_scaled)

    # Số điều kiện giảm ít nhất 1000 lần (thực tế giảm > 10^8 lần)
    assert cond_scaled < cond_orig * 1e-3

    sol_custom_scaled = custom_complex_lu_solve(mna_dense, circuit, use_scaling=True)
    sol_sparse_scaled = sparse_ac_solve(mna_sparse, circuit, use_scaling=True)

    # Đối chiếu công thức phân áp giải tích: V_N3 = 100 * R3 / (R1 + R2 + R3)
    expected_v_n3 = 100.0 * r3 / (r1 + r2 + r3)
    expected_v_n2 = 100.0 * (r2 + r3) / (r1 + r2 + r3)

    assert np.isclose(sol_custom_scaled.node_voltages["N3"], expected_v_n3, rtol=1e-10, atol=1e-12)
    assert np.isclose(sol_sparse_scaled.node_voltages["N3"], expected_v_n3, rtol=1e-10, atol=1e-12)
    assert np.isclose(sol_custom_scaled.node_voltages["N2"], expected_v_n2, rtol=1e-10, atol=1e-12)


# 5. Kiểm chứng sự tăng vọt số điều kiện κ(M(jω)) gần cộng hưởng RLC tổn hao rất thấp (ω_0 = 1000 rad/s)
def test_05_condition_number_spike_near_high_q_resonance() -> None:
    def _make_series_rlc(r_ohm: float):
        circuit, _ = parse_circuit_dict(
            {
                "name": f"high_q_rlc_{r_ohm}",
                "default_frequency_hz": 159.154943,
                "reference_node": "GND",
                "components": [
                    {"id": "V1", "type": "VAC", "n_pos": "N1", "n_neg": "GND", "magnitude": 10.0},
                    {"id": "L1", "type": "L", "n_pos": "N1", "n_neg": "N2", "value": 1e-3},
                    {"id": "C1", "type": "C", "n_pos": "N2", "n_neg": "N3", "value": 1e-3},
                    {"id": "R1", "type": "R", "n_pos": "N3", "n_neg": "GND", "value": r_ohm},
                ],
            }
        )
        return circuit

    high_q_circuit = _make_series_rlc(1e-3)
    damped_circuit = _make_series_rlc(100.0)

    cond_w100 = compute_condition_number(build_mna(high_q_circuit, omega=100.0).matrix)
    cond_w1000_res = compute_condition_number(build_mna(high_q_circuit, omega=1000.0).matrix)
    cond_w10000 = compute_condition_number(build_mna(high_q_circuit, omega=10000.0).matrix)
    cond_damped_res = compute_condition_number(build_mna(damped_circuit, omega=1000.0).matrix)

    # Tại đúng cộng hưởng ω_0 = 1000 rad/s, κ(M) của mạch Q cao vọt lên cực đại (~10^6)
    assert cond_w1000_res > cond_w100 * 50.0
    assert cond_w1000_res > cond_w10000 * 50.0
    assert cond_w1000_res > cond_damped_res * 1e3


# 6. Giải mạch tích cực (VCVS) và Máy biến áp ghép hỗ cảm lý tưởng (k = 1) bằng cả 2 bộ giải
def test_06_active_vcvs_and_ideal_transformer_solvers() -> None:
    circuit_tx, _ = parse_circuit_dict(
        {
            "name": "transformer_and_vcvs",
            "default_frequency_hz": 50.0,
            "reference_node": "GND",
            "components": [
                {"id": "V1", "type": "VAC", "n_pos": "N_pri", "n_neg": "GND", "magnitude": 100.0},
                {"id": "L1", "type": "L", "n_pos": "N_pri", "n_neg": "GND", "value": 0.1},
                {"id": "L2", "type": "L", "n_pos": "N_sec", "n_neg": "GND", "value": 0.4},
                {"id": "R_sec", "type": "R", "n_pos": "N_sec", "n_neg": "GND", "value": 100.0},
                {"id": "M12", "type": "M", "ctrl_branch": "L1", "coupled_branch": "L2", "value": 0.2},
                {
                    "id": "E_amp",
                    "type": "VCVS",
                    "n_pos": "N_amp",
                    "n_neg": "GND",
                    "ctrl_pos": "N_sec",
                    "ctrl_neg": "GND",
                    "value": 3.0,
                },
                {"id": "R_out", "type": "R", "n_pos": "N_amp", "n_neg": "GND", "value": 50.0},
            ],
        }
    )
    omega = freq_to_omega(50.0)
    sol_lu = custom_complex_lu_solve(build_mna(circuit_tx, omega=omega, sparse=False), circuit_tx)
    sol_sp = sparse_ac_solve(build_mna(circuit_tx, omega=omega, sparse=True), circuit_tx)

    for sol in (sol_lu, sol_sp):
        assert sol.relative_residual < 1e-12
        assert np.isclose(sol.node_voltages["N_sec"] / sol.node_voltages["N_pri"], 2.0, atol=1e-11)
        assert np.isclose(sol.node_voltages["N_amp"], 600.0 + 0.0j, atol=1e-10)


# 7. Kiểm chứng quy mô lớn 250 tầng (252 nút) với Bộ giải Thưa SuperLU (cả ước lượng κ_1 thưa cho N > 400)
def test_07_large_scale_250_stage_rlc_ladder_sparse_solve() -> None:
    circuit = build_synthetic_rlc_ladder(num_stages=250, frequency_hz=50.0)
    assert circuit.num_nodes == 252
    assert validate_topology(circuit)["valid"] is True

    mna = build_mna(circuit, omega=freq_to_omega(50.0), sparse=True)
    sol = sparse_ac_solve(mna, circuit)

    assert sol.relative_residual < 1e-11
    assert sol.solve_time_ms < 500.0
    assert np.isfinite(sol.condition_number) and sol.condition_number >= 1.0

    # Kiểm tra nhánh ước lượng số điều kiện thưa cho N > 400 (không chuyển sang dense)
    cond_sparse_est = compute_condition_number(mna.matrix, exact_threshold=100)
    assert np.isfinite(cond_sparse_est) and cond_sparse_est >= 1.0


# 8. So sánh đồng nhất Custom LU vs Sparse LU trên mạng thang 40 tầng (42 nút, 42 ẩn)
def test_08_custom_lu_vs_sparse_lu_on_40_stage_ladder() -> None:
    circuit = build_synthetic_rlc_ladder(num_stages=40, frequency_hz=50.0)
    omega = freq_to_omega(50.0)

    mna_dense = build_mna(circuit, omega=omega, sparse=False)
    mna_sparse = build_mna(circuit, omega=omega, sparse=True)
    assert mna_dense.matrix.shape == (42, 42)

    sol_custom = custom_complex_lu_solve(mna_dense, circuit)
    sol_sparse = sparse_ac_solve(mna_sparse, circuit)

    max_diff = float(np.max(np.abs(sol_custom.raw_solution - sol_sparse.raw_solution)))
    assert max_diff < 1e-11


# 9. Kiểm chứng thực nghiệm độ phức tạp benchmark_scaling_complexity cho hệ số mũ thưa α < 2.2
def test_09_benchmark_scaling_complexity_subcubic_exponent() -> None:
    report = benchmark_scaling_complexity(node_counts=[20, 40, 80, 160], repeat=2)

    expected_keys = {
        "node_counts",
        "sparse_times_ms",
        "dense_custom_times_ms",
        "sparse_exponent_alpha",
        "nnz_counts",
    }
    assert set(report.keys()) == expected_keys
    assert report["node_counts"] == [20, 40, 80, 160]
    assert len(report["sparse_times_ms"]) == 4
    assert len(report["nnz_counts"]) == 4

    # n <= 150 có thời gian dense_custom, n = 160 > 150 bỏ qua (None)
    assert all(isinstance(t, float) and t > 0.0 for t in report["dense_custom_times_ms"][:3])
    assert report["dense_custom_times_ms"][3] is None

    alpha = report["sparse_exponent_alpha"]
    assert np.isfinite(alpha)
    assert alpha < 2.2


# 10. Kiểm chứng hàm mặt tiền điều phối solve_mna cho mọi chế độ và xử lý lỗi
def test_10_solve_mna_facade_dispatch_and_validation() -> None:
    circuit, _ = parse_netlist(BENCHMARK_RLC_4NODE)
    mna = build_mna(circuit, omega=freq_to_omega(50.0), sparse=True)

    s1 = solve_mna(mna, circuit, method="sparse", use_scaling=False)
    s2 = solve_mna(mna, circuit, method="sparse", use_scaling=True)
    s3 = solve_mna(mna, circuit, method="custom_lu", use_scaling=False)
    s4 = solve_mna(mna, circuit, method="custom_lu", use_scaling=True)

    for s in (s2, s3, s4):
        assert np.allclose(s.raw_solution, s1.raw_solution, atol=1e-11)

    with pytest.raises(ValueError, match="invalid"):
        solve_mna(mna, circuit, method="invalid")
