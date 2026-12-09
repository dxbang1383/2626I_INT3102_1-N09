"""[TV1] Bộ kiểm thử đơn vị toàn diện cho Tầng Hình học Tô-pô & Đọc mạch (ac_analyzer.topology)."""

from pathlib import Path

import numpy as np
import pytest

from ac_analyzer.topology import (
    CurrentSourceCutsetError,
    FloatingNodeError,
    SelfLoopError,
    TopologyError,
    VoltageSourceLoopError,
    build_incidence_matrix,
    compute_incidence_rank,
    extract_spanning_tree,
    parse_circuit_dict,
    parse_netlist,
    validate_topology,
    verify_kirchhoff_orthogonality,
)

BENCHMARK_RLC_4NODE = Path(__file__).resolve().parents[1] / "benchmarks" / "01_rlc_4node.json"


# 1. Đọc thành công benchmarks/01_rlc_4node.json và kiểm tra thông số cơ bản + SweepConfig
def test_01_parse_benchmark_rlc_4node() -> None:
    circuit, sweep = parse_netlist(BENCHMARK_RLC_4NODE)

    assert circuit.name == "01_rlc_4node"
    assert circuit.frequency_hz == pytest.approx(50.0)
    assert circuit.reference_node == "GND"
    assert circuit.node_to_idx == {"GND": 0, "N1": 1, "N2": 2, "N3": 3}
    assert circuit.idx_to_node == {0: "GND", 1: "N1", 2: "N2", 3: "N3"}
    assert circuit.num_nodes == 4
    assert circuit.num_non_ref_nodes == 3
    assert circuit.num_branches == 5

    assert sweep is not None
    assert sweep.f_start_hz == pytest.approx(1.0)
    assert sweep.f_stop_hz == pytest.approx(10000.0)
    assert sweep.points == 500
    assert sweep.scale == "log"
    assert sweep.input_node == "N1"
    assert sweep.output_node == "N3"


# 2. Kiểm tra kích thước, từng phần tử +1/-1/0 và hạng của ma trận liên thuộc rút gọn A
def test_02_incidence_matrix_entries_and_rank() -> None:
    circuit, _ = parse_netlist(BENCHMARK_RLC_4NODE)
    A = circuit.incidence_matrix

    assert A.dtype == np.float64
    assert A.shape == (3, 5)

    # Hàng 0 -> N1, Hàng 1 -> N2, Hàng 2 -> N3
    # Cột: [V1(N1->GND), R1(N1->N2), L1(N2->N3), C1(N2->GND), R2(N3->GND)]
    expected_A = np.array(
        [
            [1.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 1.0, 1.0, 0.0],
            [0.0, 0.0, -1.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    np.testing.assert_array_equal(A, expected_A)
    assert compute_incidence_rank(A) == 3


# 3. Kiểm tra extract_spanning_tree tách đúng n - 1 = 3 nhánh cây khung và b - (n - 1) = 2 dây nối
def test_03_extract_spanning_tree_and_cotree() -> None:
    circuit, _ = parse_netlist(BENCHMARK_RLC_4NODE)
    tree_branches, cotree_links = extract_spanning_tree(circuit)

    assert len(tree_branches) == 3
    assert len(cotree_links) == 2
    assert set(tree_branches).isdisjoint(set(cotree_links))
    assert set(tree_branches) | set(cotree_links) == {"V1", "R1", "L1", "C1", "R2"}


# 4. Kiểm tra trực giao không gian con Kirchhoff R(A) ⊥ N(A) và Định lý Tellegen hình học
def test_04_verify_kirchhoff_orthogonality_and_tellegen() -> None:
    circuit, _ = parse_netlist(BENCHMARK_RLC_4NODE)
    metrics = verify_kirchhoff_orthogonality(circuit.incidence_matrix, tol=1e-12)

    assert metrics["rank"] == 3
    assert metrics["nullity"] == 2  # b - (n - 1) = 5 - 3 = 2
    assert metrics["orthogonality_error"] < 1e-12
    assert metrics["tellegen_geometric_error"] < 1e-12


# 5. Kiểm tra validate_topology hợp lệ trên mạch chuẩn 4 nút
def test_05_validate_topology_on_valid_benchmark() -> None:
    circuit, _ = parse_netlist(BENCHMARK_RLC_4NODE)
    report = validate_topology(circuit)

    assert report == {
        "valid": True,
        "num_nodes": 4,
        "num_branches": 5,
        "incidence_rank": 3,
        "spanning_tree_size": 3,
        "cotree_size": 2,
    }


# 6. Kiểm tra ném SelfLoopError khi một điện trở có n_pos == n_neg
def test_06_self_loop_raises_error() -> None:
    data = {
        "name": "self_loop_circuit",
        "default_frequency_hz": 50.0,
        "reference_node": "GND",
        "components": [
            {"id": "V1", "type": "VAC", "n_pos": "N1", "n_neg": "GND", "magnitude": 100.0},
            {"id": "R_loop", "type": "R", "n_pos": "N1", "n_neg": "N1", "value": 25.0},
        ],
    }
    circuit, _ = parse_circuit_dict(data)
    with pytest.raises(SelfLoopError, match="R_loop") as exc_info:
        validate_topology(circuit)
    assert isinstance(exc_info.value, TopologyError)


# 7. Kiểm tra ném FloatingNodeError khi có cụm nhánh tách rời không nối về GND
def test_07_floating_nodes_raises_error() -> None:
    data = {
        "name": "floating_subcircuit",
        "default_frequency_hz": 50.0,
        "reference_node": "GND",
        "components": [
            {"id": "V1", "type": "VAC", "n_pos": "N1", "n_neg": "GND", "magnitude": 220.0},
            {"id": "R1", "type": "R", "n_pos": "N1", "n_neg": "GND", "value": 50.0},
            # Cụm đảo cô lập N2 - N3 không có đường dẫn về GND
            {"id": "R_iso", "type": "R", "n_pos": "N2", "n_neg": "N3", "value": 10.0},
            {"id": "C_iso", "type": "C", "n_pos": "N3", "n_neg": "N2", "value": 10e-6},
        ],
    }
    circuit, _ = parse_circuit_dict(data)
    with pytest.raises(FloatingNodeError) as exc_info:
        validate_topology(circuit)
    msg = str(exc_info.value)
    assert "N2" in msg and "N3" in msg


# 8a. Kiểm tra ném VoltageSourceLoopError khi 2 nguồn áp VAC mắc song song giữa N1 và GND
def test_08a_parallel_voltage_sources_raise_loop_error() -> None:
    data = {
        "name": "parallel_vac_loop",
        "default_frequency_hz": 50.0,
        "reference_node": "GND",
        "components": [
            {"id": "V1", "type": "VAC", "n_pos": "N1", "n_neg": "GND", "magnitude": 220.0},
            {"id": "V2", "type": "VAC", "n_pos": "N1", "n_neg": "GND", "magnitude": 110.0},
            {"id": "R1", "type": "R", "n_pos": "N1", "n_neg": "GND", "value": 100.0},
        ],
    }
    circuit, _ = parse_circuit_dict(data)
    with pytest.raises(VoltageSourceLoopError) as exc_info:
        validate_topology(circuit)
    msg = str(exc_info.value)
    assert "V1" in msg and "V2" in msg


# 8b. Kiểm tra ném VoltageSourceLoopError cho vòng tam giác khép kín gồm 3 nguồn áp N1-N2, N2-N3, N3-N1
def test_08b_triangle_voltage_sources_raise_loop_error() -> None:
    data = {
        "name": "triangle_voltage_loop",
        "default_frequency_hz": 60.0,
        "reference_node": "GND",
        "components": [
            {"id": "R_gnd", "type": "R", "n_pos": "N1", "n_neg": "GND", "value": 10.0},
            {"id": "V12", "type": "VAC", "n_pos": "N1", "n_neg": "N2", "magnitude": 12.0},
            {"id": "V23", "type": "VCVS", "n_pos": "N2", "n_neg": "N3", "value": 2.0, "ctrl_pos": "N1", "ctrl_neg": "GND"},
            {"id": "V31", "type": "VAC", "n_pos": "N3", "n_neg": "N1", "magnitude": 5.0},
        ],
    }
    circuit, _ = parse_circuit_dict(data)
    with pytest.raises(VoltageSourceLoopError) as exc_info:
        validate_topology(circuit)
    msg = str(exc_info.value)
    assert "V12" in msg and "V23" in msg and "V31" in msg


# 9. Kiểm tra ném CurrentSourceCutsetError khi nút N_iso chỉ nối với mạch qua 1 hoặc 2 nguồn dòng IAC
@pytest.mark.parametrize("num_current_sources", [1, 2])
def test_09_current_source_cutset_raises_error(num_current_sources: int) -> None:
    components = [
        {"id": "V1", "type": "VAC", "n_pos": "N1", "n_neg": "GND", "magnitude": 100.0},
        {"id": "R1", "type": "R", "n_pos": "N1", "n_neg": "GND", "value": 20.0},
        {"id": "I1", "type": "IAC", "n_pos": "N1", "n_neg": "N_iso", "magnitude": 2.0},
    ]
    if num_current_sources == 2:
        components.append(
            {"id": "I2", "type": "IAC", "n_pos": "N_iso", "n_neg": "GND", "magnitude": 1.0}
        )

    data = {
        "name": f"current_cutset_{num_current_sources}",
        "default_frequency_hz": 50.0,
        "reference_node": "GND",
        "components": components,
    }
    circuit, _ = parse_circuit_dict(data)
    with pytest.raises(CurrentSourceCutsetError, match="N_iso"):
        validate_topology(circuit)


# 10. Kiểm tra ném ValueError khi giá trị thụ động R/L/C <= 0 hoặc trùng lặp id linh kiện
@pytest.mark.parametrize("bad_value", [0.0, -15.0])
def test_10a_non_positive_resistor_raises_value_error(bad_value: float) -> None:
    data = {
        "name": "bad_resistor_value",
        "default_frequency_hz": 50.0,
        "reference_node": "GND",
        "components": [
            {"id": "R_bad", "type": "R", "n_pos": "N1", "n_neg": "GND", "value": bad_value},
        ],
    }
    with pytest.raises(ValueError, match="R_bad"):
        parse_circuit_dict(data)


def test_10b_duplicate_component_id_raises_value_error() -> None:
    data = {
        "name": "duplicate_id_circuit",
        "default_frequency_hz": 50.0,
        "reference_node": "GND",
        "components": [
            {"id": "R1", "type": "R", "n_pos": "N1", "n_neg": "GND", "value": 10.0},
            {"id": "R1", "type": "R", "n_pos": "N2", "n_neg": "GND", "value": 20.0},
        ],
    }
    with pytest.raises(ValueError, match="R1"):
        parse_circuit_dict(data)


# 11. Kiểm tra bổ sung: phần tử hỗ cảm M không sinh thêm cột nhánh vật lý trong ma trận liên thuộc A
def test_11_mutual_inductance_excluded_from_incidence_columns() -> None:
    data = {
        "name": "coupled_inductors",
        "default_frequency_hz": 50.0,
        "reference_node": "GND",
        "components": [
            {"id": "V1", "type": "VAC", "n_pos": "N1", "n_neg": "GND", "magnitude": 100.0},
            {"id": "L1", "type": "L", "n_pos": "N1", "n_neg": "GND", "value": 0.1},
            {"id": "L2", "type": "L", "n_pos": "N2", "n_neg": "GND", "value": 0.2},
            {"id": "R2", "type": "R", "n_pos": "N2", "n_neg": "GND", "value": 50.0},
            {"id": "M12", "type": "M", "ctrl_branch": "L1", "coupled_branch": "L2", "value": 0.05},
        ],
    }
    circuit, _ = parse_circuit_dict(data)
    assert len(circuit.components) == 5
    assert circuit.num_branches == 4
    assert circuit.incidence_matrix.shape == (2, 4)
    assert build_incidence_matrix(circuit.components, circuit.node_to_idx).shape == (2, 4)
    assert validate_topology(circuit)["valid"] is True
