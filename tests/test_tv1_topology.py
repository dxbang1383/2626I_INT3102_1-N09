"""[TV1] Bộ kiểm thử đơn vị cho Netlist Parser, Ma trận A và Kiểm định Tô-pô."""

from pathlib import Path

import numpy as np
import pytest

from src.topology import (
    build_incidence_matrix,
    check_incidence_rank,
    find_spanning_tree,
    parse_netlist,
    parse_netlist_dict,
    validate_topology,
)

SAMPLE_NETLIST = Path("benchmarks/rlc_4node_sample.json")


def test_parse_sample_netlist():
    circuit = parse_netlist(SAMPLE_NETLIST)
    assert circuit.name == "rlc_4node_sample"
    assert circuit.frequency_hz == 50.0
    assert circuit.node_to_idx["GND"] == 0
    assert circuit.num_nodes == 4
    assert circuit.num_unknown_nodes == 3
    assert len(circuit.components) == 6
    assert len(circuit.voltage_sources) == 1


def test_incidence_matrix_and_rank():
    circuit = parse_netlist(SAMPLE_NETLIST)
    A = build_incidence_matrix(circuit)
    assert A.shape == (3, 6)

    # Nhánh V1 (N1 -> GND): N1 là +1, các nút khác 0
    assert A[circuit.node_to_idx["N1"] - 1, 0] == 1.0
    # Nhánh R1 (N1 -> N2): N1 là +1, N2 là -1
    assert A[circuit.node_to_idx["N1"] - 1, 1] == 1.0
    assert A[circuit.node_to_idx["N2"] - 1, 1] == -1.0

    # Đồ thị liên thông phải có rank(A) == n - 1
    rank_a, n_unknown = check_incidence_rank(circuit)
    assert rank_a == n_unknown == 3


def test_spanning_tree_and_cotree():
    circuit = parse_netlist(SAMPLE_NETLIST)
    tree, cotree = find_spanning_tree(circuit)
    # Cây khung có n - 1 = 3 nhánh; đồng cây có b - (n - 1) = 3 nhánh
    assert len(tree) == circuit.num_unknown_nodes == 3
    assert len(cotree) == len(circuit.components) - circuit.num_unknown_nodes == 3


def test_validate_valid_circuit():
    circuit = parse_netlist(SAMPLE_NETLIST)
    errors = validate_topology(circuit)
    assert errors == []


def test_detect_floating_nodes():
    data = {
        "name": "floating_test",
        "frequency_hz": 50.0,
        "components": [
            {"id": "V1", "type": "V", "node_pos": "N1", "node_neg": "GND", "amplitude": 10.0},
            {"id": "R1", "type": "R", "node_pos": "N1", "node_neg": "GND", "value": 10.0},
            # Cụm N2 - N3 bị cô lập hoàn toàn khỏi GND
            {"id": "R2", "type": "R", "node_pos": "N2", "node_neg": "N3", "value": 5.0},
        ],
    }
    circuit = parse_netlist_dict(data)
    errors = validate_topology(circuit)
    assert any("1.3.1" in e and "N2" in e and "N3" in e for e in errors)


def test_detect_voltage_source_loop():
    data = {
        "name": "v_loop_test",
        "frequency_hz": 50.0,
        "components": [
            {"id": "V1", "type": "V", "node_pos": "N1", "node_neg": "GND", "amplitude": 10.0},
            {"id": "V2", "type": "V", "node_pos": "N2", "node_neg": "N1", "amplitude": 5.0},
            # V3 khép kín tam giác nguồn áp GND -> N1 -> N2 -> GND
            {"id": "V3", "type": "V", "node_pos": "N2", "node_neg": "GND", "amplitude": 12.0},
        ],
    }
    circuit = parse_netlist_dict(data)
    errors = validate_topology(circuit)
    assert any("1.3.2" in e for e in errors)


def test_detect_current_source_cutset():
    data = {
        "name": "i_cutset_test",
        "frequency_hz": 50.0,
        "components": [
            {"id": "V1", "type": "V", "node_pos": "N1", "node_neg": "GND", "amplitude": 10.0},
            # N2 chỉ nối với mạch qua duy nhất nguồn dòng I1 (tập cắt nguồn dòng)
            {"id": "I1", "type": "I", "node_pos": "N1", "node_neg": "N2", "amplitude": 2.0},
        ],
    }
    circuit = parse_netlist_dict(data)
    errors = validate_topology(circuit)
    assert any("1.3.3" in e and "N2" in e for e in errors)


def test_invalid_netlist_raises_value_error():
    bad_data = {
        "name": "bad_resistor",
        "components": [
            {"id": "R1", "type": "R", "node_pos": "N1", "node_neg": "GND", "value": -5.0},
        ],
    }
    with pytest.raises(ValueError):
        parse_netlist_dict(bad_data)
