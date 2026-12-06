"""[TV1] Bộ kiểm thử đơn vị cho Netlist Parser, Ma trận A và Kiểm định Tô-pô."""

from pathlib import Path
import pytest

from src.topology import build_incidence_matrix, parse_netlist, validate_topology

SAMPLE_NETLIST = Path("benchmarks/rlc_4node_sample.json")


@pytest.mark.skip(reason="Bỏ dòng này sau khi TV1 triển khai parse_netlist()")
def test_parse_sample_netlist():
    circuit = parse_netlist(SAMPLE_NETLIST)
    assert circuit.node_to_idx["GND"] == 0
    assert circuit.num_nodes == 4
    assert circuit.num_unknown_nodes == 3
    assert len(circuit.components) == 6


@pytest.mark.skip(reason="Bỏ dòng này sau khi TV1 triển khai build_incidence_matrix()")
def test_incidence_matrix_shape():
    circuit = parse_netlist(SAMPLE_NETLIST)
    A = build_incidence_matrix(circuit)
    assert A.shape == (3, 6)


@pytest.mark.skip(reason="Bỏ dòng này sau khi TV1 triển khai validate_topology()")
def test_validate_valid_circuit():
    circuit = parse_netlist(SAMPLE_NETLIST)
    errors = validate_topology(circuit)
    assert errors == []
