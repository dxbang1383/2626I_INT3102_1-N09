"""[TV2] Kiểm thử phasor cực đại và hệ MNA AC theo exp(jωt)."""

from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import isspmatrix_csc
from scipy.sparse.linalg import spsolve

from src.mna import build_mna, component_admittance, to_phasor
from src.topology import parse_netlist, parse_netlist_dict
from src.topology.models import CircuitGraph, Component


# Các ca nhỏ, hệ có điều kiện tốt; atol dung nạp sai số lượng giác gần 0.
RTOL = 1e-12
ATOL = 1e-12


def make_circuit(components, num_nodes=3):
    names = {"GND": 0, **{f"N{i}": i for i in range(1, num_nodes)}}
    return CircuitGraph("tv2", 50.0, names, {v: k for k, v in names.items()}, components)


def dense_matrix(M, b, size, sparse):
    assert M.shape == (size, size)
    assert M.dtype == np.dtype(np.complex128)
    assert isinstance(b, np.ndarray)
    assert b.shape == (size,)
    assert b.dtype == np.dtype(np.complex128)
    if sparse:
        assert isspmatrix_csc(M)
        return M.toarray()
    assert isinstance(M, np.ndarray)
    return M


@pytest.mark.parametrize(
    "amplitude, phase, expected",
    [(10, 0, 10 + 0j), (10, 90, 10j), (2, -90, -2j),
     (4, 180, -4 + 0j), (2, 30, np.sqrt(3) + 1j), (0, 37, 0j)],
)
def test_phasor_peak_amplitude(amplitude, phase, expected):
    result = to_phasor(amplitude, phase)
    assert isinstance(result, complex)
    np.testing.assert_allclose(result, expected, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize(
    "kind, value, expected", [("R", 4, 0.25 + 0j), ("L", 0.5, -1j), ("C", 0.25, 0.5j)]
)
def test_component_admittance(kind, value, expected):
    result = component_admittance(Component("X", kind, 1, 0, value=value), 2.0)
    assert isinstance(result, complex)
    np.testing.assert_allclose(result, expected, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("kind", ["R", "L", "C"])
@pytest.mark.parametrize("value", [0, -1, np.nan, np.inf, -np.inf])
def test_invalid_passive_value(kind, value):
    with pytest.raises(ValueError):
        component_admittance(Component("X", kind, 1, 0, value=value), 2.0)


@pytest.mark.parametrize("kind", ["V", "I", "D"])
def test_admittance_rejects_non_passive_components(kind):
    with pytest.raises(ValueError):
        component_admittance(Component("X", kind, 1, 0, value=1), 2.0)


@pytest.mark.parametrize("omega", [0, -1, np.nan, np.inf, -np.inf])
def test_invalid_ac_frequency(omega):
    with pytest.raises(ValueError):
        component_admittance(Component("R1", "R", 1, 0, value=1), omega)
    # Builder cũng phải kiểm tra omega khi mạch chỉ chứa nguồn.
    circuit = make_circuit([Component("V1", "V", 1, 0, amplitude=1)], num_nodes=2)
    with pytest.raises(ValueError):
        build_mna(circuit, omega)


@pytest.mark.parametrize("sparse", [False, True])
def test_hand_derived_rlc_matrix_with_phased_sources(sparse):
    circuit = make_circuit([
        Component("R1", "R", 1, 0, value=2),
        Component("R2", "R", 2, 0, value=4),
        Component("R12", "R", 1, 2, value=8),
        Component("L1", "L", 2, 0, value=0.5),
        Component("C1", "C", 1, 0, value=0.25),
        Component("V1", "V", 1, 2, amplitude=10, phase_deg=90),
        Component("I1", "I", 1, 2, amplitude=2, phase_deg=30),
    ])
    # omega=2: Y_R1=1/2, Y_R2=1/4, Y_R12=1/8, Y_L=-j, Y_C=j/2.
    # Thứ tự x=[V1,V2,I_V1]; B=[1,-1].T, E=10j, I=sqrt(3)+j.
    expected_M = np.array([
        [0.625 + 0.5j, -0.125, 1],
        [-0.125, 0.375 - 1j, -1],
        [1, -1, 0],
    ], dtype=np.complex128)
    expected_b = np.array([-np.sqrt(3) - 1j, np.sqrt(3) + 1j, 10j])
    M, b = build_mna(circuit, 2.0, sparse=sparse)
    actual_M = dense_matrix(M, b, 3, sparse)
    np.testing.assert_allclose(actual_M, expected_M, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(b, expected_b, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("sparse", [False, True])
def test_project_sample_against_hand_derived_matrix(sparse):
    sample = Path(__file__).resolve().parents[1] / "benchmarks" / "rlc_4node_sample.json"
    circuit = parse_netlist(sample)
    assert circuit.frequency_hz == 50.0
    assert [circuit.idx_to_node[i] for i in range(4)] == ["GND", "N1", "N2", "N3"]
    # omega=100*pi; x=[V_N1,V_N2,V_N3,I_V1].
    # R1=10, R2=20, R3=25 => 0.1, 0.05, 0.04 S.
    y_l = -1j / (5 * np.pi)  # L1=0.05 H, nối N2-N3.
    y_c = 1j * np.pi / 100  # C1=0.0001 F, nối N3-GND.
    expected_M = np.array([
        [0.1, -0.1, 0, 1],
        [-0.1, 0.15 + y_l, -y_l, 0],
        [0, -y_l, 0.04 + y_l + y_c, 0],
        [1, 0, 0, 0],
    ], dtype=np.complex128)
    M, b = build_mna(circuit, 100 * np.pi, sparse=sparse)
    actual_M = dense_matrix(M, b, 4, sparse)
    np.testing.assert_allclose(actual_M, expected_M, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(b, [0, 0, 0, 100], rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("sparse", [False, True])
def test_voltage_source_between_non_ground_nodes_unique_solution(sparse):
    circuit = make_circuit([
        Component("R1", "R", 1, 0, value=2),
        Component("R2", "R", 2, 0, value=4),
        Component("V1", "V", 1, 2, amplitude=6, phase_deg=90),
    ])
    M, b = build_mna(circuit, 2.0, sparse=sparse)
    # V1-V2=6j và V1/2+V2/4=0 => V1=2j, V2=-4j, I_V1=-j.
    solution = spsolve(M, b) if sparse else np.linalg.solve(M, b)
    np.testing.assert_allclose(solution, [2j, -4j, -1j], rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("sparse", [False, True])
def test_voltage_source_order_and_reversed_ground_terminal(sparse):
    circuit = make_circuit([
        Component("Vz", "V", 1, 0, amplitude=4, phase_deg=180),
        Component("R1", "R", 1, 0, value=4),
        Component("Va", "V", 0, 2, amplitude=2, phase_deg=-90),
        Component("R2", "R", 2, 0, value=2),
    ])
    M, b = build_mna(circuit, 2.0, sparse=sparse)
    actual_M = dense_matrix(M, b, 4, sparse)
    expected_M = np.array([
        [0.25, 0, 1, 0],
        [0, 0.5, 0, -1],
        [1, 0, 0, 0],
        [0, -1, 0, 0],
    ], dtype=np.complex128)
    np.testing.assert_allclose(actual_M, expected_M, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(b, [0, 0, -4, -2j], rtol=RTOL, atol=ATOL)
    solution = spsolve(M, b) if sparse else np.linalg.solve(M, b)
    np.testing.assert_allclose(solution, [-4, 2j, 1, 1j], rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("sparse", [False, True])
def test_current_sources_ground_signs_and_no_voltage_sources(sparse):
    # Kiểm tra tích hợp TV1 -> TV2 bằng parser thật.
    circuit = parse_netlist_dict({"components": [
        {"id": "R1", "type": "R", "node_pos": "N1", "node_neg": "GND", "value": 2},
        {"id": "R2", "type": "R", "node_pos": "N2", "node_neg": "GND", "value": 4},
        {"id": "I1", "type": "I", "node_pos": "GND", "node_neg": "N1",
         "amplitude": 2, "phase_deg": 90},
        {"id": "I2", "type": "I", "node_pos": "N2", "node_neg": "GND",
         "amplitude": 3, "phase_deg": -90},
    ]})
    M, b = build_mna(circuit, 2.0, sparse=sparse)
    actual_M = dense_matrix(M, b, 2, sparse)
    np.testing.assert_allclose(actual_M, [[0.5, 0], [0, 0.25]], rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(b, [2j, 3j], rtol=RTOL, atol=ATOL)
    solution = spsolve(M, b) if sparse else np.linalg.solve(M, b)
    np.testing.assert_allclose(solution, [4j, 12j], rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("sparse", [False, True])
def test_parallel_branches_accumulate(sparse):
    circuit = make_circuit([
        Component("R1", "R", 1, 2, value=2),
        Component("R2", "R", 1, 2, value=4),
        Component("R0", "R", 0, 1, value=1),
    ])
    M, b = build_mna(circuit, 2.0, sparse=sparse)
    actual_M = dense_matrix(M, b, 2, sparse)
    np.testing.assert_allclose(actual_M, [[1.75, -0.75], [-0.75, 0.75]], rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(b, [0, 0], rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("sparse", [False, True])
def test_assembly_does_not_require_invertibility_at_resonance(sparse):
    # Hai nhánh LC liên thông về đất nhưng Y_L+Y_C=0 tại omega=2.
    circuit = make_circuit([
        Component("L1", "L", 1, 0, value=0.5),
        Component("C1", "C", 1, 0, value=0.5),
    ], num_nodes=2)
    M, b = build_mna(circuit, 2.0, sparse=sparse)
    actual_M = dense_matrix(M, b, 1, sparse)
    np.testing.assert_allclose(actual_M, [[0]], rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(b, [0], rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("sparse", [False, True])
def test_empty_system(sparse):
    M, b = build_mna(make_circuit([], num_nodes=1), 2.0, sparse=sparse)
    dense_matrix(M, b, 0, sparse)


def test_builder_rejects_unknown_component_type():
    circuit = make_circuit([Component("D1", "D", 1, 0)])
    with pytest.raises(ValueError):
        build_mna(circuit, 2.0)


@pytest.mark.parametrize("node", [-1, 3])
def test_builder_rejects_out_of_range_node(node):
    circuit = make_circuit([Component("R1", "R", node, 0, value=1)])
    with pytest.raises(ValueError):
        build_mna(circuit, 2.0)
