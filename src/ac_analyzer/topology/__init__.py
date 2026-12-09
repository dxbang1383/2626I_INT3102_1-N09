"""[TV1] Mô-đun Hình học Tô-pô, Đọc mạch Netlist JSON và Kiểm định Dị biệt Mạng điện."""

from .incidence import (
    PHYSICAL_BRANCH_TYPES,
    build_incidence_matrix,
    compute_incidence_rank,
    extract_spanning_tree,
    is_physical_branch,
    verify_kirchhoff_orthogonality,
)
from .netlist_parser import parse_circuit_dict, parse_netlist
from .validator import (
    IDEAL_CURRENT_SOURCE_TYPES,
    IDEAL_VOLTAGE_SOURCE_TYPES,
    CurrentSourceCutsetError,
    FloatingNodeError,
    SelfLoopError,
    TopologyError,
    VoltageSourceLoopError,
    validate_topology,
)

__all__ = [
    "PHYSICAL_BRANCH_TYPES",
    "IDEAL_VOLTAGE_SOURCE_TYPES",
    "IDEAL_CURRENT_SOURCE_TYPES",
    "is_physical_branch",
    "build_incidence_matrix",
    "compute_incidence_rank",
    "extract_spanning_tree",
    "verify_kirchhoff_orthogonality",
    "parse_circuit_dict",
    "parse_netlist",
    "TopologyError",
    "SelfLoopError",
    "FloatingNodeError",
    "VoltageSourceLoopError",
    "CurrentSourceCutsetError",
    "validate_topology",
]
