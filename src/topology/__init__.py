"""[TV1] Mô-đun Tô-pô mạch điện: dữ liệu đồ thị, Netlist Parser và kiểm định dị biệt."""

from .models import CircuitGraph, Component
from .parser import parse_netlist, parse_netlist_dict
from .validator import (
    build_incidence_matrix,
    check_incidence_rank,
    find_spanning_tree,
    validate_topology,
)

__all__ = [
    "Component",
    "CircuitGraph",
    "parse_netlist",
    "parse_netlist_dict",
    "validate_topology",
    "build_incidence_matrix",
    "check_incidence_rank",
    "find_spanning_tree",
]
