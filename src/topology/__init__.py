"""[TV1] Mô-đun Tô-pô mạch điện: dữ liệu đồ thị, Netlist Parser và kiểm định dị biệt."""

from .models import Component, CircuitGraph
from .parser import parse_netlist
from .validator import build_incidence_matrix, validate_topology

__all__ = [
    "Component",
    "CircuitGraph",
    "parse_netlist",
    "validate_topology",
    "build_incidence_matrix",
]
