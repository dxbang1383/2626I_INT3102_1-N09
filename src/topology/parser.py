"""[TV1] Đọc tệp Netlist JSON và ánh xạ tên nút về chỉ số nguyên liên tục (GND = 0)."""

from pathlib import Path

from .models import CircuitGraph


def parse_netlist(filepath: str | Path) -> CircuitGraph:
    """Đọc tệp Netlist JSON và trả về đối tượng CircuitGraph đã chuẩn hóa.

    TODO (TV1 — Mục 1.2.2):
    1. Đọc JSON từ filepath.
    2. Xác định nút đất (ground, mặc định "GND" hoặc "0") -> gán chỉ số 0.
    3. Gán chỉ số liên tục 1, 2, ..., n-1 cho các nút còn lại.
    4. Tạo danh sách Component và trả về CircuitGraph.
    """
    raise NotImplementedError("TV1 sẽ triển khai parse_netlist()")
