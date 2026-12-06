"""[TV1] Định nghĩa cấu trúc dữ liệu chuẩn cho linh kiện và đồ thị mạch điện."""

from dataclasses import dataclass, field


@dataclass
class Component:
    """Một nhánh linh kiện có hướng (từ node_pos -> node_neg)."""

    id: str
    type: str  # "R", "L", "C", "V", "I"
    node_pos: int  # Chỉ số nút nguyên (0 = GND)
    node_neg: int  # Chỉ số nút nguyên (0 = GND)
    value: float = 0.0  # Giá trị R (Ohm), L (H), C (F)
    amplitude: float = 0.0  # Biên độ nguồn AC (V hoặc A)
    phase_deg: float = 0.0  # Góc pha ban đầu (độ)


@dataclass
class CircuitGraph:
    """Biểu diễn đồ thị mạch điện sau khi chuẩn hóa chỉ số nút."""

    name: str
    frequency_hz: float
    node_to_idx: dict[str, int]  # Ánh xạ tên nút -> chỉ số (GND -> 0)
    idx_to_node: dict[int, str]  # Ánh xạ ngược chỉ số -> tên nút
    components: list[Component] = field(default_factory=list)

    @property
    def num_nodes(self) -> int:
        """Tổng số nút bao gồm cả nút đất (GND)."""
        return len(self.node_to_idx)

    @property
    def num_unknown_nodes(self) -> int:
        """Số nút ẩn (n - 1, không tính GND)."""
        return max(0, self.num_nodes - 1)

    @property
    def voltage_sources(self) -> list[Component]:
        """Danh sách các nhánh nguồn áp lý tưởng (phục vụ mở rộng MNA)."""
        return [c for c in self.components if c.type == "V"]
