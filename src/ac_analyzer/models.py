"""Giao ước cấu trúc dữ liệu trung tâm cho bài toán phân tích mạng lưới điện xoay chiều.

Quy ước toàn cục:
- Hệ đơn vị SI chuẩn:
  + Điện trở R: Ohm (Ω)
  + Điện cảm L, Hỗ cảm M: Henry (H)
  + Điện dung C: Farad (F)
  + Tần số f: Hertz (Hz); tần số góc ω = 2πf: rad/s
  + Điện áp V, Dòng điện I: Giá trị hiệu dụng (Volt RMS, Ampere RMS)
  + Góc pha: Độ (deg) ở dữ liệu đầu vào; radian / số phức ở bước tính toán
  + Công suất: P (W), Q (var), |S| (VA)
- Số phức chuẩn Python `complex` / NumPy `np.complex128` với đơn vị ảo `1j`.
"""

from dataclasses import dataclass
from typing import Dict, Final, List, Optional, Union

import numpy as np
from scipy.sparse import csc_matrix

VALID_COMPONENT_TYPES: Final[frozenset[str]] = frozenset(
    {"R", "L", "C", "VAC", "IAC", "VCVS", "VCCS", "CCVS", "CCCS", "M"}
)
VALID_SWEEP_SCALES: Final[frozenset[str]] = frozenset({"log", "linear"})


@dataclass
class Component:
    """Phần tử mạch điện hai cực hoặc phần tử ghép hỗ cảm có hướng từ `n_pos` sang `n_neg`."""

    id: str
    type: str
    n_pos: str
    n_neg: str
    value: float = 0.0
    magnitude: float = 0.0
    phase_deg: float = 0.0
    ctrl_pos: Optional[str] = None
    ctrl_neg: Optional[str] = None
    ctrl_branch: Optional[str] = None
    coupled_branch: Optional[str] = None

    @property
    def phasor(self) -> complex:
        """Biểu diễn Phasor hiệu dụng phức: magnitude * exp(j * deg2rad(phase_deg))."""
        return complex(self.magnitude * np.exp(1j * np.deg2rad(self.phase_deg)))


@dataclass
class SweepConfig:
    """Cấu hình quét đáp ứng tần số (AC Frequency Sweep)."""

    f_start_hz: float
    f_stop_hz: float
    points: int
    scale: str
    input_node: str
    output_node: str


@dataclass
class CircuitGraph:
    """Biểu diễn tô-pô mạng lưới điện đã chuẩn hóa chỉ số nút và ma trận liên thuộc rút gọn."""

    name: str
    frequency_hz: float
    reference_node: str
    components: List[Component]
    node_to_idx: Dict[str, int]
    idx_to_node: Dict[int, str]
    incidence_matrix: np.ndarray

    def __post_init__(self) -> None:
        if self.reference_node not in self.node_to_idx or self.node_to_idx[self.reference_node] != 0:
            raise ValueError(
                f"Nút tham chiếu '{self.reference_node}' bắt buộc phải ánh xạ về chỉ số 0 trong node_to_idx."
            )
        self.incidence_matrix = np.asarray(self.incidence_matrix, dtype=np.float64)

    @property
    def num_nodes(self) -> int:
        """Tổng số nút của mạng điện (bao gồm cả nút tham chiếu GND)."""
        return len(self.node_to_idx)

    @property
    def num_non_ref_nodes(self) -> int:
        """Số nút ẩn độc lập không tính nút tham chiếu (n - 1)."""
        return max(0, len(self.node_to_idx) - 1)

    @property
    def num_branches(self) -> int:
        """Tổng số nhánh vật lý trong danh sách linh kiện (b, không tính phần tử ghép hỗ cảm M)."""
        return sum(1 for comp in self.components if comp.type != "M")


@dataclass
class MNASystem:
    """Hệ phương trình đại số tuyến tính phức M(jω) * x = rhs(jω) tại tần số góc ω."""

    omega: float
    matrix: Union[np.ndarray, csc_matrix]
    rhs: np.ndarray
    num_nodes: int
    branch_var_names: List[str]


@dataclass
class SolutionState:
    """Nghiệm xác lập điều hòa và các chỉ số chẩn đoán giải tích số tại tần số góc ω."""

    omega: float
    node_voltages: Dict[str, complex]
    branch_currents: Dict[str, complex]
    raw_solution: np.ndarray
    condition_number: float
    relative_residual: float
    solve_time_ms: float


@dataclass
class BranchPower:
    """Phân bố điện áp, dòng điện và công suất phức trên một nhánh linh kiện."""

    component_id: str
    component_type: str
    voltage: complex
    current: complex
    complex_power: complex
    active_power_w: float
    reactive_power_var: float
    apparent_power_va: float
    power_factor: float


@dataclass
class PowerReport:
    """Báo cáo tổng hợp cân bằng công suất toàn mạch và sai số Định lý Tellegen."""

    frequency_hz: float
    branches: List[BranchPower]
    total_active_generated_w: float
    total_active_consumed_w: float
    total_complex_sum: complex
    tellegen_error: float


@dataclass
class SweepResult:
    """Kết quả quét tần số AC Sweep phục vụ phân tích hàm truyền và vẽ biểu đồ Bode."""

    frequencies_hz: np.ndarray
    omega_rad_s: np.ndarray
    transfer_function: np.ndarray
    gain_db: np.ndarray
    phase_deg_unwrapped: np.ndarray
    condition_numbers: np.ndarray
    input_node: str
    output_node: str


__all__ = [
    "VALID_COMPONENT_TYPES",
    "VALID_SWEEP_SCALES",
    "Component",
    "SweepConfig",
    "CircuitGraph",
    "MNASystem",
    "SolutionState",
    "BranchPower",
    "PowerReport",
    "SweepResult",
]
