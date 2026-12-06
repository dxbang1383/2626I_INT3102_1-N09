"""[TV2] Đóng dấu (Complex Stamping) và lắp ráp hệ phương trình Complex MNA."""

import numpy as np

from src.topology.models import CircuitGraph


def build_mna(
    circuit: CircuitGraph,
    omega: float,
    sparse: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Lắp ráp ma trận hệ thống phức M(jω) và vector kích thích b(jω).

    Trả về: (M, b) với kiểu phần tử np.complex128.
    """
    raise NotImplementedError("TV2 sẽ triển khai build_mna()")
