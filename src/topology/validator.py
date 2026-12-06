"""[TV1] Lập ma trận liên thuộc rút gọn A và kiểm định dị biệt tô-pô (BFS/DFS)."""

import numpy as np

from .models import CircuitGraph


def build_incidence_matrix(circuit: CircuitGraph) -> np.ndarray:
    """Xây dựng ma trận liên thuộc nút-nhánh rút gọn A ∈ R^((n-1) x b).

    Quy ước:
        a[i, j] = +1 nếu nhánh j đi ra khỏi nút (i+1)
        a[i, j] = -1 nếu nhánh j đi vào nút (i+1)
        a[i, j] =  0 nếu nhánh j không nối với nút (i+1)

    TODO (TV1 — Mục 1.1.2): Triển khai dựng ma trận A từ circuit.components.
    """
    raise NotImplementedError("TV1 sẽ triển khai build_incidence_matrix()")


def validate_topology(circuit: CircuitGraph) -> list[str]:
    """Kiểm tra tính hợp lệ tô-pô của mạch điện trước khi lập hệ MNA.

    Trả về danh sách thông báo lỗi (danh sách rỗng = mạch hợp lệ).

    TODO (TV1 — Mục 1.3):
    1. (1.3.1) BFS/DFS từ GND (0) phát hiện nút cô lập (floating nodes).
    2. (1.3.2) Phát hiện vòng kín chỉ gồm nguồn áp lý tưởng (vi phạm KVL).
    3. (1.3.3) Phát hiện tập cắt chỉ gồm nguồn dòng lý tưởng (vi phạm KCL).
    """
    raise NotImplementedError("TV1 sẽ triển khai validate_topology()")
