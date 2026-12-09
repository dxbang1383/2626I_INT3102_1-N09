"""[TV1] Lý thuyết đồ thị đại số cho mạng lưới điện có hướng G = (V, E).

Cung cấp các phép toán nền tảng:
- Xây dựng ma trận liên thuộc nút–nhánh rút gọn A ∈ R^((n-1) × b).
- Tính hạng đại số rank(A) kiểm chứng tính liên thông.
- Phân tách cây khung (Spanning Tree) và đồng cây (Co-tree) bằng BFS.
- Kiểm chứng trực giao không gian con Kirchhoff: R(A^T) ⊥ N(A) và Định lý Tellegen hình học.
"""

from collections import deque
from typing import Dict, Final, List, Set, Tuple

import numpy as np
from scipy.linalg import null_space

from ac_analyzer.models import CircuitGraph, Component

PHYSICAL_BRANCH_TYPES: Final[frozenset[str]] = frozenset(
    {"R", "L", "C", "VAC", "IAC", "VCVS", "VCCS", "CCVS", "CCCS"}
)


def is_physical_branch(component: Component) -> bool:
    """Kiểm tra phần tử có phải là nhánh vật lý nối giữa hai nút mạng điện hay không.

    Phần tử hỗ cảm thuần túy (``type == "M"``) chỉ biểu diễn ghép từ giữa hai cuộn cảm
    đã tồn tại nên không sinh thêm cạnh mới trên đồ thị G = (V, E).
    """
    return component.type in PHYSICAL_BRANCH_TYPES


def build_incidence_matrix(
    components: List[Component],
    node_to_idx: Dict[str, int],
) -> np.ndarray:
    r"""Xây dựng ma trận liên thuộc nút–nhánh rút gọn $A \in \mathbb{R}^{(n-1) \times b}$.

    Hàng ứng với nút tham chiếu gốc (chỉ số ``0``) được lược bỏ. Với hàng ``i = idx - 1``
    (ứng với nút ``idx >= 1``) và cột ``j`` (ứng với nhánh vật lý thứ ``j``):

    .. math::
        a_{ij} =
        \begin{cases}
            +1.0 & \text{nếu nhánh } j \text{ đi ra khỏi nút } (i + 1) \text{ (tức } n_{\text{pos}}\text{)}, \\
            -1.0 & \text{nếu nhánh } j \text{ đi vào nút } (i + 1) \text{ (tức } n_{\text{neg}}\text{)}, \\
             0.0 & \text{nếu không liên thuộc hoặc nhánh tự khép kín } (n_{\text{pos}} = n_{\text{neg}}).
        \end{cases}

    Args:
        components: Danh sách phần tử mạch điện (có thể bao gồm phần tử hỗ cảm ``"M"``).
        node_to_idx: Ánh xạ tên nút sang chỉ số nguyên liên tục ``0, 1, ..., n - 1``.

    Returns:
        Ma trận ``np.ndarray`` kiểu ``np.float64`` kích thước ``(n - 1, b)``.

    Raises:
        KeyError: Nếu nút của một nhánh vật lý không tồn tại trong ``node_to_idx``.
    """
    physical_branches = [comp for comp in components if is_physical_branch(comp)]
    n_non_ref = max(0, len(node_to_idx) - 1)
    num_branches = len(physical_branches)

    A = np.zeros((n_non_ref, num_branches), dtype=np.float64)

    for col_idx, comp in enumerate(physical_branches):
        if comp.n_pos not in node_to_idx:
            raise KeyError(
                f"Nút dương '{comp.n_pos}' của phần tử '{comp.id}' chưa được đăng ký trong node_to_idx."
            )
        if comp.n_neg not in node_to_idx:
            raise KeyError(
                f"Nút âm '{comp.n_neg}' của phần tử '{comp.id}' chưa được đăng ký trong node_to_idx."
            )

        pos_idx = node_to_idx[comp.n_pos]
        neg_idx = node_to_idx[comp.n_neg]

        if pos_idx >= 1:
            A[pos_idx - 1, col_idx] += 1.0
        if neg_idx >= 1:
            A[neg_idx - 1, col_idx] -= 1.0

    return A


def compute_incidence_rank(A: np.ndarray) -> int:
    r"""Tính hạng đại số $\operatorname{rank}(A)$ của ma trận liên thuộc rút gọn.

    Với đồ thị mạng điện liên thông có $n$ nút, ma trận liên thuộc rút gọn luôn có đủ hạng hàng:
    $\operatorname{rank}(A) = n - 1$.

    Args:
        A: Ma trận liên thuộc rút gọn 2 chiều kích thước ``(n - 1, b)``.

    Returns:
        Hạng nguyên không âm của ma trận ``A``.

    Raises:
        ValueError: Nếu ``A`` không phải mảng 2 chiều.
    """
    matrix = np.asarray(A, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError(f"Ma trận liên thuộc A phải là mảng 2 chiều, nhận ndim={matrix.ndim}.")
    if matrix.size == 0:
        return 0
    return int(np.linalg.matrix_rank(matrix))


def extract_spanning_tree(circuit: CircuitGraph) -> Tuple[List[str], List[str]]:
    r"""Phân tách các nhánh vật lý của mạch thành Cây khung (Spanning Tree) và Đồng cây (Co-tree).

    Duyệt đồ thị theo chiều rộng (BFS) xuất phát từ ``circuit.reference_node`` trên đa đồ thị
    vô hướng của các nhánh vật lý:
    - Với đồ thị liên thông $n$ đỉnh và $b$ nhánh vật lý, cây khung $T$ chứa đúng $n - 1$ nhánh.
    - Đồng cây $L = E \setminus T$ chứa đúng $\mu = b - (n - 1)$ dây nối (chords/links), xác định
      số chu trình cơ sở độc lập tuyến tính của mạng điện.

    Args:
        circuit: Đối tượng ``CircuitGraph`` đã chuẩn hóa nút.

    Returns:
        Bộ ``(tree_branches, cotree_links)`` gồm danh sách mã ``id`` các nhánh thuộc cây khung
        và danh sách mã ``id`` các dây nối thuộc đồng cây.
    """
    physical_branches = [comp for comp in circuit.components if is_physical_branch(comp)]
    adjacency: Dict[str, List[Tuple[str, int]]] = {node: [] for node in circuit.node_to_idx}

    for edge_idx, comp in enumerate(physical_branches):
        adjacency.setdefault(comp.n_pos, []).append((comp.n_neg, edge_idx))
        adjacency.setdefault(comp.n_neg, []).append((comp.n_pos, edge_idx))

    tree_edge_indices: Set[int] = set()
    if circuit.reference_node in adjacency:
        visited: Set[str] = {circuit.reference_node}
        queue: deque[str] = deque([circuit.reference_node])

        while queue:
            u = queue.popleft()
            for v, edge_idx in adjacency[u]:
                if v not in visited:
                    visited.add(v)
                    tree_edge_indices.add(edge_idx)
                    queue.append(v)

    tree_branches = [
        comp.id for idx, comp in enumerate(physical_branches) if idx in tree_edge_indices
    ]
    cotree_links = [
        comp.id for idx, comp in enumerate(physical_branches) if idx not in tree_edge_indices
    ]
    return tree_branches, cotree_links


def verify_kirchhoff_orthogonality(A: np.ndarray, tol: float = 1e-12) -> Dict[str, float]:
    r"""Kiểm chứng tính trực giao giữa không gian điện áp KVL và không gian dòng điện KCL.

    Theo Định lý cơ bản của Đại số Tuyến tính áp dụng cho ma trận liên thuộc $A \in \mathbb{R}^{(n-1)\times b}$:
    - Không gian dòng nhánh thỏa mãn KCL ($A\mathbf{i} = \mathbf{0}$) chính là hạt nhân $\mathcal{N}(A)$
      với số chiều $\operatorname{nullity}(A) = b - \operatorname{rank}(A)$.
    - Không gian điện áp nhánh thỏa mãn KVL ($\mathbf{v} = A^T \mathbf{e}$) chính là không gian cột
      $\mathcal{C}(A^T) = \mathcal{R}(A)$.
    - Hai không gian con này bù trực giao: $\mathcal{R}(A) \perp \mathcal{N}(A)$, kéo theo
      $\|A N\|_\infty = 0$ (với các cột của $N$ là cơ sở trực chuẩn của $\mathcal{N}(A)$) và
      Định lý Tellegen hình học $|\mathbf{v}^T \mathbf{i}| = |(A^T \mathbf{e})^T (N \boldsymbol{\alpha})| = 0$.

    Args:
        A: Ma trận liên thuộc rút gọn kích thước ``(n - 1, b)``.
        tol: Ngưỡng dung sai số dấu phẩy động (mặc định ``1e-12``).

    Returns:
        Từ điển chứa ``nullity``, ``rank``, ``orthogonality_error`` ($\max |(A^T)^T N|$ / $\|AN\|_\infty$)
        và ``tellegen_geometric_error`` ($|\mathbf{v}^T \mathbf{i}|$ với seed cố định).

    Raises:
        ValueError: Nếu ``A`` không phải mảng 2 chiều hoặc ``tol <= 0``.
    """
    if tol <= 0.0:
        raise ValueError(f"Ngưỡng dung sai tol phải dương, nhận: {tol}.")

    matrix = np.asarray(A, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError(f"Ma trận liên thuộc A phải là mảng 2 chiều, nhận ndim={matrix.ndim}.")

    rank = compute_incidence_rank(matrix)
    basis_null = null_space(matrix)
    nullity = int(basis_null.shape[1])

    if basis_null.size == 0:
        orthogonality_error = 0.0
        tellegen_geometric_error = 0.0
    else:
        residual_matrix = (matrix.T).T @ basis_null  # (A^T)^T N = A N
        orthogonality_error = float(np.max(np.abs(residual_matrix)))
        inf_norm_error = float(np.linalg.norm(residual_matrix, ord=np.inf))
        orthogonality_error = max(orthogonality_error, inf_norm_error)

        rng = np.random.default_rng(seed=2026)
        node_potentials = rng.standard_normal(matrix.shape[0])
        branch_voltages = matrix.T @ node_potentials  # v = A^T e ∈ R(A)

        loop_weights = rng.standard_normal(nullity)
        branch_currents = basis_null @ loop_weights  # i = N α ∈ N(A)

        tellegen_geometric_error = float(abs(np.dot(branch_voltages, branch_currents)))

    if orthogonality_error > tol or tellegen_geometric_error > tol:
        raise RuntimeError(
            f"Sai số trực giao Kirchhoff vượt ngưỡng tol={tol}: "
            f"orthogonality_error={orthogonality_error:.3e}, "
            f"tellegen_geometric_error={tellegen_geometric_error:.3e}."
        )

    return {
        "nullity": nullity,
        "rank": rank,
        "orthogonality_error": orthogonality_error,
        "tellegen_geometric_error": tellegen_geometric_error,
    }


__all__ = [
    "PHYSICAL_BRANCH_TYPES",
    "is_physical_branch",
    "build_incidence_matrix",
    "compute_incidence_rank",
    "extract_spanning_tree",
    "verify_kirchhoff_orthogonality",
]
