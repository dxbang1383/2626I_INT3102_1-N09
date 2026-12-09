r"""[TV2] Trình lắp ráp hệ phương trình Complex MNA và khảo sát tính chất đại số ma trận.

Lắp ráp hệ đại số tuyến tính khối trên trường số phức C tại tần số góc ω > 0:

.. math::
    M(j\omega) \mathbf{x}(j\omega) =
    \begin{bmatrix}
        G(j\omega) & B \\
        C & D(j\omega)
    \end{bmatrix}
    \begin{bmatrix}
        \dot{\mathbf{V}}_n \\
        \dot{\mathbf{I}}_B
    \end{bmatrix}
    =
    \begin{bmatrix}
        \dot{\mathbf{I}}_s \\
        \dot{\mathbf{E}}_s
    \end{bmatrix}
"""

import math
from typing import Any, Dict, Final, List, Optional, Set

import numpy as np
from scipy.sparse import issparse

from ac_analyzer.models import CircuitGraph, Component, MNASystem
from ac_analyzer.mna.impedance import (
    component_admittance,
    component_impedance,
    validate_mutual_coupling,
)
from ac_analyzer.mna.stamps import (
    MatrixAccumulator,
    stamp_admittance,
    stamp_cccs,
    stamp_ccvs,
    stamp_current_source,
    stamp_impedance_branch,
    stamp_mutual_inductance,
    stamp_vccs,
    stamp_vcvs,
    stamp_voltage_source,
)

VOLTAGE_DEFINED_TYPES: Final[frozenset[str]] = frozenset({"VAC", "VCVS", "CCVS"})
PASSIVE_PROMOTABLE_TYPES: Final[frozenset[str]] = frozenset({"R", "L", "C"})


def _mna_node_index(circuit: CircuitGraph, node_name: str, context: str) -> Optional[int]:
    """Ánh xạ tên nút sang chỉ số hàng/cột MNA (``None`` cho nút gốc GND, ``0 .. n-2`` cho nút ẩn)."""
    if node_name not in circuit.node_to_idx:
        raise ValueError(
            f"Nút '{node_name}' được tham chiếu bởi {context} không tồn tại trong đồ thị mạch."
        )
    idx = circuit.node_to_idx[node_name]
    return None if idx == 0 else idx - 1


def _identify_extended_branches(
    circuit: CircuitGraph,
    comp_by_id: Dict[str, Component],
) -> List[Component]:
    """Xác định danh sách các phần tử cần cấp phát biến dòng mở rộng (giữ nguyên thứ tự khai báo)."""
    needs_current_var: Set[str] = set()

    # 1. Mọi nguồn áp độc lập và phụ thuộc đều bắt buộc có biến dòng mở rộng
    for comp in circuit.components:
        if comp.type in VOLTAGE_DEFINED_TYPES:
            needs_current_var.add(comp.id)

    # 2. Xác thực phần tử hỗ cảm M và nâng cấp cặp cuộn cảm (L1, L2) thành nhánh biến dòng mở rộng
    for comp in circuit.components:
        if comp.type != "M":
            continue
        if not comp.ctrl_branch or not comp.coupled_branch:
            raise ValueError(
                f"Phần tử hỗ cảm '{comp.id}' bắt buộc khai báo cả 'ctrl_branch' và 'coupled_branch'."
            )
        if comp.ctrl_branch == comp.coupled_branch:
            raise ValueError(
                f"Phần tử hỗ cảm '{comp.id}' không thể ghép một cuộn dây với chính nó ('{comp.ctrl_branch}')."
            )
        if comp.ctrl_branch not in comp_by_id:
            raise ValueError(
                f"Phần tử hỗ cảm '{comp.id}' tham chiếu 'ctrl_branch' không tồn tại: '{comp.ctrl_branch}'."
            )
        if comp.coupled_branch not in comp_by_id:
            raise ValueError(
                f"Phần tử hỗ cảm '{comp.id}' tham chiếu 'coupled_branch' không tồn tại: '{comp.coupled_branch}'."
            )

        l1_comp = comp_by_id[comp.ctrl_branch]
        l2_comp = comp_by_id[comp.coupled_branch]
        if l1_comp.type != "L" or l2_comp.type != "L":
            raise ValueError(
                f"Phần tử hỗ cảm '{comp.id}' chỉ được phép ghép hai cuộn cảm loại 'L', "
                f"nhận: '{l1_comp.id}' ({l1_comp.type}) và '{l2_comp.id}' ({l2_comp.type})."
            )

        validate_mutual_coupling(l1_comp.value, l2_comp.value, comp.value)
        needs_current_var.add(l1_comp.id)
        needs_current_var.add(l2_comp.id)

    # 3. Xác thực nhánh điều khiển dòng ctrl_branch cho CCCS / CCVS và nâng cấp phần tử thụ động nếu cần
    for comp in circuit.components:
        if comp.type not in {"CCCS", "CCVS"}:
            continue
        if not comp.ctrl_branch:
            raise ValueError(
                f"Nguồn phụ thuộc dòng '{comp.id}' ({comp.type}) thiếu trường bắt buộc 'ctrl_branch'."
            )
        if comp.ctrl_branch not in comp_by_id:
            raise ValueError(
                f"Nguồn phụ thuộc dòng '{comp.id}' ({comp.type}) tham chiếu 'ctrl_branch' "
                f"không tồn tại: '{comp.ctrl_branch}'."
            )
        if comp.ctrl_branch == comp.id:
            raise ValueError(
                f"Nguồn phụ thuộc dòng '{comp.id}' ({comp.type}) không thể tự điều khiển chính nó."
            )

        target = comp_by_id[comp.ctrl_branch]
        if target.type in VOLTAGE_DEFINED_TYPES or target.type in PASSIVE_PROMOTABLE_TYPES:
            needs_current_var.add(target.id)
        else:
            raise ValueError(
                f"Nguồn '{comp.id}' ({comp.type}) có 'ctrl_branch' trỏ tới '{target.id}' loại '{target.type}' "
                "không hỗ trợ biến dòng MNA trực tiếp (hãy dùng nhánh thụ động R/L/C hoặc nguồn áp 0V làm nhánh đo dòng)."
            )

    return [comp for comp in circuit.components if comp.id in needs_current_var]


def build_mna(
    circuit: CircuitGraph,
    omega: float,
    sparse: bool = False,
) -> MNASystem:
    r"""Lắp ráp hệ phương trình đại số tuyến tính phức $M(j\omega)\mathbf{x} = \mathbf{b}(j\omega)$.

    Args:
        circuit: Đồ thị mạng điện ``CircuitGraph`` đã chuẩn hóa nút.
        omega: Tần số góc $\omega > 0$ (rad/s).
        sparse: Nếu ``True``, trả về ma trận ``scipy.sparse.csc_matrix``; nếu ``False``,
            trả về ``np.ndarray`` đặc kiểu ``np.complex128``.

    Returns:
        Đối tượng ``MNASystem`` chứa ``omega``, ``matrix``, ``rhs``, ``num_nodes`` và ``branch_var_names``.

    Raises:
        ValueError: Nếu ``omega <= 0`` hoặc cấu hình nhánh điều khiển / hỗ cảm không hợp lệ.
    """
    if isinstance(omega, bool) or not math.isfinite(float(omega)) or float(omega) <= 0.0:
        raise ValueError(f"Tần số góc omega bắt buộc hữu hạn và > 0 rad/s, nhận: {omega!r}.")
    w = float(omega)

    comp_by_id: Dict[str, Component] = {comp.id: comp for comp in circuit.components}
    extended_components = _identify_extended_branches(circuit, comp_by_id)

    num_non_ref = circuit.num_non_ref_nodes
    branch_var_names: List[str] = [f"I_{comp.id}" for comp in extended_components]
    branch_var_idx: Dict[str, int] = {
        comp.id: num_non_ref + offset for offset, comp in enumerate(extended_components)
    }

    total_size = num_non_ref + len(branch_var_names)
    acc = MatrixAccumulator(total_size)

    for comp in circuit.components:
        if comp.type == "M":
            assert comp.ctrl_branch is not None and comp.coupled_branch is not None
            k1 = branch_var_idx[comp.ctrl_branch]
            k2 = branch_var_idx[comp.coupled_branch]
            stamp_mutual_inductance(acc, k1, k2, w, comp.value)
            continue

        p = _mna_node_index(circuit, comp.n_pos, f"phần tử '{comp.id}'")
        q = _mna_node_index(circuit, comp.n_neg, f"phần tử '{comp.id}'")

        if comp.type in PASSIVE_PROMOTABLE_TYPES:
            if comp.id in branch_var_idx:
                z_val = component_impedance(comp, w)
                stamp_impedance_branch(acc, p, q, branch_var_idx[comp.id], z_val)
            else:
                y_val = component_admittance(comp, w)
                stamp_admittance(acc, p, q, y_val)

        elif comp.type == "IAC":
            stamp_current_source(acc, p, q, comp.phasor)

        elif comp.type == "VAC":
            stamp_voltage_source(acc, p, q, branch_var_idx[comp.id], comp.phasor)

        elif comp.type == "VCCS":
            if not comp.ctrl_pos or not comp.ctrl_neg:
                raise ValueError(
                    f"Nguồn VCCS '{comp.id}' bắt buộc khai báo đủ 'ctrl_pos' và 'ctrl_neg'."
                )
            cp = _mna_node_index(circuit, comp.ctrl_pos, f"ctrl_pos của '{comp.id}'")
            cn = _mna_node_index(circuit, comp.ctrl_neg, f"ctrl_neg của '{comp.id}'")
            stamp_vccs(acc, p, q, cp, cn, comp.value)

        elif comp.type == "VCVS":
            if not comp.ctrl_pos or not comp.ctrl_neg:
                raise ValueError(
                    f"Nguồn VCVS '{comp.id}' bắt buộc khai báo đủ 'ctrl_pos' và 'ctrl_neg'."
                )
            cp = _mna_node_index(circuit, comp.ctrl_pos, f"ctrl_pos của '{comp.id}'")
            cn = _mna_node_index(circuit, comp.ctrl_neg, f"ctrl_neg của '{comp.id}'")
            stamp_vcvs(acc, p, q, cp, cn, branch_var_idx[comp.id], comp.value)

        elif comp.type == "CCCS":
            assert comp.ctrl_branch is not None
            k_ctrl = branch_var_idx[comp.ctrl_branch]
            stamp_cccs(acc, p, q, k_ctrl, comp.value)

        elif comp.type == "CCVS":
            assert comp.ctrl_branch is not None
            k_ctrl = branch_var_idx[comp.ctrl_branch]
            k_out = branch_var_idx[comp.id]
            stamp_ccvs(acc, p, q, k_ctrl, k_out, comp.value)

        else:
            raise ValueError(f"Loại phần tử chưa được hỗ trợ đóng dấu MNA: '{comp.type}'.")

    matrix = acc.to_csc() if sparse else acc.to_dense()
    return MNASystem(
        omega=w,
        matrix=matrix,
        rhs=acc.rhs,
        num_nodes=num_non_ref,
        branch_var_names=branch_var_names,
    )


def analyze_mna_properties(mna: MNASystem, tol: float = 1e-12) -> Dict[str, Any]:
    r"""Khảo sát đặc trưng đại số của ma trận hệ thống phức $M(j\omega)$.

    Đánh giá các tính chất cấu trúc quyết định việc lựa chọn thuật toán giải hệ tuyến tính ở TV3:
    - Độ thưa (``nnz``, ``sparsity_ratio``).
    - Tính đối xứng phức $M^T = M$ (thỏa mãn cho mạng RLC + nguồn độc lập + hỗ cảm $M$, nhưng bị
      phá vỡ khi có nguồn phụ thuộc ``VCVS``, ``VCCS``, ``CCCS``, ``CCVS``).
    - Tính phi-Hermitian $M^H \neq M$ do phần ảo của tổng dẫn $L, C$ không đổi dấu qua chuyển vị,
      khiến phân tích Cholesky Hermitian không áp dụng được.
    - Sự xuất hiện phần tử $0$ trên đường chéo khối $D$ (của nguồn áp lý tưởng), đòi hỏi bắt buộc
      chọn phần tử trụ từng phần (Partial Pivoting) khi khử Gauss / LU.

    Args:
        mna: Hệ phương trình ``MNASystem`` cần khảo sát.
        tol: Ngưỡng dung sai số dấu phẩy động (mặc định ``1e-12``).

    Returns:
        Từ điển chứa ``shape``, ``nnz``, ``sparsity_ratio``, ``symmetry_error``,
        ``is_complex_symmetric``, ``hermitian_error``, ``is_hermitian`` và ``has_zero_diagonal_in_D``.
    """
    if tol <= 0.0:
        raise ValueError(f"Ngưỡng dung sai tol phải dương, nhận: {tol}.")

    dense = (
        mna.matrix.toarray().astype(np.complex128, copy=False)
        if issparse(mna.matrix)
        else np.asarray(mna.matrix, dtype=np.complex128)
    )
    if dense.ndim != 2 or dense.shape[0] != dense.shape[1]:
        raise ValueError(f"Ma trận MNA phải là ma trận vuông 2 chiều, nhận shape={dense.shape}.")

    n_total = dense.shape[0]
    nnz = int(np.count_nonzero(np.abs(dense) > tol))
    sparsity_ratio = float(1.0 - (nnz / float(n_total * n_total))) if n_total > 0 else 0.0

    symmetry_error = float(np.linalg.norm(dense - dense.T, ord=np.inf)) if n_total > 0 else 0.0
    is_complex_symmetric = bool(symmetry_error <= tol)

    hermitian_error = (
        float(np.linalg.norm(dense - dense.conj().T, ord=np.inf)) if n_total > 0 else 0.0
    )
    is_hermitian = bool(hermitian_error <= tol)

    if len(mna.branch_var_names) == 0:
        has_zero_diagonal_in_d = False
    else:
        d_block = dense[mna.num_nodes :, mna.num_nodes :]
        has_zero_diagonal_in_d = bool(np.any(np.abs(np.diag(d_block)) <= tol))

    return {
        "shape": (n_total, n_total),
        "nnz": nnz,
        "sparsity_ratio": sparsity_ratio,
        "symmetry_error": symmetry_error,
        "is_complex_symmetric": is_complex_symmetric,
        "hermitian_error": hermitian_error,
        "is_hermitian": is_hermitian,
        "has_zero_diagonal_in_D": has_zero_diagonal_in_d,
    }


__all__ = [
    "VOLTAGE_DEFINED_TYPES",
    "PASSIVE_PROMOTABLE_TYPES",
    "build_mna",
    "analyze_mna_properties",
]
