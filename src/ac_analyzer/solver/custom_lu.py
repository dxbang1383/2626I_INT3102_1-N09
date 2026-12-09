r"""[TV3] Thuật toán Phân tích LU Phức Viết Tay có Chọn Phần tử Trụ Từng phần (Partial Pivoting).

Tự cài đặt tường minh toàn bộ quy trình đại số tuyến tính trên trường số phức $\mathbb{C}$
(không sử dụng ``np.linalg.solve``, ``np.linalg.inv`` hay ``scipy.linalg.lu``):
1. Phân tích $P M = L U$ với chọn trụ theo mô-đun phức cực đại $|u_{pk}| = \max_{i \ge k} |u_{ik}|$.
2. Thế xuôi (Forward Substitution) giải $L \mathbf{y} = P \mathbf{b}$.
3. Thế ngược (Backward Substitution) giải $U \mathbf{x} = \mathbf{y}$.
"""

import time
from typing import Dict, Tuple

import numpy as np
from scipy.sparse import issparse

from ac_analyzer.models import CircuitGraph, MNASystem, SolutionState
from ac_analyzer.solver.stability import (
    SingularMatrixError,
    compute_condition_number,
    compute_relative_residual,
    equilibrate_matrix,
)


def lu_factorize_complex(
    M: np.ndarray,
    singular_tol: float = 1e-14,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Phân tích ma trận vuông phức $M \in \mathbb{C}^{N \times N}$ thành $M[\text{piv}, :] = L U$.

    Sử dụng khử Gauss kết hợp chọn phần tử trụ từng phần theo mô-đun phức lớn nhất trong cột,
    đảm bảo mọi hệ số nhân dưới đường chéo thỏa mãn $|l_{ik}| \le 1$ và xử lý chính xác các khối
    điểm yên ngựa có phần tử đường chéo bằng $0$ của hệ MNA.

    Args:
        M: Ma trận vuông phức kích thước ``(N, N)`` (đầu vào không bị thay đổi).
        singular_tol: Ngưỡng mô-đun phần tử trụ tối thiểu để phát hiện suy biến.

    Returns:
        Bộ ``(piv, L, U)`` gồm:
        - ``piv``: Vector chỉ số hoán vị hàng ``int64`` kích thước ``(N,)``.
        - ``L``: Ma trận tam giác dưới đơn vị (đường chéo ``1 + 0j``) kiểu ``np.complex128``.
        - ``U``: Ma trận tam giác trên kiểu ``np.complex128``.

    Raises:
        ValueError: Nếu ``M`` không phải ma trận vuông 2 chiều hữu hạn hoặc rỗng.
        SingularMatrixError: Nếu gặp phần tử trụ $|u_{pk}| < \text{singular\_tol}$.
    """
    U = np.array(M, dtype=np.complex128, copy=True)
    if U.ndim != 2 or U.shape[0] != U.shape[1]:
        raise ValueError(f"Ma trận M phải vuông 2 chiều, nhận shape={U.shape}.")
    n = U.shape[0]
    if n == 0:
        raise ValueError("Ma trận M không được rỗng.")
    if not np.all(np.isfinite(U)):
        raise ValueError("Ma trận M chứa phần tử không hữu hạn (NaN hoặc Inf).")

    L = np.eye(n, dtype=np.complex128)
    piv = np.arange(n, dtype=np.int64)

    for k in range(n):
        pivot_rel = int(np.argmax(np.abs(U[k:, k])))
        pivot_row = k + pivot_rel
        pivot_abs = float(np.abs(U[pivot_row, k]))

        if pivot_abs < singular_tol:
            raise SingularMatrixError(
                f"Ma trận phức suy biến tại bước khử k={k}: "
                f"|pivot| = {pivot_abs:.3e} < singular_tol = {singular_tol:.3e}."
            )

        if pivot_row != k:
            U[[k, pivot_row], :] = U[[pivot_row, k], :]
            piv[[k, pivot_row]] = piv[[pivot_row, k]]
            if k > 0:
                L[[k, pivot_row], :k] = L[[pivot_row, k], :k]

        if k < n - 1:
            multipliers = U[k + 1 :, k] / U[k, k]
            L[k + 1 :, k] = multipliers
            U[k + 1 :, k] = 0.0 + 0.0j
            U[k + 1 :, k + 1 :] -= multipliers[:, np.newaxis] * U[k, k + 1 :]

    return piv, L, U


def forward_substitution(L: np.ndarray, b_perm: np.ndarray) -> np.ndarray:
    r"""Giải hệ phương trình tam giác dưới đơn vị $L \mathbf{y} = \mathbf{b}_{\text{perm}}$ trên $\mathbb{C}^N$.

    .. math::
        y_i = b_{\text{perm}, i} - \sum_{j=0}^{i-1} l_{ij} y_j, \qquad i = 0, 1, \dots, N - 1
    """
    L_mat = np.asarray(L, dtype=np.complex128)
    b_vec = np.asarray(b_perm, dtype=np.complex128).ravel()
    n = L_mat.shape[0]
    if L_mat.shape != (n, n) or b_vec.shape[0] != n:
        raise ValueError("Kích thước L và b_perm không tương thích trong forward_substitution.")

    y = np.zeros(n, dtype=np.complex128)
    for i in range(n):
        acc = np.dot(L_mat[i, :i], y[:i]) if i > 0 else 0.0 + 0.0j
        y[i] = (b_vec[i] - acc) / L_mat[i, i]
    return y


def backward_substitution(
    U: np.ndarray,
    y: np.ndarray,
    singular_tol: float = 1e-14,
) -> np.ndarray:
    r"""Giải hệ phương trình tam giác trên $U \mathbf{x} = \mathbf{y}$ trên $\mathbb{C}^N$.

    .. math::
        x_i = \frac{1}{u_{ii}} \left( y_i - \sum_{j=i+1}^{N-1} u_{ij} x_j \right),
        \qquad i = N - 1, \dots, 0
    """
    U_mat = np.asarray(U, dtype=np.complex128)
    y_vec = np.asarray(y, dtype=np.complex128).ravel()
    n = U_mat.shape[0]
    if U_mat.shape != (n, n) or y_vec.shape[0] != n:
        raise ValueError("Kích thước U và y không tương thích trong backward_substitution.")

    x = np.zeros(n, dtype=np.complex128)
    for i in range(n - 1, -1, -1):
        diag_val = U_mat[i, i]
        if abs(diag_val) < singular_tol:
            raise SingularMatrixError(
                f"Phần tử đường chéo U[{i}, {i}] suy biến khi thế ngược: |U_ii| = {abs(diag_val):.3e}."
            )
        acc = np.dot(U_mat[i, i + 1 :], x[i + 1 :]) if i < n - 1 else 0.0 + 0.0j
        x[i] = (y_vec[i] - acc) / diag_val
    return x


def unpack_solution_state(
    mna: MNASystem,
    circuit: CircuitGraph,
    x: np.ndarray,
    cond_num: float,
    rel_res: float,
    solve_time_ms: float,
) -> SolutionState:
    """Ánh xạ vector nghiệm thô ``x`` sang ``SolutionState`` gồm thế nút và dòng nhánh mở rộng."""
    x_arr = np.asarray(x, dtype=np.complex128).ravel()
    expected_len = mna.num_nodes + len(mna.branch_var_names)
    if x_arr.shape[0] != expected_len:
        raise ValueError(
            f"Độ dài vector nghiệm ({x_arr.shape[0]}) không khớp kích thước MNA ({expected_len})."
        )

    node_voltages: Dict[str, complex] = {circuit.reference_node: complex(0.0, 0.0)}
    for node_idx in range(1, circuit.num_nodes):
        node_name = circuit.idx_to_node[node_idx]
        node_voltages[node_name] = complex(x_arr[node_idx - 1])

    branch_currents: Dict[str, complex] = {}
    for offset, var_name in enumerate(mna.branch_var_names):
        branch_currents[var_name] = complex(x_arr[mna.num_nodes + offset])

    return SolutionState(
        omega=mna.omega,
        node_voltages=node_voltages,
        branch_currents=branch_currents,
        raw_solution=x_arr,
        condition_number=float(cond_num),
        relative_residual=float(rel_res),
        solve_time_ms=float(solve_time_ms),
    )


def custom_complex_lu_solve(
    mna: MNASystem,
    circuit: CircuitGraph,
    use_scaling: bool = False,
    singular_tol: float = 1e-14,
    compute_cond: bool = True,
) -> SolutionState:
    r"""Giải hệ Complex MNA bằng bộ phân tích LU phức tự cài đặt (có tùy chọn cân bằng Ruiz).

    Args:
        mna: Hệ phương trình ``MNASystem`` cần giải.
        circuit: Đồ thị mạng điện ``CircuitGraph`` tương ứng.
        use_scaling: Nếu ``True``, cân bằng ma trận bằng ``equilibrate_matrix`` trước khi khử LU.
        singular_tol: Ngưỡng phát hiện phần tử trụ suy biến.
        compute_cond: Cờ nội bộ cho phép tắt tính $\kappa(M)$ khi đo benchmark thời gian thuần túy.

    Returns:
        Đối tượng ``SolutionState`` chứa thế nút, dòng nhánh, $\kappa(M)$, sai số phần dư và thời gian giải.
    """
    dense_orig = (
        mna.matrix.toarray().astype(np.complex128, copy=False)
        if issparse(mna.matrix)
        else np.array(mna.matrix, dtype=np.complex128, copy=True)
    )
    rhs_orig = np.asarray(mna.rhs, dtype=np.complex128).ravel()

    t_start = time.perf_counter()
    if use_scaling:
        m_work, b_work, _, d_c = equilibrate_matrix(dense_orig, rhs_orig)
        assert isinstance(m_work, np.ndarray)
        piv, L, U = lu_factorize_complex(m_work, singular_tol=singular_tol)
        y = forward_substitution(L, b_work[piv])
        x_scaled = backward_substitution(U, y, singular_tol=singular_tol)
        x = d_c * x_scaled
    else:
        m_work = dense_orig
        piv, L, U = lu_factorize_complex(m_work, singular_tol=singular_tol)
        y = forward_substitution(L, rhs_orig[piv])
        x = backward_substitution(U, y, singular_tol=singular_tol)
    solve_time_ms = (time.perf_counter() - t_start) * 1000.0

    cond_num = compute_condition_number(m_work) if compute_cond else float("nan")
    rel_res = compute_relative_residual(mna.matrix, x, rhs_orig)

    return unpack_solution_state(
        mna=mna,
        circuit=circuit,
        x=x,
        cond_num=cond_num,
        rel_res=rel_res,
        solve_time_ms=solve_time_ms,
    )


__all__ = [
    "lu_factorize_complex",
    "forward_substitution",
    "backward_substitution",
    "unpack_solution_state",
    "custom_complex_lu_solve",
]
