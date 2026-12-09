r"""[TV3] Bộ giải trực tiếp ma trận thưa hiệu năng cao dựa trên SciPy SuperLU.

Tận dụng định dạng nén cột ``scipy.sparse.csc_matrix`` và chiến lược hoán vị cột giảm điền đầy
(``COLAMD``) để giải các mạng lưới điện quy mô lớn với độ phức tạp gần tuyến tính.
"""

import time

import numpy as np
from scipy.sparse import csc_matrix, issparse
from scipy.sparse.linalg import splu

from ac_analyzer.models import CircuitGraph, MNASystem, SolutionState
from ac_analyzer.solver.custom_lu import unpack_solution_state
from ac_analyzer.solver.stability import (
    SingularMatrixError,
    compute_condition_number,
    compute_relative_residual,
    equilibrate_matrix,
)


def sparse_ac_solve(
    mna: MNASystem,
    circuit: CircuitGraph,
    permc_spec: str = "COLAMD",
    use_scaling: bool = False,
    singular_tol: float = 1e-14,
    compute_cond: bool = True,
) -> SolutionState:
    r"""Giải hệ Complex MNA bằng bộ phân tích LU thưa SuperLU (``scipy.sparse.linalg.splu``).

    Args:
        mna: Hệ phương trình ``MNASystem`` (ma trận thưa hoặc đặc đều được chuẩn hóa sang CSC).
        circuit: Đồ thị mạng điện ``CircuitGraph`` tương ứng.
        permc_spec: Chiến lược đặt lại thứ tự cột giảm fill-in của SuperLU (mặc định ``"COLAMD"``).
        use_scaling: Nếu ``True``, cân bằng tỷ lệ Ruiz trực tiếp trên cấu trúc thưa trước khi phân tích.
        singular_tol: Ngưỡng kiểm tra phần tử đường chéo nhân tử $U$ suy biến số học.
        compute_cond: Cờ nội bộ cho phép bỏ qua bước ước lượng $\kappa(M)$ khi đo benchmark thời gian.

    Returns:
        Đối tượng ``SolutionState`` đầy đủ.

    Raises:
        ValueError: Nếu ma trận đầu vào không hợp lệ.
        SingularMatrixError: Nếu hệ phương trình suy biến hoặc SuperLU thất bại khi phân tích.
    """
    if issparse(mna.matrix):
        m_csc = mna.matrix.astype(np.complex128, copy=False).tocsc()
    else:
        dense = np.asarray(mna.matrix, dtype=np.complex128)
        if dense.ndim != 2 or dense.shape[0] != dense.shape[1]:
            raise ValueError(f"Ma trận MNA phải vuông 2 chiều, nhận shape={dense.shape}.")
        m_csc = csc_matrix(dense, dtype=np.complex128)

    n = m_csc.shape[0]
    if n == 0 or m_csc.shape[1] != n:
        raise ValueError(f"Ma trận MNA phải vuông khác rỗng, nhận shape={m_csc.shape}.")
    if not np.all(np.isfinite(m_csc.data)):
        raise ValueError("Ma trận MNA chứa giá trị không hữu hạn (NaN hoặc Inf).")

    rhs_orig = np.asarray(mna.rhs, dtype=np.complex128).ravel()
    if rhs_orig.shape[0] != n or not np.all(np.isfinite(rhs_orig)):
        raise ValueError("Vector vế phải rhs không tương thích hoặc chứa NaN/Inf.")

    norm_inf = float(np.max(np.abs(m_csc.data))) if m_csc.nnz > 0 else 0.0
    if norm_inf == 0.0:
        raise SingularMatrixError("Ma trận MNA suy biến hoàn toàn (mọi phần tử đều bằng 0).")

    t_start = time.perf_counter()
    try:
        if use_scaling:
            m_work, b_work, _, d_c = equilibrate_matrix(m_csc, rhs_orig)
            assert isinstance(m_work, csc_matrix)
            lu = splu(m_work, permc_spec=permc_spec)
            _check_superlu_u_diagonal(lu, m_work, singular_tol=singular_tol)
            x_scaled = np.asarray(lu.solve(b_work), dtype=np.complex128)
            x = d_c * x_scaled
        else:
            m_work = m_csc
            lu = splu(m_work, permc_spec=permc_spec)
            _check_superlu_u_diagonal(lu, m_work, singular_tol=singular_tol)
            x = np.asarray(lu.solve(rhs_orig), dtype=np.complex128)
    except RuntimeError as exc:
        raise SingularMatrixError(
            f"SuperLU phát hiện ma trận hệ thống suy biến: {exc}"
        ) from exc
    solve_time_ms = (time.perf_counter() - t_start) * 1000.0

    if not np.all(np.isfinite(x)):
        raise SingularMatrixError("Nghiệm từ SuperLU chứa NaN/Inf do ma trận suy biến.")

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


def _check_superlu_u_diagonal(lu, m_work: csc_matrix, singular_tol: float) -> None:
    """Phát hiện các trường hợp gần suy biến số học khi SuperLU sinh đường chéo U xấp xỉ 0."""
    u_diag = np.abs(lu.U.diagonal())
    scale = float(np.max(np.abs(m_work.data))) if m_work.nnz > 0 else 1.0
    min_diag = float(np.min(u_diag)) if u_diag.size > 0 else 0.0
    eff_tol = min(singular_tol, np.finfo(np.float64).eps * m_work.shape[0]) * max(1.0, scale)
    if min_diag <= eff_tol:
        raise SingularMatrixError(
            f"Nhân tử U của SuperLU suy biến số học: min|diag(U)| = {min_diag:.3e}."
        )


__all__ = ["sparse_ac_solve"]
