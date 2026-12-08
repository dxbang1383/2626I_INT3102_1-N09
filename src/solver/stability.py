"""[TV3] Đo số điều kiện κ(M(jω)) và chuẩn hóa tỷ lệ ma trận."""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, onenormest, splu


def compute_condition_number(M: np.ndarray) -> float:
    """Tính số điều kiện của M.

    Với ma trận đặc, trả về số điều kiện chuẩn 2 của NumPy:
    κ₂(M) = ||M||₂ · ||M⁻¹||₂.

    Với ma trận thưa, ước lượng κ₁(M) mà không chuyển M thành ma trận đặc.
    Trả về +inf nếu M suy biến.
    """
    if sparse.issparse(M):
        matrix = M.astype(np.complex128).tocsc()
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
            raise ValueError("M phải là ma trận vuông 2 chiều.")
        n = matrix.shape[0]
        if n == 0:
            raise ValueError("M không được là ma trận rỗng.")
        if not np.all(np.isfinite(matrix.data)):
            raise ValueError("M phải chứa các giá trị hữu hạn.")
        try:
            factor = splu(matrix)
        except RuntimeError:
            return float("inf")

        inverse_op = LinearOperator(
            shape=(n, n),
            matvec=lambda x: factor.solve(x),
            rmatvec=lambda x: factor.solve(x, trans="H"),
            matmat=lambda x: factor.solve(x),
            dtype=np.complex128,
        )
        norm_a = float(sparse.linalg.norm(matrix, ord=1))
        norm_inv = float(onenormest(inverse_op))
        return float(norm_a * norm_inv)

    matrix = np.asarray(M, dtype=np.complex128)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("M phải là ma trận vuông 2 chiều.")
    if matrix.shape[0] == 0:
        raise ValueError("M không được là ma trận rỗng.")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("M phải chứa các giá trị hữu hạn.")

    singular_values = np.linalg.svd(matrix, compute_uv=False)
    largest = float(singular_values[0])
    smallest = float(singular_values[-1])
    rank_tol = np.finfo(np.float64).eps * max(matrix.shape) * largest
    if smallest <= rank_tol:
        return float("inf")
    return float(largest / smallest)
