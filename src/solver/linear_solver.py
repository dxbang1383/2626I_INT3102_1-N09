"""[TV3] Các bộ giải hệ phương trình tuyến tính trên trường số phức C.

Hai bộ giải cùng nhận hệ M x = b và trả về nghiệm x dạng vector 1 chiều.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu


def _validate_system(M, b) -> tuple[np.ndarray, np.ndarray]:
    """Chuẩn hóa và kiểm tra đầu vào cho bộ giải ma trận đặc."""
    matrix = np.asarray(M, dtype=np.complex128)
    rhs = np.asarray(b, dtype=np.complex128)

    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("M phải là ma trận vuông 2 chiều.")
    n = matrix.shape[0]
    if n == 0:
        raise ValueError("M không được là ma trận rỗng.")
    if rhs.ndim == 2 and rhs.shape == (n, 1):
        rhs = rhs[:, 0]
    if rhs.ndim != 1 or rhs.shape[0] != n:
        raise ValueError(f"b phải có shape ({n},) hoặc ({n}, 1).")
    if not np.all(np.isfinite(matrix)) or not np.all(np.isfinite(rhs)):
        raise ValueError("M và b phải chứa các giá trị hữu hạn.")

    return matrix.copy(), rhs.copy()


def custom_complex_lu_solve(M: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Giải Mx=b bằng LU phức tự cài đặt với partial pivoting.

    Thực hiện phân tích tương đương P·M = L·U bằng khử Gauss có chọn
    phần tử trụ từng phần, sau đó thế ngược để tìm nghiệm.

    Raises:
        ValueError: nếu kích thước/giá trị đầu vào không hợp lệ.
        numpy.linalg.LinAlgError: nếu ma trận suy biến hoặc gần suy biến.
    """
    A, rhs = _validate_system(M, b)
    n = A.shape[0]

    scale = float(np.linalg.norm(A, ord=np.inf))
    if scale == 0.0:
        raise np.linalg.LinAlgError("Ma trận suy biến: mọi phần tử đều bằng 0.")
    pivot_tol = np.finfo(np.float64).eps * max(n, 1) * scale

    # Lưu U trong tam giác trên và các hệ số L ở tam giác dưới của A.
    for k in range(n):
        pivot_row = k + int(np.argmax(np.abs(A[k:, k])))
        pivot_abs = abs(A[pivot_row, k])
        if pivot_abs <= pivot_tol:
            raise np.linalg.LinAlgError(
                f"Ma trận suy biến hoặc gần suy biến tại cột {k} (pivot={pivot_abs})."
            )

        if pivot_row != k:
            A[[k, pivot_row], :] = A[[pivot_row, k], :]
            rhs[[k, pivot_row]] = rhs[[pivot_row, k]]

        if k == n - 1:
            break

        factors = A[k + 1 :, k] / A[k, k]
        A[k + 1 :, k] = factors
        A[k + 1 :, k + 1 :] -= factors[:, np.newaxis] * A[k, k + 1 :]
        rhs[k + 1 :] -= factors * rhs[k]

    x = np.empty(n, dtype=np.complex128)
    for i in range(n - 1, -1, -1):
        diagonal = A[i, i]
        if abs(diagonal) <= pivot_tol:
            raise np.linalg.LinAlgError(
                f"Ma trận suy biến hoặc gần suy biến tại đường chéo {i}."
            )
        x[i] = (rhs[i] - A[i, i + 1 :] @ x[i + 1 :]) / diagonal

    return x


def sparse_ac_solve(M, b: np.ndarray) -> np.ndarray:
    """Giải Mx=b bằng SciPy SuperLU cho ma trận thưa hoặc ma trận đặc.

    Đầu vào M có thể là scipy sparse matrix/array hoặc array NumPy.
    Kết quả luôn là vector np.complex128 shape (n,).
    """
    rhs = np.asarray(b, dtype=np.complex128)
    if sparse.issparse(M):
        matrix = M.astype(np.complex128).tocsc()
        n, m = matrix.shape
    else:
        dense = np.asarray(M, dtype=np.complex128)
        if dense.ndim != 2:
            raise ValueError("M phải là ma trận vuông 2 chiều.")
        n, m = dense.shape
        matrix = sparse.csc_matrix(dense)

    if n != m:
        raise ValueError("M phải là ma trận vuông 2 chiều.")
    if n == 0:
        raise ValueError("M không được là ma trận rỗng.")
    if rhs.ndim == 2 and rhs.shape == (n, 1):
        rhs = rhs[:, 0]
    if rhs.ndim != 1 or rhs.shape[0] != n:
        raise ValueError(f"b phải có shape ({n},) hoặc ({n}, 1).")
    if not np.all(np.isfinite(matrix.data)) or not np.all(np.isfinite(rhs)):
        raise ValueError("M và b phải chứa các giá trị hữu hạn.")

    try:
        factor = splu(matrix)
        return np.asarray(factor.solve(rhs), dtype=np.complex128)
    except RuntimeError as exc:
        raise np.linalg.LinAlgError(
            "Không thể giải hệ: ma trận suy biến hoặc SuperLU không phân tích được."
        ) from exc
