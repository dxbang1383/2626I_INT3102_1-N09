"""[TV3] Các bộ giải hệ phương trình tuyến tính trên trường số phức C."""

import numpy as np


def custom_complex_lu_solve(M: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Tự cài đặt phân tích LU phức có chọn phần tử trụ từng phần (P·M = L·U)."""
    raise NotImplementedError("TV3 sẽ triển khai custom_complex_lu_solve()")


def sparse_ac_solve(M, b: np.ndarray) -> np.ndarray:
    """Giải hệ ma trận thưa phức bằng scipy.sparse.linalg (SuperLU)."""
    raise NotImplementedError("TV3 sẽ triển khai sparse_ac_solve()")
