"""[TV4] Tính dòng nhánh, công suất phức S = P + jQ và kiểm định Định lý Tellegen."""

import numpy as np

from src.topology.models import CircuitGraph


def compute_branch_power(circuit: CircuitGraph, x: np.ndarray, omega: float) -> dict:
    """Tính V_k, I_k, P_k, Q_k, S_k và hệ số công suất cos(φ) trên từng nhánh."""
    raise NotImplementedError("TV4 sẽ triển khai compute_branch_power()")


def verify_tellegen(branch_results: dict, tol: float = 1e-10) -> dict:
    """Kiểm định Định lý Bảo toàn Công suất Phức: |∑ V_k · I_k*| < tol."""
    raise NotImplementedError("TV4 sẽ triển khai verify_tellegen()")
