"""[TV3] Mô-đun Giải tích Số & Điều phối Bộ giải Hệ phương trình Tuyến tính Phức."""

from typing import Final

from ac_analyzer.models import CircuitGraph, MNASystem, SolutionState
from .custom_lu import (
    backward_substitution,
    custom_complex_lu_solve,
    forward_substitution,
    lu_factorize_complex,
    unpack_solution_state,
)
from .sparse_solver import sparse_ac_solve
from .stability import (
    SingularMatrixError,
    benchmark_scaling_complexity,
    build_synthetic_rlc_ladder,
    compute_condition_number,
    compute_relative_residual,
    equilibrate_matrix,
)

SUPPORTED_SOLVER_METHODS: Final[frozenset[str]] = frozenset({"sparse", "custom_lu"})


def solve_mna(
    mna: MNASystem,
    circuit: CircuitGraph,
    method: str = "sparse",
    use_scaling: bool = False,
) -> SolutionState:
    r"""Hàm mặt tiền điều phối giải hệ phương trình tuyến tính phức ``MNASystem``.

    Args:
        mna: Hệ phương trình ``MNASystem`` đã lắp ráp ở tầng TV2.
        circuit: Đồ thị mạng điện ``CircuitGraph`` tương ứng.
        method: Chế độ giải — ``"sparse"`` (SuperLU CSC) hoặc ``"custom_lu"`` (LU đặc viết tay).
        use_scaling: Bật/tắt cân bằng tỷ lệ lặp Ruiz ($\ell_\infty$) trước khi phân tích LU.

    Returns:
        Đối tượng ``SolutionState`` chứa nghiệm thế nút, dòng nhánh và các chỉ số độ ổn định.

    Raises:
        ValueError: Nếu ``method`` không nằm trong ``{"sparse", "custom_lu"}``.
        SingularMatrixError: Nếu ma trận MNA suy biến.
    """
    normalized = method.strip().lower()
    if normalized == "sparse":
        return sparse_ac_solve(mna, circuit, use_scaling=use_scaling)
    if normalized == "custom_lu":
        return custom_complex_lu_solve(mna, circuit, use_scaling=use_scaling)

    raise ValueError(
        f"Phương pháp giải '{method}' không hợp lệ. "
        f"Các chế độ hỗ trợ: {sorted(SUPPORTED_SOLVER_METHODS)}."
    )


__all__ = [
    "SUPPORTED_SOLVER_METHODS",
    "SingularMatrixError",
    "solve_mna",
    "custom_complex_lu_solve",
    "sparse_ac_solve",
    "lu_factorize_complex",
    "forward_substitution",
    "backward_substitution",
    "unpack_solution_state",
    "compute_condition_number",
    "compute_relative_residual",
    "equilibrate_matrix",
    "build_synthetic_rlc_ladder",
    "benchmark_scaling_complexity",
]
