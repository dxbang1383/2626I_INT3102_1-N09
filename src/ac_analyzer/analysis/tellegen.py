r"""[TV4] Kiểm định Định lý Tellegen và Bảo toàn Công suất Phức toàn mạng điện.

Định lý Tellegen trong miền Phasor khẳng định rằng với mọi mạng điện tập trung có điện áp nhánh
thỏa mãn KVL ($\dot{\mathbf{V}}_b = A^T \dot{\mathbf{V}}_n$) và dòng điện nhánh thỏa mãn KCL
($A \dot{\mathbf{I}}_b = \mathbf{0}$):

.. math::
    \sum_{k=1}^{b} \dot{S}_k = \sum_{k=1}^{b} \dot{V}_k \dot{I}_k^*
    = \dot{\mathbf{I}}_b^H \dot{\mathbf{V}}_b
    = \dot{\mathbf{I}}_b^H A^T \dot{\mathbf{V}}_n
    = (A \dot{\mathbf{I}}_b)^H \dot{\mathbf{V}}_n = 0
"""

from typing import Any, Dict

from ac_analyzer.analysis.power import compute_branch_power
from ac_analyzer.models import CircuitGraph, PowerReport, SolutionState


class TellegenViolationError(RuntimeError):
    """Ngoại lệ ném ra khi tổng công suất phức toàn mạch vi phạm Định lý Bảo toàn Tellegen."""


def verify_tellegen(
    report: PowerReport,
    abs_tol: float = 1e-8,
    rel_tol: float = 1e-9,
    raise_on_fail: bool = False,
) -> Dict[str, Any]:
    r"""Kiểm định tính bảo toàn công suất phức trên đối tượng ``PowerReport``.

    Đánh giá đồng thời sai số tuyệt đối $|\sum_k \dot{S}_k|$ và sai số tương đối chuẩn hóa theo
    quy mô công suất biểu kiến toàn mạch $\max(\sum_k |\dot{S}_k|, 1.0)$.

    Args:
        report: Báo cáo công suất ``PowerReport`` từ ``compute_branch_power``.
        abs_tol: Ngưỡng sai số tuyệt đối cho phép (VA, mặc định ``1e-8``).
        rel_tol: Ngưỡng sai số tương đối cho phép (mặc định ``1e-9``).
        raise_on_fail: Nếu ``True``, ném ``TellegenViolationError`` khi kiểm định thất bại.

    Returns:
        Từ điển kết quả gồm ``passed``, ``abs_error``, ``rel_error``, ``active_balance_error``,
        ``reactive_sum_var`` và ``total_complex_sum``.

    Raises:
        ValueError: Nếu ``abs_tol <= 0`` hoặc ``rel_tol <= 0``.
        TellegenViolationError: Nếu vi phạm ngưỡng sai số khi ``raise_on_fail=True``.
    """
    if abs_tol <= 0.0 or rel_tol <= 0.0:
        raise ValueError(
            f"Ngưỡng dung sai abs_tol và rel_tol phải dương, nhận abs_tol={abs_tol}, rel_tol={rel_tol}."
        )

    power_scale = max(sum(b.apparent_power_va for b in report.branches), 1.0)
    abs_error = float(abs(report.total_complex_sum))
    rel_error = float(abs_error / power_scale)

    active_balance_error = float(
        abs(report.total_active_generated_w - report.total_active_consumed_w)
    )
    reactive_sum = float(report.total_complex_sum.imag)

    passed = bool((abs_error <= abs_tol) or (rel_error <= rel_tol))

    if not passed and raise_on_fail:
        raise TellegenViolationError(
            f"Vi phạm Định lý Tellegen tại f={report.frequency_hz:.3f} Hz: "
            f"|∑S_k| = {abs_error:.4e} VA (abs_tol={abs_tol:.1e}), "
            f"rel_error = {rel_error:.4e} (rel_tol={rel_tol:.1e}), "
            f"ΔP = {active_balance_error:.4e} W, ∑Q = {reactive_sum:.4e} VAr."
        )

    return {
        "passed": passed,
        "abs_error": abs_error,
        "rel_error": rel_error,
        "active_balance_error": active_balance_error,
        "reactive_sum_var": reactive_sum,
        "total_complex_sum": report.total_complex_sum,
    }


def verify_tellegen_from_solution(
    circuit: CircuitGraph,
    sol: SolutionState,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Hàm tiện ích tính ``PowerReport`` từ ``SolutionState`` và kiểm định ngay Định lý Tellegen."""
    report = compute_branch_power(circuit, sol)
    return verify_tellegen(report, **kwargs)


__all__ = [
    "TellegenViolationError",
    "verify_tellegen",
    "verify_tellegen_from_solution",
]
