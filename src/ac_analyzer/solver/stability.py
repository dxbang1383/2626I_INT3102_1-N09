r"""[TV3] Độ ổn định số, Cân bằng tỷ lệ Ruiz (Matrix Equilibration) và Thực nghiệm Độ phức tạp.

Bao gồm:
- Ngoại lệ dùng chung ``SingularMatrixError`` cho ma trận MNA suy biến.
- Sai số phần dư tương đối chuẩn Euclid $r = \|M\mathbf{x} - \mathbf{b}\|_2 / \|\mathbf{b}\|_2$.
- Số điều kiện $\kappa_2(M)$ chính xác (SVD cho $N \le \text{exact\_threshold}$) và ước lượng $\kappa_1(M)$
  hiệu năng cao trên ma trận thưa lớn qua ``splu`` + ``onenormest``.
- Thuật toán cân bằng tỷ lệ lặp Ruiz theo chuẩn $\ell_\infty$ cho cả ma trận đặc và ``csc_matrix``.
- Hàm sinh mạng thang RLC tổng hợp và khảo sát bậc độ phức tạp thực nghiệm $T(n) \approx c \cdot n^\alpha$.
"""

from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from scipy.sparse import csc_matrix, issparse
from scipy.sparse.linalg import LinearOperator, norm as sparse_norm, onenormest, splu

from ac_analyzer.models import CircuitGraph
from ac_analyzer.mna import build_mna, freq_to_omega
from ac_analyzer.topology import parse_circuit_dict


class SingularMatrixError(RuntimeError):
    """Ngoại lệ ném ra khi ma trận hệ thống phức M(jω) suy biến hoặc gần suy biến số học."""


def compute_relative_residual(
    matrix: Union[np.ndarray, csc_matrix],
    x: np.ndarray,
    rhs: np.ndarray,
) -> float:
    r"""Tính sai số phần dư chuẩn hóa theo chuẩn Euclid ($L_2$):

    .. math::
        r = \frac{\|M\mathbf{x} - \mathbf{b}\|_2}{\|\mathbf{b}\|_2}

    Nếu $\|\mathbf{b}\|_2 = 0$, trả về chuẩn tuyệt đối $\|M\mathbf{x}\|_2$.

    Args:
        matrix: Ma trận hệ thống phức $M$ (``np.ndarray`` hoặc ``csc_matrix``).
        x: Vector nghiệm phức $\mathbf{x}$.
        rhs: Vector vế phải phức $\mathbf{b}$.

    Returns:
        Sai số phần dư tương đối kiểu ``float``.
    """
    x_vec = np.asarray(x, dtype=np.complex128).ravel()
    b_vec = np.asarray(rhs, dtype=np.complex128).ravel()

    residual_vec = (matrix @ x_vec) - b_vec
    res_norm = float(np.linalg.norm(residual_vec, ord=2))
    b_norm = float(np.linalg.norm(b_vec, ord=2))

    if b_norm == 0.0:
        return res_norm
    return float(res_norm / b_norm)


def compute_condition_number(
    matrix: Union[np.ndarray, csc_matrix],
    exact_threshold: int = 400,
) -> float:
    r"""Đánh giá số điều kiện $\kappa(M)$ của ma trận hệ thống phức $M(j\omega)$.

    - Khi $N \le \text{exact\_threshold}$ (hoặc đầu vào đã ở dạng đặc): tính chính xác
      $\kappa_2(M) = \|M\|_2 \|M^{-1}\|_2$ thông qua ``np.linalg.cond``.
    - Khi $N > \text{exact\_threshold}$ và ma trận ở dạng thưa: ước lượng $\kappa_1(M) = \|M\|_1 \|M^{-1}\|_1$
      bằng ``scipy.sparse.linalg.onenormest`` kết hợp phân tích ``splu`` mà không cấp phát mảng đặc $N \times N$.

    Args:
        matrix: Ma trận vuông 2 chiều ``np.ndarray`` hoặc ``csc_matrix``.
        exact_threshold: Ngưỡng kích thước chuyển từ tính chính xác chuẩn 2 sang ước lượng thưa chuẩn 1.

    Returns:
        Số điều kiện $\kappa(M) \ge 1.0$ (hoặc ``float("inf")`` nếu ma trận suy biến).

    Raises:
        ValueError: Nếu ma trận không vuông, rỗng hoặc chứa giá trị không hữu hạn.
    """
    if issparse(matrix):
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
            raise ValueError(f"Ma trận phải vuông 2 chiều, nhận shape={matrix.shape}.")
        n = matrix.shape[0]
        if n == 0:
            raise ValueError("Ma trận không được rỗng.")
        csc = matrix.astype(np.complex128, copy=False).tocsc()
        if not np.all(np.isfinite(csc.data)):
            raise ValueError("Ma trận thưa chứa phần tử NaN hoặc Inf.")

        if n <= exact_threshold:
            dense_mat = csc.toarray()
            return _dense_cond_l2(dense_mat)

        norm_1 = float(sparse_norm(csc, ord=1))
        if norm_1 == 0.0:
            return float("inf")

        try:
            lu = splu(csc)
        except (RuntimeError, ValueError):
            return float("inf")

        inv_operator = LinearOperator(
            shape=(n, n),
            matvec=lambda v: lu.solve(np.asarray(v, dtype=np.complex128)),
            rmatvec=lambda v: lu.solve(np.asarray(v, dtype=np.complex128), trans="H"),
            matmat=lambda V: lu.solve(np.asarray(V, dtype=np.complex128)),
            rmatmat=lambda V: lu.solve(np.asarray(V, dtype=np.complex128), trans="H"),
            dtype=np.complex128,
        )
        try:
            norm_inv_1 = float(onenormest(inv_operator))
        except (RuntimeError, ValueError, ZeroDivisionError):
            return float("inf")

        if not np.isfinite(norm_inv_1):
            return float("inf")
        return float(norm_1 * norm_inv_1)

    dense = np.asarray(matrix, dtype=np.complex128)
    if dense.ndim != 2 or dense.shape[0] != dense.shape[1]:
        raise ValueError(f"Ma trận phải vuông 2 chiều, nhận shape={dense.shape}.")
    if dense.shape[0] == 0:
        raise ValueError("Ma trận không được rỗng.")
    if not np.all(np.isfinite(dense)):
        raise ValueError("Ma trận đặc chứa phần tử NaN hoặc Inf.")

    return _dense_cond_l2(dense)


def _dense_cond_l2(dense: np.ndarray) -> float:
    """Tính số điều kiện chuẩn 2 trên ma trận đặc và chuẩn hóa các trường hợp suy biến về +inf."""
    with np.errstate(divide="ignore", invalid="ignore"):
        try:
            cond = float(np.linalg.cond(dense))
        except np.linalg.LinAlgError:
            return float("inf")
    if np.isnan(cond) or cond >= 1.0 / np.finfo(np.float64).eps:
        return float("inf")
    return cond


def equilibrate_matrix(
    matrix: Union[np.ndarray, csc_matrix],
    rhs: np.ndarray,
    max_iter: int = 15,
    tol: float = 1e-6,
) -> Tuple[Union[np.ndarray, csc_matrix], np.ndarray, np.ndarray, np.ndarray]:
    r"""Cân bằng tỷ lệ hàng và cột của hệ $M\mathbf{x} = \mathbf{b}$ bằng thuật toán lặp Ruiz ($\ell_\infty$).

    Biến đổi hệ tương đương $\widetilde{M}\widetilde{\mathbf{x}} = \widetilde{\mathbf{b}}$ với:

    .. math::
        \widetilde{M} = D_r M D_c, \qquad
        \widetilde{\mathbf{b}} = D_r \mathbf{b}, \qquad
        \mathbf{x} = D_c \widetilde{\mathbf{x}}

    sao cho chuẩn $\ell_\infty$ của mọi hàng và cột khác không tiến về $1$, giúp giảm mạnh số điều kiện
    khi mạch điện chứa các linh kiện chênh lệch nhiều bậc độ lớn ($10^{-4}\ \Omega \leftrightarrow 10^7\ \Omega$).

    Args:
        matrix: Ma trận hệ thống ``np.ndarray`` hoặc ``csc_matrix``.
        rhs: Vector vế phải $\mathbf{b}$ kích thước ``(N,)``.
        max_iter: Số vòng lặp Ruiz tối đa (mặc định ``15``).
        tol: Ngưỡng hội tụ chuẩn $\ell_\infty$ quanh $1.0$ (mặc định ``1e-6``).

    Returns:
        Bộ ``(M_scaled, b_scaled, d_r, d_c)`` giữ nguyên định dạng đặc/thưa của ``matrix``.
    """
    if max_iter < 1:
        raise ValueError(f"max_iter phải >= 1, nhận: {max_iter}.")
    if tol <= 0.0:
        raise ValueError(f"tol phải > 0, nhận: {tol}.")

    b_vec = np.asarray(rhs, dtype=np.complex128).ravel()

    if issparse(matrix):
        m_scaled = matrix.astype(np.complex128).tocsc(copy=True)
        n = m_scaled.shape[0]
        if m_scaled.shape != (n, n) or b_vec.shape[0] != n:
            raise ValueError("Kích thước matrix và rhs không tương thích trong equilibrate_matrix.")

        d_r = np.ones(n, dtype=np.float64)
        d_c = np.ones(n, dtype=np.float64)
        col_counts = np.diff(m_scaled.indptr)

        for _ in range(max_iter):
            abs_m = np.abs(m_scaled)
            r_max = abs_m.max(axis=1).toarray().ravel()
            c_max = abs_m.max(axis=0).toarray().ravel()

            nz_r = r_max > 0.0
            nz_c = c_max > 0.0
            err_r = float(np.max(np.abs(1.0 - r_max[nz_r]))) if np.any(nz_r) else 0.0
            err_c = float(np.max(np.abs(1.0 - c_max[nz_c]))) if np.any(nz_c) else 0.0
            if max(err_r, err_c) < tol:
                break

            alpha_r = np.ones(n, dtype=np.float64)
            alpha_c = np.ones(n, dtype=np.float64)
            alpha_r[nz_r] = 1.0 / np.sqrt(r_max[nz_r])
            alpha_c[nz_c] = 1.0 / np.sqrt(c_max[nz_c])

            if m_scaled.nnz > 0:
                m_scaled.data *= alpha_r[m_scaled.indices] * np.repeat(alpha_c, col_counts)

            d_r *= alpha_r
            d_c *= alpha_c

        b_scaled = d_r * b_vec
        return m_scaled, b_scaled, d_r, d_c

    m_dense = np.array(matrix, dtype=np.complex128, copy=True)
    if m_dense.ndim != 2 or m_dense.shape[0] != m_dense.shape[1]:
        raise ValueError(f"Ma trận phải vuông 2 chiều, nhận shape={m_dense.shape}.")
    n = m_dense.shape[0]
    if b_vec.shape[0] != n:
        raise ValueError("Kích thước matrix và rhs không tương thích trong equilibrate_matrix.")

    d_r = np.ones(n, dtype=np.float64)
    d_c = np.ones(n, dtype=np.float64)

    for _ in range(max_iter):
        abs_m = np.abs(m_dense)
        r_max = np.max(abs_m, axis=1)
        c_max = np.max(abs_m, axis=0)

        nz_r = r_max > 0.0
        nz_c = c_max > 0.0
        err_r = float(np.max(np.abs(1.0 - r_max[nz_r]))) if np.any(nz_r) else 0.0
        err_c = float(np.max(np.abs(1.0 - c_max[nz_c]))) if np.any(nz_c) else 0.0
        if max(err_r, err_c) < tol:
            break

        alpha_r = np.ones(n, dtype=np.float64)
        alpha_c = np.ones(n, dtype=np.float64)
        alpha_r[nz_r] = 1.0 / np.sqrt(r_max[nz_r])
        alpha_c[nz_c] = 1.0 / np.sqrt(c_max[nz_c])

        m_dense *= alpha_r[:, np.newaxis]
        m_dense *= alpha_c[np.newaxis, :]
        d_r *= alpha_r
        d_c *= alpha_c

    b_scaled = d_r * b_vec
    return m_dense, b_scaled, d_r, d_c


def build_synthetic_rlc_ladder(num_stages: int, frequency_hz: float = 50.0) -> CircuitGraph:
    r"""Sinh tự động mạng thang truyền tải RLC gồm ``num_stages`` tầng ($n = \text{num\_stages} + 2$ nút).

    Cấu trúc mạng gồm các nút ``GND``, ``N1``, ..., ``N_{num_stages + 1}``:
    - Nguồn áp xoay chiều ``V1`` ($220\angle 0^\circ\text{ V}$) đặt giữa ``N1`` và ``GND``.
    - Giữa mỗi cặp nút liên tiếp ``(N_k, N_{k+1})`` có các nhánh dọc $R_k = 2\ \Omega$, $L_k = 10\text{ mH}$.
    - Tại mỗi nút tầng tải ``N_{k+1}`` có nhánh rẽ song song $C_k = 20\ \mu\text{F}$ và
      $R_{\text{shunt},k} = 100\ \Omega$ nối xuống ``GND``.

    Args:
        num_stages: Số tầng mạng thang ($\ge 1$).
        frequency_hz: Tần số hoạt động $f > 0$ (Hz).

    Returns:
        Đồ thị ``CircuitGraph`` chuẩn hóa có đúng ``num_stages + 2`` nút.
    """
    if num_stages < 1:
        raise ValueError(f"Số tầng mạng thang num_stages phải >= 1, nhận: {num_stages}.")

    components: List[Dict[str, Any]] = [
        {
            "id": "V1",
            "type": "VAC",
            "n_pos": "N1",
            "n_neg": "GND",
            "magnitude": 220.0,
            "phase_deg": 0.0,
        },
        {"id": "C_in", "type": "C", "n_pos": "N1", "n_neg": "GND", "value": 20e-6},
        {"id": "Rsh_in", "type": "R", "n_pos": "N1", "n_neg": "GND", "value": 100.0},
    ]

    for stage in range(1, num_stages + 1):
        u_node = f"N{stage}"
        v_node = f"N{stage + 1}"
        components.extend(
            [
                {"id": f"R_{stage}", "type": "R", "n_pos": u_node, "n_neg": v_node, "value": 2.0},
                {"id": f"L_{stage}", "type": "L", "n_pos": u_node, "n_neg": v_node, "value": 10e-3},
                {"id": f"C_{stage}", "type": "C", "n_pos": v_node, "n_neg": "GND", "value": 20e-6},
                {
                    "id": f"Rsh_{stage}",
                    "type": "R",
                    "n_pos": v_node,
                    "n_neg": "GND",
                    "value": 100.0,
                },
            ]
        )

    circuit, _ = parse_circuit_dict(
        {
            "name": f"synthetic_rlc_ladder_{num_stages}stages",
            "default_frequency_hz": frequency_hz,
            "reference_node": "GND",
            "components": components,
        }
    )
    return circuit


def benchmark_scaling_complexity(
    node_counts: List[int] = [20, 50, 100, 200, 400],
    repeat: int = 3,
) -> Dict[str, Any]:
    r"""Thực nghiệm đo thời gian giải và ước lượng số mũ độ phức tạp $T(n) \approx c \cdot n^\alpha$.

    So sánh bộ giải thưa SuperLU (``sparse_ac_solve``) trên toàn dải ``node_counts`` và bộ giải
    đặc tự cài đặt (``custom_complex_lu_solve``) cho các mức $n \le 150$.

    Args:
        node_counts: Danh sách số nút mạng thang RLC cần khảo sát (mỗi mức $\ge 3$, ít nhất 2 mức).
        repeat: Số lần lặp lấy trung bình thời gian giải tại mỗi kích thước ($\ge 1$).

    Returns:
        Từ điển chứa ``node_counts``, ``sparse_times_ms``, ``dense_custom_times_ms``,
        ``sparse_exponent_alpha`` và ``nnz_counts``.
    """
    from ac_analyzer.solver.custom_lu import custom_complex_lu_solve
    from ac_analyzer.solver.sparse_solver import sparse_ac_solve

    if len(node_counts) < 2:
        raise ValueError("Cần ít nhất 2 mức kích thước trong node_counts để hồi quy số mũ α.")
    if repeat < 1:
        raise ValueError(f"Số lần lặp repeat phải >= 1, nhận: {repeat}.")

    actual_nodes: List[int] = []
    nnz_counts: List[int] = []
    sparse_times_ms: List[float] = []
    dense_custom_times_ms: List[Optional[float]] = []

    for target_n in node_counts:
        num_stages = max(1, int(target_n) - 2)
        circuit = build_synthetic_rlc_ladder(num_stages=num_stages, frequency_hz=50.0)
        omega = freq_to_omega(circuit.frequency_hz)

        mna_sparse = build_mna(circuit, omega=omega, sparse=True)
        assert isinstance(mna_sparse.matrix, csc_matrix)
        actual_nodes.append(circuit.num_nodes)
        nnz_counts.append(int(mna_sparse.matrix.nnz))

        # Khởi động trước 1 lượt để loại bỏ nhiễu cấp phát lần đầu khi đo quy luật lũy thừa
        _ = sparse_ac_solve(mna_sparse, circuit, compute_cond=False)

        s_elapsed = [
            sparse_ac_solve(mna_sparse, circuit, compute_cond=False).solve_time_ms
            for _ in range(repeat)
        ]
        sparse_times_ms.append(float(np.mean(s_elapsed)))

        if circuit.num_nodes <= 150:
            mna_dense = build_mna(circuit, omega=omega, sparse=False)
            _ = custom_complex_lu_solve(mna_dense, circuit, compute_cond=False)
            d_elapsed = [
                custom_complex_lu_solve(mna_dense, circuit, compute_cond=False).solve_time_ms
                for _ in range(repeat)
            ]
            dense_custom_times_ms.append(float(np.mean(d_elapsed)))
        else:
            dense_custom_times_ms.append(None)

    log_n = np.log(np.asarray(actual_nodes, dtype=np.float64))
    log_t = np.log(np.maximum(np.asarray(sparse_times_ms, dtype=np.float64), 1e-9))
    slope, _ = np.polyfit(log_n, log_t, deg=1)

    return {
        "node_counts": actual_nodes,
        "sparse_times_ms": sparse_times_ms,
        "dense_custom_times_ms": dense_custom_times_ms,
        "sparse_exponent_alpha": float(slope),
        "nnz_counts": nnz_counts,
    }


__all__ = [
    "SingularMatrixError",
    "compute_relative_residual",
    "compute_condition_number",
    "equilibrate_matrix",
    "build_synthetic_rlc_ladder",
    "benchmark_scaling_complexity",
]
