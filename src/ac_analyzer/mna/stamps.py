"""[TV2] Bộ quy tắc đóng dấu (Element Stamping Rules) cho hệ phương trình Complex MNA.

Mọi hàm đóng dấu tuân thủ nghiêm ngặt **Quy ước Dấu Thụ động (Passive Sign Convention)**:
- Nhánh có hướng từ nút dương `p` (`n_pos`) sang nút âm `q` (`n_neg`).
- Điện áp nhánh: V_branch = V_p - V_q (với V_GND = 0 ứng với chỉ số `None`).
- Phương trình KCL tại mỗi nút khác đất tính tổng đại số dòng điện **đi ra khỏi nút** bằng 0.
- Chỉ số hàng/cột MNA của nút khác đất: `mna_idx = node_idx - 1 ∈ {0, ..., n - 2}`;
  nút tham chiếu gốc (`node_idx == 0`) được biểu diễn bởi `None` và tự động bỏ qua.
"""

from typing import List, Optional

import numpy as np
from scipy.sparse import csc_matrix


class MatrixAccumulator:
    r"""Bộ tích lũy tọa độ COO độ phức tạp $O(b)$ cho ma trận MNA phức $M(j\omega)$ và vế phải $\mathbf{b}(j\omega)$.

    Lưu trữ danh sách bộ ba ``(row, col, val)`` để có thể xuất đồng nhất sang cả ma trận đặc
    ``np.ndarray`` lẫn ma trận thưa nén cột ``scipy.sparse.csc_matrix`` với kiểu ``np.complex128``.
    """

    def __init__(self, size: int) -> None:
        if size <= 0:
            raise ValueError(f"Kích thước hệ phương trình MNA phải > 0, nhận size={size}.")
        self.size: int = size
        self._rows: List[int] = []
        self._cols: List[int] = []
        self._vals: List[complex] = []
        self.rhs: np.ndarray = np.zeros(size, dtype=np.complex128)

    def add_matrix(self, r: Optional[int], c: Optional[int], val: complex) -> None:
        """Cộng dồn giá trị phức ``val`` vào ô ``(r, c)`` của ma trận (bỏ qua nếu ``r`` hoặc ``c`` là ``None``)."""
        if r is None or c is None:
            return
        if not (0 <= r < self.size and 0 <= c < self.size):
            raise IndexError(
                f"Chỉ số đóng dấu ({r}, {c}) vượt ngoài kích thước ma trận ({self.size}, {self.size})."
            )
        self._rows.append(r)
        self._cols.append(c)
        self._vals.append(complex(val))

    def add_rhs(self, r: Optional[int], val: complex) -> None:
        """Cộng dồn giá trị phức ``val`` vào phần tử ``rhs[r]`` (bỏ qua nếu ``r`` là ``None``)."""
        if r is None:
            return
        if not (0 <= r < self.size):
            raise IndexError(f"Chỉ số vế phải {r} vượt ngoài kích thước vector {self.size}.")
        self.rhs[r] += np.complex128(val)

    def to_dense(self) -> np.ndarray:
        """Kết xuất ma trận đặc ``np.ndarray`` kiểu ``np.complex128`` kích thước ``(size, size)``."""
        mat = np.zeros((self.size, self.size), dtype=np.complex128)
        if self._rows:
            np.add.at(
                mat,
                (self._rows, self._cols),
                np.asarray(self._vals, dtype=np.complex128),
            )
        return mat

    def to_csc(self) -> csc_matrix:
        """Kết xuất ma trận thưa ``scipy.sparse.csc_matrix`` kiểu ``np.complex128`` đã gộp phần tử trùng."""
        if not self._rows:
            return csc_matrix((self.size, self.size), dtype=np.complex128)
        mat = csc_matrix(
            (
                np.asarray(self._vals, dtype=np.complex128),
                (np.asarray(self._rows, dtype=np.int64), np.asarray(self._cols, dtype=np.int64)),
            ),
            shape=(self.size, self.size),
            dtype=np.complex128,
        )
        mat.sum_duplicates()
        mat.eliminate_zeros()
        return mat


def stamp_admittance(
    acc: MatrixAccumulator,
    p: Optional[int],
    q: Optional[int],
    y_val: complex,
) -> None:
    r"""Đóng dấu tổng dẫn hai cực $Y(j\omega)$ giữa cặp nút ``(p, q)`` vào khối $G = A Y_b A^T$.

    Phương trình nhánh $\dot{I} = Y(\dot{V}_p - \dot{V}_q)$ đi từ ``p`` sang ``q``:
    - $(p, p) \mathrel{+}= Y$, $(q, q) \mathrel{+}= Y$
    - $(p, q) \mathrel{-}= Y$, $(q, p) \mathrel{-}= Y$
    """
    acc.add_matrix(p, p, y_val)
    acc.add_matrix(q, q, y_val)
    acc.add_matrix(p, q, -y_val)
    acc.add_matrix(q, p, -y_val)


def stamp_current_source(
    acc: MatrixAccumulator,
    p: Optional[int],
    q: Optional[int],
    i_phasor: complex,
) -> None:
    r"""Đóng dấu nguồn dòng xoay chiều độc lập ``IAC`` có dòng $\dot{I}_s$ chảy từ ``p`` sang ``q``.

    Theo KCL (tổng dòng rời nút bằng 0):
    - Nút ``p`` có $\dot{I}_s$ rời nút $\implies \text{rhs}[p] \mathrel{-}= \dot{I}_s$
    - Nút ``q`` có $\dot{I}_s$ đi vào nút $\implies \text{rhs}[q] \mathrel{+}= \dot{I}_s$
    """
    acc.add_rhs(p, -i_phasor)
    acc.add_rhs(q, i_phasor)


def stamp_voltage_source(
    acc: MatrixAccumulator,
    p: Optional[int],
    q: Optional[int],
    k: int,
    v_phasor: complex,
) -> None:
    r"""Đóng dấu nguồn áp xoay chiều độc lập ``VAC`` với biến dòng mở rộng chỉ số ``k``.

    Phương trình ràng buộc thế nút và KCL mở rộng:
    - KCL (khối $B$): $+\dot{I}_k$ tại nút ``p``, $-\dot{I}_k$ tại nút ``q``
    - Ràng buộc áp (khối $C$): $\dot{V}_p - \dot{V}_q = \dot{V}_s \implies \text{rhs}[k] \mathrel{+}= \dot{V}_s$
    """
    acc.add_matrix(p, k, 1.0 + 0.0j)
    acc.add_matrix(q, k, -1.0 + 0.0j)
    acc.add_matrix(k, p, 1.0 + 0.0j)
    acc.add_matrix(k, q, -1.0 + 0.0j)
    acc.add_rhs(k, v_phasor)


def stamp_impedance_branch(
    acc: MatrixAccumulator,
    p: Optional[int],
    q: Optional[int],
    k: int,
    z_val: complex,
) -> None:
    r"""Đóng dấu nhánh thụ động ở dạng biến dòng nhánh mở rộng $\dot{V}_p - \dot{V}_q - Z(j\omega)\dot{I}_k = 0$.

    Dùng cho cuộn cảm tham gia ghép hỗ cảm ``M`` hoặc phần tử thụ động đóng vai trò nhánh cảm biến
    dòng ``ctrl_branch`` của ``CCCS`` / ``CCVS``. Giữ nguyên tính đối xứng phức $M^T = M$.
    """
    acc.add_matrix(p, k, 1.0 + 0.0j)
    acc.add_matrix(q, k, -1.0 + 0.0j)
    acc.add_matrix(k, p, 1.0 + 0.0j)
    acc.add_matrix(k, q, -1.0 + 0.0j)
    acc.add_matrix(k, k, -z_val)


def stamp_mutual_inductance(
    acc: MatrixAccumulator,
    k1: int,
    k2: int,
    omega: float,
    m_val: float,
) -> None:
    r"""Đóng dấu phần tử ghép hỗ cảm $M$ giữa hai biến dòng cuộn cảm ``k1`` và ``k2`` vào khối $D$.

    Hệ phương trình cuộn dây ghép từ:
    $$\dot{V}_{p_1} - \dot{V}_{q_1} - j\omega L_1 \dot{I}_{k_1} - j\omega M \dot{I}_{k_2} = 0$$
    $$\dot{V}_{p_2} - \dot{V}_{q_2} - j\omega M \dot{I}_{k_1} - j\omega L_2 \dot{I}_{k_2} = 0$$
    Đóng dấu $-j\omega M$ vào hai vị trí đối xứng ``(k1, k2)`` và ``(k2, k1)``.
    """
    z_mutual = -1j * omega * m_val
    acc.add_matrix(k1, k2, z_mutual)
    acc.add_matrix(k2, k1, z_mutual)


def stamp_vccs(
    acc: MatrixAccumulator,
    p: Optional[int],
    q: Optional[int],
    cp: Optional[int],
    cn: Optional[int],
    g_val: float,
) -> None:
    r"""Đóng dấu nguồn dòng phụ thuộc áp ``VCCS``: $\dot{I} = g_m (\dot{V}_{cp} - \dot{V}_{cn})$ từ ``p`` sang ``q``."""
    g_complex = complex(g_val, 0.0)
    acc.add_matrix(p, cp, g_complex)
    acc.add_matrix(p, cn, -g_complex)
    acc.add_matrix(q, cp, -g_complex)
    acc.add_matrix(q, cn, g_complex)


def stamp_vcvs(
    acc: MatrixAccumulator,
    p: Optional[int],
    q: Optional[int],
    cp: Optional[int],
    cn: Optional[int],
    k: int,
    mu_val: float,
) -> None:
    r"""Đóng dấu nguồn áp phụ thuộc áp ``VCVS`` với biến dòng ngõ ra ``k``:
    $\dot{V}_p - \dot{V}_q - \mu (\dot{V}_{cp} - \dot{V}_{cn}) = 0$.
    """
    mu_complex = complex(mu_val, 0.0)
    acc.add_matrix(p, k, 1.0 + 0.0j)
    acc.add_matrix(q, k, -1.0 + 0.0j)
    acc.add_matrix(k, p, 1.0 + 0.0j)
    acc.add_matrix(k, q, -1.0 + 0.0j)
    acc.add_matrix(k, cp, -mu_complex)
    acc.add_matrix(k, cn, mu_complex)


def stamp_cccs(
    acc: MatrixAccumulator,
    p: Optional[int],
    q: Optional[int],
    k_ctrl: int,
    beta_val: float,
) -> None:
    r"""Đóng dấu nguồn dòng phụ thuộc dòng ``CCCS``: $\dot{I} = \beta \dot{I}_{k_{\text{ctrl}}}$ từ ``p`` sang ``q``."""
    beta_complex = complex(beta_val, 0.0)
    acc.add_matrix(p, k_ctrl, beta_complex)
    acc.add_matrix(q, k_ctrl, -beta_complex)


def stamp_ccvs(
    acc: MatrixAccumulator,
    p: Optional[int],
    q: Optional[int],
    k_ctrl: int,
    k_out: int,
    r_val: float,
) -> None:
    r"""Đóng dấu nguồn áp phụ thuộc dòng ``CCVS`` với dòng điều khiển ``k_ctrl`` và dòng ngõ ra ``k_out``:
    $\dot{V}_p - \dot{V}_q - r_m \dot{I}_{k_{\text{ctrl}}} = 0$.
    """
    r_complex = complex(r_val, 0.0)
    acc.add_matrix(p_out := p, k_out, 1.0 + 0.0j)
    acc.add_matrix(q_out := q, k_out, -1.0 + 0.0j)
    acc.add_matrix(k_out, p_out, 1.0 + 0.0j)
    acc.add_matrix(k_out, q_out, -1.0 + 0.0j)
    acc.add_matrix(k_out, k_ctrl, -r_complex)


__all__ = [
    "MatrixAccumulator",
    "stamp_admittance",
    "stamp_current_source",
    "stamp_voltage_source",
    "stamp_impedance_branch",
    "stamp_mutual_inductance",
    "stamp_vccs",
    "stamp_vcvs",
    "stamp_cccs",
    "stamp_ccvs",
]
