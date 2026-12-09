"""[TV2] Phép biến đổi Phasor và Đại số Tổng trở / Tổng dẫn Phức trên trường C.

Chuyển đổi các đại lượng điều hòa miền thời gian sang biểu diễn Phasor hiệu dụng (RMS)
tại tần số góc ω = 2πf > 0 với kiểu số phức chuẩn `complex` / `np.complex128`:
- Điện trở R: Z_R(jω) = R,           Y_R(jω) = 1 / R
- Điện cảm L: Z_L(jω) = jωL,         Y_L(jω) = 1 / (jωL) = -j / (ωL)
- Điện dung C: Z_C(jω) = 1 / (jωC),  Y_C(jω) = jωC
- Hỗ cảm M: kiểm định điều kiện năng lượng từ trường không âm |M| <= sqrt(L1 * L2).
"""

import math
from typing import Tuple

import numpy as np

from ac_analyzer.models import Component

MUTUAL_COUPLING_REL_TOL: float = 1e-12


def _validate_positive_finite(value: float, name: str) -> float:
    """Kiểm tra tham số thực phải hữu hạn và dương nghiêm ngặt (> 0)."""
    if isinstance(value, bool):
        raise ValueError(f"Tham số '{name}' phải là số thực dương, không phải boolean.")
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"Tham số '{name}' bắt buộc hữu hạn và > 0, nhận: {value!r}.")
    return val


def freq_to_omega(frequency_hz: float) -> float:
    r"""Quy đổi tần số chu kỳ $f$ (Hz) sang tần số góc $\omega = 2\pi f$ (rad/s).

    Args:
        frequency_hz: Tần số hoạt động $f > 0$ (Hz).

    Returns:
        Tần số góc $\omega > 0$ (rad/s).

    Raises:
        ValueError: Nếu ``frequency_hz <= 0`` hoặc không hữu hạn.
    """
    f_val = _validate_positive_finite(frequency_hz, "frequency_hz")
    return float(2.0 * np.pi * f_val)


def phasor_from_polar(magnitude: float, phase_deg: float) -> complex:
    r"""Chuyển biên độ hiệu dụng và góc pha (độ) sang số phức Phasor $\dot{X} = |X| e^{j\varphi}$.

    Args:
        magnitude: Độ lớn hiệu dụng (RMS), ví dụ Volt hoặc Ampere.
        phase_deg: Góc pha ban đầu tính bằng độ (deg).

    Returns:
        Số phức Phasor kiểu ``complex``.

    Raises:
        ValueError: Nếu ``magnitude`` hoặc ``phase_deg`` không hữu hạn (NaN/Inf).
    """
    mag = float(magnitude)
    phase = float(phase_deg)
    if not math.isfinite(mag) or not math.isfinite(phase):
        raise ValueError(
            f"Biên độ và góc pha Phasor phải hữu hạn, nhận magnitude={magnitude!r}, phase_deg={phase_deg!r}."
        )
    return complex(np.complex128(mag) * np.exp(1j * np.deg2rad(phase)))


def phasor_to_polar(value: complex) -> Tuple[float, float]:
    r"""Chuyển số phức Phasor $\dot{X} \in \mathbb{C}$ sang tọa độ cực ``(magnitude, phase_deg)``.

    Args:
        value: Số phức Phasor cần quy đổi.

    Returns:
        Bộ ``(magnitude, phase_deg)`` với ``magnitude >= 0`` và ``phase_deg ∈ [-180, 180]``.

    Raises:
        ValueError: Nếu ``value`` chứa NaN hoặc Inf.
    """
    c_val = np.complex128(value)
    if not np.isfinite(c_val):
        raise ValueError(f"Giá trị Phasor không hữu hạn: {value!r}.")
    magnitude = float(np.abs(c_val))
    phase_deg = float(np.rad2deg(np.angle(c_val)))
    return magnitude, phase_deg


def component_impedance(comp: Component, omega: float) -> complex:
    r"""Tính tổng trở phức hai cực $Z(j\omega)$ của phần tử thụ động ``R``, ``L``, ``C``.

    .. math::
        Z_R(j\omega) = R, \qquad
        Z_L(j\omega) = j\omega L, \qquad
        Z_C(j\omega) = \frac{1}{j\omega C}

    Args:
        comp: Đối tượng linh kiện ``Component``.
        omega: Tần số góc $\omega > 0$ (rad/s).

    Returns:
        Tổng trở phức $Z(j\omega) \in \mathbb{C}$.

    Raises:
        ValueError: Nếu ``omega <= 0``, giá trị linh kiện ``<= 0``, hoặc loại linh kiện
            không hỗ trợ tổng trở hai cực trực tiếp.
    """
    w = _validate_positive_finite(omega, "omega")

    if comp.type == "R":
        r_val = _validate_positive_finite(comp.value, f"{comp.id}.value")
        return complex(r_val, 0.0)
    if comp.type == "L":
        l_val = _validate_positive_finite(comp.value, f"{comp.id}.value")
        return complex(1j * w * l_val)
    if comp.type == "C":
        c_val = _validate_positive_finite(comp.value, f"{comp.id}.value")
        return complex(1.0 / (1j * w * c_val))

    raise ValueError(
        f"Phần tử '{comp.id}' loại '{comp.type}' không hỗ trợ tổng trở hai cực trực tiếp Z(jω). "
        "Chỉ hỗ trợ: {'R', 'L', 'C'}."
    )


def component_admittance(comp: Component, omega: float) -> complex:
    r"""Tính tổng dẫn phức hai cực $Y(j\omega) = Z(j\omega)^{-1}$ của phần tử thụ động ``R``, ``L``, ``C``.

    .. math::
        Y_R(j\omega) = \frac{1}{R}, \qquad
        Y_L(j\omega) = \frac{1}{j\omega L}, \qquad
        Y_C(j\omega) = j\omega C

    Args:
        comp: Đối tượng linh kiện ``Component``.
        omega: Tần số góc $\omega > 0$ (rad/s).

    Returns:
        Tổng dẫn phức $Y(j\omega) \in \mathbb{C}$.

    Raises:
        ValueError: Nếu ``omega <= 0``, giá trị linh kiện ``<= 0``, hoặc loại linh kiện
            không phải ``R``, ``L``, ``C``.
    """
    w = _validate_positive_finite(omega, "omega")

    if comp.type == "R":
        r_val = _validate_positive_finite(comp.value, f"{comp.id}.value")
        return complex(1.0 / r_val, 0.0)
    if comp.type == "L":
        l_val = _validate_positive_finite(comp.value, f"{comp.id}.value")
        return complex(1.0 / (1j * w * l_val))
    if comp.type == "C":
        c_val = _validate_positive_finite(comp.value, f"{comp.id}.value")
        return complex(1j * w * c_val)

    raise ValueError(
        f"Phần tử '{comp.id}' loại '{comp.type}' không hỗ trợ tổng dẫn hai cực trực tiếp Y(jω). "
        "Chỉ hỗ trợ: {'R', 'L', 'C'}."
    )


def validate_mutual_coupling(L1: float, L2: float, M: float) -> float:
    r"""Kiểm định tính vật lý của hỗ cảm $M$ giữa hai cuộn cảm $L_1 > 0, L_2 > 0$.

    Để năng lượng từ trường tích lũy $W_m = \frac{1}{2} L_1 i_1^2 + M i_1 i_2 + \frac{1}{2} L_2 i_2^2 \ge 0$
    với mọi dòng điện, ma trận điện cảm phải nửa xác định dương:

    .. math::
        |M| \le \sqrt{L_1 L_2} \iff |k| = \frac{|M|}{\sqrt{L_1 L_2}} \le 1

    Cho phép dung sai số dấu phẩy động tương đối $1 + 10^{-12}$ khi $k = \pm 1$ (biến áp ghép chặt lý tưởng).

    Args:
        L1: Điện cảm cuộn thứ nhất $L_1 > 0$ (H).
        L2: Điện cảm cuộn thứ hai $L_2 > 0$ (H).
        M: Độ hỗ cảm có dấu $M$ (H).

    Returns:
        Hệ số ghép từ có dấu $k = M / \sqrt{L_1 L_2} \in [-1, 1]$.

    Raises:
        ValueError: Nếu $L_1 \le 0$, $L_2 \le 0$, $M$ không hữu hạn, hoặc $|k| > 1$ phi vật lý.
    """
    l1_val = _validate_positive_finite(L1, "L1")
    l2_val = _validate_positive_finite(L2, "L2")
    m_val = float(M)
    if not math.isfinite(m_val):
        raise ValueError(f"Độ hỗ cảm M phải là số thực hữu hạn, nhận: {M!r}.")

    max_m = math.sqrt(l1_val * l2_val)
    if abs(m_val) > max_m * (1.0 + MUTUAL_COUPLING_REL_TOL):
        k_bad = m_val / max_m
        raise ValueError(
            f"Hỗ cảm phi vật lý: |M| = {abs(m_val):.6g} H > sqrt(L1*L2) = {max_m:.6g} H "
            f"(hệ số ghép |k| = {abs(k_bad):.6g} > 1 vi phạm bảo toàn năng lượng từ)."
        )

    return float(m_val / max_m)


__all__ = [
    "MUTUAL_COUPLING_REL_TOL",
    "freq_to_omega",
    "phasor_from_polar",
    "phasor_to_polar",
    "component_impedance",
    "component_admittance",
    "validate_mutual_coupling",
]
