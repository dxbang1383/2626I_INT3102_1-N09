"""[TV2] Biến đổi Phasor và tính tổng trở Z(jω) / tổng dẫn Y(jω) phức."""
import cmath
import math
from src.topology.models import Component


def to_phasor(amplitude: float, phase_deg: float) -> complex:
    """Chuyển biên độ cực đại và pha (độ) sang phasor theo exp(jωt).

    Trả về amplitude * exp(j * phase_deg * π / 180), không đổi sang RMS.
    """
    j = 1j
    phi = math.radians(phase_deg)
    U = amplitude * cmath.exp(j * phi)
    return U

def component_admittance(comp: Component, omega: float) -> complex:
    """Tính Y_R = 1/R, Y_L = 1/(jωL), Y_C = jωC theo exp(jωt).

    value và omega (rad/s) phải hữu hạn, lớn hơn 0; không xử lý DC.
    """
    j = 1j

    if comp.type not in ("R", "L", "C"):
        raise ValueError("Chỉ tính tổng dẫn cho R, L, C.")

    if not math.isfinite(comp.value) or comp.value <= 0:
        raise ValueError("Giá trị linh kiện phải hữu hạn và lớn hơn 0.")

    if not math.isfinite(omega) or omega <= 0:
        raise ValueError("Phân tích AC yêu cầu omega hữu hạn và lớn hơn 0.")

    if comp.type == "R":
        R = comp.value
        Y = complex(1 / R)

    elif comp.type == "L":
        L = comp.value
        Y = 1 / (j * omega * L)

    else:
        C = comp.value
        Y = j * omega * C

    return Y
