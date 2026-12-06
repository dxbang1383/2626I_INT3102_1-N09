"""[TV2] Biến đổi Phasor và tính tổng trở Z(jω) / tổng dẫn Y(jω) phức."""

from src.topology.models import Component


def to_phasor(amplitude: float, phase_deg: float) -> complex:
    """Chuyển biên độ cực đại và góc pha (độ) sang số phức Phasor."""
    raise NotImplementedError("TV2 sẽ triển khai to_phasor()")


def component_admittance(comp: Component, omega: float) -> complex:
    """Tính tổng dẫn phức Y(jω) cho phần tử thụ động R, L, C."""
    raise NotImplementedError("TV2 sẽ triển khai component_admittance()")
