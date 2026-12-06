"""[TV4] Quét tần số (AC Sweep), hàm truyền đạt H(jω) và tham số cộng hưởng."""

from src.topology.models import CircuitGraph


def run_ac_sweep(
    circuit: CircuitGraph,
    f_start: float,
    f_stop: float,
    num_points: int,
    out_node: str,
    in_source: str,
) -> dict:
    """Quét tần số theo thang logarit và trích xuất biên độ (dB), pha (deg), κ(M)."""
    raise NotImplementedError("TV4 sẽ triển khai run_ac_sweep()")


def extract_resonance_metrics(sweep_result: dict) -> dict:
    """Xác định tần số cộng hưởng f_0, dải thông BW (-3 dB) và hệ số phẩm chất Q."""
    raise NotImplementedError("TV4 sẽ triển khai extract_resonance_metrics()")
