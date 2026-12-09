"""[TV4] Mô-đun Phân tích Công suất Phức, Định lý Tellegen, Quét Tần số, Cộng hưởng & Bù Phản kháng."""

from .ac_sweep import MIN_GAIN_MAGNITUDE, generate_frequency_grid, run_ac_sweep
from .compensation import calculate_compensation_capacitor, simulate_reactive_compensation
from .power import APPARENT_POWER_ZERO_TOL, compute_branch_power, recover_branch_current
from .resonance import (
    analyze_resonance_stress,
    classify_filter_response,
    extract_resonance_metrics,
)
from .tellegen import (
    TellegenViolationError,
    verify_tellegen,
    verify_tellegen_from_solution,
)

__all__ = [
    "APPARENT_POWER_ZERO_TOL",
    "MIN_GAIN_MAGNITUDE",
    "TellegenViolationError",
    "recover_branch_current",
    "compute_branch_power",
    "verify_tellegen",
    "verify_tellegen_from_solution",
    "generate_frequency_grid",
    "run_ac_sweep",
    "classify_filter_response",
    "extract_resonance_metrics",
    "analyze_resonance_stress",
    "calculate_compensation_capacitor",
    "simulate_reactive_compensation",
]
