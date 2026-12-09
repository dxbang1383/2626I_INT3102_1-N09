"""[TV5] Mô-đun Trực quan hóa Khoa học (Bode, Phasor, Waveform, Grid Heatmap) & Đối chứng LTspice."""

from .bode_plot import plot_bode
from .comparator import (
    compare_with_reference,
    export_to_spice_netlist,
    format_comparison_latex_table,
    parse_ltspice_ac_export,
    plot_comparison_error,
)
from .grid_heatmap import plot_grid_voltage_heatmap
from .phasor_diagram import MAX_AUTO_PHASOR_NODES, plot_phasor
from .waveform_plot import plot_waveforms, reconstruct_waveform

__all__ = [
    "MAX_AUTO_PHASOR_NODES",
    "plot_bode",
    "plot_phasor",
    "reconstruct_waveform",
    "plot_waveforms",
    "plot_grid_voltage_heatmap",
    "export_to_spice_netlist",
    "parse_ltspice_ac_export",
    "compare_with_reference",
    "plot_comparison_error",
    "format_comparison_latex_table",
]
