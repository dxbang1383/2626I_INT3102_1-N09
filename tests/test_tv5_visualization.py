"""[TV5] Bộ kiểm thử đơn vị toàn diện cho Bộ 4 Mạch Chuẩn, Trực quan hóa Khoa học & Đối chứng LTspice."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from ac_analyzer.analysis import (
    compute_branch_power,
    extract_resonance_metrics,
    run_ac_sweep,
    verify_tellegen_from_solution,
)
from ac_analyzer.mna import build_mna, freq_to_omega, phasor_from_polar, phasor_to_polar
from ac_analyzer.solver import solve_mna
from ac_analyzer.topology import build_incidence_matrix, parse_netlist, validate_topology
from ac_analyzer.visualization import (
    compare_with_reference,
    export_to_spice_netlist,
    format_comparison_latex_table,
    parse_ltspice_ac_export,
    plot_bode,
    plot_comparison_error,
    plot_grid_voltage_heatmap,
    plot_phasor,
    plot_waveforms,
    reconstruct_waveform,
)

BENCHMARKS_DIR = Path(__file__).resolve().parents[1] / "benchmarks"
BENCHMARK_FILES = [
    "01_rlc_4node.json",
    "02_maxwell_bridge.json",
    "03_rlc_ladder_filter.json",
    "04_grid_50hz_distribution.json",
]


# 1. Kiểm định thông suốt trọn bộ 4 mạch chuẩn (01 -> 04): parse -> validate -> MNA -> solve -> Tellegen
@pytest.mark.parametrize("filename", BENCHMARK_FILES)
def test_01_all_four_benchmarks_end_to_end_tellegen(filename: str) -> None:
    circuit, sweep_cfg = parse_netlist(BENCHMARKS_DIR / filename)
    assert sweep_cfg is not None

    topo = validate_topology(circuit)
    assert topo["valid"] is True

    mna = build_mna(circuit, omega=freq_to_omega(circuit.frequency_hz), sparse=True)
    sol = solve_mna(mna, circuit, method="sparse")

    tellegen = verify_tellegen_from_solution(circuit, sol, raise_on_fail=True)
    assert tellegen["passed"] is True
    assert tellegen["abs_error"] < 1e-9


# 2. Kiểm chứng Cầu Maxwell-Wien (lệch cân bằng tại 1000 Hz vs cân bằng độc lập tần số tại 500 Hz & 2500 Hz)
def test_02_maxwell_bridge_unbalanced_and_frequency_independent_balance() -> None:
    circuit, _ = parse_netlist(BENCHMARKS_DIR / "02_maxwell_bridge.json")
    sol_unbal = solve_mna(build_mna(circuit, freq_to_omega(1000.0), sparse=True), circuit)

    v_diff = sol_unbal.node_voltages["N_A"] - sol_unbal.node_voltages["N_B"]
    mag_diff, phase_diff = phasor_to_polar(v_diff)
    assert mag_diff == pytest.approx(0.1861, abs=5e-4)
    assert phase_diff == pytest.approx(25.2529, abs=1e-2)

    # Đưa cầu về đúng điểm cân bằng lý thuyết: R4 = R2*R3/Rx = 500 Ω, C4 = Lx/(R2*R3) = 1.0 μF
    balanced_comps = []
    for comp in circuit.components:
        if comp.id == "R4":
            balanced_comps.append(replace(comp, value=500.0))
        elif comp.id == "C4":
            balanced_comps.append(replace(comp, value=1.0e-6))
        else:
            balanced_comps.append(comp)

    balanced_circuit = replace(
        circuit,
        components=balanced_comps,
        incidence_matrix=build_incidence_matrix(balanced_comps, circuit.node_to_idx),
    )

    for f_test in (500.0, 2500.0):
        sol_bal = solve_mna(build_mna(balanced_circuit, freq_to_omega(f_test), sparse=True), balanced_circuit)
        v_null = abs(sol_bal.node_voltages["N_A"] - sol_bal.node_voltages["N_B"])
        assert v_null < 1e-12


# 3. Kiểm chứng Mạng thang lọc 15 nút (03_rlc_ladder_filter.json): 6 đỉnh cộng hưởng và suy giảm < -250 dB
def test_03_rlc_ladder_filter_15_nodes_six_resonance_peaks_and_deep_rolloff() -> None:
    circuit, sweep_cfg = parse_netlist(BENCHMARKS_DIR / "03_rlc_ladder_filter.json")
    assert circuit.num_nodes == 15
    assert sweep_cfg is not None

    sweep = run_ac_sweep(circuit, sweep_cfg, solver_mode="sparse")
    gains = sweep.gain_db
    freqs = sweep.frequencies_hz

    local_peaks = [
        idx
        for idx in range(1, gains.size - 1)
        if gains[idx] > gains[idx - 1] and gains[idx] > gains[idx + 1] and gains[idx] > -15.0
    ]

    assert len(local_peaks) == 6
    first_peak_idx = local_peaks[0]
    assert freqs[first_peak_idx] == pytest.approx(383.7, abs=4.0)
    assert gains[first_peak_idx] == pytest.approx(11.9, abs=0.4)
    assert gains[-1] < -250.0


# 4. Kiểm chứng Lưới điện phân phối 50 Hz (04_grid_50hz_distribution.json): sụt áp thanh cái & công suất trạm
def test_04_distribution_grid_50hz_voltage_drops_and_substation_power() -> None:
    circuit, _ = parse_netlist(BENCHMARKS_DIR / "04_grid_50hz_distribution.json")
    sol = solve_mna(build_mna(circuit, freq_to_omega(50.0), sparse=True), circuit)
    report = compute_branch_power(circuit, sol)

    v_bus0 = abs(sol.node_voltages["BUS0"])
    v_bus1 = abs(sol.node_voltages["BUS1"])
    v_bus2 = abs(sol.node_voltages["BUS2"])
    v_bus3 = abs(sol.node_voltages["BUS3"])

    drop1 = (220.0 - v_bus1) / 220.0 * 100.0
    drop2 = (220.0 - v_bus2) / 220.0 * 100.0
    drop3 = (220.0 - v_bus3) / 220.0 * 100.0

    assert v_bus0 == pytest.approx(220.0, abs=1e-9)
    assert v_bus1 == pytest.approx(210.71, abs=0.05)
    assert drop1 == pytest.approx(4.22, abs=0.05)
    assert v_bus2 == pytest.approx(202.91, abs=0.05)
    assert drop2 == pytest.approx(7.77, abs=0.05)
    assert v_bus3 == pytest.approx(197.34, abs=0.05)
    assert drop3 == pytest.approx(10.30, abs=0.05)
    assert drop3 > 10.0
    assert report.total_active_generated_w == pytest.approx(6449.16, abs=0.5)


# 5. Kiểm chứng Xuất Biểu đồ Bode (show_condition_number=False và True) ra tệp PNG > 10 KB
def test_05_plot_bode_with_and_without_condition_number(tmp_path: Path) -> None:
    circuit, sweep_cfg = parse_netlist(BENCHMARKS_DIR / "03_rlc_ladder_filter.json")
    assert sweep_cfg is not None
    sweep = run_ac_sweep(circuit, sweep_cfg, solver_mode="sparse")
    metrics = extract_resonance_metrics(sweep)

    path_2panel = tmp_path / "bode_2panel.png"
    path_3panel = tmp_path / "bode_3panel_cond.png"

    plot_bode(sweep, save_path=path_2panel, metrics=metrics, show_condition_number=False)
    plot_bode(sweep, save_path=path_3panel, metrics=metrics, show_condition_number=True)

    assert path_2panel.exists() and path_2panel.stat().st_size > 10_240
    assert path_3panel.exists() and path_3panel.stat().st_size > 10_240


# 6. Kiểm chứng Giản đồ Vector Pha Fresnel (include_branch_currents=True)
def test_06_plot_phasor_fresnel_diagram(tmp_path: Path) -> None:
    circuit, _ = parse_netlist(BENCHMARKS_DIR / "01_rlc_4node.json")
    sol = solve_mna(build_mna(circuit, freq_to_omega(50.0), sparse=True), circuit)

    out_png = tmp_path / "phasor_4node.png"
    plot_phasor(sol, save_path=out_png, include_branch_currents=True)

    assert out_png.exists() and out_png.stat().st_size > 10_240


# 7. Kiểm chứng Khôi phục Sóng Tức thời (biên độ đỉnh sqrt(2)*V_rms, độ trễ pha Δt) và vẽ ảnh PNG
def test_07_reconstruct_and_plot_time_domain_waveforms(tmp_path: Path) -> None:
    omega = freq_to_omega(50.0)
    t = np.linspace(0.0, 0.04, num=20000, dtype=np.float64)

    v_ref = phasor_from_polar(220.0, 0.0)
    v_lag = phasor_from_polar(150.0, -36.0)  # Trễ pha 36° = 1/10 chu kỳ = 2.0 ms tại 50 Hz

    u_ref = reconstruct_waveform(v_ref, omega, t)
    u_lag = reconstruct_waveform(v_lag, omega, t)

    assert float(np.max(np.abs(u_ref))) == pytest.approx(np.sqrt(2.0) * 220.0, abs=1e-4)
    assert float(np.max(np.abs(u_lag))) == pytest.approx(np.sqrt(2.0) * 150.0, abs=1e-4)

    # Đỉnh dương đầu tiên của v_ref tại t = 0, của v_lag (-36°) tại t = (36°/360°) * 20 ms = 2.0 ms
    t_peak_lag = float(t[int(np.argmax(u_lag[:5000]))])
    expected_dt = np.deg2rad(36.0) / omega
    assert t_peak_lag == pytest.approx(expected_dt, abs=1e-5)

    circuit, _ = parse_netlist(BENCHMARKS_DIR / "01_rlc_4node.json")
    sol = solve_mna(build_mna(circuit, omega, sparse=True), circuit)
    out_png = tmp_path / "waveform_4node.png"
    plot_waveforms(circuit, sol, save_path=out_png)
    assert out_png.exists() and out_png.stat().st_size > 10_240


# 8. Kiểm chứng Bản đồ Nhiệt Sụt áp Lưới Phân phối 50 Hz
def test_08_plot_grid_voltage_heatmap(tmp_path: Path) -> None:
    circuit, _ = parse_netlist(BENCHMARKS_DIR / "04_grid_50hz_distribution.json")
    sol = solve_mna(build_mna(circuit, freq_to_omega(50.0), sparse=True), circuit)

    out_png = tmp_path / "grid_heatmap.png"
    plot_grid_voltage_heatmap(circuit, sol, nominal_voltage_v=220.0, save_path=out_png)

    assert out_png.exists() and out_png.stat().st_size > 10_240


# 9. Kiểm chứng Xuất SPICE Netlist (.cir) từ 01_rlc_4node.json
def test_09_export_to_spice_netlist_syntax(tmp_path: Path) -> None:
    circuit, sweep_cfg = parse_netlist(BENCHMARKS_DIR / "01_rlc_4node.json")
    cir_path = tmp_path / "01_rlc_4node.cir"

    content = export_to_spice_netlist(circuit, cir_path, sweep_cfg=sweep_cfg)
    assert cir_path.exists()
    assert "V1 N1 0 AC 220" in content
    assert "R1 N1 N2 10" in content
    assert "L1 N2 N3 0.05" in content
    assert "C1 N2 0 0.0001" in content
    assert ".ac dec" in content
    assert content.strip().endswith(".end")


# 10. Kiểm chứng Đọc Định dạng LTspice (Polar & Cartesian & CSV), Thống kê Sai số & Bảng LaTeX
def test_10_parse_ltspice_formats_compare_plot_and_latex_table(tmp_path: Path) -> None:
    circuit, sweep_cfg = parse_netlist(BENCHMARKS_DIR / "01_rlc_4node.json")
    assert sweep_cfg is not None
    sweep = run_ac_sweep(circuit, sweep_cfg, solver_mode="sparse")

    # Tín hiệu thực tế V(N3) = H(jω) * 220.0
    v_n3_sim = sweep.transfer_function * 220.0
    freqs = sweep.frequencies_hz

    # (a) Tạo tệp giả lập LTspice Polar .txt có hậu tố dB và ký hiệu độ °
    polar_txt = tmp_path / "ltspice_polar.txt"
    polar_lines = ["Freq.\tV(n3)"]
    for f_hz, c_val in zip(freqs, v_n3_sim):
        db = 20.0 * np.log10(abs(c_val))
        deg = float(np.rad2deg(np.angle(c_val)))
        polar_lines.append(f"{f_hz:.8e}\t({db:+.8e}dB,{deg:+.8e}\u00b0)")
    polar_txt.write_text("\n".join(polar_lines), encoding="utf-8")

    parsed_polar = parse_ltspice_ac_export(polar_txt)
    assert parsed_polar["format_detected"] == "ltspice_polar"
    assert parsed_polar["signal_name"] == "V(n3)"
    comp_polar = compare_with_reference(
        freqs, v_n3_sim, parsed_polar["frequencies_hz"], parsed_polar["values_complex"]
    )
    assert comp_polar["passed"] is True
    assert comp_polar["max_rel_mag_error_pct"] < 0.01

    # (b) Tạo tệp giả lập LTspice Cartesian .txt có nhiễu vi mô 1e-5
    rng = np.random.default_rng(12345)
    noisy_vals = v_n3_sim * (1.0 + 1e-5 * rng.standard_normal(freqs.size))
    cart_txt = tmp_path / "ltspice_cart.txt"
    cart_lines = ["Freq.\tV(n3)"]
    for f_hz, c_val in zip(freqs, noisy_vals):
        cart_lines.append(f"{f_hz:.8e}\t{c_val.real:+.8e},{c_val.imag:+.8e}")
    cart_txt.write_text("\n".join(cart_lines), encoding="utf-8")

    parsed_cart = parse_ltspice_ac_export(cart_txt)
    assert parsed_cart["format_detected"] == "ltspice_cartesian"
    comp_cart = compare_with_reference(
        freqs, v_n3_sim, parsed_cart["frequencies_hz"], parsed_cart["values_complex"]
    )
    assert comp_cart["passed"] is True
    assert comp_cart["max_rel_mag_error_pct"] < 0.01

    # (c) Tạo tệp CSV chuẩn
    csv_file = tmp_path / "ref_data.csv"
    csv_lines = ["freq_hz,real,imag"] + [
        f"{f_hz:.8e},{c_val.real:.8e},{c_val.imag:.8e}" for f_hz, c_val in zip(freqs[:20], v_n3_sim[:20])
    ]
    csv_file.write_text("\n".join(csv_lines), encoding="utf-8")
    parsed_csv = parse_ltspice_ac_export(csv_file)
    assert parsed_csv["format_detected"] == "csv_cartesian"

    # (d) Xuất biểu đồ sai số & sinh bảng LaTeX
    err_png = tmp_path / "comparison_error.png"
    plot_comparison_error(comp_cart, save_path=err_png)
    assert err_png.exists() and err_png.stat().st_size > 10_240

    latex_str = format_comparison_latex_table(
        {"01_rlc_4node_polar": comp_polar, "01_rlc_4node_cart": comp_cart}
    )
    assert r"\begin{tabular}" in latex_str
    assert r"01\_rlc\_4node\_polar" in latex_str
