"""[TV4] Bộ kiểm thử đơn vị toàn diện cho Tầng Giải tích Vật lý, Công suất, Tellegen & AC Sweep."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from ac_analyzer.analysis import (
    TellegenViolationError,
    analyze_resonance_stress,
    calculate_compensation_capacitor,
    compute_branch_power,
    extract_resonance_metrics,
    recover_branch_current,
    run_ac_sweep,
    simulate_reactive_compensation,
    verify_tellegen,
    verify_tellegen_from_solution,
)
from ac_analyzer.models import SweepConfig
from ac_analyzer.mna import build_mna, freq_to_omega
from ac_analyzer.solver import build_synthetic_rlc_ladder, solve_mna
from ac_analyzer.topology import parse_circuit_dict, parse_netlist

BENCHMARK_RLC_4NODE = Path(__file__).resolve().parents[1] / "benchmarks" / "01_rlc_4node.json"


def _build_series_rlc_bandpass():
    """Mạch RLC nối tiếp chuẩn: V1=10V, L1=10mH, C1=10uF, R1=10Ω (ngõ ra trên R1 tại nút N3)."""
    circuit, sweep_cfg = parse_circuit_dict(
        {
            "name": "series_rlc_bandpass",
            "default_frequency_hz": 503.292121,
            "reference_node": "GND",
            "components": [
                {"id": "V1", "type": "VAC", "n_pos": "N1", "n_neg": "GND", "magnitude": 10.0, "phase_deg": 0.0},
                {"id": "L1", "type": "L", "n_pos": "N1", "n_neg": "N2", "value": 10e-3},
                {"id": "C1", "type": "C", "n_pos": "N2", "n_neg": "N3", "value": 10e-6},
                {"id": "R1", "type": "R", "n_pos": "N3", "n_neg": "GND", "value": 10.0},
            ],
            "sweep_config": {
                "f_start_hz": 50.0,
                "f_stop_hz": 5000.0,
                "points": 1000,
                "scale": "log",
                "input_node": "N1",
                "output_node": "N3",
            },
        }
    )
    assert sweep_cfg is not None
    return circuit, sweep_cfg


# 1. Kiểm chứng bảng công suất phức từng nhánh trên benchmarks/01_rlc_4node.json tại 50 Hz
def test_01_branch_power_distribution_on_rlc_4node_50hz() -> None:
    circuit, _ = parse_netlist(BENCHMARK_RLC_4NODE)
    mna = build_mna(circuit, omega=freq_to_omega(50.0), sparse=True)
    sol = solve_mna(mna, circuit, method="sparse")

    report = compute_branch_power(circuit, sol)
    assert report.frequency_hz == pytest.approx(50.0)
    assert report.total_active_generated_w == pytest.approx(930.1496, abs=1e-3)
    assert report.total_active_consumed_w == pytest.approx(930.1496, abs=1e-3)

    by_id = {b.component_id: b for b in report.branches}

    assert by_id["R1"].active_power_w == pytest.approx(328.0302, abs=1e-3)
    assert by_id["R1"].reactive_power_var == pytest.approx(0.0, abs=1e-9)
    assert by_id["R1"].power_factor == pytest.approx(1.0, abs=1e-9)

    assert by_id["R2"].active_power_w == pytest.approx(602.1194, abs=1e-3)
    assert by_id["R2"].reactive_power_var == pytest.approx(0.0, abs=1e-9)

    assert by_id["L1"].active_power_w == pytest.approx(0.0, abs=1e-9)
    assert by_id["L1"].reactive_power_var == pytest.approx(189.1614, abs=1e-3)

    assert by_id["C1"].active_power_w == pytest.approx(0.0, abs=1e-9)
    assert by_id["C1"].reactive_power_var == pytest.approx(-1039.1543, abs=1e-3)

    assert by_id["V1"].active_power_w == pytest.approx(-930.1496, abs=1e-3)
    assert by_id["V1"].reactive_power_var == pytest.approx(849.9929, abs=1e-3)


# 2. Kiểm chứng Định lý Tellegen phức trên mạch chuẩn 4 nút
def test_02_tellegen_theorem_on_rlc_4node() -> None:
    circuit, _ = parse_netlist(BENCHMARK_RLC_4NODE)
    sol = solve_mna(build_mna(circuit, freq_to_omega(50.0), sparse=True), circuit)
    report = compute_branch_power(circuit, sol)

    check = verify_tellegen(report, raise_on_fail=True)
    assert check["passed"] is True
    assert check["abs_error"] < 1e-10
    assert check["active_balance_error"] < 1e-10
    assert abs(check["reactive_sum_var"]) < 1e-10


# 3. Kiểm chứng Định lý Tellegen trên mạch phức tạp có Máy biến áp hỗ cảm (M) và nguồn phụ thuộc (VCVS, VCCS, CCCS)
def test_03_tellegen_theorem_with_mutual_inductance_and_dependent_sources() -> None:
    circuit, _ = parse_circuit_dict(
        {
            "name": "complex_coupled_active_network",
            "default_frequency_hz": 50.0,
            "reference_node": "GND",
            "components": [
                {"id": "V1", "type": "VAC", "n_pos": "N1", "n_neg": "GND", "magnitude": 120.0, "phase_deg": 10.0},
                {"id": "R_pri", "type": "R", "n_pos": "N1", "n_neg": "N2", "value": 5.0},
                {"id": "L1", "type": "L", "n_pos": "N2", "n_neg": "GND", "value": 0.12},
                {"id": "L2", "type": "L", "n_pos": "N3", "n_neg": "GND", "value": 0.30},
                {"id": "R_sec", "type": "R", "n_pos": "N3", "n_neg": "GND", "value": 40.0},
                {"id": "M12", "type": "M", "ctrl_branch": "L1", "coupled_branch": "L2", "value": 0.15},
                {
                    "id": "E1",
                    "type": "VCVS",
                    "n_pos": "N4",
                    "n_neg": "GND",
                    "ctrl_pos": "N3",
                    "ctrl_neg": "GND",
                    "value": 2.0,
                },
                {"id": "R4", "type": "R", "n_pos": "N4", "n_neg": "GND", "value": 80.0},
                {
                    "id": "G1",
                    "type": "VCCS",
                    "n_pos": "N4",
                    "n_neg": "N5",
                    "ctrl_pos": "N2",
                    "ctrl_neg": "GND",
                    "value": 0.01,
                },
                {
                    "id": "F1",
                    "type": "CCCS",
                    "n_pos": "GND",
                    "n_neg": "N5",
                    "ctrl_branch": "R_sec",
                    "value": 1.5,
                },
                {"id": "R5", "type": "R", "n_pos": "N5", "n_neg": "GND", "value": 25.0},
            ],
        }
    )
    sol = solve_mna(build_mna(circuit, freq_to_omega(50.0), sparse=True), circuit)

    # Gọi trực tiếp recover_branch_current trên phần tử M phải ném ValueError
    m_comp = next(c for c in circuit.components if c.type == "M")
    with pytest.raises(ValueError, match="M12"):
        recover_branch_current(m_comp, circuit, sol)

    check = verify_tellegen_from_solution(circuit, sol, raise_on_fail=True)
    assert check["passed"] is True
    assert check["abs_error"] < 1e-10


# 4. Kiểm chứng phát hiện TellegenViolationError khi nghiệm điện áp nút bị làm nhiễu +5.0 V
def test_04_tellegen_violation_error_on_perturbed_solution() -> None:
    circuit, _ = parse_netlist(BENCHMARK_RLC_4NODE)
    sol = solve_mna(build_mna(circuit, freq_to_omega(50.0), sparse=True), circuit)

    corrupted_voltages = dict(sol.node_voltages)
    corrupted_voltages["N2"] = corrupted_voltages["N2"] + 5.0
    corrupted_sol = replace(sol, node_voltages=corrupted_voltages)

    corrupted_report = compute_branch_power(circuit, corrupted_sol)
    check = verify_tellegen(corrupted_report, raise_on_fail=False)
    assert check["passed"] is False

    with pytest.raises(TellegenViolationError):
        verify_tellegen(corrupted_report, raise_on_fail=True)


# 5. Kiểm chứng AC Sweep & Phân loại mạch lọc thông thấp trên 01_rlc_4node.json
def test_05_ac_sweep_lowpass_classification_and_cutoff_on_rlc_4node() -> None:
    circuit, sweep_cfg = parse_netlist(BENCHMARK_RLC_4NODE)
    assert sweep_cfg is not None

    sweep = run_ac_sweep(circuit, sweep_cfg, solver_mode="sparse")
    assert not isinstance(sweep, tuple)
    metrics = extract_resonance_metrics(sweep)

    expected_dc_gain_db = 20.0 * np.log10(50.0 / 60.0)  # ≈ -1.5836249 dB
    assert metrics["filter_type"] == "lowpass"
    assert sweep.gain_db[0] == pytest.approx(expected_dc_gain_db, abs=1e-2)
    assert metrics["f_low_3db_hz"] is None
    assert metrics["f_high_3db_hz"] == pytest.approx(127.37, abs=1.5)
    assert metrics["q_factor"] is None


# 6. Kiểm chứng Cộng hưởng chính xác trên Mạch lọc Thông dải RLC nối tiếp (f0, BW, Q, peak gain)
def test_06_bandpass_series_rlc_resonance_metrics() -> None:
    circuit, sweep_cfg = _build_series_rlc_bandpass()
    sweep, sols = run_ac_sweep(circuit, sweep_cfg, solver_mode="sparse", store_solutions=True)

    assert len(sols) == 1000
    metrics = extract_resonance_metrics(sweep)

    f0_exact = 1.0 / (2.0 * np.pi * np.sqrt(10e-3 * 10e-6))  # ≈ 503.292121 Hz
    bw_exact = 10.0 / (2.0 * np.pi * 10e-3)  # R / (2πL) ≈ 159.154943 Hz
    q_exact = f0_exact / bw_exact  # ≈ 3.162278

    assert metrics["filter_type"] == "bandpass"
    assert metrics["f_peak_hz"] == pytest.approx(f0_exact, rel=0.005)
    assert metrics["bandwidth_hz"] == pytest.approx(bw_exact, rel=0.01)
    assert metrics["q_factor"] == pytest.approx(q_exact, rel=0.01)
    assert metrics["peak_gain_db"] == pytest.approx(0.0, abs=0.02)


# 7. Kiểm chứng Mở gói Pha (Phase Unwrapping) mượt liên tục trên mạng thang RLC 6 tầng
def test_07_phase_unwrapping_continuity_on_6_stage_rlc_ladder() -> None:
    circuit = build_synthetic_rlc_ladder(num_stages=6, frequency_hz=50.0)
    sweep_cfg = SweepConfig(
        f_start_hz=1.0,
        f_stop_hz=5000.0,
        points=400,
        scale="log",
        input_node="N1",
        output_node="N7",
    )
    sweep = run_ac_sweep(circuit, sweep_cfg, solver_mode="sparse")
    phase_steps = np.abs(np.diff(sweep.phase_deg_unwrapped))
    total_phase_span = float(abs(sweep.phase_deg_unwrapped[-1] - sweep.phase_deg_unwrapped[0]))

    assert float(np.max(phase_steps)) < 180.0
    assert total_phase_span > 180.0


# 8. Kiểm chứng Cảnh báo Quá áp Cộng hưởng (|V_L|/V_in ≈ |V_C|/V_in ≈ Q ≈ 3.1623)
def test_08_resonance_overvoltage_stress_warnings() -> None:
    circuit, _ = _build_series_rlc_bandpass()
    f0 = 1.0 / (2.0 * np.pi * np.sqrt(10e-3 * 10e-6))

    stress = analyze_resonance_stress(
        circuit,
        frequency_hz=f0,
        overvoltage_ratio_threshold=1.5,
        solver_mode="sparse",
    )

    assert stress["has_overvoltage_risk"] is True
    warned_ids = {w["component_id"] for w in stress["overvoltage_warnings"]}
    assert warned_ids == {"L1", "C1"}

    q_exact = (1.0 / np.sqrt(10e-3 * 10e-6)) * 10e-3 / 10.0  # ω_0 * L / R = 3.16227766
    assert stress["component_stresses"]["L1"]["voltage_ratio"] == pytest.approx(q_exact, rel=1e-3)
    assert stress["component_stresses"]["C1"]["voltage_ratio"] == pytest.approx(q_exact, rel=1e-3)
    assert stress["component_stresses"]["R1"]["voltage_ratio"] == pytest.approx(1.0, rel=1e-3)


# 9. Kiểm chứng Công thức Tụ bù Công suất Phản kháng (cần bù và không cần bù)
def test_09_calculate_compensation_capacitor_needed_and_not_needed() -> None:
    res = calculate_compensation_capacitor(
        active_power_w=1000.0,
        reactive_power_var=1000.0,
        voltage_rms=220.0,
        frequency_hz=50.0,
        target_pf=0.95,
    )
    expected_qc = 1000.0 * (1.0 - np.tan(np.arccos(0.95)))
    expected_c = expected_qc / (2.0 * np.pi * 50.0 * (220.0**2))

    assert res["needed"] is True
    assert res["pf_initial"] == pytest.approx(1.0 / np.sqrt(2.0), abs=1e-9)
    assert res["q_comp_var"] == pytest.approx(expected_qc, rel=1e-9)
    assert res["c_comp_f"] == pytest.approx(expected_c, rel=1e-9)

    # Tải đã đạt hệ số công suất cao (cos φ = 0.98 >= 0.95)
    res_high_pf = calculate_compensation_capacitor(
        active_power_w=1000.0,
        reactive_power_var=100.0,
        voltage_rms=220.0,
        frequency_hz=50.0,
        target_pf=0.95,
    )
    assert res_high_pf["needed"] is False
    assert res_high_pf["c_comp_f"] == 0.0
    assert res_high_pf["q_comp_var"] == 0.0

    # Tải dung tính (Q <= 0)
    res_cap = calculate_compensation_capacitor(
        active_power_w=1000.0,
        reactive_power_var=-250.0,
        voltage_rms=220.0,
        frequency_hz=50.0,
        target_pf=0.95,
    )
    assert res_cap["needed"] is False
    assert res_cap["c_comp_f"] == 0.0


# 10. Kiểm chứng Mô phỏng Bù Công suất Phản kháng trên Lưới Phân phối 50 Hz
def test_10_simulate_reactive_compensation_distribution_line() -> None:
    circuit, _ = parse_circuit_dict(
        {
            "name": "distribution_feeder_50hz",
            "default_frequency_hz": 50.0,
            "reference_node": "GND",
            "components": [
                {"id": "V1", "type": "VAC", "n_pos": "N1", "n_neg": "GND", "magnitude": 220.0, "phase_deg": 0.0},
                {"id": "R_line", "type": "R", "n_pos": "N1", "n_neg": "N2", "value": 2.0},
                {"id": "R_load", "type": "R", "n_pos": "N2", "n_neg": "GND", "value": 25.0},
                {"id": "L_load", "type": "L", "n_pos": "N2", "n_neg": "GND", "value": 0.06},
            ],
        }
    )

    sim = simulate_reactive_compensation(
        circuit=circuit,
        load_pos="N2",
        load_neg="GND",
        load_component_ids=["R_load", "L_load"],
        line_component_id="R_line",
        target_pf=0.95,
        solver_mode="sparse",
    )

    assert sim["capacitor_design"]["needed"] is True
    assert sim["capacitor_design"]["c_comp_uf"] == pytest.approx(127.02, abs=0.05)

    assert sim["before"]["pf_load"] == pytest.approx(0.6020, abs=1e-3)
    assert sim["after"]["pf_load"] == pytest.approx(0.9500, abs=1e-4)

    assert sim["before"]["v_load_rms"] == pytest.approx(202.73, abs=0.05)
    assert sim["after"]["v_load_rms"] == pytest.approx(203.64, abs=0.05)
    assert sim["after"]["v_load_rms"] > sim["before"]["v_load_rms"]

    assert sim["before"]["p_line_loss_w"] == pytest.approx(362.86, abs=0.05)
    assert sim["after"]["p_line_loss_w"] == pytest.approx(147.04, abs=0.05)
    assert sim["loss_reduction_pct"] == pytest.approx(59.48, abs=0.05)

    assert sim["after"]["tellegen"]["passed"] is True
    assert sim["after"]["tellegen"]["abs_error"] < 1e-10
