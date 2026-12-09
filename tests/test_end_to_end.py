"""[Phần 6] Bộ kiểm thử tích hợp đầu cuối (End-to-End Pipeline & CLI Integration Tests)."""

import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from ac_analyzer import run_all_benchmarks, run_full_simulation
from ac_analyzer.analysis import run_ac_sweep
from ac_analyzer.topology import parse_netlist

REPO_ROOT = Path(__file__).resolve().parents[1]
MAIN_PY = REPO_ROOT / "main.py"
BENCHMARKS_DIR = REPO_ROOT / "benchmarks"


# 1. Chạy run_full_simulation trên 01_rlc_4node.json, kiểm tra đầy đủ hồ sơ xuất ra và summary.json
def test_01_run_full_simulation_rlc_4node_artifacts_and_json(tmp_path: Path) -> None:
    out_dir = tmp_path / "sim_01"
    res = run_full_simulation(
        json_path=BENCHMARKS_DIR / "01_rlc_4node.json",
        output_dir=out_dir,
    )

    expected_files = [
        "summary.json",
        "report.md",
        "01_rlc_4node.cir",
        "phasor_diagram.png",
        "waveforms.png",
        "bode_plot.png",
    ]
    for fname in expected_files:
        fpath = out_dir / fname
        assert fpath.is_file(), f"Thiếu tệp đầu ra bắt buộc: {fname}"
        assert fpath.stat().st_size > 0

    summary_data = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary_data["circuit_name"] == "01_rlc_4node"
    assert summary_data["tellegen_report"]["passed"] is True
    assert res["tellegen_report"]["passed"] is True


# 2. Chạy run_full_simulation trên 04_grid_50hz_distribution.json -> tự động sinh grid_heatmap.png
def test_02_run_full_simulation_grid_50hz_auto_detects_bus_heatmap(tmp_path: Path) -> None:
    out_dir = tmp_path / "sim_04_grid"
    res = run_full_simulation(
        json_path=BENCHMARKS_DIR / "04_grid_50hz_distribution.json",
        output_dir=out_dir,
    )

    assert "grid_heatmap" in res["artifacts"]
    heatmap_file = out_dir / "grid_heatmap.png"
    assert heatmap_file.is_file() and heatmap_file.stat().st_size > 10_240


# 3. Chạy run_full_simulation trên 02_maxwell_bridge.json với custom_lu + scaling + show_condition_number
def test_03_run_full_simulation_maxwell_custom_lu_scaling_and_cond_plot(tmp_path: Path) -> None:
    out_lu = tmp_path / "sim_02_lu"
    out_sp = tmp_path / "sim_02_sp"

    res_lu = run_full_simulation(
        json_path=BENCHMARKS_DIR / "02_maxwell_bridge.json",
        output_dir=out_lu,
        solver_mode="custom_lu",
        use_scaling=True,
        show_condition_number=True,
    )
    res_sp = run_full_simulation(
        json_path=BENCHMARKS_DIR / "02_maxwell_bridge.json",
        output_dir=out_sp,
        solver_mode="sparse",
        use_scaling=False,
        generate_plots=False,
    )

    assert np.allclose(
        res_lu["solution"].raw_solution,
        res_sp["solution"].raw_solution,
        atol=1e-11,
        rtol=0.0,
    )
    assert (out_lu / "bode_plot.png").is_file()
    assert (out_lu / "phasor_diagram.png").is_file()
    assert (out_lu / "waveforms.png").is_file()


# 4. Chạy run_full_simulation kèm compare_ref_path (.csv có nhiễu vi mô 1e-5) -> passed & sinh comparison_error.png
def test_04_run_full_simulation_with_ltspice_reference_csv(tmp_path: Path) -> None:
    circuit, sweep_cfg = parse_netlist(BENCHMARKS_DIR / "01_rlc_4node.json")
    assert sweep_cfg is not None
    sweep = run_ac_sweep(circuit, sweep_cfg, solver_mode="sparse")

    rng = np.random.default_rng(20261209)
    noisy_h = sweep.transfer_function * (1.0 + 1e-5 * rng.standard_normal(sweep.frequencies_hz.size))

    ref_csv = tmp_path / "ltspice_ref.csv"
    lines = ["freq_hz,real,imag"] + [
        f"{f:.10e},{val.real:.10e},{val.imag:.10e}"
        for f, val in zip(sweep.frequencies_hz, noisy_h)
    ]
    ref_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")

    out_dir = tmp_path / "sim_cmp"
    res = run_full_simulation(
        json_path=BENCHMARKS_DIR / "01_rlc_4node.json",
        output_dir=out_dir,
        compare_ref_path=ref_csv,
    )

    assert res["comparison"] is not None
    assert res["comparison"]["passed"] is True
    assert (out_dir / "comparison_error.png").is_file()


# 5. Chạy run_all_benchmarks -> 4 mạch thành công, bù BUS3 giảm tổn thất > 0%, α hợp lệ, sinh master_summary
def test_05_run_all_benchmarks_experiments_and_master_summaries(tmp_path: Path) -> None:
    out_root = tmp_path / "all_benchmarks_out"
    master = run_all_benchmarks(
        benchmarks_dir=BENCHMARKS_DIR,
        output_root=out_root,
        solver_mode="sparse",
        generate_plots=True,
    )

    assert len(master["benchmarks"]) == 4
    assert all(row["tellegen_passed"] is True for row in master["benchmarks"])

    comp = master["reactive_compensation_bus3"]
    assert comp is not None
    assert comp["loss_reduction_pct"] > 0.0
    assert np.isclose(comp["after"]["pf_load"], 0.95, atol=1e-3)

    alpha = master["scaling_complexity"]["sparse_exponent_alpha"]
    assert np.isfinite(alpha) and alpha < 2.2

    assert (out_root / "master_summary.md").is_file()
    assert (out_root / "master_summary.json").is_file()


# 6. Kiểm chứng CLI main.py chạy mạch đơn qua subprocess.run -> returncode == 0 & summary.json tồn tại
def test_06_cli_single_circuit_subprocess(tmp_path: Path) -> None:
    out_dir = tmp_path / "cli_single"
    proc = subprocess.run(
        [
            sys.executable,
            str(MAIN_PY),
            "--circuit",
            str(BENCHMARKS_DIR / "01_rlc_4node.json"),
            "--output-dir",
            str(out_dir),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )

    assert proc.returncode == 0, f"CLI thất bại:\nSTDOUT={proc.stdout}\nSTDERR={proc.stderr}"
    assert (out_dir / "summary.json").is_file()
    assert "01_rlc_4node" in proc.stdout


# 7. Kiểm chứng CLI main.py chạy --all-benchmarks --no-plots -> returncode == 0 & master_summary.json tồn tại
def test_07_cli_all_benchmarks_no_plots_subprocess(tmp_path: Path) -> None:
    out_dir = tmp_path / "cli_all_fast"
    proc = subprocess.run(
        [
            sys.executable,
            str(MAIN_PY),
            "--all-benchmarks",
            "--no-plots",
            "--output-dir",
            str(out_dir),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )

    assert proc.returncode == 0, f"CLI --all-benchmarks thất bại:\nSTDERR={proc.stderr}"
    assert (out_dir / "master_summary.json").is_file()
    assert (out_dir / "master_summary.md").is_file()


# 8. Kiểm chứng xử lý lỗi CLI trên mạch có nút treo (FloatingNodeError) -> returncode != 0 & stderr rõ ràng
def test_08_cli_error_handling_floating_node_exit_code(tmp_path: Path) -> None:
    bad_json = tmp_path / "bad_floating_circuit.json"
    bad_payload = {
        "name": "broken_floating_circuit",
        "default_frequency_hz": 50.0,
        "reference_node": "GND",
        "components": [
            {"id": "V1", "type": "VAC", "n_pos": "N1", "n_neg": "GND", "magnitude": 220.0},
            {"id": "R1", "type": "R", "n_pos": "N1", "n_neg": "GND", "value": 50.0},
            {"id": "R_float", "type": "R", "n_pos": "N_iso1", "n_neg": "N_iso2", "value": 10.0},
        ],
    }
    bad_json.write_text(json.dumps(bad_payload), encoding="utf-8")

    proc = subprocess.run(
        [
            sys.executable,
            str(MAIN_PY),
            "--circuit",
            str(bad_json),
            "--output-dir",
            str(tmp_path / "bad_out"),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )

    assert proc.returncode != 0
    assert "FloatingNodeError" in proc.stderr or "Tô-pô" in proc.stderr
