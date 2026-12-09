r"""[Phần 6] Trục điều phối đường ống mô phỏng End-to-End kết nối 5 tầng (TV1 -> TV5).

Cung cấp hai điểm vào điều phối trung tâm:
- ``run_full_simulation``: thực thi trọn vẹn luồng Tô-pô -> Complex MNA -> Solver -> Công suất /
  Tellegen / AC Sweep / Ứng suất Cộng hưởng -> Đồ thị / SPICE / LTspice / Báo cáo JSON & Markdown.
- ``run_all_benchmarks``: chạy toàn bộ bộ mạch chuẩn trong ``benchmarks/`` kèm 2 thí nghiệm chuyên sâu
  (bù công suất phản kháng tại ``BUS3`` và khảo sát độ phức tạp mở rộng $O(n^\alpha)$).
"""

from dataclasses import fields, is_dataclass
import json
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from scipy.sparse import issparse

from ac_analyzer.analysis import (
    analyze_resonance_stress,
    compute_branch_power,
    extract_resonance_metrics,
    run_ac_sweep,
    simulate_reactive_compensation,
    verify_tellegen,
)
from ac_analyzer.mna import (
    analyze_mna_properties,
    build_mna,
    freq_to_omega,
    phasor_to_polar,
)
from ac_analyzer.models import CircuitGraph, PowerReport, SolutionState, SweepConfig, SweepResult
from ac_analyzer.solver import benchmark_scaling_complexity, solve_mna
from ac_analyzer.topology import (
    parse_netlist,
    validate_topology,
    verify_kirchhoff_orthogonality,
)
from ac_analyzer.visualization import (
    compare_with_reference,
    export_to_spice_netlist,
    parse_ltspice_ac_export,
    plot_bode,
    plot_comparison_error,
    plot_grid_voltage_heatmap,
    plot_phasor,
    plot_waveforms,
)

_SPICE_V_SIGNAL_RE = re.compile(r"^[vV]\(\s*([^)]+?)\s*\)$")
_ARRAY_INLINE_LIMIT: int = 64


def _serialize_json_safe(obj: Any) -> Any:
    """Chuyển đổi đệ quy mọi đối tượng khoa học (complex, ndarray, dataclass, Path) sang kiểu chuẩn JSON."""
    if obj is None or isinstance(obj, (str, bool, int)):
        return obj

    if isinstance(obj, float):
        return obj if math.isfinite(obj) else str(obj)

    if isinstance(obj, (np.bool_,)):
        return bool(obj)

    if isinstance(obj, (np.integer,)):
        return int(obj)

    if isinstance(obj, (np.floating,)):
        val = float(obj)
        return val if math.isfinite(val) else str(val)

    if isinstance(obj, (complex, np.complexfloating)):
        c_val = complex(obj)
        if not (math.isfinite(c_val.real) and math.isfinite(c_val.imag)):
            return {"real": str(c_val.real), "imag": str(c_val.imag), "mag": None, "phase_deg": None}
        mag, deg = phasor_to_polar(c_val)
        return {
            "real": float(c_val.real),
            "imag": float(c_val.imag),
            "mag": mag,
            "phase_deg": deg,
        }

    if isinstance(obj, Path):
        return str(obj)

    if issparse(obj):
        return {
            "type": type(obj).__name__,
            "shape": list(obj.shape),
            "nnz": int(obj.nnz),
        }

    if isinstance(obj, np.ndarray):
        if obj.size <= _ARRAY_INLINE_LIMIT:
            return [_serialize_json_safe(item) for item in obj.tolist()]
        if np.iscomplexobj(obj):
            mags = np.abs(obj)
            return {
                "summary_type": "ndarray_complex",
                "shape": list(obj.shape),
                "dtype": str(obj.dtype),
                "min_mag": _serialize_json_safe(float(np.nanmin(mags))),
                "max_mag": _serialize_json_safe(float(np.nanmax(mags))),
                "first": _serialize_json_safe(complex(obj.flat[0])),
                "last": _serialize_json_safe(complex(obj.flat[-1])),
            }
        return {
            "summary_type": "ndarray_float",
            "shape": list(obj.shape),
            "dtype": str(obj.dtype),
            "min": _serialize_json_safe(float(np.nanmin(obj))),
            "max": _serialize_json_safe(float(np.nanmax(obj))),
            "first": _serialize_json_safe(float(obj.flat[0])),
            "last": _serialize_json_safe(float(obj.flat[-1])),
        }

    if is_dataclass(obj) and not isinstance(obj, type):
        return {
            f.name: _serialize_json_safe(getattr(obj, f.name))
            for f in fields(obj)
        }

    if isinstance(obj, dict):
        return {str(k): _serialize_json_safe(v) for k, v in obj.items()}

    if isinstance(obj, (list, tuple, set, frozenset)):
        return [_serialize_json_safe(item) for item in obj]

    return str(obj)


def _detect_distribution_grid(
    circuit: CircuitGraph,
    nominal_voltage_v: Optional[float],
) -> Tuple[bool, float]:
    """Nhận diện mạng lưới phân phối điện (có từ 2 thanh cái ``BUS*`` hoặc chỉ định ``nominal_voltage_v``)."""
    bus_count = sum(
        1
        for node in circuit.node_to_idx
        if node != circuit.reference_node and node.upper().startswith("BUS")
    )
    is_grid = (bus_count >= 2) or (nominal_voltage_v is not None)

    if nominal_voltage_v is not None:
        v_nom = float(nominal_voltage_v)
    else:
        first_vac = next((c for c in circuit.components if c.type == "VAC"), None)
        v_nom = float(first_vac.magnitude) if (first_vac is not None and first_vac.magnitude > 0.0) else 220.0

    return is_grid, v_nom


def _select_simulation_signal_for_reference(
    circuit: CircuitGraph,
    sweep_cfg: Optional[SweepConfig],
    sweep_res: Optional[SweepResult],
    ref_parsed: Dict[str, Any],
    solver_mode: str,
    use_scaling: bool,
) -> Tuple[np.ndarray, np.ndarray, str]:
    """Căn chỉnh thông minh đại lượng mô phỏng (H(jω) hoặc V(node)) khớp với tệp xuất từ LTspice."""
    ref_freqs = np.asarray(ref_parsed["frequencies_hz"], dtype=np.float64)
    ref_vals = np.asarray(ref_parsed["values_complex"], dtype=np.complex128)
    sig_name = str(ref_parsed.get("signal_name", "")).strip()

    node_lookup_ci = {name.lower(): name for name in circuit.node_to_idx}

    # Trường hợp 1: Tệp LTspice khai báo tường minh điện thế nút V(node)
    match_v = _SPICE_V_SIGNAL_RE.match(sig_name)
    if match_v:
        raw_target = match_v.group(1).strip().lower()
        if raw_target in node_lookup_ci:
            target_node = node_lookup_ci[raw_target]
            return _evaluate_node_voltage_across_freqs(
                circuit=circuit,
                target_node=target_node,
                sweep_cfg=sweep_cfg,
                sweep_res=sweep_res,
                ref_freqs=ref_freqs,
                solver_mode=solver_mode,
                use_scaling=use_scaling,
            )

    # Trường hợp 2: Có kết quả AC Sweep (mặc định so sánh với H(jω), hoặc tự nhận diện V(output_node))
    if sweep_res is not None and sweep_cfg is not None:
        h_curve = sweep_res.transfer_function
        s_freqs = sweep_res.frequencies_hz

        # Kiểm tra xem nguồn đầu vào có biên độ cố định khác 1V và tệp CSV chứa trực tiếp V_out hay H(jω)
        in_vac = next(
            (
                c
                for c in circuit.components
                if c.type == "VAC"
                and (
                    (c.n_pos == sweep_cfg.input_node and c.n_neg == circuit.reference_node)
                    or (c.n_neg == sweep_cfg.input_node and c.n_pos == circuit.reference_node)
                )
            ),
            None,
        )
        if in_vac is not None and abs(abs(in_vac.phasor) - 1.0) > 1e-6:
            sign = 1.0 if in_vac.n_pos == sweep_cfg.input_node else -1.0
            v_out_curve = h_curve * (sign * in_vac.phasor)
            ref_peak = float(np.max(np.abs(ref_vals)))
            h_peak = float(np.max(np.abs(h_curve)))
            v_peak = float(np.max(np.abs(v_out_curve)))
            if abs(ref_peak - v_peak) < 0.05 * max(v_peak, 1e-12) and abs(ref_peak - h_peak) > 0.5 * max(v_peak, 1.0):
                return s_freqs, v_out_curve, f"V({sweep_cfg.output_node})"

        return s_freqs, h_curve, f"H({sweep_cfg.output_node}/{sweep_cfg.input_node})"

    # Trường hợp 3: Không có AC Sweep -> giải trực tiếp trên lưới tần số tham chiếu tại nút đầu ra
    fallback_node = (
        sweep_cfg.output_node
        if (sweep_cfg is not None and sweep_cfg.output_node in circuit.node_to_idx)
        else next(n for n in circuit.node_to_idx if n != circuit.reference_node)
    )
    return _evaluate_node_voltage_across_freqs(
        circuit=circuit,
        target_node=fallback_node,
        sweep_cfg=sweep_cfg,
        sweep_res=None,
        ref_freqs=ref_freqs,
        solver_mode=solver_mode,
        use_scaling=use_scaling,
    )


def _evaluate_node_voltage_across_freqs(
    circuit: CircuitGraph,
    target_node: str,
    sweep_cfg: Optional[SweepConfig],
    sweep_res: Optional[SweepResult],
    ref_freqs: np.ndarray,
    solver_mode: str,
    use_scaling: bool,
) -> Tuple[np.ndarray, np.ndarray, str]:
    """Trích xuất đáp ứng điện thế nút ``V(target_node)`` phục vụ đối chiếu với LTspice."""
    if sweep_res is not None and sweep_cfg is not None and target_node == sweep_cfg.output_node:
        in_vac = next(
            (
                c
                for c in circuit.components
                if c.type == "VAC"
                and c.n_pos == sweep_cfg.input_node
                and c.n_neg == circuit.reference_node
            ),
            None,
        )
        if in_vac is not None:
            return (
                sweep_res.frequencies_hz,
                sweep_res.transfer_function * in_vac.phasor,
                f"V({target_node})",
            )

    use_sparse = solver_mode.strip().lower() == "sparse"
    v_sim = np.empty(ref_freqs.size, dtype=np.complex128)
    for idx, f_hz in enumerate(ref_freqs):
        mna = build_mna(circuit, omega=freq_to_omega(float(f_hz)), sparse=use_sparse)
        sol = solve_mna(mna, circuit, method=solver_mode, use_scaling=use_scaling)
        v_sim[idx] = sol.node_voltages[target_node]
    return ref_freqs, v_sim, f"V({target_node})"


def _write_single_simulation_markdown(
    report_path: Path,
    circuit: CircuitGraph,
    solver_mode: str,
    use_scaling: bool,
    topo_report: Dict[str, Any],
    ortho_report: Dict[str, float],
    mna_props: Dict[str, Any],
    sol: SolutionState,
    power_report: PowerReport,
    tellegen_report: Dict[str, Any],
    resonance_metrics: Optional[Dict[str, Any]],
    stress_report: Dict[str, Any],
    comparison_result: Optional[Dict[str, Any]],
    artifacts: Dict[str, str],
) -> None:
    """Sinh báo cáo kỹ thuật định dạng Markdown (UTF-8) cho một lần mô phỏng mạch điện."""
    lines: List[str] = [
        f"# Báo cáo Phân tích Mạng lưới Điện Xoay chiều: `{circuit.name}`",
        "",
        "## 1. Tổng quan Tô-pô, Ma trận Complex MNA & Giải tích Số (Tầng 1–3)",
        f"- **Tần số cơ sở**: `{circuit.frequency_hz:.4f} Hz` ($\\omega = {sol.omega:.6f}\\text{{ rad/s}}$)",
        f"- **Nút tham chiếu gốc**: `{circuit.reference_node}`",
        f"- **Quy mô đồ thị**: `{circuit.num_nodes}` nút (`{circuit.num_non_ref_nodes}` nút ẩn), "
        f"`{circuit.num_branches}` nhánh vật lý, $\\operatorname{{rank}}(A) = {topo_report['incidence_rank']}$",
        f"- **Kiểm chứng trực giao Kirchhoff**: $\\|AN\\|_\\infty = {ortho_report['orthogonality_error']:.3e}$, "
        f"sai số Tellegen hình học $= {ortho_report['tellegen_geometric_error']:.3e}$",
        f"- **Cấu trúc ma trận $M(j\\omega)$**: kích thước `{mna_props['shape']}`, `nnz = {mna_props['nnz']}` "
        f"(độ thưa `{mna_props['sparsity_ratio'] * 100.0:.2f}%`), "
        f"đối xứng phức `M^T = M`: `{mna_props['is_complex_symmetric']}`, "
        f"Hermitian `M^H = M`: `{mna_props['is_hermitian']}`",
        f"- **Bộ giải tuyến tính**: `{solver_mode}` (`use_scaling={use_scaling}`) | "
        f"$\\kappa(M) = {sol.condition_number:.6g}$ | "
        f"Sai số phần dư tương đối $= {sol.relative_residual:.3e}$ | "
        f"Thời gian giải $= {sol.solve_time_ms:.4f} ms`",
        "",
        "## 2. Phân bố Điện thế Phức tại Các Nút (RMS)",
        "",
        "| Nút | Phần thực Re(V) [V] | Phần ảo Im(V) [V] | Biên độ hiệu dụng |V| [V] | Góc pha φ [°] |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]

    for node_name, v_val in sol.node_voltages.items():
        mag, deg = phasor_to_polar(v_val)
        lines.append(
            f"| `{node_name}` | `{v_val.real:+.6f}` | `{v_val.imag:+.6f}` | `{mag:.6f}` | `{deg:+.4f}°` |"
        )

    lines.extend(
        [
            "",
            "## 3. Phân bố Công suất Phức Từng Nhánh & Kiểm định Tellegen (Tầng 4)",
            "",
            "| Phần tử | Loại | |V| [V] | |I| [A] | P [W] | Q [VAr] | |S| [VA] | cos(φ) |",
            "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )

    for bp in power_report.branches:
        lines.append(
            f"| `{bp.component_id}` | `{bp.component_type}` | `{abs(bp.voltage):.4f}` | "
            f"`{abs(bp.current):.4f}` | `{bp.active_power_w:+.4f}` | `{bp.reactive_power_var:+.4f}` | "
            f"`{bp.apparent_power_va:.4f}` | `{bp.power_factor:+.4f}` |"
        )

    tellegen_badge = "ĐẠT (PASSED)" if tellegen_report["passed"] else "KHÔNG ĐẠT (FAILED)"
    lines.extend(
        [
            "",
            f"- **Tổng công suất tác dụng phát**: `{power_report.total_active_generated_w:.6f} W`",
            f"- **Tổng công suất tác dụng tiêu thụ**: `{power_report.total_active_consumed_w:.6f} W`",
            f"- **Kiểm định Định lý Tellegen**: **{tellegen_badge}** "
            f"($|\\sum \\dot{{S}}_k| = {tellegen_report['abs_error']:.3e}\\text{{ VA}}$, "
            f"sai số tương đối $= {tellegen_report['rel_error']:.3e}$)",
            "",
            "## 4. Đáp ứng Tần số AC Sweep & Cảnh báo Ứng suất Quá áp Cộng hưởng",
        ]
    )

    if resonance_metrics is not None:
        bw_str = (
            f"{resonance_metrics['bandwidth_hz']:.3f} Hz"
            if resonance_metrics["bandwidth_hz"] is not None
            else "N/A"
        )
        q_str = (
            f"{resonance_metrics['q_factor']:.4f}"
            if resonance_metrics["q_factor"] is not None
            else "N/A"
        )
        lines.extend(
            [
                f"- **Phân loại đáp ứng mạch lọc**: `{resonance_metrics['filter_type']}`",
                f"- **Đỉnh độ lợi**: `{resonance_metrics['peak_gain_db']:.4f} dB` tại "
                f"`f_peak = {resonance_metrics['f_peak_hz']:.4f} Hz`",
                f"- **Dải thông (-3 dB)**: `{bw_str}` | **Hệ số phẩm chất Q**: `{q_str}`",
                f"- **Số điều kiện cực đại trên dải quét**: `$\\kappa_{{\\max}}(M) = {resonance_metrics['max_condition_number']:.4g}$` "
                f"tại `{resonance_metrics['f_max_condition_hz']:.2f} Hz`",
            ]
        )
    else:
        lines.append("- *Không thực hiện quét tần số AC Sweep trong phiên chạy này.*")

    lines.append(
        f"- **Kiểm tra quá áp tại `f = {stress_report['frequency_hz']:.3f} Hz`**: "
        f"Tỷ số áp cực đại `|V_max| / V_ref = {stress_report['max_voltage_ratio']:.4f}` "
        f"(`has_overvoltage_risk = {stress_report['has_overvoltage_risk']}`)"
    )
    for warn in stress_report["overvoltage_warnings"]:
        lines.append(f"  - {warn['message']}")

    if comparison_result is not None:
        comp_status = "ĐẠT" if comparison_result["passed"] else "KHÔNG ĐẠT"
        lines.extend(
            [
                "",
                "## 5. Kết quả Kiểm định Chéo với LTspice",
                f"- **Trạng thái đối chứng**: **{comp_status}** (`{comparison_result['num_points_compared']}` điểm tần số)",
                f"- **Sai số biên độ tương đối cực đại**: `{comparison_result['max_rel_mag_error_pct']:.4e} %` "
                f"(RMSE $= {comparison_result['mag_rmse']:.4e}$)",
                f"- **Sai số góc pha cực đại**: `{comparison_result['max_phase_error_deg']:.4e}°` "
                f"(RMSE $= {comparison_result['phase_rmse_deg']:.4e}°`)",
            ]
        )

    lines.extend(["", "## 6. Danh mục Hồ sơ & Tệp Đầu ra (Tầng 5)"])
    for key, path_val in artifacts.items():
        lines.append(f"- `{key}`: `{path_val}`")

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_full_simulation(
    json_path: Union[str, Path],
    output_dir: Union[str, Path] = "outputs",
    solver_mode: str = "sparse",
    use_scaling: bool = False,
    do_sweep: bool = True,
    show_condition_number: bool = False,
    export_spice: bool = True,
    generate_plots: bool = True,
    compare_ref_path: Optional[Union[str, Path]] = None,
    nominal_voltage_v: Optional[float] = None,
) -> Dict[str, Any]:
    """Thực thi trọn vẹn đường ống mô phỏng 5 tầng từ tệp JSON Netlist tới hồ sơ báo cáo & đồ thị.

    Args:
        json_path: Đường dẫn tệp JSON mô tả mạch điện xoay chiều.
        output_dir: Thư mục đích lưu trữ các tệp kết quả xuất ra.
        solver_mode: Phương pháp giải hệ phức (``"sparse"`` dùng SuperLU hoặc ``"custom_lu"``).
        use_scaling: Bật/tắt cân bằng tỷ lệ lặp Ruiz trước khi giải hệ tuyến tính.
        do_sweep: Cho phép chạy quét tần số AC Sweep nếu tệp JSON có cấu hình ``sweep_config``.
        show_condition_number: Hiển thị thêm khung thứ 3 vẽ $\\log_{10}\\kappa(M(j\\omega))$ trên biểu đồ Bode.
        export_spice: Tự động xuất tệp SPICE netlist ``.cir`` tương thích LTspice.
        generate_plots: Bật/tắt xuất các tệp đồ thị PNG độ phân giải 300 DPI.
        compare_ref_path: Đường dẫn tùy chọn tới tệp dữ liệu tham chiếu LTspice (``.txt`` / ``.csv``).
        nominal_voltage_v: Điện áp định mức lưới để xuất bản đồ nhiệt sụt áp (tự động nhận diện nếu có ``BUS*``).

    Returns:
        Từ điển tổng hợp toàn bộ đối tượng kết quả trung gian và đường dẫn tệp ``artifacts``.
    """
    netlist_file = Path(json_path)

    # Tầng 1 — Hình học Tô-pô (TV1)
    circuit, sweep_cfg = parse_netlist(netlist_file)
    topology_report = validate_topology(circuit)
    orthogonality_report = verify_kirchhoff_orthogonality(circuit.incidence_matrix)

    # Tầng 2 — Đại số Phức & MNA (TV2)
    omega_0 = freq_to_omega(circuit.frequency_hz)
    use_sparse_matrix = solver_mode.strip().lower() == "sparse"
    mna_sys = build_mna(circuit, omega=omega_0, sparse=use_sparse_matrix)
    mna_properties = analyze_mna_properties(mna_sys)

    # Tầng 3 — Giải tích Số trên Trường Số phức C (TV3)
    sol = solve_mna(mna_sys, circuit, method=solver_mode, use_scaling=use_scaling)

    # Tầng 4 — Giải tích Vật lý, Công suất & Đáp ứng Tần số (TV4)
    power_report = compute_branch_power(circuit, sol)
    tellegen_report = verify_tellegen(power_report, raise_on_fail=True)

    sweep_res: Optional[SweepResult] = None
    resonance_metrics: Optional[Dict[str, Any]] = None
    if do_sweep and sweep_cfg is not None:
        raw_sweep = run_ac_sweep(
            circuit,
            sweep_cfg,
            solver_mode=solver_mode,
            use_scaling=use_scaling,
            store_solutions=False,
        )
        assert isinstance(raw_sweep, SweepResult)
        sweep_res = raw_sweep
        resonance_metrics = extract_resonance_metrics(sweep_res)

    if resonance_metrics is not None and (
        resonance_metrics["filter_type"] == "bandpass"
        or float(resonance_metrics["peak_gain_db"]) > 1.0
    ):
        freq_stress = float(resonance_metrics["f_peak_hz"])
    else:
        freq_stress = float(circuit.frequency_hz)

    stress_report = analyze_resonance_stress(
        circuit,
        frequency_hz=freq_stress,
        solver_mode=solver_mode,
    )

    # Tầng 5 — Trực quan hóa, Xuất SPICE, Đối chứng LTspice & Báo cáo Tự động (TV5)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    artifacts: Dict[str, str] = {}

    if export_spice:
        cir_path = out_dir / f"{netlist_file.stem}.cir"
        export_to_spice_netlist(circuit, cir_path, sweep_cfg=sweep_cfg)
        artifacts["spice_netlist"] = str(cir_path)

    if generate_plots:
        phasor_path = out_dir / "phasor_diagram.png"
        plot_phasor(sol, save_path=phasor_path, include_branch_currents=True)
        artifacts["phasor_diagram"] = str(phasor_path)

        waveform_path = out_dir / "waveforms.png"
        plot_waveforms(circuit, sol, save_path=waveform_path)
        artifacts["waveforms"] = str(waveform_path)

        if sweep_res is not None:
            bode_path = out_dir / "bode_plot.png"
            plot_bode(
                sweep_res,
                save_path=bode_path,
                metrics=resonance_metrics,
                show_condition_number=show_condition_number,
            )
            artifacts["bode_plot"] = str(bode_path)

        is_grid, v_nom = _detect_distribution_grid(circuit, nominal_voltage_v)
        if is_grid:
            heatmap_path = out_dir / "grid_heatmap.png"
            plot_grid_voltage_heatmap(
                circuit,
                sol,
                nominal_voltage_v=v_nom,
                save_path=heatmap_path,
            )
            artifacts["grid_heatmap"] = str(heatmap_path)

    comparison_result: Optional[Dict[str, Any]] = None
    if compare_ref_path is not None:
        ref_parsed = parse_ltspice_ac_export(compare_ref_path)
        sim_freqs, sim_vals, matched_signal = _select_simulation_signal_for_reference(
            circuit=circuit,
            sweep_cfg=sweep_cfg,
            sweep_res=sweep_res,
            ref_parsed=ref_parsed,
            solver_mode=solver_mode,
            use_scaling=use_scaling,
        )
        comparison_result = compare_with_reference(
            sim_freqs_hz=sim_freqs,
            sim_complex=sim_vals,
            ref_freqs_hz=ref_parsed["frequencies_hz"],
            ref_complex=ref_parsed["values_complex"],
        )
        comparison_result["signal_compared"] = matched_signal
        comparison_result["reference_format"] = ref_parsed["format_detected"]

        if generate_plots:
            comp_plot_path = out_dir / "comparison_error.png"
            plot_comparison_error(comparison_result, save_path=comp_plot_path)
            artifacts["comparison_error"] = str(comp_plot_path)

    summary_json_path = out_dir / "summary.json"
    report_md_path = out_dir / "report.md"
    artifacts["summary_json"] = str(summary_json_path)
    artifacts["report_md"] = str(report_md_path)

    summary_payload = {
        "circuit_name": circuit.name,
        "source_json": str(netlist_file),
        "solver_mode": solver_mode,
        "use_scaling": use_scaling,
        "topology_report": topology_report,
        "orthogonality_report": orthogonality_report,
        "mna_properties": mna_properties,
        "solution": sol,
        "power_report": power_report,
        "tellegen_report": tellegen_report,
        "sweep_result": sweep_res,
        "resonance_metrics": resonance_metrics,
        "stress_report": stress_report,
        "comparison": comparison_result,
        "artifacts": artifacts,
    }
    summary_json_path.write_text(
        json.dumps(_serialize_json_safe(summary_payload), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    _write_single_simulation_markdown(
        report_path=report_md_path,
        circuit=circuit,
        solver_mode=solver_mode,
        use_scaling=use_scaling,
        topo_report=topology_report,
        ortho_report=orthogonality_report,
        mna_props=mna_properties,
        sol=sol,
        power_report=power_report,
        tellegen_report=tellegen_report,
        resonance_metrics=resonance_metrics,
        stress_report=stress_report,
        comparison_result=comparison_result,
        artifacts=artifacts,
    )

    return {
        "circuit": circuit,
        "topology_report": topology_report,
        "orthogonality_report": orthogonality_report,
        "mna_properties": mna_properties,
        "solution": sol,
        "power_report": power_report,
        "tellegen_report": tellegen_report,
        "sweep_result": sweep_res,
        "resonance_metrics": resonance_metrics,
        "stress_report": stress_report,
        "comparison": comparison_result,
        "artifacts": artifacts,
    }


def _write_master_summary_markdown(
    md_path: Path,
    bench_summaries: List[Dict[str, Any]],
    compensation_exp: Optional[Dict[str, Any]],
    complexity_exp: Dict[str, Any],
    solver_mode: str,
    use_scaling: bool,
) -> None:
    """Sinh báo cáo tổng hợp toàn cục ``master_summary.md`` bằng tiếng Việt."""
    lines: List[str] = [
        "# Báo cáo Tổng hợp Kiểm chứng Hệ thống Phân tích Mạng lưới Điện Xoay chiều",
        "",
        f"- **Chế độ giải tuyến tính**: `{solver_mode}` (`use_scaling={use_scaling}`)",
        f"- **Tổng số mạch chuẩn kiểm định**: `{len(bench_summaries)}`",
        "",
        "## 1. Bảng Đối chiếu Tổng hợp Toàn bộ Bộ Mạch Kiểm thử Chuẩn",
        "",
        "| Tên mạch | Số nút | Số nhánh | κ(M) | Thời gian giải (ms) | Sai số phần dư | Sai số Tellegen (VA) | Loại mạch lọc | Trạng thái |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for item in bench_summaries:
        lines.append(
            f"| `{item['name']}` | `{item['num_nodes']}` | `{item['num_branches']}` | "
            f"`{item['condition_number']:.4g}` | `{item['solve_time_ms']:.4f}` | "
            f"`{item['relative_residual']:.3e}` | `{item['tellegen_abs_error']:.3e}` | "
            f"`{item['filter_type']}` | **{item['status']}** |"
        )

    if compensation_exp is not None:
        cap = compensation_exp["capacitor_design"]
        bef = compensation_exp["before"]
        aft = compensation_exp["after"]
        lines.extend(
            [
                "",
                "## 2. Thí nghiệm Chuyên sâu 1 — Bù Công suất Phản kháng tại Phụ tải Nặng `BUS3` (Lưới 50 Hz)",
                "",
                f"- **Tụ bù thiết kế tự động (`C_comp_auto`)**: `{cap['c_comp_uf']:.2f} μF` "
                f"($Q_C = {cap['q_comp_var']:.2f}\\text{{ VAr}}$, mục tiêu $\\cos\\varphi = {cap['pf_target']:.2f}$)",
                "",
                "| Chỉ số kỹ thuật tại `BUS3` / Nhánh `R_L23` | Trước khi bù | Sau khi bù | Cải thiện |",
                "| :--- | :---: | :---: | :---: |",
                f"| Hệ số công suất cụm tải $\\cos\\varphi_3$ | `{bef['pf_load']:.4f}` | `{aft['pf_load']:.4f}` | "
                f"`+{aft['pf_load'] - bef['pf_load']:.4f}` |",
                f"| Điện áp nút phụ tải $|V_{{\\text{{BUS3}}}}|$ (V) | `{bef['v_load_rms']:.4f}` | `{aft['v_load_rms']:.4f}` | "
                f"`+{compensation_exp['v_load_improvement_v']:.4f} V` |",
                f"| Dòng điện nhánh dây `R_L23` (A) | `{bef['i_line_rms']:.4f}` | `{aft['i_line_rms']:.4f}` | "
                f"Giảm `{compensation_exp['current_reduction_pct']:.2f}%` |",
                f"| Tổn thất công suất nhánh `R_L23` (W) | `{bef['p_line_loss_w']:.4f}` | `{aft['p_line_loss_w']:.4f}` | "
                f"**Giảm `{compensation_exp['loss_reduction_pct']:.2f}%`** |",
                f"| Sai số bảo toàn Tellegen toàn lưới (VA) | `{bef['tellegen']['abs_error']:.3e}` | "
                f"`{aft['tellegen']['abs_error']:.3e}` | Đạt chuẩn |",
            ]
        )

    lines.extend(
        [
            "",
            "## 3. Thí nghiệm Chuyên sâu 2 — Khảo sát Độ phức tạp Mở rộng $T(n) \\approx c \\cdot n^\\alpha$",
            "",
            f"- **Hệ số mũ thực nghiệm của bộ giải thưa SuperLU (`COLAMD`)**: "
            f"$\\alpha = {complexity_exp['sparse_exponent_alpha']:.4f}$",
            "",
            "| Số nút mạng thang ($n$) | Số phần tử khác không (`nnz`) | Thời gian Sparse SuperLU (ms) | Thời gian Custom Dense LU (ms) |",
            "| :---: | :---: | :---: | :---: |",
        ]
    )

    for n_val, nnz_val, t_sp, t_lu in zip(
        complexity_exp["node_counts"],
        complexity_exp["nnz_counts"],
        complexity_exp["sparse_times_ms"],
        complexity_exp["dense_custom_times_ms"],
    ):
        lu_cell = f"`{t_lu:.4f}`" if t_lu is not None else "*(bỏ qua cho n > 150)*"
        lines.append(f"| `{n_val}` | `{nnz_val}` | `{t_sp:.4f}` | {lu_cell} |")

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_all_benchmarks(
    benchmarks_dir: Union[str, Path] = "benchmarks",
    output_root: Union[str, Path] = "outputs/benchmarks",
    solver_mode: str = "sparse",
    use_scaling: bool = False,
    generate_plots: bool = True,
) -> Dict[str, Any]:
    """Thực thi trọn bộ mạch kiểm thử chuẩn kèm 2 thí nghiệm chuyên sâu và xuất báo cáo toàn cục.

    Args:
        benchmarks_dir: Thư mục chứa các tệp JSON mạch chuẩn.
        output_root: Thư mục gốc lưu trữ kết quả từng mạch và ``master_summary.{json,md}``.
        solver_mode: Chế độ bộ giải phức (``"sparse"`` hoặc ``"custom_lu"``).
        use_scaling: Bật/tắt cân bằng tỷ lệ lặp Ruiz.
        generate_plots: Bật/tắt xuất đồ thị PNG cho từng mạch.

    Returns:
        Từ điển tổng hợp kết quả toàn bộ các mạch, thí nghiệm bù công suất ``BUS3`` và bậc $\\alpha$.
    """
    bench_dir = Path(benchmarks_dir)
    if not bench_dir.exists() or not bench_dir.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục mạch chuẩn: {bench_dir}")

    json_files = sorted(bench_dir.glob("*.json"))
    if not json_files:
        raise ValueError(f"Không có tệp mạch *.json nào trong thư mục '{bench_dir}'.")

    out_root = Path(output_root)
    out_root.mkdir(parents=True, exist_ok=True)

    results_by_name: Dict[str, Dict[str, Any]] = {}
    summary_rows: List[Dict[str, Any]] = []
    grid_circuit: Optional[CircuitGraph] = None

    for jf in json_files:
        sub_out = out_root / jf.stem
        sim_res = run_full_simulation(
            json_path=jf,
            output_dir=sub_out,
            solver_mode=solver_mode,
            use_scaling=use_scaling,
            do_sweep=True,
            show_condition_number=True,
            export_spice=True,
            generate_plots=generate_plots,
        )
        circuit: CircuitGraph = sim_res["circuit"]
        sol: SolutionState = sim_res["solution"]
        tel: Dict[str, Any] = sim_res["tellegen_report"]
        res_m: Optional[Dict[str, Any]] = sim_res["resonance_metrics"]

        if jf.name == "04_grid_50hz_distribution.json" or circuit.name == "04_grid_50hz_distribution":
            grid_circuit = circuit

        results_by_name[circuit.name] = sim_res
        summary_rows.append(
            {
                "name": circuit.name,
                "file": jf.name,
                "num_nodes": circuit.num_nodes,
                "num_branches": circuit.num_branches,
                "frequency_hz": circuit.frequency_hz,
                "condition_number": sol.condition_number,
                "solve_time_ms": sol.solve_time_ms,
                "relative_residual": sol.relative_residual,
                "tellegen_abs_error": tel["abs_error"],
                "tellegen_passed": tel["passed"],
                "filter_type": res_m["filter_type"] if res_m is not None else "single_freq",
                "status": "ĐẠT" if tel["passed"] else "LỖI",
                "output_subdir": str(sub_out),
            }
        )

    # Thí nghiệm chuyên sâu 1: Bù công suất phản kháng tại BUS3 trên lưới phân phối 50 Hz
    compensation_result: Optional[Dict[str, Any]] = None
    if grid_circuit is not None:
        comp_raw = simulate_reactive_compensation(
            circuit=grid_circuit,
            load_pos="BUS3",
            load_neg="GND",
            load_component_ids=["R_load3", "L_load3"],
            line_component_id="R_L23",
            target_pf=0.95,
            solver_mode=solver_mode,
        )
        compensation_result = {
            "target_bus": "BUS3",
            "line_monitored": "R_L23",
            "capacitor_design": comp_raw["capacitor_design"],
            "v_load_improvement_v": comp_raw["v_load_improvement_v"],
            "current_reduction_pct": comp_raw["current_reduction_pct"],
            "loss_reduction_pct": comp_raw["loss_reduction_pct"],
            "before": {
                k: comp_raw["before"][k]
                for k in ("v_load_rms", "i_line_rms", "p_line_loss_w", "p_load_w", "q_load_var", "pf_load", "tellegen")
            },
            "after": {
                k: comp_raw["after"][k]
                for k in ("v_load_rms", "i_line_rms", "p_line_loss_w", "p_load_w", "q_load_var", "pf_load", "tellegen")
            },
        }

    # Thí nghiệm chuyên sâu 2: Đo độ phức tạp mở rộng O(n^α)
    complexity_result = benchmark_scaling_complexity(
        node_counts=[20, 50, 100, 200],
        repeat=2,
    )

    master_json_path = out_root / "master_summary.json"
    master_md_path = out_root / "master_summary.md"

    master_payload = {
        "solver_mode": solver_mode,
        "use_scaling": use_scaling,
        "num_benchmarks": len(summary_rows),
        "benchmarks": summary_rows,
        "reactive_compensation_bus3": compensation_result,
        "scaling_complexity": complexity_result,
        "master_summary_md": str(master_md_path),
    }
    master_json_path.write_text(
        json.dumps(_serialize_json_safe(master_payload), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    _write_master_summary_markdown(
        md_path=master_md_path,
        bench_summaries=summary_rows,
        compensation_exp=compensation_result,
        complexity_exp=complexity_result,
        solver_mode=solver_mode,
        use_scaling=use_scaling,
    )

    return {
        "benchmarks": summary_rows,
        "simulations": results_by_name,
        "reactive_compensation_bus3": compensation_result,
        "scaling_complexity": complexity_result,
        "master_summary_json": str(master_json_path),
        "master_summary_md": str(master_md_path),
    }


__all__ = ["run_full_simulation", "run_all_benchmarks"]
