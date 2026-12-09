"""Giao diện dòng lệnh (CLI) trung tâm cho Hệ thống Phân tích Mạng lưới Điện Xoay chiều.

Ví dụ sử dụng:
    python main.py
    python main.py --circuit benchmarks/02_maxwell_bridge.json --solver custom_lu --scaling
    python main.py --all-benchmarks --output-dir outputs/final_demo
"""

import argparse
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent
_SRC_DIR = str(REPO_ROOT / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from ac_analyzer.analysis import TellegenViolationError
from ac_analyzer.mna import phasor_to_polar
from ac_analyzer.pipeline import run_all_benchmarks, run_full_simulation
from ac_analyzer.solver import SingularMatrixError
from ac_analyzer.topology import TopologyError

DEFAULT_CIRCUIT_PATH = REPO_ROOT / "benchmarks" / "01_rlc_4node.json"
DEFAULT_BENCHMARKS_DIR = REPO_ROOT / "benchmarks"


def _configure_utf8_console() -> None:
    """Đảm bảo luồng stdout/stderr hỗ trợ in tiếng Việt và ký hiệu toán học UTF-8 trên Windows."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8")
            except Exception:
                pass


def build_arg_parser() -> argparse.ArgumentParser:
    """Khởi tạo bộ phân tích tham số dòng lệnh ``argparse.ArgumentParser``."""
    parser = argparse.ArgumentParser(
        prog="ac-analyzer",
        description="Mô phỏng phân bố điện áp và dòng điện trong mạng lưới điện xoay chiều (Complex MNA).",
    )
    parser.add_argument(
        "--circuit",
        type=str,
        default=None,
        help="Đường dẫn tới tệp JSON mô tả một mạch điện đơn lẻ.",
    )
    parser.add_argument(
        "--all-benchmarks",
        action="store_true",
        help="Chạy toàn bộ bộ mạch chuẩn trong thư mục benchmarks/ kèm 2 thí nghiệm chuyên sâu.",
    )
    parser.add_argument(
        "--solver",
        choices=["sparse", "custom_lu"],
        default="sparse",
        help="Chọn bộ giải hệ phức: 'sparse' (SuperLU CSC) hoặc 'custom_lu' (LU phức viết tay).",
    )
    parser.add_argument(
        "--scaling",
        action="store_true",
        help="Bật tiền xử lý cân bằng tỷ lệ lặp Ruiz (Ruiz Equilibration).",
    )
    parser.add_argument(
        "--no-sweep",
        action="store_true",
        help="Tắt quét đáp ứng tần số AC Sweep (chỉ giải chế độ xác lập tại tần số đơn).",
    )
    parser.add_argument(
        "--show-cond",
        action="store_true",
        help="Vẽ thêm đồ thị số điều kiện log10 κ(M(jω)) trên biểu đồ Bode.",
    )
    parser.add_argument(
        "--compare-ltspice",
        type=str,
        default=None,
        help="Đường dẫn tới tệp .txt hoặc .csv xuất từ LTspice để kiểm định chéo sai số.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Thư mục lưu kết quả đầu ra (mặc định: 'outputs' hoặc 'outputs/benchmarks').",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Tắt xuất ảnh đồ thị PNG (chế độ tính toán nhanh dành cho CI).",
    )
    return parser


def _print_single_simulation_summary(result: Dict[str, Any]) -> None:
    """In bảng kết quả tóm tắt định dạng rõ đẹp ra màn hình console."""
    circuit = result["circuit"]
    sol = result["solution"]
    power = result["power_report"]
    tel = result["tellegen_report"]
    artifacts = result["artifacts"]

    sep = "=" * 78
    print(sep)
    print(f"KẾT QUẢ PHÂN TÍCH MẠCH XOAY CHIỀU: {circuit.name} (f = {circuit.frequency_hz:.2f} Hz)")
    print(sep)
    print(
        f"Quy mô: {circuit.num_nodes} nút ({circuit.num_non_ref_nodes} nút ẩn), "
        f"{circuit.num_branches} nhánh vật lý | κ(M) = {sol.condition_number:.6g}"
    )
    print(
        f"Sai số phần dư: {sol.relative_residual:.3e} | "
        f"Thời gian giải: {sol.solve_time_ms:.4f} ms"
    )
    print("-" * 78)
    print(f"{'Nút':<12} | {'Biên độ RMS (V)':>16} | {'Góc pha (độ)':>14} | {'Dạng đại số (V)':>26}")
    print("-" * 78)
    for node_name, v_val in sol.node_voltages.items():
        mag, deg = phasor_to_polar(v_val)
        alg = f"{v_val.real:+.4f} {v_val.imag:+.4f}j"
        print(f"{node_name:<12} | {mag:>16.6f} | {deg:>+13.4f}° | {alg:>26}")

    print("-" * 78)
    print(
        f"Công suất tác dụng: P_phát = {power.total_active_generated_w:.4f} W | "
        f"P_tiêu_thụ = {power.total_active_consumed_w:.4f} W"
    )
    tel_str = "ĐẠT" if tel["passed"] else "VI PHẠM"
    print(f"Định lý Tellegen  : {tel_str} (|∑S_k| = {tel['abs_error']:.3e} VA)")

    if result["comparison"] is not None:
        comp = result["comparison"]
        c_str = "ĐẠT" if comp["passed"] else "KHÔNG ĐẠT"
        print(
            f"Đối chứng LTspice : {c_str} (Max Δ|X| = {comp['max_rel_mag_error_pct']:.4e}%, "
            f"Max Δφ = {comp['max_phase_error_deg']:.4e}°)"
        )

    print("-" * 78)
    print("Hồ sơ & Tệp xuất ra:")
    for key, path_str in artifacts.items():
        print(f"  - {key:<18}: {path_str}")
    print(sep)


def _print_all_benchmarks_summary(master_result: Dict[str, Any]) -> None:
    """In bảng tổng hợp kết quả chạy toàn bộ bộ mạch chuẩn ra console."""
    sep = "=" * 88
    print(sep)
    print("TỔNG HỢP KIỂM ĐỊNH TOÀN BỘ BỘ MẠCH CHUẨN & THÍ NGHIỆM CHUYÊN SÂU")
    print(sep)
    print(
        f"{'Tên mạch':<28} | {'Nút':>4} | {'Nhánh':>5} | {'κ(M)':>10} | "
        f"{'T_solve (ms)':>12} | {'Tellegen (VA)':>13} | {'KQ':>4}"
    )
    print("-" * 88)
    for row in master_result["benchmarks"]:
        print(
            f"{row['name']:<28} | {row['num_nodes']:>4} | {row['num_branches']:>5} | "
            f"{row['condition_number']:>10.4g} | {row['solve_time_ms']:>12.4f} | "
            f"{row['tellegen_abs_error']:>13.3e} | {row['status']:>4}"
        )
    print("-" * 88)

    comp = master_result.get("reactive_compensation_bus3")
    if comp is not None:
        print(
            f"[Thí nghiệm 1 - Bù phản kháng BUS3] C_bù = {comp['capacitor_design']['c_comp_uf']:.2f} μF | "
            f"cosφ: {comp['before']['pf_load']:.4f} -> {comp['after']['pf_load']:.4f} | "
            f"Giảm tổn thất nhánh R_L23: {comp['loss_reduction_pct']:.2f}%"
        )

    sc = master_result["scaling_complexity"]
    print(
        f"[Thí nghiệm 2 - Độ phức tạp mở rộng] Hệ số mũ thực nghiệm Sparse SuperLU: "
        f"α = {sc['sparse_exponent_alpha']:.4f}"
    )
    print(f"Báo cáo JSON tổng hợp: {master_result['master_summary_json']}")
    print(f"Báo cáo MD tổng hợp  : {master_result['master_summary_md']}")
    print(sep)


def main(argv: Optional[List[str]] = None) -> int:
    """Điểm vào chính của chương trình CLI."""
    _configure_utf8_console()
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        if args.all_benchmarks:
            out_root = args.output_dir if args.output_dir is not None else "outputs/benchmarks"
            bench_dir = (
                Path("benchmarks")
                if Path("benchmarks").is_dir()
                else DEFAULT_BENCHMARKS_DIR
            )
            master_res = run_all_benchmarks(
                benchmarks_dir=bench_dir,
                output_root=out_root,
                solver_mode=args.solver,
                use_scaling=args.scaling,
                generate_plots=not args.no_plots,
            )
            _print_all_benchmarks_summary(master_res)
            return 0

        if args.circuit is not None:
            circuit_path = Path(args.circuit)
        else:
            local_default = Path("benchmarks/01_rlc_4node.json")
            circuit_path = local_default if local_default.is_file() else DEFAULT_CIRCUIT_PATH

        out_dir = args.output_dir if args.output_dir is not None else "outputs"
        res = run_full_simulation(
            json_path=circuit_path,
            output_dir=out_dir,
            solver_mode=args.solver,
            use_scaling=args.scaling,
            do_sweep=not args.no_sweep,
            show_condition_number=args.show_cond,
            export_spice=True,
            generate_plots=not args.no_plots,
            compare_ref_path=args.compare_ltspice,
        )
        _print_single_simulation_summary(res)
        return 0

    except TopologyError as exc:
        print(f"[Lỗi Dị biệt Tô-pô - {type(exc).__name__}] {exc}", file=sys.stderr)
        return 1
    except SingularMatrixError as exc:
        print(f"[Lỗi Suy biến Ma trận MNA] {exc}", file=sys.stderr)
        return 1
    except TellegenViolationError as exc:
        print(f"[Lỗi Vi phạm Bảo toàn Công suất Tellegen] {exc}", file=sys.stderr)
        return 1
    except FileNotFoundError as exc:
        print(f"[Lỗi Không tìm thấy Tệp] {exc}", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"[Lỗi Dữ liệu Đầu vào] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
