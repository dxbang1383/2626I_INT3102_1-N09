"""[Toàn nhóm — Mục 6.2] Đường ống End-to-End ghép nối 5 mô-đun TV1 -> TV5."""

from pathlib import Path


def run_pipeline(netlist_path: str | Path) -> None:
    """Chạy toàn bộ luồng: Netlist -> Validate -> MNA -> Solve -> Power/Sweep -> Plot."""
    print(f"Pipeline khởi tạo cho: {netlist_path}")
    print("Hoàn thiện các mô-đun src/topology, src/mna, src/solver, src/analysis, src/visualization để chạy.")


if __name__ == "__main__":
    run_pipeline("benchmarks/rlc_4node_sample.json")
