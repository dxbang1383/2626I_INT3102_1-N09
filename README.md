# Mô phỏng Phân bố Điện áp và Dòng điện trong Mạng lưới Điện Xoay chiều
**AC Circuit Network Analysis (`ac-circuit-network-analysis`) — Học phần Phương pháp Tính `INT3102` (Nhóm N09)**

Hệ thống phần mềm tính toán khoa học mã nguồn mở viết bằng Python phục vụ mô phỏng chế độ xác lập điều hòa (AC Steady-State) và khảo sát đáp ứng tần số của mạng lưới điện tuyến tính tổng quát bằng **Phương pháp Thế nút Cải tiến trên Trường Số phức (Complex Modified Nodal Analysis — MNA)**.

---

## 1. Tổng quan Đề tài & Cơ sở Toán học Cốt lõi

Dự án giải quyết trọn vẹn bài toán mô phỏng mạng điện xoay chiều có cấu trúc tô-pô bất kỳ chứa **10 loại phần tử** (`R`, `L`, `C`, nguồn độc lập `VAC`, `IAC`, 4 loại nguồn phụ thuộc `VCVS`, `VCCS`, `CCVS`, `CCCS` và cuộn dây ghép hỗ cảm `M` kể cả trường hợp biến áp lý tưởng $k = 1$):

1. **Lý thuyết Đồ thị Đại số**: Mạng điện được mô hình hóa bởi đa đồ thị có hướng $G = (V, E)$ và ma trận liên thuộc rút gọn $A \in \mathbb{R}^{(n-1)\times b}$, kiểm chứng trực tiếp tính trực giao không gian con Kirchhoff $\mathcal{R}(A^T) \perp \mathcal{N}(A)$ và chặn sớm các suy biến tô-pô bằng BFS & Union-Find.
2. **Hệ Điểm Yên ngựa Phức (Complex Saddle-Point MNA)**: Tại tần số góc $\omega = 2\pi f > 0$, hệ phương trình vi–tích phân chuyển sang hệ đại số tuyến tính phức $M(j\omega)\mathbf{x}(j\omega) = \mathbf{b}(j\omega)$ trên `numpy.complex128` — có tính **đối xứng phức ($M^T = M$)** với mạng thụ động nhưng **phi-Hermitian ($M^H \neq M$)** và chứa phần tử $0$ trên đường chéo khối $D$.
3. **Giải tích Số & Cân bằng Ma trận**: Kết hợp thuật toán phân tích **Complex LU chọn trụ từng phần** tự cài đặt, bộ giải ma trận thưa **SuperLU (`COLAMD`)** đạt độ phức tạp thực nghiệm $O(n^{0.73})$ và tiền xử lý **Iterative Ruiz Equilibration** giảm số điều kiện $\kappa_2(M)$ hơn $10^{10}$ lần trên các mạch chênh lệch lớn bậc độ lớn linh kiện.
4. **Bảo toàn Năng lượng Phức & Kỹ thuật Điện**: Tích hợp cổng khóa tự động kiểm nghiệm **Định lý Tellegen phức** ($\left|\sum_{k=1}^{b} \dot{V}_k \dot{I}_k^*\right| < 10^{-9}\text{ VA}$), quét tần số AC Sweep kèm mở gói pha liên tục, cảnh báo quá áp cộng hưởng và thiết kế tụ bù công suất phản kháng tối ưu.

---

## 2. Kiến trúc 5 Tầng & Phân công Nhiệm vụ (TV1 – TV5)

```text
JSON Netlist ──► [TV1: topology] ──► [TV2: mna] ──► [TV3: solver] ──► [TV4: analysis] ──► [TV5: visualization]
                 CircuitGraph        MNASystem      SolutionState     PowerReport &       PNG (300 DPI), .cir,
                 & Topology Check    M(jω)x = b     LU / SuperLU      SweepResult         LTspice & Báo cáo MD
```

| Thành viên | Gói Mô-đun | Trách nhiệm Kỹ thuật & Toán học Chính | Kiểm thử Đơn vị |
| :---: | :--- | :--- | :--- |
| **TV1** | `ac_analyzer.topology` | Đọc JSON Netlist, chuẩn hóa nút, ma trận liên thuộc $A$, cây khung/đồng cây, trực giao KCL/KVL, bắt lỗi nút treo / vòng nguồn áp / tập cắt nguồn dòng | `tests/test_tv1_topology.py` |
| **TV2** | `ac_analyzer.mna` | Đại số Phasor RMS, tổng trở/tổng dẫn phức, bộ tích lũy $O(b)$ `MatrixAccumulator`, đóng dấu 10 phần tử, khảo sát $M^T = M$ vs $M^H \neq M$ | `tests/test_tv2_mna.py` |
| **TV3** | `ac_analyzer.solver` | Phân tích LU phức chọn trụ viết tay ($PM = LU$), tích hợp SuperLU `csc_matrix`, số điều kiện $\kappa(M)$, cân bằng tỷ lệ Ruiz và đo bậc $O(n^\alpha)$ | `tests/test_tv3_solver.py` |
| **TV4** | `ac_analyzer.analysis` | Công suất phức $\dot{S} = P + jQ$, Định lý Tellegen phức, quét tần số AC Sweep, nội suy $-3\text{ dB}$ & phẩm chất $Q$, quá áp cộng hưởng, bù phản kháng | `tests/test_tv4_analysis.py` |
| **TV5** | `ac_analyzer.visualization` | Bộ 4 mạch chuẩn, biểu đồ Bode $+\,\kappa(M)$, giản đồ Fresnel, sóng tức thời $u(t), i(t)$, bản đồ nhiệt sụt áp `networkx`, xuất `.cir` & đối chứng LTspice | `tests/test_tv5_visualization.py` |
| **Toàn nhóm** | `ac_analyzer.pipeline` & `main.py` | Điều phối End-to-End 5 tầng, tự động sinh `summary.json` / `report.md` / `master_summary.md`, CLI `argparse` & CI/CD GitHub Actions | `tests/test_end_to_end.py` |

Chi tiết giao ước dữ liệu xem tại [`docs/interface_contract.md`](docs/interface_contract.md) và khung báo cáo LaTeX tại [`docs/latex_report/main.tex`](docs/latex_report/main.tex).

---

## 3. Hướng dẫn Cài đặt & Chạy Kiểm thử

Yêu cầu **Python >= 3.10**. Tại thư mục gốc của kho lưu trữ:

```powershell
# 1. Tạo và kích hoạt môi trường ảo (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# (Trên Linux / macOS: python3 -m venv .venv && source .venv/bin/activate)

# 2. Cài đặt thư viện phụ thuộc và gói dự án ở chế độ chỉnh sửa
pip install -r requirements.txt
pip install -e .

# 3. Chạy toàn bộ bộ kiểm thử đơn vị và tích hợp (66+ bài kiểm thử)
pytest -v
```

---

## 4. Hướng dẫn Sử dụng Giao diện Dòng lệnh (`main.py`)

```bash
# 1. Chạy mặc định trên mạch chuẩn 4 nút (benchmarks/01_rlc_4node.json)
python main.py

# 2. Chạy toàn bộ 4 mạch chuẩn kèm thí nghiệm bù phản kháng BUS3 và đo độ phức tạp O(n^α)
python main.py --all-benchmarks --output-dir outputs/final_demo

# 3. Giải mạch cầu Maxwell bằng thuật toán LU phức viết tay + cân bằng Ruiz + vẽ số điều kiện κ(M)
python main.py --circuit benchmarks/02_maxwell_bridge.json --solver custom_lu --scaling --show-cond --output-dir outputs/maxwell

# 4. Chạy chế độ tính toán nhanh không vẽ ảnh (dành cho CI hoặc kịch bản hàng loạt)
python main.py --all-benchmarks --no-plots --output-dir outputs/ci_fast

# 5. Kiểm định chéo trực tiếp với tệp dữ liệu xuất từ LTspice (.txt Polar/Cartesian hoặc .csv)
python main.py --circuit benchmarks/01_rlc_4node.json --compare-ltspice benchmarks/ltspice_reference/01_rlc_4node_ltspice.txt
```

---

## 5. Kết quả Kiểm chứng trên Bộ 4 Mạch Chuẩn (`benchmarks/`)

| Tệp Mạch Chuẩn | Mô tả Bài toán Vật lý | Quy mô | $\kappa_2(M)$ | Sai số Phần dư | Sai số Tellegen $\|\sum\dot{S}_k\|$ | Đặc trưng Nổi bật |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `01_rlc_4node.json` | Mạch RLC hỗn hợp $50\text{ Hz}$, nguồn $220\text{ V}_{\text{rms}}$ | 4 nút, 5 nhánh | `18.76` | `< 10⁻¹⁶` | `5.08 × 10⁻¹³ VA` | $P_{\text{phát}} = P_{\text{tiêu thụ}} = 930.15\text{ W}$, lọc thông thấp $f_c \approx 127.4\text{ Hz}$ |
| `02_maxwell_bridge.json` | Cầu đo xoay chiều Maxwell–Wien nhạy pha $1\text{ kHz}$ | 5 nút, 8 nhánh | `162.8` | `< 10⁻¹⁵` | `1.21 × 10⁻¹⁶ VA` | $\Delta\dot{V}_{AB} = 0.1861\text{ V}\angle +25.25^\circ$; tại điểm cân bằng $|\Delta\dot{V}_{AB}| < 10^{-12}\text{ V}$ mọi tần số |
| `03_rlc_ladder_filter.json` | Mạng thang lọc thông thấp bậc 12 (6 mắt $RLC$) | 15 nút, 21 nhánh | `2306` | `< 10⁻¹⁴` | `9.57 × 10⁻¹⁴ VA` | Phát hiện đủ 6 đỉnh cộng hưởng, suy giảm sâu `< -250 dB` tại $30\text{ kHz}$ |
| `04_grid_50hz_distribution.json` | Lưới điện phân phối hạ thế $50\text{ Hz}$ khép vòng 6 thanh cái | 13 nút, 21 nhánh | `91.96` | `< 10⁻¹⁵` | `6.92 × 10⁻¹¹ VA` | Cảnh báo `BUS3` sụt áp `10.30%`; bù tụ tự động nâng $\cos\varphi \to 0.95$, giảm mạnh tổn thất dây |

---

## 6. Triển khai Sơ đồ Cây WBS (`docs/index.html`) lên GitHub Pages

Kho lưu trữ đã tích hợp sẵn quy trình xuất bản tự động tại [`.github/workflows/deploy_pages.yml`](.github/workflows/deploy_pages.yml):

1. Đặt tệp trang web tĩnh sơ đồ phân rã công việc tương tác tại đường dẫn `docs/index.html`.
2. Trên giao diện GitHub của kho lưu trữ, mở **Settings $\to$ Pages $\to$ Build and deployment**, tại mục **Source** chọn **GitHub Actions**.
3. Mỗi khi đẩy (`git push`) thay đổi trong thư mục `docs/` lên nhánh `main` (hoặc bấm **Run workflow** trong thẻ **Actions**), GitHub sẽ tự động xuất bản trang web tại địa chỉ:
   `https://<tên-tài-khoản>.github.io/2626I_INT3102_1-N09/` để toàn nhóm theo dõi trực tuyến.
