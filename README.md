# INT3102 — Phương pháp tính (Nhóm N09)
## Mô phỏng Phân bố Điện áp và Dòng điện trong Mạng lưới Điện Xoay chiều (AC Circuit Network Analysis)

### Cấu trúc thư mục
- `docs/` — Tài liệu đề bài, bài giảng và [INTERFACE_CONTRACT.md](docs/INTERFACE_CONTRACT.md) (Giao ước dữ liệu chung giữa 5 thành viên).
- `benchmarks/` — Các tệp mạch kiểm thử chuẩn dạng JSON Netlist.
- `src/topology/` — **[TV1]** Đọc Netlist JSON, đánh số nút, dựng ma trận liên thuộc $A$ và kiểm định dị biệt tô-pô.
- `src/mna/` — **[TV2]** Biến đổi Phasor, tổng trở/tổng dẫn phức $Z(j\omega), Y(j\omega)$ và lắp ráp hệ Complex MNA.
- `src/solver/` — **[TV3]** Tự cài đặt Complex LU (chọn trụ từng phần), tích hợp Sparse LU và khảo sát số điều kiện $\kappa(M(j\omega))$.
- `src/analysis/` — **[TV4]** Tính công suất phức $S = P + jQ$, kiểm định Định lý Tellegen phức, quét tần số AC Sweep và cộng hưởng.
- `src/visualization/` — **[TV5]** Vẽ biểu đồ Bode, giản đồ Fresnel, dạng sóng tức thời và bản đồ sụt áp.
- `tests/` — Kiểm thử đơn vị độc lập cho từng thành viên.
- `notebooks/` — Jupyter Notebook tái lập toàn bộ bảng biểu và hình vẽ cho báo cáo PDF.
- `results/` — Nơi lưu kết quả CSV và hình ảnh xuất ra.

### Cài đặt nhanh
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest
```
