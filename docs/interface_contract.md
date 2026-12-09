# Giao ước Dữ liệu & Đặc tả Giao diện Hệ thống (`INTERFACE CONTRACT`)
**Dự án: Mô phỏng Phân bố Điện áp và Dòng điện trong Mạng lưới Điện Xoay chiều (AC Circuit Network Analysis — INT3102, Nhóm N09)**

Tài liệu này khóa chặt các quy ước vật lý, kiểu số học, cấu trúc tệp Netlist JSON và hợp đồng `@dataclass` trong `src/ac_analyzer/models.py` giữa 5 tầng tính toán (`TV1` $\to$ `TV5`).

---

## 1. Quy ước Vật lý & Hệ Đơn vị SI Chuẩn

1. **Hệ đơn vị SI thống nhất toàn cục**:
   - Điện trở $R$: Ohm ($\Omega$), bắt buộc $R > 0$.
   - Điện cảm $L$, Hỗ cảm $M$: Henry ($\text{H}$), bắt buộc $L > 0$ và $|M| \le \sqrt{L_1 L_2}$.
   - Điện dung $C$: Farad ($\text{F}$), bắt buộc $C > 0$.
   - Tần số $f$: Hertz ($\text{Hz}$), bắt buộc $f > 0$; tần số góc $\omega = 2\pi f$ ($\text{rad/s}$).
   - Điện áp $V$, Dòng điện $I$: **Giá trị hiệu dụng (Volt RMS, Ampere RMS)**.
   - Góc pha đầu vào: Độ ($\text{deg}$); tính toán nội bộ trên mặt phẳng phức $\mathbb{C}$ dùng radian.
   - Công suất: Tác dụng $P$ ($\text{W}$), Phản kháng $Q$ ($\text{VAr}$), Biểu kiến $|\dot{S}|$ ($\text{VA}$).
2. **Quy ước Dấu Thụ động (Passive Sign Convention)**:
   - Mỗi nhánh vật lý có hướng quy ước từ nút dương `n_pos` sang nút âm `n_neg`.
   - Điện áp rơi trên nhánh: $\dot{V}_k = \dot{V}_{n_{\text{pos}}} - \dot{V}_{n_{\text{neg}}}$.
   - Dòng điện nhánh dương $\dot{I}_k$ chảy từ `n_pos` vào phần tử và đi ra tại `n_neg`.
   - Công suất phức hấp thụ trên nhánh $k$: $\dot{S}_k = \dot{V}_k \dot{I}_k^* = P_k + j Q_k$:
     - $P_k > 0$: nhánh tiêu thụ công suất tác dụng (tải); $P_k < 0$: nhánh phát công suất tác dụng (nguồn).
     - $Q_k > 0$: nhánh tiêu thụ công suất phản kháng (tính cảm); $Q_k < 0$: nhánh phát công suất phản kháng (tính dung).

---

## 2. Quy ước Số học Phức & Phasor Hiệu dụng

- Mọi ma trận hệ thống và vector nghiệm sử dụng kiểu dấu phẩy động kép phức 128-bit `numpy.complex128` (tương thích Python `complex` với đơn vị ảo `1j`).
- Quan hệ giữa tín hiệu điều hòa miền thời gian $x(t)$ và số phức Phasor hiệu dụng $\dot{X}$:
  $$x(t) = \sqrt{2}\,|\dot{X}|\,\cos(\omega t + \varphi) \quad \Longleftrightarrow \quad \dot{X} = |\dot{X}| e^{j\varphi} \in \mathbb{C}$$
- Nhờ dùng giá trị hiệu dụng RMS, công suất phức tính trực tiếp $\dot{S} = \dot{V}\dot{I}^*$ (không có hệ số $1/2$).

---

## 3. Đặc tả Schema Tệp JSON Netlist (`benchmarks/*.json`)

### Cấu trúc Khối Gốc
```json
{
  "name": "01_rlc_4node",
  "description": "Mô tả ngắn gọn bài toán mạch điện",
  "default_frequency_hz": 50.0,
  "reference_node": "GND",
  "components": [ ... ],
  "sweep_config": {
    "f_start_hz": 1.0,
    "f_stop_hz": 10000.0,
    "points": 500,
    "scale": "log",
    "input_node": "N1",
    "output_node": "N3"
  }
}
```

### Bảng 10 Loại Phần tử Hỗ trợ trong `components`

| Mã `type` | Ý nghĩa Vật lý | Trường Bắt buộc | Biến dòng MNA mở rộng |
| :---: | :--- | :--- | :--- |
| `"R"` | Điện trở tuyến tính ($\Omega$) | `id`, `n_pos`, `n_neg`, `value > 0` | Chỉ nâng cấp khi làm `ctrl_branch` |
| `"L"` | Cuộn cảm tuyến tính ($\text{H}$) | `id`, `n_pos`, `n_neg`, `value > 0` | Nâng cấp khi ghép `"M"` hoặc `ctrl_branch` |
| `"C"` | Tụ điện tuyến tính ($\text{F}$) | `id`, `n_pos`, `n_neg`, `value > 0` | Chỉ nâng cấp khi làm `ctrl_branch` |
| `"VAC"` | Nguồn áp xoay chiều độc lập | `id`, `n_pos`, `n_neg`, `magnitude`, `phase_deg` | Luôn có biến dòng `I_<id>` |
| `"IAC"` | Nguồn dòng xoay chiều độc lập | `id`, `n_pos`, `n_neg`, `magnitude`, `phase_deg` | Không (đóng dấu trực tiếp vào `rhs`) |
| `"VCVS"` | Nguồn áp phụ thuộc áp ($\mu$) | `id`, `n_pos`, `n_neg`, `ctrl_pos`, `ctrl_neg`, `value` | Luôn có biến dòng `I_<id>` |
| `"VCCS"` | Nguồn dòng phụ thuộc áp ($g_m$) | `id`, `n_pos`, `n_neg`, `ctrl_pos`, `ctrl_neg`, `value` | Không |
| `"CCVS"` | Nguồn áp phụ thuộc dòng ($r_m$) | `id`, `n_pos`, `n_neg`, `ctrl_branch`, `value` | Có `I_<id>` và nâng cấp `ctrl_branch` |
| `"CCCS"` | Nguồn dòng phụ thuộc dòng ($\beta$) | `id`, `n_pos`, `n_neg`, `ctrl_branch`, `value` | Nâng cấp `ctrl_branch` nếu là thụ động |
| `"M"` | Hỗ cảm ghép từ ($\text{H}$) | `id`, `ctrl_branch`, `coupled_branch`, `value` | Tự động nâng cấp cả 2 cuộn cảm `L` |

---

## 4. Hợp đồng Chuyển giao Dữ liệu Giữa 5 Tầng (`src/ac_analyzer/models.py`)

| Tầng | Gói Python | Đầu vào Chuẩn | Đầu ra Chuẩn (`@dataclass`) | Tiêu chuẩn Nghiệm thu Định lượng |
| :---: | :--- | :--- | :--- | :--- |
| **TV1** | `ac_analyzer.topology` | Tệp `.json` / `dict` | `(CircuitGraph, Optional[SweepConfig])` | `node_to_idx[ref] == 0`, $\operatorname{rank}(A) = n - 1$, $\|AN\|_\infty < 10^{-12}$, chặn 100% nút treo / vòng áp / cắt dòng |
| **TV2** | `ac_analyzer.mna` | `CircuitGraph`, `omega` | `MNASystem` (`np.ndarray` hoặc `csc_matrix`) | Đồng nhất Dense/CSC $< 10^{-15}$, $Y_{\text{bus}} = A Y_b A^T$, bảo toàn $M^T = M$ cho mạng thụ động + hỗ cảm |
| **TV3** | `ac_analyzer.solver` | `MNASystem`, `CircuitGraph` | `SolutionState` | $\|PM - LU\|_\infty < 10^{-12}$, sai số phần dư $\|Mx-b\|_2 / \|b\|_2 < 10^{-11}$, số mũ thưa $\alpha < 2.2$ |
| **TV4** | `ac_analyzer.analysis` | `CircuitGraph`, `SolutionState`, `SweepConfig` | `PowerReport`, `SweepResult` | Định lý Tellegen $|\sum \dot{S}_k| < 10^{-9}\text{ VA}$, sai số tần số cộng hưởng $f_0 < 0.5\%$, $\cos\varphi_{\text{sau bù}} = 0.9500$ |
| **TV5** | `ac_analyzer.visualization` | `SolutionState`, `SweepResult` | `.png` (300 DPI), `.cir`, bảng sai số LTspice | Sai số biên độ đối chứng LTspice $< 0.01\%$, sai số pha $< 0.05^\circ$, không rò rỉ `Figure` |
