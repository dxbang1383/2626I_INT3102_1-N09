# Báo cáo Phân tích Mạng lưới Điện Xoay chiều: `02_maxwell_bridge`

## 1. Tổng quan Tô-pô, Ma trận Complex MNA & Giải tích Số (Tầng 1–3)
- **Tần số cơ sở**: `1000.0000 Hz` ($\omega = 6283.185307\text{ rad/s}$)
- **Nút tham chiếu gốc**: `GND`
- **Quy mô đồ thị**: `5` nút (`4` nút ẩn), `8` nhánh vật lý, $\operatorname{rank}(A) = 4$
- **Kiểm chứng trực giao Kirchhoff**: $\|AN\|_\infty = 6.106e-16$, sai số Tellegen hình học $= 3.193e-16$
- **Cấu trúc ma trận $M(j\omega)$**: kích thước `(5, 5)`, `nnz = 14` (độ thưa `44.00%`), đối xứng phức `M^T = M`: `True`, Hermitian `M^H = M`: `False`
- **Bộ giải tuyến tính**: `sparse` (`use_scaling=False`) | $\kappa(M) = 162.823$ | Sai số phần dư tương đối $= 1.735e-18$ | Thời gian giải $= 0.3779 ms`

## 2. Phân bố Điện thế Phức tại Các Nút (RMS)

| Nút | Phần thực Re(V) [V] | Phần ảo Im(V) [V] | Biên độ hiệu dụng |V| [V] | Góc pha φ [°] |
| :--- | :---: | :---: | :---: | :---: |
| `GND` | `+0.000000` | `+0.000000` | `0.000000` | `+0.0000°` |
| `N1` | `+10.000000` | `+0.000000` | `10.000000` | `+0.0000°` |
| `N_A` | `+3.177950` | `-3.331995` | `4.604515` | `-46.3555°` |
| `N_B` | `+3.009679` | `-3.411367` | `4.549241` | `-48.5796°` |
| `N_mid` | `+8.409342` | `+1.665204` | `8.572627` | `+11.2007°` |

## 3. Phân bố Công suất Phức Từng Nhánh & Kiểm định Tellegen (Tầng 4)

| Phần tử | Loại | |V| [V] | |I| [A] | P [W] | Q [VAr] | |S| [VA] | cos(φ) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `V1` | `VAC` | `10.0000` | `0.0440` | `-0.4387` | `-0.0301` | `0.4397` | `-0.9977` |
| `Rx` | `R` | `2.3028` | `0.0230` | `+0.0530` | `+0.0000` | `0.0530` | `+1.0000` |
| `Lx` | `L` | `7.2346` | `0.0230` | `+0.0000` | `+0.1666` | `0.1666` | `+0.0000` |
| `R2` | `R` | `4.6045` | `0.0230` | `+0.1060` | `+0.0000` | `0.1060` | `+1.0000` |
| `R3` | `R` | `7.7783` | `0.0311` | `+0.2420` | `+0.0000` | `0.2420` | `+1.0000` |
| `R4` | `R` | `4.5492` | `0.0083` | `+0.0376` | `+0.0000` | `0.0376` | `+1.0000` |
| `C4` | `C` | `4.5492` | `0.0300` | `+0.0000` | `-0.1365` | `0.1365` | `+0.0000` |
| `R_det` | `R` | `0.1861` | `0.0000` | `+0.0000` | `+0.0000` | `0.0000` | `+1.0000` |

- **Tổng công suất tác dụng phát**: `0.438679 W`
- **Tổng công suất tác dụng tiêu thụ**: `0.438679 W`
- **Kiểm định Định lý Tellegen**: **ĐẠT (PASSED)** ($|\sum \dot{S}_k| = 1.205e-16\text{ VA}$, sai số tương đối $= 1.020e-16$)

## 4. Đáp ứng Tần số AC Sweep & Cảnh báo Ứng suất Quá áp Cộng hưởng
- **Phân loại đáp ứng mạch lọc**: `lowpass`
- **Đỉnh độ lợi**: `-3.5205 dB` tại `f_peak = 10.0000 Hz`
- **Dải thông (-3 dB)**: `952.594 Hz` | **Hệ số phẩm chất Q**: `N/A`
- **Số điều kiện cực đại trên dải quét**: `$\kappa_{\max}(M) = 197.5$` tại `100000.00 Hz`
- **Kiểm tra quá áp tại `f = 1000.000 Hz`**: Tỷ số áp cực đại `|V_max| / V_ref = 0.7778` (`has_overvoltage_risk = False`)

## 6. Danh mục Hồ sơ & Tệp Đầu ra (Tầng 5)
- `spice_netlist`: `outputs\final_demo\02_maxwell_bridge\02_maxwell_bridge.cir`
- `phasor_diagram`: `outputs\final_demo\02_maxwell_bridge\phasor_diagram.png`
- `waveforms`: `outputs\final_demo\02_maxwell_bridge\waveforms.png`
- `bode_plot`: `outputs\final_demo\02_maxwell_bridge\bode_plot.png`
- `summary_json`: `outputs\final_demo\02_maxwell_bridge\summary.json`
- `report_md`: `outputs\final_demo\02_maxwell_bridge\report.md`
