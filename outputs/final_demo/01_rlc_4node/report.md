# Báo cáo Phân tích Mạng lưới Điện Xoay chiều: `01_rlc_4node`

## 1. Tổng quan Tô-pô, Ma trận Complex MNA & Giải tích Số (Tầng 1–3)
- **Tần số cơ sở**: `50.0000 Hz` ($\omega = 314.159265\text{ rad/s}$)
- **Nút tham chiếu gốc**: `GND`
- **Quy mô đồ thị**: `4` nút (`3` nút ẩn), `5` nhánh vật lý, $\operatorname{rank}(A) = 3$
- **Kiểm chứng trực giao Kirchhoff**: $\|AN\|_\infty = 1.388e-16$, sai số Tellegen hình học $= 1.914e-16$
- **Cấu trúc ma trận $M(j\omega)$**: kích thước `(4, 4)`, `nnz = 9` (độ thưa `43.75%`), đối xứng phức `M^T = M`: `True`, Hermitian `M^H = M`: `False`
- **Bộ giải tuyến tính**: `sparse` (`use_scaling=False`) | $\kappa(M) = 18.7594$ | Sai số phần dư tương đối $= 1.142e-17$ | Thời gian giải $= 3.3156 ms`

## 2. Phân bố Điện thế Phức tại Các Nút (RMS)

| Nút | Phần thực Re(V) [V] | Phần ảo Im(V) [V] | Biên độ hiệu dụng |V| [V] | Góc pha φ [°] |
| :--- | :---: | :---: | :---: | :---: |
| `GND` | `+0.000000` | `+0.000000` | `0.000000` | `+0.0000°` |
| `N1` | `+220.000000` | `+0.000000` | `220.000000` | `+0.0000°` |
| `N2` | `+177.720471` | `-38.636043` | `181.871685` | `-12.2651°` |
| `N3` | `+150.708289` | `-85.982448` | `173.510719` | `-29.7057°` |

## 3. Phân bố Công suất Phức Từng Nhánh & Kiểm định Tellegen (Tầng 4)

| Phần tử | Loại | |V| [V] | |I| [A] | P [W] | Q [VAr] | |S| [VA] | cos(φ) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `V1` | `VAC` | `220.0000` | `5.7274` | `-930.1496` | `+849.9929` | `1260.0263` | `-0.7382` |
| `R1` | `R` | `57.2739` | `5.7274` | `+328.0302` | `+0.0000` | `328.0302` | `+1.0000` |
| `L1` | `L` | `54.5100` | `3.4702` | `+0.0000` | `+189.1614` | `189.1614` | `+0.0000` |
| `C1` | `C` | `181.8717` | `5.7137` | `+0.0000` | `-1039.1543` | `1039.1543` | `+0.0000` |
| `R2` | `R` | `173.5107` | `3.4702` | `+602.1194` | `+0.0000` | `602.1194` | `+1.0000` |

- **Tổng công suất tác dụng phát**: `930.149630 W`
- **Tổng công suất tác dụng tiêu thụ**: `930.149630 W`
- **Kiểm định Định lý Tellegen**: **ĐẠT (PASSED)** ($|\sum \dot{S}_k| = 5.084e-13\text{ VA}$, sai số tương đối $= 1.487e-16$)

## 4. Đáp ứng Tần số AC Sweep & Cảnh báo Ứng suất Quá áp Cộng hưởng
- **Phân loại đáp ứng mạch lọc**: `lowpass`
- **Đỉnh độ lợi**: `-1.5838 dB` tại `f_peak = 1.0000 Hz`
- **Dải thông (-3 dB)**: `127.311 Hz` | **Hệ số phẩm chất Q**: `N/A`
- **Số điều kiện cực đại trên dải quét**: `$\kappa_{\max}(M) = 314.2$` tại `10000.00 Hz`
- **Kiểm tra quá áp tại `f = 50.000 Hz`**: Tỷ số áp cực đại `|V_max| / V_ref = 0.8267` (`has_overvoltage_risk = False`)

## 6. Danh mục Hồ sơ & Tệp Đầu ra (Tầng 5)
- `spice_netlist`: `outputs\final_demo\01_rlc_4node\01_rlc_4node.cir`
- `phasor_diagram`: `outputs\final_demo\01_rlc_4node\phasor_diagram.png`
- `waveforms`: `outputs\final_demo\01_rlc_4node\waveforms.png`
- `bode_plot`: `outputs\final_demo\01_rlc_4node\bode_plot.png`
- `summary_json`: `outputs\final_demo\01_rlc_4node\summary.json`
- `report_md`: `outputs\final_demo\01_rlc_4node\report.md`
