# Báo cáo Tổng hợp Kiểm chứng Hệ thống Phân tích Mạng lưới Điện Xoay chiều

- **Chế độ giải tuyến tính**: `sparse` (`use_scaling=False`)
- **Tổng số mạch chuẩn kiểm định**: `4`

## 1. Bảng Đối chiếu Tổng hợp Toàn bộ Bộ Mạch Kiểm thử Chuẩn

| Tên mạch | Số nút | Số nhánh | κ(M) | Thời gian giải (ms) | Sai số phần dư | Sai số Tellegen (VA) | Loại mạch lọc | Trạng thái |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `01_rlc_4node` | `4` | `5` | `18.76` | `3.3156` | `1.142e-17` | `5.084e-13` | `lowpass` | **ĐẠT** |
| `02_maxwell_bridge` | `5` | `8` | `162.8` | `0.3779` | `1.735e-18` | `1.205e-16` | `lowpass` | **ĐẠT** |
| `03_rlc_ladder_filter` | `15` | `21` | `2306` | `0.3170` | `6.338e-16` | `9.566e-14` | `bandpass` | **ĐẠT** |
| `04_grid_50hz_distribution` | `13` | `21` | `91.96` | `0.2180` | `2.691e-15` | `6.918e-11` | `allpass_or_flat` | **ĐẠT** |

## 2. Thí nghiệm Chuyên sâu 1 — Bù Công suất Phản kháng tại Phụ tải Nặng `BUS3` (Lưới 50 Hz)

- **Tụ bù thiết kế tự động (`C_comp_auto`)**: `108.32 μF` ($Q_C = 1325.18\text{ VAr}$, mục tiêu $\cos\varphi = 0.95$)

| Chỉ số kỹ thuật tại `BUS3` / Nhánh `R_L23` | Trước khi bù | Sau khi bù | Cải thiện |
| :--- | :---: | :---: | :---: |
| Hệ số công suất cụm tải $\cos\varphi_3$ | `0.6803` | `0.9500` | `+0.2697` |
| Điện áp nút phụ tải $|V_{\text{BUS3}}|$ (V) | `197.3345` | `200.4622` | `+3.1276 V` |
| Dòng điện nhánh dây `R_L23` (A) | `11.4000` | `9.0095` | Giảm `20.97%` |
| Tổn thất công suất nhánh `R_L23` (W) | `49.3848` | `30.8448` | **Giảm `37.54%`** |
| Sai số bảo toàn Tellegen toàn lưới (VA) | `6.918e-11` | `8.815e-11` | Đạt chuẩn |

## 3. Thí nghiệm Chuyên sâu 2 — Khảo sát Độ phức tạp Mở rộng $T(n) \approx c \cdot n^\alpha$

- **Hệ số mũ thực nghiệm của bộ giải thưa SuperLU (`COLAMD`)**: $\alpha = 0.1225$

| Số nút mạng thang ($n$) | Số phần tử khác không (`nnz`) | Thời gian Sparse SuperLU (ms) | Thời gian Custom Dense LU (ms) |
| :---: | :---: | :---: | :---: |
| `20` | `57` | `0.2490` | `0.7448` |
| `50` | `147` | `0.2529` | `6.7051` |
| `100` | `297` | `0.3016` | `14.0357` |
| `200` | `597` | `0.3224` | *(bỏ qua cho n > 150)* |
