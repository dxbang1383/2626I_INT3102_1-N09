# Thí nghiệm Trả lời Câu hỏi N09: Phụ tải Đều vs. Phụ tải Lệch (Lưới 50 Hz)

Giữ nguyên tổng điện dẫn tải $G_{\text{tổng}}$ và tổng độ cảm nghịch đảo $\sum 1/L_k$ trên cả 3 kịch bản:

| Kịch bản | Nút áp thấp nhất | $|V_{\min}|$ (V) | Sụt áp $\Delta U_{\max}$ (%) | Dòng $R_{L23}$ (A) | Tổn thất $R_{L23}$ (W) | Tổng tổn thất dây (W) | $\kappa(M)$ | Tellegen (VA) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Kịch bản 1: Phụ tải đều (25% / nút) | `BUS3` | `198.42` | `9.81%` | `9.58` | `34.85` | `577.97` | `92.20` | `4.01e-11` |
| Kịch bản 2: Lệch vừa (Chuẩn lưới 50 Hz) | `BUS3` | `197.33` | `10.30%` | `11.40` | `49.38` | `604.49` | `91.96` | `6.92e-11` |
| Kịch bản 3: Dồn cực đoan về BUS3 (65%) | `BUS3` | `193.86` | `11.88%` | `17.44` | `115.56` | `699.50` | `91.51` | `8.36e-11` |
