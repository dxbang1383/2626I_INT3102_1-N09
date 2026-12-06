"""[TV5] Vẽ và xuất biểu đồ khoa học chất lượng cao vào thư mục results/."""


def plot_bode(sweep_result: dict, save_path: str | None = None) -> None:
    """Vẽ biểu đồ Bode hai tầng (Biên độ dB và Góc pha deg)."""
    raise NotImplementedError("TV5 sẽ triển khai plot_bode()")


def plot_phasor(node_voltages: dict[str, complex], save_path: str | None = None) -> None:
    """Vẽ giản đồ vector pha (Fresnel) cho điện áp các nút."""
    raise NotImplementedError("TV5 sẽ triển khai plot_phasor()")


def plot_voltage_profile(node_voltages: dict[str, complex], save_path: str | None = None) -> None:
    """Vẽ hồ sơ phân bố biên độ điện áp để nhận diện nút sụt áp mạnh nhất."""
    raise NotImplementedError("TV5 sẽ triển khai plot_voltage_profile()")
