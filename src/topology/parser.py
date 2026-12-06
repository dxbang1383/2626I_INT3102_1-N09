"""[TV1] Đọc tệp Netlist JSON và ánh xạ tên nút về chỉ số nguyên liên tục (GND = 0)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .models import CircuitGraph, Component

SUPPORTED_TYPES = {"R", "L", "C", "V", "I"}


def parse_netlist_dict(data: dict[str, Any]) -> CircuitGraph:
    """Chuyển từ điển JSON Netlist thành đối tượng CircuitGraph đã chuẩn hóa.

    Quy ước (theo docs/INTERFACE_CONTRACT.md):
    - Nút đất (trường ``ground``, mặc định ``"GND"``; cũng chấp nhận ``"0"``)
      luôn được ánh xạ về chỉ số ``0``.
    - Các nút còn lại được đánh số liên tục ``1, 2, ..., n - 1`` theo thứ tự xuất hiện.
    - Linh kiện thụ động ``R, L, C`` phải có ``value > 0``.
    """
    if not isinstance(data, dict):
        raise ValueError("Dữ liệu Netlist phải là một JSON object (dict).")

    raw_components = data.get("components")
    if not isinstance(raw_components, list) or len(raw_components) == 0:
        raise ValueError("Trường 'components' phải là danh sách không rỗng.")

    name = str(data.get("name", "unnamed_circuit"))
    frequency_hz = float(data.get("frequency_hz", 50.0))
    if frequency_hz < 0:
        raise ValueError(f"Tần số frequency_hz không được âm: {frequency_hz}")

    ground_name = str(data.get("ground", "GND"))
    node_to_idx: dict[str, int] = {ground_name: 0}
    idx_to_node: dict[int, str] = {0: ground_name}

    def get_or_assign_node(node_name: str) -> int:
        # Nếu file dùng "0" trong khi ground mặc định là "GND" thì quy về nút đất 0
        if node_name == ground_name or (ground_name == "GND" and node_name == "0"):
            return 0
        if node_name not in node_to_idx:
            new_idx = len(node_to_idx)
            node_to_idx[node_name] = new_idx
            idx_to_node[new_idx] = node_name
        return node_to_idx[node_name]

    components: list[Component] = []
    seen_ids: set[str] = set()

    for idx, item in enumerate(raw_components):
        if not isinstance(item, dict):
            raise ValueError(f"Phần tử thứ {idx} trong 'components' phải là dict.")

        comp_id = str(item.get("id", "")).strip()
        if not comp_id:
            raise ValueError(f"Phần tử thứ {idx} thiếu trường 'id'.")
        if comp_id in seen_ids:
            raise ValueError(f"Trùng mã linh kiện 'id': {comp_id}")
        seen_ids.add(comp_id)

        comp_type = str(item.get("type", "")).strip().upper()
        if comp_type not in SUPPORTED_TYPES:
            raise ValueError(
                f"Linh kiện '{comp_id}' có loại '{comp_type}' không hợp lệ. "
                f"Chỉ hỗ trợ: {sorted(SUPPORTED_TYPES)}."
            )

        if "node_pos" not in item or "node_neg" not in item:
            raise ValueError(f"Linh kiện '{comp_id}' thiếu 'node_pos' hoặc 'node_neg'.")

        n_pos = get_or_assign_node(str(item["node_pos"]).strip())
        n_neg = get_or_assign_node(str(item["node_neg"]).strip())

        if comp_type in {"R", "L", "C"}:
            if "value" not in item:
                raise ValueError(f"Linh kiện thụ động '{comp_id}' ({comp_type}) thiếu 'value'.")
            val = float(item["value"])
            if val <= 0:
                raise ValueError(
                    f"Linh kiện thụ động '{comp_id}' ({comp_type}) phải có value > 0, nhận: {val}."
                )
            components.append(
                Component(
                    id=comp_id,
                    type=comp_type,
                    node_pos=n_pos,
                    node_neg=n_neg,
                    value=val,
                )
            )
        else:
            # Nguồn AC độc lập ("V" hoặc "I")
            amp = float(item.get("amplitude", 0.0))
            phase = float(item.get("phase_deg", 0.0))
            components.append(
                Component(
                    id=comp_id,
                    type=comp_type,
                    node_pos=n_pos,
                    node_neg=n_neg,
                    amplitude=amp,
                    phase_deg=phase,
                )
            )

    return CircuitGraph(
        name=name,
        frequency_hz=frequency_hz,
        node_to_idx=node_to_idx,
        idx_to_node=idx_to_node,
        components=components,
    )


def parse_netlist(filepath: str | Path) -> CircuitGraph:
    """Đọc tệp Netlist JSON từ đường dẫn ``filepath`` và trả về ``CircuitGraph``."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy tệp Netlist: {path}")

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    return parse_netlist_dict(data)
