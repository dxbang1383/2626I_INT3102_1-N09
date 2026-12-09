"""[TV1] Bộ đọc tệp Netlist JSON và chuẩn hóa cấu trúc đồ thị mạch điện.

Thực hiện kiểm tra cú pháp, miền giá trị vật lý của linh kiện, ánh xạ nút chuẩn hóa
(nút gốc ``reference_node -> 0``, các nút còn lại sắp xếp từ điển ``1, ..., n - 1``)
và khởi tạo ``CircuitGraph`` kèm ``SweepConfig`` (nếu có).
"""

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

from ac_analyzer.models import (
    VALID_COMPONENT_TYPES,
    VALID_SWEEP_SCALES,
    CircuitGraph,
    Component,
    SweepConfig,
)
from ac_analyzer.topology.incidence import build_incidence_matrix, is_physical_branch

STRICTLY_POSITIVE_PASSIVE_TYPES = frozenset({"R", "L", "C"})


def _parse_finite_float(raw_value: Any, field_name: str, context: str) -> float:
    """Ép kiểu sang số thực ``float`` và đảm bảo giá trị hữu hạn (không phải NaN/Inf)."""
    if isinstance(raw_value, bool):
        raise ValueError(f"Trường '{field_name}' của {context} phải là số thực, không phải boolean.")
    try:
        value = float(raw_value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Trường '{field_name}' của {context} không thể chuyển sang số thực: {raw_value!r}."
        ) from exc
    if not math.isfinite(value):
        raise ValueError(
            f"Trường '{field_name}' của {context} phải là số thực hữu hạn, nhận: {raw_value!r}."
        )
    return value


def _parse_optional_node(raw_value: Any) -> Optional[str]:
    """Chuẩn hóa chuỗi tên nút/nhánh tùy chọn (trả về ``None`` nếu không khai báo)."""
    if raw_value is None:
        return None
    cleaned = str(raw_value).strip()
    return cleaned if cleaned else None


def _parse_sweep_config(raw_sweep: Any) -> SweepConfig:
    """Xác thực và dựng đối tượng ``SweepConfig`` từ mục ``sweep_config`` của JSON."""
    if not isinstance(raw_sweep, dict):
        raise ValueError("Trường 'sweep_config' phải là một đối tượng JSON (dict).")

    required_keys = ("f_start_hz", "f_stop_hz", "points", "scale", "input_node", "output_node")
    for key in required_keys:
        if key not in raw_sweep:
            raise ValueError(f"Cấu hình 'sweep_config' thiếu trường bắt buộc '{key}'.")

    f_start = _parse_finite_float(raw_sweep["f_start_hz"], "f_start_hz", "sweep_config")
    f_stop = _parse_finite_float(raw_sweep["f_stop_hz"], "f_stop_hz", "sweep_config")
    if f_start <= 0.0 or f_stop <= 0.0:
        raise ValueError(
            f"Tần số quét trong 'sweep_config' phải dương: f_start_hz={f_start}, f_stop_hz={f_stop}."
        )
    if f_stop < f_start:
        raise ValueError(
            f"f_stop_hz ({f_stop}) phải lớn hơn hoặc bằng f_start_hz ({f_start}) trong 'sweep_config'."
        )

    raw_points = raw_sweep["points"]
    if isinstance(raw_points, bool) or not isinstance(raw_points, int) or raw_points < 1:
        raise ValueError(
            f"Trường 'points' trong 'sweep_config' phải là số nguyên dương >= 1, nhận: {raw_points!r}."
        )

    scale = str(raw_sweep["scale"]).strip().lower()
    if scale not in VALID_SWEEP_SCALES:
        raise ValueError(
            f"Trường 'scale' trong 'sweep_config' không hợp lệ ('{scale}'). "
            f"Chỉ chấp nhận: {sorted(VALID_SWEEP_SCALES)}."
        )

    input_node = str(raw_sweep["input_node"]).strip()
    output_node = str(raw_sweep["output_node"]).strip()
    if not input_node or not output_node:
        raise ValueError("Trường 'input_node' và 'output_node' trong 'sweep_config' không được rỗng.")

    return SweepConfig(
        f_start_hz=f_start,
        f_stop_hz=f_stop,
        points=raw_points,
        scale=scale,
        input_node=input_node,
        output_node=output_node,
    )


def parse_circuit_dict(data: Dict[str, Any]) -> Tuple[CircuitGraph, Optional[SweepConfig]]:
    """Chuẩn hóa dữ liệu từ điển JSON Netlist thành ``(CircuitGraph, Optional[SweepConfig])``.

    Quy tắc xác thực và đánh số nút:
    - Bắt buộc có ``name`` (chuỗi không rỗng), ``default_frequency_hz`` (hoặc ``frequency_hz``, ``> 0``),
      ``components`` (danh sách không rỗng); ``reference_node`` mặc định là ``"GND"``.
    - Mã ``id`` linh kiện là duy nhất; ``type`` thuộc tập 10 phần tử hợp lệ.
    - Các phần tử thụ động ``R, L, C`` bắt buộc có ``value > 0``.
    - Nút tham chiếu ``reference_node`` được ánh xạ cố định về ``0``; toàn bộ các nút vật lý
      khác được sắp xếp theo thứ tự bảng chữ cái (từ điển) và gán chỉ số ``1, 2, ..., n - 1``.

    Args:
        data: Từ điển cấu trúc mạch điện đọc từ JSON hoặc tạo trực tiếp trong bộ kiểm thử.

    Returns:
        Bộ ``(circuit_graph, sweep_config)``.

    Raises:
        ValueError: Nếu dữ liệu thiếu trường bắt buộc, sai kiểu hoặc vi phạm ràng buộc vật lý.
    """
    if not isinstance(data, dict):
        raise ValueError("Dữ liệu mạch điện đầu vào phải là một từ điển (dict).")

    if "name" not in data or not str(data["name"]).strip():
        raise ValueError("Thiếu trường bắt buộc 'name' hoặc tên mạch rỗng.")
    name = str(data["name"]).strip()

    if "default_frequency_hz" in data:
        freq_key = "default_frequency_hz"
    elif "frequency_hz" in data:
        freq_key = "frequency_hz"
    else:
        raise ValueError("Thiếu trường bắt buộc 'default_frequency_hz'.")

    frequency_hz = _parse_finite_float(data[freq_key], freq_key, f"mạch '{name}'")
    if frequency_hz <= 0.0:
        raise ValueError(
            f"Tần số hoạt động '{freq_key}' phải lớn hơn 0 Hz, nhận: {frequency_hz}."
        )

    reference_node = str(data.get("reference_node", "GND")).strip()
    if not reference_node:
        raise ValueError("Trường 'reference_node' không được là chuỗi rỗng.")

    raw_components = data.get("components")
    if not isinstance(raw_components, list) or len(raw_components) == 0:
        raise ValueError("Trường 'components' phải là một danh sách linh kiện không rỗng.")

    components: List[Component] = []
    seen_ids: Set[str] = set()
    physical_nodes: Set[str] = set()

    for idx, item in enumerate(raw_components):
        if not isinstance(item, dict):
            raise ValueError(f"Phần tử thứ {idx} trong 'components' phải là một dict.")

        comp_id = str(item.get("id", "")).strip()
        if not comp_id:
            raise ValueError(f"Phần tử thứ {idx} trong 'components' thiếu mã 'id'.")
        if comp_id in seen_ids:
            raise ValueError(f"Phát hiện trùng lặp mã linh kiện 'id': '{comp_id}'.")
        seen_ids.add(comp_id)

        comp_type = str(item.get("type", "")).strip().upper()
        if comp_type not in VALID_COMPONENT_TYPES:
            raise ValueError(
                f"Phần tử '{comp_id}' có loại '{comp_type}' không hợp lệ. "
                f"Tập hợp lệ: {sorted(VALID_COMPONENT_TYPES)}."
            )

        if comp_type == "M":
            n_pos = str(item.get("n_pos", "")).strip()
            n_neg = str(item.get("n_neg", "")).strip()
        else:
            if "n_pos" not in item or "n_neg" not in item:
                raise ValueError(
                    f"Phần tử nhánh vật lý '{comp_id}' ({comp_type}) thiếu 'n_pos' hoặc 'n_neg'."
                )
            n_pos = str(item["n_pos"]).strip()
            n_neg = str(item["n_neg"]).strip()
            if not n_pos or not n_neg:
                raise ValueError(
                    f"Phần tử nhánh vật lý '{comp_id}' ({comp_type}) có tên nút rỗng."
                )

        if comp_type in STRICTLY_POSITIVE_PASSIVE_TYPES:
            if "value" not in item:
                raise ValueError(
                    f"Phần tử thụ động '{comp_id}' ({comp_type}) thiếu trường bắt buộc 'value'."
                )
            value = _parse_finite_float(item["value"], "value", f"phần tử '{comp_id}'")
            if value <= 0.0:
                raise ValueError(
                    f"Phần tử thụ động '{comp_id}' ({comp_type}) bắt buộc có giá trị > 0, nhận: {value}."
                )
        elif "value" in item and item["value"] is not None:
            value = _parse_finite_float(item["value"], "value", f"phần tử '{comp_id}'")
        else:
            value = 0.0

        magnitude = (
            _parse_finite_float(item["magnitude"], "magnitude", f"phần tử '{comp_id}'")
            if "magnitude" in item and item["magnitude"] is not None
            else 0.0
        )
        phase_deg = (
            _parse_finite_float(item["phase_deg"], "phase_deg", f"phần tử '{comp_id}'")
            if "phase_deg" in item and item["phase_deg"] is not None
            else 0.0
        )

        comp = Component(
            id=comp_id,
            type=comp_type,
            n_pos=n_pos,
            n_neg=n_neg,
            value=value,
            magnitude=magnitude,
            phase_deg=phase_deg,
            ctrl_pos=_parse_optional_node(item.get("ctrl_pos")),
            ctrl_neg=_parse_optional_node(item.get("ctrl_neg")),
            ctrl_branch=_parse_optional_node(item.get("ctrl_branch")),
            coupled_branch=_parse_optional_node(item.get("coupled_branch")),
        )
        components.append(comp)

        if is_physical_branch(comp):
            physical_nodes.add(comp.n_pos)
            physical_nodes.add(comp.n_neg)

    non_ref_sorted = sorted(physical_nodes - {reference_node})
    node_to_idx: Dict[str, int] = {reference_node: 0}
    for next_idx, node_name in enumerate(non_ref_sorted, start=1):
        node_to_idx[node_name] = next_idx
    idx_to_node: Dict[int, str] = {idx: node for node, idx in node_to_idx.items()}

    incidence_matrix = build_incidence_matrix(components, node_to_idx)

    circuit_graph = CircuitGraph(
        name=name,
        frequency_hz=frequency_hz,
        reference_node=reference_node,
        components=components,
        node_to_idx=node_to_idx,
        idx_to_node=idx_to_node,
        incidence_matrix=incidence_matrix,
    )

    sweep_config: Optional[SweepConfig] = None
    if "sweep_config" in data and data["sweep_config"] is not None:
        sweep_config = _parse_sweep_config(data["sweep_config"])

    return circuit_graph, sweep_config


def parse_netlist(filepath: Union[str, Path]) -> Tuple[CircuitGraph, Optional[SweepConfig]]:
    """Đọc tệp Netlist JSON (UTF-8) từ đĩa và chuẩn hóa thành ``(CircuitGraph, Optional[SweepConfig])``.

    Args:
        filepath: Đường dẫn tới tệp JSON mô tả mạch điện.

    Returns:
        Bộ ``(circuit_graph, sweep_config)``.

    Raises:
        FileNotFoundError: Nếu đường dẫn tệp không tồn tại hoặc không phải là tệp.
        ValueError: Nếu cú pháp JSON lỗi hoặc dữ liệu mạch không hợp lệ.
    """
    path = Path(filepath)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp Netlist JSON tại đường dẫn: {path}")

    try:
        raw_text = path.read_text(encoding="utf-8")
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Tệp Netlist '{path}' không đúng định dạng JSON hợp lệ: {exc}") from exc

    return parse_circuit_dict(data)


__all__ = ["parse_circuit_dict", "parse_netlist"]
