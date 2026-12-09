"""[TV1] Bộ gác cổng kiểm định dị biệt tô-pô (Topological Degeneracy Gatekeeper).

Phát hiện sớm mọi cấu hình đồ thị khiến hệ phương trình Complex MNA suy biến (singular)
hoặc vi phạm tiên đề Kirchhoff trước khi chuyển sang tầng lắp ráp ma trận (TV2):
1. Nút tham chiếu gốc (Reference Node) hợp lệ và có nhánh đấu nối.
2. Không có nhánh vật lý tự khép kín tại một nút (Self-loop).
3. Đồ thị liên thông toàn cục về nút đất (không có Floating Nodes) và rank(A) = n - 1.
4. Không tồn tại chu trình thuần nguồn áp lý tưởng {VAC, VCVS, CCVS} (vi phạm KVL).
5. Không tồn tại tập cắt thuần nguồn dòng lý tưởng {IAC, VCCS, CCCS} (vi phạm KCL).
"""

from collections import deque
from typing import Any, Dict, Final, List, Optional, Set, Tuple

from ac_analyzer.models import CircuitGraph, Component
from ac_analyzer.topology.incidence import (
    compute_incidence_rank,
    extract_spanning_tree,
    is_physical_branch,
)

IDEAL_VOLTAGE_SOURCE_TYPES: Final[frozenset[str]] = frozenset({"VAC", "VCVS", "CCVS"})
IDEAL_CURRENT_SOURCE_TYPES: Final[frozenset[str]] = frozenset({"IAC", "VCCS", "CCCS"})


class TopologyError(Exception):
    """Lớp ngoại lệ cơ sở cho mọi vi phạm hoặc suy biến tô-pô mạng lưới điện."""


class SelfLoopError(TopologyError):
    """Ngoại lệ khi một nhánh vật lý có nút dương trùng với nút âm (n_pos == n_neg)."""


class FloatingNodeError(TopologyError):
    """Ngoại lệ khi mạng điện có nút cô lập hoặc thành phần không liên thông về nút gốc GND."""


class VoltageSourceLoopError(TopologyError):
    """Ngoại lệ khi tồn tại vòng kín chỉ gồm các nguồn áp lý tưởng (vi phạm KVL / suy biến MNA)."""


class CurrentSourceCutsetError(TopologyError):
    """Ngoại lệ khi tồn tại tập cắt chỉ gồm các nguồn dòng lý tưởng (vi phạm KCL / suy biến MNA)."""


def _bfs_reachable_nodes(
    all_nodes: Set[str],
    branches: List[Component],
    start_node: str,
) -> Set[str]:
    """Duyệt BFS trên đa đồ thị vô hướng để tìm tập các đỉnh liên thông với ``start_node``."""
    if start_node not in all_nodes:
        return set()

    adjacency: Dict[str, List[str]] = {node: [] for node in all_nodes}
    for comp in branches:
        adjacency[comp.n_pos].append(comp.n_neg)
        adjacency[comp.n_neg].append(comp.n_pos)

    visited: Set[str] = {start_node}
    queue: deque[str] = deque([start_node])

    while queue:
        u = queue.popleft()
        for v in adjacency[u]:
            if v not in visited:
                visited.add(v)
                queue.append(v)

    return visited


def _find_forest_path_branch_ids(
    forest_adj: Dict[str, List[Tuple[str, str]]],
    source: str,
    target: str,
) -> List[str]:
    """Tìm đường đi duy nhất nối ``source`` tới ``target`` trên rừng cây nguồn áp để trích mã nhánh."""
    visited: Set[str] = {source}
    parent_map: Dict[str, Tuple[str, str]] = {}
    queue: deque[str] = deque([source])

    while queue:
        u = queue.popleft()
        if u == target:
            break
        for v, branch_id in forest_adj.get(u, []):
            if v not in visited:
                visited.add(v)
                parent_map[v] = (u, branch_id)
                queue.append(v)

    path_ids: List[str] = []
    curr: Optional[str] = target
    while curr is not None and curr != source:
        prev_node, branch_id = parent_map[curr]
        path_ids.append(branch_id)
        curr = prev_node
    path_ids.reverse()
    return path_ids


def _check_voltage_source_loops(
    all_nodes: Set[str],
    physical_branches: List[Component],
) -> None:
    """Dùng Disjoint Set Union (Union-Find) trên đa đồ thị để phát hiện vòng nguồn áp lý tưởng."""
    parent: Dict[str, str] = {node: node for node in all_nodes}
    rank: Dict[str, int] = {node: 0 for node in all_nodes}
    forest_adj: Dict[str, List[Tuple[str, str]]] = {node: [] for node in all_nodes}

    def find(node: str) -> str:
        root = node
        while parent[root] != root:
            root = parent[root]
        curr = node
        while curr != root:
            nxt = parent[curr]
            parent[curr] = root
            curr = nxt
        return root

    def union(root_u: str, root_v: str) -> None:
        if rank[root_u] < rank[root_v]:
            parent[root_u] = root_v
        elif rank[root_u] > rank[root_v]:
            parent[root_v] = root_u
        else:
            parent[root_v] = root_u
            rank[root_u] += 1

    for comp in physical_branches:
        if comp.type not in IDEAL_VOLTAGE_SOURCE_TYPES:
            continue

        root_pos = find(comp.n_pos)
        root_neg = find(comp.n_neg)
        if root_pos == root_neg:
            cycle_ids = _find_forest_path_branch_ids(forest_adj, comp.n_pos, comp.n_neg)
            cycle_ids.append(comp.id)
            raise VoltageSourceLoopError(
                f"Phát hiện vòng kín chỉ chứa nguồn áp lý tưởng (vi phạm KVL): {cycle_ids} "
                f"khép vòng tại cặp nút ('{comp.n_pos}', '{comp.n_neg}')."
            )

        union(root_pos, root_neg)
        forest_adj[comp.n_pos].append((comp.n_neg, comp.id))
        forest_adj[comp.n_neg].append((comp.n_pos, comp.id))


def validate_topology(circuit: CircuitGraph) -> Dict[str, Any]:
    r"""Kiểm định tuần tự 5 điều kiện chính quy tô-pô của mạng lưới điện $G = (V, E)$.

    Trình tự kiểm định nghiêm ngặt:
    1. **Nút gốc (Reference Node):** ``circuit.reference_node`` thuộc ``node_to_idx`` (chỉ số ``0``)
       và có ít nhất 1 nhánh vật lý liên thuộc.
    2. **Nhánh tự khép kín (Self-loop):** Không có nhánh vật lý nào có ``n_pos == n_neg``.
    3. **Tính liên thông & Hạng đại số (Floating Nodes):** Mọi nút đều đi tới được từ ``reference_node``
       qua BFS và $\operatorname{rank}(A) = n - 1$.
    4. **Vòng nguồn áp lý tưởng (Voltage-Source Loops):** Không tồn tại chu trình chỉ gồm các phần tử
       ``{"VAC", "VCVS", "CCVS"}`` (kiểm tra bằng Disjoint Set Union trên đa đồ thị).
    5. **Tập cắt nguồn dòng lý tưởng (Current-Source Cutsets):** Đồ thị con $G_{\text{non-I}}$ sau khi
       gỡ bỏ toàn bộ nhánh ``{"IAC", "VCCS", "CCCS"}`` vẫn phải liên thông hoàn toàn về ``reference_node``.

    Args:
        circuit: Đối tượng ``CircuitGraph`` cần kiểm định.

    Returns:
        Từ điển xác nhận hợp lệ kèm các chỉ số đặc trưng đồ thị:
        ``{"valid": True, "num_nodes": ..., "num_branches": ..., "incidence_rank": ...,
        "spanning_tree_size": ..., "cotree_size": ...}``.

    Raises:
        FloatingNodeError: Nếu nút gốc không có nhánh nối hoặc tồn tại nút/cụm nút cô lập.
        SelfLoopError: Nếu tồn tại nhánh tự khép kín ``n_pos == n_neg``.
        VoltageSourceLoopError: Nếu phát hiện chu trình thuần nguồn áp lý tưởng.
        CurrentSourceCutsetError: Nếu phát hiện tập cắt thuần nguồn dòng lý tưởng.
    """
    physical_branches = [comp for comp in circuit.components if is_physical_branch(comp)]
    all_nodes = set(circuit.node_to_idx.keys())
    ref_node = circuit.reference_node

    # 1. Kiểm tra nút tham chiếu gốc (Reference Node)
    if ref_node not in circuit.node_to_idx or circuit.node_to_idx[ref_node] != 0:
        raise FloatingNodeError(
            f"Nút tham chiếu '{ref_node}' không tồn tại hoặc không có chỉ số 0 trong node_to_idx."
        )

    ref_connected = any(
        comp.n_pos == ref_node or comp.n_neg == ref_node for comp in physical_branches
    )
    if not ref_connected:
        raise FloatingNodeError(
            f"Nút tham chiếu '{ref_node}' không có bất kỳ nhánh vật lý nào nối vào."
        )

    # 2. Kiểm tra nhánh tự khép kín (Self-loop)
    self_loops = [comp for comp in physical_branches if comp.n_pos == comp.n_neg]
    if self_loops:
        offending = [f"{comp.id} ({comp.n_pos} -> {comp.n_neg})" for comp in self_loops]
        raise SelfLoopError(
            f"Phát hiện nhánh vật lý tự khép kín tại cùng một nút: {', '.join(offending)}."
        )

    # 3. Kiểm tra nút cô lập (Floating Nodes) & đối chiếu hạng đại số rank(A) == n - 1
    reachable_all = _bfs_reachable_nodes(all_nodes, physical_branches, start_node=ref_node)
    floating_nodes = sorted(all_nodes - reachable_all)
    if floating_nodes:
        raise FloatingNodeError(
            f"Phát hiện các nút cô lập không liên thông về nút gốc '{ref_node}': {floating_nodes}."
        )

    incidence_rank = compute_incidence_rank(circuit.incidence_matrix)
    if incidence_rank != circuit.num_non_ref_nodes:
        raise FloatingNodeError(
            f"Suy biến hạng ma trận liên thuộc: rank(A) = {incidence_rank} != n - 1 = "
            f"{circuit.num_non_ref_nodes}."
        )

    # 4. Phát hiện vòng kín chỉ chứa nguồn áp lý tưởng (Voltage-Source-Only Loops)
    _check_voltage_source_loops(all_nodes, physical_branches)

    # 5. Phát hiện tập cắt chỉ chứa nguồn dòng lý tưởng (Current-Source-Only Cutsets)
    non_current_branches = [
        comp for comp in physical_branches if comp.type not in IDEAL_CURRENT_SOURCE_TYPES
    ]
    reachable_without_current_sources = _bfs_reachable_nodes(
        all_nodes, non_current_branches, start_node=ref_node
    )
    cutset_isolated_nodes = sorted(all_nodes - reachable_without_current_sources)
    if cutset_isolated_nodes:
        isolated_set = set(cutset_isolated_nodes)
        cutset_sources = [
            comp.id
            for comp in physical_branches
            if comp.type in IDEAL_CURRENT_SOURCE_TYPES
            and ((comp.n_pos in isolated_set) ^ (comp.n_neg in isolated_set))
        ]
        raise CurrentSourceCutsetError(
            f"Phát hiện tập cắt chỉ chứa nguồn dòng lý tưởng {cutset_sources} cô lập "
            f"tập nút {cutset_isolated_nodes} khỏi nút gốc '{ref_node}' (vi phạm KCL)."
        )

    tree_branches, cotree_links = extract_spanning_tree(circuit)
    return {
        "valid": True,
        "num_nodes": circuit.num_nodes,
        "num_branches": circuit.num_branches,
        "incidence_rank": incidence_rank,
        "spanning_tree_size": len(tree_branches),
        "cotree_size": len(cotree_links),
    }


__all__ = [
    "IDEAL_VOLTAGE_SOURCE_TYPES",
    "IDEAL_CURRENT_SOURCE_TYPES",
    "TopologyError",
    "SelfLoopError",
    "FloatingNodeError",
    "VoltageSourceLoopError",
    "CurrentSourceCutsetError",
    "validate_topology",
]
