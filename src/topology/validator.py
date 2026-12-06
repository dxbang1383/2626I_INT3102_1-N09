"""[TV1] Lập ma trận liên thuộc rút gọn A, cây khung và kiểm định dị biệt tô-pô."""

from __future__ import annotations

from collections import deque

import numpy as np

from .models import CircuitGraph, Component


def build_incidence_matrix(circuit: CircuitGraph) -> np.ndarray:
    """Xây dựng ma trận liên thuộc nút-nhánh rút gọn A ∈ R^((n-1) x b).

    Quy ước (bỏ hàng ứng với nút đất GND = 0):
        a[i, j] = +1 nếu nhánh j đi ra khỏi nút (i + 1)
        a[i, j] = -1 nếu nhánh j đi vào nút (i + 1)
        a[i, j] =  0 nếu nhánh j không nối với nút (i + 1) (hoặc tự khép)
    """
    n_unknown = circuit.num_unknown_nodes
    n_branches = len(circuit.components)
    A = np.zeros((n_unknown, n_branches), dtype=float)

    for j, comp in enumerate(circuit.components):
        if comp.node_pos > 0:
            A[comp.node_pos - 1, j] += 1.0
        if comp.node_neg > 0:
            A[comp.node_neg - 1, j] -= 1.0

    return A


def check_incidence_rank(circuit: CircuitGraph) -> tuple[int, int]:
    """Kiểm tra hạng của ma trận liên thuộc rút gọn A (WBS 1.1.2).

    Trả về: ``(rank_A, n_unknown_nodes)``.
    Với đồ thị liên thông, luôn có ``rank(A) == n - 1``.
    """
    A = build_incidence_matrix(circuit)
    rank_a = int(np.linalg.matrix_rank(A)) if A.size > 0 else 0
    return rank_a, circuit.num_unknown_nodes


def find_spanning_tree(circuit: CircuitGraph) -> tuple[list[Component], list[Component]]:
    """Phân tách đồ thị mạch thành cây khung (spanning tree) và đồng cây (co-tree) (WBS 1.1.1).

    Duyệt BFS bắt đầu từ nút gốc GND (0):
    - Các nhánh mở rộng tới đỉnh chưa thăm thuộc cây khung (n - 1 nhánh nếu liên thông).
    - Các nhánh còn lại thuộc đồng cây (b - n + 1 dây nối).
    """
    adj: dict[int, list[tuple[int, int]]] = {i: [] for i in range(circuit.num_nodes)}
    for idx, comp in enumerate(circuit.components):
        adj[comp.node_pos].append((comp.node_neg, idx))
        adj[comp.node_neg].append((comp.node_pos, idx))

    visited: set[int] = {0}
    queue: deque[int] = deque([0])
    tree_indices: set[int] = set()

    while queue:
        u = queue.popleft()
        for v, edge_idx in adj[u]:
            if v not in visited:
                visited.add(v)
                tree_indices.add(edge_idx)
                queue.append(v)

    tree_branches = [c for i, c in enumerate(circuit.components) if i in tree_indices]
    cotree_links = [c for i, c in enumerate(circuit.components) if i not in tree_indices]
    return tree_branches, cotree_links


def _bfs_reachable(num_nodes: int, edges: list[tuple[int, int]], start: int = 0) -> set[int]:
    """Trả về tập chỉ số đỉnh đi tới được từ ``start`` trên đồ thị vô hướng."""
    adj: list[list[int]] = [[] for _ in range(num_nodes)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)

    visited: set[int] = {start}
    queue: deque[int] = deque([start])
    while queue:
        u = queue.popleft()
        for v in adj[u]:
            if v not in visited:
                visited.add(v)
                queue.append(v)
    return visited


def _detect_voltage_source_loops(circuit: CircuitGraph) -> list[str]:
    """(1.3.2) Phát hiện vòng kín chỉ gồm các nguồn áp lý tưởng (vi phạm KVL) bằng Union-Find."""
    parent = list(range(circuit.num_nodes))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    errors: list[str] = []
    for comp in circuit.voltage_sources:
        ru = find(comp.node_pos)
        rv = find(comp.node_neg)
        if ru == rv:
            n1 = circuit.idx_to_node[comp.node_pos]
            n2 = circuit.idx_to_node[comp.node_neg]
            errors.append(
                f"[Lỗi 1.3.2 - Vòng kín nguồn áp] Nguồn áp '{comp.id}' ({n1} -> {n2}) "
                f"tạo vòng kín nguồn áp lý tưởng (vi phạm KVL / suy biến ma trận MNA)."
            )
        else:
            parent[ru] = rv
    return errors


def validate_topology(circuit: CircuitGraph) -> list[str]:
    """Kiểm định toàn diện dị biệt tô-pô của mạch điện (WBS 1.3).

    Trả về danh sách thông báo lỗi (rỗng nếu mạch hoàn toàn hợp lệ):
    - Kiểm tra mạch rỗng và nhánh tự khép (node_pos == node_neg).
    - (1.3.1) Phát hiện nút cô lập (floating nodes) không nối về nút đất GND.
    - (1.3.2) Phát hiện vòng kín nguồn áp lý tưởng (KVL violation).
    - (1.3.3) Phát hiện tập cắt nguồn dòng lý tưởng (KCL violation).
    """
    errors: list[str] = []

    if not circuit.components:
        return ["[Lỗi tô-pô] Mạch điện không có linh kiện nào."]

    # 0. Kiểm tra nhánh tự khép (self-loop)
    for comp in circuit.components:
        if comp.node_pos == comp.node_neg:
            node_name = circuit.idx_to_node[comp.node_pos]
            errors.append(
                f"[Lỗi nhánh tự khép] Linh kiện '{comp.id}' ({comp.type}) nối hai đầu "
                f"vào cùng một nút '{node_name}'."
            )

    # Kiểm tra nút đất GND có thực sự được nối vào mạch không
    gnd_connected = any(c.node_pos == 0 or c.node_neg == 0 for c in circuit.components)
    if not gnd_connected:
        gnd_name = circuit.idx_to_node[0]
        errors.append(
            f"[Lỗi 1.3.1 - Thiếu nút đất] Nút tham chiếu '{gnd_name}' không nối với linh kiện nào."
        )

    # 1.3.1 Phát hiện nút cô lập (Floating nodes)
    all_edges = [(c.node_pos, c.node_neg) for c in circuit.components]
    reachable_all = _bfs_reachable(circuit.num_nodes, all_edges, start=0)
    floating = [
        circuit.idx_to_node[i]
        for i in range(1, circuit.num_nodes)
        if i not in reachable_all
    ]
    if floating:
        errors.append(
            f"[Lỗi 1.3.1 - Nút cô lập] Các nút sau không liên thông về nút đất: {floating}."
        )

    # 1.3.2 Phát hiện vòng kín nguồn áp lý tưởng
    errors.extend(_detect_voltage_source_loops(circuit))

    # 1.3.3 Phát hiện tập cắt nguồn dòng lý tưởng
    # Nếu bỏ toàn bộ nhánh nguồn dòng "I" mà các nút vốn liên thông bị tách khỏi GND
    # => tồn tại một tập cắt (cutset) chỉ gồm nguồn dòng lý tưởng (vi phạm KCL).
    has_current_source = any(c.type == "I" for c in circuit.components)
    if has_current_source:
        non_i_edges = [(c.node_pos, c.node_neg) for c in circuit.components if c.type != "I"]
        reachable_no_i = _bfs_reachable(circuit.num_nodes, non_i_edges, start=0)
        cutset_nodes = [
            circuit.idx_to_node[i]
            for i in reachable_all
            if i != 0 and i not in reachable_no_i
        ]
        if cutset_nodes:
            errors.append(
                f"[Lỗi 1.3.3 - Tập cắt nguồn dòng] Cụm nút {cutset_nodes} chỉ nối với "
                f"phần còn lại của mạch qua nguồn dòng lý tưởng (vi phạm KCL)."
            )

    return errors
