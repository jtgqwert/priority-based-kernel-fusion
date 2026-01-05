# compiler/fusion.py
from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import List, Dict, Tuple, Set

from .ir import Graph, Node, FusionGroup
from .cost_model import estimate_merge_benefit


# --- Elementwise predicate ----------------------------------------------------

def is_elementwise(node: Node) -> bool:
    # Extend this as we add more ops
    return node.op in {"add", "mul", "relu", "sigmoid", "tanh"}


# --- Internal helpers ---------------------------------------------------------

def _topo_order(graph: Graph) -> List[str]:
    """
    Simple Kahn topological sort over graph.nodes.
    Assumes no cycles (true for typical NN graphs).
    Returns a list of node *names* in topo order.
    """
    indegree: Dict[str, int] = {name: 0 for name in graph.nodes}

    for n in graph.nodes.values():
        for inp in n.inputs:
            if inp in graph.nodes:
                indegree[n.name] += 1

    queue: List[str] = [name for name, deg in indegree.items() if deg == 0]
    order: List[str] = []

    while queue:
        name = queue.pop(0)
        order.append(name)
        node = graph.nodes[name]
        for user_name in node.users:
            if user_name in indegree:
                indegree[user_name] -= 1
                if indegree[user_name] == 0:
                    queue.append(user_name)

    return order


def _shapes_compatible(a: Node, b: Node) -> bool:
    """
    For now, be permissive: if shapes are set, require equality;
    if they are None, assume they are compatible (since we're in a toy setting).
    """
    if a.shape is None or b.shape is None:
        return True
    return a.shape == b.shape


def _can_fuse_pair(prod: Node, cons: Node) -> bool:
    """
    Can we fuse prod -> cons into a single FusionGroup (as part of a chain)?
    Requirements:
      - Both ops are elementwise.
      - Shapes are compatible (when present).
      - prod has exactly one user, and it's cons (no branching).
    """
    if not (is_elementwise(prod) and is_elementwise(cons)):
        return False

    if not _shapes_compatible(prod, cons):
        return False

    if len(prod.users) != 1 or cons.name not in prod.users:
        return False

    return True


# --- Greedy fusion ------------------------------------------------------------

def greedy_fusion_pass(graph: Graph) -> Tuple[Graph, List[FusionGroup]]:
    """
    Greedy fusion of linear chains of elementwise operations.

    Strategy:
      1. Topologically sort the graph.
      2. For each elementwise node that does *not* have a fusible
         elementwise predecessor, start a chain.
      3. Grow the chain forward as long as there is exactly one fusible
         elementwise successor (no branching).
      4. If the chain has length >= 2, emit a FusionGroup.

    This pass does NOT mutate the Graph; it only discovers fusion
    opportunities and returns a list of FusionGroups.
    """
    order = _topo_order(graph)
    visited: Set[str] = set()
    groups: List[FusionGroup] = []
    fusion_counter = 0

    # Helper: does this node have any fusible elementwise predecessor?
    def has_fusible_pred(n: Node) -> bool:
        for inp_name in n.inputs:
            if inp_name in graph.nodes:
                pred = graph.nodes[inp_name]
                if _can_fuse_pair(pred, n):
                    return True
        return False

    for name in order:
        if name not in graph.nodes:
            continue
        if name in visited:
            continue

        node = graph.nodes[name]
        if not is_elementwise(node):
            continue
        if has_fusible_pred(node):
            # This node will be consumed as part of a chain starting earlier.
            continue

        # Start a new chain from this node.
        chain: List[Node] = [node]
        visited.add(node.name)
        current = node

        while True:
            # Candidate consumers of current
            user_candidates = [
                graph.nodes[u_name]
                for u_name in current.users
                if u_name in graph.nodes
            ]
            fusible_users = [u for u in user_candidates if _can_fuse_pair(current, u)]

            # Linear chain: require exactly one fusible successor
            if len(fusible_users) != 1:
                break

            nxt = fusible_users[0]

            if nxt.name in visited:
                break

            chain.append(nxt)
            visited.add(nxt.name)
            current = nxt

        if len(chain) < 2:
            # Not a real fusion opportunity
            continue

        # Build the FusionGroup for this chain
        chain_names = {n.name for n in chain}
        chain_last = chain[-1]

        # Collect external inputs (producers outside the chain), de-duplicated
        external_inputs: List[str] = []
        seen_ext: Set[str] = set()
        for n in chain:
            for inp_name in n.inputs:
                if inp_name not in chain_names and inp_name not in seen_ext:
                    external_inputs.append(inp_name)
                    seen_ext.add(inp_name)

        fg = FusionGroup(
            name=f"fusion_{fusion_counter}",
            nodes=[n.name for n in chain],  # topological by construction
            inputs=external_inputs,
            output=chain_last.name,
            shape=chain_last.shape,
        )
        fusion_counter += 1
        groups.append(fg)

    return graph, groups


# --- Priority-based fusion ------------------------------

def priority_based_fusion_pass(
    graph: Graph,
    alpha: float = 1.0,
    beta: float = 10.0,
    gamma: float = 0.0,
    k_cap: int | None = None,
) -> Tuple[Graph, List[FusionGroup]]:
    """
    Priority-based fusion using a simple cost model.

    Strategy:
      1) Initialize one FusionGroup per elementwise node (size-1 groups).
      2) For every fusible edge prod -> cons, create a candidate merge
         between the groups containing prod and cons, with priority equal
         to (unfused_cost - fused_cost).
      3) Push all candidates into a max-heap.
      4) While the heap is non-empty:
           - Pop the best candidate.
           - If the groups are still active and the benefit > 0,
             commit the merge:
               * create a new merged group
               * retire the old groups
               * update node->group mapping
               * add new candidates involving the new group
      5) Return the final list of groups.

    This pass does NOT mutate the Graph; it only discovers fusion
    opportunities and returns a list of FusionGroups.
    """
    # 1) Initialize groups: one per elementwise node
    active_groups: Dict[int, FusionGroup] = {}
    node_to_gid: Dict[str, int] = {}

    gid_counter = 0
    for name, node in graph.nodes.items():
        if not is_elementwise(node):
            continue
        gid = gid_counter
        gid_counter += 1
        fg = FusionGroup(
            name=f"fusion_{name}",
            nodes=[name],
            inputs=node.inputs[:],
            output=name,
            shape=node.shape,
        )
        active_groups[gid] = fg
        node_to_gid[name] = gid

    # If there are 0 or 1 elementwise nodes, nothing to do
    if len(active_groups) <= 1:
        return graph, list(active_groups.values())

    # 2) Helper: build merged group for two groups A->B along a boundary edge
    def build_merged_group(fg_a: FusionGroup, fg_b: FusionGroup) -> FusionGroup:
        merged_nodes = fg_a.nodes + fg_b.nodes
        merged_set = set(merged_nodes)
        merged_inputs: List[str] = []
        seen: Set[str] = set()

        for n_name in merged_nodes:
            n = graph.nodes[n_name]
            for inp_name in n.inputs:
                if inp_name not in merged_set and inp_name not in seen:
                    merged_inputs.append(inp_name)
                    seen.add(inp_name)

        return FusionGroup(
            name=f"{fg_a.name}_{fg_b.name}",
            nodes=merged_nodes,
            inputs=merged_inputs,
            output=fg_b.output,
            shape=graph.nodes[fg_b.output].shape,
        )

    # 3) Heap of candidate merges: (-benefit, merge_id, gid_a, gid_b, merged_group)
    heap: List[tuple] = []
    merge_id_counter = 0

    def maybe_add_candidate_from_edge(prod_name: str, cons_name: str):
        nonlocal merge_id_counter
        # Both must be elementwise and currently grouped
        if prod_name not in node_to_gid or cons_name not in node_to_gid:
            return
        gid_a = node_to_gid[prod_name]
        gid_b = node_to_gid[cons_name]
        if gid_a == gid_b:
            return
        if gid_a not in active_groups or gid_b not in active_groups:
            return

        fg_a = active_groups[gid_a]
        fg_b = active_groups[gid_b]

        # Require that this edge is from the tail of A to the head of B
        if fg_a.output != prod_name:
            return
        if not fg_b.nodes:
            return
        if fg_b.nodes[0] != cons_name:
            return

        prod_node = graph.nodes[prod_name]
        cons_node = graph.nodes[cons_name]
        if not _can_fuse_pair(prod_node, cons_node):
            return

        merged = build_merged_group(fg_a, fg_b)
        benefit = estimate_merge_benefit(
            fg_a,
            fg_b,
            merged,
            graph,
            alpha,
            beta,
            gamma,
            k_cap,
        )
        if benefit <= 0.0:
            return

        heapq.heappush(
            heap,
            (-benefit, merge_id_counter, gid_a, gid_b, merged),
        )
        merge_id_counter += 1

    # Initial candidates: for every fusible edge prod -> cons
    for cons in graph.nodes.values():
        if not is_elementwise(cons):
            continue
        for prod_name in cons.inputs:
            if prod_name in graph.nodes:
                prod = graph.nodes[prod_name]
                if is_elementwise(prod):
                    maybe_add_candidate_from_edge(prod_name, cons.name)

    # 4) Main loop: pick best merges while beneficial
    while heap:
        neg_benefit, _, gid_a, gid_b, merged_group = heapq.heappop(heap)
        benefit = -neg_benefit

        # Check groups are still active
        if gid_a not in active_groups or gid_b not in active_groups:
            continue

        if benefit <= 0.0:
            # No more profitable merges
            break

        # Commit merge: create new group, retire the old two
        new_gid = gid_counter
        gid_counter += 1
        active_groups[new_gid] = merged_group

        fg_a = active_groups.pop(gid_a)
        fg_b = active_groups.pop(gid_b)

        # Update node->group mapping
        for n_name in merged_group.nodes:
            node_to_gid[n_name] = new_gid

        # --- Rebuild all candidates from scratch on the updated groups ---
        heap = []
        merge_id_counter = 0

        for cons in graph.nodes.values():
            if not is_elementwise(cons):
                continue
            for prod_name in cons.inputs:
                if prod_name in graph.nodes and is_elementwise(graph.nodes[prod_name]):
                    maybe_add_candidate_from_edge(prod_name, cons.name)


    # 5) Return final groups
    final_groups = [fg for fg in active_groups.values() if len(fg.nodes) >= 2]
    return graph, final_groups