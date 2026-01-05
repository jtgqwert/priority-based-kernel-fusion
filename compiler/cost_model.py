# compiler/cost_model.py
from __future__ import annotations

import math
from .ir import Graph, FusionGroup


def estimate_group_cost(
    fg: FusionGroup,
    graph: Graph,
    alpha: float = 1.0,
    beta: float = 10.0,
    gamma: float = 0.0,
    k_cap: int | None = None,
) -> float:
    """
    Approximate runtime of a single fusion group.

    Base cost:
        T_base = beta + alpha * numel * k

    Optional penalty for large groups (k > k_cap):
        penalty = gamma * numel * (k - k_cap)^2

    With gamma=0 or k_cap=None, this reduces to the simple model.
    """
    out_node = graph.nodes[fg.output]
    if out_node.shape is None:
        numel = 1.0
    else:
        numel = float(math.prod(out_node.shape))

    k = len(fg.nodes)
    cost = beta + alpha * numel * k

    if gamma != 0.0 and k_cap is not None and k > k_cap:
        penalty = gamma * numel * (k - k_cap) ** 2
        cost += penalty

    return cost


def estimate_merge_benefit(
    fg_a: FusionGroup,
    fg_b: FusionGroup,
    fg_merged: FusionGroup,
    graph: Graph,
    alpha: float = 1.0,
    beta: float = 10.0,
    gamma: float = 0.0,
    k_cap: int | None = None,
) -> float:
    """
    Benefit of merging two groups:

        benefit = cost(unfused) - cost(fused)
                = (cost_a + cost_b) - cost_merged
    """
    cost_a = estimate_group_cost(fg_a, graph, alpha, beta, gamma, k_cap)
    cost_b = estimate_group_cost(fg_b, graph, alpha, beta, gamma, k_cap)
    cost_m = estimate_group_cost(fg_merged, graph, alpha, beta, gamma, k_cap)
    return (cost_a + cost_b) - cost_m
