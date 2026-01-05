# compiler/runner.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple, Optional

import torch
import torch.nn as nn
import torch.fx as fx

from compiler.fx_to_ir import fx_to_ir
from compiler.infer_shapes import infer_shapes
from compiler.ir import Graph, Node
from compiler.fusion import (
    FusionGroup,
    greedy_fusion_pass,
    priority_based_fusion_pass,
    _topo_order,
)
from compiler.codegen import run_fusion_group


@dataclass
class FusionResult:
    graph: Graph
    fusion_groups: List[FusionGroup]
    y_ref: torch.Tensor
    y_fused: torch.Tensor
    max_diff: float


def _eval_graph_with_fusions(
    graph: Graph,
    fusion_groups: List[FusionGroup],
    env: Dict[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    """
    Interpret the IR graph, mixing:
      - fused execution for elementwise FusionGroups
      - Python execution for linear / unfused elementwise ops

    Assumptions:
      - single input node "x" and single tensor output (graph.outputs[0])
      - elementwise ops: relu, add (scalar), mul (scalar)
      - fusion groups are single-input chains (current project setting)
    """
    # Map node -> which fusion group (if any), and map group outputs -> group
    node_in_group: Dict[str, FusionGroup] = {}
    output_to_group: Dict[str, FusionGroup] = {}

    for fg in fusion_groups:
        for n_name in fg.nodes:
            node_in_group[n_name] = fg
        output_to_group[fg.output] = fg

    group_outputs = set(output_to_group.keys())

    # Evaluate nodes in topological order
    for name in _topo_order(graph):
        if name not in graph.nodes:
            continue
        node = graph.nodes[name]

        # Inputs: assume env already seeded (e.g. {"x": x})
        if node.op == "input":
            continue

        # Skip internal fusion nodes; we will evaluate them when we reach
        # the FusionGroup's output node.
        if name in node_in_group and name not in group_outputs:
            continue

        # If this node is the output of a fusion group, run the fused kernel.
        if name in group_outputs:
            fg = output_to_group[name]
            # Current project: single-input fusion groups
            assert len(fg.inputs) == 1, "multi-input fusion not supported yet"
            inp_name = fg.inputs[0]
            assert inp_name in env, f"missing env for fusion input {inp_name}"
            env[name] = run_fusion_group(fg, graph, env)

        # Otherwise, interpret this node directly using its impl.
        # (Covers linear + any unfused elementwise or other ops.)
        else:
            assert (
                node.impl is not None
            ), f"IR interpreter: missing impl for node {node.name} (op={node.op})"

            # Gather tensor inputs from env in the order recorded in node.inputs
            args = [env[inp_name] for inp_name in node.inputs]
            env[name] = node.impl(*args)

    return env


def run_model_with_fusions(
    model: nn.Module,
    x: torch.Tensor,
    *,
    fusion_mode: str = "greedy",
    fusion_kwargs: Optional[Dict] = None,
) -> FusionResult:
    """
    General helper:

      1) FX-trace the given PyTorch model
      2) Lower to custom IR
      3) Infer shapes
      4) Run chosen fusion pass (greedy or priority)
      5) Interpret IR with fusion groups and compare against model(x)

    fusion_mode:
      - "greedy"   -> greedy_fusion_pass
      - "priority" -> priority_based_fusion_pass(**fusion_kwargs)

    fusion_kwargs:
      - Passed through to priority_based_fusion_pass, e.g.
        { "alpha": 1.0, "beta": 10.0, "gamma": 1e-4, "k_cap": 6 }

    Returns:
      FusionResult with graph, groups, y_ref, y_fused, max_diff.
    """
    # Set model to eval mode
    model.eval()

    # 1) FX trace this specific model
    gm = fx.symbolic_trace(model)

    # 2) FX -> IR
    g = fx_to_ir(gm)

    # 3) Shape inference (seed env with input "x")
    infer_shapes(g, {"x": x})

    # 4) Fusion pass
    if fusion_mode == "greedy":
        g2, groups = greedy_fusion_pass(g)
    elif fusion_mode == "priority":
        if fusion_kwargs is None:
            fusion_kwargs = {}
        g2, groups = priority_based_fusion_pass(g, **fusion_kwargs)
    else:
        raise ValueError(f"Unknown fusion_mode: {fusion_mode}")

    # 5) Baseline: run the original PyTorch model
    with torch.no_grad():
        y_ref = model(x)

    # 6) Fused execution: interpret IR with fusion groups
    env = {"x": x}
    env = _eval_graph_with_fusions(g2, groups, env)

    assert len(g2.outputs) == 1, "run_model_with_fusions assumes single output"
    out_name = g2.outputs[0]
    y_fused = env[out_name]

    max_diff = (y_ref - y_fused).abs().max().item()

    return FusionResult(
        graph=g2,
        fusion_groups=groups,
        y_ref=y_ref,
        y_fused=y_fused,
        max_diff=max_diff,
    )


def make_fused_evaluator(
    graph: Graph,
    fusion_groups: List[FusionGroup],
) -> Callable[[torch.Tensor], torch.Tensor]:
    """
    Return a function f(x) that:
      - assumes x is the model input ("x" in the IR)
      - runs the IR with the given fusion groups
      - returns the final tensor output

    This is ideal for benchmarking: you build the graph + fusions once,
    then call this function in a tight loop inside time_fn.
    """
    def eval_fn(x: torch.Tensor) -> torch.Tensor:
        env = {"x": x}
        env = _eval_graph_with_fusions(graph, fusion_groups, env)
        assert len(graph.outputs) == 1, "make_fused_evaluator assumes single output"
        out_name = graph.outputs[0]
        return env[out_name]

    return eval_fn
