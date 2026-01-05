# compiler/infer_shapes.py
from __future__ import annotations

import torch
from typing import Dict

from .ir import Graph, Node
from .fusion import _topo_order


def infer_shapes(graph: Graph, input_tensors: Dict[str, torch.Tensor]) -> None:
    """
    Run a single forward pass over the IR using real tensors to populate
    node.shape for all nodes. Mutates graph in-place.

    Assumes:
      - input_tensors maps graph.inputs[...] names -> torch.Tensor
      - Every non-input node has node.impl set to a callable that takes
        exactly len(node.inputs) tensors and returns a tensor.
    """
    env: Dict[str, torch.Tensor] = {}

    # Seed inputs
    for name in graph.inputs:
        assert name in input_tensors, f"missing tensor for input {name}"
        env[name] = input_tensors[name]
        graph.nodes[name].shape = tuple(env[name].shape)

    # Propagate shapes in topological order
    for name in _topo_order(graph):
        if name not in graph.nodes:
            continue
        node = graph.nodes[name]

        if node.op == "input":
            continue

        assert node.impl is not None, f"Shape infer: missing impl for node {name} (op={node.op})"

        # Gather tensor inputs
        args = [env[inp_name] for inp_name in node.inputs]

        with torch.no_grad():
            y = node.impl(*args)

        env[name] = y
        graph.nodes[name].shape = tuple(y.shape)
