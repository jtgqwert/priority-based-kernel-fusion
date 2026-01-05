# compiler/ir.py
from __future__ import annotations
import torch

from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Any, Callable

TensorShape = Tuple[int, ...]
Operation = Callable[..., torch.Tensor]

@dataclass
class Node:
    name: str
    op: str                 # "input", "linear", "add", "mul", "relu", etc.
    inputs: List[str]       # names of producer nodes
    users: List[str] = field(default_factory=list)
    shape: Optional[TensorShape] = None
    attrs: Dict[str, Any] = field(default_factory=dict)  # weights, bias, scalars, etc.
    impl: Optional[Operation] = field(default=None, repr=False)  # runtime callable

    def __repr__(self) -> str:
        return (
            f"Node(name={self.name!r}, op={self.op!r}, "
            f"inputs={self.inputs}, users={self.users}, shape={self.shape})"
        )


@dataclass
class Graph:
    nodes: Dict[str, Node]
    inputs: List[str]
    outputs: List[str]

    def __repr__(self) -> str:
        lines = ["Graph:"]
        lines.append(f"  inputs: {self.inputs}")
        lines.append(f"  outputs: {self.outputs}")
        for n in self.nodes.values():
            lines.append("  " + repr(n))
        return "\n".join(lines)


@dataclass
class FusionGroup:
    name: str
    nodes: List[str]           # node names in topological order
    inputs: List[str]          # external inputs (node names)
    output: str                # final output node name
    shape: TensorShape | None  # we can refine this later