# compiler/fx_to_ir.py
from __future__ import annotations

import operator
import torch
import torch.fx as fx
import torch.nn.functional as F

from typing import Dict, Callable, cast

from .ir import Graph, Node, Operation


def trace_model_to_fx(model) -> fx.GraphModule:
    gm = fx.symbolic_trace(model)
    print("=== FX Graph ===")
    print(gm.graph)
    return gm


def fx_to_ir(gm: fx.GraphModule) -> Graph:
    nodes: Dict[str, Node] = {}
    inputs: list[str] = []
    outputs: list[str] = []

    # Map module names to instances so we can inspect Linear weights
    modules = dict(gm.named_modules())

    for fx_node in gm.graph.nodes:
        if fx_node.op == "placeholder":
            n = Node(
                name=str(fx_node.name),
                op="input",
                inputs=[],
                shape=None,  # fill later using infer_shapes
            )
            nodes[n.name] = n
            inputs.append(n.name)

        elif fx_node.op == "call_module":
            target_mod = modules[fx_node.target] # type: ignore

            # Assuming single tensor input
            in_names = [a.name for a in fx_node.args if isinstance(a, fx.Node)]

            if isinstance(target_mod, torch.nn.Linear):
                n = Node(
                    name=str(fx_node.name),
                    op="linear",
                    inputs=in_names,
                    shape=None,
                    attrs={
                        "weight": target_mod.weight,
                        "bias": target_mod.bias,
                    },
                    impl=target_mod,
                )
                nodes[n.name] = n

            elif isinstance(target_mod, torch.nn.Conv2d):
                n = Node(
                    name=str(fx_node.name),
                    op="conv2d",
                    inputs=in_names,
                    shape=None,
                    attrs={
                        "weight": target_mod.weight,
                        "bias": target_mod.bias,
                        "stride": target_mod.stride,
                        "padding": target_mod.padding,
                        "dilation": target_mod.dilation,
                        "groups": target_mod.groups,
                    },
                    impl=target_mod,
                )
                nodes[n.name] = n

            elif isinstance(target_mod, torch.nn.MaxPool2d):
                n = Node(
                    name=str(fx_node.name),
                    op="maxpool2d",
                    inputs=in_names,
                    shape=None,
                    attrs={
                        "kernel_size": target_mod.kernel_size,
                        "stride": target_mod.stride,
                        "padding": target_mod.padding,
                        "dilation": target_mod.dilation,
                        "ceil_mode": target_mod.ceil_mode,
                        "return_indices": target_mod.return_indices,
                    },
                    impl=target_mod,
                )
                nodes[n.name] = n

            elif isinstance(target_mod, torch.nn.AdaptiveAvgPool2d):
                n = Node(
                    name=str(fx_node.name),
                    op="adaptive_avg_pool2d",
                    inputs=in_names,
                    shape=None,
                    attrs={
                        "output_size": target_mod.output_size,
                    },
                    impl=target_mod,
                )
                nodes[n.name] = n

            else:
                # Stub: we can extend this if we add more module types
                raise NotImplementedError(f"Unhandled module type: {type(target_mod)}")

        elif fx_node.op == "call_function":
            target = fx_node.target

            # Canonicalize to torch.* so IR never sees operator.add/mul
            if target in (operator.add,):
                target = torch.add
            elif target in (operator.mul,):
                target = torch.mul

            # Separate tensor inputs and scalar literal (e.g., 2, 1)
            in_names = []
            non_node_args: list[object] = []
            for a in fx_node.args:
                if isinstance(a, fx.Node):
                    in_names.append(a.name)
                else:
                    non_node_args.append(a)

            scalar = non_node_args[0] if non_node_args else None

            if target in (F.relu, torch.relu):
                op = "relu"
                attrs = {}
                impl = torch.relu # type: ignore

            elif target in (torch.add, operator.add):
                op = "add"
                attrs = {}
                if scalar is not None:
                    attrs["scalar"] = float(scalar) # type: ignore
                    def impl(x, t=target, s=float(scalar)): # type: ignore
                        return t(x, s) # type: ignore
                else:
                    def impl(x, y, t=target): # type: ignore
                        return t(x, y) # type: ignore

            elif target in (torch.mul, operator.mul):
                op = "mul"
                attrs = {}
                if scalar is not None:
                    attrs["scalar"] = float(scalar) # type: ignore
                    def impl(x, t=target, s=float(scalar)): # type: ignore
                        return t(x, s) # type: ignore
                else:
                    def impl(x, y, t=target): # type: ignore
                        return t(x, y) # type: ignore

            elif target is torch.flatten or target is torch.Tensor.flatten:
                op = "flatten"
                attrs = {}

                # Default flatten(x, 0, -1); in MNIST we use flatten(x, 1)
                start_dim = 0
                end_dim = -1

                if len(non_node_args) >= 1:
                    start_dim = int(non_node_args[0]) # type: ignore
                if len(non_node_args) >= 2:
                    end_dim = int(non_node_args[1]) # type: ignore

                def impl(x, s=start_dim, e=end_dim):
                    return torch.flatten(x, s, e)

            elif target in (torch.sigmoid, F.sigmoid):
                op = "sigmoid"
                attrs = {}

                def impl(x, t=torch.sigmoid):
                    return t(x)

            elif target in (torch.tanh, F.tanh):
                op = "tanh"
                attrs = {}

                def impl(x, t=torch.tanh):
                    return t(x)

            elif target is operator.getitem:
                if len(in_names) != 1 or len(non_node_args) != 1:
                    raise NotImplementedError("getitem pattern not supported")

                idx = non_node_args[0]

                op = "getitem"
                attrs = {"index": idx}

                def impl(x, idx=idx):
                    return x[idx]

            else:
                raise NotImplementedError(f"Unhandled call_function target: {target}")

            n = Node(
                name=str(fx_node.name),
                op=op,
                inputs=in_names,
                shape=None,
                attrs=attrs,
                impl=impl,
            )
            nodes[n.name] = n

        elif fx_node.op == "call_method":
            if fx_node.target == "view":
                # First arg is the tensor node, remaining are size specs
                in_names: list[str] = []
                dim_args: list[int] = []

                for a in fx_node.args:
                    if isinstance(a, fx.Node):
                        in_names.append(a.name)
                    else:
                        # a can be an int, SymInt, or a tuple/list of ints
                        if isinstance(a, (tuple, list)):
                            for d in a:
                                dim_args.append(int(d)) # type: ignore
                        else:
                            dim_args.append(int(a)) # type: ignore

                # Final shape tuple for view
                shape = tuple(dim_args)

                def view_impl(x: torch.Tensor, shape=shape) -> torch.Tensor:
                    return x.view(*shape)

                n = Node(
                    name=str(fx_node.name),
                    op="view",          # treated as non-fusible barrier
                    inputs=in_names,
                    shape=None,
                    attrs={"shape": shape},
                    impl=view_impl,
                )
                nodes[n.name] = n
            else:
                raise NotImplementedError(f"call_method not yet handled: {fx_node.target}")

        elif fx_node.op == "output":
            out_arg = fx_node.args[0]
            if isinstance(out_arg, fx.Node):
                outputs.append(str(out_arg.name))
            else:
                raise NotImplementedError("Non-node output not supported")

        elif fx_node.op == "get_attr":
            # Resolve something like "linear.weight" from the GraphModule
            obj: object = gm
            for atom in str(fx_node.target).split("."):
                obj = getattr(obj, atom)

            # obj is typically an nn.Parameter or Tensor
            if isinstance(obj, torch.nn.Parameter):
                value = obj.data  # Tensor
            else:
                value = obj

            # Tell the type checker this is a Tensor
            tensor_value = cast(torch.Tensor, value)

            def const_impl(*_args: torch.Tensor, v: torch.Tensor = tensor_value) -> torch.Tensor:
                # Ignore any args; this node is a constant
                return v

            n = Node(
                name=str(fx_node.name),
                op="const",            # or "get_attr" if you prefer
                inputs=[],             # no inputs, it's a leaf
                shape=None,
                attrs={"value": tensor_value},
                impl=const_impl,
            )
            nodes[n.name] = n

        else:
            raise NotImplementedError(f"Unhandled FX op kind: {fx_node.op}")

    # Fill users lists
    for node in nodes.values():
        for inp in node.inputs:
            if inp in nodes:
                nodes[inp].users.append(node.name)

    return Graph(nodes=nodes, inputs=inputs, outputs=outputs)
