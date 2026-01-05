# compiler/codegen.py
from __future__ import annotations

from typing import Dict, Any

import torch
from .ir import Graph, Node, FusionGroup
from torch.utils.cpp_extension import load_inline

# ---------------------------------------------------------------------------
# Generic FusionGroup --> CUDA codegen
# ---------------------------------------------------------------------------

_fusion_cache: Dict[str, Any] = {}


def clear_fusion_cache():
    _fusion_cache.clear()


def _fusion_key(fg: FusionGroup, graph: Graph) -> str:
    """
    Simple key: name + ops sequence + scalar attrs.
    Good enough for this project.
    """
    parts = [fg.name]
    for n_name in fg.nodes:
        n = graph.nodes[n_name]
        parts.append(n.op)
        if "scalar" in n.attrs:
            parts.append(f"scalar={n.attrs['scalar']}")
    return "|".join(parts)


def _generate_fusion_cuda_src(fg: FusionGroup, graph: Graph) -> str:
    """
    Generate a CUDA source file that:
      - defines fused_kernel(...) for the elementwise chain
      - defines at::Tensor fused_run(at::Tensor) wrapper
      - defines PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) with m.def("fused_run", ...)
    Assumes:
      - single input tensor (fg.inputs[0])
      - chain nodes are in fg.nodes, each with exactly one tensor input
      - ops in {relu, mul, add}
    """
    assert len(fg.inputs) == 1, "only single-input fusion groups supported for now"
    input_name = fg.inputs[0]
    out_node_name = fg.output

    # Map node name -> local C variable name
    var_map: Dict[str, str] = {}

    # Build just the per-node body as text, then inject into a raw f-string
    body_lines: list[str] = []

    for node_name in fg.nodes:
        node = graph.nodes[node_name]
        assert len(node.inputs) == 1, "fusion codegen currently assumes 1 input per node"
        inp = node.inputs[0]

        # Determine source variable
        if inp == input_name:
            src_var = "v_in0"
        else:
            src_var = var_map[inp]

        cur_var = f"v_{node_name}"
        var_map[node_name] = cur_var

        if node.op == "relu":
            body_lines.append(f"        float {cur_var} = fmaxf({src_var}, 0.0f);")
        elif node.op == "mul":
            scalar = float(node.attrs.get("scalar", 1.0))
            body_lines.append(f"        float {cur_var} = {src_var} * {scalar}f;")
        elif node.op == "add":
            scalar = float(node.attrs.get("scalar", 0.0))
            body_lines.append(f"        float {cur_var} = {src_var} + {scalar}f;")
        elif node.op == "sigmoid":
            # σ(x) = 1 / (1 + exp(-x))
            body_lines.append(
                f"        float {cur_var} = 1.0f / (1.0f + expf(-{src_var}));"
            )
        elif node.op == "tanh":
            body_lines.append(f"        float {cur_var} = tanhf({src_var});")
        else:
            raise RuntimeError(f"Unsupported op in fusion codegen: {node.op}")

    out_var = var_map[out_node_name]
    body = "\n".join(body_lines)

    # Use a raw f-string so we don't have to escape backslashes etc.
    src = rf"""
        #include <torch/extension.h>
        #include <ATen/cuda/CUDAContext.h>

        __global__ void fused_kernel(const float* __restrict__ in0,
                                     float* __restrict__ out,
                                     int n) {{
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n) {{
                float v_in0 = in0[i];
                {body}
                out[i] = {out_var};
            }}
        }}

        at::Tensor fused_run(at::Tensor x) {{
            TORCH_CHECK(x.is_cuda(), "input must be CUDA");
            TORCH_CHECK(x.dtype() == at::kFloat, "input must be float32");
            auto x_contig = x.contiguous();
            auto y = at::empty_like(x_contig);
            int n = x_contig.numel();
            int threads = 256;
            int blocks = (n + threads - 1) / threads;
            cudaStream_t stream = at::cuda::getCurrentCUDAStream();
            fused_kernel<<<blocks, threads, 0, stream>>>(
                x_contig.data_ptr<float>(),
                y.data_ptr<float>(),
                n);
            return y;
        }}

        PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {{
            m.def("fused_run", &fused_run, "Run fused elementwise chain");
        }}
    """
    return src



def compile_fusion_group(fg: FusionGroup, graph: Graph):
    """
    Build (or reuse from cache) a PyTorch extension module implementing this FusionGroup.
    """
    key = _fusion_key(fg, graph)
    if key in _fusion_cache:
        return _fusion_cache[key]

    module_name = f"fusion_mod_{abs(hash(key)) % (10**8)}"
    src = _generate_fusion_cuda_src(fg, graph)

    mod = load_inline(
        name=module_name,
        cpp_sources="",
        cuda_sources=src,
        verbose=False,
    )
    _fusion_cache[key] = mod
    return mod


def run_fusion_group(fg: FusionGroup, graph: Graph, env: Dict[str, torch.Tensor]) -> torch.Tensor:
    """
    env: mapping from node name -> torch.Tensor
    Expects fg.inputs[0] to be present in env, returns tensor for fg.output.
    """
    assert len(fg.inputs) == 1, "single-input fusions only for now"
    inp_name = fg.inputs[0]
    x = env[inp_name]
    mod = compile_fusion_group(fg, graph)
    y = mod.fused_run(x) # type: ignore
    return y
