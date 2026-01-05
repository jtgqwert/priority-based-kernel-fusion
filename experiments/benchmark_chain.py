# experiments/benchmark_chain.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.fx as fx

from .utils import time_fn

from compiler.fx_to_ir import fx_to_ir
from compiler.infer_shapes import infer_shapes
from compiler.fusion import greedy_fusion_pass, priority_based_fusion_pass
from compiler.codegen import run_fusion_group

from models.long_chain import LongChainMLP


def build_ir_and_fusions(model: nn.Module, x: torch.Tensor):
    # FX trace this model
    gm = fx.symbolic_trace(model)
    g = fx_to_ir(gm)

    # Infer shapes
    infer_shapes(g, {"x": x})

    # Greedy and priority fusion groups
    _, greedy_groups = greedy_fusion_pass(g)
    _, prio_groups = priority_based_fusion_pass(g)

    print("Greedy groups:")
    for fg in greedy_groups:
        print("  ", fg)
    print("Priority groups:")
    for fg in prio_groups:
        print("  ", fg)

    assert len(greedy_groups) == 1, "expected one greedy group"
    assert len(prio_groups) == 1, "expected one priority group"

    return g, greedy_groups[0], prio_groups[0]


def make_baseline_fn(model: nn.Module, x: torch.Tensor):
    def fn():
        with torch.no_grad():
            _ = model(x)
    return fn


def make_fused_fn(model: LongChainMLP, x: torch.Tensor, g, fg):
    # figure out IR name of the linear node feeding the fusion group
    first_node_name = fg.nodes[0]
    first_node = g.nodes[first_node_name]
    assert len(first_node.inputs) == 1
    lin_name = first_node.inputs[0]
    assert g.nodes[lin_name].op == "linear"

    def fn():
        with torch.no_grad():
            lin_out = model.linear(x)
            env = {lin_name: lin_out}
            _ = run_fusion_group(fg, g, env)
    return fn


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    batch = 64
    dim = 1024
    num_layers = 10

    model = LongChainMLP(dim=dim, num_layers=num_layers).to(device)
    x = torch.randn(batch, dim, device=device, dtype=torch.float32)

    g, greedy_fg, prio_fg = build_ir_and_fusions(model, x)

    # Correctness check
    with torch.no_grad():
        y_ref = model(x)

        lin_out = model.linear(x)
        env_g = {g.nodes[greedy_fg.nodes[0]].inputs[0]: lin_out}
        y_greedy = run_fusion_group(greedy_fg, g, env_g)

        lin_out2 = model.linear(x)
        env_p = {g.nodes[prio_fg.nodes[0]].inputs[0]: lin_out2}
        y_prio = run_fusion_group(prio_fg, g, env_p)

    max_diff_greedy = (y_ref - y_greedy).abs().max().item()
    max_diff_prio = (y_ref - y_prio).abs().max().item()
    print("max diff (greedy):", max_diff_greedy)
    print("max diff (priority):", max_diff_prio)

    baseline_fn = make_baseline_fn(model, x)
    greedy_fn = make_fused_fn(model, x, g, greedy_fg)
    prio_fn = make_fused_fn(model, x, g, prio_fg)

    t_base = time_fn(baseline_fn)
    t_greedy = time_fn(greedy_fn)
    t_prio = time_fn(prio_fn)

    print("\n=== Timing (ms/iter) ===")
    print(f"Baseline (no fusion): {t_base:.3f} ms")
    print(f"Greedy fused tail:    {t_greedy:.3f} ms")
    print(f"Priority fused tail:  {t_prio:.3f} ms")


if __name__ == "__main__":
    main()
