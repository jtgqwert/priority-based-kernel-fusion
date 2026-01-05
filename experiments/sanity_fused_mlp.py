# experiments/sanity_fused_mlp.py
import torch

from compiler.fx_to_ir import trace_model_to_fx, fx_to_ir
from compiler.fusion import greedy_fusion_pass
from compiler.codegen import run_fusion_group
from models.base_model import ToyMLP, get_example_inputs


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda":
        raise RuntimeError("CUDA required for this test")

    # Reference model
    model = ToyMLP().to(device)
    x, = get_example_inputs(device=device)
    with torch.no_grad():
        y_ref = model(x)

    # FX --> IR
    gm = trace_model_to_fx(model)
    g = fx_to_ir(gm)

    # Greedy fusion discovery
    g2, groups = greedy_fusion_pass(g)
    print("Fusion groups:")
    for fg in groups:
        print(fg)
    assert len(groups) == 1, "expecting exactly one fusion group in ToyMLP"
    fg = groups[0]

    # Run linear in PyTorch, then fused tail in our custom kernel
    with torch.no_grad():
        lin_out = model.linear(x)  # output of the linear node
        env = {"linear": lin_out}
        y_fused_tail = run_fusion_group(fg, g2, env)

    max_diff = (y_ref - y_fused_tail).abs().max().item()
    print("max diff:", max_diff)


if __name__ == "__main__":
    main()
