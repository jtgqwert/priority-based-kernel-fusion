# experiments/sanity_fusion.py
import torch

from compiler.fx_to_ir import trace_model_to_fx, fx_to_ir
from compiler.fusion import greedy_fusion_pass
from models.base_model import ToyMLP


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = ToyMLP().to(device)
    gm = trace_model_to_fx(model)
    g = fx_to_ir(gm)

    print("=== Custom IR ===")
    print(g)

    g2, groups = greedy_fusion_pass(g)

    print("\n=== Fusion Groups (Greedy) ===")
    for fg in groups:
        print(fg)


if __name__ == "__main__":
    main()
