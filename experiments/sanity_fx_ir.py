# experiments/sanity_fx_ir.py
import torch

from compiler.fx_to_ir import trace_model_to_fx, fx_to_ir
from models.base_model import ToyMLP


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = ToyMLP().to(device)
    gm = trace_model_to_fx(model=model)
    g = fx_to_ir(gm)
    print("=== Custom IR ===")
    print(g)


if __name__ == "__main__":
    main()
