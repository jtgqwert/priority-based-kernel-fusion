# experiments/sanity_infer_shapes.py
import torch

from compiler.fx_to_ir import trace_model_to_fx, fx_to_ir
from compiler.infer_shapes import infer_shapes
from models.base_model import ToyMLP, get_example_inputs


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = ToyMLP().to(device)
    gm = trace_model_to_fx(model=model)
    g = fx_to_ir(gm)

    x, = get_example_inputs(device=device)
    infer_shapes(g, {"x": x})
    print("=== Custom IR with Shapes ===")
    print(g)


if __name__ == "__main__":
    main()
