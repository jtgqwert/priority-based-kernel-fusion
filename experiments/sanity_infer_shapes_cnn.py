# experiments/sanity_infer_shapes.py
import torch

from compiler.fx_to_ir import trace_model_to_fx, fx_to_ir
from compiler.infer_shapes import infer_shapes
from models.cnn_mnist import MNISTFusedCNN


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = MNISTFusedCNN().to(device)
    gm = trace_model_to_fx(model=model)
    g = fx_to_ir(gm)

    x = torch.randn(512, 1, 28, 28, device=device, dtype=torch.float32)
    infer_shapes(g, {"x": x})
    print("=== Custom IR with Shapes ===")
    print(g)


if __name__ == "__main__":
    main()
