# experiments/benchmark_concise.py
import torch
import torch.nn as nn

from .runner import run_model_with_fusions, make_fused_evaluator
from experiments.utils import time_fn
from models.cnn_mnist import MNISTFusedCNN
from models.calibrated_mlp import DeepCalibratedMLP
from models.long_test_models import LONG_FUSION_TEST_MODELS

BATCH = 512
DEFAULT_FEATURE_DIM = 16


def run_greedy(model, x):
    res_greedy = run_model_with_fusions(model, x, fusion_mode="greedy")
    print("=== Greedy ===")
    print("max diff:", res_greedy.max_diff)
    for fg in res_greedy.fusion_groups:
        print(
            "  ",
            fg.name,
            "size:",
            len(fg.nodes),
            "inputs:",
            fg.inputs,
            "output:",
            fg.output,
        )
    # Build fused evaluator for timing
    return make_fused_evaluator(res_greedy.graph, res_greedy.fusion_groups)


def run_priority(model, x):
    res_prio = run_model_with_fusions(
        model,
        x,
        fusion_mode="priority",
        fusion_kwargs={"alpha": 1.0, "beta": 10.0, "gamma": 0.0, "k_cap": None},
    )
    print("\n=== Priority ===")
    print("max diff:", res_prio.max_diff)
    for fg in res_prio.fusion_groups:
        print(
            "  ",
            fg.name,
            "size:",
            len(fg.nodes),
            "inputs:",
            fg.inputs,
            "output:",
            fg.output,
        )
    return make_fused_evaluator(res_prio.graph, res_prio.fusion_groups)


def check_timing(model, greedy_eval, prio_eval, x):
    # 1) Baseline = full PyTorch model(x)
    def baseline_fn():
        with torch.no_grad():
            _ = model(x)

    # 2) Greedy fused execution = IR + greedy groups
    def greedy_fn():
        with torch.no_grad():
            _ = greedy_eval(x)

    # 3) Priority fused execution = IR + priority groups
    def prio_fn():
        with torch.no_grad():
            _ = prio_eval(x)

    t_base = time_fn(baseline_fn)
    t_greedy = time_fn(greedy_fn)
    t_prio = time_fn(prio_fn)
    print("\n=== Timing (ms/iter) ===")
    print(f"Baseline (no fusion): {t_base:.3f} ms")
    print(f"Greedy fused:         {t_greedy:.3f} ms")
    print(f"Priority fused:       {t_prio:.3f} ms")


def infer_feature_dim_from_model(model: nn.Module) -> int:
    """
    Infer the feature dimension D for [BATCH, D] inputs.

    Priority:
      1) model.feature_dim
      2) model.input_dim
      3) in_features of the first nn.Linear found
      4) DEFAULT_FEATURE_DIM
    """
    if hasattr(model, "feature_dim"):
        return int(getattr(model, "feature_dim"))
    if hasattr(model, "input_dim"):
        return int(getattr(model, "input_dim"))

    for m in model.modules():
        if isinstance(m, nn.Linear):
            return int(m.in_features)

    return DEFAULT_FEATURE_DIM


def make_example_input(model, device):
    """
    Generic input constructor for concise test models.
    We assume a single input tensor of shape [BATCH, D].
    """
    feature_dim = infer_feature_dim_from_model(model)
    x = torch.randn(BATCH, feature_dim, device=device, dtype=torch.float32)
    return x


def run_model(ModelCls, device):
    model = ModelCls().to(device)
    model.eval()

    x = make_example_input(model, device)

    print(f"\n==============================")
    print(f"Running Model: {ModelCls.__name__}")
    print(f"Input shape: {tuple(x.shape)}")
    print(f"==============================")

    # ----- Greedy fusion -----
    greedy_eval = run_greedy(model, x)
    # ----- Priority fusion -----
    prio_eval = run_priority(model, x)
    # ----- Timing -----
    check_timing(model, greedy_eval, prio_eval, x)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    # Run model
    run_model(MNISTFusedCNN, device)
    #run_model(DeepCalibratedMLP)
    #run_model(LONG_FUSION_TEST_MODELS[3])

if __name__ == "__main__":
    main()


