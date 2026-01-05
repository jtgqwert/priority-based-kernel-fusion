# experiments/benchmark_cnn.py
import torch
import torch.nn as nn
import torch.nn.functional as F

from .runner import run_model_with_fusions, make_fused_evaluator
from experiments.utils import time_fn
from models.calibrated_mlp import DeepCalibratedMLP
from compiler.codegen import clear_fusion_cache


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    BATCH = 64

    model = DeepCalibratedMLP().to(device)
    x = torch.randn(BATCH, 128, device=device, dtype=torch.float32)

    # ----- Greedy fusion: build graph + groups + correctness -----
    res_greedy = run_model_with_fusions(model, x, fusion_mode="greedy")
    print("=== Greedy ===")
    print("max diff:", res_greedy.max_diff)
    for fg in res_greedy.fusion_groups:
        print("  ", fg.name, "size:", len(fg.nodes), "inputs:", fg.inputs, "output:", fg.output)

    # Build fused evaluator for timing
    greedy_eval = make_fused_evaluator(res_greedy.graph, res_greedy.fusion_groups)

    # ----- Priority fusion (you can use simple or penalized cost model) -----
    res_prio = run_model_with_fusions(
        model,
        x,
        fusion_mode="priority",
        fusion_kwargs={
            "alpha": 1.0,
            "beta": 10.0,
            "gamma": 1e-4,   # nonzero penalty
            "k_cap": 6,      # cap ~ one layer worth of ops
        },
    )
    print("\n=== Priority ===")
    print("max diff:", res_prio.max_diff)
    for fg in res_prio.fusion_groups:
        print("  ", fg.name, "size:", len(fg.nodes), "inputs:", fg.inputs, "output:", fg.output)

    prio_eval = make_fused_evaluator(res_prio.graph, res_prio.fusion_groups)

    # ----- Timing -----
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


if __name__ == "__main__":
    main()
