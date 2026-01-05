# experiments/benchmark_long_mlp.py
import torch

from models.weird_mlp import LongWeirdElementwiseMLP
from experiments.runner import run_model_with_fusions, make_fused_evaluator
from experiments.utils import time_fn


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    BATCH = 512
    model = LongWeirdElementwiseMLP().to(device)
    x = torch.randn(BATCH, 1024, device=device, dtype=torch.float32)

    # Greedy
    res_greedy = run_model_with_fusions(model, x, fusion_mode="greedy")
    greedy_eval = make_fused_evaluator(res_greedy.graph, res_greedy.fusion_groups)

    print("=== Greedy groups ===")
    for fg in res_greedy.fusion_groups:
        print("  ", fg.name, "size:", len(fg.nodes), "inputs:", fg.inputs)

    # Priority (penalized)
    res_prio = run_model_with_fusions(
        model,
        x,
        fusion_mode="priority",
        fusion_kwargs={"alpha": 1.0, "beta": 10.0, "gamma": 0.02, "k_cap": 8},
    )
    prio_eval = make_fused_evaluator(res_prio.graph, res_prio.fusion_groups)

    print("\n=== Priority groups ===")
    for fg in res_prio.fusion_groups:
        print("  ", fg.name, "size:", len(fg.nodes), "inputs:", fg.inputs)

    # Timing
    def baseline_fn():
        with torch.no_grad():
            _ = model(x)

    def greedy_fn():
        with torch.no_grad():
            _ = greedy_eval(x)

    def prio_fn():
        with torch.no_grad():
            _ = prio_eval(x)

    t_base = time_fn(baseline_fn)
    t_greedy = time_fn(greedy_fn)
    t_prio = time_fn(prio_fn)

    print("\n=== Timing (ms/iter) ===")
    print(f"Baseline: {t_base:.3f} ms")
    print(f"Greedy:   {t_greedy:.3f} ms")
    print(f"Priority: {t_prio:.3f} ms")


if __name__ == "__main__":
    main()


