import torch
from models.weird_mlp import VeryLongElementwiseMLP
from experiments.runner import run_model_with_fusions, make_fused_evaluator
from experiments.utils import time_fn


def benchmark_one(config):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    BATCH = 2048

    print("\n=== Config:", config, "===")
    model = VeryLongElementwiseMLP().to(device)
    x = torch.randn(BATCH, 1024, device=device, dtype=torch.float32)

    # Baseline
    def baseline_fn():
        with torch.no_grad():
            _ = model(x)

    t_base = time_fn(baseline_fn)

    # Greedy
    res_greedy = run_model_with_fusions(model, x, fusion_mode="greedy")
    greedy_eval = make_fused_evaluator(res_greedy.graph, res_greedy.fusion_groups)

    def greedy_fn():
        with torch.no_grad():
            _ = greedy_eval(x)

    t_greedy = time_fn(greedy_fn)

    # Priority
    res_prio = run_model_with_fusions(
        model,
        x,
        fusion_mode="priority",
        fusion_kwargs=config,
    )
    prio_eval = make_fused_evaluator(res_prio.graph, res_prio.fusion_groups)

    def prio_fn():
        with torch.no_grad():
            _ = prio_eval(x)

    t_prio = time_fn(prio_fn)

    print("Greedy groups:")
    for fg in res_greedy.fusion_groups:
        print("  ", fg.name, "size:", len(fg.nodes))

    print("Priority groups:")
    for fg in res_prio.fusion_groups:
        print("  ", fg.name, "size:", len(fg.nodes))

    print("\n=== Timing (ms/iter) ===")
    print(f"Baseline: {t_base:.3f} ms")
    print(f"Greedy:   {t_greedy:.3f} ms")
    print(f"Priority: {t_prio:.3f} ms")


if __name__ == "__main__":
    configs = [
        # {"alpha": 1.0, "beta": 10.0, "gamma": 0.005, "k_cap": 16},
        # {"alpha": 1.0, "beta": 10.0, "gamma": 0.02, "k_cap": 16},
        {"alpha": 1.0, "beta": 10.0, "gamma": 0.05, "k_cap": 12},
    ]
    for cfg in configs:
        benchmark_one(cfg)

