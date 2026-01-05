# experiments/benchmark_mlp_elementwise.py
import torch
from models.deep_mlp import DeepElementwiseMLP
from .runner import run_model_with_fusions, make_fused_evaluator
from experiments.utils import time_fn


def run_once(alpha, beta, gamma, k_cap):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n=== alpha={alpha}, beta={beta}, gamma={gamma}, k_cap={k_cap} ===")
    BATCH = 512

    model = DeepElementwiseMLP(
        input_dim=1024,
        hidden_dim=4096,
        depth=12,        # long chain; tweak to taste
        num_classes=10,
    ).to(device)

    x = torch.randn(BATCH, 1024, device=device, dtype=torch.float32)

    # ----- Greedy fusion -----
    res_greedy = run_model_with_fusions(model, x, fusion_mode="greedy")
    greedy_eval = make_fused_evaluator(res_greedy.graph, res_greedy.fusion_groups)

    # ----- Priority fusion -----
    res_prio = run_model_with_fusions(
        model,
        x,
        fusion_mode="priority",
        fusion_kwargs={
            "alpha": alpha,
            "beta": beta,
            "gamma": gamma,
            "k_cap": k_cap,
        },
    )
    prio_eval = make_fused_evaluator(res_prio.graph, res_prio.fusion_groups)

    print("Greedy groups:")
    for fg in res_greedy.fusion_groups:
        print("  ", fg.name, "size:", len(fg.nodes))

    print("Priority groups:")
    for fg in res_prio.fusion_groups:
        print("  ", fg.name, "size:", len(fg.nodes))

    # ----- Timing -----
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

    print("\nTiming (ms/iter):")
    print(f"  Baseline: {t_base:.3f} ms")
    print(f"  Greedy:   {t_greedy:.3f} ms")
    print(f"  Priority: {t_prio:.3f} ms")


if __name__ == "__main__":
    # Some example sweeps:

    # 1) No penalty: only beta matters (should fuse entire chain if beta > 0)
    run_once(alpha=1.0, beta=10.0, gamma=0.0, k_cap=None)

    # 2) With penalty: watch max group size clamp near k_cap
    run_once(alpha=1.0, beta=10.0, gamma=0.01, k_cap=8)
    # run_once(alpha=1.0, beta=10.0, gamma=0.05, k_cap=8)
    #
    # # 3) Big alpha: make large k more expensive even before penalty
    # run_once(alpha=5.0, beta=10.0, gamma=0.01, k_cap=8)
