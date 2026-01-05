# experiments/benchmark_multi_segment_chain.py

import torch

from .runner import run_model_with_fusions, make_fused_evaluator
from experiments.utils import time_fn
from models.two_chains import MultiSegmentChain
from compiler.codegen import clear_fusion_cache


def run_once(model, x, gamma, k_cap):
    """Helper to run greedy + priority for one (gamma, k_cap) setting."""

    clear_fusion_cache()

    # -----------------------
    # Greedy fusion
    # -----------------------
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

    greedy_eval = make_fused_evaluator(res_greedy.graph, res_greedy.fusion_groups)

    # -----------------------
    # Priority fusion
    # -----------------------
    res_prio = run_model_with_fusions(
        model,
        x,
        fusion_mode="priority",
        fusion_kwargs={
            "alpha": 1.0,
            "beta": 1.0,
            "gamma": gamma,
            "k_cap": k_cap,
        },
    )
    print("\n=== Priority (gamma={}, k_cap={}) ===".format(gamma, k_cap))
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

    prio_eval = make_fused_evaluator(res_prio.graph, res_prio.fusion_groups)

    # -----------------------
    # Timing
    # -----------------------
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
    print(f"Baseline (no fusion): {t_base:.3f} ms")
    print(f"Greedy fused:         {t_greedy:.3f} ms")
    print(f"Priority fused:       {t_prio:.3f} ms")
    print("-" * 60)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    BATCH = 512
    D_MODEL = 1024

    # Make later segments deeper so the cost model has something to chew on
    model = MultiSegmentChain(
        d_model=D_MODEL,
        depth1=4,
        depth2=8,
        depth3=12,
        scale1=1.05,
        bias1=0.1,
        scale2=1.10,
        bias2=0.2,
        scale3=1.15,
        bias3=0.3,
    ).to(device)

    x = torch.randn(BATCH, D_MODEL, device=device, dtype=torch.float32)

    # ------------------------------------------------------------------
    # You can now experiment with different gamma / k_cap settings.
    # A reasonable pattern for your results section:
    #   - (gamma=0.0, k_cap=None)   --> priority ~ greedy
    #   - (gamma>0,  k_cap=None)    --> priority may split long segments
    #   - (gamma>0,  k_cap small)   --> more conservative splits
    # ------------------------------------------------------------------
    settings = [
        (0.0, None),
        (0.2, None),
        (0.2, 8),
        (0.2, 4),
    ]

    for gamma, k_cap in settings:
        print("\n\n########## gamma = {}, k_cap = {} ##########".format(gamma, k_cap))
        run_once(model, x, gamma=gamma, k_cap=k_cap)


if __name__ == "__main__":
    main()
