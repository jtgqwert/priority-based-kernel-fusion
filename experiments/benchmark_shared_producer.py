# experiments/benchmark_shared_producer.py

import torch
import torch.nn as nn
import torch.nn.functional as F

from .runner import run_model_with_fusions, make_fused_evaluator
from experiments.utils import time_fn
from models.shared_producer import SharedProducerDeepChain
from compiler.codegen import clear_fusion_cache


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    BATCH = 512
    D_MODEL = 1024
    DEPTH = 12  # make the chain long enough to stress fusion

    # Instantiate model + input
    model = SharedProducerDeepChain(
        d_model=D_MODEL,
        depth=DEPTH,
        scale=1.1,
        bias=0.5,
    ).to(device)

    x = torch.randn(BATCH, D_MODEL, device=device, dtype=torch.float32)

    # Clear any cached fused kernels (if your codegen uses a cache)
    clear_fusion_cache()

    # ----------------------------------------------------------------------
    # 1) Run GREEDY fusion: build IR, fusion groups, correctness & groups
    # ----------------------------------------------------------------------
    res_greedy = run_model_with_fusions(model, x, fusion_mode="greedy")
    print("=== Greedy ===")
    print("max diff:", res_greedy.max_diff)
    for fg in res_greedy.fusion_groups:
        # This assert is also in compiler.codegen, but we print it for clarity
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

    # ----------------------------------------------------------------------
    # 2) Run PRIORITY / COST-MODEL fusion
    #    - alpha, beta, gamma, k_cap let you modulate:
    #        * launch overhead vs compute cost
    #        * penalty for large groups
    #        * maximum allowed group size
    # ----------------------------------------------------------------------
    res_prio = run_model_with_fusions(
        model,
        x,
        fusion_mode="priority",
        fusion_kwargs={
            # You can play with these to get different groupings than greedy.
            # e.g., higher beta or a small k_cap can encourage smaller groups.
            "alpha": 1.0,
            "beta": 10.0,
            "gamma": 0.0,
            "k_cap": None,
        },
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

    prio_eval = make_fused_evaluator(res_prio.graph, res_prio.fusion_groups)

    # ----------------------------------------------------------------------
    # 3) Timing: baseline vs greedy vs priority
    # ----------------------------------------------------------------------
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


if __name__ == "__main__":
    main()
