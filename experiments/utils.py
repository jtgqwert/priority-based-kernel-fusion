# experiments/utils.py
import time
import torch

def time_fn(fn, iters: int = 50, warmup: int = 10) -> float:
    # Warmup
    for _ in range(warmup):
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    start = time.perf_counter()
    for _ in range(iters):
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    end = time.perf_counter()

    return (end - start) * 1000.0 / iters  # ms/iter

