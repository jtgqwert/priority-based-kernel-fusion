# experiments/debug.py
import torch
import torch.nn as nn
import torch.nn.functional as F

from compiler.codegen import clear_fusion_cache

from .runner import run_model_with_fusions, make_fused_evaluator
from .utils import time_fn

def main():
    pass

if __name__ == "__main__":
    main()
