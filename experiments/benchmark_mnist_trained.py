# experiments/benchmark_mnist_trained.py
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm.auto import tqdm

from .runner import run_model_with_fusions, make_fused_evaluator
from .utils import time_fn
from models.cnn_mnist import MNISTFusedCNN
from compiler.codegen import clear_fusion_cache

USE_TQDM = False

def iter_epoch(loader, desc):
    if USE_TQDM:
        return tqdm(loader, desc=desc, unit="batch", leave=False)
    else:
        return loader


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    BATCH = 512
    EPOCHS = 3
    LR = 1e-3

    # ----- MNIST data -----
    transform = transforms.Compose(
        [
            transforms.ToTensor(),  # [0,1] float32, shape (1, 28, 28)
        ]
    )

    train_dataset = datasets.MNIST(
        root="data",
        train=True,
        download=True,
        transform=transform,
    )
    test_dataset = datasets.MNIST(
        root="data",
        train=False,
        download=True,
        transform=transform,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH,
        shuffle=True,
        num_workers=4,
        pin_memory=(device == "cuda"),
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH,
        shuffle=False,
        num_workers=4,
        pin_memory=(device == "cuda"),
    )

    # ----- Model + optimizer -----
    model = MNISTFusedCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    # ----- Training loop with tqdm -----
    print("\n=== Training MNISTFusedCNN on MNIST ===")
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        loader = iter_epoch(
            train_loader, desc=f"Epoch {epoch + 1}/{EPOCHS}"
        )

        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad()
            outputs = model(images)
            loss = F.cross_entropy(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            if USE_TQDM:
                loader.set_postfix( # type: ignore
                    loss=running_loss / total,
                    acc=correct / total,
                )

        print(
            f"Epoch {epoch + 1}/{EPOCHS}: "
            f"train_loss={running_loss / total:.4f}, "
            f"train_acc={correct / total:.4f}"
        )

    # ----- Quick test accuracy (optional sanity check) -----
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            outputs = model(images)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    print(f"\nTest accuracy: {correct / total:.4f}")

    # ----- Use a batch from the test set for benchmarking -----
    test_iter = iter(test_loader)
    test_images, test_labels = next(test_iter)
    x = test_images.to(device, non_blocking=True)
    print(f"\nBenchmarking on test batch of size {x.size(0)}")

    # Clear any previous compiled fusion cache before benchmarking
    clear_fusion_cache()

    # ----- Greedy fusion: build graph + groups + correctness -----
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

    # ----- Priority fusion (simple cost model) -----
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

    prio_eval = make_fused_evaluator(res_prio.graph, res_prio.fusion_groups)

    # ----- Timing (on the same test batch) -----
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
