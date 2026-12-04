"""Step 1: single-process training without torch.distributed + speed benchmark (Table 1, Table 2 row 1)."""
import argparse
import time

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from common import (GLOBAL_BATCH, LR_BASE, MEASURED_STEPS, N_EPOCHS, SEED, WARMUP_STEPS,
                    build_model, build_optimizer, get_bench_stats, get_stand_info,
                    get_test_metrics, iterate_batches_forever, load_train_test, save_result,
                    set_num_threads)


def build_loader(train: TensorDataset, batch: int) -> DataLoader:
    generator = torch.Generator().manual_seed(SEED)
    return DataLoader(train, batch_size=batch, shuffle=True, drop_last=True, generator=generator)


def run_training(train: TensorDataset, batch: int, lr: float, epochs: int) -> tuple[nn.Module, list[float]]:
    model = build_model()
    opt = build_optimizer(model, lr)
    loss_fn = nn.CrossEntropyLoss()
    loader = build_loader(train, batch)
    losses: list[float] = []
    for epoch in range(epochs):
        for x, y in loader:
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        print(f"epoch {epoch + 1}/{epochs}: steps={len(losses)} last loss={losses[-1]:.4f}")
    return model, losses


def get_step_times(train: TensorDataset, batch: int, lr: float) -> list[float]:
    model = build_model()
    opt = build_optimizer(model, lr)
    loss_fn = nn.CrossEntropyLoss()
    batches = iterate_batches_forever(build_loader(train, batch))
    step_times: list[float] = []
    for _ in range(WARMUP_STEPS + MEASURED_STEPS):
        x, y = next(batches)
        t0 = time.perf_counter()
        opt.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()
        step_times.append(time.perf_counter() - t0)
    return step_times


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=GLOBAL_BATCH)
    parser.add_argument("--lr", type=float, default=LR_BASE)
    parser.add_argument("--epochs", type=int, default=N_EPOCHS)
    parser.add_argument("--tag", default="step_1_single")
    args = parser.parse_args()

    n_th = set_num_threads()
    stand = get_stand_info()
    print("Stand (Table 1):")
    for key, value in stand.items():
        print(f"  {key}: {value}")

    train, test = load_train_test()
    print(f"train={len(train)} test={len(test)} n_th={n_th} B={args.batch} lr={args.lr}")

    model, losses = run_training(train, args.batch, args.lr, args.epochs)
    metrics = get_test_metrics(model, test)
    print(f"ACC={metrics['acc']:.4f} AUC={metrics['auc']:.4f} steps={len(losses)}")

    bench = get_bench_stats(get_step_times(train, args.batch, args.lr), args.batch)
    print(f"t_step={bench['t_step_ms']:.2f} ms X(1)={bench['throughput']:.1f} samples/s")

    save_result(args.tag, {
        "stand": stand, "batch": args.batch, "lr": args.lr, "epochs": args.epochs,
        "n_steps": len(losses), "losses": losses, **metrics, "bench": bench,
    })


if __name__ == "__main__":
    main()
