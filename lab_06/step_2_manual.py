"""Step 2 (manual part): P processes, gloo, hand-written gradient all-reduce.

Run: torchrun --standalone --nproc_per_node=4 lab_06/step_2_manual.py
"""
import argparse
import copy
import time

import torch
import torch.distributed as dist
from torch import nn
from torch.utils.data import TensorDataset

from common import (GLOBAL_BATCH, LR_BASE, MEASURED_STEPS, WARMUP_STEPS, build_dist_loader, build_model,
                    build_optimizer, create_process_group, get_bench_stats, iterate_batches_forever, load_train_test,
                    save_result, set_num_threads)

WEIGHT_CHECK_STEPS = 50


def broadcast_params(model: nn.Module) -> None:
    for p in model.parameters():
        dist.broadcast(p.data, src=0)


def sync_grads_manually(model: nn.Module, world: int) -> float:
    """All-reduce every gradient tensor and average; returns t_sync in seconds."""
    t0 = time.perf_counter()
    for p in model.parameters():
        dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
        p.grad /= world
    return time.perf_counter() - t0


def get_grad_ratio(train: TensorDataset, rank: int, world: int) -> float | None:
    """max over parameter tensors of max|g - g_bar| / max|g| on the first B train examples."""
    model = build_model()
    broadcast_params(model)
    loss_fn = nn.CrossEntropyLoss()
    x, y = train.tensors[0][:GLOBAL_BATCH], train.tensors[1][:GLOBAL_BATCH]

    full_grads = None
    if rank == 0:
        ref = copy.deepcopy(model)
        loss_fn(ref(x), y).backward()
        full_grads = [p.grad.detach().clone() for p in ref.parameters()]

    loss_fn(model(x[rank::world]), y[rank::world]).backward()
    sync_grads_manually(model, world)

    if rank != 0:
        return None
    ratios = [((g - p.grad).abs().max() / g.abs().max()).item()
              for g, p in zip(full_grads, model.parameters())]
    return max(ratios)


def get_weight_sum_spread(train: TensorDataset, batch_per_proc: int, lr: float,
                          rank: int, world: int) -> list[float]:
    """Trains WEIGHT_CHECK_STEPS steps, returns float64 weight sums of all ranks."""
    model = build_model()
    broadcast_params(model)
    opt = build_optimizer(model, lr)
    loss_fn = nn.CrossEntropyLoss()
    batches = iterate_batches_forever(build_dist_loader(train, batch_per_proc, rank, world))
    for _ in range(WEIGHT_CHECK_STEPS):
        x, y = next(batches)
        opt.zero_grad()
        loss_fn(model(x), y).backward()
        sync_grads_manually(model, world)
        opt.step()
    local_sum = torch.tensor([sum(p.detach().double().sum().item() for p in model.parameters())],
                             dtype=torch.float64)
    sums = [torch.zeros(1, dtype=torch.float64) for _ in range(world)]
    dist.all_gather(sums, local_sum)
    return [s.item() for s in sums]


def get_step_times(train: TensorDataset, batch_per_proc: int, lr: float,
                   rank: int, world: int) -> tuple[list[float], list[float]]:
    model = build_model()
    broadcast_params(model)
    opt = build_optimizer(model, lr)
    loss_fn = nn.CrossEntropyLoss()
    batches = iterate_batches_forever(build_dist_loader(train, batch_per_proc, rank, world))
    step_times: list[float] = []
    sync_times: list[float] = []
    for _ in range(WARMUP_STEPS + MEASURED_STEPS):
        x, y = next(batches)
        t0 = time.perf_counter()
        opt.zero_grad()
        loss_fn(model(x), y).backward()
        sync_times.append(sync_grads_manually(model, world))
        opt.step()
        step_times.append(time.perf_counter() - t0)
    return step_times, sync_times


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lr", type=float, default=LR_BASE)
    parser.add_argument("--tag", default="step_2_manual")
    args = parser.parse_args()

    n_th = set_num_threads()
    rank, world = create_process_group()
    assert GLOBAL_BATCH % world == 0
    batch_per_proc = GLOBAL_BATCH // world

    train, _ = load_train_test()
    if rank == 0:
        print(f"P={world} b={batch_per_proc} B={GLOBAL_BATCH} n_th={n_th}")

    ratio = get_grad_ratio(train, rank, world)
    sums = get_weight_sum_spread(train, batch_per_proc, args.lr, rank, world)
    step_times, sync_times = get_step_times(train, batch_per_proc, args.lr, rank, world)

    if rank == 0:
        bench = get_bench_stats(step_times, GLOBAL_BATCH)
        sync_stats = get_bench_stats(sync_times, GLOBAL_BATCH)
        bench["t_sync_ms"] = sync_stats["t_step_ms"]
        bench["comm_share"] = bench["t_sync_ms"] / bench["t_step_ms"]
        spread = max(sums) - min(sums)
        print(f"max|g - g_bar| / max|g| = {ratio:.3e}")
        print(f"weight sums after {WEIGHT_CHECK_STEPS} steps: {sums}  spread={spread:.3e}")
        print(f"t_step={bench['t_step_ms']:.2f} ms t_sync={bench['t_sync_ms']:.2f} ms "
              f"share={bench['comm_share']:.3f} X={bench['throughput']:.1f} samples/s")
        save_result(args.tag, {
            "P": world, "batch_per_proc": batch_per_proc, "B": GLOBAL_BATCH, "lr": args.lr,
            "n_th": n_th, "grad_ratio": ratio, "weight_sums": sums, "weight_sum_spread": spread,
            "bench": bench,
        })

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
