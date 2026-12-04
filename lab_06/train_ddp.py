"""Steps 2-5: DDP training / benchmark / checkpointing with simulated failure.

Benchmark:  run_torchrun.py --standalone --nproc_per_node=P train_ddp.py --batch-per-proc b --bench sync|nosync
Training:   run_torchrun.py --standalone --nproc_per_node=P train_ddp.py --batch-per-proc b --lr 0.02
Failure:    run_torchrun.py <static rdzv> --max-restarts=1 train_ddp.py --ckpt-every 20 --fail-step 50
"""
import argparse
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import TensorDataset

from common import (GLOBAL_BATCH, LR_BASE, MEASURED_STEPS, N_EPOCHS, WARMUP_STEPS, build_dist_loader,
                    build_model, build_optimizer, create_process_group, get_bench_stats,
                    get_test_metrics, iterate_batches_forever, load_train_test, save_result,
                    set_num_threads)

RUNS_DIR = Path(__file__).resolve().parent / "runs"


def parse_args(world: int) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-per-proc", type=int, default=GLOBAL_BATCH // world)
    parser.add_argument("--lr", type=float, default=LR_BASE)
    parser.add_argument("--epochs", type=int, default=N_EPOCHS)
    parser.add_argument("--bench", choices=["none", "sync", "nosync", "both"], default="none",
                        help="both = sync and no_sync steps interleaved in one launch")
    parser.add_argument("--ckpt-every", type=int, default=0, help="K_c, 0 = no checkpoints")
    parser.add_argument("--fail-step", type=int, default=0, help="s_f, 0 = no failure")
    parser.add_argument("--tag", default=None)
    args = parser.parse_args()
    if args.tag is None:
        args.tag = build_default_tag(args, world)
    return args


def build_default_tag(args: argparse.Namespace, world: int) -> str:
    base = f"p_{world}_b_{args.batch_per_proc}"
    if args.bench != "none":
        return f"bench_{base}"  # run_benchmark appends _sync / _nosync
    lr = f"{args.lr:g}".replace(".", "_")
    return f"train_{base}_lr_{lr}" + ("_fail" if args.fail_step else "")


def get_restart_count() -> int:
    return int(os.environ.get("TORCHELASTIC_RESTART_COUNT", "0"))


def append_event(run_dir: Path, event: dict[str, Any]) -> None:
    with (run_dir / "events.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(event) + "\n")


def read_events(run_dir: Path) -> list[dict[str, Any]]:
    path = run_dir / "events.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def get_mean_loss(loss: torch.Tensor, world: int) -> float:
    """Loss of the whole global batch = mean of the per-process losses."""
    value = loss.detach().clone()
    dist.all_reduce(value, op=dist.ReduceOp.SUM)
    return value.item() / world


def get_step_time(ddp: DistributedDataParallel, opt: torch.optim.Optimizer, loss_fn: nn.Module,
                  x: torch.Tensor, y: torch.Tensor, use_no_sync: bool) -> float:
    t0 = time.perf_counter()
    opt.zero_grad()
    if use_no_sync:
        # forward must be inside no_sync too: DDP arms the gradient all-reduce in forward()
        with ddp.no_sync():
            loss_fn(ddp(x), y).backward()
    else:
        loss_fn(ddp(x), y).backward()
    opt.step()
    return time.perf_counter() - t0


def get_bench_step_times(ddp: DistributedDataParallel, opt: torch.optim.Optimizer, batches: Any,
                         modes: list[str]) -> dict[str, list[float]]:
    """Steps of several modes are interleaved one by one, so clock/thermal drift hits all equally."""
    loss_fn = nn.CrossEntropyLoss()
    step_times: dict[str, list[float]] = {mode: [] for mode in modes}
    for _ in range(WARMUP_STEPS + MEASURED_STEPS):
        for mode in modes:
            x, y = next(batches)
            step_times[mode].append(get_step_time(ddp, opt, loss_fn, x, y, mode == "nosync"))
    return step_times


def run_benchmark(args: argparse.Namespace, train: TensorDataset, rank: int, world: int) -> None:
    ddp = DistributedDataParallel(build_model())
    opt = build_optimizer(ddp, args.lr)
    batches = iterate_batches_forever(build_dist_loader(train, args.batch_per_proc, rank, world))
    global_batch = args.batch_per_proc * world
    modes = ["sync", "nosync"] if args.bench == "both" else [args.bench]
    benches: dict[str, dict[str, float]] = {}
    # after no_sync steps weights differ across ranks: fine for timing, so this run is never trained on
    all_step_times = get_bench_step_times(ddp, opt, batches, modes)
    for mode in modes:
        if rank != 0:
            continue
        bench = get_bench_stats(all_step_times[mode], global_batch)
        benches[mode] = bench
        tag = f"{args.tag}_{mode}"
        print(f"[{tag}] P={world} b={args.batch_per_proc} B={global_batch} "
              f"t_step={bench['t_step_ms']:.2f} ms X={bench['throughput']:.1f} samples/s")
        save_result(tag, {"P": world, "batch_per_proc": args.batch_per_proc, "B": global_batch,
                          "mode": mode, "same_launch": args.bench == "both", "bench": bench})
    if rank == 0 and len(benches) == 2:
        t_comm = benches["sync"]["t_step_ms"] - benches["nosync"]["t_step_ms"]
        print(f"[{args.tag}] t_comm_exp={t_comm:.2f} ms c={t_comm / benches['sync']['t_step_ms']:.3f}")


def save_checkpoint(run_dir: Path, ddp: DistributedDataParallel, opt: torch.optim.Optimizer,
                    epoch: int, step_in_epoch: int, step: int) -> None:
    state = {"model": ddp.module.state_dict(), "opt": opt.state_dict(), "epoch": epoch,
             "step_in_epoch": step_in_epoch, "step": step}
    torch.save(state, run_dir / "ckpt.tmp")
    # atomic rename: a process killed while writing never leaves a broken ckpt.pt
    os.replace(run_dir / "ckpt.tmp", run_dir / "ckpt.pt")


def run_training(args: argparse.Namespace, train: TensorDataset, test: TensorDataset,
                 rank: int, world: int) -> None:
    run_dir = RUNS_DIR / args.tag
    restart_count = get_restart_count()
    if rank == 0:
        if restart_count == 0 and run_dir.exists():
            shutil.rmtree(run_dir)  # fresh launch: drop ckpt, marker and logs of an earlier launch
        run_dir.mkdir(parents=True, exist_ok=True)
    dist.barrier()

    model = build_model()
    ckpt_path = run_dir / "ckpt.pt"
    state = torch.load(ckpt_path, map_location="cpu") if ckpt_path.exists() else None
    if state is not None:
        model.load_state_dict(state["model"])
    ddp = DistributedDataParallel(model)
    opt = build_optimizer(ddp, args.lr)
    start_epoch, skip_batches, step = 0, 0, 0
    if state is not None:
        opt.load_state_dict(state["opt"])
        start_epoch, skip_batches, step = state["epoch"], state["step_in_epoch"], state["step"]
    if rank == 0:
        append_event(run_dir, {"event": "start", "restart_count": restart_count,
                               "resumed_from_step": step, "t": time.time()})
        print(f"[{args.tag}] start: restart_count={restart_count} resumed_from_step={step}")

    loader = build_dist_loader(train, args.batch_per_proc, rank, world)
    steps_per_epoch = len(loader)
    marker = run_dir / "fail.marker"
    loss_fn = nn.CrossEntropyLoss()
    first_step_logged = False
    mean_loss = float("nan")

    for epoch in range(start_epoch, args.epochs):
        loader.sampler.set_epoch(epoch)
        for i, (x, y) in enumerate(loader):
            if epoch == start_epoch and i < skip_batches:
                continue
            if args.fail_step and step + 1 == args.fail_step and rank == world - 1 and not marker.exists():
                marker.touch()
                append_event(run_dir, {"event": "fail", "step": step + 1, "t": time.time()})
                print(f"[{args.tag}] rank {rank}: simulated failure at start of step {step + 1}")
                os._exit(1)

            opt.zero_grad()
            loss = loss_fn(ddp(x), y)
            loss.backward()
            opt.step()
            step += 1
            mean_loss = get_mean_loss(loss, world)

            if rank == 0:
                append_event(run_dir, {"event": "step", "step": step, "epoch": epoch,
                                       "loss": mean_loss, "t": time.time()})
                if restart_count > 0 and not first_step_logged:
                    append_event(run_dir, {"event": "first_step_after_restart", "step": step,
                                           "t": time.time()})
                    first_step_logged = True

            if args.ckpt_every and step % args.ckpt_every == 0:
                if rank == 0:
                    save_checkpoint(run_dir, ddp, opt, epoch, i + 1, step)
                    append_event(run_dir, {"event": "ckpt", "step": step, "t": time.time()})
                dist.barrier()
        if rank == 0:
            print(f"[{args.tag}] epoch {epoch + 1}/{args.epochs}: step={step} loss={mean_loss:.4f}")

    if rank == 0:
        save_training_result(args, run_dir, ddp, test, world, steps_per_epoch, step)


def get_recovery_stats(events: list[dict[str, Any]]) -> dict[str, Any] | None:
    """t_lost = (t_f - t_c) + t_r, where t_r = failure -> end of first step after restart."""
    fails = [e for e in events if e["event"] == "fail"]
    if not fails:
        return None
    t_f, fail_step = fails[0]["t"], fails[0]["step"]
    ckpts = [e for e in events if e["event"] == "ckpt" and e["t"] < t_f]
    last_ckpt = ckpts[-1] if ckpts else None
    t_c = last_ckpt["t"] if last_ckpt else min(e["t"] for e in events if e["event"] == "start")
    ckpt_step = last_ckpt["step"] if last_ckpt else 0
    first = next(e for e in events if e["event"] == "first_step_after_restart")
    t_r = first["t"] - t_f
    return {"fail_step": fail_step, "last_ckpt_step": ckpt_step,
            "steps_redone": fail_step - 1 - ckpt_step, "t_f_minus_t_c_s": t_f - t_c,
            "t_r_s": t_r, "t_lost_s": (t_f - t_c) + t_r}


def save_training_result(args: argparse.Namespace, run_dir: Path, ddp: DistributedDataParallel,
                         test: TensorDataset, world: int, steps_per_epoch: int, n_steps: int) -> None:
    events = read_events(run_dir)
    losses: dict[int, float] = {}
    losses_first_attempt: dict[int, float] = {}
    restarted = False
    for e in events:
        if e["event"] == "start" and e["restart_count"] > 0:
            restarted = True
        if e["event"] == "step":
            losses[e["step"]] = e["loss"]  # after a restart redone steps overwrite the first attempt
            if not restarted:
                losses_first_attempt[e["step"]] = e["loss"]
    last_epoch = range((args.epochs - 1) * steps_per_epoch + 1, args.epochs * steps_per_epoch + 1)
    metrics = get_test_metrics(ddp.module, test)
    recovery = get_recovery_stats(events)
    print(f"[{args.tag}] ACC={metrics['acc']:.4f} AUC={metrics['auc']:.4f} steps={n_steps}")
    if recovery:
        print(f"[{args.tag}] recovery: {recovery}")
    save_result(args.tag, {
        "P": world, "batch_per_proc": args.batch_per_proc, "B": args.batch_per_proc * world,
        "lr": args.lr, "epochs": args.epochs, "steps_per_epoch": steps_per_epoch, "n_steps": n_steps,
        **metrics, "max_loss_last_epoch": max(losses[s] for s in last_epoch if s in losses),
        "losses": [losses[s] for s in sorted(losses)],
        "losses_first_attempt": {str(s): v for s, v in losses_first_attempt.items()} if restarted else None,
        "ckpt_every": args.ckpt_every, "fail_step": args.fail_step, "recovery": recovery,
    })


def main() -> None:
    set_num_threads()
    rank, world = create_process_group()
    args = parse_args(world)
    train, test = load_train_test()
    if args.bench != "none":
        run_benchmark(args, train, rank, world)
    else:
        run_training(args, train, test, rank, world)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
