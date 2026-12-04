"""Shared pieces of Lab 06 (variant 11): data, model, metrics, timing, result files."""
import json
import os
import platform
import statistics
from datetime import timedelta
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

# ---- Variant 11 ----
DATASET_KEY = "Д5"
WIDTH_KEY = "Ш3"
P_MAX = 4
GLOBAL_BATCH = 384
CKPT_EVERY_STEPS = 20
FAIL_STEP = 50

# ---- Common lab parameters ----
N_TRAIN = 7000
N_EPOCHS = 3
LR_BASE = 0.02
MOMENTUM = 0.9
SEED = 0
WARMUP_STEPS = 10
MEASURED_STEPS = 50
PHYSICAL_CORES = 14  # i7-13650HX, from Win32_Processor.NumberOfCores
EVAL_BATCH = 1024
PG_TIMEOUT_SECONDS = 300  # collectives/rendezvous fail after 5 min instead of the 30 min default

ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = Path(__file__).resolve().parent / "results"

DATASETS = {               # позначка: (файл, класів K, каналів C)
    "Д1": ("dermamnist", 7, 3),
    "Д2": ("bloodmnist", 8, 3),
    "Д3": ("organamnist", 11, 1),
    "Д4": ("organcmnist", 11, 1),
    "Д5": ("pathmnist", 9, 3),
    "Д6": ("octmnist", 4, 1),
}
WIDTHS = {"Ш1": (16, 32, 128), "Ш2": (32, 64, 256), "Ш3": (64, 128, 512)}


def load_split(path: str | Path, split: str, n: int | None = None) -> TensorDataset:
    """Розбиття split ("train" або "test") файлу .npz як TensorDataset."""
    d = np.load(path)
    x = d[f"{split}_images"][:n]   # (N, 28, 28) або (N, 28, 28, 3), uint8
    y = d[f"{split}_labels"][:n].reshape(-1)  # (N, 1) -> (N,)
    if x.ndim == 3:
        x = x[:, None, :, :]                  # (N, 1, 28, 28)
    else:
        x = x.transpose(0, 3, 1, 2)           # (N, 3, 28, 28)
    x = torch.from_numpy(np.ascontiguousarray(x)).float()
    x = (x / 255 - 0.5) / 0.5
    return TensorDataset(x, torch.from_numpy(y.astype(np.int64)))


class Net(nn.Module):
    def __init__(self, C: int, c1: int, c2: int, h: int, K: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            # 28 x 28 -> 14 x 14
            nn.Conv2d(C, c1, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            # 14 x 14 -> 7 x 7
            nn.Conv2d(c1, c2, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.head = nn.Sequential(
            nn.Flatten(), nn.Linear(7 * 7 * c2, h), nn.ReLU(),
            nn.Linear(h, K),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def n_params_formula(C: int, c1: int, c2: int, h: int, K: int) -> int:
    return 9 * C * c1 + c1 + 9 * c1 * c2 + c2 + 49 * c2 * h + h + h * K + K


def get_num_threads() -> int:
    return max(1, PHYSICAL_CORES // P_MAX)


def set_num_threads() -> int:
    n_th = get_num_threads()
    torch.set_num_threads(n_th)
    return n_th


def build_attempt_store(rank: int, world: int) -> "torch.distributed.Store":
    """Store client namespaced by torchrun restart attempt.

    The static rendezvous reuses one agent TCPStore across restarts, so without a prefix the
    restarted workers read stale gloo addresses of the dead attempt and hang.
    """
    import torch.distributed as dist

    use_agent_store = os.environ.get("TORCHELASTIC_USE_AGENT_STORE") == str(True)
    store = dist.TCPStore(os.environ["MASTER_ADDR"], int(os.environ["MASTER_PORT"]),
                          world_size=world, is_master=rank == 0 and not use_agent_store,
                          timeout=timedelta(seconds=PG_TIMEOUT_SECONDS), use_libuv=False)
    attempt = os.environ.get("TORCHELASTIC_RESTART_COUNT", "0")
    return dist.PrefixStore(f"attempt_{attempt}", store)


def create_process_group() -> tuple[int, int]:
    """init_process_group("gloo") on a per-attempt store; returns (rank, world)."""
    import torch.distributed as dist
    from store_patch import patch_tcp_store

    patch_tcp_store()
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    dist.init_process_group(backend="gloo", store=build_attempt_store(rank, world), rank=rank,
                            world_size=world, timeout=timedelta(seconds=PG_TIMEOUT_SECONDS))
    return rank, world


def build_dist_loader(train: TensorDataset, batch_per_proc: int, rank: int, world: int) -> DataLoader:
    from torch.utils.data.distributed import DistributedSampler

    sampler = DistributedSampler(train, num_replicas=world, rank=rank, shuffle=True, seed=SEED)
    return DataLoader(train, batch_size=batch_per_proc, sampler=sampler, drop_last=True)


def get_data_path() -> Path:
    """Spec location data/<name>.npz; falls back to the repo root where the file was downloaded."""
    name = DATASETS[DATASET_KEY][0]
    for path in (ROOT_DIR / "data" / f"{name}.npz", ROOT_DIR / f"{name}.npz"):
        if path.exists():
            return path
    raise FileNotFoundError(f"{name}.npz not found in data/ or repo root")


def load_train_test() -> tuple[TensorDataset, TensorDataset]:
    path = get_data_path()
    return load_split(path, "train", n=N_TRAIN), load_split(path, "test")


def get_model_dims() -> tuple[int, int, int, int, int]:
    _, K, C = DATASETS[DATASET_KEY]
    c1, c2, h = WIDTHS[WIDTH_KEY]
    return C, c1, c2, h, K


def build_model() -> Net:
    C, c1, c2, h, K = get_model_dims()
    torch.manual_seed(SEED)
    model = Net(C, c1, c2, h, K)
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params == n_params_formula(C, c1, c2, h, K)
    return model


def build_optimizer(model: nn.Module, lr: float) -> torch.optim.Optimizer:
    return torch.optim.SGD(model.parameters(), lr=lr, momentum=MOMENTUM)


def get_model_size() -> tuple[int, float]:
    """(n_params, M in MiB) for the variant's network."""
    n_params = n_params_formula(*get_model_dims())
    return n_params, 4 * n_params / 2**20


@torch.no_grad()
def get_test_metrics(model: nn.Module, test: TensorDataset) -> dict[str, float]:
    model.eval()
    probs, labels = [], []
    for x, y in DataLoader(test, batch_size=EVAL_BATCH):
        probs.append(torch.softmax(model(x), dim=1))
        labels.append(y)
    model.train()
    prob = torch.cat(probs).numpy()
    y_true = torch.cat(labels).numpy()
    acc = float((prob.argmax(axis=1) == y_true).mean())
    auc = float(roc_auc_score(y_true, prob, multi_class="ovr", average="macro"))
    return {"acc": acc, "auc": auc}


def iterate_batches_forever(loader: DataLoader) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Cycles the loader so a benchmark can run more steps than one epoch has."""
    epoch = 0
    while True:
        sampler = getattr(loader, "sampler", None)
        if hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)
        yield from loader
        epoch += 1


def get_bench_stats(step_times: list[float], global_batch: int) -> dict[str, float]:
    """t_step = median step time; X = n_s / t over the measured steps."""
    measured = step_times[WARMUP_STEPS:WARMUP_STEPS + MEASURED_STEPS]
    total = sum(measured)
    return {
        "t_step_ms": statistics.median(measured) * 1000,
        "throughput": len(measured) * global_batch / total,
        "measured_total_s": total,
    }


def get_stand_info() -> dict[str, Any]:
    n_params, m_mib = get_model_size()
    C, c1, c2, h, K = get_model_dims()
    return {
        "cpu": get_cpu_name(),
        "physical_cores": PHYSICAL_CORES,
        "logical_cores": os.cpu_count(),
        "ram_gb": get_ram_gb(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "n_th": get_num_threads(),
        "dataset": DATASETS[DATASET_KEY][0],
        "K": K,
        "C": C,
        "c1_c2_h": f"{c1} / {c2} / {h}",
        "n_params": n_params,
        "M_mib": m_mib,
        "N": N_TRAIN,
        "B": GLOBAL_BATCH,
        "P_max": P_MAX,
    }


def get_cpu_name() -> str:
    if platform.system() == "Windows":
        import winreg
        key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                             r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
    return platform.processor()


def get_ram_gb() -> float | None:
    if platform.system() != "Windows":
        return None
    import ctypes

    class MemoryStatus(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

    status = MemoryStatus()
    status.dwLength = ctypes.sizeof(MemoryStatus)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return round(status.ullTotalPhys / 2**30, 1)


def save_result(tag: str, data: dict[str, Any]) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"{tag}.json"
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"saved {path}")
    return path
