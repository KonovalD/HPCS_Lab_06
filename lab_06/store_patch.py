"""Windows workaround: force TCPStore(use_libuv=False) wherever torch.distributed creates one implicitly.

Windows PyTorch wheels are built without libuv, but several torch code paths create TCPStore without
passing use_libuv (so it defaults to True and USE_LIBUV=0 is ignored there):
  - torchrun agent: dynamic_rendezvous (dist.TCPStore), c10d_rendezvous_backend, static_tcp_rendezvous;
  - workers: rendezvous._create_c10d_store when connecting to the agent's store.
"""
import importlib
import os
import sys
from typing import Any

import torch.distributed as dist
from torch.distributed.elastic.rendezvous import c10d_rendezvous_backend, static_tcp_rendezvous

# torch.distributed.rendezvous is shadowed by the re-exported function of the same name
rendezvous = importlib.import_module("torch.distributed.rendezvous")

_TCPStore = dist.TCPStore


def build_tcp_store(*args: Any, **kwargs: Any) -> dist.TCPStore:
    kwargs.setdefault("use_libuv", False)
    return _TCPStore(*args, **kwargs)


def patch_tcp_store() -> None:
    if sys.platform != "win32":
        return
    os.environ.setdefault("USE_LIBUV", "0")
    dist.TCPStore = build_tcp_store
    rendezvous.TCPStore = build_tcp_store
    c10d_rendezvous_backend.TCPStore = build_tcp_store
    static_tcp_rendezvous.TCPStore = build_tcp_store
