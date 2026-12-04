"""torchrun wrapper for Windows: takes exactly the same arguments as torchrun.

Applies two Windows workarounds, then calls torchrun's own main():
  1. TCPStore without libuv (see store_patch.py); workers apply it via common.create_process_group().
  2. Worker termination via TerminateProcess instead of CTRL_C_EVENT. torchrun stops the surviving
     workers with CTRL_C_EVENT, which Windows delivers to every process on the console, including the
     agent itself: the agent then aborts with SIGINT and --max-restarts never gets to restart the group.

Usage: python lab_06/run_torchrun.py --standalone --nproc_per_node=4 lab_06/step_2_manual.py
"""
import signal
import sys

from store_patch import patch_tcp_store

patch_tcp_store()

from torch.distributed.elastic.multiprocessing import api as mp_api  # noqa: E402
from torch.distributed.elastic.multiprocessing.subprocess_handler import subprocess_handler  # noqa: E402
from torch.distributed.run import main  # noqa: E402


def get_terminate_signal() -> signal.Signals:
    # Popen.send_signal(SIGTERM) on Windows = TerminateProcess on that one process
    return signal.SIGTERM


def patch_worker_kill_signal() -> None:
    if sys.platform != "win32":
        return
    mp_api._get_default_signal = get_terminate_signal
    mp_api._get_kill_signal = get_terminate_signal
    subprocess_handler._get_default_signal = get_terminate_signal


patch_worker_kill_signal()

if __name__ == "__main__":
    main()
