"""Bigtable backend test harness: reuse a provided emulator, else start a local `gcloud` one."""

import os
import socket
import subprocess
from contextlib import contextmanager
from shutil import which
from time import monotonic, sleep

from ..base import BackendHarness

_PROJECT = "IGNORE_ENVIRONMENT_PROJECT"
_INSTANCE = "emulated_instance"
#: The most seconds an emulator takes to let go of its port once it is ended.
_ENDED_S = 10.0
#: Runs an emulator for as long as another process holds this shell's input open: all of
#: it ends once that is closed, by the process or by whatever ended the process. `gcloud`
#: moves into a group of its own with the emulator, which outlives it where it ends alone.
_HELD = """
gcloud beta emulators bigtable start --host-port="$1" &
read -r _
kill -- "-$!" 2> /dev/null
kill 0
"""


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def _answers(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=1):
            return True
    except OSError:
        return False


def _wait_for_port(
    host: str, port: int, timeout: float = 30.0, ended: bool = False
) -> None:
    """Wait until an emulator answers there, or until one that was `ended` does no more."""
    deadline = monotonic() + timeout
    while _answers(host, port) == ended:
        if monotonic() > deadline:
            state = "still answers" if ended else "is not ready"
            raise RuntimeError(
                f"bigtable emulator on {host}:{port} {state} after {timeout}s"
            )
        sleep(0.05)


@contextmanager
def bigtable_emulator():
    """Yield a ``BIGTABLE_EMULATOR_HOST``: reuse one if already set, else spawn a local gcloud one."""
    existing = os.environ.get("BIGTABLE_EMULATOR_HOST")
    if existing:
        host, _, port = existing.rpartition(":")
        _wait_for_port(host or "localhost", int(port))
        yield existing
        return

    port = _free_port()
    host_port = f"localhost:{port}"
    proc = subprocess.Popen(
        ["sh", "-c", _HELD, "emulator", host_port],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,  # the group it ends is not to be its caller's
    )
    os.environ["BIGTABLE_EMULATOR_HOST"] = host_port
    try:
        _wait_for_port("localhost", port)
        yield host_port
    finally:
        proc.stdin.close()
        proc.wait(timeout=_ENDED_S)
        os.environ.pop("BIGTABLE_EMULATOR_HOST", None)
        # One that left the group would run on unseen, a process for every run.
        _wait_for_port("localhost", port, _ENDED_S, ended=True)


class _BigtableEmulatorHarness(BackendHarness):
    name = "bigtable"

    def available(self) -> bool:
        return (
            bool(os.environ.get("BIGTABLE_EMULATOR_HOST"))
            or which("gcloud") is not None
        )

    @contextmanager
    def server(self):
        with bigtable_emulator() as host_port:
            yield host_port

    def backend_client(self, handle) -> dict:
        from google.auth import credentials

        return {
            "TYPE": "bigtable",
            "CONFIG": {
                "ADMIN": True,
                "READ_ONLY": False,
                "PROJECT": _PROJECT,
                "INSTANCE": _INSTANCE,
                "CREDENTIALS": credentials.AnonymousCredentials(),
                "MAX_ROW_KEY_COUNT": 1000,
            },
        }

    def delete_table(self, graph) -> None:
        graph.client._admin_table.delete()


harness = _BigtableEmulatorHarness()
