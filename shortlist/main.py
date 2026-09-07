"""Console entry point: `shortlist`, or `python -m shortlist`.

There is no CLI beyond starting the server. Operational verbs live in `./deploy`
and in the admin page, which is the convention across the sibling projects —
a second place to type commands is a second place for them to diverge.
"""

from __future__ import annotations

import socket
import sys

import uvicorn

from .api.app import create_app
from .config import booted_settings


def _port_is_free(host: str, port: int) -> bool:
    """Whether binding is going to work, checked before uvicorn tries.

    uvicorn's own failure for a taken port is a traceback ending in
    `[Errno 48] address already in use`, which is accurate and unhelpful. This
    turns it into one line naming the port and the setting that chooses it.
    """
    probe_host = "127.0.0.1" if host == "0.0.0.0" else host  # noqa: S104
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((probe_host, port))
        except OSError:
            return False
    return True


def cli() -> None:
    settings = booted_settings()
    host, port = settings.api.host, settings.api.port
    if not _port_is_free(host, port):
        print(
            f"shortlist: port {port} is already in use. "
            f"Set SHORTLIST_API__PORT or api.port in config.yaml.",
            file=sys.stderr,
        )
        raise SystemExit(1)
    uvicorn.run(create_app(settings), host=host, port=port, log_config=None)


if __name__ == "__main__":
    cli()
