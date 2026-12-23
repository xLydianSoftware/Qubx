"""Real servers for tests, each in a container of its own that is gone afterwards."""

import shutil
import socket
import subprocess
from collections.abc import Generator
from contextlib import contextmanager
from time import monotonic, sleep

import pytest

needs_docker = pytest.mark.skipif(shutil.which("docker") is None, reason="needs docker")


def docker(*what: str) -> str:
    return subprocess.run(["docker", *what], check=True, capture_output=True, text=True).stdout.strip()


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def until(true, within: float = 20.0) -> None:
    end = monotonic() + within
    while not true():
        assert monotonic() < end, "it took too long"
        sleep(0.01)


class Server:
    def __init__(self, id: str, ports: tuple[int, ...]):
        self.id, self.ports = id, ports

    def kill(self) -> None:
        docker("kill", self.id)

    def start(self) -> None:
        docker("start", self.id)

    def pause(self) -> None:
        """It takes connections and says nothing."""
        docker("pause", self.id)

    def unpause(self) -> None:
        docker("unpause", self.id)


@contextmanager
def server(
    image: str,
    *inside: int,
    memory: str = "256m",
    command: tuple[str, ...] = (),
    environment: dict[str, str] | None = None,
) -> Generator[Server]:
    ports = tuple(free_port() for _ in inside)
    published = [part for port, own in zip(ports, inside, strict=True) for part in ("-p", f"127.0.0.1:{port}:{own}")]
    limits = ("--memory", memory, "--cpus", "2")  # some servers take memory for every core they see
    told = [part for name, value in (environment or {}).items() for part in ("-e", f"{name}={value}")]
    id = docker("run", "-d", *limits, "--label", "qx-tests", *published, *told, image, *command)
    try:
        yield Server(id, ports)
    finally:
        docker("rm", "-fv", id)
