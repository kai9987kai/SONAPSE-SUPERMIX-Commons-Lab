import socket
import pytest
from commons_lab.stage import prepare


@pytest.fixture(scope="session")
def fixture_data(tmp_path_factory):
    base = tmp_path_factory.mktemp("local observations β")
    prepare(base / "inputs", base / "pack", fixture=True)
    return base / "pack"


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def no(*args, **kwargs):
        raise PermissionError("offline tests")

    for obj, name in [
        (socket.socket, "connect"),
        (socket, "getaddrinfo"),
        (socket, "create_connection"),
    ]:
        monkeypatch.setattr(obj, name, no)
