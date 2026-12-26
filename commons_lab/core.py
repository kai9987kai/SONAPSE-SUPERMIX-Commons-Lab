"""Common, CPU-independent receipt and identity operations."""

import hashlib
import json
import os
import platform
import sys
import tempfile
import time
from importlib.metadata import version
from pathlib import Path
import psutil

ROOT = Path(__file__).resolve().parent.parent
MiB = 1024 * 1024


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_bytes())


CFG = read(ROOT / "configs/study.json")
DOMAINS = tuple(CFG["domains"])
ARMS = tuple(CFG["arms"])


def canonical(obj):
    return json.dumps(
        obj, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode("utf8")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(obj):
    return sha(canonical(obj))


def derive(*parts):
    return int(digest(parts)[:15], 16)


def filehash(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def atomic(path, data):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, suffix=".partial") as f:
        temp = Path(f.name)
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            f.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def write(path, obj):
    atomic(path, canonical(obj) + b"\n")


def append(path, obj):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("ab") as out:
        out.write(canonical(obj) + b"\n")
        out.flush()
        os.fsync(out.fileno())
        return out.tell()


def rows(path):
    with Path(path).open("rb") as f:
        for line in f:
            yield json.loads(line)


def stack():
    return {
        "python": platform.python_version(),
        "platform": platform.system(),
        "arch": platform.machine(),
        **{n: version(n) for n in ("numpy", "torch", "psutil")},
    }


def machine():
    return dict(
        **stack(),
        os_version=platform.version(),
        cpu=platform.processor(),
        cores=os.cpu_count(),
        ram=psutil.virtual_memory().total,
        peak_method="peak_wset" if os.name == "nt" else "ru_maxrss",
    )


def peak():
    if os.name == "nt":
        return psutil.Process().memory_info().peak_wset
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
        1 if sys.platform == "darwin" else 1024
    )


class Timer:
    def __init__(self):
        self.start = time.perf_counter()
        self.cpu = time.process_time()

    def result(self):
        return {
            "wall": time.perf_counter() - self.start,
            "cpu": time.process_time() - self.cpu,
            "peak": peak(),
        }
