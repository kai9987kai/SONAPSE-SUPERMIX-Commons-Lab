"""Only the explicit fetch command can use a network transport."""

import gzip
import hashlib
import http.client
import json
import os
import tempfile
import time
import urllib.request
from pathlib import Path
from .core import MiB, ROOT, filehash, read, require, write

PACK_LIMIT = 64 * MiB
DECODE_LIMIT = 512 * MiB
RECORD_LIMIT = 8 * MiB


def sources(path=None):
    pins = read(ROOT / "configs/sources.json")
    if path is not None:
        require(read(path) == pins, "source list differs from the pinned v1 pack")
    return pins


def quarantine(path):
    target = path.with_name(path.name + f".{time.time_ns()}.quarantine")
    path.replace(target)
    return target


def transfer(stream, target, expected, budget):
    h = hashlib.sha256()
    start = budget[0]
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False, suffix=".partial") as out:
        tmp = Path(out.name)
        try:
            while chunk := stream.read(min(128 * 1024, PACK_LIMIT - budget[0] + 1)):
                budget[0] += len(chunk)
                require(budget[0] <= PACK_LIMIT, "compressed pack limit exceeded")
                h.update(chunk)
                out.write(chunk)
        except BaseException:
            out.close()
            quarantine(tmp)
            raise
    if h.hexdigest() != expected:
        bad = quarantine(tmp)
        raise ValueError(f"{target.name} SHA-256 mismatch ({h.hexdigest()}) quarantined at {bad}")
    os.replace(tmp, target)
    return budget[0] - start


def fetch(cache, source_list=None, from_dir=None, offline=False, reduced=False):
    cache = Path(cache)
    cache.mkdir(exist_ok=True, parents=True)
    spent = [0]
    result = {"verified": {}, "errors": {}, "mode": "offline" if offline or from_dir else "network"}
    for item in sources(source_list):
        name = item["file"]
        dest = cache / name
        key = item["id"]
        try:
            if dest.exists() and (
                dest.stat().st_size > PACK_LIMIT or filehash(dest) != item["sha256"]
            ):
                raise ValueError(
                    f"cached SHA-256 or size mismatch, quarantined at {quarantine(dest)}"
                )
            if dest.exists():
                spent[0] += dest.stat().st_size
                require(spent[0] <= PACK_LIMIT, "compressed pack limit exceeded")
            else:
                url = "https://huggingface.co/datasets/{repo}/resolve/{revision}/{file}".format(
                    **item
                )
                require(not offline or from_dir is not None, f"{name} missing from offline cache")
                for attempt in range(3):
                    try:
                        with (
                            Path(from_dir, name).open("rb")
                            if from_dir
                            else urllib.request.urlopen(url, timeout=45)
                        ) as response:
                            transfer(response, dest, item["sha256"], spent)
                        break
                    except (OSError, http.client.HTTPException):
                        if from_dir or attempt == 2:
                            raise
                        time.sleep(2**attempt)
            result["verified"][key] = dict(**item, bytes=dest.stat().st_size)
        except (OSError, ValueError, http.client.HTTPException) as exc:
            result["errors"][key] = str(exc).split("?")[0]
        result["bytes_including_cache_and_retries"] = spent[0]
        result["status"] = "complete" if len(result["verified"]) == 3 else "reduced diagnostic only"
        write(cache / "fetch.json", result)
    require(
        (not result["errors"] or reduced) and result["verified"],
        f"fetch incomplete: {result['errors']}",
    )
    return result


def records(path, budget):
    """Yield (line, raw digest, object, rejection). Never allocate an unbounded line."""
    with gzip.open(path, "rb") as stream:
        line = 0
        while True:
            raw = stream.readline(min(RECORD_LIMIT + 1, DECODE_LIMIT - budget[0] + 1))
            if not raw:
                break
            budget[0] += len(raw)
            require(budget[0] <= DECODE_LIMIT, "decoded pack limit exceeded")
            line += 1
            h = hashlib.sha256(raw)
            if len(raw) > RECORD_LIMIT:
                while raw and not raw.endswith(b"\n"):
                    raw = stream.readline(min(65536, DECODE_LIMIT - budget[0] + 1))
                    budget[0] += len(raw)
                    require(budget[0] <= DECODE_LIMIT, "decoded pack limit exceeded")
                    h.update(raw)
                yield line, h.hexdigest(), None, "record_size"
                continue
            try:
                doc = json.loads(raw.decode("utf8"))
                if not isinstance(doc, dict):
                    raise ValueError
                yield line, h.hexdigest(), doc, None
            except UnicodeError:
                yield line, h.hexdigest(), None, "invalid_utf8"
            except (ValueError, RecursionError):
                yield line, h.hexdigest(), None, "invalid_json"
