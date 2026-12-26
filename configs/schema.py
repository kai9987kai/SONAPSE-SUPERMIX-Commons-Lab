"""Type contract and structural checks for the JSON v1 recipe and source pins.

The CLI doctor and tests use this independently of the frozen optimizer. Exact content
identity is enforced separately by the protocol lock and engine file digests.
"""

import math
import re
from typing import Literal, TypedDict, get_args, get_origin, get_type_hints, is_typeddict

Domain = Literal["oer", "pep", "pdr"]
Profile = Literal["smoke", "pilot", "confirm"]
Arm = Literal["A", "B", "C", "D", "E", "F", "G", "H"]


class Source(TypedDict):
    id: Domain
    repo: str
    revision: str
    file: str
    sha256: str


class Budget(TypedDict):
    data: Literal["fixture", "real"]
    seeds: list[int]
    updates: int


class Scale(TypedDict):
    width: int
    layers: int
    params: int


class Model(Scale):
    targets: int
    batch: int
    updates_per_block: int
    dropout: float
    dtype: Literal["float32"]


class AdamW(TypedDict):
    lr: float
    betas: list[float]
    eps: float
    weight_decay: float


class Selector(TypedDict):
    alpha: float
    temperature: float
    exploration: float
    clip: float
    penalty: float
    probe_windows: int


class Replay(TypedDict):
    capacity: int
    ema: float
    uniform_mix: float
    replacements: int


class Panel(TypedDict):
    probe: int
    dev: int
    test: int
    calibration: int


class Thresholds(TypedDict):
    min_gain: float
    min_wins: int
    max_harm: float
    max_time: float


class Session(TypedDict):
    threads: int
    minutes: float
    working_mib: int


class Filtering(TypedDict):
    jaccard: float
    shingle: int
    near_candidates: int
    shared_span: int
    anchor_window: int
    spam_links: int
    boilerplate: float


class Study(TypedDict):
    version: Literal["commons-1.0"]
    domains: list[Domain]
    split: str
    split_percent: list[int]
    profiles: dict[Profile, Budget]
    arms: dict[Arm, list[str]]
    model: Model
    scale: Scale
    optimizer: AdamW
    grad_clip: float
    policy: Selector
    replay: Replay
    panels: dict[Literal["fixture", "real"], Panel]
    primary: Literal["B-C"]
    secondary: list[str]
    endpoint: str
    rule: Thresholds
    limits: Session
    quality: Filtering


def require(test, path):
    if not test:
        raise ValueError(f"invalid v1 configuration at {path}")


def _validate(value, spec, path):
    origin, args = get_origin(spec), get_args(spec)
    if is_typeddict(spec):
        fields = get_type_hints(spec)
        require(type(value) is dict and set(value) == set(fields), path)
        for key, field in fields.items():
            _validate(value[key], field, f"{path}.{key}")
    elif origin is Literal:
        require(value in args, path)
    elif origin is dict:
        key, field = args
        require(type(value) is dict and set(value) == set(get_args(key)), path)
        for name, item in value.items():
            _validate(item, field, f"{path}.{name}")
    elif origin is list:
        require(type(value) is list, path)
        for i, item in enumerate(value):
            _validate(item, args[0], f"{path}[{i}]")
    elif spec is float:
        require(type(value) in (int, float) and math.isfinite(value), path)
    else:
        require(type(value) is spec, path)


def validate(recipe: Study, sources: list[Source]) -> None:
    _validate(recipe, Study, "study")
    _validate(sources, list[Source], "sources")
    require(recipe["domains"] == [s["id"] for s in sources] == list(get_args(Domain)), "domains")
    require(recipe["split_percent"] == [80, 5, 5, 10], "split_percent")
    for source in sources:
        require(re.fullmatch("[0-9a-f]{40}", source["revision"]), "source revision")
        require(re.fullmatch("[0-9a-f]{64}", source["sha256"]), "archive checksum")
        require(re.fullmatch(r"[A-Za-z0-9_-]+\.json\.gz", source["file"]), "archive name")
    for item in recipe["arms"].values():
        require(
            len(item) == 2
            and item[0] in {"proportional", "adaptive", "equal", "shifted"}
            and item[1] in {"off", "uniform", "priority"},
            "arms",
        )
    for name, profile in recipe["profiles"].items():
        require(
            bool(profile["seeds"]) and len(set(profile["seeds"])) == len(profile["seeds"]), name
        )
        require(profile["updates"] >= 32 and profile["updates"] % 8 == 0, name)
        require(profile["data"] == ("fixture" if name == "smoke" else "real"), name)
    m = recipe["model"]
    require(m["batch"] * m["targets"] == 1024 and m["updates_per_block"] == 8, "model")
    for dims in [m, recipe["scale"]]:
        width = dims["width"]
        count = 257 * width + 6 * dims["layers"] * width * (width + 1)
        require(count == dims["params"], "tied GRU count")
    for limits in recipe["panels"].values():
        require(limits["probe"] == recipe["policy"]["probe_windows"] * m["targets"], "probe bytes")
    require(
        0 < recipe["policy"]["exploration"] <= 1 and recipe["policy"]["temperature"] > 0, "policy"
    )
    require(
        0 < recipe["rule"]["min_wins"] <= len(recipe["profiles"]["confirm"]["seeds"]), "min_wins"
    )
