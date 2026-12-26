"""Original, synthetic field notes. No remote inputs."""

import gzip
import random
from .core import DOMAINS, atomic, canonical, derive, filehash

NAMES = "Alder Reed Aspen Bracken Clove Finch Glen Jura Lake Mire Moss Pine".split()
OBJECTS = "drum dial prism spindle frame wheel sail lens compass panel scale latch".split()
COLORS = "copper silver indigo red amber blue green lilac ochre pearl jade violet".split()
PROMPTS = ["Fold the paper and", "When the parser reads", "On the gallery wall"]


def record(source, i):
    rng = random.Random(derive("synthetic", source, i))
    name, obj, colour = map(rng.choice, (NAMES, OBJECTS, COLORS))
    n = rng.randrange(2, 90)
    code = f"{name}{obj}{i:03d}"
    if source == "oer":
        text = (
            f"Class experiment {code}. Make a {colour} {obj} from paper. "
            f"Place {n} seeds beside it and draw the shadow at noon. "
            f"Move the {obj} by {i + 2} cm. Ask a partner in {name} to explain what changed. "
            f"Measure the longest edge in millimetres and estimate the area of the {colour} face. "
            "Sketch a second trial with a different lamp. Label the units on both pictures."
        )
    elif source == "pep":
        text = (
            f"Proposal {code} defines the token {obj}_{n} for labelled readings.\n"
            f"The scanner must preserve the string '{i:04d}' and the initial tab.\n"
            f"def read_{obj}(value):\n    if value == {n}:\n        return '{colour}'\n"
            f"    return '{name}'\n\nReject missing values before applying this rule. "
            f"An implementation may store up to {i + 1} readings in insertion order. "
            "A repeated key keeps its earliest position."
        )
    else:
        text = (
            f"In the {name} gallery a {colour} {obj} stands at the foot of the stairs. "
            f"The label {code} recalls a winter fair where {n} musicians played at dusk. "
            f"A sketch dated {1800 + i} shows the {obj} on loan to a café across the square. "
            f"The maker left a crescent and {n + 1} dots under the rim. "
            "By candlelight those tiny marks become a map of the harbour. 雪"
        )
    return {
        "id": f"{i:04d}",
        "text": text,
        "metadata": {
            "title": f"{name} · {colour} {obj} ({code})",
            "url": f"https://example.org/{source}/{i}",
            "authors": ["Commons fixture studio"],
            "license": ("CC0-1.0", "CC BY 4.0", "CC BY-SA 4.0")[i % 3],
        },
    }


def create(folder):
    folder.mkdir(parents=True, exist_ok=True)
    items = []
    for s in DOMAINS:
        batch = [canonical(record(s, i)) for i in range(240)]
        near = record(s, 300)
        near["text"] = record("oer", 0)["text"] * 40 + (" revised" if s == "pep" else "")
        batch += [
            canonical(near),
            b'{"invalid":',
            b"\xff",
            canonical({"id": "bad", "text": "orphan"}),
            canonical(dict(record(s, 301), license="CC BY-SA 3.0")),
            canonical(dict(record(s, 302), text="字")),
            canonical(dict(record(s, 303), text="")),
        ]
        name = s + ".synthetic.json.gz"
        atomic(folder / name, gzip.compress(b"\n".join(batch) + b"\n", mtime=0))
        items.append(dict(id=s, revision="original-v1", file=name, sha256=filehash(folder / name)))
    return items
