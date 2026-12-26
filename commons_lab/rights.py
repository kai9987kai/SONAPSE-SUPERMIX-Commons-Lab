"""Local inclusion policy. Preserve lines and technical indentation for the predictor."""

import re
import unicodedata
from urllib.parse import urlsplit, parse_qsl, urlencode
from .core import CFG, require, sha

TERMS = ("license", "licence", "licenses", "licences", "license_url", "licence_url")
PERSON = re.compile(
    r"\b[\w.+-]{1,64}@[\w.-]{1,190}\.[a-zA-Z]{2,}\b|(?<!\d)\+?\d[\d ()-]{9,16}\d(?!\d)"
)
TAG = re.compile(r"<[^<>\n]{1,1024}>")
CODE = re.compile(r"(?m)^\s*(?:def |class |import |return |>>> |if .+:|[a-zA-Z_]\w*\s*=\s*)")


def strings(value):
    if isinstance(value, list):
        for v in value:
            yield from strings(v)
    elif isinstance(value, dict):
        yield from strings(value.get("name"))
    elif isinstance(value, str) and value.strip():
        yield value


def licence(value):
    key = value.casefold().strip()
    if key in ("public domain", "public-domain", "pd", "public domain mark 1.0"):
        return "PD"
    if re.fullmatch(
        r"(?:cc[- ]?0(?:[- ]1\.0)?|https?://creativecommons\.org/publicdomain/zero/1\.0/?)", key
    ):
        return "CC0-1.0"
    simple = re.fullmatch(r"cc[ -]by([ -]sa)?[ -]([1-4]\.0|2\.5)", key)
    link = re.fullmatch(
        r"(?:creative commons - attribution( share-alike)? - )?https?://creativecommons\.org/licenses/by(-sa)?/([1-4]\.0|2\.5)/?",
        key,
    )
    if link:
        require(
            not key.startswith("creative") or bool(link[1]) == bool(link[2]), "conflicting_terms"
        )
        return ("CC-BY-SA-" if link[2] else "CC-BY-") + link[3]
    require(simple, "unknown_terms")
    return ("CC-BY-SA-" if simple[1] else "CC-BY-") + simple[2]


def normalized_url(url):
    if not url:
        return ""
    u = urlsplit(url)
    if u.scheme.lower() not in ("http", "https") or not u.hostname:
        return ""
    params = sorted(
        (k, v)
        for k, v in parse_qsl(u.query, max_num_fields=128)
        if not k.casefold().startswith("utm_") and k != "fbclid"
    )
    return u.hostname.casefold().removeprefix("www.") + u.path.rstrip("/") + "?" + urlencode(params)


def quality(text):
    flags = []
    require(re.search(r"\w", TAG.sub("", text)), "markup_only")
    q = CFG["quality"]
    lines = [line.strip().casefold() for line in text.splitlines() if line.strip()]
    if len(lines) >= 5 and 1 - len(set(lines)) / len(lines) >= q["boilerplate"]:
        flags.append("boilerplate")
    if CODE.search(text):
        flags.append("code")
    if "\ufffd" in text or "\x00" in text:
        flags.append("suspect_encoding")
    if PERSON.search(text):
        flags.append("possible_personal")
    links = text.count("https://") + text.count("http://")
    if (links >= q["spam_links"] and 100 * links > len(text)) or re.search(
        r"(?i)\b(buy now|add to cart|limited time offer|order now|casino bonus)\b", text
    ):
        flags.append("commercial_or_link_spam")
    if len(text) < 300 and re.fullmatch(
        r"(?i)(?:\s|[|<>/-]|menu|home|next|previous|login|sign in|search|skip to content|back)+",
        text,
    ):
        flags.append("navigation")
    return flags


def adapt(obj, src, line, raw_digest):
    meta = obj.get("metadata") or {}
    require(isinstance(meta, dict), "bad_metadata")
    # OER uses author, PEP authors and a padded id, Review a top-level author.
    upstream = obj.get("id", meta.get("pep_number"))
    require(isinstance(upstream, (str, int)) and str(upstream).strip(), "missing_id")
    text = obj.get("text")
    require(isinstance(text, str) and text.strip(), "empty_text")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    data = text.encode("utf8")
    authors = list(
        dict.fromkeys(
            v.strip()
            for m in (obj, meta)
            for k in ("author", "authors")
            for v in strings(m.get(k))
            if v.strip().casefold() not in ("unknown", "n/a", "none")
        )
    )
    entries = [m[k] for m in (obj, meta) for k in TERMS if m.get(k) is not None]
    require(
        all(
            isinstance(x, str) or (isinstance(x, list) and all(isinstance(y, str) for y in x))
            for x in entries
        ),
        "ambiguous_terms",
    )
    raw = [v for x in entries for v in strings(x)]
    require(raw, "missing_terms")
    labels = {licence(s) for s in raw}
    require(len(labels) == 1, "conflicting_terms")
    label = labels.pop()
    url = next(strings(meta.get("url") or obj.get("url")), "")
    url_key = normalized_url(url)
    if label.startswith("CC-BY"):
        require(authors and url_key, "missing_attribution")
    flags = quality(text)
    for banned in ("commercial_or_link_spam", "navigation", "possible_personal"):
        require(banned not in flags, banned)
    title = next(strings(meta.get("title") or obj.get("title")), "")
    source = src["id"]
    content = sha(data)
    doc_id = source + ":" + sha(str(upstream).encode() + b"\0" + bytes.fromhex(content))
    return dict(
        id=doc_id,
        source_id=source,
        revision=src["revision"],
        upstream_id=str(upstream),
        file=src["file"],
        line=line,
        url=url,
        title=title,
        authors=authors,
        licence_raw=raw,
        licence_normalised=label,
        provenance=meta.get("provenance") or obj.get("provenance") or f"{src['file']}:{line}",
        content_sha256=content,
        raw_sha256=raw_digest,
        quality_flags=flags,
        changes="UTF-8, CRLF/CR to LF",
        size=len(data),
        text=text,
    )


def tokens(text):
    return re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold())
