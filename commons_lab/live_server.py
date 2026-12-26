"""Loopback-only lab. No filesystem browser, user-defined paths or remote data calls."""

from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
from urllib.parse import parse_qs, urlsplit
import webbrowser

from .core import ROOT, canonical, require
from .live import validate_settings, valid_pace
from .live_controller import Controller


@contextmanager
def exclusive(parent):
    """An OS lock is released automatically on a crash, unlike a PID sentinel."""
    parent.mkdir(parents=True, exist_ok=True)
    with (parent / ".writer.lock").open("a+b") as f:
        try:
            if os.name == "nt":
                import msvcrt

                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError("Another live writer is using this output folder.") from exc
        yield


def local_page(page, key):
    require(
        page.count(b"connect-src 'none'") == 1
        and page.count(b'<html lang="en">') == 1
        and b'id="live-worker"' in page,
        "Rebuild the lab with python tools/build.py --from-demo.",
    )
    return page.replace(b"connect-src 'none'", b"connect-src 'self'").replace(
        b'<html lang="en">', b'<html lang="en" data-local="' + key.encode("ascii") + b'">'
    )


def authorize(origin, host, headers, key, write=False, *, page=False):
    require(headers.get_all("Host", []) == [host], "Unknown host.")
    # Direct links from other apps are cross-site navigations. The shell is
    # frame-denied and read-only. Never grant this exception to an API request.
    navigation = (
        page
        and not write
        and headers.get("Sec-Fetch-Mode") == "navigate"
        and headers.get("Sec-Fetch-Dest") == "document"
    )
    require(
        headers.get("Origin", origin) == origin
        and (navigation or headers.get("Sec-Fetch-Site", "same-origin") in ("none", "same-origin")),
        "Unknown origin.",
    )
    if write:
        require(
            headers.get_all("Origin", []) == [origin]
            and headers.get("X-Commons-Control") == key
            and headers.get_content_type() == "application/json"
            and not headers.get("Transfer-Encoding")
            and len(headers.get_all("Content-Length", [])) == 1,
            "Use the local lab controls.",
        )


class Handler(BaseHTTPRequestHandler):
    timeout = 6

    def log_message(self, *args):
        pass

    def send(self, status, content=b"", mime="application/json", filename=None):
        try:
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.send_header("Referrer-Policy", "no-referrer")
            if filename:
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
            self.end_headers()
            self.wfile.write(content)
        except (ConnectionError, TimeoutError):
            pass

    def allowed(self, write=False):
        host = self.server.authority
        try:
            authorize(
                "http://" + host,
                host,
                self.headers,
                self.server.key,
                write,
                page=self.command == "GET" and self.path in ("/", "/index.html"),
            )
            return True
        except ValueError:
            self.send(403, canonical({"error": "Use this lab from its local address."}))
            return False

    def do_GET(self):
        if not self.allowed():
            return
        controller = self.server.controller
        if self.path in ("/", "/index.html"):
            return self.send(200, self.server.page, "text/html; charset=utf-8")
        if self.path == "/favicon.ico":
            return self.send(204)
        try:
            u = urlsplit(self.path)
            require(not (u.netloc or u.scheme or u.fragment), "Invalid request.")
            q = parse_qs(u.query, max_num_fields=2, strict_parsing=True)
            require(
                set(q) <= {"run", "after"} and all(len(v) == 1 for v in q.values()),
                "Invalid cursor.",
            )
            run = q.get("run", [""])[0]
            after = int(q.get("after", ["0"])[0])
            if u.path == "/api/live":
                return self.send(200, canonical(controller.state(run, after)))
            if u.path == "/api/model":
                return self.send(
                    200,
                    controller.snapshot(run, after),
                    "application/octet-stream",
                    f"live-{run}-{after}-int8.commons",
                )
        except (ValueError, TypeError):
            return self.send(
                400, canonical({"error": "Invalid cursor or model changed. Pause and retry."})
            )
        self.send(404)

    def do_POST(self):
        # Windows may reset a connection with unread request bytes before the
        # client sees its 403. Drain small bodies, including ordinary rejected
        # writes. Only authenticated JSON of at most 1 KiB can reach action().
        try:
            n = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            n = 0
        body = b""
        if 0 < n <= 4096 and not self.headers.get("Transfer-Encoding"):
            try:
                body = self.rfile.read(n)
            except (TimeoutError, ConnectionError):
                return self.send(400, canonical({"error": "Incomplete request."}))
        if not self.allowed(write=True):
            return
        if self.path != "/api/control":
            return self.send(404)
        try:
            require(0 < n <= 1024, "Invalid body length.")
            require(len(body) == n, "Truncated control.")
            result = self.server.controller.action(json.loads(body))
            self.send(200, canonical(result))
        except (ValueError, TypeError, OverflowError, RecursionError) as e:
            self.send(400, canonical({"error": str(e)[:180]}))


class LocalServer(ThreadingHTTPServer):
    allow_reuse_address = False
    daemon_threads = True

    def __init__(self, port, page):
        require(type(port) is int and 0 <= port <= 65535, "Use port 0–65535.")
        self.key = secrets.token_hex(24)
        self.page = local_page(page, self.key)
        super().__init__(("127.0.0.1", port), Handler)
        self.authority = f"127.0.0.1:{self.server_port}"


def resolve_data(args):
    from .stage import prepare

    if args.data is not None:
        root = args.data
    elif not args.fixture and Path("local/three").exists():
        root = Path("local/three")
    else:
        root = args.out / "fixture"
        if not root.exists():
            prepare(args.out / "inputs", root, fixture=True)
    require(
        (root / "audit.json").is_file(),
        "No prepared pack. Use --fixture or prepare --out local/three.",
    )
    return root


def launch(args):
    settings = validate_settings(
        dict(arm=args.arm, seed=args.seed, blocks=args.blocks, paired=args.paired)
    )
    pace = valid_pace(args.pace * 1000)
    page = (ROOT / "dist/Commons-Lab.html").read_bytes()
    with LocalServer(args.port, page) as server, exclusive(args.out):
        root = resolve_data(args)
        controller = Controller(root, args.out, settings, pace, args.start, args.resume)
        server.controller = controller
        url = f"http://{server.authority}/#live"
        try:
            print(
                f"Commons Lab · {url}\nLive run · {controller.run}\n"
                "Ctrl+C saves the current block and stops the server.",
                flush=True,
            )
            if args.open:
                webbrowser.open(url, new=2)
            server.serve_forever(poll_interval=0.2)
        except KeyboardInterrupt:
            pass
        finally:
            controller.close()
        return {"status": "closed", "run": controller.run, "blocks": len(controller.rows)}
