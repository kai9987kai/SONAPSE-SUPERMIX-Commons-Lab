"""One bounded training thread. Browsers inspect committed states or request safe boundaries."""

import re
import secrets
import threading
import time
import traceback
from pathlib import Path

from .core import read, require
from .live import SCHEMA, Session, validate_settings, valid_pace


def run_id():
    return time.strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(4)


def directory(parent, name):
    require(
        isinstance(name, str) and re.fullmatch(r"[0-9]{8}-[0-9]{6}-[0-9a-f]{8}", name),
        "Use the live run ID printed by the server.",
    )
    folder = parent / name
    require(
        not folder.is_symlink() and folder.resolve().parent == parent.resolve(),
        "Invalid run directory.",
    )
    return folder


class Controller:
    """Control never touches a learner. Only the writer calls Session methods."""

    def __init__(self, data, parent, settings, pace=1500, start=False, resume=None):
        self.data = Path(data)
        self.parent = Path(parent)
        self.cv = threading.Condition()
        self.stop = False
        self.deadline = 0.0
        self.mode = "run" if start else "idle"
        self.pace = valid_pace(pace)
        self.phase = "loading"
        self.error = ""
        self.run = resume or run_id()
        self.resume = resume is not None
        if resume:
            settings = read(directory(self.parent, resume) / "live.json")["settings"]
        self.settings = validate_settings(settings)
        self.rows = []
        self.details = {}
        self.pending = None
        self.progress = 0
        self.version = 0
        self.weights = None
        self.thread = threading.Thread(target=self._worker, name="commons-trainer", daemon=False)
        self.thread.start()

    def _signal(self):
        self.version += 1
        self.cv.notify_all()

    def state(self, run="", after=0):
        with self.cv:
            offset = after if run == self.run and 0 <= after <= len(self.rows) else 0
            return dict(
                schema=SCHEMA,
                engine="torch",
                phase=self.phase,
                error=self.error,
                run=self.run,
                settings=self.settings,
                pace=self.pace,
                version=self.version,
                count=len(self.rows),
                after=offset,
                rows=self.rows[offset:],
                pending=self.pending,
                progress=self.progress,
                **self.details,
            )

    def snapshot(self, run, number):
        with self.cv:
            require(
                self.weights and run == self.run and number == len(self.rows) and number > 0,
                "Model changed. Pause and try saving again.",
            )
            return self.weights

    def action(self, body):
        with self.cv:
            require(
                isinstance(body, dict) and body.get("run") == self.run,
                "Refresh the current session.",
            )
            action = body.get("action")
            keys = {"run", "action"}
            if action == "new":
                keys.add("settings")
            if action == "pace":
                keys.add("pace")
            require(set(body) == keys, "Unexpected control fields.")
            require(not self.stop, "This server is stopping.")
            if action == "pace":
                self.pace = valid_pace(body["pace"])
            elif action == "new":
                require(self.phase in ("ready", "paused", "complete", "error"), "Pause first.")
                self.settings = validate_settings(body["settings"])
                self.run = run_id()
                self.resume = False
                self.error = ""
                self.mode = "run"
                self.phase = "loading"
                self.rows = []
                self.details = {}
                self.weights = self.pending = None
                self.progress = 0
            elif action in ("play", "step"):
                require(self.phase in ("ready", "paused"), "Run is not ready to advance.")
                self.mode = "step" if action == "step" else "run"
                self.phase = "running"
                self.deadline = time.monotonic() + 1800
            elif action == "pause":
                require(self.phase == "running", "Training is not running.")
                self.mode = "idle"
                self.phase = "pausing" if self.pending else "paused"
            else:
                raise ValueError("Unknown training action.")
            self._signal()
            return dict(run=self.run, phase=self.phase, version=self.version)

    def close(self):
        with self.cv:
            self.stop = True
            self._signal()
        self.thread.join()

    def _progress(self):
        with self.cv:
            self.progress += 1
            self._signal()

    def _publish(self, session):
        self.weights = session.package
        self.details = dict(
            namespace=session.manifest["namespace"],
            data_id=session.manifest["data_id"],
            identity=session.identity,
            policy=session.manifest["policy"],
            initial=session.main.first,
            initial_tensor=session.main.initial,
            sizes=session.pool.sizes,
            parameters=80544,
            width=96,
            sample=session.sample,
            seconds=session.elapsed["wall"],
            chain=session.chain.hexdigest(),
        )

    def _worker(self):
        session = None
        last = 0
        while True:
            with self.cv:
                self.cv.wait_for(
                    lambda: self.stop or self.phase == "loading" or self.mode != "idle"
                )
                if self.stop:
                    return
                creating = self.phase == "loading"
                if not creating:
                    delay = last + self.pace / 1000 - time.monotonic()
                    if self.mode != "step" and delay > 0:
                        self.cv.wait(timeout=delay)
                        continue
            try:
                if creating:
                    session = None
                    session = Session(
                        self.data,
                        directory(self.parent, self.run),
                        self.settings,
                        resume=self.resume,
                    )
                    with self.cv:
                        self._publish(session)
                        self.rows = list(session.trace)
                        if len(self.rows) == self.settings["blocks"]:
                            self.phase, self.mode = "complete", "idle"
                        elif self.mode == "run":
                            self.phase = "running"
                        else:
                            self.phase = "paused" if self.rows else "ready"
                        self.deadline = time.monotonic() + 1800
                        last = 0
                        self._signal()
                    continue
                with self.cv:
                    if self.stop or self.mode == "idle" or self.phase != "running":
                        continue
                    self.pending = session.next_draw()
                    self.progress = 0
                    self._signal()
                row = session.advance(self._progress)
                with self.cv:
                    self.rows.append(row)
                    self._publish(session)
                    self.pending = None
                    self.progress = 0
                    if len(self.rows) == self.settings["blocks"]:
                        self.phase, self.mode = "complete", "idle"
                    elif self.mode != "run" or time.monotonic() >= self.deadline:
                        self.phase, self.mode = "paused", "idle"
                    last = time.monotonic()
                    self._signal()
            except Exception as exc:
                traceback.print_exc()
                with self.cv:
                    self.phase, self.mode = "error", "idle"
                    self.pending, self.progress = None, 0
                    self.error = (
                        str(exc)
                        if isinstance(exc, ValueError)
                        else "The trainer stopped. See the local server log and resume the last checkpoint."
                    )
                    self._signal()
