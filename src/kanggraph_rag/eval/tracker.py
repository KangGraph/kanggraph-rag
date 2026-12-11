"""One locked, fsynced JSONL journal per run; exports are disposable views."""

import json
import os
import threading
from datetime import UTC, datetime
from pathlib import Path

from kanggraph_rag.eval.io import canonical


class Tracker:
    def __init__(self, path: Path):
        self.path = path
        self.events = []
        # Appends arrive from a caption pool's threads: one lock keeps ``seq`` unique and each
        # line whole, so a resumed journal still validates and no line is interleaved.
        self._lock = threading.Lock()

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.path.open("a+b")
        try:
            self.stream.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(self.stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(self.stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            self.stream.close()
            raise RuntimeError("run tracker is locked by another writer") from error
        try:
            self._read()
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def _read(self):
        self.stream.seek(0)
        data = self.stream.read()
        offset = 0
        for line in data.splitlines(keepends=True):
            try:
                event = json.loads(line)
                if not isinstance(event, dict) or event.get("seq") != len(self.events):
                    raise ValueError("invalid tracker event/sequence")
                if not isinstance(event.get("event"), str):
                    raise ValueError("missing tracker event type")
            except (json.JSONDecodeError, UnicodeDecodeError):
                if not line.endswith(b"\n") and offset + len(line) == len(data):
                    self.stream.seek(offset)
                    self.stream.truncate()
                    self.stream.flush()
                    os.fsync(self.stream.fileno())
                    break
                raise ValueError("corrupt tracker: invalid complete line") from None
            self.events.append(event)
            offset += len(line)
            if not line.endswith(b"\n"):
                self.stream.seek(0, 2)
                self.stream.write(b"\n")
                self.stream.flush()
                os.fsync(self.stream.fileno())

    def append(self, event, sample_id=None, **data):
        with self._lock:
            row = {
                "seq": len(self.events),
                "time": datetime.now(UTC).isoformat(),
                "event": event,
                "sample_id": sample_id,
                "data": data,
            }
            encoded = (canonical(row) + "\n").encode()
            self.stream.seek(0, 2)
            self.stream.write(encoded)
            self.stream.flush()
            os.fsync(self.stream.fileno())
            self.events.append(row)
            return row

    def last(self, event, sample_id=None):
        return next(
            (
                r
                for r in reversed(self.events)
                if r["event"] == event and r["sample_id"] == sample_id
            ),
            None,
        )

    def __exit__(self, *_):
        self.stream.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(self.stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(self.stream.fileno(), fcntl.LOCK_UN)
        self.stream.close()
