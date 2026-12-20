"""One physical launch per durable task identity."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
from time import sleep

from ra_lsbo.x57_cold_worker import utc_now


@contextmanager
def locked(path):
    with path.open("a+b") as stream:
        stream.seek(0)
        if sys.platform == "win32":
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def read(path):
    return json.loads(path.read_bytes())


def write(path, data, *, raw=False):
    temporary = path.with_name(path.name + ".writing")
    with temporary.open("wb") as stream:
        stream.write(data if raw else (json.dumps(data, allow_nan=False) + "\n").encode())
        stream.flush()
        os.fsync(stream.fileno())
    for attempt in range(20):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 19:
                raise
            sleep(.05)


def execute(folder, mock=False):
    with locked(folder / "worker.lock"):
        started = folder / "started.json"
        if started.exists():
            return
        context = read(folder / "intent.json")
        write(started, dict(context, event="worker_started", pid=os.getpid(),
                            started_at_utc=utc_now(), charged=True))
        request, response = folder / "request.json", folder / "response.json"
        if mock:
            write(response, {"status": "test_response"})
            return
        import run_x57_energy_stop_worker as physical

        sys.argv = [physical.__file__, str(request), str(response)]
        physical.main()
        # The frozen worker atomically renames the response after writing it.
        with response.open("r+b") as stream:
            os.fsync(stream.fileno())
