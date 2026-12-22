"""Bound only the isolated optimizer IPC on Linux. No physical-worker signalling."""
from contextlib import contextmanager, suppress
import json
import os
import select
import signal
import subprocess
from time import monotonic

from experiments.x57_arch.kpls_protocol import MAX_ASKS

IDLE_SECONDS = 1800
SLOT_SECONDS = 7200


class OptimizerTimeout(TimeoutError):
    pass


@contextmanager
def service(entry, exe, log, init, progress, *, idle=IDLE_SECONDS, slot=SLOT_SECONDS):
    """An ask has one absolute deadline. Only a completed rejection resets the idle clock."""
    with log.open("ab") as stderr:
        child = subprocess.Popen([str(exe), "-B", "-u", str(entry), "--service"],
                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr,
                                 start_new_session=True, bufsize=0)
        incoming, outgoing = child.stdout.fileno(), child.stdin.fileno()
        pending = bytearray()

        def exchange(request, evaluation):
            start = monotonic()
            deadline = min(start+idle, start+slot)
            attempt = 1

            def wait(fd, events):
                poller = select.poll()
                poller.register(fd, events)
                left = deadline-monotonic()
                if left <= 0 or not poller.poll(max(1, int(left*1000))):
                    raise OptimizerTimeout(f"Seed {init['seed']} N{evaluation} ask {attempt} "
                                           f"timed out after {monotonic()-start:.1f}s. See {log}")

            data = memoryview((json.dumps(request, allow_nan=False)+"\n").encode())
            while data:
                wait(outgoing, select.POLLOUT)
                try:
                    written = os.write(outgoing, data)
                except BlockingIOError:
                    continue
                data = data[written:]
            while True:
                while b"\n" not in pending:
                    wait(incoming, select.POLLIN)
                    try:
                        part = os.read(incoming, 65536)
                    except BlockingIOError:
                        continue
                    if not part:
                        raise RuntimeError(f"Optimizer exited at N{evaluation}. See {log}")
                    pending.extend(part)
                line, _, rest = pending.partition(b"\n")
                pending[:] = rest
                response = json.loads(line)
                if not isinstance(response, dict) or "gate_attempt" not in response:
                    return response
                if (attempt > MAX_ASKS or response["gate_attempt"] != attempt or response["evaluation"] != evaluation
                        or request.get("ask") is not True):
                    raise RuntimeError(f"Invalid optimizer progress. See {log}")
                progress(response)

                attempt += 1
                deadline = min(monotonic()+idle, start+slot)

        try:
            os.set_blocking(incoming, False)
            os.set_blocking(outgoing, False)
            ready = exchange(init, 8)
            yield ready, exchange
            child.stdin.close()
            if child.wait(timeout=10):
                raise RuntimeError(f"Unclean optimizer exit. See {log}")
        finally:
            if child.poll() is None:
                # Only this service's private session. The physical worker is a
                # different child of the coordinator and never belongs to it.
                with suppress(ProcessLookupError):
                    os.killpg(child.pid, signal.SIGKILL)
                child.wait(timeout=10)
            child.stdin.close()
            child.stdout.close()
