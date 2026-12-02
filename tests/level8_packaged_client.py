"""Black-box verification client for the packaged Level 8 service. Standard library only.

It imports no project module and performs NO Docker operation. The operator runs it inside a
disposable container, sent over standard input, for example:

    docker exec -i CONTAINER python -I -B - readiness --watch   < tests/level8_packaged_client.py
    docker run -i --entrypoint python IMAGE -I -B - observe-startup < tests/level8_packaged_client.py

Only ``shutdown-log`` runs outside a container: it reads captured ``docker logs`` text on stdin.

Modes (matrix rows of L8-4A-R2)
  readiness [--watch]   wait for /health and explanation readiness (B1b; --watch adds sampling)
  observe-startup       start the shipped command under an observer started first (B1a, B4)
  startup-failure       missing and tampered serving inputs must fail closed (B2, B3)
  api                   health, prediction, explanation, comparisons, validation (C1-C5)
  burst                 one burst of 20 explanations (D1)
  observe-shutdown [--stalled-upload]   observer-run shutdown with worker identity (D2a, D2b, D3)
  stall                 hold one incomplete upload open, for the shipped-container stop (D2c)
  processes             one snapshot of the server's process tree (B4)
  shutdown-log --exit-code N --duration SECONDS   judge a shipped-container stop (D2c)
  readonly              read-only filesystem and writable temporary location (D4)

Output is one JSON object on stdout. Exit status: 0 PASS, 1 FAIL, 2 usage or precondition,
3 NOT_VERIFIED. Only PASS exits 0. Reports hold fixed check names, statuses, codes and process
facts; response bodies, server logs and exception messages are never printed.

All payloads are fixed and synthetic. Expected values are the existing committed ones (the Level 8
image test); nothing here computes a new expected value or relaxes a rule.

Process observation limits: /proc is sampled. A process that starts and ends between two samples
is not seen, so sampling cannot show that no short-lived replacement worker ever existed. A PID
is identified together with its start time. A zombie has terminated but has NOT been reaped and
never satisfies cleanup. An identity absent from /proc has been reaped. This client signals only
the server it started, never the worker or resource tracker.
"""

from __future__ import annotations

import argparse
import ctypes
import errno
import hashlib
import http.client
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time

PASS, FAIL, NOT_VERIFIED, PRECONDITION = "PASS", "FAIL", "NOT_VERIFIED", "PRECONDITION"
EXIT = {PASS: 0, FAIL: 1, PRECONDITION: 2, NOT_VERIFIED: 3}

HOST, PORT = "127.0.0.1", 8000
APP_ROOT = "/srv/level8"
SERVER_ARGV = ["-m", "uvicorn", "level8_service:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1",
               "--timeout-graceful-shutdown", "5"]  # the image's entrypoint, after "python"

READINESS_SECONDS = 90.0
SHUTDOWN_SECONDS = 20.0
TRACKER_REAP_SECONDS = 10.0
STARTUP_FAILURE_SECONDS = 60.0
SAMPLE_INTERVAL = 0.02
SETTLE_SECONDS = 3.0
REQUEST_TIMEOUT = 10.0
MAX_RESPONSE_BYTES = 1 << 20
MAX_LOG_BYTES = 1 << 20
BURST = 20

VALID = {"weekly_km_to_date": 32.0, "sleep_hours_last_night": 7.0, "resting_hr_morning": 50.0,
         "soreness_score_evening": 4.0, "prior_injury": 0}
MODIFIED = dict(VALID, sleep_hours_last_night=6.0)
FEATURES = ["weekly_km_to_date", "sleep_hours_last_night", "resting_hr_morning", "soreness_score_evening",
            "prior_injury"]
GOLDEN_PROBABILITY = 0.49793776869773865
GOLDEN_LOGIT = -0.008249014616012573
GOLDEN_ATTRIBUTIONS = [-0.0034358110278844833, -0.3442489206790924, -0.09241339564323425,
                       -0.40909576416015625, -0.20982761681079865]
PARITY_TOLERANCE = 2e-6
THRESHOLD = 0.5

ARTIFACT_PINS = {
    "artifacts/v4/level6_preprocessor.json": "d59626ec299ed8389a43b41ba2d0a70b55d66652aede7792bf99d8e219a9caa9",
    "artifacts/v4/level6_selected_model.pt": "ad5d50467e39e809aa49f1a6778f270072e6ca09e8ea3baa22b28cd0c5bb9bfb",
    "artifacts/v4/level7_deploy_handoff.json": "e498bf697174c58e2c8fc341622c5f4deafc58fd4c8111b0adac6194be66a952",
}
MANIFEST = "serving-manifest.json"
SERVING_PINS = dict(ARTIFACT_PINS, **{
    MANIFEST: "a007e449a7728f632d63ba3709109997db88e0bfe52e35b7f4263d1fc4d2b12a"})
EXPECTED_HEALTH = {
    "status": "ok", "integrity_status": "passed", "device": "cpu", "selected_approach": "partial",
    "evidence_scope": "development_only",
    "model_notice": "Synthetic educational feature experiment, not a validated coaching system.",
    "inherited_v1_preprocessing_limitation":
        "The historical v1 process used development-wide mean imputation before splitting; Level 6 does not "
        "claim the full inherited history is leakage-free.",
}
CLEANUP_UNCONFIRMED_TEXT = "termination could not be confirmed"
SHUTDOWN_COMPLETE_TEXT = "Application shutdown complete"


class Precondition(Exception):
    pass


class Checks:
    """Named boolean checks. An empty set is never a pass."""

    def __init__(self):
        self.rows: list = []

    def add(self, name: str, ok: object) -> bool:
        self.rows.append({"check": name, "ok": ok is True})
        return ok is True

    def status(self) -> str:
        return PASS if self.rows and all(r["ok"] for r in self.rows) else FAIL


def result(status: str, **details) -> dict:
    return dict({"status": status}, **details)


# ------------------------------------------------------------------------------- HTTP
def request(method: str, path: str, body: bytes | None = None, headers: dict | None = None,
            timeout: float = REQUEST_TIMEOUT) -> tuple:
    """(status, lower-cased headers, body bytes). Bounded; no proxy, no redirect following."""
    deadline = time.monotonic() + timeout
    connection = http.client.HTTPConnection(HOST, PORT, timeout=timeout)
    try:
        connection.request(method, path, body=body, headers=headers or {})
        response = connection.getresponse()
        chunks, total = [], 0
        while True:
            if time.monotonic() > deadline:
                raise TimeoutError()
            chunk = response.read1(65536)
            if not chunk:
                break
            total += len(chunk)
            if total > MAX_RESPONSE_BYTES:
                raise ValueError("response over bound")
            chunks.append(chunk)
        return response.status, {k.lower(): v for k, v in response.getheaders()}, b"".join(chunks)
    finally:
        connection.close()


def parse(body: bytes) -> object:
    def reject(_):
        raise ValueError("non-finite constant")

    return json.loads(body.decode("utf-8"), parse_constant=reject)


def post(path: str, payload: object, content_type: str = "application/json") -> tuple:
    raw = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
    return request("POST", path, raw, {"Content-Type": content_type})


def error_code(body: bytes) -> str | None:
    try:
        code = parse(body)["error"]["code"]
    except Exception:
        return None
    return code if isinstance(code, str) and len(code) < 64 else None


def wait_ready(deadline: float, sample=None) -> dict:
    """Health 200, then one explanation 200. Only 'unavailable' (not ready) is retried."""
    started = time.monotonic()
    healthy_after = None
    attempts = 0
    while time.monotonic() < deadline:
        if sample:
            sample()
        try:
            if healthy_after is None:
                if request("GET", "/health", timeout=3.0)[0] == 200:
                    healthy_after = time.monotonic() - started
                else:
                    return result(FAIL, reason="health_unexpected_status")
            else:
                attempts += 1
                status, _, body = post("/v1/explanations", VALID)
                if status == 200:
                    return result(PASS, health_after_s=round(healthy_after, 3),
                                  ready_after_s=round(time.monotonic() - started, 3), explanation_attempts=attempts)
                if not (status == 503 and error_code(body) == "explanation_unavailable"):
                    return result(FAIL, reason="unexpected_readiness_response", http_status=status,
                                  code=error_code(body))
        except (ConnectionError, TimeoutError, http.client.HTTPException, OSError):
            if healthy_after is not None:
                return result(FAIL, reason="connection_lost_after_health")
        pause = time.monotonic() + 0.2
        while time.monotonic() < min(pause, deadline):
            if sample:
                sample()
            time.sleep(SAMPLE_INTERVAL)
    return result(FAIL, reason="not_ready_within_window", health_seen=healthy_after is not None)


# ------------------------------------------------------------------------------ processes
def read_process(pid: int) -> dict | None:
    """{'pid','ppid','state','start','argv'} or None if the PID is no longer in /proc."""
    try:
        with open("/proc/%d/stat" % pid, "rb") as handle:
            fields = handle.read(4096).decode("ascii", "replace").rsplit(")", 1)[1].split()
        with open("/proc/%d/cmdline" % pid, "rb") as handle:
            argv = handle.read(65536).decode("utf-8", "replace").split("\x00")
        return {"pid": pid, "state": fields[0], "ppid": int(fields[1]), "start": int(fields[19]),
                "argv": [a for a in argv if a]}
    except (OSError, IndexError, ValueError):
        return None


def process_table() -> dict:
    table = {}
    for entry in os.listdir("/proc"):
        if entry.isdigit():
            info = read_process(int(entry))
            if info:
                table[info["pid"]] = info
    return table


def is_server_command(argv: list) -> bool:
    return bool(argv) and os.path.basename(argv[0]).startswith("python") and "uvicorn" in argv \
        and "level8_service:app" in argv


SPAWN_CODE = re.compile(r"from multiprocessing\.spawn import spawn_main; spawn_main\([A-Za-z0-9_=, ]*\)")
TRACKER_CODE = re.compile(r"from multiprocessing\.resource_tracker import main;\s*main\(\d+\)")


def interpreter_code(argv: list):
    """(code, rest) of an interpreter ``-c CODE`` command line, or None. Any other command line carries
    no worker or tracker identity."""
    if not argv or not os.path.basename(argv[0]).startswith("python") or "-c" not in argv[1:]:
        return None
    index = argv.index("-c", 1)
    return (argv[index + 1], argv[index + 2:]) if index + 1 < len(argv) else None


def classify(argv: list) -> str:
    """Identity from the structure of the command line, never from words appearing anywhere in it. A
    look-alike is 'unclassified', which cannot satisfy a worker or tracker assertion."""
    parsed = interpreter_code(argv)
    if parsed is not None:
        code, rest = parsed
        if SPAWN_CODE.fullmatch(code) and rest == ["--multiprocessing-fork"]:
            return "worker"
        if TRACKER_CODE.fullmatch(code) and not rest:
            return "resource_tracker"
    if is_server_command(argv):
        return "forked_not_yet_executed"
    return "unclassified"


def find_server(table: dict) -> int:
    """The one server process: a server command whose parent is not also one."""
    found = [p for p, i in table.items() if is_server_command(i["argv"])
             and not is_server_command(table.get(i["ppid"], {}).get("argv", []))]
    if len(found) != 1:
        raise Precondition("expected exactly one server process, found %d" % len(found))
    return found[0]


def single_worker_verdict(workers: int, extra_servers: int, unclassified: int, samples: int) -> str:
    """FAIL: not exactly one confirmed worker, or an additional server. NOT_VERIFIED: nothing was sampled,
    or something was seen that cannot be shown not to be a worker. Otherwise PASS."""
    if workers != 1 or extra_servers:
        return FAIL
    if samples == 0 or unclassified:
        return NOT_VERIFIED
    return PASS


class Observer:
    """Cumulative record of every sampled descendant of one server, keyed by (pid, start time)."""

    def __init__(self, server_pid: int):
        self.server_pid = server_pid
        self.seen: dict = {}
        self.samples = 0
        self.largest_gap = 0.0
        self.extra_servers = 0
        self._last = None

    def sample(self) -> None:
        now = time.monotonic()
        if self._last is not None:
            self.largest_gap = max(self.largest_gap, now - self._last)
        self._last = now
        table = process_table()
        self.samples += 1
        servers = [p for p, i in table.items() if is_server_command(i["argv"])
                   and not is_server_command(table.get(i["ppid"], {}).get("argv", []))]
        self.extra_servers = max(self.extra_servers, len([p for p in servers if p != self.server_pid]))
        family, grew = {self.server_pid} | {pid for pid, _ in self.seen}, True
        while grew:
            grew = False
            for pid, info in table.items():
                if pid not in family and info["ppid"] in family:
                    family.add(pid)
                    grew = True
        for pid in family - {self.server_pid}:
            info = table.get(pid)
            if info is None:
                continue
            key = (pid, info["start"])
            if info["ppid"] not in family and key not in self.seen:
                continue
            # Only a direct child of the server can be a worker or tracker. A deeper process (for
            # example a helper the worker forks, which shows the worker's command line until it
            # executes) is recorded separately so it is not mistaken for a replacement worker.
            if info["ppid"] == self.server_pid:
                if self.seen.get(key) in (None, "unclassified", "forked_not_yet_executed"):
                    self.seen[key] = classify(info["argv"])
            elif key not in self.seen:
                self.seen[key] = "deeper_descendant"

    def identities(self, kind: str) -> list:
        return sorted(key for key, value in self.seen.items() if value == kind)

    def summary(self) -> dict:
        return {
            "workers_seen": [{"pid": p, "start_ticks": s} for p, s in self.identities("worker")],
            "resource_trackers_seen": [{"pid": p, "start_ticks": s} for p, s in self.identities("resource_tracker")],
            "unclassified_seen": len(self.identities("unclassified"))
            + len(self.identities("forked_not_yet_executed")),
            "deeper_descendants_seen": len(self.identities("deeper_descendant")),
            "additional_server_processes": self.extra_servers,
            "samples": self.samples, "sample_interval_s": SAMPLE_INTERVAL,
            "largest_sample_gap_s": round(self.largest_gap, 3),
            "limitation": "processes living between two samples are not seen",
        }

    def single_worker_status(self) -> str:
        return single_worker_verdict(len(self.identities("worker")), self.extra_servers,
                                     self.summary()["unclassified_seen"], self.samples)


def presence(identity: tuple) -> str:
    """'reaped' (identity absent from /proc), 'zombie' (terminated, not reaped) or 'alive'."""
    info = read_process(identity[0])
    if info is None or info["start"] != identity[1]:
        return "reaped"
    return "zombie" if info["state"] in ("Z", "X") else "alive"


def describe_wait_status(status: int) -> dict:
    if os.WIFSIGNALED(status):
        return {"ended_by": "signal", "signal": int(os.WTERMSIG(status))}
    return {"ended_by": "exit", "exit_code": os.WEXITSTATUS(status)}


# ---------------------------------------------------------------- observer-run server
def become_subreaper() -> bool:
    """Orphaned descendants are then re-parented to this process, which can reap them and see how
    they ended. Returns False if the kernel refuses."""
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        return libc.prctl(36, 1, 0, 0, 0) == 0  # PR_SET_CHILD_SUBREAPER
    except (OSError, AttributeError):
        return False


class ObservedServer:
    """The shipped server command as a child of this observer. All reaping goes through
    ``reap`` so that every exit status this process receives is recorded."""

    def __init__(self, extra_env: dict | None = None):
        if not sys.platform.startswith("linux"):
            raise Precondition("Linux is required")
        if port_accepting():
            raise Precondition("the port is already in use")
        if not become_subreaper():
            raise Precondition("cannot become a child subreaper")
        self.log = tempfile.NamedTemporaryFile(prefix="server-", suffix=".log", delete=False)
        self.reaped: dict = {}
        self.process = subprocess.Popen([sys.executable, *SERVER_ARGV], cwd=APP_ROOT, stdout=self.log,
                                        stderr=subprocess.STDOUT, env=dict(os.environ, **(extra_env or {})))
        self.observer = Observer(self.process.pid)

    def reap(self) -> None:
        while True:
            try:
                pid, status = os.waitpid(-1, os.WNOHANG)
            except ChildProcessError:
                return
            if pid == 0:
                return
            self.reaped[pid] = describe_wait_status(status)
            if pid == self.process.pid:
                self.process.returncode = -status if os.WIFSIGNALED(status) else os.WEXITSTATUS(status)

    def exited(self) -> bool:
        return self.process.pid in self.reaped

    def log_text(self) -> str:
        with open(self.log.name, "rb") as handle:
            return handle.read(MAX_LOG_BYTES).decode("utf-8", "replace")

    def destroy(self) -> None:
        """Last-resort cleanup of the server this object started; never counts toward a pass."""
        if not self.exited():
            try:
                os.kill(self.process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            end = time.monotonic() + 5.0
            while time.monotonic() < end and not self.exited():
                self.reap()
                time.sleep(SAMPLE_INTERVAL)
        self.log.close()
        os.unlink(self.log.name)


def port_accepting() -> bool:
    try:
        with socket.create_connection((HOST, PORT), timeout=0.5):
            return True
    except OSError:
        return False


def log_checks(checks: Checks, text: str) -> None:
    checks.add("application_shutdown_complete_logged", SHUTDOWN_COMPLETE_TEXT in text)
    checks.add("no_unconfirmed_cleanup_logged", CLEANUP_UNCONFIRMED_TEXT not in text)
    checks.add("no_traceback_logged", "Traceback" not in text)


def open_stalled_upload() -> socket.socket:
    """An accepted comparison request whose declared body never finishes arriving."""
    connection = socket.create_connection((HOST, PORT), timeout=5.0)
    connection.sendall(b"POST /v1/comparisons HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                       b"Content-Type: application/json\r\nContent-Length: 2000\r\n\r\n{\"original\": ")
    return connection


def mode_observe_startup(_args) -> dict:
    server = ObservedServer()  # the sampling loop starts immediately after the launch
    try:
        deadline = time.monotonic() + READINESS_SECONDS
        sampler_stop = threading.Event()

        def background():
            while not sampler_stop.is_set():
                server.observer.sample()
                time.sleep(SAMPLE_INTERVAL)

        thread = threading.Thread(target=background, daemon=True)
        thread.start()  # one sampler only, so slow requests do not stop the sampling
        try:
            ready = wait_ready(deadline)
            time.sleep(SETTLE_SECONDS)
        finally:
            sampler_stop.set()
            thread.join(5.0)
        server.reap()
        summary = server.observer.summary()
        single = server.observer.single_worker_status()
        if ready["status"] != PASS or server.exited() or single == FAIL:
            status = FAIL
        else:
            status = single
        return result(status, readiness=ready, server_still_running=not server.exited(), processes=summary,
                      note="a replacement worker fails this gate even if readiness arrives within 90 s; "
                           "this observer changes the server's parent, so it does not replace the shipped check")
    finally:
        server.destroy()


def judge_shutdown(facts: dict, checks: Checks) -> tuple:
    """(status, unverified reasons, termination evidence). Pure: every input is an observation. FAIL is a
    demonstrated contract violation; NOT_VERIFIED is insufficient observation; neither is a PASS."""
    unverified, evidence = [], None
    workers, final, reaped = facts["workers"], facts["final"], facts["reaped_here"]
    if not checks.add("exactly_one_worker_identified", len(workers) == 1):
        return FAIL, unverified, evidence
    worker = workers[0]
    recomputed = single_worker_verdict(len(workers), facts["extra_servers"], facts["unclassified_seen"], facts["samples"])
    checks.add("single_worker_status_consistent_with_observations", facts["single_worker_status"] == recomputed)
    checks.add("single_worker_status_not_fail", recomputed != FAIL)
    if recomputed == NOT_VERIFIED:
        unverified.append("single_worker_status")
    checks.add("worker_alive_before_signal", facts["alive_before_signal"] is True)
    checks.add("server_exited_within_window", facts["server_exit_after"] is not None)
    checks.add("server_ended_normally_or_by_the_sent_sigterm", facts["server_end"] in (
        {"ended_by": "exit", "exit_code": 0}, {"ended_by": "signal", "signal": int(signal.SIGTERM)}))
    checks.add("worker_reaped_not_merely_zombie", final[worker] == "reaped")
    # Termination evidence: the worker's own wait status (the observer reaped it once orphaned) or the
    # absence of its (pid, start time) identity after it was seen alive. Being reaped by the observer is
    # evidence of termination, not a failure.
    if final[worker] == "reaped" and worker[0] in reaped:
        evidence = "observer_wait_status"
    elif final[worker] == "reaped" and facts["alive_before_signal"] is True:
        evidence = "identity_absent_after_seen_alive"
    checks.add("worker_termination_evidenced", evidence is not None)
    for index, tracker in enumerate(facts["trackers"]):
        checks.add("resource_tracker_%d_reaped" % index, final[tracker] == "reaped")
    checks.add("every_other_observed_descendant_reaped", all(final[i] == "reaped" for i in facts["others"]))
    if facts["post_signal_samples"] == 0:
        unverified.append("no_observation_after_signal")
    if facts["log_text"] is not None:
        log_checks(checks, facts["log_text"])
    if not all(row["ok"] for row in checks.rows):
        return FAIL, unverified, evidence
    return (NOT_VERIFIED if unverified else PASS), unverified, evidence


def mode_observe_shutdown(args) -> dict:
    server = ObservedServer()
    stalled = None
    try:
        ready = wait_ready(time.monotonic() + READINESS_SECONDS, server.observer.sample)
        if ready["status"] != PASS:
            return result(FAIL, reason="not_ready", readiness=ready)
        server.observer.sample()
        server.reap()
        workers = server.observer.identities("worker")
        trackers = server.observer.identities("resource_tracker")
        if len(workers) != 1:
            checks = Checks()
            checks.add("exactly_one_worker_identified", False)
            return result(FAIL, checks=checks.rows, processes=server.observer.summary())
        worker = workers[0]
        alive_before = presence(worker) == "alive"
        if args.stalled_upload:
            stalled = open_stalled_upload()
            time.sleep(1.0)
        signalled = time.monotonic()
        os.kill(server.process.pid, signal.SIGTERM)  # the only signal sent, and only to the server
        timeline, last, server_exit_after, post_samples = [], None, None, 0
        while time.monotonic() < signalled + SHUTDOWN_SECONDS:
            server.observer.sample()
            post_samples += 1
            state = presence(worker)
            server.reap()
            if state != last:
                timeline.append({"t_s": round(time.monotonic() - signalled, 3), "worker": state})
                last = state
            if server.exited():
                server_exit_after = time.monotonic() - signalled
                break
            time.sleep(SAMPLE_INTERVAL)
        end = time.monotonic() + TRACKER_REAP_SECONDS
        others = [i for i in server.observer.seen if i != worker and i not in trackers]
        while time.monotonic() < end:
            server.reap()
            if server.exited() and all(presence(i) == "reaped" for i in [worker, *trackers, *others]):
                break
            time.sleep(SAMPLE_INTERVAL)
        final = {i: presence(i) for i in [worker, *trackers, *others]}
        server_end = server.reaped.get(server.process.pid)
        facts = {"workers": workers, "trackers": trackers, "others": others, "final": final, "reaped_here": dict(server.reaped),
                 "alive_before_signal": alive_before, "post_signal_samples": post_samples, "server_exit_after": server_exit_after,
                 "server_end": server_end, "extra_servers": server.observer.extra_servers,
                 "unclassified_seen": server.observer.summary()["unclassified_seen"], "samples": server.observer.samples,
                 "single_worker_status": server.observer.single_worker_status(), "log_text": server.log_text()}
        checks = Checks()
        status, unverified, evidence = judge_shutdown(facts, checks)
        return result(
            status, checks=checks.rows, unverified=unverified, stalled_upload=bool(args.stalled_upload),
            worker={"pid": worker[0], "start_ticks": worker[1], "final": final[worker], "timeline": timeline,
                    "reaped_by": "observer (orphaned)" if worker[0] in server.reaped else
                    ("server" if final[worker] == "reaped" else "not reaped"),
                    "termination_evidence": evidence,
                    "exit_status": server.reaped.get(worker[0], "not observable: reaped by the server"),
                    "graceful_or_forced": "NOT ESTABLISHED by process observation"},
            resource_trackers=[{"pid": p, "start_ticks": s, "final": final[(p, s)],
                                "exit_status_if_reaped_here": server.reaped.get(p)} for p, s in trackers],
            server={"exit": server_end, "seconds_after_sigterm":
                    None if server_exit_after is None else round(server_exit_after, 3)},
            processes=server.observer.summary(),
            note="application-level cleanup confirmation is checked separately by the in-image tests")
    finally:
        if stalled is not None:
            stalled.close()
        server.destroy()


def mode_readiness(args) -> dict:
    if not args.watch:
        return wait_ready(time.monotonic() + READINESS_SECONDS)
    observer = Observer(find_server(process_table()))
    stop = threading.Event()

    def background():
        while not stop.is_set():
            observer.sample()
            time.sleep(SAMPLE_INTERVAL)

    thread = threading.Thread(target=background, daemon=True)
    thread.start()
    try:
        ready = wait_ready(time.monotonic() + READINESS_SECONDS)
        time.sleep(SETTLE_SECONDS)
    finally:
        stop.set()
        thread.join(5.0)
    single = observer.single_worker_status()
    status = FAIL if ready["status"] != PASS or single == FAIL else single
    return result(status, readiness=ready, processes=observer.summary(),
                  note="sampling attached after the container started; earlier processes cannot be seen")


def mode_processes(_args) -> dict:
    observer = Observer(find_server(process_table()))
    observer.sample()
    status = observer.single_worker_status()
    return result(status, server_pid=observer.server_pid, processes=observer.summary(),
                  note="one snapshot; shows process layout, not readiness")


def mode_stall(_args) -> dict:
    connection = open_stalled_upload()
    connection.settimeout(40.0)
    started = time.monotonic()
    try:
        data = connection.recv(256)
        ended = "response_received" if data else "closed_by_server"
    except socket.timeout:
        ended = "still_open_after_40s"
    except OSError:
        ended = "connection_reset"
    finally:
        connection.close()
    return result(NOT_VERIFIED, held_s=round(time.monotonic() - started, 3), ended=ended,
                  note="a helper only; judge the stop with shutdown-log")


def judge_shutdown_log(text: str, exit_code: int, duration: float) -> dict:
    checks = Checks()
    checks.add("stopped_before_the_20s_timeout", 0 <= duration < SHUTDOWN_SECONDS)
    checks.add("exit_status_is_not_a_forced_kill", exit_code in (0, 143))
    log_checks(checks, text)
    return result(checks.status(), checks=checks.rows, exit_code=exit_code, duration_s=duration,
                  note="container exit is not evidence that the worker terminated or was reaped; "
                       "see observe-shutdown")


def mode_shutdown_log(args) -> dict:
    data = sys.stdin.buffer.read(MAX_LOG_BYTES + 1)
    if not data or len(data) > MAX_LOG_BYTES:
        raise Precondition("the log on standard input is empty or over its bound")
    return judge_shutdown_log(data.decode("utf-8", "replace"), args.exit_code, args.duration)


# -------------------------------------------------------------------------------- API
def attributions(body: dict) -> list:
    if [a["feature"] for a in body["attributions"]] != FEATURES:
        raise ValueError("feature order")
    return [a["attribution"] for a in body["attributions"]]


def ok_json(checks: Checks, name: str, response: tuple, no_store: bool = True) -> dict | None:
    status, headers, body = response
    if not checks.add(name + "_http_200", status == 200):
        return None
    if no_store:
        checks.add(name + "_cache_control_no_store", headers.get("cache-control") == "no-store")
    return parse(body)


def check_health_and_predict(checks: Checks):
    health = ok_json(checks, "health", request("GET", "/health"), no_store=False)
    checks.add("health_body_exact", health == EXPECTED_HEALTH)
    predict = ok_json(checks, "predict", post("/predict", VALID), no_store=False)
    if predict is not None:
        checks.add("predict_exact_golden_probability", predict["probability"] == GOLDEN_PROBABILITY)
        checks.add("predict_contract", predict == {
            "probability": GOLDEN_PROBABILITY, "decision": 0, "threshold": THRESHOLD, "device": "cpu",
            "selected_approach": "partial"})
    return predict


def check_explanation(checks: Checks, name: str, payload: dict):
    body = ok_json(checks, name, post("/v1/explanations", payload))
    if body is None:
        return None
    checks.add(name + "_schema_version", body["schema_version"] == "explanation.v1")
    complete = body["completeness"]
    checks.add(name + "_completeness_within_allowed", abs(complete["residual"]) <= complete["allowed_residual"])
    checks.add(name + "_artifact_identity", body["model"]["artifact_sha256"] == ARTIFACT_PINS)
    return body


def check_comparison(checks: Checks, name: str, original: dict, modified: dict):
    body = ok_json(checks, name, post("/v1/comparisons", {"original": original, "modified": modified}))
    if body is not None:
        checks.add(name + "_schema_version", body["schema_version"] == "comparison.v1")
        checks.add(name + "_feature_order", [r["feature"] for r in body["features"]] == FEATURES)
    return body


def validation_cases(checks: Checks) -> None:
    canary = "CANARY-7f3a91"
    number = "19.123456"
    pair = json.dumps({"original": VALID, "modified": VALID}).encode()
    cases = [
        ("media_type", pair, "text/plain", 415, "unsupported_media_type"),
        ("too_large", b'{"' + canary.encode() + b'": "' + b"x" * 5000 + b'"}', "application/json", 413,
         "comparison_request_too_large"),
        ("duplicate_key", b'{"%s": 1, "%s": 2}' % (canary.encode(), canary.encode()), "application/json", 422,
         "duplicate_json_key"),
        ("malformed", b'{"' + canary.encode(), "application/json", 422, "malformed_comparison_json"),
        ("non_finite", b'{"' + canary.encode() + b'": NaN}', "application/json", 422,
         "malformed_comparison_json"),
        ("unknown_field", {"original": dict(VALID, **{canary: canary}), "modified": VALID}, "application/json",
         422, "invalid_comparison_request"),
        ("invalid_value", {"original": VALID, "modified": dict(VALID, prior_injury=canary)}, "application/json",
         422, "invalid_comparison_request"),
        ("outside_domain", {"original": VALID, "modified": dict(VALID, weekly_km_to_date=float(number))},
         "application/json", 422, "outside_explanation_domain"),
    ]
    for name, payload, content_type, status, code in cases:
        got, headers, body = post("/v1/comparisons", payload, content_type)
        seen = body.decode("utf-8", "replace") + json.dumps(headers)
        checks.add("comparison_%s_status_and_code" % name, got == status and error_code(body) == code)
        checks.add("comparison_%s_no_store" % name, headers.get("cache-control") == "no-store")
        checks.add("comparison_%s_no_echo" % name, canary not in seen and number not in seen)
    for name, bad in (("empty", {}), ("float_injury", dict(VALID, prior_injury=0.5)),
                      ("over_range", dict(VALID, weekly_km_to_date=201.0))):
        new, old = post("/v1/explanations", bad), post("/predict", bad)
        checks.add("explanation_validation_matches_predict_" + name,
                   new[0] == old[0] == 422 and parse(new[2]) == parse(old[2]))
    status, headers, body = post("/v1/explanations", dict(VALID, weekly_km_to_date=19.0))
    checks.add("explanation_outside_domain", status == 422 and error_code(body) == "outside_explanation_domain"
               and headers.get("cache-control") == "no-store" and b"19.0" not in body)


def mode_api(_args) -> dict:
    ready = wait_ready(time.monotonic() + READINESS_SECONDS)
    if ready["status"] != PASS:
        return result(FAIL, reason="not_ready", readiness=ready)
    checks = Checks()
    predict = check_health_and_predict(checks)
    first = check_explanation(checks, "explanation", VALID)
    if first is not None:
        checks.add("explanation_exact_golden_probability",
                   first["prediction"]["probability"] == GOLDEN_PROBABILITY)
        checks.add("explanation_exact_golden_logit", first["prediction"]["logit"] == GOLDEN_LOGIT)
        checks.add("explanation_exact_golden_attributions", attributions(first) == GOLDEN_ATTRIBUTIONS)
        checks.add("explanation_prediction_parity", predict is not None and abs(
            first["prediction"]["probability"] - predict["probability"]) <= PARITY_TOLERANCE)
    identical = check_comparison(checks, "identical", VALID, VALID)
    if identical is not None:
        checks.add("identical_zero_logit_difference", identical["differences"]["logit"] == 0.0)
        checks.add("identical_empty_ranking", identical["ranking"] == [])
        for side in ("original", "modified"):
            checks.add("identical_%s_golden_attributions" % side,
                       [r["attribution"][side] for r in identical["features"]] == GOLDEN_ATTRIBUTIONS)
    second = check_explanation(checks, "modified_explanation", MODIFIED)
    distinct = check_comparison(checks, "distinct", VALID, MODIFIED)
    if distinct is not None:
        checks.add("distinct_only_sleep_changed",
                   distinct["differences"]["changed_features"] == ["sleep_hours_last_night"])
        checks.add("distinct_original_golden_probability",
                   distinct["original"]["prediction"]["probability"] == GOLDEN_PROBABILITY)
        for side, alone in (("original", first), ("modified", second)):
            checks.add("distinct_%s_matches_separate_explanation" % side, alone is not None and [
                r["attribution"][side] for r in distinct["features"]] == attributions(alone)
                and distinct[side]["prediction"]["logit"] == alone["prediction"]["logit"])
    validation_cases(checks)
    return result(checks.status(), checks=checks.rows,
                  note="full response-schema validation is done by the in-image tests, not here")


# ------------------------------------------------------------------------------ overload
def judge_burst(outcomes: list, recovered: bool) -> str:
    """``outcomes`` holds (status, code, retry_after). No expected overload means NOT_VERIFIED."""
    def allowed(item):
        status, code, retry = item
        return (status == 200
                or (status == 503 and code == "explanation_overloaded" and retry == "1")
                or (status == 504 and code == "explanation_deadline_exceeded"))

    if len(outcomes) != BURST or not all(allowed(o) for o in outcomes) or not recovered:
        return FAIL
    if not any(o[0] == 503 for o in outcomes):
        return NOT_VERIFIED
    return PASS


def judge_burst_identity(before: dict | None, after: dict | None) -> tuple:
    """Bind one burst to one server and one worker. Each side is {"server": (pid, start), "workers":
    [(pid, start)], "single": status}, observed in this execution. Missing evidence is NOT_VERIFIED."""
    if not before or not after:
        return NOT_VERIFIED, "identity_not_observed"
    if before["server"] != after["server"]:
        return FAIL, "server_identity_changed"
    if not before["workers"] and not after["workers"]:
        return NOT_VERIFIED, "no_worker_identity_observed"
    if len(before["workers"]) != 1 or len(after["workers"]) != 1:
        return FAIL, "worker_count_not_one"
    if before["workers"] != after["workers"]:
        return FAIL, "worker_identity_changed"
    if FAIL in (before["single"], after["single"]):
        return FAIL, "single_worker_status_fail"
    if NOT_VERIFIED in (before["single"], after["single"]):
        return NOT_VERIFIED, "single_worker_status_not_verified"
    return PASS, "same_server_and_worker"


def judge_burst_bound(outcomes: list, recovered: bool, before: dict | None, after: dict | None) -> tuple:
    """Aggregate success counts alone never pass: the worker identity must also be bound to the burst."""
    counts, identity = judge_burst(outcomes, recovered), judge_burst_identity(before, after)
    if FAIL in (counts, identity[0]):
        return FAIL, identity[1]
    if NOT_VERIFIED in (counts, identity[0]):
        return NOT_VERIFIED, identity[1]
    return PASS, identity[1]


def mode_burst(_args) -> dict:
    ready = wait_ready(time.monotonic() + READINESS_SECONDS)
    if ready["status"] != PASS:
        return result(FAIL, reason="not_ready", readiness=ready)
    table = process_table()
    server_pid = find_server(table)
    observer = Observer(server_pid)
    observer.sample()
    before = {"server": (server_pid, table[server_pid]["start"]), "workers": observer.identities("worker"),
              "single": observer.single_worker_status()}
    barrier, outcomes, lock = threading.Barrier(BURST), [], threading.Lock()

    def one():
        item = (None, "transport_error", None)
        try:
            barrier.wait(10.0)
            status, headers, body = post("/v1/explanations", VALID)
            item = (status, None if status == 200 else error_code(body), headers.get("retry-after"))
        except Exception:
            pass
        with lock:
            outcomes.append(item)

    threads = [threading.Thread(target=one, daemon=True) for _ in range(BURST)]
    for thread in threads:
        thread.start()  # exactly one burst; it is never repeated to obtain an overload
    end = time.monotonic() + REQUEST_TIMEOUT + 15.0
    for thread in threads:
        thread.join(max(0.0, end - time.monotonic()))
    with lock:
        collected = list(outcomes)
    recovery = wait_ready(time.monotonic() + READINESS_SECONDS)
    observer.sample()
    try:
        table = process_table()
        after_pid = find_server(table)
        after = {"server": (after_pid, table[after_pid]["start"]), "workers": observer.identities("worker"),
                 "single": observer.single_worker_status()}
    except Precondition:
        after = None
    counts: dict = {}
    for status, code, _ in collected:
        label = "%s %s" % (status, code or "ok")
        counts[label] = counts.get(label, 0) + 1
    verdict, reason = judge_burst_bound(collected, recovery["status"] == PASS, before, after)
    return result(verdict, outcomes=counts, requests=BURST, completed=len(collected), recovery=recovery,
                  identity={"binding": reason, "before": before, "after": after},
                  workers_before=len(before["workers"]), workers_seen_in_two_samples=len(observer.identities("worker")),
                  note="one predeclared burst; not a performance measurement")


# ------------------------------------------------------------------- fail-closed startup
def file_digest(path: str) -> str:
    with open(path, "rb") as handle:
        return hashlib.sha256(handle.read(1 << 20)).hexdigest()


def copy_bundle(target: str) -> None:
    """Copy the four named serving inputs, never a directory tree."""
    for name in SERVING_PINS:
        destination = os.path.join(target, name)
        os.makedirs(os.path.dirname(destination), exist_ok=True)
        shutil.copyfile(os.path.join(APP_ROOT, name), destination)


def mutate(root: str, kind: str, name: str) -> None:
    path = os.path.join(root, name)
    if kind == "remove":
        os.unlink(path)
    elif kind == "append":
        with open(path, "ab") as handle:
            handle.write(b" ")
    elif kind == "manifest_digest":
        with open(path, "rb") as handle:
            data = handle.read()
        original = ARTIFACT_PINS[sorted(ARTIFACT_PINS)[0]].encode()
        replacement = (b"0" if original[:1] != b"0" else b"1") + original[1:]
        if data.count(original) != 1:
            raise Precondition("the manifest does not hold the expected digest")
        with open(path, "wb") as handle:
            handle.write(data.replace(original, replacement))
    else:
        raise ValueError(kind)


def startup_cases() -> list:
    names = sorted(ARTIFACT_PINS)
    return ([("missing", "remove", MANIFEST, "Missing serving manifest")]
            + [("missing", "remove", n, "Missing serving artifact") for n in names]
            + [("tampered", "append", n, "Serving artifact mismatch") for n in names]
            + [("tampered", "manifest_digest", MANIFEST, "Serving artifact mismatch")])


def run_failure_case(root: str, message: str) -> dict:
    server = ObservedServer({"SERVING_ROOT": root})
    try:
        accepted = False
        end = time.monotonic() + STARTUP_FAILURE_SECONDS
        while time.monotonic() < end and not server.exited():
            accepted = accepted or port_accepting()
            server.reap()
            time.sleep(0.05)
        text = server.log_text()
        status = server.reaped.get(server.process.pid)
        return {"exited": server.exited(),
                "nonzero": bool(status) and status != {"ended_by": "exit", "exit_code": 0}
                and status.get("ended_by") == "exit",
                "never_accepted_connections": not accepted,
                "integrity_error_reported": "IntegrityError" in text, "expected_reason_reported": message in text}
    finally:
        server.destroy()


def mode_startup_failure(_args) -> dict:
    checks = Checks()
    before = {n: file_digest(os.path.join(APP_ROOT, n)) for n in SERVING_PINS}
    if not checks.add("shipped_inputs_match_pins", before == SERVING_PINS):
        return result(FAIL, checks=checks.rows)
    # positive control: an unmodified copy must start, so failures are caused by the mutations
    with tempfile.TemporaryDirectory(prefix="bundle-") as root:
        copy_bundle(root)
        server = ObservedServer({"SERVING_ROOT": root})
        try:
            healthy, end = False, time.monotonic() + READINESS_SECONDS
            while time.monotonic() < end and not healthy and not server.exited():
                try:
                    healthy = request("GET", "/health", timeout=3.0)[0] == 200
                except (OSError, http.client.HTTPException):
                    time.sleep(0.2)
                server.reap()
            checks.add("control_unmodified_copy_starts", healthy)
            if not server.exited():
                os.kill(server.process.pid, signal.SIGTERM)
                end = time.monotonic() + SHUTDOWN_SECONDS
                while time.monotonic() < end and not server.exited():
                    server.reap()
                    time.sleep(0.05)
            checks.add("control_server_stopped", server.exited())
        finally:
            server.destroy()
    for group, kind, name, message in startup_cases():
        label = "%s_%s_%s" % (group, kind, os.path.basename(name))
        with tempfile.TemporaryDirectory(prefix="bundle-") as root:
            copy_bundle(root)
            mutate(root, kind, name)
            for key, value in run_failure_case(root, message).items():
                checks.add(label + "_" + key, value)
    checks.add("shipped_inputs_unchanged",
               {n: file_digest(os.path.join(APP_ROOT, n)) for n in SERVING_PINS} == before)
    return result(checks.status(), checks=checks.rows,
                  note="harmless manifest changes such as added whitespace are not detected at runtime "
                       "and are not expected to be; the manifest is not authenticated")


# ------------------------------------------------------------------------ read-only checks
def write_refused(directory: str) -> bool:
    if not os.path.isdir(directory):
        return False
    path = os.path.join(directory, ".readonly-probe")
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except OSError as error:
        return error.errno in (errno.EROFS, errno.EACCES, errno.EPERM)
    os.close(descriptor)
    os.unlink(path)
    return False


def tmp_mount_options(mounts_text: str) -> list:
    for line in mounts_text.splitlines():
        fields = line.split()
        if len(fields) >= 4 and fields[1] == "/tmp" and fields[2] == "tmpfs":
            return fields[3].split(",")
    return []


def mode_readonly(_args) -> dict:
    if not sys.platform.startswith("linux"):
        raise Precondition("Linux is required")
    checks = Checks()
    checks.add("runs_as_uid_gid_10001", (os.getuid(), os.getgid()) == (10001, 10001))
    checks.add("root_filesystem_mounted_read_only", bool(os.statvfs("/").f_flag & os.ST_RDONLY))
    for directory in ("/", "/srv", APP_ROOT, os.path.join(APP_ROOT, "artifacts", "v4"), "/var/tmp", "/etc"):
        checks.add("write_refused_" + directory, write_refused(directory))
    for name in SERVING_PINS:
        status = os.stat(os.path.join(APP_ROOT, name))
        checks.add("root_owned_0644_" + name, (status.st_uid, status.st_gid, status.st_mode & 0o7777)
                   == (0, 0, 0o644))
    with open("/proc/self/mounts", "r", encoding="utf-8") as handle:
        options = tmp_mount_options(handle.read(1 << 20))
    for option in ("rw", "noexec", "nosuid", "nodev"):
        checks.add("tmp_tmpfs_" + option, option in options)
    usage = os.statvfs("/tmp")
    checks.add("tmp_size_at_most_64_mib", 0 < usage.f_blocks * usage.f_frsize <= 64 * 1024 * 1024)
    with tempfile.NamedTemporaryFile(dir="/tmp") as handle:
        handle.write(b"probe")
        checks.add("tmp_is_writable", True)
    return result(checks.status(), checks=checks.rows, tmp_entries=sorted(os.listdir("/tmp"))[:50],
                  note="only the listed locations are probed; no filesystem is searched")


# ------------------------------------------------------------------------------------ main
MODES = {
    "readiness": mode_readiness, "observe-startup": mode_observe_startup,
    "startup-failure": mode_startup_failure, "api": mode_api, "burst": mode_burst,
    "observe-shutdown": mode_observe_shutdown, "stall": mode_stall, "processes": mode_processes,
    "shutdown-log": mode_shutdown_log, "readonly": mode_readonly,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Level 8 packaged-service verification.", allow_abbrev=False)
    commands = parser.add_subparsers(dest="mode", required=True)
    for name in MODES:
        command = commands.add_parser(name, allow_abbrev=False)
        if name == "readiness":
            command.add_argument("--watch", action="store_true")
        if name == "observe-shutdown":
            command.add_argument("--stalled-upload", action="store_true")
        if name == "shutdown-log":
            command.add_argument("--exit-code", type=int, required=True)
            command.add_argument("--duration", type=float, required=True)
    return parser


def run(argv: list) -> tuple:
    args = build_parser().parse_args(argv)
    try:
        report = MODES[args.mode](args)
    except Precondition as problem:
        report = result(PRECONDITION, reason=str(problem))
    except Exception as problem:  # the class name only: messages may carry data
        report = result(FAIL, reason="client_error", error_class=type(problem).__name__)
    report["mode"] = args.mode
    status = report.get("status")
    return EXIT.get(status, 1), report


def main(argv: list | None = None) -> int:
    code, report = run(sys.argv[1:] if argv is None else argv)
    print(json.dumps(report, sort_keys=True))
    return code


if __name__ == "__main__":
    sys.exit(main())
