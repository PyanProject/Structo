"""Poll the local Flask queue from the GPU environment and run Shap-E."""
import argparse
from contextlib import ExitStack, nullcontext
from http.client import HTTPConnection, HTTPException
import json
import os
from pathlib import Path
import re
from shutil import rmtree
import stat
import sys
from tempfile import mkdtemp
from threading import Event, Thread
from time import monotonic, sleep

from generation_artifacts import (
    ARTIFACT_TOO_LARGE, INVALID_OBJ_EXIT, MAX_OBJ_BYTES, OBJ_TOO_LARGE_EXIT,
    WORKER_FAILURE_CODE_HEADER, InvalidOBJ, OBJTooLarge, validate_obj,
)
from generation_defaults import DEFAULT_KARRAS_STEPS, DEFAULT_SEED
from generation_process import GPU_JOB_NAME, GPUSlotBusy, WindowsJob, gpu_slot, run_contained


HOST = "127.0.0.1"
MAX_GENERATION_SECONDS = 600
ATTEMPT_PREFIX = "structo-attempt-"
ATTEMPT_DIRECTORY = re.compile(r"structo-attempt-[a-z0-9_]{8}")


def clean_staging(root):
    """Run while exclusively holding gpu.lock and after excluding a prior process tree."""
    for path in root.iterdir():
        if not ATTEMPT_DIRECTORY.fullmatch(path.name):
            continue
        try:
            info = path.lstat()
            if not stat.S_ISDIR(info.st_mode) or (
                getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
            ) or path.resolve().parent != root.resolve():
                print(f"Skipped staging entry {path.name}.", flush=True)
                continue
            rmtree(path)
            print(f"Removed interrupted staging directory {path.name}.", flush=True)
        except OSError:
            print(f"Could not remove staging entry {path.name}.", file=sys.stderr, flush=True)


class AttemptLease:
    def __init__(self, expires_at):
        self.expires_at = expires_at
        self.rejected = Event()

    def is_set(self):
        return self.rejected.is_set() or monotonic() >= self.expires_at

    def wait(self, seconds):
        return self.rejected.wait(min(seconds, max(0, self.expires_at - monotonic()))) or self.is_set()


def loopback_only(event, args):
    # Shap-E and CLIP can attempt downloads when their weight cache is incomplete.
    if event == "socket.getaddrinfo" and args[0] != HOST:
        raise PermissionError("The GPU worker only resolves its local API address.")
    if event == "socket.connect" and args[1][0] != HOST:
        raise PermissionError("The GPU worker only connects to its local API address.")


class WorkerAPI:
    def __init__(self, port, token):
        self.port = port
        self.token = token

    def post(self, path, lease=None, content=None, *, failure_code=None):
        headers = {"Authorization": f"Bearer {self.token}"}
        if lease is not None:
            headers["X-Structo-Lease"] = lease
        if failure_code is not None:
            headers[WORKER_FAILURE_CODE_HEADER] = failure_code
        if content is not None:
            headers["Content-Type"] = "model/obj"
            headers["Content-Length"] = str(content.stat().st_size)
        connection = HTTPConnection(HOST, self.port, timeout=60 if content is not None else 10)
        try:
            with content.open("rb") if content is not None else nullcontext() as body:
                connection.request("POST", path, body=body, headers=headers)
                response = connection.getresponse()
                return response.status, response.read()
        finally:
            connection.close()


def heartbeat(api, path, lease, seconds, stopped, lost):
    while not stopped.wait(min(seconds / 4, max(0, lost.expires_at - monotonic()))):
        started = monotonic()
        if lost.is_set():
            return
        try:
            status, _ = api.post(path + "/heartbeat", lease)
        except (OSError, HTTPException):
            continue
        if lost.is_set() or status in {401, 403, 404, 409}:
            lost.rejected.set()
            return
        if status == 204:
            lost.expires_at = started + seconds


def report(api, path, lease, content=None, *, failure_code=None):
    options = {"failure_code": failure_code} if failure_code is not None else {}
    for attempt in range(3):
        try:
            status, _ = api.post(path, lease, content, **options)
            if status < 500:
                return status
        except (OSError, HTTPException):
            pass
        if attempt < 2:
            sleep(1)
    return 503


def report_failure(api, path, lease, reason):
    if reason == ARTIFACT_TOO_LARGE:
        return report(api, path + "/fail", lease, failure_code=reason)
    return report(api, path + "/fail", lease)


def process(api, job, run_generation, device, staging_root, *, claim_started=None):
    path = f"/worker/jobs/{job['job_id']}"
    lease = job["lease_token"]
    stopped = Event()
    started = monotonic()
    claim_started = started if claim_started is None else claim_started
    seconds = job["lease_seconds"]
    lost = AttemptLease(claim_started + seconds)
    monitor = Thread(target=heartbeat, args=(api, path, lease, seconds, stopped, lost))
    monitor.start()
    try:
        with ExitStack() as staging:
            try:
                temporary = Path(mkdtemp(dir=staging_root, prefix=ATTEMPT_PREFIX))
                staging.callback(rmtree, temporary)
                target = temporary / "result.obj"
                if run_generation is None:
                    command = child_command(target)
                    payload = json.dumps(job["prompt"]).encode("ascii")
                    try:
                        run_contained(command, payload, lost, started + MAX_GENERATION_SECONDS)
                    except (SystemExit, KeyboardInterrupt):
                        # Recovery waits for the previous Job Object before removing staging.
                        staging.pop_all()
                        raise
                else:
                    run_generation(job["prompt"], DEFAULT_KARRAS_STEPS, DEFAULT_SEED, target, device)
                if target.stat().st_size > MAX_OBJ_BYTES:
                    raise OBJTooLarge("OBJ size exceeds 64 MiB.")
                with target.open("rb") as stream:
                    validate_obj(stream)
            except Exception as error:
                reason = ARTIFACT_TOO_LARGE if isinstance(error, OBJTooLarge) else (
                    "invalid_obj" if isinstance(error, ValueError) else "worker_failed"
                )
                message = ("Generation attempt cancelled (lease lost)." if lost.is_set()
                           else f"Generation attempt failed ({reason}).")
                print(message, file=sys.stderr, flush=True)
                if not lost.is_set():
                    report_failure(api, path, lease, reason)
                return False
            if lost.is_set():
                return False
            status = report(api, path + "/complete", lease, target)
            if status in {400, 413}:
                reason = ARTIFACT_TOO_LARGE if status == 413 else "invalid_obj"
                print(f"Result delivery was rejected ({reason}).", file=sys.stderr, flush=True)
                report_failure(api, path, lease, reason)
            return status == 204
    finally:
        stopped.set()
        monitor.join()


def poll(api, run_generation, device, staging_root, once):
    while True:
        claim_started = monotonic()
        try:
            status, body = api.post("/worker/claim")
        except (OSError, HTTPException):
            status = 503
        if status == 200:
            completed = process(api, json.loads(body), run_generation, device, staging_root,
                                claim_started=claim_started)
            print("Job completed." if completed else "Job attempt ended without confirmed completion.", flush=True)
            if once:
                return 0 if completed else 1
        elif status in {401, 403, 404}:
            raise SystemExit("Local queue rejected the worker. Check the API and worker token.")
        elif once:
            print("Queue is empty or busy." if status == 204 else "Local queue is unavailable.", flush=True)
            return 1
        else:
            sleep(3)


def child_command(target=None):
    return [sys.executable, str(Path(__file__).resolve()), "--generation-child",
            str(target) if target is not None else "--check"]


def recover_staging(staging_root, *, job_name=GPU_JOB_NAME):
    # The file slot can be available before Windows disposes of the previous tree.
    with WindowsJob(job_name, wait_seconds=15):
        clean_staging(staging_root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=5003)
    parser.add_argument("--once", action="store_true", help="Claim and process at most one job.")
    args = parser.parse_args()
    token = os.environ.get("STRUCTO_WORKER_TOKEN", "")
    if not re.fullmatch(r"[a-f0-9]{64}", token) or not 1 <= args.port <= 65535:
        parser.error("Provide a 64-character lowercase hex STRUCTO_WORKER_TOKEN and a valid port.")
    sys.addaudithook(loopback_only)

    if os.name != "nt":
        raise SystemExit("The GPU worker requires Windows Job Object containment.")

    project = Path(__file__).resolve().parent
    os.chdir(project)
    # Hold the machine-local GPU slot through generation even if the database lease expires.
    try:
        with gpu_slot(project) as staging_root:
            recover_staging(staging_root)
            try:
                run_contained(child_command(), b"null", Event(), monotonic() + 60)
            except Exception:
                raise SystemExit("GPU preflight failed. Check CUDA, local dependencies and the Shap-E weight cache.") from None
            return poll(WorkerAPI(args.port, token), None, None, staging_root, args.once)
    except GPUSlotBusy:
        raise SystemExit("A generation worker already holds the GPU slot.") from None


def generation_child(target):
    payload = sys.stdin.buffer.read(8192)
    if not payload:
        return 1
    sys.addaudithook(loopback_only)
    from shape_server import CACHE, run_generation, torch

    device = torch.device("cuda:0")
    torch.empty(1, device=device)
    torch.cuda.empty_cache()
    if target == "--check":
        weights = ("text_cond.pt", "text_cond_config.yaml", "diffusion_config.yaml",
                   "transmitter.pt", "transmitter_config.yaml", "ViT-L-14.pt")
        return 0 if all((CACHE / name).is_file() for name in weights) else 1
    try:
        run_generation(json.loads(payload), DEFAULT_KARRAS_STEPS, DEFAULT_SEED, Path(target), device,
                       max_obj_bytes=MAX_OBJ_BYTES)
    except OBJTooLarge:
        return OBJ_TOO_LARGE_EXIT
    except InvalidOBJ:
        return INVALID_OBJ_EXIT
    return 0


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--generation-child":
        sys.exit(generation_child(sys.argv[2]))
    sys.exit(main())
