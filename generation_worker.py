"""Poll the local Flask queue from the GPU environment and run Shap-E."""
import argparse
from http.client import HTTPConnection, HTTPException
import json
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import monotonic, sleep

from filelock import FileLock, Timeout

from generation_artifacts import MAX_OBJ_BYTES


HOST = "127.0.0.1"
MAX_GENERATION_SECONDS = 600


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

    def post(self, path, lease=None, content=None):
        headers = {"Authorization": f"Bearer {self.token}"}
        if lease is not None:
            headers["X-Structo-Lease"] = lease
        if content is not None:
            headers["Content-Type"] = "model/obj"
        connection = HTTPConnection(HOST, self.port, timeout=10)
        try:
            connection.request("POST", path, body=content, headers=headers)
            response = connection.getresponse()
            return response.status, response.read()
        finally:
            connection.close()


def heartbeat(api, path, lease, seconds, stopped, lost):
    deadline = monotonic() + MAX_GENERATION_SECONDS
    while not stopped.wait(seconds / 4):
        if monotonic() >= deadline:
            lost.set()
            return
        try:
            status, _ = api.post(path + "/heartbeat", lease)
        except (OSError, HTTPException):
            continue
        if status in {401, 403, 404, 409}:
            lost.set()
            return


def report(api, path, lease, content=None):
    for attempt in range(3):
        try:
            status, _ = api.post(path, lease, content)
            if status < 500:
                return status
        except (OSError, HTTPException):
            pass
        if attempt < 2:
            sleep(1)
    return 503


def process(api, job, run_generation, device, staging_root):
    path = f"/worker/jobs/{job['job_id']}"
    lease = job["lease_token"]
    stopped, lost = Event(), Event()
    monitor = Thread(target=heartbeat, args=(api, path, lease, job["lease_seconds"], stopped, lost))
    monitor.start()
    try:
        try:
            with TemporaryDirectory(dir=staging_root) as temporary:
                target = Path(temporary) / "result.obj"
                run_generation(job["prompt"], 8, 42, target, device)
                if not 0 < target.stat().st_size <= MAX_OBJ_BYTES:
                    raise ValueError("Invalid artifact size.")
                content = target.read_bytes()
        except Exception:
            print("Generation attempt failed.", file=sys.stderr, flush=True)
            if not lost.is_set():
                report(api, path + "/fail", lease)
            return False
        if lost.is_set():
            return False
        status = report(api, path + "/complete", lease, content)
        if status in {400, 413}:
            report(api, path + "/fail", lease)
        return status == 204
    finally:
        stopped.set()
        monitor.join()


def poll(api, run_generation, device, staging_root, once):
    while True:
        try:
            status, body = api.post("/worker/claim")
        except (OSError, HTTPException):
            status = 503
        if status == 200:
            completed = process(api, json.loads(body), run_generation, device, staging_root)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=5003)
    parser.add_argument("--once", action="store_true", help="Claim and process at most one job.")
    args = parser.parse_args()
    token = os.environ.get("STRUCTO_WORKER_TOKEN", "")
    if not re.fullmatch(r"[a-f0-9]{64}", token) or not 1 <= args.port <= 65535:
        parser.error("Provide a 64-character lowercase hex STRUCTO_WORKER_TOKEN and a valid port.")
    sys.addaudithook(loopback_only)

    from shape_server import CACHE, PROJECT, run_generation, torch

    os.chdir(PROJECT)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable.")
    weights = ("text_cond.pt", "text_cond_config.yaml", "diffusion_config.yaml",
               "transmitter.pt", "transmitter_config.yaml", "ViT-L-14.pt")
    if any(not (CACHE / name).is_file() for name in weights):
        raise SystemExit("The local Shap-E weight cache is incomplete.")
    staging_root = PROJECT / "output" / "worker"
    staging_root.mkdir(parents=True, exist_ok=True)
    if staging_root.resolve() != staging_root:
        raise SystemExit("The worker staging directory must be a local directory outside static.")
    # Hold the machine-local GPU slot through generation even if the database lease expires.
    try:
        with FileLock(staging_root / "gpu.lock", timeout=0):
            device = torch.device("cuda:0")
            torch.empty(1, device=device)
            torch.cuda.empty_cache()
            return poll(WorkerAPI(args.port, token), run_generation, device, staging_root, args.once)
    except Timeout:
        raise SystemExit("A generation worker already holds the GPU slot.") from None


if __name__ == "__main__":
    sys.exit(main())
