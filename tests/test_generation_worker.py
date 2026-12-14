from contextlib import ExitStack, redirect_stderr
import ctypes
from functools import partial
from io import BytesIO, StringIO
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic, sleep
import unittest
from unittest.mock import patch
from uuid import uuid4

from generation_artifacts import ARTIFACT_TOO_LARGE, MAX_OBJ_BYTES, validate_obj
from generation_process import GPUSlotBusy, WindowsJob, gpu_slot, run_contained
from generation_worker import ATTEMPT_PREFIX, clean_staging, process, recover_staging

from contextlib import redirect_stdout


OBJ = b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n"


class FakeWorkerValidationTests(unittest.TestCase):
    def test_restart_cleanup_is_scoped_and_repeatable(self):
        with TemporaryDirectory() as temporary, TemporaryDirectory() as published:
            project = Path(temporary).resolve()
            outside = Path(published) / "published.obj"
            outside.write_bytes(OBJ)
            with gpu_slot(project) as root:
                staging = root / (ATTEMPT_PREFIX + "deadbeef")
                staging.mkdir()
                (staging / "partial.tmp").write_bytes(b"synthetic partial OBJ")
                (root / "unowned").mkdir()
                (root / "other.obj").write_bytes(OBJ)
                with self.subTest(phase="contention"):
                    with self.assertRaises(GPUSlotBusy), gpu_slot(project):
                        self.fail("An active attempt should retain the GPU slot")
                    self.assertTrue(staging.is_dir())
            with self.subTest(phase="restart and cleanup"):
                with gpu_slot(project) as root, redirect_stdout(StringIO()) as log:
                    clean_staging(root)
                    clean_staging(root)
                    self.assertEqual(log.getvalue().count("Removed interrupted staging directory"), 1)
                self.assertFalse(staging.exists())
            with self.subTest(phase="preservation"):
                self.assertTrue((root / "gpu.lock").exists())
                self.assertTrue((root / "unowned").is_dir())
                self.assertEqual((root / "other.obj").read_bytes(), OBJ)
                self.assertEqual(outside.read_bytes(), OBJ)

    def test_fake_invalid_output_is_never_uploaded(self):
        job = {"job_id": str(uuid4()), "lease_token": str(uuid4()),
               "prompt": "synthetic blue cube", "lease_seconds": 60}

        class FakeAPI:
            def __init__(self):
                self.requests = []

            def post(self, path, lease, content, *, failure_code=None):
                self.requests.append((path, lease, content, failure_code))
                return 204, b""

        for label, payload, expected_code in (
            ("invalid geometry", b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 4\n", None),
            ("collinear face", b"v 0 0 0\nv 1 1 1\nv 2 2 2\nf 1 2 3\n", None),
            ("oversized valid mesh", OBJ.ljust(65), ARTIFACT_TOO_LARGE),
        ):
            with self.subTest(label=label), TemporaryDirectory() as staging:
                api = FakeAPI()

                def fake_shap_e(prompt, steps, seed, target, device):
                    target.write_bytes(payload)

                with (
                    patch("generation_worker.MAX_OBJ_BYTES", 64),
                    patch("generation_artifacts.MAX_OBJ_BYTES", 64),
                    redirect_stderr(StringIO()),
                ):
                    self.assertFalse(process(api, job, fake_shap_e, "fake", staging))
                self.assertEqual(api.requests, [
                    (f"/worker/jobs/{job['job_id']}/fail", job["lease_token"], None, expected_code),
                ])

    def test_artifact_at_new_limit_and_one_byte_over(self):
        comment = b"#" + b" " * 1022 + b"\n"
        with BytesIO() as stream:
            stream.write(OBJ)
            lines, tail = divmod(MAX_OBJ_BYTES - len(OBJ), len(comment))
            for _ in range(lines):
                stream.write(comment)
            stream.write(comment[:tail])
            stream.seek(0)
            validate_obj(stream)
            stream.seek(0, 2)
            stream.write(b" ")
            stream.seek(0)
            with self.assertRaisesRegex(ValueError, "size"):
                validate_obj(stream)

    def test_generation_timeout_reports_failure_and_cleans_staging(self):
        job = {"job_id": str(uuid4()), "lease_token": str(uuid4()),
               "prompt": "synthetic blue cube", "lease_seconds": 60}
        with (
            TemporaryDirectory() as staging,
            patch("generation_worker.run_contained", side_effect=TimeoutError) as runner,
            patch("generation_worker.report", return_value=204) as report,
            redirect_stderr(StringIO()) as log,
        ):
            api = object()
            self.assertFalse(process(api, job, None, None, staging))
            runner.assert_called_once()
            report.assert_called_once_with(api, f"/worker/jobs/{job['job_id']}/fail", job["lease_token"])
            self.assertEqual(log.getvalue().strip(), "Generation attempt failed (worker_failed).")
            self.assertEqual(list(Path(staging).iterdir()), [])

    def test_unconfirmed_process_exit_preserves_staging(self):
        job = {"job_id": str(uuid4()), "lease_token": str(uuid4()),
               "prompt": "synthetic blue cube", "lease_seconds": 60}

        def unconfirmed_exit(command, payload, lost, deadline):
            Path(command[-1]).write_bytes(OBJ)
            raise SystemExit("GPU process tree exit could not be confirmed. Worker stopped.")

        with (
            TemporaryDirectory() as staging,
            patch("generation_worker.run_contained", side_effect=unconfirmed_exit),
            patch("generation_worker.report") as report,
        ):
            with self.assertRaisesRegex(SystemExit, "exit could not be confirmed"):
                process(object(), job, None, None, staging)
            [retained] = Path(staging).iterdir()
            self.assertTrue(retained.name.startswith(ATTEMPT_PREFIX))
            self.assertEqual((retained / "result.obj").read_bytes(), OBJ)
            report.assert_not_called()

    def test_long_attempt_continues_after_original_lease_deadline(self):
        requests = []
        job = {"job_id": str(uuid4()), "lease_token": str(uuid4()),
               "prompt": "synthetic blue cube", "lease_seconds": 2}

        class FakeAPI:
            def post(self, path, lease, content=None):
                requests.append(path.rsplit("/", 1)[-1])
                if content is not None:
                    self.uploaded = content.read_bytes()
                return 204, b""

        def fake_shap_e(prompt, steps, seed, target, device):
            sleep(2.2)
            target.write_bytes(OBJ)

        with TemporaryDirectory() as staging:
            api = FakeAPI()
            self.assertTrue(process(api, job, fake_shap_e, "fake", staging))
            self.assertEqual(api.uploaded, OBJ)
            self.assertIn("heartbeat", requests)
            self.assertEqual(requests.count("complete"), 1)

    def test_rejected_lease_stops_contained_attempt_without_reporting(self):
        job = {"job_id": str(uuid4()), "lease_token": str(uuid4()),
               "prompt": "synthetic blue cube", "lease_seconds": 4}
        requests = []

        class FakeAPI:
            def post(self, path, lease, content=None):
                requests.append(path.rsplit("/", 1)[-1])
                return 409, b""

        def cancel(command, payload, lost, deadline):
            end = monotonic() + 6
            while not lost.is_set() and monotonic() < end:
                lost.wait(0.1)
            self.assertTrue(lost.rejected.is_set())
            raise TimeoutError

        with (
            TemporaryDirectory() as staging,
            patch("generation_worker.run_contained", side_effect=cancel) as runner,
            redirect_stderr(StringIO()) as log,
        ):
            self.assertFalse(process(FakeAPI(), job, None, None, staging))
            runner.assert_called_once()
            self.assertEqual(requests, ["heartbeat"])
            self.assertEqual(log.getvalue().strip(), "Generation attempt cancelled (lease lost).")
            self.assertEqual(list(Path(staging).iterdir()), [])


@unittest.skipUnless(os.name == "nt", "Windows Job Objects are required.")
class WindowsContainmentTests(unittest.TestCase):
    def test_worker_restart_cleans_staging_left_by_crashed_worker(self):
        worker_script = r"""
from functools import partial
import json
import os
from pathlib import Path
import sys
from time import sleep

OBJ = b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n"
if sys.argv[1] == "generate":
    sys.stdin.buffer.read()
    target = Path(sys.argv[2])
    if sys.argv[3] == "crash":
        target.write_bytes(b"v 0 0 0\n")
        sleep(45)
        sys.exit("Synthetic generator timed out waiting for the worker crash.")
    target.write_bytes(OBJ)
    sys.exit(0)

mode, project, repo, job_name = sys.argv[1:]
sys.path.insert(0, repo)
import generation_worker as worker


class SyntheticAPI:
    def __init__(self, port, token):
        pass

    def post(self, path, lease=None, content=None):
        if path == "/worker/claim":
            return 200, json.dumps({
                "job_id": "synthetic-job", "lease_token": "synthetic-lease",
                "prompt": "synthetic triangle", "lease_seconds": 60,
            }).encode()
        if path == "/worker/jobs/synthetic-job/heartbeat":
            return 204, b""
        if path == "/worker/jobs/synthetic-job/complete" and content.read_bytes() == OBJ:
            return 204, b""
        raise AssertionError(f"Unexpected synthetic API request: {path}")


def child_command(target=None):
    command = [sys.executable, "-I", "-B"]
    if target is None:
        return command + ["-c", "import sys; sys.stdin.buffer.read()"]
    return command + [__file__, "generate", str(target), mode]


worker.__file__ = str(Path(project) / "generation_worker.py")
worker.WorkerAPI = SyntheticAPI
worker.child_command = child_command
worker.run_contained = partial(worker.run_contained, job_name=job_name)
worker.recover_staging = partial(worker.recover_staging, job_name=job_name)
os.environ["STRUCTO_WORKER_TOKEN"] = "0" * 64
sys.argv = [worker.__file__, "--once"]
sys.exit(worker.main())
"""
        repo = Path(__file__).resolve().parents[1]
        job_name = "Local\\StructoTest-" + uuid4().hex
        # Target the interpreter itself, even when pytest uses a Windows venv launcher.
        executable = getattr(sys, "_base_executable", sys.executable)
        with TemporaryDirectory() as temporary:
            project = Path(temporary).resolve()
            staging = project / "output" / "worker"
            staging.mkdir(parents=True)
            script = project / "synthetic_worker.py"
            script.write_text(worker_script, encoding="utf-8")
            published = project / "artifacts" / "published.obj"
            published.parent.mkdir()
            retained = {
                staging / "gpu.lock": b"synthetic lock sentinel",
                staging / "unrelated.obj": b"unrelated file",
                staging / "unowned" / "keep.txt": b"unrelated directory",
                published: OBJ,
            }
            (staging / "unowned").mkdir()
            for path, content in retained.items():
                path.write_bytes(content)

            command = [executable, "-I", "-B", str(script)]
            arguments = [str(project), str(repo), job_name]
            log = project / "first-worker.log"
            with log.open("wb") as output:
                first = subprocess.Popen(
                    [*command, "crash", *arguments], cwd=project, stdout=output,
                    stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW,
                )
                try:
                    deadline = monotonic() + 15
                    result = None
                    while monotonic() < deadline and first.poll() is None:
                        for candidate in staging.glob(f"{ATTEMPT_PREFIX}*/result.obj"):
                            if candidate.read_bytes() == b"v 0 0 0\n":
                                result = candidate
                                break
                        if result is not None:
                            break
                        sleep(0.05)
                    self.assertIsNotNone(result, log.read_text(encoding="utf-8", errors="replace"))
                    self.assertIsNone(first.poll())
                    first.kill()
                finally:
                    if first.poll() is None:
                        first.kill()
                    first.wait(timeout=10)

            interrupted = result.parent
            self.assertEqual(result.read_bytes(), b"v 0 0 0\n")
            restarted = subprocess.run(
                [*command, "restart", *arguments], cwd=project, capture_output=True,
                text=True, encoding="utf-8", errors="replace", timeout=35,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            self.assertEqual(restarted.returncode, 0, restarted.stdout + restarted.stderr)
            self.assertIn(f"Removed interrupted staging directory {interrupted.name}.", restarted.stdout)
            self.assertFalse(interrupted.exists())
            self.assertEqual(set(staging.iterdir()), {staging / "gpu.lock", staging / "unowned", staging / "unrelated.obj"})
            for path, content in retained.items():
                self.assertEqual(path.read_bytes(), content, str(path))

    def test_restart_waits_for_previous_job_before_cleaning_staging(self):
        job_name = "Local\\StructoTest-" + uuid4().hex
        with TemporaryDirectory() as temporary, ExitStack() as previous_owner:
            project = Path(temporary).resolve()
            with gpu_slot(project) as staging:
                interrupted = staging / (ATTEMPT_PREFIX + "deadbeef")
                interrupted.mkdir()
                (interrupted / "partial.tmp").write_bytes(b"synthetic partial OBJ")
            previous_owner.enter_context(WindowsJob(job_name))

            def finish_previous_tree(delay):
                self.assertTrue(interrupted.is_dir())
                previous_owner.close()

            with gpu_slot(project) as staging, patch(
                "generation_process.sleep", side_effect=finish_previous_tree
            ) as wait, redirect_stdout(StringIO()) as log:
                recover_staging(staging, job_name=job_name)
                self.assertFalse(interrupted.exists())
                self.assertTrue((staging / "gpu.lock").exists())
            wait.assert_called_once()
            self.assertIn("Removed interrupted staging directory", log.getvalue())

    def test_worker_preserves_obj_rejection_reason_across_process_boundary(self):
        script = """
import sys
from types import SimpleNamespace
sys.path.insert(0, sys.argv[1])
from generation_artifacts import InvalidOBJ, MAX_OBJ_BYTES, OBJTooLarge
from generation_worker import generation_child

def reject(prompt, steps, seed, target, device, *, max_obj_bytes):
    assert (prompt, steps, seed, device, max_obj_bytes) == ("synthetic blue cube", 24, 42, "cuda:0", MAX_OBJ_BYTES)
    raise {"invalid": InvalidOBJ, "oversized": OBJTooLarge}[sys.argv[3]]("Synthetic OBJ rejection")

torch = SimpleNamespace(device=str, empty=lambda *args, **kwargs: None,
                        cuda=SimpleNamespace(empty_cache=lambda: None))
sys.modules["shape_server"] = SimpleNamespace(CACHE=None, run_generation=reject, torch=torch)
sys.exit(generation_child(sys.argv[2]))
"""
        root = str(Path(__file__).resolve().parents[1])
        job = {"job_id": str(uuid4()), "lease_token": str(uuid4()),
               "prompt": "synthetic blue cube", "lease_seconds": 60}
        for scenario, reason in (("invalid", "invalid_obj"), ("oversized", "artifact_too_large")):
            job_name = "Local\\StructoTest-" + uuid4().hex
            with (
                self.subTest(scenario=scenario),
                TemporaryDirectory() as staging,
                patch("generation_worker.run_contained", partial(run_contained, job_name=job_name)),
                patch("generation_worker.child_command",
                      side_effect=lambda target: [sys.executable, "-B", "-c", script, root, str(target), scenario]),
                patch("generation_worker.report", return_value=204) as report,
                redirect_stderr(StringIO()) as log,
            ):
                api = object()
                self.assertFalse(process(api, job, None, None, staging))
                self.assertIn(f"Generation attempt failed ({reason}).", log.getvalue())
                options = {"failure_code": ARTIFACT_TOO_LARGE} if scenario == "oversized" else {}
                report.assert_called_once_with(api, f"/worker/jobs/{job['job_id']}/fail", job["lease_token"], **options)
                self.assertEqual(list(Path(staging).iterdir()), [])
                with WindowsJob(job_name) as released:
                    self.assertEqual(list(released.process_ids()), [])

    def test_timeout_stops_descendant_before_next_attempt(self):
        script = """
import pathlib, subprocess, sys, time
sys.stdin.buffer.read()
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
pathlib.Path(sys.argv[1]).write_text(str(child.pid))
time.sleep(60)
"""
        with TemporaryDirectory() as staging:
            marker = Path(staging) / "descendant"
            job_name = "Local\\StructoTest-" + uuid4().hex
            with self.assertRaises(TimeoutError):
                run_contained([sys.executable, "-B", "-c", script, str(marker)], b"go",
                              Event(), monotonic() + 4, job_name=job_name)
            pid = int(marker.read_text())
            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
            kernel.OpenProcess.restype = ctypes.c_void_p
            kernel.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
            kernel.CloseHandle.argtypes = [ctypes.c_void_p]
            handle = kernel.OpenProcess(0x100000, False, pid)  # SYNCHRONIZE
            if handle:
                try:
                    self.assertEqual(kernel.WaitForSingleObject(handle, 0), 0)
                finally:
                    kernel.CloseHandle(handle)
            else:
                self.assertEqual(ctypes.get_last_error(), 87)  # ERROR_INVALID_PARAMETER
            run_contained([sys.executable, "-B", "-c", "import sys; sys.stdin.buffer.read()"],
                          b"go", Event(), monotonic() + 5, job_name=job_name)
