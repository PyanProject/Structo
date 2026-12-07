from contextlib import redirect_stderr
from io import StringIO
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from uuid import uuid4

from generation_worker import process


class FakeWorkerValidationTests(unittest.TestCase):
    def test_fake_invalid_output_is_never_uploaded(self):
        job = {"job_id": str(uuid4()), "lease_token": str(uuid4()),
               "prompt": "synthetic blue cube", "lease_seconds": 60}

        class FakeAPI:
            def __init__(self):
                self.requests = []

            def post(self, path, lease, content):
                self.requests.append((path, lease, content))
                return 204, b""

        for label, payload in (
            ("invalid geometry", b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 4\n"),
            ("collinear face", b"v 0 0 0\nv 1 1 1\nv 2 2 2\nf 1 2 3\n"),
            ("oversized valid mesh", b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n".ljust(65)),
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
                    (f"/worker/jobs/{job['job_id']}/fail", job["lease_token"], None),
                ])
