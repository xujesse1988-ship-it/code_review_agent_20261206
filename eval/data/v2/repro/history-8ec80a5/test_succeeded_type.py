"""Repro for eval/results/20261209-015500.json, history-8ec80a5 findings[1].

Claim: `succeeded` goes through bool() unchecked, so a worker that reports the string "false" (its
step failed) gets the step recorded as succeeded. Expected behaviour: a reported failure is not
recorded as a success. Rejecting the request passes, and so does recording a failure. The same
validator type-checks every other field and rejects a bool lease_epoch explicitly. The docs do not
give the type of `succeeded`. The test fails if the claim holds.

    uv run python -m eval.repro eval/data/v2/repro/history-8ec80a5/test_succeeded_type.py
"""

import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from orbit_forge.api.client import OrbitForgeClient
from orbit_forge.api.handlers import AppContext
from orbit_forge.api.server import OrbitForgeHTTPServer
from orbit_forge.db.connection import Database
from orbit_forge.db.schema import init_schema
from orbit_forge.shared.clock import FrozenClock


class SucceededTypeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db = Database(Path(self.tmpdir.name) / "repro.sqlite")
        init_schema(self.db)
        self.ctx = AppContext.build(self.db, str(Path(self.tmpdir.name) / "cas"), "repro-secret",
                                    clock=FrozenClock("2026-12-01T15:00:00Z"))
        self.server = OrbitForgeHTTPServer(("127.0.0.1", 0), self.ctx)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        token = self.ctx.auth.issue_token("alice", ttl_seconds=3600)
        self.client = OrbitForgeClient(f"http://127.0.0.1:{self.server.server_address[1]}", token)

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.db.close()
        self.tmpdir.cleanup()

    def test_a_failure_reported_as_the_string_false_is_not_recorded_as_success(self) -> None:
        self.client.create_project("repro", "Repro", project_id="p1")
        run = self.client.create_run("p1", {"name": "ci", "steps": [{"key": "build", "command": "make"}]},
                                     run_id="r1")
        lease = self.ctx.lease_store.claim_ready_step("w1", ttl_seconds=30)
        self.ctx.lease_store.mark_step_running("w1", run["id"], "build", lease.lease_epoch)
        body = {"worker_id": "w1", "run_id": run["id"], "step_key": "build", "lease_epoch": lease.lease_epoch,
                "succeeded": "false", "exit_code": 2, "error_message": "boom", "outputs": {}}
        req = self.client._build_request("POST", "/api/v1/workers/steps/complete", body=body)
        try:
            urllib.request.urlopen(req, timeout=10).read()
        except urllib.error.HTTPError:
            pass  # a rejected request leaves the step as it was, which is fine
        step = self.ctx.run_repo.get_step(run["id"], "build")
        self.assertNotEqual(step.status, "succeeded", "worker 报告失败（succeeded=\"false\"），步骤却记为成功")


if __name__ == "__main__":
    unittest.main()
