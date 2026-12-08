"""Repro for eval/results/20261208-133538.json, history-8ec80a5 findings[1].

Claim: a non-numeric exit_code reaches int() unchecked, so the endpoint answers 500 instead of
rejecting the request with 400. Expected behaviour: docs/api-and-security.md gives the field as
`exit_code: int`, and the same endpoint rejects other ill-typed fields (lease_epoch) with a
ValidationError, which the server maps to 400. The test fails if the claim holds.

    uv run python -m eval.repro eval/data/v2/repro/history-8ec80a5/test_exit_code_type.py
"""

import json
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


class ExitCodeTypeTests(unittest.TestCase):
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

    def test_a_non_numeric_exit_code_is_rejected_with_400(self) -> None:
        self.client.create_project("repro", "Repro", project_id="p1")
        run = self.client.create_run("p1", {"name": "ci", "steps": [{"key": "build", "command": "make"}]},
                                     run_id="r1")
        lease = self.ctx.lease_store.claim_ready_step("w1", ttl_seconds=30)
        self.ctx.lease_store.mark_step_running("w1", run["id"], "build", lease.lease_epoch)
        body = {"worker_id": "w1", "run_id": run["id"], "step_key": "build", "lease_epoch": lease.lease_epoch,
                "succeeded": True, "exit_code": "abc", "outputs": {}}
        req = self.client._build_request("POST", "/api/v1/workers/steps/complete", body=body)
        with self.assertRaises(urllib.error.HTTPError) as caught:
            urllib.request.urlopen(req, timeout=10)
        payload = json.loads(caught.exception.read().decode("utf-8"))
        self.assertEqual(caught.exception.code, 400, payload)


if __name__ == "__main__":
    unittest.main()
