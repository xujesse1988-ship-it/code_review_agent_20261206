"""Repro for eval/results/20261209-015500.json, history-8ec80a5 findings[3].

Claim: complete_leased_step checks the lease in one transaction and writes the result in later ones.
The lease reaper can run in between. When the lease expires in that gap, the reaper fails the step,
and the late completion then overwrites the reaper's result with "succeeded".

Expected behaviour:
- docs/prd.md: "Fenced lease epochs prevent split-brain completions after lease expiration".
- docs/architecture.md lists the expiration coordinator (LeaseCoordinator) in the workers package.
- Nothing calls the coordinator in this commit, so it is run here as if wired, per the eval's rule for
  unwired code.

The interleaving is forced, as a thread scheduler could order it:
- A hook runs the reaper on another thread just before the completion's first write, after its lease
  check.
- If that thread cannot get the database (the completion still holds it), it reaps nothing in the
  gap, and the test passes.
- The test fails if the claim holds.

    uv run python -m eval.repro eval/data/v2/repro/history-8ec80a5/test_late_completion_fencing.py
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
from orbit_forge.workers.coordinator import LeaseCoordinator


class LateCompletionFencingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db = Database(Path(self.tmpdir.name) / "repro.sqlite")
        init_schema(self.db)
        self.clock = FrozenClock("2026-12-01T15:00:00Z")
        self.ctx = AppContext.build(self.db, str(Path(self.tmpdir.name) / "cas"), "repro-secret", clock=self.clock)
        self.server = OrbitForgeHTTPServer(("127.0.0.1", 0), self.ctx)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        token = self.ctx.auth.issue_token("alice", ttl_seconds=3600)
        self.client = OrbitForgeClient(f"http://127.0.0.1:{self.server.server_address[1]}", token)

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.db.close()
        self.tmpdir.cleanup()

    def test_a_completion_whose_lease_was_reaped_does_not_overwrite_the_reaper(self) -> None:
        self.client.create_project("repro", "Repro", project_id="p1")
        # max_retries defaults to 0: the reaper fails the step rather than making it ready again
        run = self.client.create_run("p1", {"name": "ci", "steps": [{"key": "build", "command": "make"}]},
                                     run_id="r1")
        lease = self.ctx.lease_store.claim_ready_step("w1", ttl_seconds=30)
        self.ctx.lease_store.mark_step_running("w1", run["id"], "build", lease.lease_epoch)

        coordinator = LeaseCoordinator(self.db, clock=self.clock)
        reaped: list[tuple[str, str]] = []
        reaper = threading.Thread(target=lambda: reaped.extend(coordinator.reap_expired_leases()))
        orchestrator = self.ctx.lease_store._orchestrator
        original = orchestrator.complete_step_success

        def reaper_runs_in_the_gap(*args, **kwargs):
            self.clock.advance(seconds=2)  # 31 s after the claim: the lease has expired
            reaper.start()
            reaper.join(timeout=5)
            return original(*args, **kwargs)

        orchestrator.complete_step_success = reaper_runs_in_the_gap
        self.clock.advance(seconds=29)  # the worker reports inside its lease
        body = {"worker_id": "w1", "run_id": run["id"], "step_key": "build", "lease_epoch": lease.lease_epoch,
                "succeeded": True, "exit_code": 0, "outputs": {}}
        req = self.client._build_request("POST", "/api/v1/workers/steps/complete", body=body)
        try:
            urllib.request.urlopen(req, timeout=20).read()
        except urllib.error.HTTPError:
            pass  # rejecting the late completion is what fencing should do
        reaper.join(timeout=10)

        if not reaped:
            return  # the reaper could not run in the gap: no race, nothing to check
        step = self.ctx.run_repo.get_step(run["id"], "build")
        run_now = self.ctx.run_repo.get_run(run["id"])
        self.assertEqual(
            (step.status, run_now.status), ("failed", "failed"),
            "reaper 已因租约过期把步骤判为 failed，迟到的完成上报又把它改成了 " + step.status,
        )


if __name__ == "__main__":
    unittest.main()
