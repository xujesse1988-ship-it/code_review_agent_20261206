# CLAUDE.md — OrbitForge Engineering Guide

OrbitForge is a multi-tenant CI/CD pipeline orchestration engine, distributed worker lease manager, content-addressed artifact store, and cron schedule dispatcher written strictly with the Python 3.12+ standard library and SQLite.

## Runtime & Testing
- Python `>=3.12` with zero external dependencies.
- Run all unit and integration tests from the repository root:
  `PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py"`
- Use `FrozenClock` (`orbit_forge.shared.clock`) in tests for deterministic timestamps, lease expirations, GC retention, and cron dispatch windows.

## Tenancy
- Every project defines role memberships in `project_members`: `admin`, `maintainer`, and `reader`.

## Worker Leases
- `LeaseStore.claim_ready_step` atomically increments `lease_epoch` and `attempt`.
