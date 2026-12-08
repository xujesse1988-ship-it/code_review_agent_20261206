# HarborLedger Architecture

## 1. Layered Modular Monolith

HarborLedger organizes domain logic under `server/modules/<domain>` with shared infrastructure in `server/db` and `server/shared`, HTTP wiring in `server/app.ts`, and typed client libraries under `client/`.

```
client/ (SDKs, QueryCache, RetryPolicy, BillingStore, WorkspaceStore)
   |
   v  HTTP JSON Envelope ({ ok, data } / { ok, error })
server/app.ts (Routing, Auth Middleware, Validation)
   |
   +--> server/modules/{workspace,auth,audit,wallet,pricing,metering,invoice,webhook}
   |
   +--> server/db/database.ts (node:sqlite WAL, BEGIN IMMEDIATE transactions)
```

## 2. Concurrency & Consistency Patterns

- **SQLite Write Serialization**: `HarborDatabase` opens connections with `journal_mode = WAL`, `busy_timeout = 5000`, and `foreign_keys = ON`. Top-level `transaction()` blocks acquire `BEGIN IMMEDIATE`; nested calls use `SAVEPOINT`.
- **Atomic Conditional Updates**: State transitions execute conditional `UPDATE` statements and check `changes` rather than relying on stale pre-reads.
- **Deterministic Clocks**: Services accept an injected `Clock` (`SystemClock` or `FixedClock`) so time-sensitive expiry, token TTL, aggregation windows, and webhook replay tolerances are deterministic.
