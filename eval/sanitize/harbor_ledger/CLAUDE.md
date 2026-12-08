# HarborLedger Engineering Guide

HarborLedger is a multi-tenant usage-based billing, prepaid wallet, metering, invoicing, and webhook delivery platform written in native Node.js v25 TypeScript with `node:sqlite`.

## Runtime & TypeScript Rules

- Runtime: `/opt/homebrew/bin/node` (v25.8.1) executing `.ts` files directly (`node --test tests/*.test.ts`).
- External npm dependencies are prohibited; use only `node:*` built-in modules (`node:sqlite`, `node:http`, `node:crypto`, `node:fs`, `node:path`, `node:test`, `node:assert/strict`).
- Every relative module import MUST include the `.ts` extension (e.g., `import { WalletService } from './service.ts';`).
- Every type or interface import MUST use `import type` or inline `type` (e.g., `import { type WalletAccount, WalletService } from './service.ts';`) to satisfy `verbatimModuleSyntax` and Node ESM type-stripping.
- Do NOT use TypeScript `enum`, `namespace`, or constructor parameter properties (`constructor(private readonly x: T)`). Use `as const` objects with union types and explicit class fields initialized in the constructor.

## Core Domain Invariants

1. **Integer Cents Only**: Every monetary amount, wallet balance, hold, invoice total, discount, and refund is represented as a safe integer in cents (`Number.isSafeInteger`). Floating-point arithmetic on currency cents is forbidden. Fractional unit pricing uses micro-cents (`1 cent = 10,000 micro-cents`) and largest-remainder allocation (`allocateByWeights`) for deterministic splits.
2. **Wallet & Pre-Authorization Holds**:
   - Available balance is always `balanceCents - heldCents`.
   - Releasing or expiring a hold MUST subtract the full `hold.amountCents` from `held_cents`.
3. **API Envelope**:
   - HTTP responses follow `{ ok: true, data }` or `{ ok: false, error: { code, message, details? } }`.
4. **Webhook Signature Verification**:
   - Signature header format: `t=<unix_sec>,v1=<hex_hmac_sha256>`.
