# HarborLedger Billing Rules

## 1. Monetary Representation

- All ledger, invoice, coupon, and refund quantities use safe integer cents (`1 USD = 100 cents`).
- Unit prices in tiered plans use integer micro-cents (`1 cent = 10,000 micro-cents`). Conversion to cents rounds half-up: `Math.floor((microCents + 5000) / 10000)`.
- Splitting an integer cent total across weights uses Hamilton's largest-remainder method so allocated parts always sum exactly to the original total.

## 2. Progressive 1-Based Inclusive Tiers

- Tier `k` covers units `[fromUnit, toUnit]`. Tier 1 starts at `fromUnit = 1`.
- Each subsequent tier starts at `prev.toUnit + 1`; the final tier has `toUnit = null` (unbounded).

## 3. Coupons & Refunds

- Minimum subtotal (`minSubtotalCents`) is checked against pre-discount `subtotalCents`.
- Fixed discounts never exceed `subtotalCents`.
- Percentage discounts use `Math.floor((subtotalCents * percentBps) / 10000)` and are clamped to `maxDiscountCents` (if configured) and `subtotalCents`.
- Refunds require `invoice.status === 'paid'` and a positive `amountCents`; the total refunded across all refunds of an invoice never exceeds `paidCents`.

## 4. Metering Time Windows

- All usage timestamps are normalized to UTC.
- Hourly buckets truncate to `YYYY-MM-DDTHH:00:00.000Z`.
- Daily buckets truncate to `YYYY-MM-DDT00:00:00.000Z`.
