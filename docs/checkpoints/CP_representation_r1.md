# Checkpoint — R1: representation & mark-to-market (the FIRST structural arc)

**Closed 2026-11-28 at `v0.88.0`, ~3385 tests, twelve gates.** The structural track's opening arc, and the
first that is **architecture-first, not book-grounded**: it built the §0-promised representation layer
*above* the 45 pricers without touching one of them, oracled against the verified catalogue and the §3
contract. The pivot Bernardo called for 2026-11-24: from *a verified pricing library* toward *a
provider-replacement that represents, values, and risks a book*.

## What was built (T81–T86)
- **T81 — the live status instrument** — a committed `tests/tooling/status.py` that generates `STATUS.md`
  from the tree with a CI **drift gate**, so coverage is a drift-proof scoreboard the track fills. `v0.83.0`.
- **T82 — `Trade`** — product + **dimensionless** units + direction; `trade_value == direction·units·price`.
  `v0.84.0`.
- **T83 — `Position`** — a multi-product collection; the book SE combines **linearly** (forced: §3.1
  referential transparency ⇒ shared-seed MC errors are correlated, not independent — quadrature would
  understate). `v0.85.0`.
- **T84 — `PricingRequest`** — an **explicit** `{product_type → model}` assignment (a product does not
  determine its model — one-to-many) + the **as-of-date** semantics (one date or refuse). `v0.86.0`.
- **T85 — `MtMReport`** — the per-trade breakdown; **signed** accrued scaling (a short owes its accrued) vs
  **unsigned** SE; clean/accrued oracled by a known-accrued test pricer (engine-dormant in production).
  `v0.87.0`.
- **T86 — the mixed-asset book capstone** — swap + CDS + equity option, one request → one `MtMReport`,
  reconciled against a manual composition + a one-shock scenario preview (the R3 seam). `v0.88.0`.

`Portfolio` (a hierarchy of positions) is **deferred (§6)** — a flat multi-product `Position` is the book;
hierarchy waits for a consumer. Representation reads **4 of 4** on the scoreboard.

## Method events worth carrying
- **The §3 ENGINE CONTRACT is the structural track's semantic authority** (as the held source is for a
  literature arc): T82's SE scaling came from §3.7, T83's SE combination from §3.1. Read the contract before
  guessing a representation's semantics.
- **The obligation-not-form clause paid its rent twice:** writing the SE combination as an obligation (not
  `√ΣSE²`) let T83 discover the linear truth; a pre-committed formula would have shipped an understated book
  SE. (And my spec pre-committed a wrong value/claim four+ times across the arc — all caught at build.)
- **Standing R1 premises (in `docs/arcs/R1_representation_mtm.md`):** the registered-test-pricer fixture with
  known values; the estimate-population requirement; dimensionless units; the §3-contract-is-authority rule;
  the **test-pricer-only-axis** ceiling (T85 — no production backstop, harden single-killers proactively);
  the **guard-fall-through** watch (T84 — pin *which* guard refuses). The last two are candidate §4/§9 clauses
  on a second instance (R2 is the likely second for both).
- **Every ruling made the unit *smaller and more honest*** — T82 shrank to nine lines; the catalogue + the
  contract did the oracle work.

## Deferred (the forward hooks → `to_go_deeper`)
- **A real MC band through the book** (config-aware dispatch, or a cheap registered MC pricer) — no oracle
  shows a real SE flowing `trade_value → combine → total`; **R2's to rule** (greeks of an estimate hits the
  same wall).
- **Independent per-trade MC seeding** (so the book SE tightens from linear to quadrature).
- **Engines decomposing `accrued`** (so clean/dirty is live in production, not only under a test pricer).
- **The cashflow ladder** + the **schedule/calendar rework** (holiday/business-day engine) — a later R-arc.
- **`Portfolio` hierarchy**, the **scenario engine** (R3 — T86 built only the seam).

## Where this sits
First structural arc closed; R1 fills the **representation + mark-to-market** columns of the 1.0 purpose.
Next, after **re-audit #10**: **R2 — greeks** (the agreed sequence is R1→R2 before swinging to the FX
literature arc). The two-track rhythm is now running: a literature decade (T1–T80), then the structural turn.
