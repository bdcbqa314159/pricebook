# R4.2 — the remembered fixing (the shell owns an observed reset, as it owns realized cash)

*(Renumbered 118 → 119 at commit: T118 was the Windows path-assertion fix, merged at v0.119.1.
Content unchanged.)*

**Cowork spec, 2026-12-24.** The second R4 tranche (`docs/arcs/R4_lifecycle_xva.md`). R4.1 gave the shell a
realized-cash account for settled flows; R4.2 gives it the other half of what a position **remembers over
its life** — an **observed fixing**. A floating/indexed coupon's reset is a *projection* before its fixing
date and a *fact* after it; the shell observes that fact at the fixing date and carries it, so a later
reprice reads the **observed** reset, not a re-projection. Structural arc — oracle = the verified catalogue.

## Why this is a lifecycle event, not just a market datum (and why market-as-a-parameter forces it)
R4.1 ruled `advance(book, to, market)`: the caller supplies the market at *t*, and the shell never computes
market data. A later market-at-*t* is a **projection** — it carries today's forwards, not necessarily a
faithful record of a print published months ago, and even where it does, pinning the past reset to a
*re-statement* of it is wrong: **a fixing is realized at its fixing date and is a fact thereafter**, exactly
like realized cash. So the shell must **own** observed fixings the way R4.1 made it own realized cash:
observe at the fixing date from the market supplied then, remember, and inject the remembered reset into any
later mark. Remembering a fact is not computing (§2) — projecting one is, and that stays the provider's.

## Target — a product worth having
- The lifecycle book **observes** a fixing at its reset/publication date (from the market at that advance
  step) and **remembers** it, so `total_mark` at a later date reads the **observed** value for the past
  reset while future resets still project from the supplied market. The observed-fixing state sits beside
  realized cash as a second thing the shell remembers.
- Fixture product: the **inflation YoY leg** — the one catalogue product that reads a *historical reset*
  (`market.fixing_series.reference_level`), so the past-reset path is real, not invented. (A rate-fixing
  series for a floating IRS leg is `to_go_deeper` — the IRS engine projects all resets today; pulled when a
  seasoned floating-rate book is the target.)

## The oracle discipline (structural — the teeth are a DISTINCTION, as R4.1's was)
1. **The remembered-fixing reprice reads the OBSERVED value, not the later market's — the correctness
   anchor.** Advancing past a reset date and marking reads the fixing the shell observed, and a mutation
   that **re-reads the later market** (re-projects or re-states the past reset) must die — **but only when
   the observed value differs from what the later market would give.** The non-vacuous premise is the
   **fixing surprise**: the observed reset ≠ the later market's projection/print (else the two are
   indistinguishable — the τ=1-family "a fixing observed at the forward is invisible", the layer's R4.2
   degeneracy). This is a DISTINCTION, not a telescoping identity (the composition "inject the remembered
   fixing into `fixing_series` then mark" telescopes if construction and mark share the series, so it is the
   guard; the anchor is that observed-vs-projected give *different* marks, pinned against an independent
   computation of the observed coupon).
2. **Observe-once / idempotent (§3 lifted to L6).** A fixing observed at its date stays fixed; a later
   advance under a different market does **not** re-observe it at that market. A mutation re-stating a past
   fixing from a later advance's market must die — the observation is pinned to the **fixing date's**
   market (market-as-a-parameter: observed at the step that crosses the fixing date).
3. **Composition with R4.1 settlement.** A past coupon whose amount is set by an observed fixing settles
   into realized cash **at the observed amount** — R4.1's value conservation carries, now for a flow whose
   size R4.2 determines. A mutation settling the coupon at a *projected* amount breaks conservation against
   the observed cash.

## Degeneracy premises (§4 / §9)
- **The observed reset ≠ the later market's value** — the fixing surprise; else oracle 1 is vacuous (the
  tenth-shape / τ=1 family, specialised to a fixing). Build the fixture so the realized print departs from
  what the later snapshot's forward would project.
- **A product with a PAST reset** (a seasoned YoY leg whose reset date is behind the mark date), and the
  **reset date straddles the advance** — else nothing is observed (R4.1's straddle premise, now for a
  fixing; the F-1.2 systemic-fixture warning: a fixture whose reset is at or after the mark date never
  exercises the remembered path).
- **A future reset still projects** in the same book, so the oracle distinguishes "past → observed" from
  "future → projected" rather than freezing the whole curve (a book of only-past or only-future resets is
  degenerate).

## Pieces, layer, reuse (anchors GREPPED, 2026-12-24 — all present)
- **Layer L6**, extending R4.1's `shell/lifecycle.py` (`LifecycleBook`/`advance`). The remembered-fixing
  state is a second remembered field beside `realized` (the shell's `fields` ≤5 still holds — group if it
  pushes the limit, §6/§7 vocabulary). `advance` returns new state, never mutates; the observed fixings are
  injected into the mark's `fixing_series`, the shell **supplying** state it owns, never re-deriving market.
- Reuse `market/fixing_series.py` (`FixingSeries`/`reference_level` — the historical-reset read), the
  **inflation YoY engine** (`engine/yoy.py`/`engine/inflation.py` — the past-reset consumer), R4.1's
  `advance`/`total_mark`, `is_historical`, `Money`. **Market-as-a-parameter** (R4.1 ruling) throughout:
  observe from the market at the crossing step, mark under the market at *t*.
- `crosscheck: none — a stateful shell over the pure core` (the mark is the engine's, cross-checked).

## Provenance / gates
- Provenance headers; `acyclic`/`layers`/`fields` green (L6 still imports only downward). **No
  `references.md` change** (structural; the inflation reset formula is already `worked-from` from the
  inflation arc). Version → next; floor from the collected count; one `CHANGELOG` entry. **Status page:**
  the L6 row's capability grows (settlement + a remembered fixing).

## After R4.2
R4.3 (exercise / early termination — the post-event state), R4.4 (XVA-on-position — netting-set CVA/FVA),
R4.5 (the capstone — a live book over its life). Per `docs/arcs/R4_lifecycle_xva.md`.
