# T92 — R2.4: book-level and bucketed greeks (risk on the R1 Position)

**Cowork spec, 2026-12-01.** R2.1–R2.3 built greeks of a single priceable (FD, analytic, MC-estimate).
R2.4 lifts them to the **book**: the greek of a `Position` against a market, and the **bucketed**
decomposition a desk actually reads — delta per curve pillar (key-rate), vega per vol point. This is the
"risk a *position*" line of the 1.0 purpose, one column over from R1's mark-to-market. It is also where
the **per-path engine interface** is built against its second consumer (ruled 0492).

## Target
- **`book_greek(position, model, factor)`** (L5) — a greek of the whole `Position`: bump the **shared**
  snapshot/model **once**, reprice every trade through `trade_value`, sum. The book greek is the sum of
  the trade greeks (greeks are additive), and it carries the **shared** bump's structure — not a sum of
  independently-bumped trade greeks.
- **Bucketed greeks:** **delta/rho per curve pillar** (bump one pillar, reprice — the key-rate greek) and
  **vega per vol point** (bump one surface point, reprice). A vector of sensitivities, one per bucket.
- The MC half of the book: a book holding **more than one MC-priced trade** banded from **paired paths on
  a common seed across the trades** — the R2.3 lesson at book level (the band is from the book's paired
  paths, never a sum of trade SEs).

## The common seed across the book is AUTOMATIC, not imposed (ruled 0494, grounding Code's 0493 catch)
Code's 0493 question — should a book *impose* a common seed, or merely observe it — resolves on the R1
architecture: `PricingRequest.assignment` is keyed **by product type**, so two same-type MC trades
resolve through `resolve_models` to the **same house model**, carrying **one** `MonteCarloConfig`, one
seed, one draw stream. T91 established that two calls on one config consume **bit-identical** draws
whatever the forward is. So same-model MC trades in a book are **already** common-random-numbers,
path-aligned, by construction — the book greek pairs across them on that shared stream, and no
"impose a seed" machinery is built (that would be the §6 speculative hook, and it would contradict the
by-type assignment). This is *why* the second consumer is real rather than one consumer in two hats: the
pairing the protocol serves exists in the tree already. **Code's instinct to measure first stands** — the
build confirms same-model trades draw identical streams (the R2.3 direct-pairing assertion, now across
trades); if any engine seeded from something trade-specific the pairing would silently degrade, which
oracle 4's direct draws-identical assertion catches. A book of trades on **different** models (different
factors) shares no stream, but a single factor's greek only moves the trades sensitive to that factor —
which price through one model and share the seed — so the pairing is coherent exactly where it is needed.

## The per-path engine interface — built here, the shape ruled at 0492
R2.3 reached past `dispatch` into one engine's payoff generator; that was one consumer, so §6 forbade the
abstraction. A book-level FD greek over a Position with ≥2 MC-priced trades is the **second consumer**, so
the abstraction is built now, in the ruled shape:
- **The abstraction lives on the ENGINE, not the greek:** an MC engine exposes
  `per_path_payoffs(product, model, config) → samples` (the per-path undiscounted payoffs on the config's
  seed). The greek stays **payoff-agnostic** — it owns only the differencing and the band — so L5 never
  knows a payoff. Rule-of-two is met (R2.3's equity-vanilla MC + this tranche's second MC-priced trade in
  a book); the protocol is concrete and frozen, generalised no further than its two consumers share.
- **The book MC greek SE comes from the per-path SUM across trades** on the common seed: the book's bumped
  payoff per path is `Σ_trades units·per_path_payoff`, and the greek's band is the SE of *those* summed
  per-path differences (T17/the 78× lesson — a sum of trade SEs would be the wrong band, and for
  correlated trades wrong by a large factor). An exact-priced trade contributes an exact per-path constant
  (zero variance); the mix composes.

## Pieces, layer, reuse (reuse anchors GREPPED at spec time — all present)
- **New single-pillar curve bump** in `market/bump.py` (alongside `bumped_zero_rates` parallel / `rolled_to`):
  bump **one** pillar, leave the rest, re-interpolate — the key-rate bump, contrast T90's parallel shift.
  Its own isolation oracle (the T90 shape): the bumped curve differs from the base at exactly that pillar's
  neighbourhood and nowhere the interpolation does not reach.
- **New single-point vol bump** (extend `volatility_bump` / the surface): bump one `(strike, expiry)` node,
  reprice — the vega bucket.
- **Build on R1**: `Position` (`products/position.py`), `Trade` (`products/trade.py`), `MtMReport`
  (`products/mtm_report.py`), `trade_value` (`engine/trade.py`), `mark_to_market` (`engine/mtm.py`) — all
  confirmed present. The book greek reuses `trade_value` to reprice; it does **not** reimplement pricing.
- **Build on R2**: `finite_difference_greek` (the per-trade FD), `risk.mc_greeks` (the paired band),
  `risk.analytic_greeks` (the exact targets for the reconciliation oracle).
- Layer **L5** (consumes `trade_value`/`price` + the L1 bumps; nothing above imported). `fields` ≤5 — a
  bucketed result is a vector keyed by pillar/point; if it wants a value object, keep it concrete/frozen.

## Oracles (RED-first, §4)
1. **Additivity — the book greek equals the sum of trade greeks** (greeks are linear): `book_delta =
   Σ units·trade_delta`, exact for the analytic/exact-priced trades. The requirement the finance forces;
   a mutation dropping or double-counting a trade dies here **provided the fixture is non-degenerate**
   (see premises — trades with *different* greeks).
2. **Bucket reconciliation — Σ buckets = the aggregate greek** (the cross-product oracle, different code
   each side): the per-pillar rhos **sum to the T90 total (parallel) rho**; the per-point vegas sum to the
   total vega. A bucketing that misattributes or drops a pillar breaks the sum though each bucket may look
   plausible. The strongest oracle in the tranche — it ties the new decomposition to the verified aggregate.
3. **Bucket localisation — a bucket is ZERO where the trade has no exposure to that pillar/point**: a trade
   whose cashflows touch only the 2y pillar shows zero 5y-bucket delta. Catches a bump that leaks across
   pillars (the isolation oracle on the decomposition). Requires a non-flat curve with **distinct** pillar
   sensitivities (premise below).
4. **The book MC greek converges to the analytic book greek within `k·SE`**, the SE from the book's
   **paired per-path differences** (oracle-1 additivity holds on the *means*; this bands it). And the
   **CRN pairing across trades is asserted directly** (the two book-reprice legs consume bit-identical
   draws per trade — the R2.3 direct-pairing oracle, now across a book), with the independent-seed band
   blow-up as the companion that proves it load-bearing.
5. **The per-path protocol's second consumer is real — PROVEN by an OFFSETTING book, demonstrated not
   asserted.** A book of two largely-offsetting same-model MC trades (a long and a short at nearby strikes)
   has a net-book-delta SE **far smaller** under the path-aligned per-path sum than under quadrature of the
   two trade SEs — because the offset happens path-by-path (the T91 78×/CRN lesson, now across trades).
   Measure that ratio. If it were ~1 the protocol would be illusory (Code's "one hat") and quadrature of
   trade SEs would suffice; the offsetting fixture is what forces it large and so proves the book genuinely
   needs the per-path interface, not just the reported SEs. Assert both MC trades route through
   `per_path_payoffs` and the book band is the summed per-path series.
6. **Invariant-6 / settled trade contributes zero** — a book holding a trade that has settled (PV 0,
   invariant 6) contributes **0** to every book greek, not a spurious sensitivity; a greek of a settled
   trade is zero (T90's `test_an_EXPIRED..._has_ZERO_theta_and_rho` at book level).

## Degeneracy premises (§4 / §9 — the standing premises, several live here at once)
- **≥2 trades with DIFFERENT greeks.** A single-trade book makes `book_greek = trade_greek`, invisible to
  every aggregation bug (the single-element-collection degeneracy); an all-identical book hides a
  double-count/drop (the uniform-population degeneracy). The fixture carries trades whose greeks differ in
  sign and size, so a dropped or doubled term moves the sum measurably.
- **≥2 MC-priced trades, and for oracle 5 they must OFFSET** (the estimate-population premise, the per-path
  second-consumer premise, *and* the symmetry-breaking premise): a book with one MC trade cannot exercise
  cross-trade pairing, and a book of two *aligned* (non-offsetting) MC trades hides it — the per-path sum
  and quadrature give nearly the same SE when the trades do not cancel, so the protocol looks unnecessary
  (the T29 "fixture must break the symmetry the mutation exploits" family). The offsetting long/short
  fixture is what makes the per-path-vs-quadrature gap large and the second consumer visible.
- **Non-flat curve with DISTINCT pillar sensitivities** — a flat curve makes every pillar bucket identical,
  so a misattributed pillar is invisible (the T90 near-miss at bucket level); and a trade localised to one
  pillar is needed for oracle 3. State the premise (the buckets differ at the maturities under test).
- **Each bump in its own measured regime** — the single-pillar bump's noise floor is not the parallel
  shift's; the single-point vol bump's is not a flat vega bump's. Measure per bucket type.

## Provenance / gates
- Provenance headers; `fields` ≤5; `acyclic`/`layers` green. **No `references.md` flip** (this is the
  catalogue's own composition — additivity and the bucket reconciliation are requirement oracles the
  finance forces, not a new source; `PAGES-2018` stays `in-hand`, 0492).
- Version → **v0.94.0**; floor from the collected count; one `CHANGELOG` entry.
- **Status page:** `book_greeks` moves to **built** (the Greeks column's book-level row); the bucketed
  decomposition is the desk's actual risk report, the R1 `Position` finally risked.
- `slow`: a bucketed book greek reprices the book **once per bucket per trade** — the heaviest greek yet,
  and the MC trades reprice many paths. **Measure CI, not local** (§9). Lossless-first (share one draw set
  across the buckets of one trade — the OI-5 pattern, now the second consumer that pattern anticipated);
  if it still tips, a ledgered `slow-test-exempt` with a named removal trigger — **do not trim the bucket
  reconciliation or the cross-trade pairing sweep**, they are the load-bearing oracles (§9).

## Out of scope (→ R2.5 / R-track)
- **Second-order / cross** (cross-gamma, vanna, volga — R2.5, the arc capstone + the mixed-book full greek
  report).
- **AAD / adjoint** bucketed greeks (`SAVINE`, not held) — the speed pull when a large book makes
  bump-and-reprice too slow; a later R-track tranche, recorded in `to_go_deeper`.
- **Scenario/stress** proper (R3) — a bucketed greek is a *local* sensitivity; a finite shocked-snapshot
  reprice is R3, a different quantity.
