# T103 — the scenario failure-as-value contract (re-audit #12, the tranche with teeth)

**Cowork spec, 2026-12-08.** The first of re-audit #12's two remediation tranches, and the only one that
touches `src/` behaviour. It closes **three findings that are one hole**: the scenario layer's §3.4
promise — *failure is a returned value, never a raise* — is violated on two input shapes the R3 capstone
surfaced, and the fix is the typed-sibling contract my #12 scope queued (T102 finding 4), now load-bearing
rather than a nicety. This is also the remedy the re-audit named for F-12.6 and F-12.7 together.

## The hole, in three findings
- **F-12.6** — `scenario.py:113`'s per-book refusal is `all(shocked is original for model in models)`,
  which is **vacuously true over zero models**: an empty `assignment` refuses with *"no model in this book
  carries any factor this scenario shocks"*, pre-empting `value()`/`pricing_request.py:60`'s correct
  diagnosis *"the pricing configuration assigns no model to {type}"*. And it **raises** `FactorNotApplicable`
  out of a path (`scenario_value`, typed `| PricingFailure`) whose `refusal_as_value` catches only
  `CurveNotBumpable` — so the raise escapes. The contract R3.1 was built to keep, broken by the T102 guard
  meant to protect it.
- **F-12.7** — a scenario on a book whose model carries a market *without* the shocked asset: the **base**
  path *returns* a `PricingFailure` ("no equity data") while the **shocked** path *raises* `KeyError`
  ("cannot bump ACME") at `equity_spot_bump`'s `market.equities[asset]`. `scenario_pnl`'s base early-return
  is accidentally the only thing keeping that book from a raw raise, and **no test covers it** (why the B2
  mutation survived). This is T102 finding 4's absent-asset route, proved a real hole by measurement (not an
  equivalent mutant).
- **T102 finding 4** (the typed sibling, ruled 0542) — the absent-asset `KeyError` must become a **typed
  refusal sibling** at the L1 asset-narrowing, exactly as R3.1 ruled for `CurveNotBumpable`: not a bare
  `KeyError`, not `FactorNotApplicable` overloaded, not a change to R2.1's single-trade loudness.

## The obligation (NOT the mechanism — §4 obligation-not-form, mechanism is Code's at build)
The spec names what must hold; Code measures and rules the exact types/call-sites.
1. **No raise escapes a `| PricingFailure` boundary.** `scenario_value` and `scenario_pnl` return a
   `PricingFailure` for every market/assignment they cannot shock — the absent asset, the non-bumpable
   curve (already), the empty assignment. A test asserts *no* exception leaves those two functions across
   the whole malformed-input set.
2. **The empty-assignment case defers to the real diagnosis.** A book with no model assigned to a product
   type must surface `value()`'s *"assigns no model to {type}"* `PricingFailure`, **not** the scenario
   layer's "nothing carries this factor" message. The per-book refusal fires only when there **were** models
   and **none accepted** — never vacuously over zero.
3. **Absent asset is tolerated PER TRADE, refused/returned PER BOOK** — the same split as the absent-field
   (`FactorNotApplicable`) case and `book_greek` (R2.4). A scenario shocking `ACME` must leave a trade whose
   model carries no `ACME` **unchanged** (zero contribution to that factor — correct, the trade has no such
   exposure), via a typed sibling `applied_to` tolerates. A trade that is **unpriceable at base** (its market
   has no equity at all) returns the **same** `PricingFailure` from the shocked path as from the base path —
   the two must agree (F-12.7's asymmetry is the bug).
4. **The single-trade path stays loud.** A single-trade greek asking for an asset its model never carries is
   a malformed request and keeps raising (R2.1 pins it); only the **book/scenario** boundary tolerates.

## Oracles (RED-first, §4)
- **Contract oracle (the anchor):** a parametrised malformed-input suite — empty assignment, a trade lacking
  the shocked asset, an unpriceable-base book, a non-bumpable curve — asserts each returns a
  `PricingFailure` (never raises) **and names which failure** (the refusal-oracle clause, §4: pin *which*
  guard fired, so the empty-assignment case returns the `value()` diagnosis and not the scenario message —
  otherwise a mutation swapping the two is invisible). This is F-12.7's missing coverage and F-12.6's fix in
  one.
- **The base==shocked identity for an unpriceable trade:** base and shocked paths return the *same*
  `PricingFailure` — exact, and it is what the F-12.7 mutation (dropping the base early-return) must now die
  to.
- **Per-trade tolerance is non-degenerate:** the book holds a trade that **does** carry the shocked asset
  beside one that does **not**, so "leave the second unchanged" is a real zero-against-nonzero, not a vacuous
  all-zero (the T92/T33b family). A mutation making the absent-asset case raise (reverting the typed sibling)
  must die; a mutation making it tolerate *the present-asset* trade too (swallowing a real shock) must die.
- **The mutations that must now die** (from the sweep): the vacuous `all()` over zero models (F-12.6); the
  dropped `scenario_pnl` base early-return (F-12.7); the absent-asset raise instead of the typed sibling.

## Degeneracy premises (§4 / §9)
- The malformed-input fixtures must each **reach a distinct guard** — an empty-assignment book, a
  present-asset-plus-absent-asset mixed book, an unpriceable-base book — so the refusal-oracle can tell them
  apart (two guards catching one case indistinguishably is F-10.1 / the refusal-oracle clause).
- The absent-asset fixture is the invariant of the whole tranche: without a trade that genuinely lacks the
  shocked asset beside one that carries it, F-12.7's hole cannot be exercised.

## Pieces, layer, reuse (anchors GREPPED — all present)
- `risk/scenario.py` (`applied_to:71`, the per-book refusal `:113`, `scenario_value:125`, `scenario_pnl:140`
  with the base/shocked early-returns `:148/:151`); `risk/bumps.py` (`FactorNotApplicable:41`,
  `refusal_as_value`, `equity_spot_bump:83` — where the absent-asset `KeyError` originates at
  `market.equities[asset]`); `engine/pricing_request.py` (`value:75`, the correct diagnostic `:60`). The
  typed sibling mirrors R3.1's `CurveNotBumpable` (same construction, same single-homed conversion). Layer
  **L1** (the sibling raised at the narrowing) + **L5** (the toleration/return); nothing above imported.
  `fields` ≤5 (no new value object expected).

## Provenance / gates
- Provenance headers unchanged; `acyclic`/`layers`/`fields` green. **No `references.md` change**
  (remediation, oracle = the catalogue + the §3.4 contract). Version → next in sequence; floor from the
  collected count (new contract tests raise it); one `CHANGELOG` entry. The §4 refusal-oracle clause and
  §3.4 are the governing rules; cite them, not a source.

## After T103
T104 (the test/tooling + cleanup remediation — F-12.1/2/3/4/5/8/9) and then the queued OI-10 tranche; re-audit
#12 closes on T104's merge (or T103's, if Code folds — but the contract src change wants its own tranche).
Then the track swings to **FX** (its FX1 spec mine at the arc open).
