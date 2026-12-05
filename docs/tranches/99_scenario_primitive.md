# T99 — R3.1: the scenario primitive + a single scenario reprice (and the `book_risk` refusal contract)

**Cowork spec, 2026-12-05.** R3 opens (scenario / P&L — the next structural column of "risk a position").
R3.1 builds the **scenario**: reprice a book under a *finite* market shock, and the scenario P&L that
falls out. It opens by closing the one contract R3 reprices through — `book_risk`'s refusal — so the
L1→L5 failure-surfacing boundary is settled before anything is built on it.

## Target
- **(a) Close the `book_risk` refusal contract** (the 0516 R3-open item): `book_risk` is typed
  `-> BookRisk | PricingFailure` but currently *raises* on a non-bumpable curve handle (the L1 narrowing's
  bare `TypeError`), so the type lies. A non-bumpable handle must become a **returned `PricingFailure`**.
- **(b) The `Scenario` primitive** — a **composable, finite** market transformation (spot −20%, vol +10pts,
  curve +50bp, …): `Scenario` applied to a `MarketSnapshot` → a new, shocked snapshot. A scenario is a
  *composite* of the R2.1 bumps, not an infinitesimal one.
- **(c) `scenario_value(position, model, scenario)` and the scenario P&L** — reprice the book under the
  shocked snapshot (through `mark_to_market` / the R1 `Position`), and the scenario P&L `= shocked_value −
  base_value`.

## Pieces, layer, reuse (anchors GREPPED at spec time — all present)
- **Reuse the R2.1 bump primitive** (`market/bump.py` — `bumped_equity_spot`, `bumped_zero_rates`, the
  single-pillar bump, `rolled_to`): a `Scenario` is a **composition** of these, applied to the frozen
  snapshot to produce a new frozen snapshot. `bump.py`'s own docstring already frames "a scenario is a
  reprice under a shifted snapshot" — R3.1 formalises the *composition* and the *finite* magnitude.
- **Reuse R1**: `Position`/`PricingRequest`/`mark_to_market` (`engine/mtm.py`) and `book_risk`
  (`risk/book_risk.py`). `engine/position.py` already notes R2-estimate and R3-scenario "meet the identical
  question", so the shared path exists.
- **Layer L5** (consumes `mark_to_market`/`price` + the L1 bump; nothing above imported). The `Scenario`
  type itself is L1-adjacent (it transforms a snapshot → snapshot) but is *applied* at L5 where the reprice
  lives — Code rules the exact home at build; `acyclic`/`layers` green. `fields` ≤5.

## The `book_risk` contract fix (a) — the mechanism, ruled in principle (0516)
A function advertising `| PricingFailure` makes §3.4's failure-is-a-value promise and must keep it. The L1
curve-handle narrowing stays **loud** for a genuinely malformed market (a raise is right at L1 for a
programming error), but at the L5 boundary `book_risk` must surface a non-bumpable handle as a *value*.
**Preferred mechanism** (Code confirms at build): the narrowing raises `FactorNotApplicable` (the catchable,
typed condition, per F-11.1's direction) and the risk layer converts it **uniformly** to a `PricingFailure`
— not a bare `except TypeError` (which would swallow a malformed model as a confident failure, the
refusal-oracle hazard). **RED-first:** a book with a non-bumpable handle returns a `PricingFailure` (not
raises), and the refusal names *which* condition (the §4 refusal-oracle clause — pin the guard, not just
the outcome).

## Oracles (RED-first, §4) — the catalogue is the oracle (structural arc)
1. **A scenario reprice is an EXACT identity, not an approximation.** `scenario_value` = the book repriced
   under the shocked snapshot, through the *same* engines (the verified catalogue); the scenario P&L is
   `shocked − base` by construction. Oracle: the shocked reprice equals an independently-constructed reprice
   against a snapshot built by applying the same shifts by hand (different code path), to ~1e-12 — exact,
   not banded (a finite deterministic reprice has no sampling error; an all-MC book carries its paired SE
   per R2.3, but the *identity* is exact on the means).
2. **Composition is ORDER-INDEPENDENT for independent factors, and the interaction is asserted where they
   are not.** Applying (spot shock) then (curve shock) equals (curve) then (spot) **when the factors do not
   interact** — assert equality to ~1e-12; and where they *do* interact (a shock whose effect depends on
   another's — e.g. a vol shock composed with a spot shock on a vega-convex book), assert the joint ≠ the
   sum of singles and name the interaction term, rather than hide it. The degeneracy premise: the book must
   be **non-trivially exposed to both** factors, or order-independence is vacuous (a book with no vega sees
   no vol shock).
3. **The shocked snapshot is ISOLATED — the base is unmutated** (the R2.1/R1.5 immutability oracle, here on
   the scenario path): applying a `Scenario` returns a new frozen snapshot; the original prices the same
   base value afterwards. A mutation leaking the shock into the base dies.
4. **The scenario MOVES the book** (the non-degeneracy premise): `shocked_value ≠ base_value` at the factor
   under test, asserted, so a no-op scenario (a dropped shift) is caught — the "fixture must make the two
   branches differ" refrain.
5. **A settled trade contributes ZERO scenario P&L** (invariant 6, the standing R-track premise): a book
   holding a settled trade shows the same scenario P&L as the book without it; a settled-in-the-money
   fixture reaches the branch (T88's premise), so zero is the guard speaking, not the moneyness.
6. **`book_risk` returns, never raises** (a) — the refusal-contract RED above, pinning which guard fired.

## Degeneracy premises (§4 / §9 — the standing premises carry)
- **The scenario is FINITE and MATERIAL** — a shock small enough to be a greek is the wrong test (that is
  R3.2's convergence story); R3.1's shock is a real stress (spot −20%, not −0.01%), and the book is exposed
  to it.
- **≥2 factors with genuine interaction for oracle 2** — a vega-convex book under a vol×spot shock, so the
  joint-vs-sum interaction is non-zero and order-independence is a real claim on the independent pair.
- **A settled-ITM trade for oracle 5** — the invariant-6 branch reached and distinguishable from PV-0.
- **The `book_risk` fix fixture supplies a non-bumpable handle** (the input the guard rejects — the T33b
  input-population premise: the suite's books are otherwise all well-formed, so the rejecting branch is
  never exercised unless a counter-fixture supplies it).

## Provenance / gates
- Provenance headers; `fields` ≤5; `acyclic`/`layers` green. **No `references.md` change** — R3 is a
  structural arc; its oracle is the catalogue + the exact-reprice/composition identities, not a new source.
- Version → **v0.101.0** (hold `0.x` through R5 — a 1.0-ish stamp is false until scenario/P&L, lifecycle and
  VaR deliver the risk half, §1); floor from the collected count; one `CHANGELOG` entry.
- **Status page:** a new **Scenario / P&L (R3)** column opens — `Scenario`, `scenario_value`, the scenario
  P&L its first entries; the `book_risk` contract row flips to returns-a-failure.
- `slow`: a scenario reprices the whole book once per shock; for an all-MC book that is paths, but a single
  deterministic reprice is cheap. **Measure CI, not local** (§9). The new PR/`main` tier applies — a heavy
  scenario fixture, if any, is `--fast`-skippable only if it is one named file tied to a ledger entry, not a
  list.

## Out of scope (→ R3.2+)
- **P&L attribution / the explain** (R3.2 — the decomposition identity + the residual convergence rate, the
  T25 detector; where R2's greeks are proven to explain the move). R3.1 produces the *scenario P&L*; it does
  not yet *attribute* it.
- **The mixed-book scenario + explain capstone** (R3.3).
- **A named scenario library** (historical/regulatory stress sets) — §6/pull: the machinery is R3.1; a
  specific library is pulled when a desk needs those named shocks.
- **VaR / ES** — the statistical-oracle tier, R5's question, not R3's.
