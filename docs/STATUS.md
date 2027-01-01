# pricebook — library status

> **Live status page.** The **inventory block is generated** by `tests/tooling/status.py` from the tree and
> **drift-gated in CI** — a stale page fails the suite, which is the only reason the numbers here can be
> trusted (§7's guarded-not-folklore line, applied to a status page). Everything between the `curated`
> markers is **judgement** — asset-class readiness, the bibliography, the 1.0 scorecard — refreshed by hand
> at each re-audit (§9's (4) pass). Regenerate with `python tests/tooling/status.py --write`.
>
> **IP note:** structure and status only — never a transcribed formula or source line, asserted by the
> instrument's own test — so the page stays safe to render publicly.

<!-- generated:start -->
<!-- --8<-- [start:glance] -->
### Inventory — derived from the tree, regenerated and drift-gated

- **Verification:** **3904** tests (floored in CI), **13** `verify.py` gates plus `ruff` and `pyright`, mutation-swept; **14** whole-tree re-audits
- **Models:** 43
- **Engines:** 52, dispatching **38** `(product, model)` pairs
- **Products:** 27
- **Shell (L6, stateful):** 2

**Greeks and book-level risk are DETECTED, not asserted** — the columns below are derived from the risk layer, so they cannot drift. A hand-curated greeks cell said "Black MC only" and was wrong on this instrument's first run.

| Asset class | Engines | Greek fns | Book-level risk |
|---|---|---|---|
| commodity | 4 | — | — |
| credit | 8 | — | `credit_valuation_adjustment`, `funding_valuation_adjustment`, `netting`, `wrong_way_mc`, `wrong_way_risk` |
| equity | 7 | 4 | `equity_cva`, `sensitivities` |
| fx | 1 | 5 | `fx_greeks` |
| inflation | 5 | — | — |
| rates | 12 | — | `collateral`, `collateralised_capstone`, `mc_exposure` |
| volatility | 7 | — | — |

**Representation (R1) — 4 of 4 built.** Detected by presence, so this column fills itself as the structural track proceeds.

| Piece | Built | What it is |
|---|---|---|
| `Trade` | **yes** | a holding: product + units + direction (R1.1) |
| `Position` | **yes** | the trades held, across any number of products (R1.2) |
| `PricingRequest` | **yes** | what to value, as of when, against which market (R1.3) |
| `MtMReport` | **yes** | a book's mark, broken down by trade (R1.4) |
| `Portfolio` | deferred | a *hierarchy* of positions — deferred, because a flat multi-product `Position` is the book and nothing needs the hierarchy yet |

**Greeks (R2) — 17 of 17 built.** The structural track's second column, detected by presence like R1's.

| Piece | Built | What it is |
|---|---|---|
| `bumped_equity_spot` | **yes** | the bump primitive: a perturbed factor is a new snapshot (R2.1) |
| `finite_difference_greek` | **yes** | the generic FD greek over any priceable (R2.1) |
| `equity_option_delta` | **yes** | the first analytic greek, the FD's exact target (R2.1) |
| `equity_option_gamma` | **yes** | analytic gamma — the chain rule squared (R2.2) |
| `equity_option_vega` | **yes** | analytic vega, per unit of sigma (R2.2) |
| `volatility_bump` | **yes** | the model-level bump: vol is not in the snapshot (R2.2) |
| `equity_option_theta` | **yes** | analytic theta — the market-fixed decay (R2.2b) |
| `equity_option_rho` | **yes** | analytic rho — the total across three rate channels (R2.2b) |
| `rolled_to` | **yes** | the date roll: the market unchanged, seen from later (R2.2b) |
| `paired_mc_spot_greek` | **yes** | a greek of an MC estimate, banded by its paired paths (R2.3) |
| `price_european_equity_option_mc` | **yes** | the MC-priced equity vanilla the greek differences (R2.3) |
| `book_greek` | **yes** | a book's risk: one bump of the shared market, every trade repriced (R2.4) |
| `bucketed_curve_greek` | **yes** | the key-rate decomposition, one bucket per pillar (R2.4) |
| `per_path_payoffs` | **yes** | the engine's per-path protocol, so a book can band from its paths (R2.4) |
| `spread_cross_gamma` | **yes** | cross-gamma of the spread, Margrabe-exact (R2.5) |
| `equity_option_vanna` | **yes** | vanna and volga — the vol second order (R2.5) |
| `book_risk` | **yes** | the risk-a-book report: mark, every greek row, the buckets (R2.5) |

**Scenario / P&L (R3) — 6 of 6 built.** The third structural column, and it uses both kinds of oracle: a scenario is a finite reprice, so its anchor is an exact identity, while the explain's anchor is the RATE at which its residual shrinks — the identity there telescopes and proves nothing on its own.

| Piece | Built | What it is |
|---|---|---|
| `Scenario` | **yes** | a composable FINITE market shock, not an infinitesimal one (R3.1) |
| `scenario_value` | **yes** | the book repriced under a shocked market — an exact identity (R3.1) |
| `scenario_pnl` | **yes** | the stress P&L: shocked minus base, the total R3.2 must attribute (R3.1) |
| `attribute` | **yes** | the explain: the greeks' terms plus a residual, anchored by its RATE (R3.2) |
| `Axis` | **yes** | a factor, its finite shock, and the step to differentiate it with (R3.2) |
| `scenario_report` | **yes** | a mixed book under a named stress set — R3's capstone (R3.3) |

**Lifecycle / XVA-on-position (R4) — 5 of 5 built.** The fourth structural column, and the one dimension of "risk a position" the other three cannot reach: **over its life**. L6 remembers — realized cash, an observed fixing, a recorded transition — and takes every computed quantity (the market, the exercise decision, the netting set) as an input rather than re-deriving it.

| Piece | Built | What it is |
|---|---|---|
| `advance` | **yes** | settlement: a flow crossing the step becomes realized cash (R4.1) |
| `_observed_through` | **yes** | the remembered fixing: a fact outranks a later projection (R4.2) |
| `exercise` | **yes** | early exercise: the first event that changes what a book HOLDS (R4.3) |
| `netted_exposure` | **yes** | the netting set: the EPE of the SUM, the set an input (R4.4) |
| `live_book_report` | **yes** | the capstone: a book over its life, XVA marked at each step (R4.5) |

**Unclassified risk modules (10):** `analytic_greeks`, `attribution`, `book_greeks`, `book_risk`, `bumps`, `finite_difference`, `mc_greeks`, `scenario`, `scenario_report`, `value_at_risk`

**Unclassified engines (4):** `equity_vanilla_mc`, `mtm`, `position`, `pricing_request` — reported rather than dropped, so the table cannot look complete when it is not.
<!-- --8<-- [end:glance] -->
<!-- generated:end -->

<!-- curated:start -->
## What this is
A **pricing-and-risk analytics library** where every number is verified against the book or paper that defines
it. Functional core, imperative shell: pricing is a pure `price(product, model) → result`. The goal (proposed
1.0 purpose): **price *and* risk a position, for the asset classes a desk trades, ingesting any market
provider through the representation contract — to retire the expensive third-party black box.**

## At a glance
- **Version:** see `CHANGELOG.md` (the `version` gate keeps them equal)
- **Spine:** L0 foundation · L1 market · L2 products · L3 models + calibration · L4 engines · L5 risk · L6 shell
- **Verification:** mutation-swept, floored in CI; the live test / gate / re-audit counts are in the generated block above (moved there at T94 so the drift gate keeps them honest — a curated count went stale once)
- **Projects built (literature arcs):** inflation · Monte-Carlo infrastructure · XVA · equity & hybrids ·
  single/multi-name credit · volatility surface · collateralised discounting · commodities · stochastic rates
  · volatility derivatives *(closing)*

## Bibliography — where we stand with the literature
Every built capability is verified against a held source. `worked-from` = held and built/oracled against;
`in-hand` = held, not yet built from. (Source PDFs are gitignored for IP; only this status is tracked.)

| Source | Domain | Status | Delivered / deferred |
|---|---|---|---|
| BERHAN-2012 | Inflation derivatives | worked-from | ch 1–5 built; later ch → `to_go_deeper` |
| JAECKEL-2002 | Monte-Carlo methods | worked-from | 9 of 14 ch (Sobol, bridge, variance reduction, MC Greeks); rest deferred |
| CREPEY-2026 | XVA | worked-from | elementary XVA spine built; ML/BSDE engine → `out_of_method` |
| BROCKHAUS-2016 | Equity & hybrids | worked-from | equity/hybrid/CEV built |
| OKANE-2008 | Single/multi-name credit | worked-from | CDS, baskets, CDO, base correlation built |
| GATHERAL-2006 | Volatility surface | worked-from | SVI surface built |
| LICHTERS-2015 | Collateralised discounting | worked-from | OIS/multi-curve, LGM, CSA exposure built |
| CLARK-2014 | Commodities | worked-from | forward, Asian, spread, Schwartz built |
| MCINERNEY-ZASTAWNIAK | Stochastic rates | worked-from | Vasicek→G2++→HJM→Bachelier→CEV; §8.5 SABR → `out_of_method` |
| KWOK-ZHENG | Volatility derivatives | worked-from *(current arc)* | variance swaps, options-on-variance, VIX, 3/2, Lévy; timer (T79) to come |
| ZHAO-CUI-FLORESCU-2018 | 3/2 transform (paper) | worked-from | the 3/2 Laplace transform (resolved a book defect) |
| PAGES-2018 | Numerical probability (MC/American/Greeks) | in-hand | shelved; the structural/numerical track's reference |
| KROESE-TAIMRE-2011 · MILLER-EDELMAN-APPLEBY-2007 · OVERHAUS-2002 | MC / numerical / equity | in-hand | shelved; mined when a topic pulls them |
| *candidates (not yet held)* | Seydel · Savine · C. Alexander | — | trees+PDE, AAD, market risk — for the structural track |

## Coverage — asset class × depth (the JUDGEMENT half)
`●●● deep · ●● solid · ● partial · — absent`

**Greeks and book-level risk are NOT here** — they are *detectable*, so they live in the generated
inventory above and cannot drift. This table carries only what needs a judgement: how deep the pricing
and calibration go for each class. A hand-curated greeks cell read "Black MC only" and was wrong within
the same re-audit that wrote it; the generator found the fourth function on its first run.

| Asset class | Price | Calibrate |
|---|---|---|
| Rates | ●●● | ●● |
| Credit | ●●● | ●● |
| Volatility / variance | ●●● | ●● |
| Equity | ●● | ●● |
| Inflation | ●● | ●● |
| Commodity | ●● | ● |
| **FX** | **—** | **—** |
| Counterparty / XVA | ●● | — |

**Reading:** pricing is broad and deep; calibration is broader than it looks (curves, SVI, Heston, HW,
CEV, copula, JY). **FX is built — the arc closed at T115** (vanilla/Garman–Kohlhagen, the delta
conventions and the delta↔strike map, the market smile recovered from ATM/RR/strangle quotes, the first
non-equity greek set with the **dual rho**, and a mixed FX book priced, risked and stressed end to end).
For greeks and risk, read the generated table above — it now carries an **fx** row beside equity, which
is the coverage gap closing where it can be *detected* rather than claimed. **R2 is complete** (delta,
gamma, vega, theta, rho, vanna, volga, cross-gamma — analytic + finite-difference + MC-estimate, plus
book-level and bucketed key-rate risk) and **R3** (scenario/stress and P&L attribution) closed at T102.
So the 1.0 "risk a position" line is demonstrated **end to end for two asset classes**: equity and FX are
carried all the way through price → greeks → scenario/P&L. What remains on that line is **coverage**, not
machinery — the per-class greeks beyond equity and FX are product-pulls, not a missing framework.

And since R4 closed, the line extends past an instant: a position can now be **remembered, valued and
risked over its life** — advanced through settlements, a fixing and an early exercise, with the mark and
the netting-set CVA/FVA taken at each step on the book *as it then stands*. **R5 (time-series / VaR) is the
last structural column**, and opening it is itself a §4 ruling — the statistical-oracle tier.

## The representation layer — the known gap (why it can feel like a catalog)
At the pricer level this is a genuine library: one dispatch spine, one `price` contract, a shared,
actively-de-duplicated foundation. **Above the pricers, the representation layer §0 promised was deferred:**

| Representation piece | State |
|---|---|
| Product (the economic contract) | ✅ built (frozen dataclasses per asset class) |
| `MarketSnapshot` (market data the model carries) | ✅ built |
| **Trade / Position / Portfolio** | ❌ absent — cannot represent *a book* |
| **Pricing / Valuation request** (§0's other half) | ❌ absent |
| **Calendar / holiday / business-day engine** | ❌ absent |
| Schedule structure | ◐ half-unified (one foundation + ~15 per-product builders) |
| **Mark-to-market procedure** (value a position vs market) | ❌ absent |

This layer sits *above* the 45 engines and reuses them — building it does not rewrite them, and the verified
closed-form catalogue becomes its oracle set.

## Direction — a two-track rhythm, switched at the re-audit
- **Literature arcs** (book-grounded): add pricing capability for a model/asset class; oracle = the source.
- **Structural arcs** (library-level, pluggable with any asset/model): representation, greeks, scenario,
  P&L, lifecycle, XVA-on-position, time-series; oracle = the catalogue + decomposition/convergence identities.

The whole-tree re-audit (every ~arc close) is the switch point: assess the tree, pick the next track.

**Where we are:** R1 (representation & mark-to-market) **done** → re-audit #10 → R2 (greeks, first- and
second-order, book-level + bucketed) **done** → re-audit #11 → **R3 (scenario / P&L) next** (Bernardo ruled
the structural track repeats; FX deferred). Then **R4** (lifecycle / XVA-on-position) → **R5** (time-series
/ VaR — the statistical-oracle tier) → **FX literature arc** (the currency-general test). A short
presentation break (README + bibliography + Pages) slots before R3.

## The 1.0 scorecard (proposed finish line — purpose, not module count)
- [x] **Represent** a position (trade / portfolio / pricing request) — R1, 4 of 4; FX proved it currency-general
- [x] **Value** a position against any provider's market data (mark-to-market) — R1.4 `MtMReport`, across all asset classes
- [x] **Risk** a position at an instant — the machinery: greeks (R2), scenario/stress **and** P&L attribution (R3), all built and proven
- [x] **Risk a position OVER ITS LIFE** — R4, 5 of 5: settlement, a remembered fixing, early exercise, netting-set CVA/FVA, and a live book marked and risked at every step. The stateful layer (L6) takes every computed quantity as an input and contributes only remembered state (§2's through-line); the capstone composes the whole sequence
- [x] **Provider-agnostic by design** (§0 — the library owns the representation; providers adapt into it)
- [ ] **Desk-complete** (price + calibrate + greeks + risk) for the chosen asset classes — **the open work**: **equity and FX** are carried end-to-end (the generated table's greek column shows both); the remaining asset classes have pricing and calibration but not yet greeks, and those are product-pulls rather than a missing framework
- [ ] Statistical-oracle tier ruled (needed for VaR backtesting / time-series) — §4 extension, open (R5)

*(Scorecard refreshed 0575 to reflect R1–R3 merged; the fuller curated refresh is re-audit #13's (4) pass at the FX arc close.)*

## How this page stays honest
Regenerated at each re-audit; mechanical rows tooling-emitted (proposed, so they cannot drift); judgement
rows curated. A stale status page is worse than none — the §7 *guarded-not-folklore* rule applies to it too.
<!-- curated:end -->
