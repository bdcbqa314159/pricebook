# Log

What each arc added. The list only ever grows — these are historical facts, not status — so the
version numbers and the live counts belong on the [status page](status.md) instead.

## Literature arcs — pricing capability, verified against a held source

| arc | what it added |
|---|---|
| **Inflation** | the inflation vertical: zero-coupon and year-on-year swaps, linkers, caps and floors; Jarrow–Yildirim and two market models; the convexity corrections and their calibration |
| **Monte-Carlo infrastructure** | Sobol sequences with their direction numbers, the Brownian bridge, variance reduction, pathwise and likelihood-ratio greeks, and a Bermudan engine under a market model |
| **XVA** | the elementary XVA spine — exposure, CVA and DVA, and the collateral mechanics — stopping where the sources turn to machine-learned regressions with no closed form to pin them |
| **Equity and hybrids** | equity options, hybrids with stochastic rates, and the CEV family |
| **Credit** | single-name CDS, baskets, CDO tranches, and base correlation |
| **Volatility surface** | an arbitrage-free SVI surface and its calibration |
| **Collateralised discounting** | OIS and multi-curve bootstrapping, the LGM model, and CSA exposure |
| **Commodities** | forwards, Asian options, spread options, and the Schwartz model |
| **Stochastic rates** | Merton, Vasicek, Hull–White, G2++ and a multi-factor HJM, with their caplet engines |
| **Volatility derivatives** | variance swaps and VIX-style quantities |

## Structural arcs — library-wide capability, verified against the catalogue above

| arc | what it added |
|---|---|
| **R1 — representation and mark-to-market** | a trade, a position, a pricing request, and a mark-to-market report: the durable public contract a consuming system plugs into |
| **R2 — greeks** | the full first- and second-order set — delta, gamma, vega, theta, rho, vanna, volga, cross-gamma — analytic where a closed form exists and finite-difference where it does not, per trade and across a book, with bucketed curve risk |
| **R3 — scenario and P&L** | next |

## Where the method itself changed

The discipline is not static — it grows a clause each time something gets through. The periodic
whole-tree re-audit is the mechanism: eleven of them so far, each sweeping the oldest code as hard as
the newest, and each one has either found a hole or sharpened a rule. The notable ones were a blind
oracle that had been green for fifteen arcs, a test-harness default that silently turned a relative
tolerance into an absolute one, and a gate that was named in the charter but never actually wired
into CI.

The [Method](method.md) page describes where that discipline now stands.
