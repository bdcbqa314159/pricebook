# Roadmap

## What `1.0` means

Not a module count. The library reaches `1.0` when it can **represent, value, and risk a *position***
— price, greeks, calibration, scenario and P&L — for the asset classes a desk trades, ingesting any
market provider through one representation contract.

| | |
|---|---|
| **represent** a position | done |
| **value** it | done |
| **risk** it | in progress — greeks complete, scenario and P&L next |
| **provider-agnostic** | done by design: the library takes a market snapshot, never a feed |
| **desk-complete** across asset classes | open |
| a statistical-oracle tier | open, and deliberately so |

That last row is a real constraint rather than a gap. Some capabilities in the held sources are
anchored only by a plot or a stochastic twin run, with no closed form or identity to pin them. They
are not built, and they are not called debt — they are recorded as *out of method*, repayable only by
a deliberate extension of the verification standard, ruled on its own merits.

## The structural path

- **R1 — representation and mark-to-market.** Complete.
- **R2 — greeks.** Complete: the full first- and second-order set, analytic and finite-difference,
  per-trade and book-level, with bucketed curve risk.
- **R3 — scenario and P&L.** Next. A scenario is an *exact* reprice under a shocked snapshot, so its
  oracle is an identity; a P&L explain is a decomposition whose residual must shrink at the expected
  order as the shock shrinks. That second part is what proves the greeks explain a real move.
- **R4 — lifecycle and XVA on a position.**
- **R5 — time series and estimation.** The end that presses on the statistical-oracle question above.

Then **FX**, as the literature arc that tests whether the representation is genuinely
currency-general.

## What is deliberately not here

The GUI, the database, and broker and market-data feeds. Those are downstream projects that *consume*
the representation contract. The library is pluggable, not plugged in — and the contract is the
deliverable, not an incidental.
