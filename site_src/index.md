# pricebook

A **pricing-and-risk analytics library** where **every number is verified against the book or paper
that defines it** — not by a test that re-runs the code, but by an oracle that proves it against a
known value.

## The goal

Represent, value, and **risk** a *position* — price, greeks, calibration, scenario and P&L — for the
asset classes a desk trades, ingesting any market provider through one representation contract. The
point is to retire the expensive third-party black box, not to wrap it.

## What it is

A functional core with an imperative shell: pricing is a pure `price(product, model) → result`;
everything stateful is a thin shell around it. In scope are products, models, calibration, engines,
risk, the market-data value types, and the representation of a position and a pricing request.

Out of scope — and built in other projects that *consume* the representation — are the GUI, the
database, and broker and data feeds. The library is pluggable, not plugged in.

## Why it is built this way

Its predecessor accreted references by inference: a provenance line naming a paper nobody had
opened, a "this is probably Hull–White" in a comment. An unread citation is worse than none, because
it *looks* like grounding. So the rule here is that nothing lands without a named, green oracle, and
a source enters the register only when it is in hand and the claim has been read in it.

That has a cost and the cost is the point: the library grows by interest toward the goal above rather
than by breadth, and a capability that cannot be oracled is not built — it is recorded as out of
method until the discipline can reach it.

→ **[How every number is verified](method.md)** · **[Where it stands](status.md)** ·
**[What was built when](log.md)**

<!-- The at-a-glance block is INCLUDED from the drift-gated status page rather than retyped here;
     a second copy of a count is a count that goes stale, which is what this whole page learned. -->
--8<-- "docs/STATUS.md:glance"
