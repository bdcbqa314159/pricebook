# Presentation unit — README, About, and the Pages site

**Cowork spec, 2026-12-03.** The non-arc docs/tooling unit for the break between re-audit #11 and R3.
Every decision below is locked from the 0497–0512 conversation; the two that were open I have decided
(marked **[decided]** — override in one word). The **security check is already built** — `verify.py
locators` (T94) guards every tracked file, so nothing compromising can reach anything this unit publishes;
there is no separate security work here. Built by Code after T94 merges; may land as two tranches (README +
About first, the Pages site second) at Code's call.

## Decisions (locked)
- **README:** full rewrite, badges at top, **every live number delegated to the status page** (the README
  went stale at "v0.0.0" precisely because it hard-coded a version — it states the stable story, never a
  count).
- **Bibliography:** title + author + status only (done — the scrub + the locators gate enforce it).
- **Badges (honest, live-sourced):** CI build · version · test count · license (MIT) · Python 3.12 · and
  three distinctive true ones — **mutation-tested**, **whole-tree re-audits: N**, **every number
  oracle-verified**. **No `coverage %` badge** — we enforce a test floor, not line coverage, so a coverage
  number would claim something we don't measure.
- **Pages:** MkDocs Material, slim nav. Pages: **Home/About · Log · Status · Bibliography · Method ·
  Roadmap · API reference.** Deployed by a GitHub Actions workflow. Most of it *renders* existing markdown
  (STATUS, CHANGELOG, references) so it stays small and cannot drift from the tree.
- **API reference — [decided]: signature-only.** Rendered from the tree (mkdocstrings) showing
  module/class/function **signatures + a one-line summary**, docstring bodies **suppressed**, so the
  transcribed formulas in the teaching-docstrings never reach the public site. This satisfies "fuller site
  with API docs" and "expose nothing compromising" with **no docstring rewrite**. *(Override: say "skip" and
  the site drops to six pages; say "full" only if you want the docstring-split rewrite, which is a separate,
  larger unit.)*
- **About — [decided]: both.** The repo's GitHub "About" sidebar (a one-line description + the Pages URL +
  a few topics) **and** the site's Home/About page (the story). The sidebar is set by Code when Pages is
  live; the page is written here.

## The site pages
- **Home / About** — the purpose (price *and risk* a position, provider-agnostic, retire the expensive
  third-party black box), one paragraph of story, and an at-a-glance status pulled from the generated block.
- **Log** — the evolution timeline: the ten literature arcs (inflation → Monte-Carlo → XVA → equity/hybrids
  → credit → vol surface → discounting → commodities → stochastic rates → vol derivatives) then the
  structural R-arcs (R1 representation → R2 greeks → …), each one line of *what it added* + the version. Fed
  from `CHANGELOG.md` + the arc list.
- **Status** — renders `docs/STATUS.md` (live, drift-gated — the generated inventory + the curated
  readiness tables).
- **Bibliography** — sources by **title + author**, grouped by domain, each `worked-from` / `in-hand`. From
  `references.md`.
- **Method** — the distinctive page: *every number verified against the book that defines it* — oracle-first
  (closed form > cross-check > self-consistency > trusted mark), the two-track build, the periodic whole-tree
  re-audit, and the verification stats (from the generated block). Methodology only — zero source content.
- **Roadmap** — the 1.0 scorecard (represent ✓, value ✓, risk ◐, provider-agnostic ✓, desk-complete ◻,
  statistical-oracle tier ◻) and the path R3 (scenario/P&L) → R4 (lifecycle/XVA-on-position) → R5
  (time-series/VaR) → FX.
- **API reference** — signature-only, per the decision above.

## Build notes for Code
- The Pages deploy is a GitHub Actions workflow publishing the MkDocs build; it reads only tracked files,
  all of which pass `locators`, so the IP guarantee is automatic. mkdocstrings **must** be configured to
  render signatures without docstring bodies (confirm with one rendered page in review — a signature page
  shows no formula).
- Badges: CI/version/license/Python from standard shields; test-count / re-audit-count / "oracle-verified"
  as endpoint or static badges fed from the generated status values, not hand-typed.
- No `src/` change, no new gate (the security gate exists). `fields`/`layers` untouched. One version bump
  for whatever lands as a tranche; `CHANGELOG` entry.

## The draft README (the actual text — review this)

```markdown
# pricebook

[![CI](…)](…) [![version](…)](…) [![tests](…)](…) [![python](https://img.shields.io/badge/python-3.12-blue)](…) [![license](https://img.shields.io/badge/license-MIT-green)](LICENSE) [![mutation-tested](…)](…) [![re-audits](…)](…) [![every number oracle-verified](…)](…)

A **pricing-and-risk analytics library** where **every number is verified against the book or paper that
defines it** — not by a test that re-runs the code, but by an oracle that proves it against a known value.

**The goal (the 1.0 purpose):** represent, value, and **risk** a *position* — price, greeks, calibration,
scenario and P&L — for the asset classes a desk trades, ingesting any market provider through one
representation contract. The point is to retire the expensive third-party black box, not to wrap it.

**→ Live status, bibliography, and how it's built: <the Pages URL>**

## What it is
A functional core with an imperative shell: pricing is a pure `price(product, model) → result`; everything
stateful is a thin shell around it. In scope: products, models, calibration, engines, risk, the market-data
value types, and the representation of a position and a pricing request. Out of scope — and built in other
projects that *consume* the representation — GUI, database, broker and data feeds. The library is pluggable,
not plugged in.

## How every number is verified
Nothing lands without a named, green oracle, in order of preference: a closed form, then an external
cross-check, then self-consistency, then a trusted mark. "Runs and looks right" is not an oracle. The method
is two-track — **literature arcs** add pricing capability verified against a held book; **structural arcs**
add library-wide capability (representation, greeks, scenario, …) verified against the catalogue the
literature arcs built — and the whole tree is re-audited for silent oracle decay at every arc close. The
full discipline is on the Method page of the site.

## Where it stands
Ten asset-class/model arcs built (rates, credit, equity & hybrids, inflation, commodities, volatility and
variance, XVA, collateralised discounting), and the structural layer that represents and risks a *position*
(representation + mark-to-market + the full first- and second-order greek set, book-level and bucketed). The
live, drift-gated numbers — tests, gates, re-audits, coverage by asset class — are on the status page; this
README deliberately states none, so it cannot go stale.

## Lineage
A clean restart of an earlier migration library. The architecture, the verification standard and the
conventions are kept; the obligation to port every legacy module is not — the library grows by interest
toward the 1.0 purpose, under the oracle discipline.

## License
MIT — see [LICENSE](LICENSE).
```

## After this unit
R3 (scenario / P&L) opens — the next structural arc, and the next column of "risk a position". The R3 arc
plan + R3.1 spec are written then.
