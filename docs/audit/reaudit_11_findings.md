# Re-audit #11 — the R2 greeks arc close (the SECOND structural-arc re-audit)

**Trigger:** arc close (T87–T93, 7 tranches since #10). **Tree:** `main` at `9834fee`, v0.95.0, 3591
tests. **Scope** set by Cowork at 0500. Passes (1) and (2) are Code's and are below; (3) and (4) are
Cowork's.

Every count is **parser-derived** and carries the command or script that produced it (F-9.2's adopted
practice).

## (1) Oracle power — sweep: 59 applied / 56 killed / 3 survived / 0 errored

| item | applied | killed | survived |
|---|---|---|---|
| **target A** — the property-for-value shape across the greek surface | 7/7 | 7 | 0 |
| **target B** — the duplicated guards' reachability | 4/4 | 2 | 2 → **F-11.1**, **F-11.2** |
| proactive invariant-6, every call site | 44/44 | 43 | 1 → **F-11.3** |
| oldest tree — the canonical regression targets | 4/4 | 4 | 0 |

Single-killers (tree-wide): **2**, both in F-11.2.

### Target A is CLEAN, and that is the answer to whether it earns a charter clause: it does not

The probe was not an arithmetic mutation. Each greek was made to return a **sibling greek sharing its
sign and monotonicity** — delta for gamma, gamma for delta, vega for volga, a vega-shaped quantity for
vanna, and on the older T22 Monte-Carlo surface, MC delta for MC gamma and MC vega. A
sign/positivity-only oracle cannot tell those apart; a pointwise one can.

All seven died, with 2–25 killers each. So T93's three instances were **local to that tranche's own
report rows** — which I had already closed there — and not a pervasive weakness in the greek surface.
Cowork asked #11 to decide whether the shape is widespread enough to earn a §4 clause; measured, it is
not. The existing §4 text (T43's wrong-aspect clause meeting T12b's properties-never-replace-a-value)
covers it, and one tranche's cluster is not a second shape.

### F-11.1 — `_pillar_bump` carries a duplicate of `_market_of`'s guard, and it is UNREACHABLE

`risk/book_greeks.py:213` re-implements the "model carries no MarketSnapshot" check that
`risk/bumps.py:145` already owns, and it **diverged**: it tests `market is None` rather than
`isinstance(market, MarketSnapshot)`, and raises a bare `TypeError` rather than
`FactorNotApplicable` — so `where_applicable` would not catch it where it catches the original.

I expected that divergence to make the parallel and bucketed curve paths disagree about a market-less
model. **Measured, it does not, and the reason is better than the bug:** `resolve_models` refuses any
model whose `market.valuation_date` does not match the request's `as_of`, so a market-less model is
rejected before any bump sees it. Both paths return the identical as-of refusal.

Which makes the duplicate **dead surface** — §4's third survivor kind — rather than a live divergence:
the mutation removing it survives with **0 killers**, and no input can reach it. The fix is deletion
plus routing through `_market_of`, which also restores the `FactorNotApplicable` type for any future
path that *is* reachable. Two findings collapsed into one: the duplication and the dead branch are the
same line.

*(Derived by: `scratchpad/r11_f111.py` — both paths exercised against a frozen market-less model; and
the mutation at `book_greeks.py:213` run against `tests/L5` + `tests/L1/test_bump.py`.)*

### F-11.2 — three copies of the curve-handle narrowing; the PILLAR one is untested

`market/bump.py` narrows `CurveHandle` to `DiscountCurve` in three places — `_shifted` (the parallel
shift, line 104), `_rolled_curve` (the date roll, 160) and `_shifted_pillar` (the key-rate shift,
211) — with near-identical messages. Measured:

| guard | killers |
|---|---|
| `_shifted` (parallel) | **1** |
| `_rolled_curve` (date roll) | **1** |
| `_shifted_pillar` (pillar) | **0** |

T92 added a stub-handle fixture for the first two and not the third, so the key-rate narrowing has
never been exercised. Two of them are also single-killers, which §9 flags for hardening. And the first
and third share the phrase *"pillars to shift"*, so an oracle asserting it could not tell which
refused — the refusal-oracle clause's shape, latent because no fixture reaches both.

Remedy: extend the stub-handle fixture to `bumped_pillar`, give each narrowing a second killer, and
either single-home the three (they are one idea) or make the messages distinguishable.

### F-11.3 — `paired_mc_spot_greek`'s invariant-6 branch is untested, the SECOND tranche running

The proactive invariant-6 run grew from 38 sites at #10 to **44** (the R2 surface added six) and is
otherwise clean: 43 of 44 die. The survivor is `risk/mc_greeks.py:103`, the settled-trade branch of
T91's paired greek, which **no fixture reaches** — `grep -rn paired_mc_spot_greek tests/` finds no
settled or expired case.

That is the same shape T92's own sweep found one tranche earlier in `per_path_payoffs`, and the
pattern is worth naming: **every new greek/risk entry point needs its own invariant-6 fixture, and
per-tranche habit has now missed it twice in a row on this surface.** The guard is correct; only its
oracle is absent. Remedy: a settled **in-the-money** fixture (T88's premise) on that entry point.

### The clean results, stated so the green is not mistaken for silence

- **OI-3 is still not re-introducible** — restoring `norm_cdf`'s cancelling form dies.
- **F-1.2's hole stays covered** (the linker's accrual `ψ`), and **T4's YoY `ψ`** likewise.
- **T24's boundary now dies at the ATOM**, tree-wide, rather than per site — T87's consolidation
  paying off: one mutation covering every consumer.

## (2) Cross-tranche consistency and duplication — two findings, both with the T80 precedent

Parser-derived, not eyeballed: every function body in the seven R2/bump modules was normalised (names,
attributes and literals collapsed to their shapes) and bodies sharing a normalised form reported, which
finds a copied *shape* a textual diff would miss. *(`scratchpad/r11_dup.py`.)*

### F-11.4 — the bump-size guard: 8 copies, THREE predicates, one phrase for two contracts

| predicate | copies | sites |
|---|---|---|
| `not isfinite(size) or size == 0.0` | 5 | `finite_difference:78`, `mc_greeks:93`, `book_greeks:83/117/145` |
| `not isfinite(size)` | 3 | `bumps:97` (vol), `bumps:130` (date), `market/bump:54` (spot) |

The divergence is not random — a *differencing* function must reject a zero step (it divides by it)
while a *bump primitive* may accept one (a zero shift is a legitimate no-op). But that distinction is
nowhere stated, and three of the copies describe both contracts with the same words: *"a bump size must
be finite"*. This is `checked_positive_horizon`'s shape exactly (T80: one guard written 23 times in 14
message forms, single-homed at L0), and the honest single-homing here is **two** atoms rather than one
— a difference *step* and a *shift* — so the role difference becomes explicit instead of accidental.

### F-11.5 — the `_prepare` unwrap is written SIX times in `analytic_greeks`

Every greek repeats the same two guards: propagate a `PricingFailure`, and return `0.0` for the
settled `None`. Six copies of each (`grep -c` on both). A seventh greek that forgot the `None` branch
would return a *failure* for a settled option instead of a zero — which is F-11.3's family seen from
the writing side rather than the testing side. Remedy: one helper that unwraps, so a new greek cannot
get the settled case wrong by omission.

### Checked and clean

- **No forked SE combination and no forked differencing**: the normalised-shape scan found **no**
  repeated *function body*, only repeated guards. The arc's shared paths (`book_greek`,
  `finite_difference_greek`, `per_path_payoffs`) each have exactly one implementation.
- The tree is byte-identical to `HEAD` after every sweep (`git status --porcelain` empty), and the
  suite is green at 3591.

## (3) Register accuracy — Cowork (0510)

Re-derived against the tree, not ratified on recollection (the 0253 caveat):

- **`references.md` — clean, and materially improved this window.** `PAGES-2018` is `in-hand` with
  **zero citers** in `src/` (confirmed) — the 0492 ruling held, the pre-authorised flip never happened.
  And Bernardo's no-locators ruling scrubbed 16 document locators to "held locally, gitignored" across
  seven docs; the new `verify.py locators` gate now keeps the register honest **by construction** (§7),
  so this row is gated rather than folklore from here.
- **`to_go_deeper.md` — current.** The three R2 deferrals are recorded with their measurements: the
  **vol-point bucket** (framework-proven, factor-gated, 0496), the **Kirk cross-gamma** weight-dependent
  term (9.5e-04 vs Margrabe's 1.2e-05, 0500), and the earlier structural notes. No stale route found.
- **The R2 arc plan (`docs/arcs/R2_greeks.md`) — matches reality.** R2.1–R2.5 all marked built through
  #114; the per-path-interface shape, the common-seed ruling, and the vol-point deferral are all recorded
  where they were ruled. `STATUS.md` greeks column reads 17-of-17 (generated, drift-gated).
- **`STATUS.md` curated rows — two stale lines, refreshed this close:** "there are no analytic greeks
  anywhere yet" (now false — R2 built the full analytic set) and the "Next (proposed)" roadmap (predated
  the R3-next ruling). Both corrected in the curated refresh.

## (4) Charter staleness and THE TRACK SWITCH — Cowork (0510)

**The track switch — ruled by Bernardo in the build channel: R3 NEXT, FX DEFERRED.** The re-audit's
default is a swing (literature ⇄ structural); Bernardo invoked §1's explicit "free to repeat a track when
the coverage map says one side is starving" and kept the structural track running into **R3 (scenario /
P&L)**. The coverage rationale is sound and worth recording: the 1.0 "**risk a position**" line is
half-built — R2 delivered greeks, but scenario/stress and P&L attribution (R3) and lifecycle (R4) are the
rest of "risk," so swinging to FX now would leave the structural purpose visibly incomplete. FX (the
currency-general test) still comes, after the structural track has delivered a whole position-risk story.

**Charter staleness flagged (§1 is Bernardo's to revise):** §1's parenthetical *"FX is the literature arc
after R1"* and the same line echoed in `STATUS.md` are now stale against the R3-next ruling. §1's
structural ORDER (R1→R2→R3→R4→R5) is unchanged and correct; only the FX-timing clause drifted. Flagged for
Bernardo to update the one line; recorded here and in `STATUS.md` (which is mine) in the meantime.

**The §4 question — target A answers it, measured: the property-for-value shape does NOT earn a clause.**
All seven sibling-greek mutations died (2–25 killers); T93's three instances were local to that tranche's
report rows, not a weakness in the greek surface. §4's existing text (T43 meeting T12b) covers the shape;
one tranche's cluster is not a second shape. No charter change.

**One charter change DID land in this window, correctly:** the §7 **no-locators clause** (0508) and its
`verify.py locators` gate, wired per §9, clause and enforcement landing together. Code sharpened one
character of the clause text at build (the bare attribute spelling → `norm.pdf(` — the call form is what is actually out of
range), which is a precision fix I ratify. The gate's first act caught Code's own incomplete scrub (a
working-tree-vs-`HEAD` miss), which is the §9 argument for gating rather than restating, demonstrated
within the hour.

**One standing R-track premise graduated (0510):** *every new greek/risk entry point with an invariant-6
(settled-trade) branch carries a settled-in-the-money fixture reaching it, at build.* F-11.3 is the second
consecutive instance on the R-track (T92's `per_path_payoffs`, now T91's paired greek) — a specialisation
of the catalogued invariant-6 degeneracy, caught both times by the proactive sweep (the backstop working),
graduated to a build-time premise so the catch moves earlier. Its real fix is structural (F-11.5's
single-homed unwrap — one settled branch, one fixture, un-forgettable); recorded in the R-track premises,
not a new §4 clause (the shape is already clause'd and swept). A third instance despite premise + unwrap
would earn a clause.

## (5) Found at remediation — one `src` defect (F-11.6), by reasoning not by the sweep

### F-11.6 — `bucketed_curve_greek` answers `{}` where it cannot bucket, while the parallel path refuses
Found at T94 while fixing F-11.2's zero-killer, not by the sweep. `_pillars` scans for a `DiscountCurve`
and, finding none on a non-`DiscountCurve` handle, returns `()` — so `bucketed_curve_greek` returns `{}`
(sum 0) where `book_greek(curve_bump)` on the *same* book **refuses** (`no zero-rate pillars to shift`). So
the key-rate decomposition confidently reports "no exposure anywhere" while the parallel rho declines to
answer, and the docstring invariant *"buckets sum to the parallel rho"* is unfalsifiable (one side has no
number). The §4/§3.4 shape: **a number where a refusal belongs.** A live defect in a public R2 entry point.
**Remedy (ruled 0512, folded into T94):** `_pillars` returns its `PricingFailure` in the no-curve case and
`bucketed_curve_greek` propagates it — *cannot bucket* refuses, *bucketed-and-flat* still answers empty. Its
fix makes F-11.2's narrowing reachable from the public surface, so F-11.2's second killer lands in T94 too.

### The method lesson — a zero-killer's first question is REACHABILITY, not "add a fixture"
F-11.2's narrowing had zero killers because it is **unreachable from the public surface** (F-11.6), not
because a fixture was merely missing. A fixture added to reach it by a non-public route (the message-level
test) would have papered over the deeper defect. So: on a zero-killer guard, ask *whether the public
surface reaches it at all* before adding a fixture — the §4 "contain the failure in its domain" rule applied
to the sweep's own mutation scope (the sweep missed F-11.6 because no mutation was aimed at `_pillars`'
empty return, and §9 makes *which* mutations the audit's judgement). First instance; a method note here,
not a charter clause — it sharpens existing §4/§9 text rather than adding a shape.

### STATUS.md mechanical counts — moved to the generated half (0512)
Line 77's test/gate/re-audit counts sat in the *curated* half, so the drift gate could not see them and they
went stale (read ~3,250 tests / 11 gates / 8 re-audits against 3,616 / 13 / 11). Removed from the curated
half; migrated to the generated block in `status.py` (T94), where the drift gate keeps them honest — the §7
guarded-vs-folklore line applied to the status page itself.

## Status

Passes (1)–(4) **done**; one `src` defect found at remediation (5). **The SWEEP was clean — zero `src`
defects across 59 mutations, the eleventh running** — but the *remediation build* surfaced **one `src`
defect, F-11.6**, by reasoning about a zero-killer (a point for the method: the remediation's rigour caught
what the sweep's chosen mutation scope did not). **Six findings total:** two untested guard branches
(F-11.2, F-11.3), one unreachable duplicate deleted (F-11.1), two duplications single-homed (F-11.4,
F-11.5), and one public-entry-point refusal defect (F-11.6). All remediated in **T94** (v0.96.0, one stamp);
the production pricing numbers are right in every case — F-11.6 is a missing refusal, not a wrong price.
