# T94 — re-audit #11 remediation (F-11.1 … F-11.5) + the no-locators gate

**Cowork spec, 2026-12-02.** The single remediation tranche for re-audit #11's five findings — all
test/tooling/hygiene, **zero `src` defects, the eleventh running** — carried on PR #115, which already
holds the `verify.py locators` gate (0509) and its two cosmetic tidy-ups. One version stamp for the whole
tranche (§9 one-bump-per-tranche); the gate is unstamped on #115 precisely so it folds in here rather than
taking a second bump. Follows the re-audit-remediation precedent (T45/T59/T73/T80/T87): one tranche, the
findings closed, RED where a new oracle is added.

## Already on #115 (ruled, built — fold under this tranche's stamp)
- **The `verify.py locators` gate** (§7 no-locators clause, 0508) — the three measured rules, extension set
  `.pdf .djvu .epub .mobi .chm`, nine seeded-leak tests proving rejection, wired in `ci.yml` and self-checked
  by `verify.py gates`. The one-character clause sharpening (`norm.pdf(` → `norm.pdf(`) is ratified (0510).
- The two cosmetic tidy-ups (the vestigial `Locator:` label, the dangling "Held at") and the incomplete-scrub
  fix (the one file verified against the working tree, now against `HEAD`).

## The five findings

**F-11.1 — delete the unreachable duplicate guard.** `_pillar_bump` re-implements `_market_of`'s
market-presence guard and diverged (tests `is None`, raises a bare `TypeError` `where_applicable` would not
catch). It is **dead surface** (0 killers): `resolve_models` refuses any model whose market's valuation
date disagrees with `as_of`, so a market-less model never reaches the bump. **Remedy:** delete the
duplicate, route `_pillar_bump` through `_market_of`. The duplication and the unreachable branch are one
line; removing it closes both (§6 reachability — a guard no test can reach should not exist).

**F-11.2 — the untested pillar-handle narrowing + its refusal oracle.** Three copies of the curve-handle
narrowing; killers 1 / 1 / **0** — T92's stub-handle fixture covered the parallel and date-roll copies, not
the **pillar** one. **Remedy:** a stub-handle fixture reaching the pillar narrowing, **and** — because the
first and third copies share the phrase *"pillars to shift"*, the refusal-oracle shape is latent — assert
**which** guard refuses (the §4 refusal-oracle clause), so a mutation bypassing one cannot hide behind the
other's identical message.

**F-11.3 — the settled-trade branch, tested where it lives.** `paired_mc_spot_greek`'s invariant-6 branch
(`mc_greeks.py:103`) is reached by no fixture — the second consecutive R-track miss of this shape (T92's
`per_path_payoffs` one tranche earlier). **Remedy:** a settled **in-the-money** fixture (T88's premise — ITM
so the fall-through is distinguishable from PV-0) on that entry point. Ties to F-11.5: once the unwrap is
single-homed, this branch exists in one place and one fixture covers it. **Standing R-track premise (0510):**
every new greek/risk entry point with a settled branch carries a settled-ITM fixture at build.

**F-11.4 — single-home the bump-size guard as TWO atoms (ruled 0510).** 8 copies, 3 predicates: a
*differencing* function must reject a zero step (it divides by it); a *bump primitive* may accept a zero
shift (a legitimate no-op). **Remedy: two named atoms — a `step` validator (rejects zero) and a `shift`
validator (allows it)** — not one atom with an `allow_zero` flag. The role difference belongs in the name,
not a boolean parameter (§6 — a step and a shift do not share a shape; one forbids zero, one allows it). The
T80 `checked_positive_horizon` precedent, here single-homing to two homes because there are two contracts.
Each atom's message states its own contract, ending the "a bump size must be finite" phrase that described
both.

**F-11.5 — single-home the `_prepare` unwrap.** The propagate-`PricingFailure` / return-`0.0`-for-settled
unwrap is written six times in `analytic_greeks`. **Remedy:** one helper that unwraps, so a seventh greek
cannot return a *failure* for a settled option by forgetting the `None` branch. This is F-11.3's family from
the writing side, and single-homing it is what makes the standing premise cheap: one settled branch, one
fixture.

## Oracles / discipline
- **F-11.2 and F-11.3 are RED-first** (new oracles reaching previously-untested branches): the pillar
  stub-handle refusal and the settled-ITM paired-greek fixture are failing tests committed before the fix,
  per §4 — these guard previously-uncovered branches, exactly where pre-registration matters.
- **F-11.1, F-11.4, F-11.5 are refactors** proved by the existing suite staying green **plus** the
  single-homing's own coverage: after consolidation, mutate the *single* home and confirm it dies (the atom
  is now the one place T24's-style coverage concentrates — the T87 consolidation payoff, F-11.4/F-11.5's
  version). F-11.4's two atoms each get a killer (a zero *step* rejected, a zero *shift* accepted).
- **No production number changes** — every finding is test/tooling/hygiene; assert the repriced values are
  byte-identical to pre-remediation where a refactor touches a path (the §4 pure-refactor identity).

## F-11.6 — the public-entry-point refusal defect (folded in at build, ruled 0512)
Found while fixing F-11.2's zero-killer: `bucketed_curve_greek` returns `{}` ("flat, no exposure") where it
**cannot bucket** (a non-`DiscountCurve` handle — `_pillars` returns `()`), while the parallel
`book_greek(curve_bump)` on the same book **refuses**. The §4/§3.4 shape — a number where a refusal belongs.
**Remedy:** `_pillars` returns its `PricingFailure` in the no-curve case (it already types for it) and
`bucketed_curve_greek` propagates it — *cannot bucket* refuses, *bucketed-and-flat* still answers empty.
**RED-first:** (a) the two paths agree on refusal on a non-`DiscountCurve` handle, pinning *which* refusal;
(b) F-11.6's fix makes F-11.2's narrowing reachable from the **public** surface, so **F-11.2's second killer
lands here** rather than leaving a single-killer-by-construction oracle. The method note (findings §5): a
zero-killer's first question is reachability, not "add a fixture".

## STATUS.md mechanical counts → the generated block (folded in, 0512)
Move the test / `verify.py`-gate / re-audit counts from `STATUS.md`'s curated half (where they went stale —
~3,250/11/8 against 3,616/13/11) into `status.py`'s generated block, so the drift gate keeps them current.
The curated line now points at the generated block (done by Cowork); `status.py` emits the three counts.

## Provenance / gates
- `acyclic`/`layers`/`fields` green; the new atoms live where their consumers are (L0/L1 — a validator is
  finance-free). `locators` green (already). No `references.md` change (`PAGES-2018` stays `in-hand`).
- Version → **v0.96.0** (one stamp, the whole remediation); floor from the collected count; one `CHANGELOG`
  entry naming the gate + F-11.1–F-11.5.
- `audit_log` #11 row → **complete** (remediated T94); findings doc (3)/(4) committed by path.

## After this tranche — the track switch
Re-audit #11 closes. **R3 (scenario / P&L) is next** (Bernardo's build-channel ruling — the structural
track continues; FX deferred). The presentation unit (README + bibliography tracker + Pages + badges) slots
in the break before R3, as its own non-arc docs/tooling work. I write the R3 arc plan + R3.1 spec, and the
presentation unit, once this remediation merges.
