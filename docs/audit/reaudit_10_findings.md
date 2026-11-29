# Re-audit #10 — the FIRST structural-arc close (R1: representation & mark-to-market)

**Trigger:** arc close (T81–T86, 7 tranches since #9 at T79). **Tree:** `main` at `822f376`, v0.88.0,
3385 tests. **Scope set** by Cowork at 0466. Passes (1) and (2) are Code's and are below; (3) and (4)
are Cowork's.

Every count here is **parser-derived** and carries the command that produced it (F-9.2's adopted
practice). Nothing is read off a grep by eye.

## (1) Oracle power — sweep: 54 applied / 50 killed / 4 survived / 0 errored

| item | applied | killed | survived |
|---|---|---|---|
| proactive invariant-6 — every atom-routed call site | 38/38 | 38 | 0 |
| the invariant-6 **boundary**, mutated at the atom | 3/3 | 3 | 0 |
| the status instrument + the test-pricer-only axes + the new surface | 8/8 | 6 | 2 → **F-10.2** |
| oldest tree — the canonical regression targets (T1–T37) | 4/4 | 3 | 1 → **F-10.3** |
| the survivor's **sibling** inline-boundary site | 1/1 | 0 | 1 → **F-10.3** |

Plus one **probe** outside the tree (a purpose-built test, not a committed one): 1 applied, 1
survived → **F-10.1**.

**The invariant-6 run is clean and its shape changed.** Site discovery is parser-derived
(`grep -rn is_historical src/pricebook/`, 69 lines; 38 are mutable code, 3 are prose and are
**reported** below rather than dropped, the rest are imports). More importantly, since T65 single-homed
the comparison, the **boundary** is now one mutation tree-wide instead of 38 per-site ones, which is
strictly stronger: T24's `>` → `>=` slip — a measured 41% mispricing when it was found — now dies to
**34 killers**, and the two degenerate directions to **71** and **350**. The consolidation did not
merely tidy the comparison; it made the boundary oracle-able everywhere at once.

**OI-3 is still not re-introducible.** Restoring `norm_cdf`'s cancelling form
(`0.5*(1+erf)` for `erfc(-x/√2)/2`) dies in `tests/L0` — confirming #9's result, and F-8.6's
`approx` floor has not resurrected the real defect.

**Reported, not dropped — the 3 prose sites** the site-enumerator skipped:
`engine/forward_cds.py:62`, `risk/mc_exposure.py:39`, `risk/mc_exposure.py:72`. All three are
docstring references to the atom, not code.

### F-10.1 [oracle power] — the T84 guard-fall-through watch has its SECOND INSTANCE, and it is MEASURED

`priced_trades` carries two currency refusals — one for a foreign `pv`, one for a foreign `accrued` —
and **both can catch the same input**. Probed rather than assumed: a pricer returning `pv` *and*
`accrued` in EUR against a USD book trips both, and the messages read

- pv guard: *"… unlike currencies **cannot be summed**, and cross-currency netting is not modelled yet"*
- accrued guard: *"… the accrued column **cannot be summed** across currencies …"*

`"cannot be summed"` is the phrase **two committed oracles assert and the only thing they assert**
beyond `isinstance` — `tests/L4/test_mtm_report.py:418` and `tests/L5/test_mixed_book_capstone.py:396`
(`grep -n "cannot be summed" tests/` → exactly those two). So an oracle cannot tell which guard fired.

**Measured, not inferred.** Those two fixtures price with `accrued=None`, so *today* removing the pv
guard yields no refusal at all and the `isinstance` assertion kills it. Rewriting the same oracle with
a **decomposing** foreign pricer — changing nothing else, same assertions — and removing the pv guard:
**the mutation survives** (`applied 1/1, killed 0, survived 1`).

So the hole is real and **dormant, with a named arming event**: `to_go_deeper` already says engines
*should* populate `accrued`. The day one does, or the day either fixture gains a decomposing pricer,
this becomes live. Remedy is one word in two assertions — assert the *distinguishing* phrase
(`"accrued"`), not the shared one — plus, optionally, rewording so the two messages share no phrase.

**This is the second instance.** Per 0456, a second instance graduates the watch to a §4 clause
verbatim: *a refusal oracle pins WHICH guard refused, not merely that one did.* → Cowork to rule.

### F-10.2 [oracle power] — the status instrument's deferred-row logic is unoracled, including its own docstring's claim

Two mutations of `tests/tooling/status.py` survive the **full suite**:

1. **the built-count includes the deferred row** (`REPRESENTATION_ROSTER` → `… + DEFERRED_REPRESENTATION`
   in the `built` sum). It survives because `Portfolio` is not built, so the extra term is `False`
   today — but the behaviours are **not** identical: the moment a deferred type is built the scoreboard
   reads "5 of 4". Not an equivalent mutant (§4 requires that to be *proved*, and here it is false).
2. **a deferred row cannot flip to "yes"** (`mark = "**yes**" if … else "deferred"` → `mark = "deferred"`).
   This one matters because the module's own docstring says *"Detection still applies, so if one is
   ever built the row flips by itself"* — **and nothing tests that claim.** A doc asserting a practice
   that is not verified, in code added one day earlier.

The denominator mutation, by contrast, **dies** — the drift gate catches it, because the *committed*
page is a fixed artifact and only the generator moves. (I had hypothesised the gate was structurally
blind to render changes; measuring it first is why that did not reach this document.)

Remedy: one test declaring a deferred type in the fixture tree, asserting the row flips to **yes**
*and* the count stays `4 of 4` — deferred excluded from numerator and denominator alike.

### F-10.3 [oracle power + duplication, OLDEST TREE] — two invariant-6 boundaries BYPASS the atom, and both slips survive

`engine/inflation.py` writes the pay boundary **inline** instead of calling `is_historical`:

```
125:    future = [(pay, psi) for _, pay, psi in schedule.periods() if pay > vd]
126:    principal_due = schedule.dates[-1] > vd
```

Both `>` → `>=` slips **survive the whole suite with zero killers** (`applied 1/1, killed 0,
survived 1`, each). They are invisible to the 38-site proactive run *because they do not call the
atom* — which is precisely what the atom's own docstring says it exists to prevent: *"Five engines
inlining one comparison makes a divergence between them expressible."* The consolidation is
incomplete, and the unconsolidated sites are exactly the ones with no oracle power.

**Severity measured, not inferred** (§8: characterise by the domain, not one sample). A linker whose
final flow lands exactly on the valuation date:

| | true | with both boundaries slipped |
|---|---|---|
| last flow **on** `valuation_date` | **0.00** | **1,015,000.00** |
| last flow one day later | 1,014,972.19 | 1,014,972.19 |

A **matured** bond marked at full notional plus the final coupon, undiscounted — invariant 6's exact
failure mode, on a 1M notional, unnoticed by 3385 tests. The production code is **correct**; what is
missing is oracle power on the boundary and the atom's use. Same class as F-9.5: right answer, blind
oracle.

The site enumeration is parser-derived —
`grep -rnE "(>|>=|<|<=) *(vd|valuation_date)\b|\b(vd|valuation_date) *(>|>=|<|<=)" src/pricebook/`
→ 4 hits: these two, one prose line in `market/equity.py:28`, and `engine/yoy.py:63`
(`market.valuation_date <= reset_date`), which is a **reset**-date comparison, not a pay boundary, and
so is a separate question for Cowork rather than part of this finding.

Remedy: route both through `is_historical`, with a fixture whose final flow lands exactly on the
valuation date (the straddle premise sharpened — the boundary must be **hit exactly**, not merely
straddled, or the slip stays invisible).

### F-10.4 [sweep methodology — no action, already adopted] — single-killer counts are SCOPE-dependent

T86's sweep reported four single-killers against the capstone file alone; the same mutations measured
**tree-wide** have **3–34 killers each**. A per-file sweep over-reports single-killers, so the metric is
meaningless without naming the test set it was measured over. Already folded into this re-audit's scope
at 0466; recorded here so the next audit inherits it.

### Two harness errors, both caught by the instrument's own guards

Worth recording because they are the guards earning their place, not incidents. I passed a **guessed**
test path (`tests/L4/test_yoy.py`, which does not exist — the file is `test_yoy_inflation_swap.py`) and
the **verified-baseline** guard refused to proceed rather than reporting every mutant as killed; and I
passed a wrong source fragment for `norm_cdf` and the positional-addressing assertion rejected it.
Either would have produced a false clean sheet in a hand-rolled loop. Derive paths, never guess them.

## (2) Cross-tranche consistency and duplication — clean, except F-10.3

- **The shared representation path did NOT fork.** The book's band is accumulated in exactly one place:
  `grep -rn standard_error src/pricebook/engine/{position,mtm,trade}.py` shows the accumulation in
  `position.py:141-151` and the per-trade scaling in `trade.py:58-70`, and **none in `mtm.py`** — the
  report totals through `combine`, as T85 required. The other modules naming `standard_error`
  (`mc_estimator`, `black_mc`, the three MC engines, `mc_exposure`) **produce** an estimate rather than
  combining a book's, which is a different idea and correctly separate (§6's leg-vs-YoY-leg line).
- **C17 holds.** `implied_carry` is defined once (`src/pricebook/market/equity.py:101`) with 6 files
  referencing it — the T80 consolidation has not drifted.
- **The duplication finding of this re-audit is F-10.3's two inline boundaries**, which is a
  consistency defect (a convention with a single home, bypassed) rather than a size-of-code one.

## (3) Register accuracy — Cowork: CLEAN (one drift, mechanised)

`grep`-derived: `audit_log` **0 rows** claiming "remediation owed" (both #8 and #9 rot found and fixed —
#9 by Cowork 0467, #8 by Code 0468; #8 sat stale 13 tranches); `references.md` **0** stale/in-progress
headers; the four new structural `to_go_deeper` notes (cross-trade seeding, accrued decomposition,
config-aware dispatch, §6.2.2) present; the R1 standing premises present; `OPEN.md` carries its live
items (OI-5/6/7/8/9 — the fields + slow exemptions, triggers intact); `STATUS.md` generated rows are
drift-gated, curated rows (bibliography, 1.0 scorecard) current. **The one register finding is the
`audit_log`-row-rot MECHANISM** (a row is written at *open* and needs a second edit at remediation
*merge*; the second event has no prompting artifact, so it rots green — both #8 and #9 identically).
Ruled 0469/0471: **gated** (statically decidable, drifted twice — the §7 references-gate precedent),
built in the remediation, choosing the cheapest exact form (≤1 open row, or findings-doc-derived),
proven-to-fail. The checklist is the prompt; the gate is the fix (§9 mechanical-not-remembered).

## (4) Charter staleness and the TRACK SWITCH — Cowork: one graduation, one hold, track = R2

- **Charter coherent after one structural arc.** The two-track/1.0 amendment (§1) and the
  re-audit-as-track-switch (§9) describe reality; nothing stale.
- **ONE clause graduates: the T84 watch → §4** (F-10.1, the measured second instance — ruled 0471(a);
  the §4 edit is committed with this re-audit). *a refusal oracle pins WHICH guard refused.*
- **ONE premise HOLDS (does not graduate): the T85 test-pricer-only-axis premise** — #10 surfaced no
  clean single-killer second instance (F-10.1 is the T84 zero-killer shape); stays an arc-doc premise,
  candidate §9 clause pending R2's greeks-of-an-estimate (0471(b)).
- **§4's size** — the degenerate-fixture catalogue + the new refusal clause make §4 larger; the
  condensation pass stays a recorded watch (a tooling/docs tranche, not done here).
- **TRACK SWITCH: R2 (greeks) next** — the agreed R1→R2-before-FX sequence, confirmed; FX is the
  literature arc after R2.

## Status

Passes (1) and (2) **done**. **Zero `src` defects** — the tenth running. Three findings needing
remediation (F-10.1, F-10.2, F-10.3), all **test/tooling-only**: two blind oracles and one incomplete
consolidation, with the production code correct in every case. Tree byte-identical to `HEAD` after the
sweep (the F-8.2 check: `git status --porcelain` empty), suite green at 3385.
