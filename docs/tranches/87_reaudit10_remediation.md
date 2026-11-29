# T87 — re-audit #10 remediation (test / tooling only, zero `src` defects)

**Cowork spec, 2026-11-29.** One tranche closing re-audit #10's three findings + the 0469 `audit_log` gate +
(c)'s reset-boundary measurement — the T59/T65/T80 precedent (a single test/tooling/hygiene tranche). No
production behaviour changes: every finding is a **blind oracle** or a **bypassed/unoracled** convention, not
a wrong number.

## Items
1. **F-10.1 — arm the dormant guard-fall-through blind spot** (now a §4 clause — graduated at re-audit #10).
   `priced_trades`'s two currency refusals both say "cannot be summed", so a mutation rewriting one (with a
   decomposing foreign pricer) + dropping the pv guard **survives**. **Assert WHICH refusal fires** (pin each
   guard by a distinguishing assertion, not the shared message) and give each a **second killer**, so the
   bypass dies now rather than when an engine first populates `accrued`.
2. **F-10.2 — oracle the status instrument's deferred-row logic.** Two mutations survive the suite (in the
   T86 deferred-row code), including the docstring's own "a deferred row flips by itself if built" claim.
   Add tests that exercise the deferred-row path (a deferred entry that becomes built flips; a built one does
   not read deferred) — the instrument's own known-answer discipline, applied to the branch it lacked.
3. **F-10.3 — route `inflation.py:125,126` through the `is_historical` atom** (a **pure refactor** — the
   inline `pay > vd` is bit-identical to `not is_historical(pay, vd)`; prove it, §4 pure-refactor). This is
   why the 38-site invariant-6 run could not see them, and the atom's docstring says it exists to prevent
   exactly this. Add a fixture whose **final flow hits the valuation date EXACTLY** (the straddle premise
   sharpened — merely straddling leaves the slip invisible; measured **1,015,000 vs 0** on a 1M linker).
   Production is unchanged; the boundary becomes oracle-able tree-wide, as the single-homing intends.
4. **The 0469 `audit_log`-row-staleness GATE.** A `verify.py` check, cheapest **exact** form (the ≤1-open-row
   invariant, or findings-doc-derived status), **proven-to-fail** (plant a second "open" row / an open
   finding against a complete row; confirm it reddens; remove; green). The §7 references-gate precedent:
   statically decidable, drifted twice (#8, #9). Wire it into `ci.yml` and the §9 gate list + `verify.py
   gates` agreement (or it is a lint nobody runs — the §9 named-but-not-invoked defect).
5. **(c) — measure `yoy.py:63`'s reset-date boundary** (ruled OUT of the invariant-6 atom, 0471(c) — a
   known-vs-projected-fixing boundary, not a settled-flow one). Mutate it; if it **survives** it is its own
   blind spot and gets a boundary-exact fixture recorded as its **own** convention (not folded into
   invariant-6); if it already dies, record the killers and move on.

## Gates / provenance
- Test/tooling/`src`-refactor only; the one `src` touch (F-10.3) is a **proven bit-identical** route-through,
  not a behaviour change — zero `src` defects holds. New gate wired per §9 (CI + named + implemented).
- Version → **v0.89.0**; floor from the collected count; one `CHANGELOG` entry.
- `audit_log` #10 row → **complete** on this merge (and the new gate makes that edit's absence fail CI next
  time).

## After T87
Re-audit #10 **closes**. The track switch (ruled 0471) opens **R2 — greeks** (the first risk arc; the
`to_go_deeper` config-aware-dispatch / real-MC-band question is R2's to settle). FX is the literature arc
after R2.
