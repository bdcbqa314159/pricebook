# T104 — re-audit #12 remediation (test/tooling + cleanup; no `src/` behaviour change)

**Cowork spec, 2026-12-08.** The second remediation tranche (the T45/T59/T65/T94 precedent — one
test/tooling + cleanup pass). T103 took the `src/` contract hole; T104 takes the rest of the nine: the
IP-guard hardening, the two pure-cleanup duplications, the by-hand step pairing, the dev-tool honesty
defect, and the sweep instrument's generator guard. None changes a priced number.

## The findings, and the fix each takes
- **F-12.3 + F-12.4 — the IP guard (highest stakes, latent not live).** `tests/tooling/test_site.py:56`
  reads `{k: v for k, v in options.items() if k.startswith("show_docstring")}` — i.e. only the switches the
  config already contains, so it pins 9 of the installed handler's 15 and a handler upgrade is unexamined
  by construction, and it is a **single-killer** on the one guard whose failure is a **copyright leak**. Fix
  (closes both): **derive the required set from the installed handler** (enumerate every `show_docstring_*`
  the handler offers) and assert every one is pinned false — the second killer and the closed domain in one,
  failing when the handler grows rather than when someone remembers to look. The deployed `/api/` page
  carries no notation today (Code fetched it), so this is hardening, not a live leak.
- **F-12.1 — `applied_to` re-implements `where_applicable`'s tolerance** (proven equivalent). Single-home the
  tolerance onto `where_applicable`; **do not merge the refusals** — the per-book refusal is correct and
  `book_greek`'s zero-greek is correct (T100's not-merge-the-second-differences ruling, both directions).
  (Coordinate with T103, which also touches `applied_to`'s refusal arm — land T103 first, then this cleanup
  sits on the corrected contract.)
- **F-12.2 — `_shifted` byte-identical** at `book_risk.py:146` and `attribution.py:191` (AST-compared).
  Extract to one home, both consumers tested (the F-7.2 / F-11.1 precedent). §6 rule-of-two.
- **F-12.5 — the bump↔step pairing is by hand** across five parallel constants, and `_second_difference`
  (`book_risk.py:128`) **hardcodes `_SPOT_BUMP` as its inner step** (`:137/:140`) for any bump handed it —
  correct only because gamma (`:107`) is its sole consumer. Extract **the factor-with-its-differentiation-
  scale partial** so a mis-pairing cannot hide; **not `Axis`** (§6 forbids `book_risk` carrying an unread
  `shock`). The oracle is a mutation routing a non-spot bump through `_second_difference` and reading the
  wrong-scale result — which the partial makes impossible to express.
- **F-12.8 — `verify.py tests --layer 2` prints "555 passed" over a tier that cannot run** (no `tests/L2`).
  Take the **two-line remedy: refuse an absent tier** (a layer with no `tests/LN` dir is an error, not a
  silent pass). The `tests/L2`-creation-and-move-the-round-trips option is **declined to `to_go_deeper`** —
  products are covered incidentally from L4/L0, so a dedicated tier is completeness-for-its-own-sake until a
  product pull wants it.
- **F-12.9 — the sweep generator skipped 8/36 sites** (a trailing-colon filter dropped every comprehension
  guard — exactly the premium-schedule sites). Wire the **§9 clause** into `tests/tooling/mutation_sweep.py`:
  a *generated* mutation set asserts `generated == enumerated` (against an independent site enumeration)
  before its verdict is read. The instrument's own known-answer tests gain a case where the generator
  under-enumerates and the assertion trips.

## Oracles (RED-first, §4)
- Each fix is RED-first in its own domain: the IP test gains a mutation that **adds** a `show_docstring_*`
  default and must fail (domain now closed); the dedup extractions keep their consumers' existing oracles
  green **and** add the single-home's own test; the `_second_difference` partial gets the wrong-scale
  mutation that the partial makes unexpressible; `--layer 2` gains a test asserting it **refuses**; the
  generator gains the `generated == enumerated` known-answer case.
- **No priced number moves**, so the whole existing suite staying green at its tolerances is a necessary
  guard (not the anchor) — the anchors are the new per-fix tests above.

## Degeneracy / premises
- F-12.4's fix must enumerate from the **installed handler**, not a hand-written list (a list is the §9
  can't-fail shape and the very defect — a list goes stale exactly as the config did). The test derives the
  required set from the authority (the handler), the F-7.1 derive-don't-restate shape.

## Pieces, layer, reuse (anchors GREPPED — all present)
- `tests/tooling/test_site.py:56` (IP switch set); `risk/book_risk.py:146` + `risk/attribution.py:191`
  (`_shifted` dup); `risk/book_risk.py:128` (`_second_difference`, hardcoded `_SPOT_BUMP`);
  `tests/tooling/verify.py` (the `--layer` run); `tests/tooling/mutation_sweep.py` (the generator).
  Layers unchanged; this is test/tooling + a `risk/` extraction. `fields` ≤5.

## Provenance / gates
- `acyclic`/`layers`/`fields` green; **no `references.md` change**; version → next in sequence; floor rises
  by the new tests; one `CHANGELOG` entry. The §9 F-12.9 clause and §6 rule-of-two are the governing rules.

## After T104
Re-audit #12 **closes** on this merge (audit_log row → complete). Then the queued **OI-10** engine tranche
(`three_halves._MAX_NONCENTRALITY` 1e8→1e7 + the mandatory premise test, closing the OI-10 exemption), then
the track swings to **FX** — the FX1 spec is mine at the arc open.
