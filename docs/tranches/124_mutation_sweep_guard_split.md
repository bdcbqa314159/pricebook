# T124 — split the mutation-sweep tests along their real subject seam (OI-11 lossless-first)

**Type:** test/tooling only. No `src/` change, no new oracle, no version-behaviour change.
**Trigger:** OI-11's predictive escalation (ruled 0619). `tests/tooling/test_mutation_sweep.py` is the
**second** file to reach the Windows `slow` boundary (9.4 / 10.4 / 10.5 / 11.9 — flapping across the 10s
ceiling at ~94%+). OI-11's order is lossless-reduction-first, and one **remains**: a split along a real
subject seam, so the relative ceiling is **not** triggered. This is that split.

## What to do

Split `tests/tooling/test_mutation_sweep.py` into two files along the instrument's **own** responsibility
seam — the same seam the instrument's modules already draw (`_counting` / `_signals`, the review guard):

- `tests/tooling/test_mutation_sweep_guard.py` — the **environment / review-guard** tests: the
  worktree-HEAD-vs-`main` refusal (F-13.12 / F-14.1 — the stale-clone refused, the detached-at-main-SHA
  accepted, the with- and without-a-main-reference environments), and anything that **builds a repo and runs
  git**. This is the slow half (the fixtures that cost the seconds).
- `tests/tooling/test_mutation_sweep.py` — the **mutation-scoring** tests that remain: verdict
  (applied/killed/survived/errored), the verified baseline, per-mutant bytecode invalidation,
  `generated == enumerated`, the counting mode, the single-killer signals.

It is a genuine seam, not a clock-driven cut: the two halves test different responsibilities and already
live in different parts of the instrument. §9 permits this as lossless; it is **not** the over-splitting §9
warns against.

## Oracle / acceptance (the §9 lossless-reduction discipline)

1. **Lossless — no test lost.** The `tests` floor is the guard: it rises by exactly the count moved (every
   test in the old file appears in one of the two new files; total unchanged). The floor gate enumerates
   every test dir, so the new file is discovered (T26b).
2. **CI-measured, both runners, not a local re-time** (§9's binding rule). Both files must read **comfortably
   under** the 10s Windows ceiling with margin — the target is to clear OI-11's ~78% band, not merely to
   pass once. The reading that counts is `main`'s full tier (ubuntu + windows), via `workflow_dispatch` on
   the branch if a pre-merge CI read is wanted.
3. If the guard half **still** sits above the band after the split (its repo-building fixtures are the cost
   and cannot be cheapened further), then — and only then — it is at its numerical floor with no lossless
   reduction left, which is OI-11's real relative-ceiling trigger: raise it as an `Ask:` for Bernardo's §9
   design call, do **not** take an exemption for a gate that passes (§8, the backed-out OI-13).

## Notes

- Pure test reorganization: `verify.py` gates, ruff, pyright unaffected; no `CHANGELOG` behaviour entry
  beyond the tranche's own line; version bump per §9.
- OI-11 is updated by this tranche's docs to record the split landed and the post-split CI readings (so the
  entry's margin history stays current, the F-9.2 parser-derived-counts practice).
