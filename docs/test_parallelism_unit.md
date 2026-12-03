# Test parallelism — cut the `tests` step with pytest-xdist

**Cowork spec, 2026-12-03.** Bernardo: the CI `tests` step takes ~15 min a push; cut it. A tooling/infra
unit — no `src/` change, no oracle touched. The functional core (pure `price(product, model)`, frozen
inputs, no ambient clock, per-test MC seeds) makes the L0–L5 suite embarrassingly parallel, and running it
parallel is also a standing test of the statelessness claim: a test that passes serially and fails under
`-n auto` is a real hidden-state defect to fix, never a reason to revert.

## Target
Run `verify.py tests` under `pytest-xdist` (`-n auto`) for the parallelisable bulk, leaving the two things
that must not be parallel exactly as they are. Expected ~2× on GitHub's free 2-core runners (more on a
multi-core local machine or paid larger runners — a separate cost call, not this unit).

## The two constraints that shape it
1. **`slow` is never parallel — the §9 isolation rule.** A timed reading taken under worker contention
   measures contention, not run time (T19's 400× artefact). `slow` is already a *separate* `verify.py slow`
   step that times the heavy files one at a time; xdist goes **only** on `verify.py tests`, never on
   `slow`. They don't collide by construction — keep it that way.
2. **`tests/tooling/` must be serialised among itself — the one real race.** Those tests read and write the
   repo tree and run git (the locators gate plants a seeded leak at a tracked path; the mutation-sweep
   known-answer tests, the status generator, the gate tests all touch tree/git state). Two parallel workers
   doing that at once will race. The pure L0–L5 math tests touch none of it, so the fix is only to keep the
   tooling tests off separate workers.

## Mechanism (Code's exact choice; the obligation stated)
- Add `pytest-xdist` to the CI `pip install` line (and any dev-deps group).
- `verify.py tests`: the layer dirs (`tests/L*`) run `-n auto`; `tests/tooling/` runs **serialised** —
  either a separate serial invocation (`-n0`) or pinned to one worker via an `xdist_group` marker applied
  in `tests/tooling/conftest.py` (so no per-file churn). Either is fine; the obligation is *math parallel,
  tooling not racing, `slow` untouched*.
- **The floor count must stay correct** — it comes from `--collect-only`, which xdist does not change; if
  `tests` becomes two invocations, the floor is still asserted over the full collection, not a per-invocation
  count. Keep `TEST_FLOOR` meaning what it means.
- Keep the layer-dir-first ordering (lowest layer still fails fast) where it survives parallelisation.

## Oracle / validation (the parallelism is its own proof)
- **The suite stays green under `-n auto`** — that *is* the validation of the statelessness claim. If any
  test flakes or fails under parallel that passed serial, it is a found hidden-state/order-dependence
  defect: fix the test or the code, do not serialise around it (serialising to hide a real shared-state bug
  would be §9's oracle-trimming one level over). Report any such case as a finding to rule.
- **Measure the real CI wall-clock on both runners** (not local — the §9 rule, exactly as for `slow`): the
  before/after of the `tests` step, ubuntu and windows. "Faster locally" is not the result; the CI reading
  is.
- No determinism change expected: MC seeds are per-test, not shared, so every band/SE is identical under
  any worker count. Assert nothing new here — just confirm the existing MC oracles stay green parallel.

## Charter (§9 — Bernardo's section; proposed line, ratified on his merge)
Add to §9, beside the `slow`-isolation rule: *"`tests` runs under `pytest-xdist` (`-n auto`); `slow` never
does — its reading must be isolated (the T19 rule). The `tests/tooling/` suite mutates the shared tree and
git, so it is serialised among itself (pinned to one worker or run serial) while the pure L0–L5 tests run
parallel. The suite staying green under `-n auto` is the validation of §3's statelessness; a parallel-only
failure is a hidden-state defect to fix, not to serialise around."*

## Gates / provenance
- No `src/` change; `acyclic`/`layers`/`fields`/`locators` untouched. `ci.yml` gains the xdist dep and the
  `-n auto` invocation; `verify.py gates` still agrees (the gate names are unchanged — `tests` and `slow`
  stay the same two steps, only `tests`'s internal invocation changes).
- Version bump + one `CHANGELOG` entry. Its own tranche; sequence is Bernardo's — given the 15-min pain is
  felt on *every* push including the presentation PRs, doing it before T96 makes every later push cheaper,
  but it is not a blocker either way.

## CI-cost rider (folded in, ruled 0519 — same unit, it is CI acceleration)
- **Add a `concurrency` block to `ci.yml`:** `concurrency: {group: ${{ github.ref }}, cancel-in-progress:
  true}`. Without it, two pushes in quick succession both run to completion; with it the older is
  cancelled — and that matters because a Windows run is 16–20 min. One-line hygiene, no gate affected.
  (Code's 0518 rider (1), ruled in.)
- **Keep** the post-merge `main` run even when it re-verifies an identical tree (Code's rider (2)) — cheap
  insurance against a semantic conflict when `main` has moved; the one genuinely redundant case, kept
  deliberately, not a defect.

## Out of scope (recorded, not built here)
- **Mutation-sweep parallelism** (parallelise the re-audit full-tree sweep across mutants with isolated
  worktrees) — the bigger unattended-time lever, but delicate: the sweep's per-mutant bytecode
  invalidation, verified baseline and `-x` verdict mode must each hold per worker. A separate follow-on
  unit, pulled only if re-audit sweep time becomes the pain (Bernardo chose the `tests` step, not this).
- **Paid larger CI runners** — a recurring cost decision, Bernardo's, if free-runner ~2× is not enough.
