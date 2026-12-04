# CI job-split — the free 1.55× on gate wall-clock

**Cowork spec, 2026-12-04.** Bernardo's standing pain: waiting on the gates is too long. Code measured
(0522) that the large lever is **not** more worker parallelism (that is the 2-core ceiling T96 already hit)
but that `tests` and `slow` are **sequential steps in one job while being completely independent**. Split
them into parallel jobs and the wall-clock falls with no oracle touched and no cost. This is the next CI
unit, ahead of the Pages site and R3 — the pain is paid on every push.

## Target (approved as measured)
Three jobs per OS instead of one — **`static`** (the 11 `verify.py` gates + `ruff` + `pyright`),
**`tests`**, **`slow`** — running in parallel. Measured by Code on run 47228386447:

| | one job (windows / ubuntu) | three jobs (windows / ubuntu) |
|---|---|---|
| wall-clock | 827s / 546s | **535s / 356s** |

CI wall-clock is `max(windows, ubuntu)`: **827s → 535s, 1.55× (13.8 → 8.9 min).** Runner-time rises +9%
(checkout + pip repeated three times); the repo is **public**, so Actions minutes are free — the trade is
wall-clock for nothing.

## Why it honours §9 isolation — and improves it (the ruling the split turns on)
§9 forbids timing `slow` "concurrently with the full suite or a type-checker" because that measures
**contention**. A separate GitHub **job runs on a separate VM**, so there is no contention: `slow` gets a
machine to itself. **Today** it runs on the same machine immediately after a ten-worker parallel suite —
which is worse. So isolation is **strictly better** after the split, not weakened. Ruled: the split is the
correct way to honour the isolation rule, not a violation of it. (A short §9 note records that a separate
*job* is a separate *VM* — Bernardo's section, ratified on merge.)

## Floor accounting — intact (the trap in the *other* split, avoided)
`verify.py tests` keeps its `--collect-only` floor assertion inside the `tests` job; `slow` needs none.
The split that WOULD break the floor is splitting `tests` itself *by layer* across jobs (no single job sees
the whole count) — that is **not** this unit; see deferred below.

## In scope
- The three-job-per-OS split (`static` / `tests` / `slow`), `ci.yml` only.
- **The pip-cache rider (folded in):** `actions/setup-python`'s `cache: pip` — ~29s × the repeated setups
  after the split. Free, lossless.
- The `gates` gate must still see the charter/`ci.yml` agreement after the topology change — confirm it
  (the gate names must still resolve across the new job layout; a gate moving to the `static` job is still
  "invoked in ci.yml", which is what `verify.py gates` checks).

## Deferred (recorded, not built here)
- **Splitting `tests` by layer into its own job** — gets windows ~535s → ~6.5 min once `slow` is off the
  path, but needs the **floor moved to a dedicated `--collect-only` job** so no execution job is held to a
  partial count, and it still bottoms out at `test_timer_option.py` (70% of the `tests` path). More
  complexity, smaller gain. Pull only if 8.9 min still hurts after this unit.
- **The real step change past ~6.5 min is `test_timer_option.py`'s path counts** — the OI-9 oracle
  question (does a lower first-passage path count still resolve the defects its band is sized for?), not a
  CI-topology one. Its own oracle-careful unit, pulled when Bernardo wants sub-6-min.
- **Larger paid runners** — now unnecessary as a first move (this free split beats them); a cost lever only
  if the free topology is exhausted.

## Gates / provenance
- `ci.yml` only; no `src/`, no `tests/`, no new `verify.py` gate. Version bump + one `CHANGELOG` entry.
- The `gates` gate stays green (names ↔ invocations agree across the new jobs). `tests` floor intact.
- Measure the result **paired and controlled** per the §9 effect-size clause (0521) — the before is this
  same tree's one-job run in the same window, not a historical number.

## Sequence
Next, ahead of the Pages site and R3 — the gate wait is paid on every push, so making it 1.55× cheaper
first makes every later PR cheaper. Pages then R3 follow unchanged.
