#!/usr/bin/env python3
"""Verification gates — carried from the migration tree, trimmed to what still applies.

**Trimmed on the reset (2026-10-30, `docs/handoffs/rulings_reset_to_fresh_repo.md`):** the
`quarry` gate (an import-floor on the old tree, which is now gitignored reference material) and
the drawdown/reconciliation reporting. Both measured *migration progress*, and there is no
migration to measure — the stock is mined by hand, never imported.

**Kept, because each exists for a defect that got through** and the reasons outlive the frame:
`acyclic` (layer direction), `layers` (semantic layer conformance), `fields` (≤5 dataclass
fields), `debt` (no silent suppressions), `provenance` (every module names its source and its
oracle), `version`, `slow` (the per-file wall-clock ceiling — three per-path-loop incidents),
and `tests` with a collection floor (CI once gated 177 of 366 tests while reporting green).

verify.py — the new tree's entire audit setup, one flat script.

Subcommands (each a small function; `all` is the CI / merge gate):

    acyclic            FAIL if any import points upward across layers
    tests --layer N    run only the tests at layer <= N (staged tests)
    fields             FAIL if a products/foundation value dataclass has >5 fields w/o exemption
    layers             FAIL if L0 (foundation/) contains finance vocabulary (semantic layer gate)
    debt               FAIL if suppressions - OPEN.md ng-ledger entries != 0
    slow               FAIL any test file over the per-file wall-clock ceiling (7c)
    provenance         FAIL if a landed module lacks its 4-line header
    version            FAIL if __version__ != top CHANGELOG.md entry
    all                everything above

The 5-argument ceiling (CLAUDE.md 3b) is enforced by the CI ruff step
(`ruff check src/pricebook`, rule PLR0913). Its dataclass-field analogue —
a product with 8 loose primitives is the same un-bundled smell PLR0913 can't
see — is the `fields` check here (docs/09).

No framework, no plugins — if a sixth check is ever needed it is one more
function then, not an abstraction now (CLAUDE.md 6b, docs/09).
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import re
import subprocess
import time
import sys
from collections.abc import Callable, Sequence
import pathlib
from collections.abc import Iterable
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src" / "pricebook"
TESTS = ROOT / "tests"
CHANGELOG = ROOT / "CHANGELOG.md"
OPEN = ROOT / "OPEN.md"

# The spine: package name -> layer rank. Dependencies may point DOWN (lower or
# equal rank) only, never up. This IS the law from CLAUDE.md 1.
LAYER = {
    "foundation": 0,
    "market": 1,
    "products": 2,
    "models": 3,
    "calibration": 3,
    "engine": 4,
    "risk": 5,
    "shell": 6,
}

# Suppression markers that must each be matched by an OPEN.md ledger entry.
_SUPPRESSIONS = re.compile(r"# *type: *ignore|# *noqa|# *pragma: *no cover|@pytest\.mark\.skip")


def _src_modules() -> list[Path]:
    return sorted(p for p in SRC.rglob("*.py") if p.name != "__init__.py")


def _read(p: Path) -> str:
    return p.read_text(encoding="utf-8")


def acyclic() -> list[str]:
    """FAIL if any pricebook import targets a higher layer than its importer.

    ponytail: layer-rank check, not full Tarjan SCC. It catches every upward
    edge (the load-bearing invariant); add SCC if an intra-layer cycle ever
    bites. Equal-rank imports (within a layer) are allowed.
    """
    errs: list[str] = []
    for mod in _src_modules():
        rel = mod.relative_to(SRC)
        importer_layer = LAYER.get(rel.parts[0])
        if importer_layer is None:
            # **An unmapped package FAILS rather than being skipped** (ruled 0446, T82). The
            # `.get()`-and-`continue` this replaces meant a new top-level package escaped semantic
            # layer-checking **silently** — the §9 empty-gate shape, and it was about to matter: the
            # structural track adds packages (a `representation/` was the obvious next one), and any
            # of them would have been exempt from the one gate that enforces §2's direction. The
            # violation is statically decidable, so it is gateable by §9's own boundary.
            errs.append(
                f"{rel}: '{rel.parts[0]}' is not in verify.py's LAYER map, so this module is "
                "exempt from layer checking — add it to LAYER (with the layer §2 assigns it) "
                "rather than leaving a package the gate cannot see"
            )
            continue
        tree = ast.parse(_read(mod), filename=str(mod))
        for node in ast.walk(tree):
            targets = []
            if isinstance(node, ast.ImportFrom) and node.module:
                targets.append(node.module)
            elif isinstance(node, ast.Import):
                targets += [n.name for n in node.names]
            for t in targets:
                parts = t.split(".")
                if len(parts) >= 2 and parts[0] == "pricebook":
                    dep_layer = LAYER.get(parts[1])
                    if dep_layer is not None and dep_layer > importer_layer:
                        errs.append(
                            f"{rel}: {rel.parts[0]}(L{importer_layer}) imports "
                            f"{parts[1]}(L{dep_layer}) — upward import"
                        )
    return errs


#: Per-file wall-clock ceiling, seconds (CLAUDE.md 7c). Promoted from NG-WATCH-CLOCK on its
#: second instance. A scalar closed form called inside a path loop is O(paths x steps) Python
#: calls: it cost one file 73s (rates MC draft) and 59s (equity exposure draft), both under 1s
#: once vectorised. Measured headroom at the time of landing: the slowest file was 0.99s, and
#: most of that is interpreter startup -- so 10s is ~10x the slowest honest file and ~6x under
#: the failures it exists to catch, which runner variance cannot bridge in either direction.
SLOW_TEST_CEILING_S = 10.0
#: An honestly-heavy file says so, in the file, with a reason -- never silently (the
#: `fields-exempt` pattern). Exemptions are ledgered like any other suppression.
SLOW_EXEMPT = "# slow-test-exempt:"


#: How many of the slowest files `slow` reports. **Ten, measured not guessed**: the first run of this
#: report showed **five** Windows files between 78% and 87% of the ceiling, so a top-5 cannot show
#: where the neighbourhood ends — which is the whole point of reporting a margin.
_SLOW_REPORT_N = 10


def confirmed_over(readings: Sequence[float], ceiling: float) -> bool:
    """Is this file **really** over the ceiling? The better of its readings decides.

    **Why a second reading, and why NOT the relative ceiling OI-11 proposed** (Bernardo's §9 call,
    taken on four full-tier measurements rather than on the hypothesis). The gate was flapping on
    Windows, and the natural theory was a run-wide slowdown — normalise each file by its share of the
    run and a slow runner scales everything together. The data refuted it:

        per-run median of the top-10:   6.80 / 7.15 / 7.75 / 7.10s   -> spread 1.14x
        most files, run to run:         1.08x - 1.24x
        hw_bermudan:                    8.1 / 9.4 / 8.3 / 13.8       -> 1.70x its own baseline
        bivariate_normal:               <6.2 ... 11.0 (0.55s locally, 105 tests, no numerical work)

    The runner is **not** uniformly slow — the baseline cluster barely moves. **One file stalls,
    transiently and independently**, so the median holds still while the stalling file's ratio spikes
    with its absolute time (1.38 / 1.45 / 1.42 / 1.94). A relative ceiling would have to sit above
    1.94x median — looser than the absolute 10s — to pass the worst run, and would then catch nothing.

    So the remedy matches the measured failure mode rather than the guessed one: a breach is
    **confirmed**, not assumed. A transient stall vanishes on the second reading; a genuinely slow file
    — the 60-70x regression this gate exists for — is slow on every reading. It is not a weakening:
    the threshold is unchanged and only *confidence in the measurement* improves. And it is free on a
    green run, because only a file that breached is re-timed.

    Pure, and named, so the policy is testable without running the suite (§4: extract the step an
    oracle needs to reach). `min` rather than "the last reading" because which sample stalled is not
    knowable — a policy reading only the second would be a different and worse gate.
    """
    if not readings:
        raise ValueError(
            "a verdict needs at least one reading: an empty set would report `False` — "
            "indistinguishable from 'under the ceiling', which is a verdict, and the wrong one"
        )
    return min(readings) > ceiling


def readings_for(time_once: Callable[[], float], ceiling: float) -> list[float]:
    """Time a file once; re-time it **only** if the first reading breaches.

    The wiring beside `confirmed_over`'s policy, named for the same reason: so a test can assert the
    two claims the change rests on without running the suite — that a breach really is re-timed, and
    that a passing file is timed **exactly once**, which is what makes the fix free on a green run.
    Taking the timer as an argument is what makes that deterministic; a test that measured real
    seconds would be asserting the clock.
    """
    first = time_once()
    if first <= ceiling:
        return [first]
    return [first, time_once()]


def slow_tests() -> list[str]:
    """FAIL any test file over `SLOW_TEST_CEILING_S`. The floor rule's TIME analogue: the other
    faces bound what a check examined, this one bounds what it costs to examine it. Twice a
    per-path Python loop made a file 60-70x its vectorised cost, and nothing failed -- the suite
    was green and merely slow, which no gate could see."""
    out: list[str] = []
    timings: list[tuple[float, Path]] = []
    for f in sorted(TESTS.rglob("test_*.py")):
        if SLOW_EXEMPT in f.read_text(encoding="utf-8"):
            continue
        def time_once(path: Path = f) -> float:
            t0 = time.time()
            subprocess.call(
                [sys.executable, "-m", "pytest", str(path), "-q", "--no-header"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            return time.time() - t0

        # **Confirm a breach — a transient per-file stall is the measured failure mode.** Only a
        # breaching file is re-timed, so a green run costs nothing extra. See `confirmed_over`.
        readings = readings_for(time_once, SLOW_TEST_CEILING_S)
        if len(readings) > 1:
            print(
                f"  re-timed {f.name}: {readings[0]:.1f}s then {readings[1]:.1f}s "
                f"(a breach is confirmed by the better reading, never by one sample)"
            )

        # The *reported* time is the better reading too, so the margin report and the verdict cannot
        # disagree -- a file shown at 13.8s but passing would read as the gate failing to fire.
        timings.append((min(readings), f))

        if confirmed_over(readings, SLOW_TEST_CEILING_S):
            out.append(
                f"{f} took {min(readings):.1f}s > {SLOW_TEST_CEILING_S}s "
                f"on {len(readings)} reading(s) "
                f"(vectorise it, or mark it `{SLOW_EXEMPT} <reason>` and ledger the exemption)"
            )

    # **The MARGIN is reported, not only the breach (tranche 110).** A pass/fail gate cannot answer
    # "how much headroom is left", which is exactly what §9's "its headroom is not bankable" needs
    # you to know: `test_status.py` read 11.7s on one Windows run and passed the next, and no green
    # run could have shown it was sitting on the line. So the slowest files print their time on every
    # run, pass or fail. It is a *report*, never a second threshold -- the gate is still the ceiling.
    for elapsed, f in sorted(timings, reverse=True)[:_SLOW_REPORT_N]:
        print(f"  {elapsed:5.1f}s  {elapsed / SLOW_TEST_CEILING_S:4.0%} of ceiling  {f}")
    return out



def discover_test_dirs(max_layer: int | None) -> list[str]:
    """The directories the `tests` gate runs — named surface, so a test can reach the discovery.

    **`max_layer=None` discovers EVERY test dir, not only `L*`.** The `L*` glob alone repeated
    `run_tests`'s own warning one level up: a non-layer directory ran under plain `pytest` but was
    invisible here, so its tests were never held to the floor. Tranche 26b hit exactly that — its
    `tests/tooling/` tests passed while the gate reported 902 against a floor of 911 — which is the
    "filter with no floor" defect in the discovery itself. "Discovery cannot be forgotten" has to
    include discovering the directories.

    Layer dirs come first so the lowest layer fails fast; everything else follows in name order.
    """
    if max_layer is not None:
        # **An absent tier is an error, not a silent pass** (F-12.8, re-audit #12). The filter above
        # used to drop a missing `tests/LN` quietly, so `--layer 2` ran L0 and L1, printed
        # "555 passed", and read as a successful layer-2 run — over a tier that cannot run at all,
        # since there is no `tests/L2`. That is this file's own "filter with no floor" shape: the
        # absence has to be remembered, and it was not. Refusing costs two lines and cannot be
        # mistaken for a green.
        if not (TESTS / f"L{max_layer}").is_dir():
            print(f"FAIL tests --layer {max_layer}: there is no tests/L{max_layer}, so this tier "
                  f"cannot be run and a pass over the tiers below it would read as one. The layers "
                  f"present are {sorted(d.name for d in TESTS.glob('L*') if d.is_dir())}")
            return []
        return [str(TESTS / f"L{n}") for n in range(max_layer + 1) if (TESTS / f"L{n}").is_dir()]
    layered = sorted(
        (d for d in TESTS.glob("L*") if d.is_dir()),
        key=lambda d: int(str(d).rsplit("L", 1)[1]),
    )
    other = sorted(
        d
        for d in TESTS.iterdir()
        if d.is_dir() and d not in layered and d.name != "__pycache__"
    )
    return [str(d) for d in (*layered, *other)]


def run_tests(max_layer: int | None, fast: bool = False) -> int:
    """Run tests at layer <= max_layer. Directory-per-layer: tests/L0..LN.

    `max_layer=None` runs EVERY layer dir present, and is what CI uses. A hardcoded
    ceiling is a filter with no floor (CLAUDE.md 6, second clause): `--layer 0` silently
    gated 177 of 366 tests for six slices while every report read "gates green", because
    the number has to be remembered and never was. Discovery cannot be forgotten.
    `--layer N` is kept for the per-tier local run CLAUDE.md 7b describes.
    """
    dirs = discover_test_dirs(max_layer)
    if not dirs and max_layer is None and TESTS.is_dir():
        # No `L*` tiers yet — a flat `tests/` is the scaffold's shape, and the layer tiers appear
        # as the layers do. Falling back here rather than failing keeps the gate meaningful on an
        # empty tree instead of making it something that must be remembered later.
        dirs = [str(TESTS)]
    if not dirs:
        print(f"no test dirs at layer <= {max_layer}")
        return 1
    # The split: the pure L0-L5 math tests run in parallel, everything else runs serial. §3's
    # statelessness is what makes the first half safe (pure `price()`, frozen inputs, per-test MC
    # seeds, no ambient clock) — so a green parallel suite is a standing test of that claim, and a
    # parallel-only failure is a hidden-state defect to fix rather than to serialise around.
    #
    # `tests/tooling/` is the one real race and stays serial: those tests read and write the repo
    # tree and run git (the locators gate plants a seeded leak at a tracked path; the mutation
    # sweep rewrites `src/` files in place; the status generator writes `docs/`). Two workers doing
    # that at once would interfere, and the interference would look like a flake.
    #
    # `slow` is untouched by construction — it is a separate gate, and §9 forbids timing it under
    # contention (T19's 400x artefact). Parallelism lives here and nowhere else.
    #
    # **`--dist loadfile`, not the default `--dist load`, and the reason is measured.** `load`
    # distributes test-by-test, so one module's tests land on different workers and each worker
    # re-pays that module's fixtures; `test_timer_option.py` carries a ~20s first-passage simulation
    # fixture, so spreading its 28 tests duplicates it enough to lose the race. On ten cores:
    # serial 223.1s, `load` 194.8s (1.15x), `loadfile` 169.5s (1.32x).
    #
    # And the ceiling is low for a reason worth stating rather than discovering again: that one file
    # is **162s of the 223s serial critical path (70%)**, and under `loadfile` it owns a worker for
    # its whole duration — so 169.5s is within 5% of this suite's theoretical floor and no worker
    # count goes below it. The remaining cost is that file's oracle (a ledgered `slow-test-exempt`
    # first-passage simulation), and §9 forbids trading an oracle for the clock, so it stays.
    # `fast` is the PULL-REQUEST run and it is a **filter**, which is the shape CLAUDE.md 6 warns
    # about — "a filter with no floor". So three things hold it honest: the skip is ONE named file
    # (not a list), the floor assertion is **refused** rather than quietly computed over a partial
    # collection, and the refusal is PRINTED so a fast run can never be mistaken for a full one.
    # `main` is the authority: it runs every file on both OSes and asserts the floor. Ruled by
    # Bernardo 2026-12-04 — he was spending more time waiting on CI than developing, and the `tests`
    # job swings 318-540s on ubuntu alone, so no amount of topology holds a 5-minute line.
    ignores = [f"--ignore={path}" for path in HEAVY_TESTS] if fast else []
    layered = [d for d in dirs if pathlib.Path(d).name.startswith("L")]
    serial = [d for d in dirs if d not in layered]
    if layered and importlib.util.find_spec("xdist") is None:
        print("FAIL tests: pytest-xdist is not installed — `pip install pytest-xdist`. The gate "
              "runs the layer suites in parallel and will not silently fall back to serial, "
              "because a local serial run would then not be the thing CI measures")
        return 1
    for batch, parallel in ((layered, True), (serial, False)):
        if not batch:
            continue
        rc = subprocess.call(
            [sys.executable, "-m", "pytest", *batch, *ignores,
             *(["-n", "auto", "--dist", "loadfile"] if parallel else [])]
        )
        if rc != 0:
            return rc
    # Floor rule, first face: floor-on-population. Green over a truncated collection is
    # not green (CLAUDE.md 6; ruling: docs/handoffs/rulings_floor_rule.md). Only the
    # un-truncated run is held to the floor; an explicit --layer N is a local tier run.
    if fast:
        print(f"FAST run: skipped {', '.join(HEAVY_TESTS)} and did NOT assert the floor — a partial "
              f"collection cannot be held to it. `main` runs every file on both OSes and asserts "
              f"floor {TEST_FLOOR}; this run is a PR signal, not the contract.")
        return 0
    if max_layer is None:
        n = _collected(dirs)
        print(f"collected {n} tests (floor {TEST_FLOOR})")
        if n < TEST_FLOOR:
            print(f"FAIL collected {n} < TEST_FLOOR {TEST_FLOOR} — truncated or shrunken suite")
            return 1
    return 0


def _collected(dirs: list[str]) -> int:
    """How many tests pytest actually collected, for the floor assertion."""
    out = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", *dirs],
                         capture_output=True, text=True).stdout
    m = re.search(r"(\d+) tests? collected", out)
    return int(m.group(1)) if m else 0


_FIELD_LIMIT = 5


def _is_dataclass_decorator(dec: ast.expr) -> bool:
    if isinstance(dec, ast.Name):
        return dec.id == "dataclass"
    return isinstance(dec, ast.Call) and isinstance(dec.func, ast.Name) and dec.func.id == "dataclass"


def _is_classvar(ann: ast.expr | None) -> bool:
    """A `ClassVar[...]` / `ClassVar` annotation is a class constant, not a dataclass field
    (dataclass excludes it from `__init__`), so it does not count toward the field limit."""
    node = ann.value if isinstance(ann, ast.Subscript) else ann  # unwrap ClassVar[...]
    if isinstance(node, ast.Attribute):
        return node.attr == "ClassVar"
    return isinstance(node, ast.Name) and node.id == "ClassVar"


def fields() -> list[str]:
    """A value dataclass has <= 5 fields — the dataclass analogue of PLR0913 (CLAUDE.md 3b):
    a product with 8 loose primitives is the same un-bundled smell PLR0913 can't see. Bundle
    primitives into ratified value objects (`Money`, `Accrual`, `ScheduleTerms`, …). A
    legitimately-wide aggregate / output-record / config type is allowed with an explicit
    `# fields-exempt: <reason>` marker in the class body."""
    errs: list[str] = []
    for mod in _src_modules():
        lines = _read(mod).splitlines()
        for node in ast.walk(ast.parse("\n".join(lines))):
            if not isinstance(node, ast.ClassDef):
                continue
            if not any(_is_dataclass_decorator(d) for d in node.decorator_list):
                continue
            n = sum(
                1
                for b in node.body
                if isinstance(b, ast.AnnAssign)
                and isinstance(b.target, ast.Name)
                and not _is_classvar(b.annotation)
            )
            span = "\n".join(lines[node.lineno - 1 : node.end_lineno or node.lineno])
            if n > _FIELD_LIMIT and "# fields-exempt:" not in span:
                errs.append(
                    f"{mod.relative_to(ROOT)}:{node.name} has {n} fields (>{_FIELD_LIMIT}) — "
                    "bundle into a value object or add '# fields-exempt: <reason>'"
                )
    return errs


def debt() -> list[str]:
    """suppressions - OPEN.md ng-ledger entries must be 0 (CLAUDE.md 5)."""
    suppressions = 0
    for p in list(_src_modules()) + sorted(TESTS.rglob("*.py")):
        for i, line in enumerate(_read(p).splitlines(), 1):
            if _SUPPRESSIONS.search(line):
                suppressions += 1
    ledger = 0
    if OPEN.exists():
        ledger = len(re.findall(r"^- \[NG-", _read(OPEN), flags=re.MULTILINE))
    if suppressions != ledger:
        return [f"suppressions ({suppressions}) != OPEN.md NG-ledger entries ({ledger})"]
    return []


#: The provenance header every landed module carries. `quarry:` became `stock:` on the
#: reset — same role (where the CONTENT came from) against the new reference tree.
_PROV_KEYS = ("stock:", "source:", "oracle:", "slice:")

#: Where mined content comes from. GITIGNORED, so it is present for local runs and absent
#: in CI — which the resolve-check below must handle WITHOUT quietly passing.
STOCK = ROOT / "_stock"


# The committed test floor (the floor rule, CLAUDE.md 6 second clause; ruling:
# docs/handoffs/rulings_floor_rule.md). CI is RED below it. A slice that adds a test
# tier raises this in the same commit. First value = the restart's measured 366.
#: The one file the PR run skips, named rather than discovered — see `run_tests(fast=True)`.
#: ONE entry, deliberately, and tied to an existing ledger entry (OI-9's `slow-test-exempt`: "the
#: first-passage simulation is irreducibly the cost here"). A *list* of skips would be the exemption
#: list §9 refuses, because a list nobody can fail grows until the fast run means nothing. It earns
#: its place by measurement, not by being slow-ish: `tests/L4` runs in **11.9s** without it and
#: **161.8s** with it, so this single file is 93% of that layer and ~70% of the whole `tests` job,
#: while the other 1,708 tests in the layer cost twelve seconds between them.
HEAVY_TESTS = ("tests/L4/test_timer_option.py",)

TEST_FLOOR = 3867

#: The commands `verify.py` actually implements, so §9 and `ci.yml` cannot agree on a typo.
_KNOWN_GATES = frozenset({"acyclic", "layers", "fields", "debt", "provenance",
                          "references", "version", "slow", "tests", "gates",
                          "conventions", "audit_log", "locators"})

#: A `stock:` value naming no path — a module built fresh, with no stock ancestor. The
#: common case under the new model, so it must be expressible rather than fudged.
_NO_STOCK = {"—", "none", "(none", "(none)", "-"}


#: Layers whose modules must declare an external-cross-check disposition (CLAUDE.md 8). Value
#: types, dispatch and pure-data products are out of scope — a `crosscheck:` line there would be
#: ceremony, which is why the gate is scoped rather than global.
_CROSSCHECK_LAYERS = ("market", "models", "engine")

#: `crosscheck: none — <reason>`. The reason is REQUIRED: the exemption has to be a conscious call
#: with its rationale on the page, the same shape as the `fields`/`slow` gates' exemptions. A bare
#: `none` with no reason is the silent gap this gate exists to prevent.
_CROSSCHECK_NONE = re.compile(r"crosscheck:\s*none\s*[—–-]\s*\S")
_CROSSCHECK_ANY = re.compile(r"crosscheck:\s*(\S+)")


def _crosscheck_presence() -> list[str]:
    """FAIL a `market/`, `models/` or `engine/` module with no `crosscheck:` disposition.

    **Presence, not form — and that distinction was ruled the hard way.** The clause was first
    gated on the *spelling* of the marker, which cannot catch an OMISSION: tranche 7 added
    `market/fixing_series.py`, a module whose lag-and-interpolation resolution QuantLib implements
    directly (`CPI::laggedFixing`), with no marker at all — in the same hour the form-only ruling
    was made, and nothing anywhere noticed. A presence check over these three layers would have
    caught it in one command.

    Before that, the clause read as having ZERO instances because it was grepped as
    `# crosscheck:` — a comment — while the tree writes `crosscheck:` in the provenance header. It
    had in fact reached six of six sites unprompted. So the discipline was working, the spelling
    was wrong, and the gate was missing; this is the gate.
    """
    errs: list[str] = []
    for mod in _src_modules():
        rel = mod.relative_to(SRC)
        if rel.parts[0] not in _CROSSCHECK_LAYERS:
            continue
        text = _read(mod)
        if _CROSSCHECK_NONE.search(text):
            continue
        found = _CROSSCHECK_ANY.search(text)
        if found is None:
            errs.append(
                f"{mod.relative_to(ROOT)}: no `crosscheck:` disposition — name a known-library "
                "target, or `crosscheck: none — <reason>`"
            )
        elif found.group(1).rstrip(":").lower() == "none":
            errs.append(
                f"{mod.relative_to(ROOT)}: `crosscheck: none` carries no reason — the exemption "
                "must say why (`none — a keyed container, no numerics`)"
            )
    return errs



# ── the references gate (tranche 26b) ──────────────────────────────────────────────────────────
#: `### `KEY` — `status`` — the register's header line, the one mechanically parseable part of it.
_REFERENCE_HEADER = re.compile(r"^###\s+`([^`]+)`\s+\u2014\s+`([^`]+)`", re.M)
#: The `source:` field, bounded by the next provenance key so a multi-line citation is captured whole.
_SOURCE_FIELD = re.compile(r"^\s*source:\s*(.*?)(?=^\s*(?:oracle|crosscheck|slice):)", re.M | re.S)
#: A register key: uppercase segments joined by hyphens, every segment at least two characters.
#: The two-character floor is what keeps prose out — `OTM-`, `FX-` and `OI-3` do not match, and an
#: over-greedy pattern would invent keys and make the gate fail on its own false positives.
_REFERENCE_KEY = re.compile(r"\b[A-Z][A-Z0-9]+(?:-[A-Z0-9]{2,})+\b")
#: §7: a `source:` may cite only a held key. `referenced-by` is a work known through another source
#: — citing it is reference by inference, which the charter forbids.
_CITABLE_STATUSES = ("in-hand", "worked-from")


def reference_statuses(text: str) -> dict[str, str]:
    """`{key: status}` from `docs/references.md`'s headers.

    Headers only, never the prose body — a gate that parsed narrative could not be falsified, and
    the body is the author's to keep consistent. The header is what the gate guarantees matches
    reality.
    """
    return {key: status for key, status in _REFERENCE_HEADER.findall(text)}


#: A body's own status declaration - `**Status `worked-from`**` - which is a *structured* element and
#: not narrative, which is what makes checking it falsifiable. Measured before building (the locators
#: precedent): 13 of 19 entries carry one, 6 carry none **by structure rather than by exception**, and
#: no case is ambiguous - so the rule "where a declaration exists it must agree with the header" needs
#: no exemption list, unlike the τ=1 guard rightly declined at T37 (§9's can't-fail shape).
_REFERENCE_BODY_STATUS = re.compile(r"\*\*Status `([a-z\-]+)`\*\*")


def body_reference_statuses(text: str) -> dict[str, str]:
    """`{key: status}` from each entry's **body** declaration, where it has one.

    **The original gate's fence was "headers only, never the prose body", and that reasoning was
    right about narrative and wrong about this.** A gate that parsed prose could not be falsified -
    still true - but ``**Status `X`**`` is a declaration, not prose, and leaving it unchecked let the
    shape drift five times: `JAECKEL-2002` (§7's precedent, caught only because 18 citers forced the
    header), `CLARK-2011-FX` and `GATHERAL-2006` and `LICHTERS-2015` (bodies stale behind a flipped
    header), and `WYSTUP-2006-FX` (a body falsely claiming `worked-from` and "built and oracled
    against", for a source nothing has ever been built against). §5 and §7 make a citation status
    load-bearing, so a body contradicting its header is a provenance defect, not a formatting one.

    Only the **first** declaration in an entry is read: a later `Worked from at TNN:` history line is
    a different thing and is deliberately out of scope.
    """
    statuses: dict[str, str] = {}
    for block in text.split("\n### `")[1:]:
        header = re.match(r"([A-Z0-9\-]+)` \u2014 `([a-z\-]+)`", block)
        if header is None:
            continue
        declared = _REFERENCE_BODY_STATUS.search(block)
        if declared is not None:
            statuses[header.group(1)] = declared.group(1)
    return statuses


def check_body_statuses(header: dict[str, str], body: dict[str, str]) -> list[str]:
    """Every body declaration must agree with its header. Absence is not a violation.

    The header is the side reality corrects - citations force it (`check_reference_statuses`) - so a
    disagreement is reported as the body being wrong, which it was in all five real instances.
    """
    return [
        f"docs/references.md: `{key}`'s body says `{declared}` but its header says "
        f"`{header.get(key)}` - a citation status is load-bearing (\u00a75, \u00a77), so the body "
        "cannot contradict the header the citations force"
        for key, declared in sorted(body.items())
        if header.get(key) != declared
    ]


def cited_reference_keys() -> dict[str, list[str]]:
    """`{key: [citing module, ...]}` from every `src/` module's `source:` field.

    Reuses `provenance`'s walk of the same headers: the citation set is already there, it was simply
    never compared with the register.
    """
    citations: dict[str, list[str]] = {}
    for mod in _src_modules():
        field = _SOURCE_FIELD.search(_read(mod))
        if field is None:
            continue
        for key in sorted(set(_REFERENCE_KEY.findall(field.group(1)))):
            citations.setdefault(key, []).append(str(mod.relative_to(ROOT)))
    return citations


def check_reference_statuses(
    statuses: dict[str, str], citations: dict[str, list[str]]
) -> list[str]:
    """The gate's pure core: the register's statuses against what `src/` actually cites.

    Pure and injectable so the oracle can **seed each drift shape** without touching the tree — the
    same reason §4 wants a buried procedure step extracted into named surface. A gate whose only
    entry point reads the real repo can be asserted to pass today and never shown to fail.
    """
    errs: list[str] = []
    for key, citers in sorted(citations.items()):
        status = statuses.get(key)
        where = f"{len(citers)} module(s), e.g. {citers[0]}"
        if status is None:
            errs.append(f"{key}: cited by {where} but absent from docs/references.md")
        elif status not in _CITABLE_STATUSES:
            errs.append(
                f"{key}: cited by {where} but status is `{status}` — CLAUDE.md 7 allows a "
                f"`source:` to cite only `in-hand`/`worked-from` (no reference by inference)"
            )
        elif status != "worked-from":
            errs.append(
                f"{key}: cited by {where} but still `in-hand` — a cited key is `worked-from` "
                f"(the register's own vocabulary: held and built/oracled against)"
            )
    for key, status in sorted(statuses.items()):
        if status == "worked-from" and not citations.get(key):
            errs.append(
                f"{key}: `worked-from` but no src/ module cites it — the status claims something "
                f"was built against it"
            )
    return errs


def references() -> list[str]:
    """`docs/references.md`'s statuses cannot silently diverge from what `src/` cites.

    **Built at tranche 26b, and CLAUDE.md 7 named the condition: the gate was "proposed, not built,
    until the first drift makes it earn its place."** Five drifts earned it, none found by a person
    reading carefully: two sources still `in-hand` after T25 built against them, `JAECKEL-2002`
    self-contradictory with 18 citers, `MCINERNEY-ZASTAWNIAK` `in-hand` with 10 citers and a body
    promising `worked-from` once T10 landed (it had, sixteen tranches earlier), and `ACKLAM-2000`
    `in-hand` while its coefficients sit transcribed in `distributions.py`.

    It is deliberately narrow (the spec's fence): status and citation CONSISTENCY only. It does not
    check that a held PDF exists on disk — they are gitignored and absent in CI, so that check could
    not fail there, which is this project's named defect class — nor fact-check prose, nor verify a
    formula against its source. That last is 4's per-tranche job, and no gate can do it.
    """
    register = ROOT / "docs" / "references.md"
    if not register.is_file():
        return [f"{register.relative_to(ROOT)} is missing"]
    text = _read(register)
    statuses = reference_statuses(text)
    if not statuses:
        return ["docs/references.md: no `### `KEY` \u2014 `status`` headers parsed"]
    return check_reference_statuses(statuses, cited_reference_keys()) + check_body_statuses(
        statuses, body_reference_statuses(text)
    )

def provenance() -> list[str]:
    """Every landed module carries the 4-line provenance header, AND every `stock:` path RESOLVES.

    The floor rule's second face — resolve-don't-just-exist. Asserting the four lines are
    *present* is a proxy that passes while paths dangle: in the migration tree 17 of 45 did, two
    of them wrong since the day they were written. A presence check must dereference what it
    names, or it is not a gate.

    **`_stock/` is gitignored, so it is absent in CI**, and a resolve-check that silently skipped
    there would be a gate that cannot fail — this project's named defect class. So the skip is
    REPORTED, not silent: locally the paths are dereferenced, and in CI the gate says out loud
    that it checked headers only. `source:` and `oracle:` — the book or paper, and what proves the
    number — are verified in both, and under the new model they are the ones that matter: content
    is mined by hand, but the *oracle* is the contract.
    """
    errs: list[str] = []
    checked = 0
    have_stock = STOCK.is_dir()
    for mod in _src_modules():
        text = _read(mod)
        missing = [k for k in _PROV_KEYS if k not in text]
        if missing:
            errs.append(f"{mod.relative_to(ROOT)}: missing provenance {missing}")
        for key in ("source:", "oracle:"):
            if re.search(rf"{key}\s*(\S+)", text) is None:
                errs.append(f"{mod.relative_to(ROOT)}: {key} is empty")
        if not have_stock:
            continue
        for m in re.finditer(r"stock:\s*(\S+)", text):
            raw = m.group(1).rstrip(";,.")
            if raw in _NO_STOCK or not raw.startswith("_stock/"):
                continue
            checked += 1
            # a header may name a directory ("drew on several modules in curves/"), which is
            # legitimate provenance — it must still dereference to something real.
            if not (ROOT / raw).exists():
                errs.append(f"{mod.relative_to(ROOT)}: stock path does not resolve: {raw}")
    errs += _crosscheck_presence()
    if not have_stock:
        print("    note: _stock/ absent (gitignored) — headers checked, stock paths NOT resolved")
        return errs
    landed = len(_src_modules())
    if landed == 0:
        # An empty library is the scaffold's honest state, not a violation. Say so out loud:
        # a gate reporting "ok" over zero modules would read as evidence of something.
        print("    note: no landed modules yet — nothing to check")
    elif checked == 0:
        # Floor-on-population: with modules present, SOME stock path must have been dereferenced,
        # or this gate examined nothing and its green means nothing. All-fresh-built modules
        # (every header `stock: —`) are legitimate — they are counted, so the floor sees them.
        fresh = sum(1 for m in _src_modules() if re.search(r"stock:\s*(—|none|-)", _read(m)))
        if fresh < landed:
            errs.append(
                f"{landed} modules, {fresh} declare no stock ancestor, yet NO stock path "
                "resolved — the check examined an empty population"
            )
    return errs


# The quarry must stay IMPORTABLE. Floor rule (CLAUDE.md §6) applied to the quarry gate:
# a committed floor on the importable-module count, RED on any drop. Rulings:
# docs/handoffs/rulings_quarry_park_model.md §3 — which also replaced an earlier proposal to assert
# `import pricebook` succeeds: that is a PROXY and it passed while 265 of 583 modules were broken
# (the top package's __init__ does not eagerly import its sub-packages).
def version() -> list[str]:
    """__version__ must match the top CHANGELOG.md entry."""
    m = re.search(r'__version__\s*=\s*"([^"]+)"', _read(SRC / "__init__.py"))
    ver = m.group(1) if m else None
    m = re.search(r"^## \[([0-9]+\.[0-9]+\.[0-9]+)\]", _read(CHANGELOG), flags=re.MULTILINE)
    top = m.group(1) if m else None
    if ver != top:
        return [f"__version__ ({ver}) != top CHANGELOG entry ({top})"]
    return []


# Finance vocabulary that must never appear in L0 (`foundation/` is finance-free). A
# safety net for the semantic-layer rule (CLAUDE.md 1): `acyclic` proves dependency
# DIRECTION but cannot see a module sitting on the WRONG layer. The `foundation/black.py`
# drift (Black-76 at L0) is exactly the case this catches. Curated to be near-zero
# false-positive in legitimate conventions/time/money code; the full semantic audit is
# the human 5th review input at each checkpoint.
_L0_FORBIDDEN = re.compile(
    r"\bstrike\b|\bpayoff\b|\bmoneyness\b|volatilit|implied_vol|black_scholes|"
    r"black_76|garman|kohlhagen|\bswaption\b|\bbarrier\b|discount_factor",
    re.IGNORECASE,
)


def layers() -> list[str]:
    """Semantic layer conformance: L0 (`foundation/`) is finance-free — no pricing or
    option vocabulary (strikes, vols, payoffs, discounting). `acyclic` enforces the
    dependency law; this enforces the layer *definition* (CLAUDE.md 1, the black.py
    precedent). Extend per-layer as later layers grow their own definitions."""
    errs: list[str] = []
    for mod in _src_modules():
        if mod.relative_to(SRC).parts[0] != "foundation":
            continue
        for i, line in enumerate(_read(mod).splitlines(), 1):
            m = _L0_FORBIDDEN.search(line)
            if m:
                errs.append(
                    f"{mod.relative_to(ROOT)}:{i}: L0 finance-free violation — "
                    f"'{m.group()}' (finance belongs at L2+/L3; see CLAUDE.md 1)"
                )
    return errs


def _report(name: str, errs: list[str]) -> bool:
    if errs:
        print(f"FAIL {name}:")
        for e in errs:
            print(f"  - {e}")
        return False
    print(f"ok   {name}")
    return True



#: The archived table's header — everything below it describes the predecessor tree, whose ids are
#: deliberately kept stable (the register says so) and are legitimately cited from the prose.
_ARCHIVED_HEADER = "| # | Convention (archived tree) |"


def _register_text() -> str:
    return (ROOT / "docs" / "conventions_register.md").read_text()


def live_convention_ids(text: str) -> list[int]:
    """The `C<n>` ids of the LIVE table's rows, in file order.

    The floor is read out of the table rather than pinned: the live rows begin at **C7**, not at
    the C10 the register's "new live rows continue at C10" note might suggest — that note is about
    where *new* rows go, and C7-C9 are live too. Hard-coding 10 would have made the gate wrong
    about the first three rows it is supposed to protect.
    """
    head, _, _ = text.partition(_ARCHIVED_HEADER)
    return [int(m) for m in re.findall(r"^\| C(\d+) \|", head, re.M)]


def archived_convention_ids(text: str) -> list[int]:
    _, _, tail = text.partition(_ARCHIVED_HEADER)
    return [int(m) for m in re.findall(r"^\| C(\d+) \|", tail, re.M)]


def referenced_convention_ids(text: str) -> set[int]:
    """Every `C<n>` the register mentions anywhere, row headers included.

    A first draft stripped the row headers first, so this meant "what the prose cites". That
    stripping was **dead code**: `known` is built from those same headers, so a row's own id
    resolves to itself by construction and could never be reported as dangling. Including them is
    simpler and marginally stronger — a malformed header like `| C99X |` does not parse as a row
    but is still *mentioned*, so it surfaces as an unresolved reference instead of vanishing.
    Found by mutating the stripping away and watching nothing fail (§6, the T15 delete-it rule).
    """
    return {int(m) for m in re.findall(r"\bC(\d+)\b", text)}


def conventions() -> list[str]:
    """`docs/conventions_register.md` must stay mechanically sound: unique ids, resolving
    citations, no gap in the live run.

    Earned by tranche 41b, which found **two `C11` rows** — the tranche-39 protection-leg row took
    an id the `model.market` row already held, and **two review passes read past it, including the
    one that ratified "C11" by name.** The register is cited from `src/` docstrings, `OPEN.md`, the
    CHANGELOG and CLAUDE.md, and nothing checked it, so a duplicate id or a citation to a row that
    does not exist was invisible to every gate — the tranche-26b references-drift shape.

    Deliberately **does not** check whether a row's claim is true (that a `guarded` row really is
    guarded): that needs judgement, judgement needs an exemption list, and a gate with an exemption
    list cannot fail — the τ=1 guard's lesson (§9).
    """
    text = _register_text()
    live, archived = live_convention_ids(text), archived_convention_ids(text)
    problems: list[str] = []

    if not live:
        return ["docs/conventions_register.md: no live convention rows found — the table's shape "
                "changed, and reading it as empty would make every citation dangle silently"]

    for group, name in ((live, "live"), (archived, "archived")):
        for identifier in sorted({i for i in group if group.count(i) > 1}):
            problems.append(
                f"C{identifier} appears twice in the {name} register — ids are cited from src/, "
                f"OPEN.md and the CHANGELOG, so a duplicate silently redirects them")
    for identifier in sorted(set(live) & set(archived)):
        problems.append(
            f"C{identifier} is both a live and an archived row — the archived ids are kept stable "
            f"precisely so a live row may not reuse one")

    if live != sorted(live):
        problems.append(
            f"the live ids are not ascending: {live}. A register is read by number, so a row out "
            f"of sequence is a row a reader does not find")
    expected = list(range(live[0], live[0] + len(live)))
    if sorted(live) != expected:
        problems.append(
            f"the live ids have a gap: {sorted(live)} against a gap-free run {expected}. A hole "
            f"means a row was dropped, and nothing else would say so")

    known = set(live) | set(archived)
    for identifier in sorted(referenced_convention_ids(text) - known):
        problems.append(
            f"the register mentions C{identifier}, which is not a row in either table")
    return problems



def _standalone_invocations(workflow: str) -> set[str]:
    """The non-`verify.py` commands `ci.yml` actually runs — `ruff`, `pyright`, and such.

    **An invocation is not an installation**, and that is the whole point of this function. Both
    `ruff` and `pyright` also appear in the workflow's `pip install` line, so a check asking only
    "is the name in the file?" would pass with the `ruff check` step deleted — a gate satisfied by
    its own dependency list. Install steps are therefore skipped, and the suite's seeded-drift test
    removes the *invocation* while leaving the *install* in place, which is the case that separates
    a real check from a self-satisfying one.

    Tranche 42b, after `pyright` caught a type defect a local run missed and it emerged that
    nothing would notice if the step were dropped.
    """
    found: set[str] = set()
    for line in workflow.splitlines():
        stripped = line.strip()
        if not stripped.startswith("- run:"):
            continue
        command = stripped[len("- run:"):].strip()
        if command.startswith("pip install") or command.startswith("python verify.py"):
            continue
        # `npx -y pyright@1.1.411` and `ruff check src/pricebook` alike: take the words and keep
        # the bare tool names, so a pinned version or an `npx` prefix does not hide the gate.
        for word in re.split(r"[\s@=]+", command):
            if word and word.replace("-", "").replace("_", "").isalpha():
                found.add(word)
    return found


def gates() -> list[str]:
    """Charter §9's gate list and `ci.yml`'s invocations must name the same set.

    The clause this enforces was ratified at tranche 38, after `references` — built at 26b, named
    in §9, and celebrated in §7 — turned out never to have been wired into CI: it ran only when
    someone remembered `verify.py all` by hand, which is a lint, not a gate. A gate CI never calls
    cannot fail, so the charter's list and the workflow are checked against each other. Statically
    decidable, which is why this one is gateable where the τ=1 fixture guard was not (§9).
    """
    charter = (ROOT / "CLAUDE.md").read_text()
    workflow = (ROOT / ".github" / "workflows" / "ci.yml").read_text()

    match = re.search(r"- \*\*`verify\.py`\*\*:(.*?)\. CI runs", charter, re.S)
    if match is None:
        return ["CLAUDE.md §9 no longer opens its gate list with '- **`verify.py`**: …. CI runs'"]
    # `[a-z_]+`, not `[a-z]+`: `audit_log` (tranche 87) is the first gate name with an underscore,
    # and the two sides fail differently under the narrower pattern — the charter side captures
    # NOTHING from `` `audit_log` `` (the backticks force a full match) while this side captures the
    # truncated `audit`. The result is not a quiet pass but a loud complaint about a gate named
    # `audit` that does not exist: a real wiring error reported as a phantom one. Measured, not
    # assumed, while wiring the first such name.
    listed = set(re.findall(r"`([a-z_]+)`", match.group(1)))
    subcommands = set(re.findall(r"python verify\.py ([a-z_]+)", workflow)) - {"all"}
    standalone = _standalone_invocations(workflow)
    invoked = subcommands | standalone

    problems = []
    for name in sorted(listed - invoked):
        problems.append(f"CLAUDE.md §9 names `{name}` but ci.yml never invokes it — a gate CI "
                        "does not call cannot fail")
    # The reverse direction stays scoped to `verify.py` subcommands. Classifying an arbitrary
    # `ci.yml` step as gate-or-scaffolding (checkout, setup-python, pip install) needs judgement,
    # and a check needing an exemption list cannot fail — the τ=1 over-reach, declined at tranche
    # 42b. So a standalone gate must be *named to be enforced*, and naming it is the deliberate act.
    for name in sorted(subcommands - listed):
        problems.append(f"ci.yml invokes `{name}` but CLAUDE.md §9 does not name it — the charter "
                        "must state every gate that can reject a push")
    for name in sorted(listed & subcommands):
        if name not in _KNOWN_GATES:
            problems.append(f"`{name}` is named and invoked but verify.py has no such command")
    return problems


def audit_rows(text: str) -> list[tuple[int, str]]:
    """Every re-audit row as `(number, status)` — the status being the parenthesised bold phrase."""
    rows = []
    for match in re.finditer(r"^\| #(\d+) \(\*\*(.+?)\*\*", text, re.M):
        rows.append((int(match.group(1)), match.group(2).strip()))
    return rows


def audit_log() -> list[str]:
    """A re-audit row left OPEN after its remediation merged is register rot that no gate could see.

    A row is written when the audit **opens** and must be edited again when its remediation
    **merges** — two events, and the second has no artifact prompting it, so the row rots while every
    other gate stays green. It happened twice with one mechanism: #8 sat "open — remediation owed"
    for **thirteen tranches** after T73 closed it, and #9 likewise after T80. Both were found by
    reading, which is the thing §9 says not to rely on ("mechanical, not remembered").

    Two invariants, which between them catch both observed rots, and both statically decidable — the
    §7 references-gate precedent, where a discipline earns a gate once it has drifted:

    * **at most one row may be open.** Re-audits are sequential: #N+1's arc-close trigger comes after
      #N's remediation merges, so two simultaneously-open rows prove one is stale. This is the shape
      that bit when #9 opened while #8 was still marked open.
    * **an open row must be the newest.** Once a later audit has completed, an older open row is
      stale by construction. This is the shape that bit while #8 sat open behind a complete #9.

    Deliberately NOT derived from the findings docs' contents: "has this finding been closed?" is a
    semantic judgement, and a gate needing judgement needs an exemption list, which cannot fail
    (§9's own named defect, declined at T37 and T42b).
    """
    rows = audit_rows(_read(ROOT / "docs" / "audit_log.md"))
    if not rows:
        return ["docs/audit_log.md has no `| #N (**status**)` rows — the table's shape changed"]

    open_rows = [(n, status) for n, status in rows if "open" in status.lower()]
    problems = []
    if len(open_rows) > 1:
        named = ", ".join(f"#{n} ({status})" for n, status in sorted(open_rows))
        problems.append(
            f"docs/audit_log.md has {len(open_rows)} rows marked open ({named}) — re-audits are "
            "sequential, so at most one can be live and the others are stale"
        )
    newest = max(n for n, _ in rows)
    for number, status in open_rows:
        if number != newest:
            problems.append(
                f"docs/audit_log.md row #{number} is marked open ({status}) but #{newest} exists — "
                "an older open row behind a newer audit is stale by construction"
            )
    return problems


def _tracked_files() -> list[Path]:
    """Every file git tracks, so the gate's domain is exactly what gets published."""
    listing = subprocess.run(
        ["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, text=True, check=True
    )
    return [ROOT / name for name in listing.stdout.split("\0") if name]


#: Document extensions whose appearance in a DOCUMENTATION file is a filename rather than an
#: attribute access. Scoping by file type is what keeps `norm.pdf(` out of range by construction.
_DOCUMENT_SUFFIXES = ("pdf", "djvu", "epub", "mobi", "chm")
_DOC_FILE_SUFFIXES = (".md", ".bib", ".tex", ".txt")
#: The held-documents directory and the home-directory roots, each matched **as a path** — that is,
#: requiring a following path segment. The distinction is what lets this gate pass on a tree that
#: DOCUMENTS it: the charter's clause and this module both name these patterns in prose, and a gate
#: that flagged its own definition would need an exemption list for itself, which is the §9 defect it
#: exists to avoid. A naked prefix in prose is a description; a prefix with a segment after it is a
#: path, and only the second is a leak.
_HELD_DOCUMENTS_DIR = "NewDocuments"
_HOME_ROOTS = ("Users", "home")


def locators(paths: Iterable[Path] | None = None) -> list[str]:
    """§7: no filename or local path of a held document appears in a tracked file.

    A filename is a **provenance leak, not a citation** — it can reveal where a copy came from, what
    it was renamed to, and what else sits beside it, none of which the citation carries or needs. The
    register records *what* is held and its status, never where the file sits, and a held source is
    referred to by title and author only (ruled by Bernardo, 2026-12-02).

    Gated rather than left a habit because a habit is what let it drift: one shadow-library filename
    sat in `references.md` for 286 commits. Statically decidable, which is §9's own boundary for
    gating a discipline where the dynamic τ=1 degeneracy was rightly declined at T37.

    **The three rules, shaped by measurement rather than guesswork.** A naive scan for `.pdf` across
    all tracked files false-flags **13** `norm.pdf(` density-function calls in the test suite, and a
    gate needing an exemption list for those cannot fail — the §9 defect. So:

    * **(a)** a document extension inside a *documentation* file is a filename. Scoping by file type
      puts attribute access out of range **by construction**, with no exemption list.
    * **(b)** a quoted string containing `/` **and** a document extension, in *any* file — which
      catches a filename buried in a docstring without touching `norm.pdf(`.
    * **(c)** no home-directory path and no held-documents directory, in any tracked file.

    The accepted cost of (a)'s type-scope is stated rather than hidden: a **bare** document filename,
    with no path, inside a `.py` docstring would pass. That is the deliberate trade against an
    exemption list — and (b) catches the same filename the moment it carries a directory.

    `.gitignore`'s source patterns are exempt from (a) by their own nature: they are the mechanism
    that keeps the documents untracked, and naming an extension in an ignore rule reveals nothing.

    `paths` exists for the seeded-leak tests and defaults to **every tracked file**, which is the
    gate's real domain. Scanning the whole tree costs ~0.56s, and a suite that plants one leak per
    case paid it per case — which is incidental cost, not oracle power, and it pushed the file over
    the `slow` ceiling. The *domain* claim (the gate reads what git tracks, and an untracked file is
    invisible to it) is asserted by its own pair of whole-tree tests rather than ridden along on
    every pattern case. §9 asks for a lossless reduction before an exemption, and this is one: the
    same cases, the same assertions, the files each case does not concern left unread.
    """
    problems = []
    suffixes = "|".join(_DOCUMENT_SUFFIXES)
    # `(?!\()` is the whole of why `norm.pdf(` is not a filename: a document extension followed by an
    # open paren is a CALL, never a name. Principled rather than exempted — it holds for any such pair.
    # A filename has a STEM, so the character before the dot must not be whitespace: `book.pdf` and
    # `Title (Author).pdf` match, while a bare extension list (`.pdf .djvu .epub`) does not — the
    # latter *describes* extensions, which any document explaining this gate must contain. Found when
    # the gate rejected its own tranche spec, and the first attempt (requiring a word character) was
    # too strict: a real filename may end in `)` before the extension, which the seeded-leak test
    # caught immediately. Fixing the rule beats exempting the documents that discuss it.
    doc_pattern = re.compile(r"[\w)(,.'\u2019 -]*[\w)]\.(?:" + suffixes + r")\b(?!\()")
    quoted_path = re.compile(
        r"['\"`][^'\"`\n]*/[^'\"`\n]*\.(?:" + suffixes + r")\b"
    )
    # matched as PATHS: a following segment is required, so the prose that names them does not trip
    documents_dir = re.compile(re.escape(_HELD_DOCUMENTS_DIR) + r"/\S")
    home_path = re.compile(r"/(?:" + "|".join(_HOME_ROOTS) + r")/[\w.-]+")
    # A cheap pre-filter, and it is a **provable superset** rather than a heuristic: every one of the
    # four patterns above requires a document suffix, the held-documents directory name, or a
    # home-root segment, so a file whose text contains none of the three cannot match any of them and
    # the per-line loop can be skipped. It is the per-line loop that costs: ~800 tracked files × four
    # searches per line, and almost every file is clean. Added at T94 when the file's own test took
    # 11.9s against the `slow` gate's 10s ceiling **on CI** (3.4s locally — §9 says CI is the
    # measurement, which I had to be shown twice).
    cheap = re.compile(
        r"\.(?:" + suffixes + r")|" + re.escape(_HELD_DOCUMENTS_DIR)
        + r"|/(?:" + "|".join(_HOME_ROOTS) + r")/"
    )
    for path in _tracked_files() if paths is None else paths:
        if path.name == ".gitignore" or not path.is_file():
            continue
        try:
            text = path.read_text()
        except (UnicodeDecodeError, OSError):
            continue
        if cheap.search(text) is None:
            continue
        rel = path.relative_to(ROOT)
        for number, line in enumerate(text.splitlines(), 1):
            if path.suffix in _DOC_FILE_SUFFIXES:
                found = doc_pattern.search(line)
                if found is not None:
                    problems.append(
                        f"{rel}:{number} names a held document's filename "
                        f"({found.group(0).strip()!r}) — §7: title and author only"
                    )
            quoted = quoted_path.search(line)
            if quoted is not None:
                problems.append(
                    f"{rel}:{number} carries a document path in a string literal "
                    f"({quoted.group(0)!r}) — §7: the register records what is held, not where"
                )
            if documents_dir.search(line) is not None:
                problems.append(
                    f"{rel}:{number} names a path into the held-documents directory — §7: a path to "
                    "the sources reveals provenance the citation does not need"
                )
            home = home_path.search(line)
            if home is not None:
                problems.append(
                    f"{rel}:{number} carries a home-directory path ({home.group(0)!r}) — §7: a local "
                    "path is never part of the record"
                )
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("acyclic")
    t = sub.add_parser("tests")
    t.add_argument("--layer", type=int, default=None)  # omitted = every layer present
    # The PR signal: skip the one named heavy file and REFUSE the floor rather than assert it over a
    # partial collection. `main` runs without it and is the authority.
    t.add_argument("--fast", action="store_true")
    sub.add_parser("fields")
    sub.add_parser("layers")
    sub.add_parser("debt")
    sub.add_parser("provenance")
    sub.add_parser("references")
    sub.add_parser("slow")
    sub.add_parser("version")
    sub.add_parser("gates")
    sub.add_parser("conventions")
    sub.add_parser("audit_log")
    sub.add_parser("locators")
    sub.add_parser("all")
    args = ap.parse_args()

    if args.cmd == "tests":
        return run_tests(args.layer, fast=args.fast)
    checks = {
        "acyclic": acyclic, "fields": fields, "layers": layers, "debt": debt,
        "provenance": provenance, "references": references, "version": version,
        "slow": slow_tests, "gates": gates, "conventions": conventions,
        "audit_log": audit_log,
        "locators": locators,
    }
    if args.cmd == "all":
        # `slow` re-runs every file separately, so it is NOT in `all` — CI calls it once,
        # explicitly, rather than making every local `all` pay for it.
        quick = {n: f for n, f in checks.items() if n != "slow"}
        return 0 if all(_report(n, f()) for n, f in quick.items()) else 1
    return 0 if _report(args.cmd, checks[args.cmd]()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
