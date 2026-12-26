"""The live status instrument (T81) — generates `docs/STATUS.md`'s mechanical rows from the tree.

**Why this is a tool and not a page.** A hand-drafted `STATUS.md` was written at re-audit #9 and went
stale **within hours** — it said "T78 in review" after T78 had merged — and every mechanical row in it
duplicated `CHANGELOG.md`, `references.md`, the arc plans or `to_go_deeper.md`. §7 draws the line
between a *guarded* convention and *folklore* by whether a test compares the thing; a status page is
subject to the same rule, so the counts are derived here and a drift test compares the committed page
against a fresh generation. A stale page fails CI, which is the only reason it can be trusted.

**The split.** Everything between the `<!-- curated -->` markers is **judgement** — asset-class
readiness, the bibliography, the 1.0 scorecard — and is preserved verbatim; the tool regenerates the
rows around it. Refreshing the curated half is a re-audit job (§9's (4) pass).

**Structure and status only, never content.** `_stock/` is gitignored because the sources are
copyrighted. This page is tracked and may later render publicly, so it carries counts and module
names and no formula, source line or transcription — asserted by its own test, not merely intended.

Run `python tests/tooling/status.py --write` to regenerate — and run it **after** bumping
`TEST_FLOOR`, not before: the page reads the floor from `verify.py`, so regenerating first bakes in
the old count. The drift gate catches the mistake rather than letting it ship (it did, at T94), but
the order saves a round trip.
"""

from __future__ import annotations

import json

import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

CURATED_START = "<!-- curated:start -->"
CURATED_END = "<!-- curated:end -->"
GENERATED_START = "<!-- generated:start -->"
GENERATED_END = "<!-- generated:end -->"

#: Engine module stem → asset class. **An explicit map, not a guess** — a classifier that inferred
#: the class from a name would quietly misfile, and a misfiled engine is a wrong row that looks
#: right. Anything absent is reported in `unclassified` rather than dropped, which is the
#: applied-count discipline (§9) in a counting tool: a tree that cannot be fully classified must
#: *say so*, because the alternative is a smaller, cleaner, wrong page.
ASSET_CLASSES: dict[str, str] = {
    "capfloor": "rates", "cap_strip": "rates", "nominal_cap": "rates", "hw_swaption": "rates",
    "hw_bermudan": "rates", "bermudan_swaption_mc": "rates", "swaption_mc": "rates",
    "interest_rate_swap": "rates", "smile_caplet": "rates", "cev_caplet": "rates",
    "hw_cap_calibration": "rates", "cash": "rates",
    "credit_default_swap": "credit", "forward_cds": "credit", "first_to_default_basket": "credit",
    "synthetic_cdo_tranche": "credit", "base_correlation": "credit", "loss_recursion": "credit",
    "defaultable_equity": "credit", "defaultable_equity_mc": "credit",
    "variance_replication": "volatility", "volatility_swap": "volatility",
    "realized_variance_option": "volatility", "vix": "volatility",
    "three_halves": "volatility", "time_changed_levy": "volatility", "timer_option": "volatility",
    "equity_vanilla": "equity", "heston_fourier": "equity", "heston_mc": "equity",
    "fx_vanilla": "fx",
    "bates_fourier": "equity", "local_vol_mc": "equity", "equity_rate_hybrid": "equity",
    "hybrid_mc": "equity",
    "inflation": "inflation", "yoy": "inflation", "jy_calibration": "inflation",
    "jy_full_calibration": "inflation", "mmii_calibration": "inflation",
    "commodity_vanilla": "commodity", "commodity_asian": "commodity",
    "commodity_spread": "commodity", "schwartz": "commodity",
    "fourier_inversion": "shared", "mc_path_engine": "shared", "registry": "shared",
    # Representation is cross-asset BY DESIGN, so it is not an asset class and must not be reported
    # as "unclassified" either -- the first draft did exactly that for T82's `trade`, which read as
    # an anomaly when it is the structural track's whole point. It gets its own roster below.
    "trade": "representation",
}

#: The R1 representation roster, in build order — the scoreboard column the structural track fills.
#: **Detected by presence, not curated** (the 0440 ruling: if it can be detected, it must be), so it
#: self-corrects as R1.2–R1.5 land rather than needing a hand edit per tranche.
REPRESENTATION_ROSTER: tuple[tuple[str, str], ...] = (
    ("Trade", "a holding: product + units + direction (R1.1)"),
    ("Position", "the trades held, across any number of products (R1.2)"),
    ("PricingRequest", "what to value, as of when, against which market (R1.3)"),
    ("MtMReport", "a book's mark, broken down by trade (R1.4)"),
)

#: The R2 greeks roster — the structural track's SECOND column, filled the same way as R1's: by
#: presence, so it self-corrects as R2.2-R2.5 land. Distinct from the mechanical greeks *count* in
#: the asset-class table, which counts `sensitivities.py`'s per-function MC greeks; this roster is
#: about the library's greek *capabilities*, which is what a reader of the scoreboard wants to know.
#:
#: **The unbuilt rows name FORECAST anchors, one per remaining tranche, and the build corrects them.**
#: A roster listing only what exists would read "3 of 3 built" and so "R2 done" while four tranches
#: remain, which is the opposite of a scoreboard's job. R1's roster was set the same way at T81 and
#: T86 renamed one row (`MarkToMarket` → `MtMReport`) when the build chose differently: the practice
#: is to follow the build and correct the row, not to rename the code to match a forecast.
#: The scenario / P&L column (R3), detected by presence exactly as R1 and R2 are — so it fills
#: itself as the arc proceeds and cannot be a hand-curated claim about what exists.
SCENARIO_ROSTER: tuple[tuple[str, str], ...] = (
    ("Scenario", "a composable FINITE market shock, not an infinitesimal one (R3.1)"),
    ("scenario_value", "the book repriced under a shocked market — an exact identity (R3.1)"),
    ("scenario_pnl", "the stress P&L: shocked minus base, the total R3.2 must attribute (R3.1)"),
    ("attribute", "the explain: the greeks' terms plus a residual, anchored by its RATE (R3.2)"),
    ("Axis", "a factor, its finite shock, and the step to differentiate it with (R3.2)"),
    ("scenario_report", "a mixed book under a named stress set — R3's capstone (R3.3)"),
)

#: The R4 lifecycle / XVA roster — the structural track's FOURTH column (ruled by Cowork 0605).
#: R4 is a whole new 1.0 dimension — risk a position *over its life* — and R1-R3 each have a roster,
#: so leaving `netting` in the unclassified-risk list was the right interim and the wrong resting
#: place. Detected by presence like every other roster, so it self-corrects as R4.5 lands.
#:
#: **One row's key is PRIVATE, and that is a finding rather than a convenience.** R4.1 added
#: `LifecycleBook`/`advance`/`total_mark` and R4.3 added `exercise`, but R4.2 — the remembered fixing
#: — added no public name at all: its whole capability is the `observed` field plus the observe-once
#: rule buried in `_observed_through`. The field is not a sound key (`observed:` also appears as a
#: local annotation in `mc_path_engine` and a parameter in `mc_exposure`, so a global scan
#: false-positives twice, and class-scoping the detector is machinery a scoreboard row does not
#: justify). So the row keys on the private helper, deliberately: its failure mode on a rename is a
#: false `—`, which under-claims, and the drift gate then makes the page stale and forces the fix.
#: The alternative — adding public surface so a row can light up — would be gaming the detector, the
#: same shape as gaming the `slow` gate.
#:
#: **The exception is RULED (Cowork 0607), not Code's.** Raised at 0606 on §4's reachability rule —
#: the buried observe-once guard is exactly where T119's double-guard defect lived — and ruled closed:
#: §4 demands extraction only when a step is *unreachable* from a test, and observe-once **is**
#: reachable through `advance` (the reversed-merge-order mutation dies to 3 since T119's single-guard
#: fix). Reachable-through-a-composed-path is reachable, so §4 is satisfied and a public `observe`
#: would be speculative surface with no consumer (§6). **Re-key only when a real consumer pulls
#: observe-once into named surface** — none does, R4.5 included, since the capstone goes *through*
#: `advance`. A watch, not an action.
LIFECYCLE_ROSTER: tuple[tuple[str, str], ...] = (
    ("advance", "settlement: a flow crossing the step becomes realized cash (R4.1)"),
    ("_observed_through", "the remembered fixing: a fact outranks a later projection (R4.2)"),
    ("exercise", "early exercise: the first event that changes what a book HOLDS (R4.3)"),
    ("netted_exposure", "the netting set: the EPE of the SUM, the set an input (R4.4)"),
    ("live_book_report", "the capstone: a book over its life, XVA marked at each step (R4.5)"),
)

GREEKS_ROSTER: tuple[tuple[str, str], ...] = (
    ("bumped_equity_spot", "the bump primitive: a perturbed factor is a new snapshot (R2.1)"),
    ("finite_difference_greek", "the generic FD greek over any priceable (R2.1)"),
    ("equity_option_delta", "the first analytic greek, the FD's exact target (R2.1)"),
    ("equity_option_gamma", "analytic gamma — the chain rule squared (R2.2)"),
    ("equity_option_vega", "analytic vega, per unit of sigma (R2.2)"),
    ("volatility_bump", "the model-level bump: vol is not in the snapshot (R2.2)"),
    ("equity_option_theta", "analytic theta — the market-fixed decay (R2.2b)"),
    ("equity_option_rho", "analytic rho — the total across three rate channels (R2.2b)"),
    ("rolled_to", "the date roll: the market unchanged, seen from later (R2.2b)"),
    ("paired_mc_spot_greek", "a greek of an MC estimate, banded by its paired paths (R2.3)"),
    ("price_european_equity_option_mc", "the MC-priced equity vanilla the greek differences (R2.3)"),
    ("book_greek", "a book's risk: one bump of the shared market, every trade repriced (R2.4)"),
    ("bucketed_curve_greek", "the key-rate decomposition, one bucket per pillar (R2.4)"),
    ("per_path_payoffs", "the engine's per-path protocol, so a book can band from its paths (R2.4)"),
    ("spread_cross_gamma", "cross-gamma of the spread, Margrabe-exact (R2.5)"),
    ("equity_option_vanna", "vanna and volga — the vol second order (R2.5)"),
    ("book_risk", "the risk-a-book report: mark, every greek row, the buckets (R2.5)"),
)

#: Representation types **considered and deliberately deferred** — shown on the scoreboard but not
#: counted in the R1 target. A dropped row would read as "never considered", and a scoreboard exists
#: to keep decisions visible; this is the `to_go_deeper` discipline applied to the status page
#: (ruled 0461/0464, under the charter's nothing-speculative rule). Detection still applies,
#: so if one is ever built the row flips by itself. The row's text carries no section mark
#: deliberately — the generated block is asserted to be structure only, so the *reason* lives
#: here and in the arc plan, while the scoreboard says only that it was deferred.
DEFERRED_REPRESENTATION: tuple[tuple[str, str], ...] = (
    (
        "Portfolio",
        "a *hierarchy* of positions — deferred, because a flat multi-product `Position` is the "
        "book and nothing needs the hierarchy yet",
    ),
)

#: Risk-layer module stem → the asset class whose *book-level risk* it covers. Same explicit-map
#: discipline as `ASSET_CLASSES`, and unmapped modules are reported rather than dropped. Moved to
#: the **generated** side at T81's review (0440): a hand-curated risk cell is precisely the folklore
#: this instrument exists to kill — the greeks cell drifted the moment it was written, and the
#: detection already existed, so the column self-corrects instead.
RISK_MODULES: dict[str, str] = {
    "credit_valuation_adjustment": "credit",
    "funding_valuation_adjustment": "credit",
    "wrong_way_risk": "credit",
    "wrong_way_mc": "credit",
    "equity_cva": "equity",
    "fx_greeks": "fx",
    "mc_exposure": "rates",
    "collateral": "rates",
    "collateralised_capstone": "rates",
    # R4.4: netting is a CREDIT aggregation -- it feeds the CVA/FVA functional, which is
    # already classified credit, and it leaves the unclassified list into R4's own roster row.
    "netting": "credit",
    "sensitivities": "equity",
}

#: Risk-layer function prefixes that indicate a greek, mapped to the asset class they cover.
#: **Two entries, and finding the second one is why this is a tool.** The hand-drafted page said
#: "Greeks are near-empty (Black MC only)", and re-audit #9's F-9.1 note said `sensitivities.py`
#: holds "`black_mc_delta`/`gamma`/`vega` and nothing else" — both wrong: `digital_mc_delta` is
#: there too. The generator contradicted a claim both surfaces had accepted, on its first run
#: against the real tree. The column is still near-empty; it is near-empty by **four** functions
#: over two payoffs, not three over one.
GREEK_PREFIXES: dict[str, str] = {
    "black_mc_": "equity",
    "digital_mc_": "equity",
    # FX4 (tranche 114): the first NON-EQUITY greek prefix, and the coverage-map gap the FX arc
    # exists to close -- until now every asset class but equity showed "--" in the Greek fns column,
    # however general the framework underneath was.
    "fx_vanilla_": "fx",
}


@dataclass(frozen=True)
class Inventory:
    """What the tree actually contains. Every field derived, none typed in by hand."""

    models: int
    engines: int
    products: int
    shell: int
    registry_pairs: int
    engines_by_class: dict[str, int] = field(default_factory=dict)
    greeks_by_class: frozenset[str] = frozenset()
    unclassified: tuple[str, ...] = ()
    #: asset class → how many greek functions cover it. A COUNT, not a flag, because the claim
    #: this instrument first falsified was a count ("Black MC only" — there are four functions over
    #: two payoffs, `black_mc_delta/gamma/vega` and `digital_mc_delta`).
    greek_functions: dict[str, int] = field(default_factory=dict)
    #: asset class → the risk modules covering it, by name, so the cell cannot be vaguely right.
    risk_by_class: dict[str, tuple[str, ...]] = field(default_factory=dict)
    unclassified_risk: tuple[str, ...] = ()
    lifecycle: dict[str, bool] = field(default_factory=dict)
    #: representation roster entry → whether that type exists in the tree yet.
    representation: dict[str, bool] = field(default_factory=dict)
    #: greeks roster entry → whether that capability exists in the tree yet (R2).
    greeks: dict[str, bool] = field(default_factory=dict)
    scenario: dict[str, bool] = field(default_factory=dict)


def _modules(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(p for p in directory.glob("*.py") if p.name != "__init__.py")


def survey(
    root: Path,
    classes: dict[str, str] | None = None,
    greek_prefixes: dict[str, str] | None = None,
    risk_modules: dict[str, str] | None = None,
) -> Inventory:
    """Walk `src/pricebook` (or a fixture tree) and count what is there.

    The maps are **arguments with the real tree's as defaults**, not a hard-coded table with a
    name-prefix fallback for fixtures. The first draft had both paths live at once, and on the real
    tree the fallback fired alongside the map and invented two asset classes that do not exist
    (`black`, `digital`). A heuristic kept only for the tests had corrupted production's answer —
    so there is one path, and the fixture supplies its own map.
    """
    engines = _modules(root / "engine")
    by_class: Counter[str] = Counter()
    unclassified: list[str] = []
    registry_pairs = 0

    for module in engines:
        text = module.read_text()
        registry_pairs += len(re.findall(r"^@register\(", text, re.M))
        stem = module.stem
        asset_class = (classes if classes is not None else ASSET_CLASSES).get(stem)
        if asset_class is None:
            unclassified.append(stem)
        elif asset_class not in ("shared", "representation"):
            by_class[asset_class] += 1

    prefixes = greek_prefixes if greek_prefixes is not None else GREEK_PREFIXES
    risk_map = risk_modules if risk_modules is not None else RISK_MODULES
    greeks: set[str] = set()
    greek_counts: Counter[str] = Counter()
    risk: dict[str, list[str]] = {}
    unclassified_risk: list[str] = []
    for module in _modules(root / "risk"):
        text = module.read_text()
        for prefix, asset_class in prefixes.items():
            found = len(re.findall(rf"^def {re.escape(prefix)}", text, re.M))
            if found:
                greeks.add(asset_class)
                greek_counts[asset_class] += found
        covered = risk_map.get(module.stem)
        if covered is None:
            unclassified_risk.append(module.stem)
        else:
            risk.setdefault(covered, []).append(module.stem)

    sources = [module.read_text() for module in root.rglob("*.py")]
    declared = {
        match.group(1)
        for text in sources
        for match in re.finditer(r"^class (\w+)", text, re.M)
    }
    #: Top-level functions, kept SEPARATE from the classes. R1's roster is a set of *types*, so
    #: classes are the right population for it; R2's is a set of *capabilities*, which are functions
    #: (`finite_difference_greek` is not a class and never will be). Merging the two sets would make
    #: a roster entry resolve against the wrong kind of thing and read as built when it is not.
    # Top-level `def` **and** `class`: the R1 and R3 rosters name value types (`MtMReport`,
    # `Scenario`) as well as functions, and a function-only pattern reported `Scenario` as missing
    # while it sat in the tree — a detector that cannot see half of what it is asked about.
    declared_functions = {
        match.group(1)
        for text in sources
        for match in re.finditer(r"^(?:def|class) (\w+)", text, re.M)
    }
    return Inventory(
        models=len(_modules(root / "models")),
        engines=len(engines),
        products=len(_modules(root / "products")),
        shell=len(_modules(root / "shell")),
        registry_pairs=registry_pairs,
        engines_by_class=dict(sorted(by_class.items())),
        greeks_by_class=frozenset(greeks),
        unclassified=tuple(sorted(unclassified)),
        greek_functions=dict(sorted(greek_counts.items())),
        risk_by_class={k: tuple(sorted(v)) for k, v in sorted(risk.items())},
        unclassified_risk=tuple(sorted(unclassified_risk)),
        representation={
            name: name in declared
            for name, _ in REPRESENTATION_ROSTER + DEFERRED_REPRESENTATION
        },
        greeks={name: name in declared_functions for name, _ in GREEKS_ROSTER},
        scenario={name: name in declared_functions for name, _ in SCENARIO_ROSTER},
        lifecycle={name: name in declared_functions for name, _ in LIFECYCLE_ROSTER},
    )


#: Characters that betray transcribed source content. The public bibliography is generated rather
#: than included precisely because `docs/references.md` carries equations WITH their source equation
#: numbers (`3.19`, `3.20`, …) — internally that is the point of the register, but publishing it
#: would republish copyrighted mathematics with an index back to the page it came from. The
#: `locators` gate guards file NAMES; nothing guarded content until here.
MATHS = "∫∑∏√σΣμλρτθκπ∂≈≤≥²³⁻ᵢₜ·×±"


def bibliography(root: Path) -> str:
    """The public bibliography: key, status, and the identity line — and nothing else.

    Each block in the register is a key-and-status heading followed by the citation, and then by
    material that must NOT be published: what the source was used for, oracle caveats, and per-chapter
    tables whose cells contain transcribed formulas. So this takes the header and the prose up to the
    first bullet, and `test_the_public_bibliography_LEAKS_NO_MATHS` asserts the result carries no
    mathematical notation — the check is mechanical, because "I only took the citation line" is
    exactly the kind of claim that is true until someone edits the register.
    """
    text = (root / "docs" / "references.md").read_text()
    rows = []
    for block in re.split(r"\n### ", text)[1:]:
        head, _, body = block.partition("\n")
        match = re.match(r"`([A-Z0-9-]+)`\s*—\s*`([a-z-]+)`", head.strip())
        if match is None:
            continue
        key, status = match.groups()
        citation = []
        for line in body.splitlines():
            stripped = line.strip()
            if stripped.startswith(("-", "*", "#", "|", "**")) or stripped == "---":
                break
            if stripped:
                citation.append(stripped)
        rows.append((key, status, " ".join(citation)))
    lines = ["| source | status | reference |", "|---|---|---|"]
    for key, status, citation in sorted(rows):
        lines.append(f"| `{key}` | `{status}` | {citation} |")
    return "\n".join(lines) + "\n"


def badges(root: Path) -> dict[str, str]:
    """`{relative path: JSON text}` — the shields.io endpoint payloads for the counts that move.

    **Why badges are generated and not written.** A hand-typed count on a README is the same defect as
    a hand-typed count in `STATUS.md`'s curated half, one audience further out: the README already went
    stale at "v0.0.0" once by hard-coding a version. So the three numbers that move — version, test
    count, re-audit count — come from `verification_counts` and the version file, and the drift test
    compares what is committed against a fresh generation exactly as it does for the page.

    The other badges in the README are **static on purpose**, and the split is the point: CI reads the
    workflow directly, while `license`, `python`, `mutation-tested` and `oracle-verified` are constants
    or claims, not measurements. A claim does not need a live feed; a number does.

    shields.io reads these over `raw.githubusercontent.com`, which works on a public repo with no site
    to host them — so the badges are live from the first commit rather than waiting on the Pages unit.
    """
    tests, _gates, audits = verification_counts(root)
    version = re.search(
        r'^__version__ = "([^"]+)"$', (root / "src" / "pricebook" / "__init__.py").read_text(), re.M
    )
    if version is None:
        raise AssertionError("src/pricebook/__init__.py no longer declares __version__")
    payloads = {
        "version": (version.group(1), "blue"),
        "tests": (f"{tests}", "brightgreen"),
        "re-audits": (f"{audits}", "brightgreen"),
    }
    return {
        f"docs/badges/{name}.json": json.dumps(
            {"schemaVersion": 1, "label": name, "message": message, "color": colour},
            indent=2,
        )
        + "\n"
        for name, (message, colour) in payloads.items()
    }


def verification_counts(root: Path) -> tuple[int, int, int]:
    """`(tests floored, `verify.py` gates, whole-tree re-audits)` — all three PARSED, not typed.

    These three sat in the page's **curated** half and went stale there (read ~3,250 / 11 / 8 against
    3,616 / 13 / 11 by T94), which is the §7 guarded-vs-folklore line applied to the status page: a
    count the drift gate cannot see is folklore however carefully it was written. Moved here at T94.

    Each reads the artifact that already owns the fact, so there is one source of truth per count and
    not a second copy to drift:

    * the **test floor** from `verify.py`'s `TEST_FLOOR`, which the floor rule keeps equal to the
      measured count at each stamp (running the suite to count it would make this generator cost
      four minutes);
    * the **gates** from the charter §9 list, read with the *same* expression `verify.py gates` uses
      to check that list against `ci.yml` — so a gate added without wiring is caught by that gate
      rather than miscounted here;
    * the **re-audits** from `docs/audit_log.md`'s own table rows.
    """
    floor = re.search(r"^TEST_FLOOR = (\d+)$", (root / "verify.py").read_text(), re.M)
    if floor is None:
        raise AssertionError("verify.py no longer declares TEST_FLOOR — the test count cannot be derived")
    charter = re.search(
        r"- \*\*`verify\.py`\*\*:(.*?)\. CI runs", (root / "CLAUDE.md").read_text(), re.S
    )
    if charter is None:
        raise AssertionError("CLAUDE.md §9 no longer opens its gate list as `verify.py` expects")
    # `ruff` and `pyright` are standalone CI steps, not `verify.py` subcommands (§9 says so), so the
    # count is of the subcommands the charter lists minus those two.
    gates = len(set(re.findall(r"`([a-z_]+)`", charter.group(1))) - {"ruff", "pyright"})
    # **`complete`, not merely present** — and the distinction is a public claim, not pedantry.
    # The first version counted every `| #N (` row, so when a row was opened for a re-audit whose
    # *scope* was set but whose sweep had not run (`#12 (**scope set** …)`, findings `pending`), the
    # badge immediately told every visitor that twelve whole-tree re-audits had been performed. Eleven
    # had. A count on a public page has to mean what a reader will take it to mean, which is the §4
    # floor rule applied to a number we publish rather than to an oracle.
    audits = len(
        re.findall(r"^\| #\d+ \(\*\*complete\*\*", (root / "docs" / "audit_log.md").read_text(), re.M)
    )
    return int(floor.group(1)), gates, audits


def mechanical_rows(
    root: Path,
    classes: dict[str, str] | None = None,
    greek_prefixes: dict[str, str] | None = None,
    risk_modules: dict[str, str] | None = None,
    counts: tuple[int, int, int] | None = None,
) -> list[str]:
    """The generated block: counts and inventories, no judgement and no source content.

    `counts` is `(tests, gates, re-audits)` and is **passed in rather than derived here**, because
    those three come from repo-root artifacts while everything else on this page is walked out of the
    package tree `root` points at. Deriving them from `root.parents[1]` would make this function
    assume a repo layout it is not given, which broke every known-answer test in one go — those build
    a synthetic *package*, not a synthetic repo. `None` omits the row, which is what a synthetic tree
    wants; `main` always supplies it, and the drift gate compares the committed page against that.
    """
    inventory = survey(root, classes, greek_prefixes, risk_modules)
    lines = [
        "<!-- --8<-- [start:glance] -->",
        "### Inventory — derived from the tree, regenerated and drift-gated",
        "",
    ]
    if counts is not None:
        tests, gates, audits = counts
        lines.append(
            f"- **Verification:** **{tests}** tests (floored in CI), **{gates}** `verify.py` gates "
            f"plus `ruff` and `pyright`, mutation-swept; **{audits}** whole-tree re-audits"
        )
    lines += [
        f"- **Models:** {inventory.models}",
        f"- **Engines:** {inventory.engines}, dispatching **{inventory.registry_pairs}** "
        "`(product, model)` pairs",
        f"- **Products:** {inventory.products}",
        # The L6 row, which begins at R4.1 (tranche 117). Detected like every other count,
        # so the first stateful layer appears on the scoreboard because it EXISTS rather
        # than because someone remembered to write it down.
        f"- **Shell (L6, stateful):** {inventory.shell}",
        "",
        "**Greeks and book-level risk are DETECTED, not asserted** — the columns below are derived "
        "from the risk layer, so they cannot drift. A hand-curated greeks cell said \"Black MC "
        "only\" and was wrong on this instrument's first run.",
        "",
        "| Asset class | Engines | Greek fns | Book-level risk |",
        "|---|---|---|---|",
    ]
    classes = sorted(
        set(inventory.engines_by_class)
        | inventory.greeks_by_class
        | set(inventory.risk_by_class)
    )
    for asset_class in classes:
        count = inventory.engines_by_class.get(asset_class, 0)
        greeks = inventory.greek_functions.get(asset_class, 0)
        greek_cell = str(greeks) if greeks else "—"
        modules = inventory.risk_by_class.get(asset_class, ())
        risk_cell = ", ".join(f"`{m}`" for m in modules) if modules else "—"
        lines.append(f"| {asset_class} | {count} | {greek_cell} | {risk_cell} |")
    built = sum(
        inventory.representation.get(name, False) for name, _ in REPRESENTATION_ROSTER
    )
    lines += [
        "",
        f"**Representation (R1) — {built} of {len(REPRESENTATION_ROSTER)} built.** Detected by "
        "presence, so this column fills itself as the structural track proceeds.",
        "",
        "| Piece | Built | What it is |",
        "|---|---|---|",
    ]
    for name, description in REPRESENTATION_ROSTER:
        mark = "**yes**" if inventory.representation.get(name) else "—"
        lines.append(f"| `{name}` | {mark} | {description} |")
    for name, description in DEFERRED_REPRESENTATION:
        mark = "**yes**" if inventory.representation.get(name) else "deferred"
        lines.append(f"| `{name}` | {mark} | {description} |")
    greeks_built = sum(inventory.greeks.get(name, False) for name, _ in GREEKS_ROSTER)
    lines += [
        "",
        f"**Greeks (R2) — {greeks_built} of {len(GREEKS_ROSTER)} built.** The structural track's "
        "second column, detected by presence like R1's.",
        "",
        "| Piece | Built | What it is |",
        "|---|---|---|",
    ]
    for name, description in GREEKS_ROSTER:
        mark = "**yes**" if inventory.greeks.get(name) else "—"
        lines.append(f"| `{name}` | {mark} | {description} |")
    scenario_built = sum(inventory.scenario.get(name, False) for name, _ in SCENARIO_ROSTER)
    lines += [
        "",
        f"**Scenario / P&L (R3) — {scenario_built} of {len(SCENARIO_ROSTER)} built.** The third "
        "structural column, and it uses both kinds of oracle: a scenario is a finite reprice, so its "
        "anchor is an exact identity, while the explain's anchor is the RATE at which its residual "
        "shrinks — the identity there telescopes and proves nothing on its own.",
        "",
        "| Piece | Built | What it is |",
        "|---|---|---|",
    ]
    for name, description in SCENARIO_ROSTER:
        mark = "**yes**" if inventory.scenario.get(name) else "—"
        lines.append(f"| `{name}` | {mark} | {description} |")
    lifecycle_built = sum(
        inventory.lifecycle.get(name, False) for name, _ in LIFECYCLE_ROSTER
    )
    lines += [
        "",
        f"**Lifecycle / XVA-on-position (R4) — {lifecycle_built} of {len(LIFECYCLE_ROSTER)} built.** "
        "The fourth structural column, and the one dimension of \"risk a position\" the other three "
        "cannot reach: **over its life**. L6 remembers — realized cash, an observed fixing, a "
        "recorded transition — and takes every computed quantity (the market, the exercise decision, "
        "the netting set) as an input rather than re-deriving it.",
        "",
        "| Piece | Built | What it is |",
        "|---|---|---|",
    ]
    for name, description in LIFECYCLE_ROSTER:
        mark = "**yes**" if inventory.lifecycle.get(name) else "—"
        lines.append(f"| `{name}` | {mark} | {description} |")
    if inventory.unclassified_risk:
        lines += [
            "",
            f"**Unclassified risk modules ({len(inventory.unclassified_risk)}):** "
            + ", ".join(f"`{name}`" for name in inventory.unclassified_risk),
        ]
    if inventory.unclassified:
        lines += [
            "",
            f"**Unclassified engines ({len(inventory.unclassified)}):** "
            + ", ".join(f"`{name}`" for name in inventory.unclassified)
            + " — reported rather than dropped, so the table cannot look complete when it is not.",
        ]
    lines.append("<!-- --8<-- [end:glance] -->")
    return lines


def render(
    root: Path,
    template: str,
    classes: dict[str, str] | None = None,
    greek_prefixes: dict[str, str] | None = None,
    risk_modules: dict[str, str] | None = None,
    counts: tuple[int, int, int] | None = None,
) -> str:
    """The page: the template's curated region verbatim, the generated region regenerated.

    Idempotent by construction — there is no timestamp in the generated region, because a page that
    changed on every run would make the drift gate assert nothing.
    """
    generated = "\n".join(mechanical_rows(root, classes, greek_prefixes, risk_modules, counts))
    block = f"{GENERATED_START}\n{generated}\n{GENERATED_END}"
    if GENERATED_START in template and GENERATED_END in template:
        head, rest = template.split(GENERATED_START, 1)
        _, tail = rest.split(GENERATED_END, 1)
        return f"{head}{block}{tail}"
    return f"{template.rstrip()}\n\n{block}\n"


def main(argv: list[str]) -> int:
    root = Path(__file__).resolve().parents[2]
    page = root / "docs" / "STATUS.md"
    current = page.read_text() if page.exists() else ""
    fresh = render(root / "src" / "pricebook", current, counts=verification_counts(root))
    payloads = badges(root)
    # Written to `docs/`, which is NOT the published directory — the site INCLUDES it by path.
    payloads["docs/bibliography_public.md"] = bibliography(root)
    if "--write" in argv:
        page.write_text(fresh)
        print(f"wrote {page.relative_to(root)}")
        for relative, text in payloads.items():
            target = root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text)
            print(f"wrote {relative}")
        return 0
    stale = [] if current == fresh else ["docs/STATUS.md"]
    stale += [
        relative
        for relative, text in payloads.items()
        if not (root / relative).exists() or (root / relative).read_text() != text
    ]
    if stale:
        print(f"STALE — run with --write: {', '.join(stale)}")
        return 1
    print("docs/STATUS.md and the badge payloads are current")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
