"""The public site's publication-safety invariants (tranche 98).

**Why these are tests and not a careful habit.** The site is built from a tracked tree that also
holds a hundred-odd internal artifacts — tranche specs, audit findings, paper notes — and docstrings
that carry formulas transcribed from copyrighted sources. Every protection here is one config line
away from being undone by someone who does not know why it is there, and the failure mode is silent:
the site would build, look fine, and republish content. §7's guarded-versus-folklore line applied to
a publication boundary.

The `locators` gate guards file *names*; nothing guarded *content* until this file.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from status import MATHS, bibliography

ROOT = Path(__file__).resolve().parents[2]
CONFIG = yaml.safe_load((ROOT / "mkdocs.yml").read_text())


def test_the_published_directory_is_an_ALLOW_LIST_and_not_the_docs_tree():
    """The single most consequential line in `mkdocs.yml`.

    MkDocs defaults `docs_dir` to `docs/`, which here would publish every tranche spec, audit finding,
    checkpoint and paper note — unreviewed. The site publishes `site_src/`, where a page exists
    because somebody decided it should be public. Default-deny.
    """
    assert CONFIG["docs_dir"] == "site_src"
    assert CONFIG["docs_dir"] != "docs"
    internal = {"tranches", "audit", "checkpoints", "handoffs", "papers", "proposals", "arcs"}
    published = {p.name for p in (ROOT / "site_src").iterdir()}
    assert not (internal & published), f"internal material inside the published directory: {internal & published}"


def test_EVERY_nav_page_exists_so_a_strict_build_cannot_be_the_only_guard():
    """A missing page is a build failure, but only if someone runs a strict build."""
    for entry in CONFIG["nav"]:
        (_title, target), = entry.items()
        assert (ROOT / CONFIG["docs_dir"] / target).is_file(), f"nav names a missing page: {target}"


def test_the_API_reference_renders_SIGNATURES_ONLY_with_every_docstring_switch_OFF():
    """The IP guard, asserted rather than commented.

    The docstrings are a teaching text quoting formulas from copyrighted sources. Rendering any part
    of a docstring body on a public site republishes that content, and a single `show_docstring_*`
    flipped to true would do it quietly — the build would still succeed and the page would still look
    reasonable. So every switch is pinned off here, including ones that do not exist yet in spirit:
    if mkdocstrings adds a new way to show docstring content, this test is where the omission shows.
    """
    options = CONFIG["plugins"][1]["mkdocstrings"]["handlers"]["python"]["options"]
    docstring_switches = {k: v for k, v in options.items() if k.startswith("show_docstring")}
    assert docstring_switches, "no show_docstring_* options are pinned at all"
    assert all(v is False for v in docstring_switches.values()), docstring_switches
    assert options["show_source"] is False, "rendering source would publish the docstrings verbatim"


def test_the_public_bibliography_LEAKS_NO_MATHS_however_the_register_is_edited():
    """The register carries equations WITH their source equation numbers; the public page must not.

    Generated rather than included for exactly this reason, and checked mechanically because "I only
    took the citation line" is a claim that stays true until somebody edits the register.
    """
    page = bibliography(ROOT)
    leaked = sorted({c for c in page if c in MATHS})
    assert not leaked, f"the public bibliography leaked mathematical notation: {''.join(leaked)}"
    # the premise: the register it is derived from is FULL of it, so this is not a vacuous pass
    register = (ROOT / "docs" / "references.md").read_text()
    assert sum(1 for c in register if c in MATHS) > 50, (
        "the register no longer carries notation, so this test proves nothing — check the generator"
    )


def test_the_generated_bibliography_is_COMMITTED_and_current():
    """It is an input to the site build, so a stale copy would publish a stale bibliography."""
    committed = ROOT / "docs" / "bibliography_public.md"
    assert committed.is_file(), "run `python tests/tooling/status.py --write`"
    assert committed.read_text() == bibliography(ROOT), "stale — run `status.py --write`"


@pytest.mark.parametrize("key", ["site_url", "repo_url", "site_name"])
def test_the_site_declares_its_identity(key: str):
    assert CONFIG[key], f"mkdocs.yml is missing {key}"
