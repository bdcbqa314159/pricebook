"""The `verify.py audit_log` gate (tranche 87) — a re-audit row cannot silently rot open.

**Why a gate rather than care.** A re-audit row is written when the audit **opens** and must be
edited a second time when its remediation **merges**. The second event has no artifact prompting it,
so the row rots while every other gate stays green — and it happened **twice with one mechanism**:
row **#8** sat "open — remediation owed" for **thirteen tranches** after T73 closed it, and **#9**
likewise after T80. Both were caught by reading, at re-audit #10, which is precisely what §9 says
not to rely on ("the trigger is mechanical, not remembered"). Ruled a gate at 0469 under the §7
references-gate precedent: a discipline earns a gate once it has drifted.

**The oracle is seeded drift** (the T26b/T38/T41c pattern): each rot shape is reconstructed against a
copy of the *real* table and the gate must reject it, because a gate that cannot fail is empty.

**Scope is the table's status text, deliberately.** The gate does not read the findings documents to
decide whether a finding is really closed — that is a semantic judgement, and a gate needing
judgement needs an exemption list, which cannot fail (§9's own named defect, declined at T37 and
T42b). It asserts only what is statically decidable: that the open rows are consistent with
re-audits being sequential.
"""

from pathlib import Path

from verify import audit_log, audit_rows

ROOT = Path(__file__).resolve().parents[2]
LOG = ROOT / "docs" / "audit_log.md"


def test_the_committed_audit_log_PASSES_the_gate():
    assert audit_log() == []


def test_the_real_table_parses_to_numbered_rows_with_statuses():
    """The premise behind every assertion below: the parse actually finds the rows.

    A regex that matched nothing would make the gate vacuously green — the empty-gate defect — so
    the row count and the shape are asserted against the real file, not assumed.
    """
    rows = audit_rows(LOG.read_text())
    assert len(rows) >= 6, rows
    numbers = [n for n, _ in rows]
    assert len(set(numbers)) == len(numbers), numbers
    assert all(status for _, status in rows), rows


def test_a_SECOND_open_row_is_REJECTED_the_number_9_shape():
    """Two simultaneously-open rows prove one is stale — the rot when #9 opened behind #8."""
    text = LOG.read_text()
    rows = audit_rows(text)
    newest = max(n for n, _ in rows)
    older = min(n for n, _ in rows)
    corrupted = text.replace(
        f"| #{older} (**", f"| #{older} (**open — remediation owed**) | X | X | X | X |\n| #{older} (**", 1
    )
    problems = _gate_on(corrupted)
    assert problems, "the gate accepted two open rows"
    assert any("marked open" in p for p in problems), problems
    assert str(newest) in " ".join(problems) or str(older) in " ".join(problems), problems


def test_an_OLDER_open_row_behind_a_COMPLETE_newer_one_is_REJECTED_the_number_8_shape():
    """The thirteen-tranche rot itself: #8 open while #9 and #10 exist and are complete."""
    text = LOG.read_text()
    rows = audit_rows(text)
    newest = max(n for n, _ in rows)
    older = min(n for n, _ in rows)
    # make the newest complete and an older one open — exactly the observed shape
    text = text.replace(f"| #{newest} (**open", f"| #{newest} (**complete")
    text = text.replace(f"| #{older} (**complete", f"| #{older} (**open — remediation owed")
    problems = _gate_on(text)
    assert problems, "the gate accepted a stale older open row"
    assert any(f"#{older}" in p for p in problems), problems


def test_a_table_whose_SHAPE_changed_is_reported_rather_than_passing_silently():
    """If the rows stop parsing the gate must say so, not go green on an empty match."""
    assert _gate_on("# Audit log\n\nno rows here at all\n"), "an unparseable table passed"


def _gate_on(text: str) -> list[str]:
    """Run the gate against `text` by swapping the real file in place and restoring it.

    The gate reads the committed path by design (it is a register check, not a pure function of its
    argument), so seeding drift means writing the file. Restored in a `finally`, and the test asserts
    the restore — the F-8.2 lesson, where a harness left a mutation behind in `src/`.
    """
    original = LOG.read_bytes()
    try:
        LOG.write_text(text)
        return audit_log()
    finally:
        LOG.write_bytes(original)
        assert LOG.read_bytes() == original
