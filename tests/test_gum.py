import pytest
from bento.gum import Memory
from bento.inference import ScriptedModel


def prop(text="Temporary jaw recovery", evidence="o1", domain="Health", until=None):
    return dict(
        text=text,
        subject="user",
        domains=[domain],
        kind="fact",
        evidence_ids=[evidence],
        valid_until=until,
    )


def obs(ident="o1", timestamp=100):
    return dict(id=ident, timestamp=timestamp, text="Evidence " + ident)


def test_memory_revision_idempotence_atomicity_and_evidence_clock():
    memory = Memory()
    memory.update([obs()], ScriptedModel([("propose", {"propositions": [prop()]})]))
    assert memory.last_update_counts["proposed"] == 1
    assert memory.last_update_counts["add"] == 1
    original = memory.snapshot()
    assert memory.update([obs()], ScriptedModel([])) == []
    assert memory.snapshot() == original
    with pytest.raises(ValueError, match="conflict"):
        memory.update([{**obs(), "text": "different"}], ScriptedModel([]))
    draft = prop("Jaw recovery ended", "o2")
    invalid = ScriptedModel(
        [
            ("propose", {"propositions": [draft]}),
            (
                "revise",
                {
                    "operations": [
                        {"action": "revise", "id": "p000000", "proposition": draft},
                        {"action": "revise", "id": "missing", "proposition": draft},
                    ]
                },
            ),
        ]
    )
    with pytest.raises(ValueError, match="identity"):
        memory.update([obs("o2", 200)], invalid)
    assert memory.snapshot() == original
    model = ScriptedModel(
        [
            ("propose", {"propositions": [draft]}),
            (
                "revise",
                {
                    "operations": [
                        {"action": "revise", "id": "p000000", "proposition": draft}
                    ]
                },
            ),
        ]
    )
    memory.update([obs("o2", 200)], model)
    assert memory.last_update_counts["revise"] == 1
    assert memory.last_update_counts["add"] == 0
    assert memory.last_update_counts["active_after"] == 1
    p = memory.propositions["p000000"]
    assert p.version == 2 and p.last_supported_at == 200
    assert set(p.evidence_ids) == {"o1", "o2"} and len(memory.versions) == 1
    memory.active(100000)
    assert memory.propositions["p000000"].last_supported_at == 200
    assert Memory.restore(memory.snapshot()).snapshot() == memory.snapshot()
