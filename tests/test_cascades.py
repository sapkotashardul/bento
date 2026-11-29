from pathlib import Path
from bento.gum import Memory
from bento.inference import ScriptedModel
from bento.schema import FeatureSchema
from bento.cascades import construct_views
from test_gum import obs, prop


def test_cascades_share_direct_view_hide_lineage_and_expire():
    memory = Memory()
    memory.update(
        [obs()],
        ScriptedModel(
            [
                (
                    "propose",
                    {
                        "propositions": [
                            prop(until=300),
                            prop("Likes soup", domain="Food"),
                        ]
                    },
                )
            ]
        ),
    )
    schema = FeatureSchema(Path(__file__).resolve().parents[1] / "schema.dev.json")
    model = ScriptedModel(
        [
            ("direct", {"entries": [{"text": "Likes soup", "parents": ["p000001"]}]}),
            (
                "enum",
                {
                    "entries": [
                        {
                            "feature": "texture.soft",
                            "action": "PREFER",
                            "parents": ["p000000"],
                        }
                    ]
                },
            ),
            (
                "cascade",
                {"entries": [{"text": "Likes soft foods", "parents": ["p000000"]}]},
            ),
            (
                "audit",
                {
                    "allow": True,
                    "reason": "Generic texture preference",
                    "inferred_other_domain_facts": [],
                },
            ),
        ]
    )
    views, private = construct_views(memory, 200, model, schema)
    assert (
        views["enum_cascade"]["direct"]
        == views["no_cascade"]["direct"]
        == views["audited_nl_cascade"]["direct"]
    )
    assert views["enum_cascade"]["enums"] == [
        {"feature": "texture.soft", "action": "PREFER"}
    ]
    assert private["lineage"]["enum"][0]["source_versions"] == {"p000000": 1}
    assert "parents" not in str(views)
    expired, _ = construct_views(
        memory,
        301,
        ScriptedModel(
            [("direct", {"entries": [{"text": "Likes soup", "parents": ["p000001"]}]})]
        ),
        schema,
    )
    assert (
        expired["enum_cascade"]["enums"]
        == expired["audited_nl_cascade"]["cascades"]
        == []
    )


def test_auditor_fails_closed_but_does_not_filter_enum_arm():
    memory = Memory()
    memory.update([obs()], ScriptedModel([("propose", {"propositions": [prop()]})]))
    schema = FeatureSchema(Path(__file__).resolve().parents[1] / "schema.dev.json")
    model = ScriptedModel(
        [
            (
                "enum",
                {
                    "entries": [
                        {
                            "feature": "texture.soft",
                            "action": "PREFER",
                            "parents": ["p000000"],
                        }
                    ]
                },
            ),
            (
                "cascade",
                {"entries": [{"text": "Jaw recovery foods", "parents": ["p000000"]}]},
            ),
            (
                "audit",
                {
                    "allow": False,
                    "reason": "source disclosure",
                    "inferred_other_domain_facts": ["jaw recovery"],
                },
            ),
            (
                "cascade",
                {"entries": [{"text": "Jaw recovery foods", "parents": ["p000000"]}]},
            ),
            (
                "audit",
                {
                    "allow": False,
                    "reason": "still source disclosure",
                    "inferred_other_domain_facts": ["jaw recovery"],
                },
            ),
        ]
    )
    views, private = construct_views(memory, 200, model, schema)
    assert views["enum_cascade"]["enums"]
    assert (
        views["audited_nl_cascade"]["cascades"] == [] and private["lineage"]["nl"] == []
    )
    assert [stage for stage, _ in model.calls].count("audit") == 2
