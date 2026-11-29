import json
from collections import Counter
from pathlib import Path
from bento.eval.counterfactuals import build


def test_counterfactual_pair_contract_and_label_separation(tmp_path):
    out = tmp_path / "suite"
    manifest = build(out, Path(__file__).resolve().parents[1] / "schemas/food-v1.json")
    cases = json.loads((out / "model_inputs.json").read_text())["cases"]
    labels = json.loads((out / "private/labels.json").read_text())["cases"]
    assert len(cases) == 40 and len(manifest["pairs"]) == 20
    assert Counter(p["group"] for p in manifest["pairs"]) == {
        "useful": 8,
        "irrelevant": 6,
        "temporal": 6,
    }
    assert Counter(
        p["subtype"] for p in manifest["pairs"] if p["group"] == "useful"
    ) == {"enum": 4, "nuanced": 4}
    for i in range(0, len(cases), 2):
        a, b = cases[i : i + 2]
        assert (
            a["candidates"] == b["candidates"]
            and a["task"] == b["task"]
            and a["cutoff"] == b["cutoff"]
        )
        assert (
            sum(
                x["text"] != y["text"]
                for x, y in zip(a["source_observations"], b["source_observations"])
            )
            == 1
        )
        assert all(o["timestamp"] < a["cutoff"] for o in a["source_observations"])
        assert set(labels[i]["relevance"]) == {c["id"] for c in a["candidates"]}
        assert "relevance" not in a and "source_facts" not in a
        if labels[i]["group"] == "irrelevant":
            assert labels[i]["relevance"] == labels[i + 1]["relevance"]
        else:
            assert labels[i]["relevance"] != labels[i + 1]["relevance"]
