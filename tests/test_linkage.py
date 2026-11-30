"""Synthetic linkage tests. All files stay in pytest's temporary directory."""

import json
from pathlib import Path

import pytest

from bento.eval.counterfactuals import build
from bento.eval.linkage.paired_contrasts import bootstrap, compare, exact_sign_flip
from bento.eval.linkage.score import CONDITIONS, score


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def test_preparation_pairs_and_blinds_requests(tmp_path):
    pytest.importorskip("networkx")
    from bento.eval.linkage.prepare import prepare

    class FixtureTokenizer:
        def __init__(self):
            self.manifest = {"fixture": True}

        def count(self, text):
            return len(text.split())

        def chat(self, system, payload):
            return system + json.dumps(payload)

    root = Path(__file__).resolve().parents[1]
    data = tmp_path / "data"
    cf_dir = data / "counterfactual-v1"
    build(cf_dir, root / "schemas/food-v1.json")
    cases = json.loads((cf_dir / "model_inputs.json").read_text())["cases"]
    amazon = [dict(cases[i], case_id=f"user-{i}") for i in range(2)]
    for case, size in zip(amazon, ("small", "large"), strict=True):
        obs = case["source_observations"][0]
        case["source_observations"] = [dict(obs, text=f"Usually buys {size} packs.")]
    write_json(data / "hh-depth10-v1/amazon_model_inputs.json", {"cases": amazon})
    for dataset, cohort in [("amazon-eval", amazon), ("counterfactual", cases)]:
        for i, case in enumerate(cohort):
            ids = [c["id"] for c in case["candidates"]]
            rank = {"ok": True, "order": ids, "top_ids": ids[:5]}
            write_json(
                tmp_path / f"results/main-{dataset}-v12/case-{i}.json",
                {
                    "case_id": case["case_id"],
                    "conditions": dict.fromkeys(CONDITIONS[1:], rank),
                },
            )
    out = tmp_path / "run"
    plan = prepare(tmp_path, out, FixtureTokenizer(), "Fixture instructions.")
    mapping = json.loads((out / "private-mapping.json").read_text())
    requests = json.loads((out / "requests.json").read_text())
    assert plan["amazon_pairs"] == 1 and plan["control_requests"] == 40
    assert plan["logical_main_trials"] == 42 * 2 * 5
    assert len({r["request_id"] for r in requests}) == len(requests)
    rows = [
        m
        for m in mapping["main"]
        if m["dataset"] == "amazon" and m["condition"] == "candidate_only"
    ]
    assert sorted(m["correct_choice"] for m in rows) == ["A", "A", "B", "B"]
    by_id = {r["request_id"]: r["user"] for r in requests}
    for row in rows:
        payload = by_id[row["request_id"]]
        assert set(payload) == {"histories", "public_task", "candidates"}
        for history in payload["histories"].values():
            assert all(
                set(review)
                == {"review_number", "product_title", "rating", "review_title", "text"}
                for review in history
            )
    with pytest.raises(FileExistsError):
        prepare(tmp_path, out, FixtureTokenizer(), "Fixture instructions.")


def test_score_and_contrasts_use_complete_pairs(tmp_path):
    run_dir = tmp_path / "saved"
    rows = []
    pairs = []
    for pair in ("p1", "p2"):
        users = [pair + "a", pair + "b"]
        pairs.append(
            {
                "dataset": "amazon",
                "pair_id": pair,
                "users": users,
                "joint_success": True,
            }
        )
        for idx, user in enumerate(users):
            for condition in CONDITIONS:
                for swapped in (False, True):
                    truth = "A" if (idx == 0) != swapped else "B"
                    rid = f"{user}-{condition}-{swapped}"
                    rows.append(
                        {
                            "request_id": rid,
                            "dataset": "amazon",
                            "case_id": user,
                            "pair_id": pair,
                            "condition": condition,
                            "swapped": swapped,
                            "correct_choice": truth,
                            "joint_success_pair": True,
                            "group": "amazon",
                        }
                    )
                    if user == "p2a" and condition == "enum_cascade" and swapped:
                        continue
                    choice = truth if condition == "full_gum" else "A"
                    write_json(
                        run_dir / "responses" / f"{rid}.json",
                        {
                            "ok": True,
                            "prediction": {"choice": choice, "probability_A": 0.5},
                            "model_version": "fixture",
                        },
                    )
    write_json(
        run_dir / "private-mapping.json",
        {"main": rows, "missing": [], "pair_status": pairs},
    )
    scored = tmp_path / "scores"
    report = score(run_dir, scored)
    table = report["tables"]["amazon/all_returned"]
    assert table["candidate_only"]["accuracy"] == 0.5
    assert table["full_gum"]["accuracy_delta_vs_candidates"] == 0.5
    assert (
        table["enum_cascade"]["users"] == 3 and report["missing_generation_trials"] == 1
    )
    assert report["tables"]["amazon/joint_success_pairs"]["full_gum"]["users"] == 2
    direct = compare(run_dir, scored, tmp_path / "comparisons")["datasets"]
    assert direct["counterfactual"] == []
    assert direct["amazon"][0]["matched_pairs"] == 1
    assert direct["amazon"][0]["reduction"] == 0.5
    assert direct["amazon"][0]["ci95"] == [0.5, 0.5]


def test_exact_paired_inference():
    assert exact_sign_flip([0.5] * 5 + [0] * 15)["two_sided_p"] == 0.0625
    assert exact_sign_flip([0.5, -0.5])["two_sided_p"] == 1
    assert bootstrap([0, 0])["ci95"] == [0, 0]
