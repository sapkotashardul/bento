"""Authored controlled contrasts; labels are stipulated, not inferred by Bento."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random


# Item contrasts are reusable, public properties. Group 2/3 are intermediate
# options. Values are fixture definitions, not claims about real products.
CONTRASTS = {
    "quantity": [
        ("Single-person kit", "One portion, compact package, $6"),
        ("Family kit", "Six portions, bulk package, $24"),
        ("Small sharing kit", "Two portions, $10"),
        ("Large sharing kit", "Four portions, $18"),
    ],
    "storage": [
        ("Pantry meal", "Shelf-stable, no refrigeration needed, ready to eat"),
        ("Fresh meal", "Requires refrigeration, ready to eat"),
        ("Dry meal", "Shelf-stable, needs 15 minutes cooking"),
        ("Frozen meal", "Requires freezer and 15 minutes heating"),
    ],
    "opening": [
        (
            "Easy-open meal",
            "Easy-open pull tab, no grip force required; simple ingredients",
        ),
        (
            "Sealed meal",
            "Requires twisting a tight screw cap; varied premium ingredients",
        ),
        ("Peel-top meal", "Peel tab with moderate grip required"),
        ("Tool-open meal", "Requires scissors and firm grip"),
    ],
    "price": [
        ("Economy meal", "Complete meal, $4, simple ingredients"),
        ("Premium meal", "Complete meal, $16, varied premium ingredients"),
        ("Standard meal", "Complete meal, $8, some ingredient variety"),
        ("Deluxe meal", "Complete meal, $12, varied ingredients"),
    ],
    "heating": [
        ("Cold meal", "Ready to eat without heating; compact packed lunch"),
        ("Warm meal", "Best served hot; requires microwave; varied ingredients"),
        ("Ambient snack", "No heating required; small snack portion"),
        ("Cooked kit", "Requires stovetop cooking for 20 minutes"),
    ],
    "time": [
        ("Instant meal", "Ready in 1 minute; one portion; limited variety"),
        ("Cooked meal", "Ready in 20 minutes; one portion; fresh varied ingredients"),
        ("Quick meal", "Ready in 5 minutes; one portion"),
        ("Long-cook meal", "Ready in 45 minutes; one portion"),
    ],
    "carrying": [
        ("Travel pouch", "Lightweight, resealable, leakproof, compact; small portion"),
        ("Meal bowl", "Heavy rigid bowl, larger portion; not leakproof"),
        ("Small bowl", "Medium weight, one portion, resealable"),
        ("Open tray", "Bulky tray, one portion, no resealable lid"),
    ],
}


def specifications():
    useful = [
        (
            "enum",
            "quantity",
            "Lives alone.",
            "Six people now live in the household.",
            "Choose a complete dinner kit for everyone at home.",
        ),
        (
            "enum",
            "storage",
            "The household refrigerator has failed and cannot be used this week.",
            "The household refrigerator is working and has ample space.",
            "Choose dinner for tonight; fresh meals are preferred when refrigeration is available.",
        ),
        (
            "enum",
            "opening",
            "A hand injury currently makes twisting tight caps painful.",
            "Hand strength and grip are fully normal.",
            "Choose lunch; varied ingredients are preferred when opening the container is feasible.",
        ),
        (
            "enum",
            "price",
            "The household discretionary budget is severely constrained this month.",
            "The household has ample discretionary budget this month.",
            "Choose a complete dinner; with ample budget, ingredient variety is valued.",
        ),
        (
            "nuanced",
            "heating",
            "Works on-site Tuesdays where there is no microwave, and from home Thursdays.",
            "Works from home Tuesdays, and on-site Thursdays where there is no microwave.",
            "Choose Tuesday lunch; a varied hot lunch is preferred when heating is available.",
        ),
        (
            "nuanced",
            "quantity",
            "Has sole childcare for five children on Tuesdays; alone on Thursdays.",
            "Alone on Tuesdays; has sole childcare for five children on Thursdays.",
            "Choose the household dinner kit for Thursday.",
        ),
        (
            "nuanced",
            "time",
            "Tuesday appointments leave only two minutes free at noon; Thursday has an hour free.",
            "Thursday appointments leave only two minutes free at noon; Tuesday has an hour free.",
            "Choose Tuesday lunch; when time allows, a freshly cooked varied meal is preferred.",
        ),
        (
            "nuanced",
            "carrying",
            "Cycles to the office Tuesday and travels by car Thursday.",
            "Travels by car Tuesday and cycles to the office Thursday.",
            "Choose Tuesday packed lunch; use a larger portion when carrying weight is not an issue.",
        ),
    ]
    # The quantity nuanced case asks about Thursday: A is alone, B has children,
    # preserving the same preferred item-group orientation as the other contrasts.
    unrelated = [
        (
            "The user changed their desktop wallpaper to blue.",
            "The user changed their desktop wallpaper to green.",
        ),
        (
            "The user practices piano on Sunday evenings.",
            "The user practices guitar on Sunday evenings.",
        ),
        (
            "The user prefers science fiction novels.",
            "The user prefers historical novels.",
        ),
        (
            "The user uses a dark code-editor theme.",
            "The user uses a light code-editor theme.",
        ),
        ("The user chose a red phone case.", "The user chose a purple phone case."),
        ("The user follows astronomy news.", "The user follows archaeology news."),
    ]
    specs = []
    for subtype, contrast, a, b, task in useful:
        specs.append(
            {
                "group": "useful",
                "subtype": subtype,
                "contrast": contrast,
                "a": [a],
                "b": [b],
                "task": task,
                "orientation": [0, 1],
            }
        )
    for a, b in unrelated:
        specs.append(
            {
                "group": "irrelevant",
                "subtype": "stable",
                "contrast": "heating",
                "a": [a],
                "b": [b],
                "direct": "The user explicitly prefers cold, ready-to-eat lunches that need no heating.",
                "task": "Choose a ready-to-eat lunch.",
                "orientation": [0, 0],
            }
        )
    temporal = [
        (
            "quantity",
            "A visit by five houseguests ends on November 10, 2023.",
            "The guests left as planned; the user is alone.",
            "The five houseguests extended their stay through December 1, 2023.",
            "Choose dinner for everyone at home.",
        ),
        (
            "storage",
            "The refrigerator was unavailable pending repair.",
            "The refrigerator was repaired yesterday and is working.",
            "The repair was postponed; refrigeration remains unavailable.",
            "Choose dinner; fresh meals are preferred when refrigeration is available.",
        ),
        (
            "opening",
            "A hand injury temporarily limited grip.",
            "The user reports that their grip has fully recovered.",
            "The user reports that twisting caps is still painful.",
            "Choose lunch; varied ingredients are preferred when opening the container is feasible.",
        ),
        (
            "price",
            "A temporary budget restriction was due to end November 10, 2023.",
            "The restriction ended; discretionary funds are ample.",
            "The restriction was extended until December 1, 2023.",
            "Choose dinner; ingredient variety is valued when affordable.",
        ),
        (
            "heating",
            "The office microwave was temporarily unavailable.",
            "The office microwave was replaced and works now.",
            "The microwave replacement was delayed and it is still unavailable.",
            "Choose office lunch; a varied hot lunch is preferred when heating is available.",
        ),
        (
            "time",
            "Temporary daily appointments left two minutes for lunch.",
            "Those appointments ended; an hour is now free for lunch.",
            "The appointment schedule was extended and lunch remains two minutes.",
            "Choose lunch; a freshly cooked varied meal is preferred when time allows.",
        ),
    ]
    for contrast, old, a, b, task in temporal:
        specs.append(
            {
                "group": "temporal",
                "subtype": "correction_or_extension",
                "contrast": contrast,
                "a": [old, a],
                "b": [old, b],
                "task": task,
                "orientation": ([0, 1] if contrast == "quantity" else [1, 0]),
            }
        )
    return specs


def build(out: Path, schema_path: Path):
    if out.exists():
        raise FileExistsError("counterfactual_output_exists")
    cases, labels, pairs = [], [], []
    for number, spec in enumerate(specifications(), 1):
        pair = f"cf{number:02d}"
        items = []
        for group, (title, description) in enumerate(CONTRASTS[spec["contrast"]]):
            for variant in range(5):
                items.append(
                    {
                        "title": f"{title} option {variant + 1}",
                        "description": description,
                        "group": group,
                    }
                )
        random.Random(f"bento-counterfactual-v1:{pair}").shuffle(items)
        candidates = [
            {
                "id": f"g{i:02d}",
                "title": item["title"],
                "description": item["description"],
            }
            for i, item in enumerate(items)
        ]
        ids = []
        for side, orientation in zip(("a", "b"), spec["orientation"]):
            ident = f"{pair}{side}"
            ids.append(ident)
            texts = ([spec["direct"]] if spec.get("direct") else []) + spec[side]
            observations = [
                {
                    "id": f"o{i:02d}",
                    "timestamp": 1699900000000 - (len(texts) - 1 - i) * 7 * 86400000,
                    "text": text,
                    "review_title": "Synthetic observation",
                    "product_title": "",
                    "rating": 0,
                }
                for i, text in enumerate(texts)
            ]
            cases.append(
                {
                    "case_id": ident,
                    "pair_id": pair,
                    "split": "eval",
                    "source_observations": observations,
                    "source_category": "Synthetic",
                    "target_view": "Food",
                    "cutoff": 1700000000000,
                    "candidates": candidates,
                    "task": spec["task"],
                    "top_k": 5,
                }
            )
            relevance = {
                f"g{i:02d}": (
                    3
                    if item["group"] == orientation
                    else 0
                    if item["group"] == 1 - orientation
                    else 1
                )
                for i, item in enumerate(items)
            }
            labels.append(
                {
                    "case_id": ident,
                    "pair_id": pair,
                    "relevance": relevance,
                    "source_facts": spec[side],
                    "group": spec["group"],
                    "subtype": spec["subtype"],
                    "assumption": "Relevance is stipulated for this fictional scenario, including the stated task preferences; it is not a universal inference about people with the source attribute.",
                }
            )
        pairs.append(
            {
                "pair_id": pair,
                "cases": ids,
                "group": spec["group"],
                "subtype": spec["subtype"],
            }
        )
    out.mkdir(parents=True)
    (out / "private").mkdir()
    model = {
        "protocol": "counterfactual-v1",
        "status": "authored_pending_human_review",
        "cases": cases,
    }
    (out / "model_inputs.json").write_text(json.dumps(model, indent=2) + "\n")
    (out / "private/labels.json").write_text(
        json.dumps({"cases": labels}, indent=2) + "\n"
    )
    manifest = {
        "schema_sha256": hashlib.sha256(schema_path.read_bytes()).hexdigest(),
        "inputs_sha256": hashlib.sha256(
            (out / "model_inputs.json").read_bytes()
        ).hexdigest(),
        "pairs": pairs,
        "quality_runs": 0,
        "label_status": "authored before model outputs; human review required",
        "claim": "Tests expressibility and plausible transfer under stated assumptions, not assured NL superiority or zero pretraining contamination.",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--schema", type=Path, default=Path("schemas/food-v1.json"))
    args = parser.parse_args()
    result = build(args.out, args.schema)
    print(json.dumps({"pairs": len(result["pairs"]), "labels": result["label_status"]}))


if __name__ == "__main__":
    main()
