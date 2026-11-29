# Amazon Reviews 2023 Evaluation Data

Bento's real-world recommendation benchmark evaluates cross-domain personalization using [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/). Each case tests whether a user model built from earlier reviews in a health/household category can rank a later verified five-star grocery product among 19 comparable alternatives from the same product category.

Raw reviews, frozen model inputs (`data/amazon_model_inputs.json`), evaluator labels (`data/private/amazon_labels.json`), and intermediate artifacts stay local and are excluded from Git.

## 1. Chronological Split and User Eligibility

For each overlapping user between the source category and `Grocery_and_Gourmet_Food`:

1. **Deduplication & verification:** Keep `verified_purchase == True` source reviews and deduplicate exact repeats on `(user_id, parent_asin, timestamp, text)`.
2. **Held-out cutoff ($T$):** Select the user's latest verified five-star Grocery review whose product metadata includes a title and non-empty features or description. $T$ is the review timestamp (not purchase time).
3. **Strict temporal boundary:** Keep only source observations with `timestamp < T` (excluding ties and future records). Require no earlier Grocery review of the held-out `parent_asin`.
4. **Simulated cold-start:** Prior Grocery reviews are withheld from model inputs to isolate cross-domain transfer. Any direct `Food` preference explicitly expressed inside a source-category review is routed to the `Food` partition across all partitioned conditions, including `No Cascade`.
5. **Deterministic split:** Eligible users are ordered by `SHA-256(seed || ":" || user_id)` independently of model behavior and split into disjoint `dev` and `eval` sets.

## 2. Comparable Candidate Sampling

`bento/eval/prepare_candidates.py` constructs a 20-item reranking set (`g00`–`g19`) for each eligible user:

- **Exact category match:** Alternatives are drawn from `Grocery_and_Gourmet_Food` products sharing the exact metadata category path as the held-out positive item.
- **Pre-$T$ popularity and rating matching:** Using only Grocery review records strictly before $T$, alternatives must match the positive item's half-star mean-rating bin (`floor(2 * mean)`) and order-of-magnitude review-count bin (`floor(log10(count))`).
- **Exclusions & deduplication:** Exclude the positive item's `parent_asin`, any product reviewed by the user at any observed time (including after the cutoff), any product appearing in their source observations, identical normalized titles, and same-store titles with sequence similarity `> 0.85`. This future-existence exclusion is an offline sampling restriction, never a model input.
- **Clean ranker inputs:** Candidate sets are deterministically shuffled and stripped to `{id, title, description}` (titles capped at 200 chars, descriptions at 1,400 chars). Evaluator labels and original ASINs/user IDs are stored separately under `data/private/`.

## 3. Initial Benchmark: `Health_and_Personal_Care` → `Grocery_and_Gourmet_Food`

`audit_amazon.py` scanned the complete `Health_and_Personal_Care` (`494,121` rows, `69.5 MB`) and `Grocery_and_Gourmet_Food` (`14,318,520` rows, `1.63 GB`) review files with history limits `3..40` verified source reviews (`>= 3` substantive reviews of `>= 120` chars) and `<= 60` prior verified Grocery reviews:

| Filtering Stage | Users |
| :--- | ---: |
| `>= 3` substantive verified source reviews (any time) | 442 |
| Overlap with Grocery reviews | 388 |
| Verified 5-star Grocery review | 367 |
| Usable positive product metadata | 364 |
| Pass pre-$T$ history limits and novel-positive check | 234 |
| Usable leaf category path and pre-$T$ product ratings | 222 |
| `>= 19` matched comparable alternatives | 113 |
| Frozen sample (`10 dev` + `80 eval`) | 90 |

`bento/eval/validate_data.py` verifies the frozen `data/amazon_model_inputs.json` (`1.91 MB`) for hash integrity, unique users/products, strict `timestamp < T` ordering, bucket alignment, and separation of evaluator labels.

## 4. Full-Category Audit: `Health_and_Household` → `Grocery_and_Gourmet_Food`

Because `Health_and_Personal_Care` yields short histories (median 3 prior reviews per user), `bento/eval/audit_category.py` audited the larger `Health_and_Household` category using DuckDB:

| Complete-Scan Metric | Count |
| :--- | ---: |
| `Health_and_Household` review rows | 25,631,345 |
| `Grocery_and_Gourmet_Food` review rows | 14,318,520 |
| Users reviewing in both categories | 3,478,740 |
| Users with verified reviews in both | 3,263,446 |
| Eligible 5-star Grocery cutoff with usable metadata | 2,487,445 |
| `>= 3` substantive verified source reviews before $T$ | 249,751 |
| `>= 5` substantive verified source reviews before $T$ | 108,258 |
| `>= 10` substantive verified source reviews before $T$ | 28,044 |
| `>= 20` substantive verified source reviews before $T$ | 5,683 |
| Pass legacy history limits (`<= 40` source, `<= 60` Grocery) + novel positive | 242,972 |

Among the `249,751` users with `>= 3` substantive prior reviews, the median history has 4 substantive reviews (6 total verified), p90 has 10, and p95 has 14, with a median oldest review age of ~4.0 years and median newest age of ~178 days relative to $T$.

A blind inspection of 32 hashed development users (`329` prior reviews, Grocery outcomes hidden; IDs saved in `development_exclusions.json` so they are excluded from future held-out evaluation) surfaced four design requirements for the Builder:

1. **Domain vs. Amazon category:** Direct food/beverage preferences frequently appear inside `Health_and_Household` reviews and must be routed directly to `Food` across all partitioned conditions.
2. **Subject and temporal scope:** Reviews often refer to a spouse, parent, or pet, and temporary conditions (e.g., pregnancy or post-op recovery) can be years old at $T$. The Builder needs explicit subject and ongoing-vs-temporary tracking rather than raw recency decay alone.
3. **Ground facts in review text, not product titles:** Some Amazon listings suffer from catalog/variant mismatches (e.g., a cold-pack review linked to pregnancy-test metadata). Propositions must be grounded in the review body, ignoring contradictory titles.
4. **Retain complete histories for eligible users:** Useful preferences also appear in reviews under 120 characters; length thresholds should filter user eligibility, not discard shorter pre-$T$ observations from an eligible user's timeline.

## 5. Commands

The completed 2026-11-28 preparation used both `--min-substantive 8` and `--min-substantive 10`, retained short reviews, and imposed no observation truncation. Versioned outputs and final funnel counts are in [EXECUTION.md](EXECUTION.md). The ten-review floor was selected on feasibility before recommendation results.

```bash
# Run the DuckDB Health_and_Household audit (requires pre-downloaded files in data/cache/)
.venv/bin/python -m bento.eval.audit_category \
  --cache data/cache \
  --out results/health-household-audit

# Prepare and validate 20-item comparable candidates from the DuckDB audit
.venv/bin/python -m bento.eval.prepare_candidates \
  --duckdb results/health-household-audit/audit.duckdb \
  --exclude-users results/health-household-audit/development_exclusions.json \
  --cache data/cache \
  --data-dir data/health_household \
  --results-dir results/health_household
.venv/bin/python -m bento.eval.validate_data \
  --data-dir data/health_household \
  --results-dir results/health_household

# Legacy Health_and_Personal_Care pipeline (in-memory streaming for small categories)
.venv/bin/python -m bento.eval.audit_amazon --substantive-only --max-observations 8
.venv/bin/python -m bento.eval.prepare_candidates
.venv/bin/python -m bento.eval.validate_data
```

## 6. Known Limitations

The versioned Health and Household pipeline excludes alternatives reviewed by the user at any observed time, including after the prediction cutoff. This is an offline candidate-selection restriction, not an as-of availability claim. Future review text and outcomes never enter Builder or Ranker prompts. It differs from excluding only prior interactions and must be reported with results.

For eligible users the v2 validator compares the entire ordered nonempty history against the exported source history, including reviews shorter than the substantive threshold. Candidate preparation refuses to overwrite an existing benchmark. Schema/prompt selection must use development users only; the 32 previously inspected audit users remain excluded from held-out selection.

- **Unobserved alternatives:** The 19 sampled alternatives are products the user did not review, not verified dislikes.
- **Historical snapshots:** Review timestamps do not equal purchase dates, and product titles/descriptions come from the 2023 catalog snapshot rather than an as-of historical catalog.
- **Heuristic filters:** `verified_purchase` and length thresholds reduce noise and prolific-reviewer skew, but do not guarantee ground-truth relevance or human authorship.
- **Sampled reranking:** Evaluating 1 held-out positive among 19 comparable items measures sampled reranking rather than whole-catalog retrieval, and is paired with a controlled counterfactual suite for explicit privacy-leakage testing.
