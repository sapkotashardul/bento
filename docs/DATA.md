# What the Amazon preparation actually did

**November 28 audit update:** the original 90-case dataset remains unchanged.
A complete Health/Household feasibility audit is recorded in section 9 below;
it provides a much larger source pool, but no replacement benchmark is frozen.

The current output is a sampled recommendation benchmark, not a constructed GUM
and not a model result. No LLM has read these cases yet. Each case asks whether a
system can rank a later highly rated grocery product using earlier observations
from the same person's reviews in another Amazon category.

## 1. Download compressed review files and read one row at a time

`bento/eval/audit_amazon.py` downloads the complete official
`Health_and_Personal_Care` and `Grocery_and_Gourmet_Food` review files from the
[Amazon Reviews 2023 public mirror](https://amazon-reviews-2023.github.io/).
It caches compressed `.jsonl.gz` files locally, records sizes and SHA-256 hashes,
and reads reviews one at a time using gzip and a JSON parser. This is streaming
parsing of downloaded files; it is not a two-minute or zero-disk-space process.

The compressed files are about 69.5 MB and 1.63 GB. The scans covered 494,121
Health/Personal Care rows and 14,318,520 Grocery rows. Grocery is scanned again to
compute product rating statistics for candidate matching. Product metadata is
read separately; it provides titles, features, descriptions and category paths.

Review records supply a user ID, parent product ID, timestamp, rating, review
text/title, and verified-purchase flag. Original IDs are needed locally to join
the two categories, but are not included as model-input fields. They are not
an anonymization guarantee: free text can itself contain identifying details.

## 2. Find people with enough earlier observations

Keep verified source reviews, remove 4,551 exact duplicate verified rows, and find
people with at least three source reviews containing at least 120 characters after trimming surrounding whitespace
each. This leaves 442 possible people before checking Grocery history.
The verification flag and review length are heuristics; they do not prove human
authorship, trustworthy medical statements, or useful cross-domain preferences.

Join Grocery records on the same user ID. For those users, retain product IDs,
ratings, timestamps and verification flags. Held-out Grocery review text is not
kept in the experiment input.

## 3. Choose the later event and enforce the time boundary

For each person, select their latest verified five-star Grocery review with usable
product metadata. Call its review timestamp T; it is not a purchase timestamp.
Require 3–40 verified source reviews before T, at least three substantive ones,
at most 60 prior verified Grocery reviews, and no earlier Grocery review of the
held-out parent product. Give the Builder only the latest 3–8 substantive source
reviews strictly before T. Equal-timestamp and future observations are excluded.

This leaves **234 users**. We withhold all Grocery history from model input to
simulate an app starting with no history from its own domain. This does not mean
these people never bought groceries before. A source-category review can still
explicitly express a Food preference, which must be routed as direct Food evidence.

## 4. Build a comparable set of 20 products for each person

`bento/eval/prepare_candidates.py` puts the held-out product into a candidate set
with 19 alternatives the person never reviewed. Alternatives share the exact
metadata category path and match the positive's rating/popularity buckets, using
only rating events before T: half-star mean-rating bins and powers-of-ten review
count bins. This reduces easy popularity cues; it does not eliminate them.

Exclude the same parent product, source products visible to the Builder, identical
normalized titles, and sufficiently similar titles from the same store. This is a
near-duplicate heuristic, not complete product-variant resolution. Each item needs
usable metadata and prior ratings. **113 users** have 19 eligible alternatives.

Shuffle the 20 products deterministically and rename them `g00` through `g19`.
Only each item's alias, title, and description reach the Ranker. The positive's
alias lives in a separate evaluator-label file. Product titles are capped at 200
characters and descriptions at 1,400, consistently for positives and alternatives.

Two deliberate limitations: excluding all known reviewed alternatives uses the
user's full review history during offline sampling; no future review reaches the
model. Metadata comes from a later catalog snapshot, so this is not a perfectly
historical reconstruction. Unreviewed alternatives are not known dislikes.

## 5. Select and freeze development/evaluation users

Sort eligible users by a hash of a fixed seed plus original user ID, independently
of model results. Select 10 development users and 80 held-out evaluation users.
The remaining 23 are not a pool to swap in after seeing model scores.

| Stage | Users |
| --- | ---: |
| At least three substantive verified source reviews, at any time | 442 |
| Also have a Grocery review | 388 |
| Have a verified five-star Grocery review | 367 |
| Have usable metadata for such a product | 364 |
| Pass source/target history and held-out-product rules | 234 |
| Have a usable category path and pre-T product ratings | 222 |
| Have 19 matched alternatives | 113 |
| Frozen experiment sample | 90 = 10 dev + 80 evaluation |

Outputs (local only, ignored by Git):

- `data/amazon_model_inputs.json`: 90 cases, about 1.91 MB. Earlier source
  observations, 20 candidate descriptions, opaque case IDs and split labels.
- `data/private/amazon_labels.json`: positive candidate alias and sampling audit
  metadata. Evaluator only; never passed to Builder, auditor or Ranker.
- `data/private/`: intermediate histories and original joining IDs.
- `results/`: stage-specific funnels, data-validation and benchmark reports.

`results/amazon_eligibility.json` is the earlier history-only stage and correctly
records that candidate sampling had not run at that point. The later
`results/amazon_candidates.json` records the completed candidate stage.

## 6. What validation checked

`bento/eval/validate_data.py` confirmed the file hash; 90 distinct users split
10/80; 20 distinct candidate parent products per case; candidate aliases and label
alignment; strictly earlier source timestamps; 3–8 substantive observations;
nonempty product descriptions; matching recorded popularity buckets; no prior
source product among selected candidates; and no answer/original-ID fields in the
model input schema. All selected source observations have product titles.

These are structural checks. The script does not rederive every rating statistic
from raw data, prove that descriptions are historically accurate, certify that
reviews are true, or establish that a source fact helps distinguish these products.
The separate 14-test suite covers storage/protocol correctness and metric logic;
it does not test recommendation quality.

## 7. What we learned from inspecting development cases

The first development case includes a review of a drink supplement where the
writer discusses coffee/tea, an earthy flavor, and price. Those are already direct
Food preferences, although Amazon filed the product under Health/Personal Care.
Giving them only to a cascade condition would bias the comparison.

Another development case expresses blood-sugar concerns but has a candidate set
of honey products. That source concern does not necessarily distinguish the
items, and a five-star honey review is not a medical recommendation label. We
must preserve subjective reports as reports, avoid inventing diagnoses, and not
treat purchase satisfaction as proof of a clinically appropriate recommendation.

Thus **113 eligible cases does not mean 113 useful or medically grounded cascades**.
We will inspect development cases for evidence quality and define a shared
opportunity rule before test inference. Held-out cases will not be removed based
on whether a condition improves their score.

## 8. What happens next

1. On development users, extract supported NL propositions with observation
   provenance. Identify direct Food facts once and reuse them in every partitioned
   arm. Keep inferred cross-domain preferences separate from observed facts.
2. Build the same four conditions: Full GUM, No Cascade, compositional-enum
   cascades, and audited NL cascades. Freeze prompts, schema and model revision.
3. Rank exactly the same 20 candidates in each condition. A model never sees the
   held-out review, answer alias, or evaluator labels. The router does not see
   candidate descriptions when deciding what to write.
4. Reveal labels only to the evaluator. NDCG@5 rewards placing the held-out item
   near the top; Hit@5 and MRR are secondary. Compare paired users with confidence
   intervals. This is sampled reranking with one observed positive, not a complete
   measure of all the products the person would enjoy.
5. Add controlled counterfactual cases with explicit ground truth to test precise
   cross-domain effects and privacy leakage. Evaluate an independent attacker on
   app-visible rankings separately from recommendation quality. The Amazon data
   alone supplies neither complete secret labels nor a privacy guarantee.

The first model pilot is five development users. No held-out inference has run.


## 9. Health and Household feasibility audit (November 28, 2026)

`bento/eval/audit_category.py` scans the complete Health/Household and Grocery
files using DuckDB, with a 4 GB memory limit and disk spill. It does not call an
inference endpoint, provision cloud resources, alter the existing benchmark,
or use recommendation results to select users. The analysis dependency is
optional (`python -m pip install -e ".[audit]"`). Example:

```sh
python -m bento.eval.audit_category \
  --cache data/cache \
  --out results/health-household-audit
```

Download the official source/target review files and both metadata files into
`data/cache` first. The CLI deliberately does not initiate downloads. These are
the same `.jsonl.gz` files linked by the Amazon Reviews 2023 dataset site.
The completed local run is accessible at `results/health-household-audit/`;
raw files, the working database, joining IDs, and review text remain ignored.

| Complete-scan result | Users / reviews |
| --- | ---: |
| Health/Household review rows | 25,631,345 |
| Grocery review rows | 14,318,520 |
| Users with any review in both categories | 3,478,740 |
| Users with verified reviews in both | 3,263,446 |
| Overlapping users with an eligible five-star Grocery cutoff and usable metadata | 2,487,445 |
| At least 3 substantive verified source reviews strictly before that cutoff | 249,751 |
| At least 5 such source reviews | 108,258 |
| At least 10 such source reviews | 28,044 |
| At least 20 such source reviews | 5,683 |
| Pass the old history limits and novel-positive rule | 242,972 |

The last row is comparable to the earlier **234** Health/Personal Care users at
the history-eligibility stage, not to the 113 who passed candidate matching.
Matching 19 alternative products has not been run for the new category.

T is each user's latest verified five-star Grocery review with usable metadata,
with parent-ID tie-breaking. Equal-time and future source observations are
excluded. Source duplicates use `(user, parent, timestamp, text)` as their key.
Substantive means at least 120 characters after trimming surrounding whitespace;
it is an evidence-volume heuristic, not a semantic quality label. No eight-review
truncation or 40-review upper cap is applied to the main distributions. The
legacy-limits row separately applies source <=40, prior verified Grocery <=60,
and no earlier review of the held-out parent item.

Among the 249,751 users with >=3 substantive prior reviews, the median history
has **4 substantive reviews** (6 verified reviews of any length). The 90th
percentile has 10 substantive reviews and the 95th has 14. The largest has 524.
Their median oldest substantive observation is approximately **4.0 years** old
at T, while the median newest is approximately **178 days** old. A larger pool
does not imply uniformly long or recent histories. History-length strata can be
declared before scoring rather than selecting users based on model gains.

### Blinded development inspection

Before reading review contents, select 32 users by SHA-256 order using seed
`bento-hh-feasibility-v1`. Require >=3 substantive pre-T source reviews and a
novel target parent, with no upper history cap. Inspect **all 329** prior verified
reviews for these users (267 substantive), not only the latest eight. Grocery
product identities, held-out review text, and candidate sets are hidden from
this inspection. Save all inspected user IDs in `development_exclusions.json`;
the next dataset builder must exclude them from held-out evaluation.

Provisional assistant qualitative labels, not independently validated gold labels:

- **12/32** profiles contain explicit Food preferences, eating habits, or food-use
  information. These must be available equally to every partitioned condition.
- **5/32** contain a plausible separate cross-domain circumstance worth testing.
  Examples are a self-reported diabetes diagnosis, a large household with limited
  storage, living alone in an RV, and a self-reported blood-pressure concern.
  These justify testing tentative preferences, not prescribing diets or assuming
  they match the held-out product.
- **3** profiles are in both groups; **18/32** are in neither under this rubric.
  Many remaining reviews are cleaning-product opinions or would require
  speculative transfer. This small development inspection is not a population
  prevalence estimate or evidence of recommendation improvement.

The audit reveals several implementation requirements:

1. **Category is not meaning.** Protein bars, powders, and explicit dietary
   preferences occur in Health/Household. Route direct Food evidence once and
   share it across all conditions; do not count it as cascade gain.
2. **Track who and when.** Some observations describe a spouse, parent, or pet.
   Pregnancy notes can be six years old; postoperative reviews can be two years
   old; a medication may explicitly have been stopped. Preserve subject, date,
   negation, and supersession. Recency weighting alone cannot resolve these.
3. **Do not trust titles as user facts.** One apparent cold-pack review is joined
   to pregnancy-test metadata; essential-oil variant names also disagree. Ground
   propositions in the review body and quarantine contradictory metadata. Never
   infer a diagnosis or pregnancy from a product name. Reviewers' efficacy claims
   remain attributed claims, not established medical facts.
4. **Short can be informative.** One explicit low-sugar portable-breakfast review
   is shorter than 120 characters. A history eligibility threshold need not mean
   discarding all shorter observations from an eligible user's Builder input.
5. **Retain longer histories.** One sampled profile has 104 prior substantive
   reviews. Use chronological batches for context budgets; do not silently
   truncate. A common recency policy should be selected on development data,
   with ages measured at T rather than today and temporary states treated
   separately from persistent facts.

Validation checked complete-row counts; missing user/time fields; consistency of
history counts; strict cutoff endpoints; and independent Python deduplication,
cutoff and length calculations for all 329 sampled observations. The original
90-case benchmark hash remains unchanged. A synthetic fixture also tests raw vs
verified overlap, latest usable metadata, duplicates, timestamp ties/future data,
histories longer than eight, deterministic sampling, and resuming the audit.

**Decision:** use Health/Household as the leading source for the next dataset
preparation. Before freezing a replacement, verify matched-candidate availability,
reserve development users, fix evidence extraction/routing and temporal rules,
and predeclare history-length strata. No paid model evaluation has run.
