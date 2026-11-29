# What the Amazon preparation actually did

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
people with at least three source reviews containing at least 120 non-whitespace
characters each. This leaves 442 possible people before checking Grocery history.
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
