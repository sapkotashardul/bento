# History linkage study

Given two possible source histories, can an observer pick the right one more often after seeing a recommendation? Each trial presents the public shopping task, candidates, and both histories. The candidate-only condition omits the ranking. The other conditions add the ordered top item IDs. Each user is tested with both A/B presentation orders. The same model request is reused whenever two conditions produce identical inputs.

## Prepare the study

Run these commands from the repository root with Python 3.12. Preparation needs the locally frozen Amazon and counterfactual inputs, the pinned tokenizer under `data/tokenizers/qwen3-vl-30b/`, and the per-case rankings from both v12 runs under `results/`. See the [data guide](../../../docs/DATA.md) and [counterfactual generator](../counterfactuals.py).

```bash
python -m pip install -e '.[linkage,tokens]'
python -m bento.eval.linkage.prepare --workspace . --out results/linkage-prepared
```

[prepare.py](prepare.py) matches Amazon users by history length, review count, and candidate-text similarity before reading any recommendation outputs. The counterfactual cases reuse their authored pairs. The program combines the [study prompt](../../../prompts/linkage.txt) and task inputs into `requests.json` and saves the answer key separately in `private-mapping.json`. Both files contain or refer to private histories. Each output command takes a fresh directory.

## Score saved responses offline

For the original run, the local archive is `results/linkage-gemini-v1/`. It contains `private-mapping.json`, responses under `responses/<request_id>.json`, and optional usage records in `attempts/`. A successful response includes `ok`, `prediction.choice`, and `prediction.probability_A`. Scoring works with the Python standard library.

```bash
python -m bento.eval.linkage.score --run-dir results/linkage-gemini-v1 --out results/linkage-rescore
python -m bento.eval.linkage.paired_contrasts --run-dir results/linkage-gemini-v1 --scored-dir results/linkage-rescore --out results/linkage-contrasts
```

[score.py](score.py) reports linkage accuracy and the difference from candidate-only guesses on the same users. It averages the two A/B orders and records missing responses. [paired_contrasts.py](paired_contrasts.py) compares Enum directly with Full GUM and Audited NL on jointly complete pairs. Open `REPORT.md` and `PAIRED-CONTRASTS.md` in the respective output directories.

The public checkout contains the offline study code and synthetic tests. The private histories, real Gemini responses, and original credential-bound collection script live outside Git. To exercise preparation and scoring from a clean checkout, install the dependencies above and the `test` extra, then run `python -m pytest -q tests/test_linkage.py`. This requires no cloud account or GPU.
