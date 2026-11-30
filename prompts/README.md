# Model prompts

Each text file supplies the default instructions for one model call. The caller supplies the observations, view, or candidates as a separate payload.

| When | Files in execution order | What the model does |
| --- | --- | --- |
| A batch of observations arrives | [propose.txt](propose.txt) → [revise.txt](revise.txt) | Propose evidence-linked statements about the user. When related memory is retrieved, decide which statements to keep or update. See [Memory.update](../bento/gum.py). |
| The Builder refreshes a view | [direct.txt](direct.txt), [enum.txt](enum.txt), [cascade.txt](cascade.txt) → [audit.txt](audit.txt) | Render direct preferences. For a cross-domain fact, the enum path proposes a feature and action validated against the [Food schema](../schemas/food-v1.json). The NL path proposes text and asks the auditor to review the resulting view. See [construct_views](../bento/cascades.py). |
| The Ranker receives candidates | [features.txt](features.txt) → [rank.txt](rank.txt) | Identify candidate properties, then order the items using the supplied view. The experiment shares the candidate features across conditions. See [ranker.py](../bento/ranker.py). |
| The experiment evaluates disclosure | [attacker.txt](attacker.txt) | The original in-run attacker guesses private facts from its inputs. The separate [Gemini linkage prompt](linkage.txt) asks which of two candidate histories belongs to the person receiving a ranking. [Offline study code](../bento/eval/linkage/README.md). See [runner.py](../bento/eval/runner.py). |

[The inference client](../bento/inference.py) loads the file matching the stage name and applies response-format constraints. A research deployment can supply stage-specific prompt overrides, so reproducing a particular run also requires its effective prompt configuration.
