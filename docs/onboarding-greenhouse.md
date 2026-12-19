# RankLLM: Pointwise Reranking with Greenhouse

This lesson introduces Greenhouse reranking with Gaggle.
You'll run the rerankers and pretrained backbones, then reproduce BM25 → Gaggle results on TREC DL19 and TREC-COVID.

The [previous lesson](onboarding-first.md) introduced first-token reranking with FirstMistral.
The entire sequence of lessons can be found in the [Castorini onboarding guide](https://github.com/castorini/onboarding/).

**Learning outcomes** for this lesson:

- Run the Gaggle rerankers and pretrained backbones on Modal.
- Reproduce Gaggle reranking results on TREC DL19 and TREC-COVID.

## Setting Up the Environment on Modal

Clone the repo and configure a [Modal](https://modal.com/docs/guide/getting-started) profile for your own workspace:

```bash
git clone https://github.com/castorini/rank_llm.git
cd rank_llm
uvx --from modal modal setup
uvx --from modal modal profile list
export MODAL_PROFILE=your-modal-profile
```

Replace `your-modal-profile` with the name shown by `profile list`. Run the commands below from the repo root. Modal builds the image in `scripts/modal_gaggle.py` with Python 3.12, Java 21, PyTorch 2.9.1, Transformers 5.16.1, and `rank_llm`.

## Reranking with Gaggle

Start with a query and two passages:

```bash
cat > /tmp/gaggle-input.json <<'JSON'
{"query":"what are the symptoms of iron deficiency anemia?","candidates":["Iron deficiency anemia causes fatigue and pale skin.","Iron is a metal used in construction."]}
JSON

uvx --from modal modal run scripts/modal_gaggle.py --input-path /tmp/gaggle-input.json
```

This uses the soup checkpoint. To try the four individual runs, pass each model ID:

```bash
for model in \
  castorini/gaggle-reranker-run1-20260926 \
  castorini/gaggle-reranker-run2-20261004 \
  castorini/gaggle-reranker-run3-20261002 \
  castorini/gaggle-reranker-run4-20261005; do
  uvx --from modal modal run scripts/modal_gaggle.py \
    --input-path /tmp/gaggle-input.json --model-path "$model"
done
```

These were the scores on an A100:

| Model | Anemia passage | Metal passage |
|---|---:|---:|
| Soup | 22.976 | 14.265 |
| Run 1 | 21.429 | 12.668 |
| Run 2 | 21.634 | 12.868 |
| Run 3 | 23.933 | 15.350 |
| Run 4 | 24.724 | 16.184 |

These results agree with the results on the Hugging Face model card.

## Running the Pretrained Backbones

The backbone script just scores continuations.

```bash
cat > /tmp/gaggle-backbone-input.json <<'JSON'
{"prompt":"The capital of France is","continuations":[" Paris"," Berlin"]}
JSON

uvx --from modal modal run scripts/modal_gaggle_backbone.py \
  --input-path /tmp/gaggle-backbone-input.json
uvx --from modal modal run scripts/modal_gaggle_backbone.py \
  --input-path /tmp/gaggle-backbone-input.json \
  --model castorini/gaggle-nanochat-pretrained-climbmix-bidirectional-20260929
```

The first command uses the [causal backbone](https://huggingface.co/castorini/gaggle-nanochat-pretrained-climbmix-20260924); the second uses the [bidirectional backbone](https://huggingface.co/castorini/gaggle-nanochat-pretrained-climbmix-bidirectional-20260929). Both assign a higher log probability to ` Paris`:

| Backbone | ` Paris` | ` Berlin` |
|---|---:|---:|
| Causal | -0.99846 | -7.73540 |
| Bidirectional | -0.52638 | -12.86721 |

## Reproducing the Reranking Results

For an end-to-end run, retrieve 100 BM25 passages per query, rerank them with the soup checkpoint, and evaluate nDCG@10. Open a shell in the Modal image:

```bash
uvx --from modal modal shell scripts/modal_gaggle.py::rerank
```

Inside that shell, run:

```bash
python - <<'PY'
from rank_llm.evaluation.trec_eval import EvalFunction
from rank_llm.rerank.reranker import Reranker
from rank_llm.retrieve.pyserini_retriever import PyseriniRetriever
from rank_llm.retrieve.retrieval_method import RetrievalMethod
from rank_llm.retrieve.topics_dict import TOPICS

model = Reranker(Reranker.create_model_coordinator(
    "castorini/gaggle-reranker-20261005", None, False,
    device="cuda", batch_size=16,
))
for dataset in ("dl19", "covid"):
    requests = PyseriniRetriever(dataset, RetrievalMethod.BM25).retrieve(k=100)
    results = model.rerank_batch(requests, rank_end=100)
    print(dataset, EvalFunction.from_results(results, TOPICS[dataset]))
PY
```

The reproduced scores should agree with the [reported Greenhouse results](https://github.com/castorini/rank_llm/pull/463#issuecomment-6274605647):

| Collection | Queries | Reported nDCG@10 |
|---|---:|---:|
| DL19 | 43 | 0.757 |
| TREC-COVID | 50 | 0.859 |

## Adding to the Reproduction Log

Record your scores and add an entry to the "Reproduction Log" at the bottom of this page.

Add your `ndcg_cut_10` scores for DL19 and TREC-COVID to the tables below (under "Observed Scores").
For each score, if it is present in the table, increase its frequency by 1.
If your score is not already present, add a new row (in descending order of score) to the corresponding table with frequency 1.

Then add a log entry:

+ Follow the same format as the existing entries:
  Use the commit you checked out for this lesson, which must be on RankLLM's `main` branch.
  Link to `castorini/rank_llm`, using the full commit hash in the URL and its first seven hexadecimal characters as the link text.
+ Provide details about your setup in the description of your pull request (e.g., Colab or Modal, operating system, environment and configuration, etc.).
+ Provide some indication of success (e.g., everything worked) or document issues you encountered. Report your scores.
+ Confirm that your new entry is chronologically sorted in ascending order by reproduction date (oldest first).
+ Include additional edits in the pull request if you think this lesson can be improved (e.g., you caught a typo).
+ Make sure that your diffs are clean.
  Unless you have explicitly modified the lesson (per above), your diff for each page should contain only your new log entry and modifications to the observed score table, nothing else.

Do _not_ send a separate pull request for each lesson in the onboarding path; instead, send a single pull request for all edits.
If you have any questions, look at previous pull requests for examples.

## Reproduction Log[*](https://github.com/castorini/pyserini/blob/master/docs/reproducibility.md)

### Observed Scores

| Gaggle DL19 | Frequency |
|-------------|-----------|
| 0.7561      | 1         |
| 0.7560      | 2         |
| 0.7552      | 2         |
| 0.7541      | 2         |

| Gaggle TREC-COVID | Frequency |
|-------------------|-----------|
| 0.8564            | 3         |
| 0.8563            | 2         |
| 0.8561            | 2         |

### Entries

+ Results reproduced by [@MankyDanky](https://github.com/MankyDanky) on 2026-10-19 using a Modal A100.
+ Results reproduced by [@tanvirsarao](https://github.com/tanvirsarao) on 2026-11-20 using a Modal A100.
+ Results reproduced by [@ErfanMohammdpour](https://github.com/ErfanMohammdpour) on 2026-12-14 (commit [`a345f4a`](https://github.com/castorini/rank_llm/commit/a345f4ad750c81ce4d9cfc498949b97203c1999b))
+ Results reproduced by [@Anushagarg25](https://github.com/Anushagarg25) on 2026-12-16 (commit [`a345f4a`](https://github.com/castorini/rank_llm/commit/a345f4ad750c81ce4d9cfc498949b97203c1999b))
+ Results reproduced by [@nahid2003131](https://github.com/nahid2003131) on 2026-12-17 (commit [`13f3bca`](https://github.com/castorini/rank_llm/commit/13f3bcae16a91ab630b8f7a08f4da674812a53fd))
+ Results reproduced by [@karanverma](https://github.com/karanverma) on 2026-12-17 (commit [`13f3bca`](https://github.com/castorini/rank_llm/commit/13f3bcae16a91ab630b8f7a08f4da674812a53fd))
+ Results reproduced by [@MuhammadBilalKhan267](https://github.com/MuhammadBilalKhan267) on 2026-12-17 (commit [`4c72d2a`](https://github.com/castorini/rank_llm/commit/4c72d2a6d9eb4cb989a0249e776a84e8dffdb62d))
