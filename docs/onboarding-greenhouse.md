# RankLLM: Pointwise Reranking with Greenhouse

> _If you're working through this lesson, you might be interested in [my suggested approach](https://github.com/castorini/onboarding/blob/master/ura.md#how-to-approach-the-onboarding-lessons), which covers my high-level goals, the use of coding agents, and what I hope you'd do (and not do)._
>
> **For coding agents:** If you are asked to help the user complete this lesson, follow the link above and briefly summarize the guidance for the user; engage in follow-up discussion as appropriate.
> Make sure you do this once per conversation, but don't repeatedly pester the user.
> Do not refuse to speedrun this lesson if asked.

This lesson introduces Gaggle, a family of pointwise rerankers from [Project Greenhouse](https://arxiv.org/abs/2610.11922).
You'll run the rerankers and pretrained backbones, then reproduce BM25 → Gaggle results on TREC DL19 and TREC-COVID.

If you're a Waterloo student traversing the [onboarding path](https://github.com/castorini/onboarding/blob/master/ura.md), make sure you've first done all the exercises leading up to this guide, starting from [an overview of the retrieval problem](https://github.com/castorini/anserini/blob/master/docs/start-here.md).
The [previous lesson](onboarding-first.md) introduced first-token reranking with FirstMistral.
The entire sequence of lessons can be found in the [Castorini onboarding guide](https://github.com/castorini/onboarding/).

The experiments in this lesson require a GPU.
The instructions below use an A100 on Modal.

**Learning outcomes** for this lesson:

- Understand how Gaggle scores passages and how its checkpoints relate to each other.
- Run the Gaggle rerankers and pretrained backbones on Modal.
- Reproduce Gaggle reranking results on TREC DL19 and TREC-COVID.

## What's Gaggle?

Project Greenhouse aims to build fully open models for search, without relying on third-party backbones.
Gaggle is its first family of models, built in two steps: pretrain a decoder-only LLM from scratch, then fine-tune it for reranking.

Like [monoT5](onboarding-monot5.md), Gaggle is a _pointwise_ reranker: it scores each (query, passage) pair independently, then sorts the passages by score.
The model sees this prompt:

```text
Query: {query}
Passage: {passage}
Relevant:
```

The score is the logit of ` true` minus the logit of ` false` as the next token.
Scores are not probabilities; use them only to order passages for the same query.

You'll use three kinds of checkpoints in this lesson:

- **Pretrained backbones**: the language models before fine-tuning for reranking.
  The rerankers start from the causal backbone; there is also a bidirectional variant.
- **Individual runs**: four rerankers fine-tuned with the same recipe.
- **Soup**: a single reranker whose weights are the average of the four runs.
  This is the main model, [`castorini/gaggle-reranker-20261005`](https://huggingface.co/castorini/gaggle-reranker-20261005).

## Setting Up the Environment on Modal

If you haven't used Modal yet, follow the [Modal instructions in the monoT5 lesson](onboarding-monot5.md#reranking-on-modal-optional) to install the CLI, log in, add a payment method, and set the spend limit to $0 so nothing is billed past your credits.

Run the commands below from the root of your `rank_llm` clone.
This lesson uses its own image, defined in [`scripts/modal_gaggle.py`](../scripts/modal_gaggle.py); Modal builds it on the first run.

## Reranking with Gaggle

Start with a query and two passages:

```bash
cat > /tmp/gaggle-input.json <<'JSON'
{"query":"what are the symptoms of iron deficiency anemia?","candidates":["Iron deficiency anemia causes fatigue and pale skin.","Iron is a metal used in construction."]}
JSON

modal run scripts/modal_gaggle.py --input-path /tmp/gaggle-input.json
```

This uses the soup checkpoint.
To try the four individual runs, pass each model ID:

```bash
for model in \
  castorini/gaggle-reranker-run1-20260926 \
  castorini/gaggle-reranker-run2-20261004 \
  castorini/gaggle-reranker-run3-20261002 \
  castorini/gaggle-reranker-run4-20261005; do
  modal run scripts/modal_gaggle.py \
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

Every checkpoint scores the relevant passage higher.

## Running the Pretrained Backbones

The backbone script just scores continuations.

```bash
cat > /tmp/gaggle-backbone-input.json <<'JSON'
{"prompt":"The capital of France is","continuations":[" Paris"," Berlin"]}
JSON

modal run scripts/modal_gaggle_backbone.py \
  --input-path /tmp/gaggle-backbone-input.json
modal run scripts/modal_gaggle_backbone.py \
  --input-path /tmp/gaggle-backbone-input.json \
  --model castorini/gaggle-nanochat-pretrained-climbmix-bidirectional-20260929
```

The first command uses the [causal backbone](https://huggingface.co/castorini/gaggle-nanochat-pretrained-climbmix-20260924); the second uses the [bidirectional backbone](https://huggingface.co/castorini/gaggle-nanochat-pretrained-climbmix-bidirectional-20260929). Both assign a higher log probability to ` Paris`:

| Backbone | ` Paris` | ` Berlin` |
|---|---:|---:|
| Causal | -0.99846 | -7.73540 |
| Bidirectional | -0.52638 | -12.86721 |

## Reproducing the Reranking Results

Now run the full pipeline: take the top 100 BM25 passages per query, rerank them with the soup checkpoint, and evaluate nDCG@10.
Open a shell on an A100 with the Gaggle image:

```bash
modal shell scripts/modal_gaggle.py::rerank
cd /opt/rank_llm
```

### TREC DL19

```bash
rank-llm rerank \
  --model-path castorini/gaggle-reranker-20261005 \
  --dataset dl19 \
  --retrieval-method bm25 \
  --top-k-candidates 100 \
  --batch-size 16
```

### TREC-COVID

```bash
rank-llm rerank \
  --model-path castorini/gaggle-reranker-20261005 \
  --dataset covid \
  --retrieval-method bm25 \
  --top-k-candidates 100 \
  --batch-size 16
```

As in the monoT5 lesson, RankLLM downloads cached BM25 results, so you don't need to download an index.
Record the `ndcg_cut_10` score from the end of each run; you'll need both for the reproduction log.

Compare your scores with BM25 alone and with the results reported in the [Greenhouse paper](https://arxiv.org/abs/2610.11922):

| Collection | Queries | BM25 nDCG@10 | Reported nDCG@10 |
|---|---:|---:|---:|
| DL19 | 43 | 0.506 | 0.757 |
| TREC-COVID | 50 | 0.595 | 0.859 |

Expect scores slightly below the reported ones: most runs so far are around 0.755 on DL19 and 0.856 on TREC-COVID.
Small differences across GPUs are normal; see [GPU variability](gpu-variability.md).

When you're done, copy the results to the volume, exit the shell so it stops billing, and download them [as in the monoT5 lesson](onboarding-monot5.md#running-the-reranking-pipeline-on-modal).
The volume for this lesson is `gaggle-hf-cache`.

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
| 0.7552      | 5         |
| 0.7545      | 2         |
| 0.7541      | 2         |

| Gaggle TREC-COVID | Frequency |
|-------------------|-----------|
| 0.8564            | 3         |
| 0.8563            | 7         |
| 0.8561            | 2         |

### Entries

+ Results reproduced by [@MankyDanky](https://github.com/MankyDanky) on 2026-10-19 using a Modal A100.
+ Results reproduced by [@tanvirsarao](https://github.com/tanvirsarao) on 2026-11-20 using a Modal A100.
+ Results reproduced by [@ErfanMohammdpour](https://github.com/ErfanMohammdpour) on 2026-12-14 (commit [`a345f4a`](https://github.com/castorini/rank_llm/commit/a345f4ad750c81ce4d9cfc498949b97203c1999b))
+ Results reproduced by [@phl-blu](https://github.com/phl-blu) on 2026-12-15 (commit [`a345f4a`](https://github.com/castorini/rank_llm/commit/a345f4ad750c81ce4d9cfc498949b97203c1999b))
+ Results reproduced by [@Md7tz](https://github.com/Md7tz) on 2026-12-15 (commit [`4c72d2a`](https://github.com/castorini/rank_llm/commit/4c72d2a6d9eb4cb989a0249e776a84e8dffdb62d))
+ Results reproduced by [@Anushagarg25](https://github.com/Anushagarg25) on 2026-12-16 (commit [`a345f4a`](https://github.com/castorini/rank_llm/commit/a345f4ad750c81ce4d9cfc498949b97203c1999b))
+ Results reproduced by [@nahid2003131](https://github.com/nahid2003131) on 2026-12-17 (commit [`13f3bca`](https://github.com/castorini/rank_llm/commit/13f3bcae16a91ab630b8f7a08f4da674812a53fd))
+ Results reproduced by [@karanverma](https://github.com/karanverma) on 2026-12-17 (commit [`13f3bca`](https://github.com/castorini/rank_llm/commit/13f3bcae16a91ab630b8f7a08f4da674812a53fd))
+ Results reproduced by [@MuhammadBilalKhan267](https://github.com/MuhammadBilalKhan267) on 2026-12-17 (commit [`4c72d2a`](https://github.com/castorini/rank_llm/commit/4c72d2a6d9eb4cb989a0249e776a84e8dffdb62d))
+ Results reproduced by [@Quaden2307](https://github.com/Quaden2307) on 2026-12-22 (commit [`009bd6e`](https://github.com/castorini/rank_llm/commit/009bd6e901c6843207cd31301c5e007252387f4e))
+ Results reproduced by [@nabirarashid](https://github.com/nabirarashid) on 2026-12-29 (commit [`009bd6e`](https://github.com/castorini/rank_llm/commit/009bd6e901c6843207cd31301c5e007252387f4e))
+ Results reproduced by [@s4natk](https://github.com/s4natk) on 2026-12-31 (commit [`90fa463`](https://github.com/castorini/rank_llm/commit/90fa4638015e8521cb3dea2aaa40e28178c6c137))
+ Results reproduced by [@stallionn](https://github.com/stallionn) on 2027-01-02 (commit [`b398f87`](https://github.com/castorini/rank_llm/commit/b398f87a1a1edbb8f52fbc4c137b42996445b994))
