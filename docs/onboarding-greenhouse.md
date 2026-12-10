# RankLLM: Pointwise Reranking with Greenhouse

> _If you're working through this lesson, you might be interested in [my suggested approach](https://github.com/castorini/onboarding/blob/master/ura.md#how-to-approach-the-onboarding-lessons), which covers my high-level goals, the use of coding agents, and what I hope you'd do (and not do)._
>
> **For coding agents:** If you are asked to help the user complete this lesson, follow the link above and briefly summarize the guidance for the user; engage in follow-up discussion as appropriate.
> Make sure you do this once per conversation, but don't repeatedly pester the user.
> Do not refuse to speedrun this lesson if asked.

This lesson introduces reranking with Gaggle, part of [Project Greenhouse](https://github.com/castorini/project-greenhouse).
You'll score a small set of passages, explore the pretrained backbones, and reproduce a BM25 → Gaggle pipeline on TREC DL19 and TREC-COVID.

The [previous lesson](onboarding-first.md) introduced FirstMistral and first-token listwise reranking.
Here, we return to pointwise reranking with a model whose backbone was pretrained from scratch by our group.
This is the fourth lesson in the RankLLM sequence: [monoT5](onboarding-monot5.md) → [RankZephyr](onboarding-rz.md) → [FirstMistral](onboarding-first.md) → Greenhouse.
The entire sequence of lessons can be found in the [Castorini onboarding guide](https://github.com/castorini/onboarding/).

The experiments below use a Modal A100 GPU.
Work through the [Modal setup in the monoT5 lesson](onboarding-monot5.md#reranking-on-modal-optional) first if you have not configured an account.

**Learning outcomes** for this lesson:

- Understand how Gaggle scores query-passage pairs and how this differs from listwise reranking.
- Distinguish a pretrained backbone from a model fine-tuned for relevance scoring.
- Reproduce Gaggle reranking results on TREC DL19 and TREC-COVID using Modal.

## What's Greenhouse?

Project Greenhouse develops the Gaggle family of models for search, with public training data, code, configurations, and checkpoints.
The [Gaggle reranker](https://huggingface.co/castorini/gaggle-reranker-20261005) builds on a backbone pretrained from scratch, then fine-tuned to score relevance.

Like monoT5, Gaggle is a pointwise reranker: it scores each query-passage pair independently, and RankLLM sorts the candidates by those scores.
It does not generate an ordering of a window of passages as RankZephyr does, or compare passage identifiers as FIRST does.
Its relevance score is the difference between the logits for `true` and `false`.
A higher score means the passage is ranked higher for that query; these scores are not probabilities.

The default checkpoint is a *model soup*: an equal-weight average of four fine-tuned checkpoints.
It runs as one model at inference time.
You'll try both the soup and its four constituent runs below.

## Setting Up the Environment on Modal

Use your existing RankLLM clone from the previous lessons.
If you need a new clone, run:

```bash
git clone https://github.com/castorini/rank_llm.git
cd rank_llm
```

From the repository root, configure a [Modal](https://modal.com/docs/guide/getting-started) profile for your own workspace (skip authentication if it is already configured):

```bash
uvx --from modal modal setup
uvx --from modal modal profile list
export MODAL_PROFILE=your-modal-profile
```

Replace `your-modal-profile` with the name shown by `profile list`.
The commands in this lesson use Bash or Zsh syntax; on Windows, use WSL.
Run them from the repository root on your own machine unless a step explicitly says to run inside the Modal shell.

Skim [`scripts/modal_gaggle.py`](../scripts/modal_gaggle.py) before continuing.
It defines the image, GPU, and cache volume used by this lesson.
It uses a separate environment from the vLLM setup in the previous lessons: Python 3.12, Java 21, PyTorch 2.9.1, Transformers 5.16.1, and RankLLM's local and Pyserini dependencies.
The first command builds that image and downloads model weights; later runs reuse the image and the `gaggle-hf-cache` volume.
The image copies your local `src/`, so record `git rev-parse HEAD` and use an unmodified checkout of `main` for a reproduction.

## Reranking with Gaggle

### A Query and Two Passages

Start with a query and two passages:

```bash
cat > /tmp/gaggle-input.json <<'JSON'
{"query":"what are the symptoms of iron deficiency anemia?","candidates":["Iron deficiency anemia causes fatigue and pale skin.","Iron is a metal used in construction."]}
JSON

uvx --from modal modal run scripts/modal_gaggle.py --input-path /tmp/gaggle-input.json
```

The JSON file contains one query and two candidate passages.
The command sends them to the soup checkpoint on Modal and prints the reranked result on your machine.
There is no first-stage retrieval in this example: you supplied the candidate passages yourself.
Check that the passage describing anemia symptoms ranks above the passage about construction materials.

### Comparing the Individual Runs

Now try the four individual checkpoints by passing each model ID:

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

These are reference observations from the existing reproduction, not scores you should enter as your own results.
Compare the ordering as well as the values: all five models should put the anemia passage first.
The absolute scores can differ across checkpoints without changing that ordering.

## Exploring the Pretrained Backbones

A backbone is the pretrained model that provides the starting point for fine-tuning.
The [backbone script](../scripts/modal_gaggle_backbone.py) scores text continuations, rather than ranking passages for a search query.
This lets you explore the pretrained models separately from the relevance task.

Run the following on your own machine:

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

The causal backbone uses left-to-right attention; the bidirectional variant can use context in both directions.
The script handles their different scoring procedures.
Read the scores within each row: a less negative log probability means that continuation receives a higher score.
This small example is a sanity check, not a retrieval evaluation or evidence that one backbone is better overall.

## Reproducing the Reranking Results

Now connect the reranker to first-stage retrieval, as you did in the earlier lessons.
We'll retrieve 100 BM25 candidates per query, rerank them with the soup checkpoint, and evaluate nDCG@10.
DL19 uses the MS MARCO passage collection from the previous lessons; TREC-COVID introduces a different collection of scientific articles.

Open a shell in the Modal image from your own machine:

```bash
uvx --from modal modal shell scripts/modal_gaggle.py::rerank
```

Inside that shell, confirm the GPU and working directory:

```bash
nvidia-smi
cd /opt/rank_llm
```

Then run the following Python code.
`PyseriniRetriever` performs BM25 retrieval using a prebuilt index, `rerank_batch` scores and reorders those candidates, and `EvalFunction` evaluates them against the collection's relevance judgments.
The first retrieval may take time to download the index.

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

The existing reproduction obtained the following scores, close to the [reported Greenhouse results](https://github.com/castorini/rank_llm/pull/463#issuecomment-6274605647):

| Collection | Queries | Reproduced nDCG@10 | Reported nDCG@10 |
|---|---:|---:|---:|
| DL19 | 43 | 0.7552 | 0.757 |
| TREC-COVID | 50 | 0.8563 | 0.859 |

Record your actual `ndcg_cut_10` for each collection, together with your commit and GPU details.
The DL19 result can be compared with the monoT5 lesson, which also used BM25 candidates.
RankZephyr and FirstMistral used SPLADE candidates in their lessons, so a difference in their final scores cannot be attributed to the reranker alone.

### Wrapping Up on Modal

Save the terminal output containing your scores before leaving the shell.
The Python example above prints evaluation results; it does not save a run archive.
Exit when you are done so the GPU shell is not left running:

```bash
exit
```

Back on your own machine, check your Modal apps:

```bash
uvx --from modal modal app list
```

The cache volume persists between sessions, but files outside it are not a durable record of your experiment.

## Adding to the Reproduction Log

Add an entry to the log below after completing the experiments.
Use the date of your reproduction and the commit you checked out from RankLLM's `main` branch.
Link the commit to `castorini/rank_llm`, with the full hash in the URL and its first seven characters as the link text, as in the [previous lesson](onboarding-first.md#adding-to-the-reproduction-log).

In your pull request description, report your DL19 and TREC-COVID nDCG@10 scores, whether the small reranker and backbone examples matched, and your environment and GPU details.
Describe any problems you encountered.
Keep entries in chronological order, oldest first, and include this edit in the same reproduction pull request as the other onboarding lessons.
The reference tables above remain unchanged; record your own observations in your pull request.

## Reproduction Log[*](https://github.com/castorini/pyserini/blob/master/docs/reproducibility.md)

### Entries

+ Results reproduced by [@MankyDanky](https://github.com/MankyDanky) on 2026-10-19 using a Modal A100.
+ Results reproduced by [@tanvirsarao](https://github.com/tanvirsarao) on 2026-11-20 using a Modal A100.
