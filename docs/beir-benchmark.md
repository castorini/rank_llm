# Reusable BEIR benchmark candidates

Prepare one BM25 candidate set per collection, then reuse it across rerankers.
This separates CPU retrieval from GPU inference and makes the first-stage
documents and evaluation judgments explicit inputs to comparisons.

Install RankLLM with the `pyserini` extra and JDK 21. From the repository root:

```bash
python -m rank_llm.evaluation.beir prepare \
  --dataset scifact --k 100 --output-dir experiments/scifact-bm25
```

The output directory must not exist. Other examples are `nfc` (NFCorpus), `fiqa`,
and `covid` (TREC-COVID); `prepare --help` lists all supported BEIR aliases.
Each command evaluates one collection's test split. CQADupStack subcollections
remain separate runs; this tool does not compute a BEIR-wide average.

The command uses the existing `PyseriniRetriever` BM25 defaults and prebuilt
index mappings, retrieving fresh hits rather than reading RankLLM's cached
retrieval files. It does not add filtering or change retrieval parameters.
Dataset access restrictions and index availability still apply.

The directory contains:

- `candidates.jsonl`: query text, ordered document IDs, raw BM25 scores and passage text.
- `qrels.txt`: the collection's test judgments, including queries with zero retrieved hits.
- `run.txt`: the BM25 ordering in TREC format.
- `evaluation.txt`: the evaluator output for nDCG@10 with `-c` (all judged queries).
- `manifest.json`: dataset, index, requested depth, actual candidate counts,
  package versions, retrieval time, metric and SHA-256 hashes of the inputs.

Short rankings are valid: for example, a query may retrieve fewer than 100 hits.
Empty rankings are recorded in JSONL and counted in coverage. Missing queries,
duplicate documents, non-finite scores and depths above the requested limit fail
validation. The manifest is written only after retrieval and evaluation succeed;
a failed directory must not be treated as a completed experiment.

TREC scores are `-rank`, preserving the exact saved ordering even when raw scores
tie. Raw scores remain in JSONL. This matters because `trec_eval` orders by score,
not by the run file's rank column. Compare baselines using the same ordering and
tie policy rather than assuming every BM25 implementation produces identical runs.

## Rerank the saved candidates

Install the model's normal dependencies (for Gaggle, `.[local,pyserini]` and
`accelerate`) on a GPU machine. Copy the entire candidate directory there,
or prepare it on that machine. Run:

```bash
python -m rank_llm.evaluation.beir rerank \
  --candidates-dir experiments/scifact-bm25 \
  --model-path castorini/gaggle-reranker-20261005 --batch-size 16 \
  --output-dir experiments/scifact-gaggle
```

This uses the existing RankLLM model factory and reranker implementation. Other
models supported by that factory can consume the same bundle in a separate
invocation, with their usual dependencies and prompt template. For example:

```bash
python -m rank_llm.evaluation.beir rerank \
  --candidates-dir experiments/scifact-bm25 \
  --model-path castorini/rank_zephyr_7b_v1_full \
  --prompt-template-path src/rank_llm/rerank/prompt_templates/rank_zephyr_template.yaml \
  --context-size 4096 --window-size 20 --stride 10 \
  --output-dir experiments/scifact-rankzephyr
```

Batch size defaults to 1 so listwise backends can handle unequal candidate
counts; pointwise models such as Gaggle can use larger batches. All saved
candidates are reranked, including when the requested depth exceeds 100.
Empty candidate lists bypass inference but remain in the evaluated query set.
Run each model as a separate process to release its memory before loading another.
Qwen pointwise comparisons require a RankLLM revision with the corresponding
model-factory integration; passing an arbitrary Qwen ID is not sufficient.

For an inexpensive smoke test, add `--num-queries 3`. This takes the first three
queries in the saved bundle and evaluates both baseline and reranked output
against only those queries' judgments. The manifest labels this as `subset`;
do not report it as a full-collection benchmark. `--populate-invocations-history`
optionally saves the backend's invocation history.

Before loading a model, the command verifies the source artifact checksums and
query coverage. After inference it checks that each query, document ID and
passage text was preserved. Candidate loss, duplication, query loss and
non-finite output scores fail the run. It also detects input mutation by a
backend, using an independent copy of the original requests.

The new output directory contains `reranked.jsonl`, `run.txt`, `baseline.txt`,
`qrels.txt`, both evaluator outputs, and a completion `manifest.json`. The latter
records model settings, source hashes, exact query IDs, baseline/reranked
nDCG@10, package versions, loading time, and reranking time. Timings are wall
clock measurements, not synchronized GPU kernel benchmarks or billing estimates.

Compare models only when source candidate hashes, query IDs, qrels and depth
match. The stored baseline is reevaluated on that exact query scope. Model IDs
alone do not pin moving Hugging Face revisions; retain the resolved checkpoint
revision and hardware details alongside published experiments. The next step
toward a BEIR results matrix is to run this workflow across collections and
report each collection separately before choosing an aggregation policy.
