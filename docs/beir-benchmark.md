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
