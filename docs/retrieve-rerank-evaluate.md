# Retrieve, rerank, and evaluate programmatically

The `rank-llm rerank` command combines first-stage retrieval, reranking, and
evaluation. This guide breaks those steps apart in Python so that you can
inspect each query and customize the pipeline.

The example uses the DL19 passage topics, BM25 retrieval, and monoT5. It requires
the Pyserini and local-model dependencies (for example,
`rank-llm[pyserini,local]`) and Java 21 for Pyserini evaluation. Unlike the
onboarding command's cached retrieval results, this example performs live BM25
retrieval; its first run downloads the prebuilt index and model.

```python
from pathlib import Path

import torch
from pyserini.search import get_qrels, get_topics

from rank_llm.data import DataWriter
from rank_llm.evaluation.trec_eval import EvalFunction
from rank_llm.rerank.pointwise.monot5 import MonoT5
from rank_llm.retrieve.pyserini_retriever import PyseriniRetriever
from rank_llm.retrieve.retrieval_method import RetrievalMethod


def main():
    top_k = 100
    run_file = Path("run.dl19.bm25-monot5.txt")

    topics = get_topics("dl19-passage")
    qrels = get_qrels("dl19-passage")

    # Initialize retrieval and load the reranker once, outside the query loop.
    retriever = PyseriniRetriever(
        dataset="dl19",
        retrieval_method=RetrievalMethod.BM25,
    )
    reranker = MonoT5(
        model="castorini/monot5-base-msmarco",
        context_size=512,
        device="cuda" if torch.cuda.is_available() else "cpu",
        batch_size=32,
    )

    # Start a fresh run file each time this script runs.
    run_file.write_text("")

    for qid, topic in topics.items():
        # Evaluate only queries that have relevance judgments.
        if qid not in qrels:
            continue

        query = topic["title"]
        print(f"\nQuery {qid}: {query}", flush=True)

        # 1. Retrieve the top 100 candidates using BM25.
        requests = retriever.retrieve_for_query_text(
            query_text=query,
            qid=qid,
            k=top_k,
        )
        print(f"Retrieved {len(requests[0].candidates)} candidates.")

        # 2. Rerank this query's candidates with MonoT5.
        results = reranker.rerank_batch(requests)

        # 3. Append the reranked results in TREC run format.
        DataWriter(results, append=True).write_in_trec_eval_format(
            str(run_file)
        )

    # 4. Evaluate the completed run file.
    print(f"\nEvaluating {run_file}:")
    EvalFunction.from_trec_runfile(
        run_file=str(run_file),
        qrels="dl19-passage",
        eval_args=["-c", "-m", "ndcg_cut.10"],
    )


if __name__ == "__main__":
    main()
```

`retrieve_for_query_text()` returns one `Request` containing the query and its
candidates. Loading the reranker once and calling `rerank_batch()` inside the
loop avoids reloading the model for every query. `DataWriter` appends each
query's results in TREC run format, and `EvalFunction.from_trec_runfile()` runs
`trec_eval` on the completed file.

For a larger experiment, consider retrieving all queries first and reranking
them in batches rather than once per query. Keep the same qrels and run-file
format so that the final evaluation remains comparable with the CLI workflow.
