# Decision-model replay fixtures

`recorded_windows.jsonl` holds 18 requests recorded in runs of decision models
(through OpenRouter's Decisions API) on TREC DL 2019: MS MARCO passages from
the BM25 top 100, each query and passage truncated to 512 tokens before the
run. One JSON object per line:

| Field | Meaning |
|---|---|
| `id`, `model`, `dataset`, `seed`, `qid` | where the request comes from; `model` is the name sent |
| `template` | the decision template that builds this request |
| `window` | `r<n>`: the n-th window asked for the query; `p<n>`: the pointwise request for the n-th candidate |
| `query`, `docids`, `passages` | the query and the passages in the order sent, text exactly as sent |
| `flips` | pairwise only: per pair, whether the later passage was named first |
| `body_sha256` | the request body's hash (`request_sha256`) recorded when it was sent |
| `response` | the model version and answers returned; `null` when the provider blocked the request |
| `refused` | questions the provider refused on every ask |
| `values`, `local_order` | per-passage values and the window's order, computed from `response` by the run's own code |

The fixtures cover all six `decision_*` templates and five models (Jev 1.14,
Liquid d1.2 Ultra, pplx-decider v1.2, Gemini Decision 1, GPT-6 Luna Decisions),
including refused questions (setwise and pairwise) and one blocked request
(pointwise). Provider ids, headers, token usage and costs are not kept.

`test/rerank/decision/test_recorded_windows.py` replays them: every request
must rebuild to the recorded hash, and every response must decode to the
recorded values exactly.
