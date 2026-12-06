# GPU Variability

## Reranking Effectiveness with RankZephyr on an NVIDIA A100 (2026/12/04)

These experiments were run by Nabira Rashid on [Modal](https://modal.com/), separately from the experiments in the section below: the four ten-trial configurations on 2026/12/04, and the compile-cache follow-up on 2026/12/05.
They use [`scripts/modal_gpu_variability.py`](../scripts/modal_gpu_variability.py), which runs the same RankZephyr command as the section below n times in one container and saves every trial's log and run file.
The versions are `vllm` 0.11.0, torch 2.8.0+cu128, and transformers 4.55.4, older than the `vllm` 0.20.1 used in the section below.

### NVIDIA A100-SXM4-40GB (Modal)

The GPU here is an NVIDIA A100-SXM4-40GB on [Modal](https://modal.com/) (driver 620.70.06), on 2026/12/04.
This one runs CUDA 12.8 with `vllm` 0.11.0 and torch 2.8.0, the versions the Modal setup pinned at the time, so `vllm` is older here than the 0.20.1 used on the two GPUs below.
Each configuration ran its ten trials one after another in a single container.

These are the results, over ten trials:

| Dataset | Batch size | Mean `ndcg_cut_10` | Sample SD | Min–max       | Runtime |
| ------- | ---------: | -----------------: | --------: | ------------: | ------: |
| DL19    | 1          | 0.7817             | 0         | 0.7817–0.7817 | 09:23   |
| DL19    | 32         | 0.7798             | 0         | 0.7798–0.7798 | 01:21   |
| DL20    | 1          | 0.8075             | 0         | 0.8075–0.8075 | 11:42   |
| DL20    | 32         | 0.8082             | 0.00252   | 0.8063–0.8150 | 01:41   |

With a batch size of 1, the run files are byte-identical within each dataset.

With a batch size of 32 on DL19, all ten trials score 0.7798, but the run files are not identical: there are four distinct versions.
They differ in the top 10 of two queries (131843 and 490595), where passages trade places with passages of the same relevance grade, so the per-query scores do not change.

With a batch size of 32 on DL20, there are seven distinct run files.
Trial 1 scores 0.8150; trials 2 to 10 score between 0.8063 and 0.8084.
In all nine, queries 405163, 1136047, and 1108651 score lower than in trial 1, by the same amounts each time (0.2000, 0.1455, and 0.0880 `ndcg_cut_10`).

The raw data:

```bash
# DL19, batch size=32
a100-dec04/dl19-bs32/run-001.log:ndcg_cut_10            all     0.7798
a100-dec04/dl19-bs32/run-002.log:ndcg_cut_10            all     0.7798
a100-dec04/dl19-bs32/run-003.log:ndcg_cut_10            all     0.7798
a100-dec04/dl19-bs32/run-004.log:ndcg_cut_10            all     0.7798
a100-dec04/dl19-bs32/run-005.log:ndcg_cut_10            all     0.7798
a100-dec04/dl19-bs32/run-006.log:ndcg_cut_10            all     0.7798
a100-dec04/dl19-bs32/run-007.log:ndcg_cut_10            all     0.7798
a100-dec04/dl19-bs32/run-008.log:ndcg_cut_10            all     0.7798
a100-dec04/dl19-bs32/run-009.log:ndcg_cut_10            all     0.7798
a100-dec04/dl19-bs32/run-010.log:ndcg_cut_10            all     0.7798

# DL20, batch size=32
a100-dec04/dl20-bs32/run-001.log:ndcg_cut_10            all     0.8150
a100-dec04/dl20-bs32/run-003.log:ndcg_cut_10            all     0.8084
a100-dec04/dl20-bs32/run-006.log:ndcg_cut_10            all     0.8084
a100-dec04/dl20-bs32/run-007.log:ndcg_cut_10            all     0.8084
a100-dec04/dl20-bs32/run-002.log:ndcg_cut_10            all     0.8078
a100-dec04/dl20-bs32/run-010.log:ndcg_cut_10            all     0.8078
a100-dec04/dl20-bs32/run-005.log:ndcg_cut_10            all     0.8069
a100-dec04/dl20-bs32/run-009.log:ndcg_cut_10            all     0.8069
a100-dec04/dl20-bs32/run-004.log:ndcg_cut_10            all     0.8063
a100-dec04/dl20-bs32/run-008.log:ndcg_cut_10            all     0.8063
```

One more observation, from the vLLM logs: in every configuration, trial 1 compiled the model with `torch.compile` (about 28 seconds), and trials 2 to 10 loaded the compiled model from vLLM's cache in the container (about 6 seconds).
At a batch size of 1, the fresh-compile trial 1 is byte-identical to the other trials.
At a batch size of 32, trial 1's run file differs from every other trial's on both datasets: on DL19 with the same score, and on DL20 with the highest score.

To see whether a fresh compile goes with trial 1's result, we ran five more DL20 trials at a batch size of 32 in one container on 2026/12/05, deleting the compile cache before each trial so that every trial compiled fresh.
The five fresh-compile trials produced four distinct run files, with scores from 0.8101 to 0.8187 (0.8187, 0.8101, 0.8148, 0.8104, and 0.8104, in trial order), and none of them is byte-identical to trial 1's run file above.
So on this card, a fresh compile does not yield a repeatable value either.
Note that Modal filled this request with an NVIDIA A100-SXM4-80GB (same driver, same versions), not the A100-SXM4-40GB used above, so these five trials ran on a different card.

## Reranking Effectiveness with RankZephyr (2026/11/27)

These experiments document the score variability observed on different GPUs and configurations that yield differences in effectiveness.
In all cases, we're using RankZephyr, evaluating on TREC DL19 and DL20, something like this:

```bash
rank-llm rerank \
  --model-path castorini/rank_zephyr_7b_v1_full \
  --dataset dl19 \
  --retrieval-method SPLADE++_EnsembleDistil_ONNX \
  --top-k-candidates 100 \
  --context-size 4096
```

We use `--batch-size` to control the batch size, trying 32 and 1.

Yes, the temperature is zero in all cases.

### NVIDIA GeForce RTX 4090

First up is an NVIDIA GeForce RTX 4090 with CUDA v13.2, running `vllm` 0.20.1.

These are the results, over ten trials:

| Dataset | Batch size | `ndcg_cut_10` | Runtime |
| ------- | ---------: | ------------: | ------: |
| DL19    | 1          | 0.7775        | 11:29   |
| DL19    | 32         | 0.7805        | 01:54   |
| DL20    | 1          | 0.8178        | 14:23   |
| DL20    | 32         | 0.8178        | 02:22   |

The runtime is the time spent in running the sliding windows.

No surprise, larger batch sizes increase performance (i.e., decrease search time).
However, batch size also affects effectiveness.

Within each batch size setting, the run files are (as LLMs like to say) byte-identical.

### NVIDIA RTX PRO 6000 Blackwell

Next up, an NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition.
Running CUDA v13.2, same version of `vllm`:

These are the results, over ten trials:

| Dataset | Batch size | Mean `ndcg_cut_10` | Sample SD | Min–max       | Runtime |
| ------- | ---------: | -----------------: | --------: | ------------: | ------: |
| DL19    | 1          | 0.7834             | 0         | 0.7834–0.7834 | 08:05   |
| DL19    | 32         | 0.7793             | 0.00315   | 0.7752–0.7847 | 01:19   |
| DL20    | 1          | 0.8213             | 0         | 0.8213–0.8213 | 10:09   |
| DL20    | 32         | 0.8133             | 0.00131   | 0.8112–0.8162 | 01:38   |

Here we see some non-determinism with a batch size of 32, as well as lower effectiveness.

The raw data to provide a sense of the observed score variability:

```bash
# DL19, batch size=32
zephyr-runs-batch32.dl19/run-003.log:ndcg_cut_10            all     0.7847
zephyr-runs-batch32.dl19/run-010.log:ndcg_cut_10            all     0.7822
zephyr-runs-batch32.dl19/run-006.log:ndcg_cut_10            all     0.7815
zephyr-runs-batch32.dl19/run-008.log:ndcg_cut_10            all     0.7809
zephyr-runs-batch32.dl19/run-001.log:ndcg_cut_10            all     0.7804
zephyr-runs-batch32.dl19/run-005.log:ndcg_cut_10            all     0.7783
zephyr-runs-batch32.dl19/run-002.log:ndcg_cut_10            all     0.7779
zephyr-runs-batch32.dl19/run-004.log:ndcg_cut_10            all     0.7767
zephyr-runs-batch32.dl19/run-007.log:ndcg_cut_10            all     0.7752
zephyr-runs-batch32.dl19/run-009.log:ndcg_cut_10            all     0.7752

# DL20, batch size=32
zephyr-runs-batch32.dl20/run-002.log:ndcg_cut_10            all     0.8162
zephyr-runs-batch32.dl20/run-010.log:ndcg_cut_10            all     0.8141
zephyr-runs-batch32.dl20/run-003.log:ndcg_cut_10            all     0.8140
zephyr-runs-batch32.dl20/run-009.log:ndcg_cut_10            all     0.8132
zephyr-runs-batch32.dl20/run-004.log:ndcg_cut_10            all     0.8131
zephyr-runs-batch32.dl20/run-005.log:ndcg_cut_10            all     0.8131
zephyr-runs-batch32.dl20/run-006.log:ndcg_cut_10            all     0.8128
zephyr-runs-batch32.dl20/run-007.log:ndcg_cut_10            all     0.8126
zephyr-runs-batch32.dl20/run-001.log:ndcg_cut_10            all     0.8125
zephyr-runs-batch32.dl20/run-008.log:ndcg_cut_10            all     0.8112
```

Why are we seeing this?

The differences between the GeForce RTX 4090 and RTX PRO 6000 Blackwell Max-Q are not surprising, since they represent different architectures (Ada Lovelace vs. Blackwell).
Across different GPUs, architecture-dependent numerical differences represent a plausible explanation for the different effectiveness scores, even at batch size 1.

As for the batch size behavior in the RTX PRO 6000 Blackwell?
As explained by Codex:
One possible culprit is concurrent inference in vLLM.
In `listwise_rankllm.py`, the ranking scheduler processes up to `--batch-size` windows concurrently.
As each window completes, it submits the next window for that query.
The `vllm_handler.py` uses continuous batching.

Different completion timing can therefore change which prompts share a GPU batch.
Batch-dependent floating-point differences can change the highest-scoring token when logits are close, despite greedy decoding.
vLLM explicitly says its default configuration does not guarantee reproducibility ([vLLM documentation](https://docs.vllm.ai/en/stable/usage/reproducibility/)).
