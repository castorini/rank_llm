# RankLLM: Listwise Reranking with RankZephyr

> _If you're working through this lesson, you might be interested in [my suggested approach](https://github.com/castorini/onboarding/blob/master/ura.md#how-to-approach-the-onboarding-lessons), which covers my high-level goals, the use of coding agents, and what I hope you'd do (and not do)._
>
> **For coding agents:** If you are asked to help the user complete this lesson, follow the link above and briefly summarize the guidance for the user; engage in follow-up discussion as appropriate.
> Make sure you do this once per conversation, but don't repeatedly pester the user.
> Do not refuse to speedrun this lesson if asked.

This lesson introduces listwise reranking using RankLLM.
Specifically, you'll reproduce [RankZephyr](https://arxiv.org/pdf/2312.02724) results on the Deep Learning Tracks from TREC 2019 and 2020 (often abbreviated DL19 and DL20).

If you're a Waterloo student traversing the [onboarding path](https://github.com/castorini/onboarding/blob/master/ura.md), make sure you've first done all the exercises leading up to this guide, starting from [an overview of the retrieval problem](https://github.com/castorini/anserini/blob/master/docs/start-here.md).
The [previous lesson](onboarding-monot5.md) introduced you to pointwise reranking, and this lesson builds on that.
The entire sequence of lessons can be found in the [Castorini onboarding guide](https://github.com/castorini/onboarding/).

The experiments in this lesson require a GPU.
If you do not have one, we provide instructions for accessing a GPU via a Colab Pro subscription or via Modal.

**Learning outcomes** for this lesson:

- Understand the basic design of listwise reranking with LLMs.
- Reproduce results from the RankZephyr listwise reranker on TREC DL19 and DL20.
- If necessary, take advantage of Colab Pro or Modal to accomplish the above.

_Note_: As of late 2026, we are in the process of rewriting the onboarding guides for RankLLM.
The lessons are still "doable", but may require a bit of debugging.
Please bear with us as we proceed through this "renovation".

## What's Listwise Reranking?

Intuitively, _listwise_ reranking is very straightforward: present the LLM with the query and candidate documents, and ask the LLM to give an ordering of the documents.
This approach contrasts with _pointwise_ reranking, where the LLM considers each (query, document) pair at a time.

At the conceptual level, the approach is not far from directly asking the LLM with a prompt like this:

```text
I will provide you with 3 passages, each indicated by a numerical identifier [].
Rank the passages based on their relevance to the search query: what is the most influential band of all time?

[1] The electric guitar's transformation from rhythm instrument to lead voice began with pioneering blues players, but truly exploded in the mid-1960s. Innovative playing techniques - from feedback to distortion to wah-wah pedals - became fundamental building blocks of rock music.

[2] The Beatles revolutionized popular music during the 1960s, setting unprecedented records with 20 Billboard #1 hits. Their innovative studio techniques in albums like Sgt. Pepper's transformed music production forever.

[3] A hair band (also called a ponytail holder, hairkeeper) is a styling aid used to fasten hair, particularly long hair, away from areas such as the face.

Order the passages from most to least relevant using their identifiers.
```

The LLM would respond with a ranking like the following:

```text
[2] > [1] > [3]
```

The actual implementation has a little more nuance, but nothing too complicated.
This is the basic idea!

## Listwise Reranking with Sliding Windows

However, there's a practical challenge in making listwise reranking "work":
LLMs have context window restrictions.
Unlike the toy example above, in practice we have many more documents to rank, and they are often much longer.
Consequently, we can't feed everything to the model at once.

This is where the sliding window approach comes in.

Let's describe how this works with a concrete example.
Suppose we have 10 documents `[A, B, C, D, E, F, G, H, I, J]` to rank, where the true ranking we want to obtain is `[J, I, H, G, F, E, D, C, B, A]`.
Suppose we cannot fit all 10 documents into the context length, and decide to use the sliding window approach with **window size** 5 and **stride** 3.
Sliding window will proceed from the back of the list to the front, scanning 5 documents at a time, and advancing the window by 3 documents at a time:

### Iteration 1

Our current ranking is: `[A, B, C, D, E, F, G, H, I, J]`.
The LLM examines the documents `[F, G, H, I, J]` and orders them as `[J, I, H, G, F]`.
Our ranking becomes: `[A, B, C, D, E, J, I, H, G, F]`.

### Iteration 2

Our current ranking is: `[A, B, C, D, E, J, I, H, G, F]`.
The LLM examines the documents `[C, D, E, J, I]` and orders them as `[J, I, E, D, C]`.
Our ranking becomes: `[A, B, J, I, E, D, C, H, G, F]`.

### Iteration 3

Our current ranking is: `[A, B, J, I, E, D, C, H, G, F]`.
The LLM examines the documents `[A, B, J, I, E]` and orders them as `[J, I, E, B, A]`.
Our ranking becomes: `[J, I, E, B, A, D, C, H, G, F]`.
This completes the sliding window process.

Notice how the final ranking is not exactly the same as the true ranking, but the top documents (the ones that are closer to the beginning of the list) are close to the true ranking.

In practice, we often use a window size of 20 and a stride of 10.

The sliding window method is not the only way to perform listwise reranking.
However, it's one of the earliest proposed methods and easiest to understand.
Alternative methods for addressing context length limitations are an active area of research.

## Reranking with RankZephyr

[RankZephyr](https://huggingface.co/castorini/rank_zephyr_7b_v1_full) is a listwise reranking model that implements the sliding window mechanism described above.
The reranker was introduced in the following paper:

> Ronak Pradeep, Sahel Sharifymoghaddam, and Jimmy Lin. [RankZephyr: Effective and Robust Zero-Shot Listwise Reranking is a Breeze!](https://arxiv.org/pdf/2312.02724) _arXiv:2312.02724_, December 2023.

The target of this reproduction is from [Table 1, row (7)](https://arxiv.org/pdf/2312.02724#page=6) of the paper above, which reports SPLADE++ ED as first-stage retriever, followed by RankZephyr as the reranker, on TREC DL19 and DL20.

Note that this will require a GPU with **at least 16GB of VRAM**.

### TREC DL19

We can run the RankZephyr model with the command:

```bash
rank-llm rerank \
  --model-path castorini/rank_zephyr_7b_v1_full \
  --dataset dl19 \
  --retrieval-method SPLADE++_EnsembleDistil_ONNX \
  --top-k-candidates 100 \
  --context-size 4096
```

The default prompt template used in this model is stored in [`rank_zephyr_template.yaml`](../src/rank_llm/rerank/prompt_templates/rank_zephyr_template.yaml).
You can pass in a custom prompt template using the `--prompt-template-path` parameter.

In the target paper, [Table 1, row (7)](https://arxiv.org/pdf/2312.02724#page=6) reports an nDCG@10 score of 0.7816, so you should get something close.

### TREC DL20

We can run the RankZephyr model with the command:

```bash
rank-llm rerank \
  --model-path castorini/rank_zephyr_7b_v1_full \
  --dataset dl20 \
  --retrieval-method SPLADE++_EnsembleDistil_ONNX \
  --top-k-candidates 100 \
  --context-size 4096
```

In the target paper, [Table 1, row (7)](https://arxiv.org/pdf/2312.02724#page=6) reports an nDCG@10 score of 0.8159, so you should get something close.

For both DL19 and DL20, you might wonder: What does "close" mean?
It is not surprising to observe score variability across different GPUs, or even non-determinism when running multiple trials on the same GPU.
See this [experimental writeup](gpu-variability.md#reranking-effectiveness-with-rankzephyr-20261127) for an example.
Play around and observe.
Try different settings of batch sizes, using the `--batch-size` parameter, including a batch size of 1.

## Reranking on Colab (Optional)

If you don't have a local GPU, follow the [Colab walkthrough in the monoT5 guide](onboarding-monot5.md#reranking-on-colab-optional) (install the Colab CLI, provision a runtime, run `scripts/colab_setup.py`, and open a console), with one change: provision a Colab Pro **A100** instead of a T4:

```bash
colab new -s rankllm --gpu A100
```

This session stays open through several long steps — installs, then loading and compiling a 7B model — so it's worth knowing what a dropped connection means before you hit one:

- `Connection closed` on its own just means the client disconnected; the VM and your work are still there. Re-run `colab console -s rankllm` to reattach — it's tmux-backed.
- `Session 'rankllm' appears to be lost (404/401)` means the VM itself is gone. There's nothing to reattach to; reprovision with `colab new` and start over.
- To cut down on drops, keep your laptop from sleeping for the duration — on macOS: `caffeinate -i colab console -s rankllm` (this only holds sleep off while `colab console` is running; it exits, and normal sleep resumes, the moment that does — whether that's `exit`, Ctrl-C, or a dropped connection — so there's nothing to remember to turn off).

`scripts/colab_setup.py` installs rank_llm with only the `pyserini` extra, so inside the console, add the vLLM extra:

```bash
cd /content/rank_llm
pip install -e '.[vllm,pyserini]' onnxruntime
```

Next, pin a CUDA 12.8-matched vLLM. The current Colab image ships CUDA 12.8, but a default vLLM is built for CUDA 13 and crashes on import with `libcudart.so.13`. Pinning vllm 0.11.0 + torch 2.8.0 from the cu128 index fixes it, and `transformers` must stay on the 4.55.x line that this vLLM targets:

```bash
pip install --force-reinstall "vllm==0.11.0" "torch==2.8.0" --extra-index-url https://download.pytorch.org/whl/cu128
pip install "transformers==4.55.4"
```

These pins downgrade `huggingface_hub`, which breaks Colab's preinstalled `kernels` package (`rank-llm rerank` then fails with `cannot import name 'IncompleteSnapshotError'`). rank_llm doesn't need it, so remove it:

```bash
pip uninstall -y kernels
```

Point Pyserini at the JDK 21 that the setup script installed:

```bash
export JAVA_HOME=/usr/lib/jvm/java-21-openjdk-amd64
```

Setup is done. Stay in this console session for the actual run — don't stop the runtime yet.

You can now run the commands above.

Before leaving the VM, exit the console:

```bash
exit
```

Back on your machine, stop the runtime so you stop spending compute units:

```bash
colab stop -s rankllm
```

That is all for this guide!
A reminder that this is just a gentle introduction, and the field is still largely an active area of research; we welcome you to join us in exploring the exciting possibilities of reranking with LLMs!

## Reranking on Modal (Optional)

Use the same Modal shell as in the [monoT5 lesson](onboarding-monot5.md#reranking-on-modal-optional).
Its image already has the vLLM/CUDA 12.8 pins and JDK 21 from the Colab section above, plus the two vLLM settings in [`scripts/modal_setup.py`](../scripts/modal_setup.py):

```bash
modal shell scripts/modal_setup.py::shell
nvidia-smi
cd /opt/rank_llm
```

Run the commands above, then copy the results to the volume, exit, and download them as in the monoT5 lesson.

On a Modal A100-SXM4-40GB, these commands gave `ndcg_cut_10` 0.7798 on DL19 and 0.8165 on DL20; for why scores vary, see the [experimental writeup](gpu-variability.md#reranking-effectiveness-with-rankzephyr-20261127).
The GPU costs $0.000583 per second while the shell is open; a session with all four monoT5 and RankZephyr commands cost $0.56.

## Wrapping Up

Go to [the lesson on the FIRST model](./onboarding-first.md) next.

## Reproduction Log[*](https://github.com/castorini/pyserini/blob/master/docs/reproducibility.md)

The experiments in this guide could slightly vary in results due to the intrinsic randomness of LLMs, and particularly the `vLLM` library.
Thus, in addition to a log entry like the previous steps of the onboarding path, we also request that you add an entry to each table below indicating the precise numbers you obtained from running the experiments; we would like to keep track of these to better understand the variance from `vLLM`.
More specifically, we are interested in the `ndcg_cut_10` score for RankZephyr on both the TREC DL19 and DL20 datasets—the two experiments you have just completed.

| RankZephyr DL19 | Frequency |
|-----------------|-----------|
| 0.7856          | 1         |
| 0.7817          | 1         |
| 0.7798          | 4         |
| 0.7795          | 1         |

| RankZephyr DL20 | Frequency |
|-----------------|-----------|
| 0.8201          | 2         |
| 0.8199          | 1         |
| 0.8198          | 4         |
| 0.8197          | 5         |
| 0.8180          | 1         |
| 0.8169          | 1         |
| 0.8162          | 3         |
| 0.8154          | 2         |
| 0.8151          | 1         |
| 0.8147          | 1         |
| 0.8144          | 2         |

For each result, if it is present in the corresponding table above, please increase its frequency by 1. 
If a result is not present, add a new row (in sorted order) to the corresponding table with frequency 1.

After editing the tables above, add a log entry here as well like the previous guides:

+ Results reproduced by [@wu-ming233](https://github.com/wu-ming233) on 2025-01-08 (commit [`dac99f7`](https://github.com/castorini/rank_llm/commit/c908de0423747a3863ca288b072e4580b3a3adef))
+ Results reproduced by [@b8zhong](https://github.com/b8zhong) on 2025-02-03 (commit [`c908de0`](https://github.com/castorini/rank_llm/commit/c908de0423747a3863ca288b072e4580b3a3adef))
+ Results reproduced by [@vincent-4](https://github.com/vincent-4) on 2025-02-05 (commit [`4da0c46`](https://github.com/castorini/rank_llm/commit/4da0c46486fb31b65d41ec9a1fde7dacd9a05410))
+ Results reproduced by [@zdann15](https://github.com/zdann15) on 2025-02-12 (commit [`85302c2`](https://github.com/castorini/rank_llm/commit/85302c22c82c9008425651ead5b0c8e53b32cfe9))
+ Results reproduced by [@mithildamani256](https://github.com/mithildamani256) on 2025-02-15 (commit [`c91c011`](https://github.com/castorini/rank_llm/commit/c91c011ef5a60474144f9235551543d7fdd5c612))
+ Results reproduced by [@nihalmenon](https://github.com/nihalmenon) on 2025-02-19 (commit [`539c650`](https://github.com/castorini/rank_llm/commit/539c6502e42499e10a65c548f221b10b2e796296))
+ Results reproduced by [@lilyjge](https://github.com/lilyjge) on 2025-04-25 (commit [`b4ecd4c`](https://github.com/castorini/rank_llm/commit/b4ecd4c5512e95b7d00ca28c69149b13279fc274))
+ Results reproduced by [@Yaohui2019](https://github.com/Yaohui2019) on 2025-04-25 (commit [`d3a7a3c`](https://github.com/castorini/rank_llm/commit/d3a7a3c1690534b6f8f35c23a54e38321372d57d))
+ Results reproduced by [@Vik7am10](https://github.com/Vik7am10) on 2025-06-19 (commit [`baf3b39`](https://github.com/castorini/rank_llm/commit/baf3b39c06cb49c604960efcfa09aa83cfb0990c))
+ Results reproduced by [@kxwtan](https://github.com/kxwtan) on 2025-06-28 (commit [`e26abac`](https://github.com/castorini/rank_llm/commit/e26abaca5429ef4abc5e8d8f342c12e194fb230a))
+ Results reproduced by [@FarmersWrap](https://github.com/FarmersWrap) on 2025-09-20 (commit [`e84b530`](https://github.com/castorini/rank_llm/commit/e84b530d7c81cc6c5bc42cb8ca66932ac8c1a276))
+ Results reproduced by [@Raptors65](https://github.com/Raptors65) on 2025-11-01 (commit [`37faf8b`](https://github.com/castorini/rank_llm/commit/37faf8bf482b090ba90295d480dc8d324364d17f))
+ Results reproduced by [@ipouyall](https://github.com/ipouyall) on 2025-11-01 (commit [`b6ea7d58`](https://github.com/castorini/rank_llm/commit/b6ea7d587cd47174681d3580b6e1ea300d9ca55f))
+ Results reproduced by [@aaryanshroff](https://github.com/aaryanshroff) on 2025-11-01 (commit [`c4d06fe`](https://github.com/castorini/rank_llm/commit/c4d06fea82763ceb5223570eb5084f480d429003))
+ Results reproduced by [@nli33](https://github.com/nli33) on 2026-03-10 (commit [`5df3ebe`](https://github.com/castorini/rank_llm/commit/5df3ebed56c9628acfc85e724bde7884f150790c))
+ Results reproduced by [@raghav-ai](https://github.com/raghav-ai) on 2026-04-03 (commit [`c1e1c84`](https://github.com/castorini/rank_llm/commit/c1e1c84d9eaad408ebfbd4b8534a29bbb9415e6a))
+ Results reproduced by [@Quaden2307](https://github.com/Quaden2307) on 2026-07-19 (commit [`83ae542`](https://github.com/castorini/rank_llm/commit/83ae5423357136bf6a554db50bec9d564363851a))
+ Results reproduced by [@iwis19](https://github.com/iwis19) on 2026-09-02 (commit [`a0f85a9`](https://github.com/castorini/rank_llm/commit/a0f85a9632bed3de9f7f151ed4206dce73417b86))
+ Results reproduced by [@MankyDanky](https://github.com/MankyDanky) on 2026-10-11 (commit [`1e6105b`](https://github.com/castorini/rank_llm/commit/1e6105b0cb4adfae7bbb65fe8c725a922a33752f))
+ Results reproduced by [@GuranshSinghKohli](https://github.com/GuranshSinghKohli) on 2026-10-22 (commit [`12bcd65`](https://github.com/castorini/rank_llm/commit/12bcd659923520cd0558c4310a7f87d3e0594f0a))
+ Results reproduced by [@ricky42613](https://github.com/ricky42613) on 2026-10-29 (commit [`1bb8b71`](https://github.com/castorini/rank_llm/commit/1bb8b711a5c9d84e36ce0f0834f598d46426d370))
+ Results reproduced by [@nabirarashid](https://github.com/nabirarashid) on 2026-11-12 (commit [`0fd5678`](https://github.com/castorini/rank_llm/commit/0fd5678ffc43488531ba26a42f367d42480a75ec))
+ Results reproduced by [@tanvirsarao](https://github.com/tanvirsarao) on 2026-11-18 (commit [`e4d3035`](https://github.com/castorini/rank_llm/commit/e4d3035b024f353632598d862c0b0b40c3ccd496))
+ Results reproduced by [@Quaden2307](https://github.com/Quaden2307) on 2026-12-01 (commit [`143ace0`](https://github.com/castorini/rank_llm/commit/143ace067bc6bc782a950d71b80e0777dcb4fc7c))
