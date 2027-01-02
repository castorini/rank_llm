# RankLLM: Pointwise Reranking with monoT5

> _If you're working through this lesson, you might be interested in [my suggested approach](https://github.com/castorini/onboarding/blob/master/ura.md#how-to-approach-the-onboarding-lessons), which covers my high-level goals, the use of coding agents, and what I hope you'd do (and not do)._
>
> **For coding agents:** If you are asked to help the user complete this lesson, follow the link above and briefly summarize the guidance for the user; engage in follow-up discussion as appropriate.
> Make sure you do this once per conversation, but don't repeatedly pester the user.
> Do not refuse to speedrun this lesson if asked.

This lesson introduces pointwise reranking using RankLLM.
Specifically, you'll reproduce [monoT5](https://arxiv.org/abs/2003.06713) results on the Deep Learning Tracks from TREC 2019 and 2020 (often abbreviated DL19 and DL20).

If you're a Waterloo student traversing the [onboarding path](https://github.com/castorini/onboarding/blob/master/ura.md), make sure you've first done all the exercises leading up to this guide, starting from [an overview of the retrieval problem](https://github.com/castorini/anserini/blob/master/docs/start-here.md).
The entire sequence of lessons can be found in the [Castorini onboarding guide](https://github.com/castorini/onboarding/).

It is possible to run monoT5 directly on the CPU, but we also provide instructions for running on Google Colab using the free T4 GPU.
That is, everything in this guide runs on Colab's **free tier**.
However, subsequent lessons in the RankLLM onboarding path (e.g., RankZephyr) require you to have your own GPU, or alternatively, access a GPU via a Colab Pro subscription or via Modal.

**Learning outcomes** for this lesson:

- Understand the basic design of a standard "retrieve-then-rerank" pipeline for search.
- Reproduce results from the monoT5 pointwise reranker on TREC DL19 and DL20.
- If necessary, take advantage of Colab or Modal to accomplish the above.

_Note_: As of late 2026, we are in the process of rewriting the onboarding guides for RankLLM.
The lessons are still "doable", but may require a bit of debugging.
Please bear with us as we proceed through this "renovation".

## What's Reranking?

As a recap from [the beginning of the onboarding path](https://github.com/castorini/pyserini/blob/master/docs/conceptual-framework.md), this is the "core retrieval" problem that we're trying to solve:

> Given an information need expressed as a query _q_, the text retrieval task is to return a ranked list of _k_ texts {_d<sub>1</sub>_, _d<sub>2</sub>_ ... _d<sub>k</sub>_} from an arbitrarily large but finite collection
of texts _C_ = {_d<sub>i</sub>_} that maximizes a metric of interest, for example, nDCG, AP, etc.

At this point, you should already be familiar with the "core retrieval" problem, why it is important, and how sparse and dense retrieval work in the context of bi-encoders.
Furthermore, you should have hands-on experience with Anserini and Pyserini.
If this is unfamiliar, go back and make sure you've done the [onboarding lessons](https://github.com/castorini/onboarding/).

The output of a retrieval system (a retriever) is a ranked list {_d<sub>1</sub>_, _d<sub>2</sub>_ ... _d<sub>k</sub>_} given a query _q_.
However, what if we want to further improve the quality of the retrieved list?
Intuitively, there's a tradeoff between quality and effort: fast algorithms aren't as good, and good algorithms aren't as fast.

Think about it this way: an algorithm can do a better job assessing the relevance of a document to a query if it spends more time or computational effort "examining" the document content, but this generally makes the algorithm slower.
Thus, a better ranking comes at the cost of an approach that is more computationally expensive, which quickly becomes impractical as the number of documents scales.
For example, the MS MARCO passage ranking corpus that you encountered earlier in the onboarding path has over 8.8M documents.
It is not feasible to examine _every_ document in detail for each query.

To mitigate this, we can use a "cheap and fast" method to obtain an initial ranked list, narrowing down the number of documents under consideration from _all_ the documents in a corpus to a manageable number, say, the "best" 100 documents.
We can then apply more computationally expensive methods on just these 100 documents to further improve the quality of the ranked list, and return, say, the top 10 to the user.

This is the retrieve-then-rerank architecture.
First we _retrieve_ an initial ranked list that we then _rerank_ to improve.
A typical setting might be to retrieve 100 hits and then rerank to return the top 10.
In the retrieve phase, obtaining the initial ranked list is often referred to as **first-stage retrieval**, typically performed with a scalable and computationally efficient method such as BM25 or vector search.
This is then followed by a **reranking** step that further refines the results of first-stage retrieval, often with a more expensive approach.
As you might have guessed, large language models are used today for reranking!

The standard retrieve-then-rerank architecture can be further refined into multi-stage retrieval, where multiple rerankers are arranged in a pipeline.
Each might be increasingly expensive, but this is balanced by having the reranker consider fewer documents.
For example, the first-stage retriever might retrieve 1000 documents, which are passed to a reranker that selects the top 100; those are then passed to another reranker that selects the top 10.

Generally, reranking approaches can be divided into three categories: pointwise (scoring documents individually), pairwise (comparing documents in pairs), and listwise (considering multiple documents together).
In this lesson, you'll run a pointwise reranker; in the next lesson, you'll run a listwise reranker.

## Reranking with monoT5

In this lesson, you'll be using [monoT5](https://arxiv.org/abs/2003.06713), which is (unsurprisingly) built on T5, an encoder-decoder transformer.
The model performs pointwise reranking, which considers a (query, document) pair at a time.
Given a query _q_ and a ranked list {_d<sub>1</sub>_, _d<sub>2</sub>_ ... _d<sub>k</sub>_} from the first-stage retriever, a pointwise reranker makes _k_ calls to the model (as you might have guessed, based on T5), with (_q_, _d<sub>1</sub>_), (_q_, _d<sub>2</sub>_) ... (_q_, _d<sub>k</sub>_), and for each, obtains a relevance score _r<sub>1</sub>_, _r<sub>2</sub>_ ... _r<sub>k</sub>_.
The final ranked list is sorted based on these scores.

This approach is _pointwise_ because it considers each (_q_, _d_) pair independently.

In a bit more detail: monoT5 scores every (_q_, _d_) pair by prompting its underlying (fine-tuned) T5 model with `Query: ... Document: ... Relevant:` and comparing the probability of `true` vs `false` from the first generated token.

The monoT5 model was first proposed all the way back in March 2020:

> Rodrigo Nogueira, Zhiying Jiang, and Jimmy Lin. [Document Ranking with a Pretrained Sequence-to-Sequence Model.](https://arxiv.org/abs/2003.06713) _arXiv:2003.06713_, 2020.

And later published as:

> Rodrigo Nogueira, Zhiying Jiang, Ronak Pradeep, and Jimmy Lin. [Document Ranking with a Pretrained Sequence-to-Sequence Model.](https://aclanthology.org/2020.findings-emnlp.63/) _Findings of the Association for Computational Linguistics: EMNLP 2020_, pages 708-718, November 2020.

Today, it remains a competitive baseline.

The monoT5 model was not evaluated on TREC DL19 and DL20 in the papers above.
The closest published figures are from:

> Sahel Sharifymoghaddam, Ronak Pradeep, Andre Slavescu, Ryan Nguyen, Andrew Xu, Zijian Chen, Yilin Zhang, Yidi Chen, Jasper Xian, and Jimmy Lin. [RankLLM: A Python Package for Reranking with LLMs.](https://dl.acm.org/doi/10.1145/3726302.3730331) _Proceedings of the 48th International ACM SIGIR Conference on Research and Development in Information Retrieval (SIGIR 2025)_, pages 3681-3690, July 2025, Padua, Italy.

You can find monoT5 results for TREC DL19 and DL20 in Table 1, row (1).
However, that table reports results with `monot5-3b-msmarco-10k`, which is a larger model.
This 3B model is painfully slow on a CPU (if it runs at all) and does not fit on Colab's free T4 runtime.
Instead, this lesson uses the smaller `monot5-base-msmarco` model.
Therefore, the nDCG@10 scores you obtain here will be slightly lower than in the paper since you're using a smaller model.

From [earlier in the onboarding lessons](https://github.com/castorini/anserini/blob/master/docs/start-here.md), you already learned about evaluating the quality of a ranked list using different metrics.
Here, we are using a metric called nDCG@10.
With only BM25 as the first-stage retriever, we get an nDCG@10 of 0.5058 for TREC DL19 and 0.4796 for TREC DL20.
These scores establish baselines for reranking; i.e., we want our reranker to improve upon them.

### TREC DL19

Assuming you've already got RankLLM installed, you should be able to run the following:

```bash
rank-llm rerank \
  --model-path castorini/monot5-base-msmarco \
  --dataset dl19 \
  --retrieval-method bm25 \
  --top-k-candidates 100 \
  --context-size 512
```

Three things happen, and you'll see each in the output:

1. **Retrieve** — the driver performs first-stage retrieval using BM25, returning 100 documents per query.
Here, to minimize dependencies, RankLLM downloads cached results from a [Hugging Face dataset](https://huggingface.co/datasets/castorini/rank_llm_data).
2. **Rerank** — the driver performs reranking with monoT5, as described above.
3. **Evaluate** — the driver finally invokes `trec_eval` to compute nDCG using the DL19 relevance judgments.

The actual prompt template used for each call is stored in [`monot5_template.yaml`](../src/rank_llm/rerank/prompt_templates/monot5_template.yaml).

The tail of the output should look like:

```text
ndcg_cut_1              all     0.7984
ndcg_cut_5              all     0.7458
ndcg_cut_10             all     0.7043
```

Compare this result with the corresponding BM25 + monoT5 result in Table 1, row (1).
The nDCG@10 score is a bit lower with the smaller model used here.

However, compare against the nDCG@10 score of 0.5058 with BM25 alone: the reranker improved the quality of the ranked list substantially by just reordering the top 100 documents from BM25.
This improvement &mdash; a "cheap" first stage to narrow the field, a "smarter" (but more computationally expensive) reranker to improve the ranking &mdash; is the entire point of the retrieve-then-rerank architecture (and multi-stage retrieval in general).
In subsequent lessons, we'll build on this idea to introduce listwise rerankers.

Record the score you obtain; you'll need it later for the reproduction log, where we'll ask you to document your reproduction attempt.

### TREC DL20

Now run the same pipeline on TREC DL20:

```bash
rank-llm rerank \
  --model-path castorini/monot5-base-msmarco \
  --dataset dl20 \
  --retrieval-method bm25 \
  --top-k-candidates 100 \
  --context-size 512
```

The tail of the output should look like:

```text
ndcg_cut_1              all     0.8210
ndcg_cut_5              all     0.7045
ndcg_cut_10             all     0.6771
```

The same pattern holds for DL20: compared with the corresponding BM25 + monoT5 result in Table 1, row (1), the result here is also expected to be slightly lower.
However, we've substantively improved over the BM25 baseline, which achieves an nDCG@10 of 0.4796.

Record the score you obtain; you'll need it later for the reproduction log, where we'll ask you to document your reproduction attempt.

## BYOGPU

BYOGPU stands for "Bring Your Own GPU".

You need a GPU to complete the entire RankLLM onboarding sequence.

To be more precise, it is possible to run monoT5 directly on the CPU (or on Google Colab using the free T4 GPU).
However, subsequent lessons (e.g., RankZephyr) require you to have access to a GPU.
Unfortunately, there's no reasonable workaround.
We are not in a position to provide GPUs for everyone who wishes to work through these onboarding lessons or join our research group.
We simply don't have enough resources.

However, we can offer two alternatives:

- Purchase a [Google Colab Pro](https://colab.research.google.com/) subscription for $13.99 CAD.
- Start with free credits offered by [Modal](http://modal.com/).

To be clear, for this lesson, monoT5 can be run on Google Colab using the _free_ T4 GPU, but subsequent lessons in the sequence require a more capable GPU that's not available on the free tier.

Obviously, _free_ (via Modal) is better than having to pay (via Google Colab Pro).
However, just recognize that Modal is a startup, and the terms of the offer might arbitrarily change...

GPUs are a fact of life for every aspiring deep learning researcher.
In the same way we expect you to have access to a computer when going through these lessons, we expect you to have access to a GPU.
Instructions for both are provided below.

## Reranking on Colab (Optional)

A GPU speeds up monoT5 reranking, and the [Google Colab CLI](https://github.com/googlecolab/google-colab-cli) is the easiest way to access one if you don't have suitable hardware locally.
It lets you provision Colab GPU runtimes, run code on them, and pull results back &mdash; all from your own terminal, no browser notebook involved.

The CLI supports **Linux and macOS only** (no Windows).
Install it with `uv`:

```bash
uv tool install google-colab-cli
```

The first command that contacts Colab will walk you through authenticating with your Google account.

Now provision your first runtime.
The command `colab new` allocates a VM and registers it as a named session; every later command addresses that session with `-s`:

```bash
colab new -s rankllm --gpu T4
```

A T4 is available on the free tier (subject to availability).
Check what you got:

```bash
colab status -s rankllm
```

The command `colab exec` sends Python code to the session's Jupyter kernel &mdash; from stdin or from a local `.py` file with `-f` (the file is read locally and transmitted).
Say hello:

```bash
echo "print('hello from Colab')" | colab exec -s rankllm
```

Two quirks worth knowing before you run anything serious:

- A freshly provisioned kernel sometimes drops the first connection (`Connection was lost`).
  This is harmless — just re-run the command.
- The command `colab exec` has a 30-second default timeout.
  Long-running work needs an explicit `--timeout` (in seconds), as shown in the environment setup below.

Confirm the GPU is really there:

```bash
echo "import subprocess; print(subprocess.check_output(['nvidia-smi', '-L'], text=True))" | colab exec -s rankllm
```

You should see something like `GPU 0: Tesla T4 (UUID: ...)`.

### Setting Up the Environment on Colab

Environment setup is boilerplate, so it's prepackaged as [`scripts/colab_setup.py`](../scripts/colab_setup.py).
The script installs JDK 21 (Pyserini sits on Anserini, which is Java), clones `rank_llm`, and installs it with `uv` (as recommended in the [README](../README.md)) with the `pyserini` and `vllm` extras.
Everything else the pipeline needs is downloaded and cached on first use.
From the root of your `rank_llm` local clone, send the script to the session with an explicit timeout; installation might take a few minutes:

```bash
colab exec -s rankllm -f scripts/colab_setup.py --timeout 3600
```

Do skim [the setup script](../scripts/colab_setup.py) to understand what it's doing.
Beyond the setup commands, it has to work around the Colab kernel only forwarding Python-level stdout: the OS-level output of child processes (`apt`, `git`, `curl`, `uv`) is invisible unless the script captures and re-prints it, which is what its small `sh()` helper does.
Without that, a failing install would die silently and you'd have nothing to debug with.

Wait for the final `setup ok`.

### Running the Reranking Pipeline on Colab

You should run the actual experiment interactively, not through a wrapper.
The command `colab ssh` opens an SSH shell on the VM:

```bash
colab ssh -s rankllm
cd /content/rank_llm
```

You can now run the `rank-llm` commands above.

Now that we have run the pipeline for both datasets, before leaving the VM, pack up the run artifacts (the TREC run files and JSONL results), then exit the console:

```bash
tar czf /content/rerank_results.tar.gz -C /content/rank_llm rerank_results
exit
```

### Wrapping Up on Colab

Back on your machine, pull the archive, unpack it, and poke around — these are the same artifacts you'll be working with throughout onboarding:

```bash
colab download -s rankllm /content/rerank_results.tar.gz ./rerank_results.tar.gz
tar xzf rerank_results.tar.gz
```

Then release the VM and confirm nothing is left running:

```bash
colab stop -s rankllm
colab sessions
```

## Reranking on Modal (Optional)

[Modal](https://modal.com) rents GPUs by the second, driven entirely from your terminal.
Its Starter plan includes $30 of credits per month.
Modal requires a payment method on file, and A100s do not start without one.
In your workspace's billing settings, set the spend limit to $0, so nothing is billed past your credits.

Install the Modal CLI with `uv` and log in:

```bash
uv tool install modal
modal setup
```

On Intel Macs, the CLI currently needs a cbor2 pin: `uv tool install --python 3.12 --with "cbor2<6" modal` (reported by [@GuranshSinghKohli](https://github.com/GuranshSinghKohli)).

### Setting Up the Environment on Modal

Environment setup is prepackaged in [`scripts/modal_setup.py`](../scripts/modal_setup.py).
From the root of your rank_llm clone, run the setup check:

```bash
modal run scripts/modal_setup.py
```

The first run builds the image, which takes a few minutes; later runs reuse it.
Wait for the final `setup ok`.

Do skim [the file](../scripts/modal_setup.py); it's about 100 lines.
The vLLM parts matter in the later lessons, not for monoT5:

- The image installs the exact versions in the repo's [`uv.lock`](../uv.lock) with `uv sync`, using the `vllm` and `pyserini` extras, so it tracks the repo's current dependencies rather than older pins.
- `build-essential` is there because Triton compiles a small C stub at runtime.
- `VLLM_WORKER_MULTIPROC_METHOD=spawn`: vLLM starts its engine process after CUDA is initialized, and a forked process cannot re-initialize CUDA.
- The Modal Volume `rank-llm-onboarding-cache`, mounted at `/cache`, keeps model weights and indexes across sessions, so they download once.
- The image copies your clone's `src/`, so the commit for your reproduction log entry is your local HEAD; commit or stash any changes under `src/` first.

### Running the Reranking Pipeline on Modal

Open a shell on an A100 with that image and volume:

```bash
modal shell scripts/modal_setup.py::shell
```

Inside the shell, confirm the GPU is really there, then move to the repo:

```bash
nvidia-smi
cd /opt/rank_llm
```

The `nvidia-smi` output names the card and the driver version.
Note them alongside your results, since scores can differ across GPUs (see [GPU variability](gpu-variability.md#reranking-effectiveness-with-rankzephyr-20261127)).

You can now run the `rank-llm` commands above.
The first run of each command downloads the model and index into the volume; later sessions reuse them.

The shell bills for the A100 for as long as it is open, so exit when you are done.
It also closes after 1 hour; re-running `modal shell` gives you a fresh one with the volume intact.

Before leaving, copy the run artifacts (the TREC run files and JSONL results) to the volume, then exit:

```bash
cp -r rerank_results /cache/
exit
```

### Wrapping Up on Modal

Back on your machine, pull the results from the volume and poke around:

```bash
modal volume get rank-llm-onboarding-cache /rerank_results .
```

Then confirm nothing is left running and see what you spent.
The shell shows up as an app named `modal shell` in both:

```bash
modal app list
modal billing report --for today
```

## Adding to the Reproduction Log

Before moving on to [the RankZephyr lesson](onboarding-rz.md), record your scores and add an entry to the "Reproduction Log" at the bottom of this page.

Add your `ndcg_cut_10` scores for DL19 and DL20 to the tables below (under "Observed Scores").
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

| monoT5 DL19 | Frequency |
|-------------|-----------|
| 0.7043      | 16        |

| monoT5 DL20 | Frequency |
|-------------|-----------|
| 0.6771      | 18        |

### Entries

+ Results reproduced by [@dawoodkhandev](https://github.com/dawoodkhandev) on 2026-08-06 (commit [`e2ceebe`](https://github.com/castorini/rank_llm/commit/e2ceebe68126430c0960f7282e14c709865d66cb))
+ Results reproduced by [@Evan-Lowry](https://github.com/Evan-Lowry) on 2026-08-27 (commit [`8ad18be`](https://github.com/castorini/rank_llm/commit/8ad18be76c90aa97ffae50b84dbc326bedc724fd))
+ Results reproduced by [@iwis19](https://github.com/iwis19) on 2026-09-02 (commit [`a0f85a9`](https://github.com/castorini/rank_llm/commit/a0f85a9632bed3de9f7f151ed4206dce73417b86))
+ Results reproduced by [@MankyDanky](https://github.com/MankyDanky) on 2026-10-11 (commit [`1e6105b`](https://github.com/castorini/rank_llm/commit/1e6105b0cb4adfae7bbb65fe8c725a922a33752f))
+ Results reproduced by [@nabirarashid](https://github.com/nabirarashid) on 2026-10-15 (commit [`4c586c2`](https://github.com/castorini/rank_llm/commit/4c586c24dd4ba5e4995e3dc681730b0d0cd1f2aa))
+ Results reproduced by [@GuranshSinghKohli](https://github.com/GuranshSinghKohli) on 2026-10-17 (commit [`4c586c2`](https://github.com/castorini/rank_llm/commit/4c586c24dd4ba5e4995e3dc681730b0d0cd1f2aa))
+ Results reproduced by [@ricky42613](https://github.com/ricky42613) on 2026-10-29 (commit [`1bb8b71`](https://github.com/castorini/rank_llm/commit/1bb8b711a5c9d84e36ce0f0834f598d46426d370))
+ Results reproduced by [@tanvirsarao](https://github.com/tanvirsarao) on 2026-11-18 (commit [`e4d3035`](https://github.com/castorini/rank_llm/commit/e4d3035b024f353632598d862c0b0b40c3ccd496))
+ Results reproduced by [@Quaden2307](https://github.com/Quaden2307) on 2026-12-01 (commit [`143ace0`](https://github.com/castorini/rank_llm/commit/143ace067bc6bc782a950d71b80e0777dcb4fc7c))
+ Results reproduced by [@karanverma](https://github.com/karanverma) on 2026-12-13 (commit [`a345f4a`](https://github.com/castorini/rank_llm/commit/a345f4ad750c81ce4d9cfc498949b97203c1999b))
+ Results reproduced by [@ErfanMohammdpour](https://github.com/ErfanMohammdpour) on 2026-12-14 (commit [`a345f4a`](https://github.com/castorini/rank_llm/commit/a345f4ad750c81ce4d9cfc498949b97203c1999b))
+ Results reproduced by [@phl-blu](https://github.com/phl-blu) on 2026-12-14 (commit [`a345f4a`](https://github.com/castorini/rank_llm/commit/a345f4ad750c81ce4d9cfc498949b97203c1999b))
+ Results reproduced by [@oma452](https://github.com/oma452) on 2026-12-14 (commit [`a345f4a`](https://github.com/castorini/rank_llm/commit/a345f4ad750c81ce4d9cfc498949b97203c1999b))
+ Results reproduced by [@Md7tz](https://github.com/Md7tz) on 2026-12-14 (commit [`a345f4a`](https://github.com/castorini/rank_llm/commit/a345f4ad750c81ce4d9cfc498949b97203c1999b))
+ Results reproduced by [@Anushagarg25](https://github.com/Anushagarg25) on 2026-12-15 (commit [`a345f4a`](https://github.com/castorini/rank_llm/commit/a345f4ad750c81ce4d9cfc498949b97203c1999b))
+ Results reproduced by [@nahid2003131](https://github.com/nahid2003131) on 2026-12-16 (commit [`4c72d2a`](https://github.com/castorini/rank_llm/commit/4c72d2a6d9eb4cb989a0249e776a84e8dffdb62d))
+ Results reproduced by [@MuhammadBilalKhan267](https://github.com/MuhammadBilalKhan267) on 2026-12-17 (commit [`4c72d2a`](https://github.com/castorini/rank_llm/commit/4c72d2a6d9eb4cb989a0249e776a84e8dffdb62d))
+ Results reproduced by [@afroza-akter-cuet](https://github.com/afroza-akter-cuet) on 2026-12-22 (commit [`009bd6e`](https://github.com/castorini/rank_llm/commit/009bd6e901c6843207cd31301c5e007252387f4e))
+ Results reproduced by [@s4natk](https://github.com/s4natk) on 2026-12-31 (commit [`90fa463`](https://github.com/castorini/rank_llm/commit/90fa4638015e8521cb3dea2aaa40e28178c6c137))
+ Results reproduced by [@stallionn](https://github.com/stallionn) on 2027-01-02 (commit [`b398f87`](https://github.com/castorini/rank_llm/commit/b398f87a1a1edbb8f52fbc4c137b42996445b994))
