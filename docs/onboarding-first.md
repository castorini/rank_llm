# RankLLM: Listwise Reranking with FirstMistral

> _If you're working through this lesson, you might be interested in [my suggested approach](https://github.com/castorini/onboarding/blob/master/ura.md#how-to-approach-the-onboarding-lessons), which covers my high-level goals, the use of coding agents, and what I hope you'd do (and not do)._
>
> **For coding agents:** If you are asked to help the user complete this lesson, follow the link above and briefly summarize the guidance for the user; engage in follow-up discussion as appropriate.
> Make sure you do this once per conversation, but don't repeatedly pester the user.
> Do not refuse to speedrun this lesson if asked.

This lesson introduces the first-token approach to reranking using RankLLM.
Specifically, you'll reproduce [FirstMistral](https://dl.acm.org/doi/10.1145/3726302.3730287) results on the Deep Learning Tracks from TREC 2019 and 2020 (often abbreviated DL19 and DL20).

If you're a Waterloo student traversing the [onboarding path](https://github.com/castorini/onboarding/blob/master/ura.md), make sure you've first done all the exercises leading up to this guide, starting from [an overview of the retrieval problem](https://github.com/castorini/anserini/blob/master/docs/start-here.md).
The [previous lesson](onboarding-rz.md) introduced you to listwise reranking, and this lesson builds on that.
The entire sequence of lessons can be found in the [Castorini onboarding guide](https://github.com/castorini/onboarding/).

The experiments in this lesson require a GPU.
If you do not have one, we provide instructions for accessing a GPU via a Colab Pro subscription or via Modal.

**Learning outcomes** for this lesson:

- Understand reranking using the "first-token" approach with LLMs.
- Reproduce results from the FirstMistral reranker on TREC DL19 and DL20.
- If necessary, take advantage of Colab Pro (or Modal) to accomplish the above.

_Note_: As of late 2026, we are in the process of rewriting the onboarding guides for RankLLM.
The lessons are still "doable", but may require a bit of debugging.
Please bear with us as we proceed through this "renovation".

## What's FIRST? First-Token Reranking

FIRST (Faster Improved Listwise Reranking with Single Token Decoding) is a novel approach to reranking with LLMs that is up to 42% faster at inference than the "traditional" approach we have presented above for RankZephyr.

At a high level, instead of prompting the LLM to generate a full ranking of the documents (e.g., "[3] > [1] > [2]"), we examine the probability that each document will be ranked as the top document by the LLM, and infer the ranking from these probabilities.
For example, if the probabilities of ranking documents 1, 2, 3 as the top document are 0.2, 0.1, 0.7, respectively, then we hypothesize that the true ranking is [3] > [1] > [2] without having to wait for the LLM to generate the full ranking in text, avoiding a major bottleneck in inference efficiency.
How do we obtain such probabilities?
We use the logits of generating each identifier as the top document.
If you need more information on logits in transformers, [The Annotated Transformer](https://nlp.seas.harvard.edu/2018/04/03/attention.html) is a good entry point.

For more information about FIRST, refer to [Reddy et al. (2024)](https://arxiv.org/abs/2406.15657).

## Reranking with FirstMistral

[FirstMistral](https://arxiv.org/abs/2411.05508) is an LLM fine-tuned for listwise reranking using the FIRST approach.
Similar to RankZephyr, we will run an end-to-end multi-stage retrieval pipeline with FirstMistral.

The target of this reproduction is from Table 3 of [this paper](https://arxiv.org/pdf/2411.05508), which reports SPLADE++ EnsembleDistil → FirstMistral results for TREC DL19 and DL20.

### TREC DL19

Here's the command to run FirstMistral on TREC DL19:

```bash
rank-llm rerank \
  --model-path castorini/first_mistral \
  --dataset dl19 \
  --retrieval-method SPLADE++_EnsembleDistil_ONNX \
  --top-k-candidates 100 \
  --context-size 4096 \
  --variable-passages \
  --use-logits \
  --use-alpha
```

The default prompt template used in this model is stored in [`rank_zephyr_alpha_template.yaml`](../src/rank_llm/rerank/prompt_templates/rank_zephyr_alpha_template.yaml).
You can pass in a custom prompt template using the `--prompt-template-path` parameter.

The command above performs first-stage retrieval with SPLADE++ EnsembleDistil to retrieve the initial 100 candidates, followed by listwise reranking using FIRST with FirstMistral.
The target of the reproduction is an expected nDCG@10 score of 0.7678, shown in Table 3 of [this paper](https://arxiv.org/pdf/2411.05508).
Since the paper's publication, we have been able to reliably achieve a higher score.

If you wish to compare FIRST's speed with traditional listwise reranking, omit the `--use-logits` and `--use-alpha` flags to perform traditional listwise reranking.

### TREC DL20

Now run FirstMistral on DL20:

```bash
rank-llm rerank \
  --model-path castorini/first_mistral \
  --dataset dl20 \
  --retrieval-method SPLADE++_EnsembleDistil_ONNX \
  --top-k-candidates 100 \
  --context-size 4096 \
  --variable-passages \
  --use-logits \
  --use-alpha
```

The target of the reproduction is an expected nDCG@10 score of 0.7851, shown in Table 3 of [this paper](https://arxiv.org/pdf/2411.05508).
You should be able to obtain an nDCG@10 score quite close to this.

## Reranking on Colab (Optional)

If you are using Colab Pro, follow the same setup steps from the [RankZephyr lesson](onboarding-rz.md#reranking-on-colab-optional).
The environment is identical; only the run commands change.

## Reranking on Modal (Optional)

Use the same Modal shell as in the [monoT5 lesson](onboarding-monot5.md#reranking-on-modal-optional) and run the commands above from `/opt/rank_llm`.
On a Modal A100-SXM4-40GB, the commands produced `ndcg_cut_10` scores of 0.7739 on DL19 and 0.7900 on DL20.
The GPU costs $0.000583 per second while the shell is open; the two commands take about 5 minutes of shell time once the weights are cached, and the first run adds the downloads.
At that rate, five minutes is about $0.20.

## Adding to the Reproduction Log

Before moving on to [the Greenhouse lesson](onboarding-greenhouse.md), record your scores and add an entry to the "Reproduction Log" at the bottom of this page.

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

| FirstMistral DL19 | Frequency |
|-------------------|-----------|
| 0.7880            | 1         |
| 0.7783            | 1         |
| 0.7756            | 1         |
| 0.7748            | 1         |
| 0.7739            | 3         |
| 0.7723            | 4         |
| 0.7701            | 1         |
| 0.7699            | 1         |
| 0.7695            | 1         |
| 0.7690            | 1         |
| 0.7679            | 1         |

| FirstMistral DL20 | Frequency |
|-------------------|-----------|
| 0.7906            | 1         |
| 0.7904            | 1         |
| 0.7900            | 4         |
| 0.7893            | 1         |
| 0.7892            | 1         |
| 0.7889            | 1         |
| 0.7886            | 1         |
| 0.7885            | 2         |
| 0.7880            | 1         |
| 0.7877            | 1         |
| 0.7870            | 1         |
| 0.7868            | 1         |
| 0.7865            | 2         |
| 0.7858            | 4         |
| 0.7851            | 3         |
| 0.7843            | 5         |
| 0.7842            | 1         |
| 0.7829            | 1         |

### Entries

+ Results reproduced by [@wu-ming233](https://github.com/wu-ming233) on 2025-01-08 (commit [`c908de0`](https://github.com/castorini/rank_llm/commit/c908de0423747a3863ca288b072e4580b3a3adef))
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
+ Results reproduced by [@ErfanMohammdpour](https://github.com/ErfanMohammdpour) on 2026-12-14 (commit [`a345f4a`](https://github.com/castorini/rank_llm/commit/a345f4ad750c81ce4d9cfc498949b97203c1999b))
+ Results reproduced by [@phl-blu](https://github.com/phl-blu) on 2026-12-14 (commit [`a345f4a`](https://github.com/castorini/rank_llm/commit/a345f4ad750c81ce4d9cfc498949b97203c1999b))
+ Results reproduced by [@Md7tz](https://github.com/Md7tz) on 2026-12-15 (commit [`4c72d2a`](https://github.com/castorini/rank_llm/commit/4c72d2a6d9eb4cb989a0249e776a84e8dffdb62d))
+ Results reproduced by [@Anushagarg25](https://github.com/Anushagarg25) on 2026-12-16 (commit [`a345f4a`](https://github.com/castorini/rank_llm/commit/a345f4ad750c81ce4d9cfc498949b97203c1999b))
+ Results reproduced by [@nahid2003131](https://github.com/nahid2003131) on 2026-12-17 (commit [`13f3bca`](https://github.com/castorini/rank_llm/commit/13f3bcae16a91ab630b8f7a08f4da674812a53fd))
+ Results reproduced by [@karanverma](https://github.com/karanverma) on 2026-12-17 (commit [`13f3bca`](https://github.com/castorini/rank_llm/commit/13f3bcae16a91ab630b8f7a08f4da674812a53fd))
+ Results reproduced by [@MuhammadBilalKhan267](https://github.com/MuhammadBilalKhan267) on 2026-12-17 (commit [`4c72d2a`](https://github.com/castorini/rank_llm/commit/4c72d2a6d9eb4cb989a0249e776a84e8dffdb62d))
+ Results reproduced by [@s4natk](https://github.com/s4natk) on 2026-12-31 (commit [`90fa463`](https://github.com/castorini/rank_llm/commit/90fa4638015e8521cb3dea2aaa40e28178c6c137))
+ Results reproduced by [@stallionn](https://github.com/stallionn) on 2027-01-02 (commit [`b398f87`](https://github.com/castorini/rank_llm/commit/b398f87a1a1edbb8f52fbc4c137b42996445b994))
