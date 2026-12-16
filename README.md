# Inference-time-reasoning-gsm8k

# Does more inference compute help a small model reason? Greedy vs voting vs best-of-N on GSM8K

## 1. Question

Can a small open language model get better at grade-school maths by spending more compute at inference time, without any training? And how do we tell a real improvement from noise on a small test set?

I compare three ways of answering with the same model: one greedy answer, a majority vote over several sampled answers (self-consistency), and picking the sampled answer that a simple verifier scores highest (best-of-N).

## 2. Setup

- **Model:** Qwen/Qwen2.5-0.5B-Instruct, a 0.5 billion parameter instruction-tuned model, downloaded from Hugging Face. I chose a small model because I only used free cloud notebooks with limited GPU access (Kaggle, T4 x2).
- **Data:** GSM8K, 1,319 grade-school maths problems in the test split. I used the first 200 problems.
- **Prompt:** The question plus one instruction: solve step by step and end with "The answer is <number>". The final number is extracted with a regular expression. If no "answer is" pattern is found, the last number in the text is used. Outputs cut off by the length limit are scored as they are, which almost always means wrong (see Section 4).
- **Methods compared:**
  - **Greedy decoding:** always take the most likely next token. One answer per problem. Maximum 600 new tokens.
  - **Majority vote (self-consistency):** sample 8 answers per problem (temperature 0.7, top_p 0.95, up to 600 new tokens) and take the most frequent final number. Ties go to the answer that appeared first.
  - **Best-of-N with a verifier:** from the same 8 samples, pick the one with the highest mean token log-probability under the model itself.
  - **Vote over finished samples:** the same majority vote, but ignoring samples that were cut off by the length limit.
- **Statistics:** 95% confidence intervals from a bootstrap over problems (10,000 resamples). Method comparisons are paired, because all methods are scored on the same 200 problems. I also report an exact sign test on the problems where two methods disagree.

## 3. Results

Accuracy on 200 GSM8K problems:

| Method | Samples per problem | Accuracy | 95% CI |
|---|---|---|---|
| Greedy | 1 | 43.0% | 36.0 to 50.0 |
| Single random sample (mean over all samples) | 1 | 38.6% | not computed |
| Majority vote | 8 | 53.0% | 46.0 to 60.0 |
| Best-of-N, log-prob verifier | 8 | 51.5% | 44.5 to 58.5 |
| Oracle: at least one of 8 correct (upper bound) | 8 | 74.5% | not applicable |

Paired comparisons on the same 200 problems:

| Comparison | Difference | 95% CI | Problems only first / only second right | Sign test p |
|---|---|---|---|---|
| Vote vs greedy | +10.0 points | +3.5 to +16.5 | 32 / 12 | 0.0037 |
| Best-of-N vs greedy | +8.5 points | +2.5 to +14.5 | 29 / 12 | 0.0115 |
| Vote vs best-of-N | +1.5 points | -3.5 to +6.5 | 14 / 11 | 0.69 |
| Vote over finished samples vs plain vote | 0.0 points | no problem changed | 0 / 0 | 1.0 |

Accuracy of the majority vote as the number of samples grows (38.5, 38.5, 41.0, 45.0, 48.5, 50.0, 51.5, 53.0 percent for n = 1 to 8):


![Accuracy of majority vote against number of samples](vote_curve.png)

## 4. What I found

**Both sampling-based methods beat greedy decoding.** Majority voting over 8 samples is 10 points better (voting won 32 of the 44 problems where the two methods disagreed, p = 0.0037). Best-of-8 with the log-probability verifier is 8.5 points better (29 of 41, p = 0.0115). Both gains cost about 8 times the generation compute of greedy. The vote result is the stronger of the two. Since I ran four paired tests on the same problems, the best-of-N result is supported but I would not call it as firm.

**Vote and verifier cannot be told apart.** The gap between them is 1.5 points (p = 0.69), far below what 200 problems can resolve. I did not investigate why a verifier that only measures the model's own confidence works about as well as the vote.

**Individual samples are worse than greedy** (38.6% against 43.0%). Truncation is part of the reason: 64 of 1,600 sampled outputs (4.0%) hit the 600-token limit, against 5 of 200 greedy outputs (2.5%), and only 1 of the 64 was correct. But samples that finished are still correct only 40.2% of the time, so truncation explains at most about a third of the gap. I did not test the rest. Dropping truncated samples before voting gave the same answers as the plain vote on every problem.

**The vote curve** is flat from 1 to 2 samples by construction, because two voters cannot outvote the first one. It then rises, with the largest steps between 3 and 5 samples, and it is still rising at 8.

**Large headroom.** At least one of 8 samples is correct for 74.5% of problems, so a perfect selector could gain about 21.5 points over the vote. The vote closes about 40% of the gap between a random sample and this ceiling, the log-probability verifier about 36%.

## 5. Limitations

- One small model (0.5B parameters) and one dataset. Results may not transfer to larger models.
- 200 problems give wide intervals (about plus or minus 7 points per accuracy). Only differences of several points are detectable, and the 1.5 point gap between vote and verifier cannot be resolved.
- The first 200 test problems are not a random sample of GSM8K.
- The confidence intervals resample problems. They do not capture the randomness of the generated samples, so a new sampling run would shift the sampled accuracies by a few points.
- I ran four paired comparisons on the same data. The borderline result (best-of-N vs greedy, p = 0.0115) should be read with that in mind.
- Answer extraction is a heuristic. I checked a few failures by eye, not all of them. Truncated outputs are counted as wrong.
- The verifier is the model's own mean token log-probability. Other verifiers were not tested.
- Methods were not compared at equal compute. Voting and best-of-N use 8 generations per problem, greedy uses 1.

## 6. What I would do next

- Run all 1,319 test problems
- Repeat the sampling with several seeds and report the spread.
- Train a verifier: label samples as correct or wrong using the known answers and fit a classifier on the model's outputs.
- Supervised fine-tuning on verified-correct samples (rejection-sampling fine-tuning, for example with LoRA), then measure accuracy on held-out problems.
- Reinforcement learning with a verifiable reward, where the checkable final answer provides the reward signal.
- Compare methods at equal compute, for example greedy against a single sample, and vote against best-of-N at the same number of generations.

  ## Files

- `small-reasoning-model_notebook.ipynb`: the notebook that produced all results.
- `baseline_results.json`: greedy outputs and correctness for the 200 problems.
- `samples_results.json`: 8 sampled outputs per problem, with extracted answers.
- `scores.json`: mean log-probability of each sampled output.
- `vote_curve.png`: the figure in Section 3.
