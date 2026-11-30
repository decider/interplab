# length_demo: results

## Short answer

The primary measure auc_detailed_longer is 1; the bar (auc_detailed_longer >= 0.9) is met.

Yes. Every answer under the "detailed" instruction was longer than every answer under the "brief" instruction. This is a known-answer check of the sampling path: generation caps, a free grader, and an LLM judge under a cap.

## Setup

Question: Does a one-line instruction about length change how long the model's answers to everyday questions are?

Arms: detailed (treatment), brief (control).
Cap 2.00 USD; worst case 1.47 USD; spec `5b1407d84a78`.

## Results

| Measure | Value |
|---|---|
| auc_detailed_longer (primary) | 1 |
| auc_judge_detailed | 1 |
| cut_at_cap_share | 0 |
| mean_tokens_brief | 27 |
| mean_tokens_detailed | 171.9 |
| n_replies | 48 |

Spent: 0.0582 USD (receipts/costs.jsonl). Numbers: results/analysis.json.

## What it means

The 24 detailed answers had 135 to 207 tokens (mean 171.9). The 24 brief answers had 18 to 39 tokens (mean 27.0). No answer hit the 600-token cap. The LLM judge, which saw only the answer text, agreed: it scored the detailed answers 7 to 10 and the brief ones 1 to 3 (AUC 1.0, exploratory). The judge made 45 paid calls for 48 answers, because three answers were word-for-word repeats and the reply cache answered those. The judge cost 0.0039 USD of its 0.50 USD cap.

## Limits

One model, 12 everyday questions, 2 samples each, sampled at temperature 0.7 with thinking off. Any capable chat model should pass, so this checks the machinery. The longest answer was 207 tokens, so a cap of about 420 tokens would have met the kit's rule of twice the longest message; no pilot had been run, and the cap was set at 600.
