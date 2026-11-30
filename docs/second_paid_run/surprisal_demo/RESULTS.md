# surprisal_demo: results

## Short answer

The primary measure auc_shuffled_higher is 0.9988; the bar (auc_shuffled_higher >= 0.9) is met.

Yes, again. For every one of the 40 sentences, the shuffled form was more surprising to Qwen3-4B than the sentence as written. The numbers are the same as in the first paid run. This is a known-answer check: the point was to prove that a study's own operation still runs on a rented GPU after the code changed.

## Setup

Question: Is a sentence with its words shuffled more surprising to the model than the same sentence as written?

Arms: shuffled (treatment), original (control).
Cap 3.50 USD; worst case 2.58 USD; spec `90cbb39d8dff`.

## Results

| Measure | Value |
|---|---|
| auc_shuffled_higher (primary) | 0.9988 |
| mean_gap_nats | 3.837 |
| n_texts | 40 |
| share_pairs_higher | 1 |

Spent: 0.0089 USD (receipts/costs.jsonl). Numbers: results/analysis.json.
This study started the GPU, so it also carries the machine's boot, idle and close time: 0.1563 USD (the machine is closed). To settle in the ledger: 0.1652 USD. The whole machine cost 0.2277 USD, an upper bound from its receipt.

## What it means

A sentence with its words in a random order had a mean surprisal 3.84 nats a token higher than the same sentence as written. Across all pairs of one shuffled and one written sentence, the shuffled one was the more surprising in 99.9% of them (AUC 0.9988), and in 40 of 40 pairs of a sentence with its own shuffled form. The first run gave the same values, as it should: nothing here is sampled. The operation (`surprisal_ops.py`) is the study's own file: the kit shipped it to the host and loaded it there.

## Limits

One model, 40 short sentences, one random order a sentence. It is a check of the machinery, not a finding about language models. The 8 units took 46 seconds on the GPU, model load included.
