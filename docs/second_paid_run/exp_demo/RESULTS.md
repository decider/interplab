# exp_demo: results

## Short answer

The primary measure heldout_auc is 1; the bar (heldout_auc >= 0.9) is met.

On the real model, yes: the layer-1 neuron that best separated lists of numbers from plain sentences on the 12 fit texts also separated the 12 held-out texts completely. This is the study the free quickstart runs on the tiny test model, where the same check fails (0.61). It ran here to prove that the built-in `record` operation works on a rented GPU. Its bar was not part of this run's pass rule.

## Setup

Question: Do some layer-1 neurons fire differently on lists of numbers than on plain sentences, on texts they were not chosen on?

Arms: numbers (treatment), words (control).
Cap 2.00 USD; worst case 1.29 USD; spec `be12d0c4378d`.

## Results

| Measure | Value |
|---|---|
| fit_auc_gap | 0.5 |
| heldout_auc (primary) | 1 |
| n_neurons | 9728 |
| shuffle_p | 0.005 |

Spent: 0.0087 USD (receipts/costs.jsonl). Numbers: results/analysis.json.

## What it means

Neuron 144 of layer 1 was picked on the fit texts (fit AUC 1.0) and scored 1.0 on the held-out texts. Of 200 label shuffles put through the same pick-then-score procedure, one scored as high (p 0.005; the shuffles averaged 0.51 and their 95th percentile was 0.81). The layer has 9,728 neurons. On the tiny random test model the pick scores 0.61 on held-out texts, which is what the quickstart shows on purpose. Each unit wrote a small array of activations. The kit uploaded the 24 arrays, checked them, deleted them from the local disk and fetched them back, with a checksum check, for this analysis.

## Limits

One model, one layer, 12 held-out texts (6 of each kind): a lead, not a result. Lists of numbers and plain sentences differ in many surface ways, so a neuron that tells them apart is not surprising. The value of this run is that the `record` operation, the upload, the local delete and the fetch-back all worked on real hardware and real storage.
