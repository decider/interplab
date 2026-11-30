---
id: my-study
date: 2026-01-01
order: 1
study: my-study
question: "One sentence: what did this experiment ask?"
verdict: pending
tags: [example]
cost_usd: 0.00
links:
  - ../studies/my-study/RESULTS.md
  - hf:my-study/
---
# my-study: short title

<!--
Copy this file to learnings/<YYYY-MM-DD>-<id>.md, fill it in, then add one row to the index in README.md.
Keep the body to 6-10 lines of plain language.

Front matter:
- id: short slug, the same as the file name after the date.
- date: the day the experiment ran (UTC). order: optional integer, the position within that day.
- study: the folder name under studies/.
- verdict: positive, negative, null, in-between or pending. Decide it by the pre-registered bar, not by feel.
- tags: free words (for example pilot, gate, replication).
- cost_usd: what was spent (a number). links: the results doc (relative path) and the folder in your private dataset
  (hf:<path>).
- Put values that contain ": " or " #" in double quotes.

Copy numbers exactly from results/analysis.json or RESULTS.md. If a later doc corrects a number, keep the old one
and add a "Correction:" line saying which doc changed it.
-->

- **Question:** what the experiment asked, in plain words.
- **What ran:** one or two lines: models, data, readouts, number of units.
- **Pre-registered bar:** the bar and stop rule as written before launch, or "none".
- **Result:** the key numbers, each next to its bar.
- **Verdict:** positive / negative / null / in-between, and why in a few words.
- **Lesson:** one or two lines that someone planning the next experiment can act on.
- **Cost:** spent of cap, in USD.
- **Links:** results doc, dataset folder.
