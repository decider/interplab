---
name: record-learning
description: Add a learnings entry for a finished experiment to learnings/ - question, what ran, result with numbers, cost, lesson. Use after every results doc, null and negative results included.
---

# Record a learning

`learnings/` keeps one short file per experiment, so the next agent sees what was tried, what the bar was, what
happened and what to do differently, without reading every results doc.
[learnings/TEMPLATE.md](../../learnings/TEMPLATE.md) is the format; this skill is the procedure.

## Steps

1. Copy the template: `cp learnings/TEMPLATE.md learnings/<YYYY-MM-DD>-<id>.md`. The date is the day the experiment
   ran (UTC); the id is a short slug, usually the study id.
2. Fill in the front matter: `id`, `date`, `study`, `question` (one sentence, in double quotes if it contains ": "),
   `verdict` (`positive`, `negative`, `null`, `in-between` or `pending`), `tags`, `cost_usd` (a number) and `links`
   (the results doc, the dataset folder `hf:<path>`).
3. Write the body in 6 to 10 lines: question, what ran, pre-registered bar, result, verdict, lesson, cost, links.
4. Add a line to the index in [learnings/README.md](../../learnings/README.md) (one row, newest first).
5. Commit the entry with the step's results.

## What makes a good entry

- **Numbers copied exactly** from `studies/<id>/results/analysis.json` or the results doc, with the bar beside them.
- **The verdict by the pre-registered rule,** not by how the result feels. A result between the bars is `in-between`
  and goes to the user.
- **A lesson someone planning the next experiment can act on,** not a summary of the result.
- **Corrections** keep the old number and add a "Correction:" line naming the doc that changed it.
- Null and negative results get the same care as wins.
- You may write a `pending` entry at pre-registration and finish it at close.
