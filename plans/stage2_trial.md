# Stage 2: a four-week private trial of the free part (no spend)

Written 29 Nov 2026, before any tester has the kit. Stage 2 spends no money, makes no paid launch and publishes
nothing. We never contact anyone: the project lead picks the testers and sends the invitation.

## Question

Can about five people who run GPU studies with a coding agent get the free part of the kit running alone, write a plan
for a study they really mean to run, and get checks and a worst-case cost that are right? Which rules fire wrongly?

## Who

About five testers, picked and invited by the project lead. Each runs GPU studies with a coding agent. They get a new
private repository that holds only the kit, with fresh git history, made by `tools/export_fresh.py` (below).
Paid routes stay off: testers never pass `--experimental` and set no provider key.

## What they do

Read [docs/TESTERS.md](../docs/TESTERS.md), then in order:

1. Run the free quickstart in the README (about 30 minutes) and note the start and end time.
2. Write a plan for a study they really mean to run (1 to 2 hours), and run `validate`, `smoke` and `cost` on it.
3. Report each wrong rule, wrong refusal, missed cost or unclear step with the forms in `.github/ISSUE_TEMPLATE/`.
4. Fill in the exit form at the end of week four.

A security problem goes by the private route in [SECURITY.md](../SECURITY.md). A problem on a Mac counts as a bug.

## Making the repository

Run this from a checkout of the project that holds `research-kit/`. The tool needs only git. It uses no network, never
pushes, and makes nothing if its scan finds a known private-detail shape that is not on its allow list.

```
python -m tools.export_fresh --source <checkout> --ref HEAD --out <new empty folder>
```

It copies `research-kit/` at that ref with `git archive`, scans the text of every file, every file name and every symlink
name and target for known shapes (key shapes, secret assignments, email addresses, user@IP, links to the assistant's
web pages, dataset paths, home folders, code host and model hub account links, model names), then makes one commit, "Initial import", by
"studygate authors" with a placeholder no-reply address. It also checks that the result has one commit and no ignored
or untracked file. The scan rules and the allow list are data at the top of the file. The scan finds only those shapes, so
the project lead also reads the exported files before the push. The project lead then creates a
private repository by hand, adds the remote, pushes, and adds the testers with read access.
The labels `trial`, `quickstart`, `wrong-rule` and `exit` must be created in the new repository, because the issue
forms name them and a new repository has none of them.

## Measures

Counts for the pass test (each tester is one row in the tally sheet):

- **A.** testers who finished the quickstart alone in 30 minutes or less (of 5).
- **B.** testers who wrote a plan for a real study of their own (of 5).
- **C.** testers who said they would use the kit on their next paid study (of 5; a lead, not proof).
- **D.** serious problems still open at the end: a wrong refusal, a missed cost or a leak.

We also count which GPU provider and tools each tester uses, and log every rule that fired wrongly. At the end we fix
the top five problems.

### Tally sheet

One row for each tester, kept by the project lead. No names: use the letters T1 to T5.

| Tester | OS and Python | Quickstart minutes | Finished alone (yes/no) | Plan for a real study (yes/no) | Ran validate, smoke, cost (yes/no) | Would use on next paid study (yes/no/unsure) | GPU provider | Other tools | Wrong rules filed | Serious (open) | Top problem |
|---|---|---|---|---|---|---|---|---|---|---|---|
| T1 | | | | | | | | | | | |
| T2 | | | | | | | | | | | |
| T3 | | | | | | | | | | | |
| T4 | | | | | | | | | | | |
| T5 | | | | | | | | | | | |

A second, short table lists each wrong rule once: rule id, how many testers hit it, serious or not, fixed or open.

## Pass test (within four weeks)

- At least 4 of 5 finish the quickstart alone in 30 minutes or less (A >= 4).
- At least 3 of 5 write a plan for a real study (B >= 3).
- At least 2 of 5 say they would use it on their next paid study (C >= 2; a lead, not proof).
- No more than 2 serious problems stay open (D <= 2).

## Stop rule

Fewer than 2 of 5 write their own plan (B < 2): keep the kit private, write up what we learned, and stop.

In between (the pass test is not met, but B is at least 2): the project lead chooses to stop, or to ask three more
people.

## Cost

0 USD. No paid route, no provider key, no API key. The only cost is the testers' own time.

## Invitation draft

For the project lead to paste and edit. Fill the placeholders. It links nothing private.

> Subject: A four-week private trial of a research kit
>
> Hi <name>,
>
> I am looking for about five people who run GPU studies with a coding agent to try a small research kit for four
> weeks, from <start date> to <end date>. It checks a study plan before money is spent, caps the run and keeps a
> record. You would try only the free part: nothing in the trial spends money, and you do not need a GPU account or a key.
>
> What I would ask: run the quickstart (about 30 minutes), write a plan for a study you really mean to run (1 to 2
> hours), check it with the kit, and tell me which rules or messages looked wrong. Then fill in a short form at the end.
>
> It is private and free, provided as is, with no promise of support. Please do not share the code or the repository.
> It is early software, and it was tested on Linux; a problem on a Mac counts as a bug, so please tell me.
>
> If you are in, tell me your GitHub handle and I will add you to the private repository: <repository link>.
> Start with `docs/TESTERS.md` there.
>
> Thanks,
> <your name>
