# Tester guide

Thank you for trying the kit. This is a **private trial**: free, nothing paid, provided as is, with no promise of
support. Please do not share the code. The trial runs four weeks.

**What we want to learn.** Can you, with your coding agent, get the free part running alone, and does the kit's check of
a plan for a study you really mean to run help, or get in the way? We want the places where it is wrong or unclear.
A rule that refuses a good plan, a worst-case cost that is too low, or a docs step that lost you time is the most
useful thing you can send.

## Rules of the trial

- Use only the free part: `validate`, `smoke`, `cost` and the local demo run. **Never pass `--experimental`**, and do
  not set a GPU provider key. Nothing here needs money, an account or a key.
- Keep `INTERPLAB_TEST=1` exported in every terminal for every free command during the trial (the README sets it in
  the setup block). It means "tiny model, mock API replies, emulated hosts". Without it, `smoke` and local runs are
  refused, or need `--real-model`, which downloads the study's real model to your machine.
- Paid routes are off. If you want to try one later, that is your own decision after the trial, with your own money.
- Read [docs/LIMITS.md](LIMITS.md) first. It lists what the checks do not stop. A report of a way around a check that is
  already listed there is not a new finding.

## What to do, in order

1. **Set up and run the quickstart.** Follow "Try it in ten minutes, with no accounts" in [README.md](../README.md),
   from `uv venv` to `python -m interplab.exp report studies/exp_demo/study.json`. Your agent may do the steps.
   **Write down the clock time you start and the clock time you finish.** Budget about 30 minutes, most of it the
   one-time download of the model library.
2. **Write a plan for a study you really mean to run.** Copy `studies/exp_demo`, or follow
   [docs/FIRST_STUDY.md](FIRST_STUDY.md). Fill in `study.json` for your own question: your arms, your measure, your bar,
   the GPU type and hours you would rent, your cap. Plan on 1 to 2 hours.
3. **Check it.** Run these three from the kit folder and read every message:

   ```
   python -m interplab.exp validate studies/<your_id>/study.json
   python -m interplab.exp smoke studies/<your_id>/study.json
   python -m interplab.exp cost studies/<your_id>/study.json
   ```

   Ask: does each refusal make sense? Is the worst-case cost the real worst case for your study? If your study needs
   something the kit cannot do (for example training, or a model server), say so. That is a finding too.
4. **Report** as below, then fill in the exit form at the end of the four weeks.

## What to record

- The start and end time of the quickstart, your operating system and version, and your Python version.
- Every refusal or warning that looked wrong, with the **exact message** and the spec (or the smallest piece that still
  gives it). Mark it **serious** if it is a wrong refusal, a missed cost or a leak.
- Every step where the docs were unclear: the sentence, and what you did instead.
- Which GPU provider and tools you use now (the exit form asks).

A problem on a Mac counts as a bug. The README says macOS was not tested, so please say what you see.

## How to report

Open an issue in the trial repository and pick a form:

- [Quickstart report](../.github/ISSUE_TEMPLATE/quickstart_report.md): once, after step 1.
- [Wrong rule](../.github/ISSUE_TEMPLATE/wrong_rule.md): one for each rule, refusal, warning or cost that looked wrong.
- [Trial exit report](../.github/ISSUE_TEMPLATE/trial_exit.md): once, at the end.

Never paste a real key, token or private text into an issue; a made-up value of the same shape is enough.

For a **security problem** (a way to launch a paid GPU without the flag, a key reaching a host or a file, a record that
runs code), do not open an issue. Use the private route in [SECURITY.md](../SECURITY.md).
