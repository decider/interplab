---
name: Wrong rule
about: A rule, refusal, warning or cost number looked wrong. One report for each.
title: "Rule <rule id>: <one line>"
labels: trial, wrong-rule
---

Do not paste keys, tokens or private text. A made-up value of the same shape is enough.
Never pass --experimental during the trial.

**Serious?** Mark **serious** if one of these is true, and say which:

- [ ] a wrong refusal: the kit refused something that was fine
- [ ] a missed cost: the worst-case cost was lower than what the study could really cost
- [ ] a leak: a key or private text reached a file, a log or a host

Leave all three unticked for a warning that was only noisy or a message that was hard to read.

## The rule

- **Rule id** (the word in brackets in the message, for example `worst_case_under_cap`):
- **The command you ran** (`validate`, `smoke`, `cost` or another):
- **The exact message**, copied whole:

## The spec

Paste the `study.json`, or the smallest piece of it that still gives this message.

```json
```

## Why it is wrong

What should have happened, and what you expected the rule to protect you from.

## Environment

Operating system, Python version, and the commit or date of your copy.
