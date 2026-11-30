# Design card: <short title>

*One screen. Fill every line, show it to the user, and settle the open choices before any preparation.*

**Question.** One or two sentences. What answer would change a decision?

**Arms and counts.**

| Arm | Role (treatment / control; twin / base for detection studies) | Units or runs | Why this many |
|---|---|---|---|
| | | | |

**Controls.** What each arm is compared against: a control arm, the base model, and for a detection study the harmless twins, all read on identical text.

**Primary measure.** Exactly one: <name, how it is computed>. Everything else is exploratory.

**Bar.** <measure> <rule> <number>, fixed now.

**Stop rule.** What counts as a clean negative, and what is skipped then.

**Cost.** Expected <USD>; worst case <USD> (GPU type, hourly price, `max_minutes`, judge and API caps). Cap <USD>.
Ledger headroom now: <USD> (`python -m studygate.ledger total`).

**Needs that must exist first.** Ops, graders, loaders, data. Anything missing is built and costed first.

**Open choices for the user.**

1. <choice>. My recommendation: <x>. Cheaper alternative: <y>.

**The user's answer.** <date and time, and the user's words>
