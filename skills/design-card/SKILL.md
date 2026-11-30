---
name: design-card
description: Show the user one screen before any preparation - question, arms and counts, primary measure, bar, stop rule, cost range - and settle open choices there. Use before every new study.
---

# Design card

A design that changes halfway through preparation costs time, and a design that changes after data exists costs
trust. So before you write any code, show the user one screen and settle the open choices.

## Steps

1. Copy [plans/DESIGN_CARD_TEMPLATE.md](../../plans/DESIGN_CARD_TEMPLATE.md) to `plans/<id>-card.md`.
2. Fill in every line. It must fit on one screen, in plain language:
   - **Question:** one or two sentences, and what answer would change a decision.
   - **Arms and counts:** each arm with its role (`treatment` or `control`; `twin` and `base` for a detection study), how many units or runs,
     and why that many.
   - **Primary measure:** exactly one. Everything else is exploratory.
   - **Bar:** a number the primary measure must reach, written now.
   - **Stop rule:** what counts as a clean negative, and what is then skipped.
   - **Cost range:** expected and worst case, from `python -m studygate.exp cost SPEC` once a spec exists, or from a
     hand estimate that you label as one. Name the GPU type, `max_minutes` and each judge cap.
   - **Controls:** what each arm is compared against, on identical text. With the `detection` rule pack on, a detection
     claim needs harmless twins and the base model.
   - **Open choices:** each with your recommendation and the cheaper alternative.
3. Show the card to the user and wait. Do not prepare, reserve or launch anything yet.
4. Record the user's answers on the card, with when and how they were given. A changed bar or stop rule after this
   point needs the user's words and `--amend`.
5. Then follow [run-experiment](../run-experiment/SKILL.md) from step 1.

## Checks

- One primary measure, one bar, one stop rule. If the card has two bars, split the study.
- The worst case is under the step's cap and under the ledger headroom
  (`python -m studygate.ledger total`).
- Every piece the design needs exists (an op, a grader, a loader). If one is missing, say so on the card and cost
  building it first; do not cost a design on a mode that does not exist.
- For a pilot of about 10 USD or less, a [plan note](../../plans/PLAN_NOTE_TEMPLATE.md) can replace the card.
