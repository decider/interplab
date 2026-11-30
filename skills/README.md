# Skills

Step-by-step procedures for the agent. Each is a folder with a `SKILL.md`. Read the one that fits before you act.

| Skill | Use it for |
|---|---|
| [design-card](design-card/SKILL.md) | one screen for the user before any preparation: question, arms, measure, bar, stop rule, cost |
| [run-experiment](run-experiment/SKILL.md) | the whole loop for one paid step, from plan to learnings entry |
| [launch-gpu-session](launch-gpu-session/SKILL.md) | launch, watch, recover and close a rented GPU session |
| [budget-ledger](budget-ledger/SKILL.md) | reserve, settle and total spending against the user's ceiling |
| [record-learning](record-learning/SKILL.md) | one learnings entry per finished experiment, nulls included |
| [brief-subagent](brief-subagent/SKILL.md) | prep briefs for helper agents, and what to do with their reports |

## Two kinds of coding agent

`AGENTS.md` and `CLAUDE.md` at the project root are byte-identical. `.claude/skills/<name>` and `.agents/skills/<name>`
are relative symlinks to `skills/<name>`, so both kinds of agent find the same files. If your tool does not list a
skill, read `skills/<name>/SKILL.md` directly.

## Adding or changing a skill

- Create `skills/<name>/SKILL.md` with front matter `name` (the folder name) and `description` (20 to 200 characters,
  the words people type first). Keep it under 500 lines; put optional detail in `skills/<name>/references/`.
- Link it for both tools, from the project root:
  `ln -s ../../skills/<name> .claude/skills/<name>` and `ln -s ../../skills/<name> .agents/skills/<name>`.
  Remove both links when you remove a skill.
- Name only commands and paths that exist. Run each with `--help` and the free test switch `INTERPLAB_TEST=1`.
  `tests/test_guidance.py` checks front matter, symlinks and relative links.
- Some agents rewrite a dollar sign followed by a digit in skill text, so write amounts as "10.12 USD".
