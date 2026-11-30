# Project settings

*Copy this file to `plans/PROJECT_SETTINGS.md` in the first session and fill it in from the user's answers. The agent
keeps it current. It holds no key, token or password: only names and numbers.*

## The four answers

1. **Research question.** <one or two sentences>
   **What would count as an answer.** <the result that would settle it, and the result that would not>
2. **Budget ceiling.** <USD> for the whole project, GPU and API calls together. Set with
   `python -m interplab.ledger init --ceiling <USD>` on <date>. Only the user raises it (`init --raise-to`).
3. **Most GPUs at once.** <n>, every session on the account counted. Also set as `max_gpu_instances` in
   `settings.json`.
4. **Accounts set up.** Names only, never values. `python -m interplab.doctor` shows the same list.
   - GPU provider key (`LAMBDA_CLOUD_API`) and an SSH key on the account: <yes / no>
   - Storage token (`HF_TOKEN`) and a private dataset (`hf_dataset` in `settings.json`): <yes / no>
   - LLM key for judged studies (`INTERPLAB_ANTHROPIC_KEY`): <yes / no / not needed>

## Standing rules from the user

Rules the user gave beyond [AGENTS.md](../AGENTS.md), each with the date and the user's own words.

- <date>: "<the user's words>"

## Approvals

One line for each paid step: the study, the amount, the date and time, and the user's words. A plan line or a message
relayed from another session is not approval.

| Date and time (UTC) | Study | Approved amount (USD) | The user's words |
|---|---|---:|---|
| | | | |

## Live sessions

Fill this in at every launch and clear it at close. After a restart of this machine, this is how the next session
finds a GPU that is still billing (see [docs/GPU.md](../docs/GPU.md), "If your machine restarts").

| Study | Launched (UTC) | Instance type and hourly price | Deadline (UTC) | Session folder | Command to re-attach |
|---|---|---|---|---|---|
| | | | | | |

## Open questions for the user

Each with the agent's recommendation and the reason. Newest first. Move a question out when the user answers it, and
record the answer under "Standing rules" or "Approvals".

1. <question> **Recommendation:** <what the agent would do, and why>
