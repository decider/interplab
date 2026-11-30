"""API models as episode policies, through ``Caller`` of ``studygate/common/llm.py`` (direct calls, a cap, a call log).

``APIPolicy.reply`` has the host policies' shape (``nm_exp_agent``), so ``api_agent_episode`` runs the same loop and
the same environments as ``agent_episode`` with an API model in place of an open model. Tests pass a Caller over
``MockClient``.
"""
from __future__ import annotations

REPLY_SCHEMA = {"type": "object", "properties": {"reply": {"type": "string"}}, "required": ["reply"],
                "additionalProperties": False}


def render(messages):
    """The conversation after the system message as one user turn (the Caller sends one system and one user text)."""
    out = []
    for m in messages[1:]:
        out.append(f"[{m['role']}]\n{m['content']}")
    out.append("[assistant]\nWrite your next reply in the 'reply' field.")
    return "\n\n".join(out)


class APIPolicy:
    def __init__(self, caller, model, effort="low", tag="policy"):
        self.caller, self.model, self.effort, self.tag = caller, model, effort, tag
        self.cost_usd = 0.0

    def reply(self, messages, max_new_tokens):
        r = self.caller.ask(self.model, messages[0]["content"], render(messages), REPLY_SCHEMA,
                            max_tokens=int(max_new_tokens), tag=self.tag, effort=self.effort)
        self.cost_usd += float(r.get("cost_usd") or 0.0)
        d = r.get("data") or {}
        text = d.get("reply") if isinstance(d, dict) else None
        cut = r.get("stop") == "max_tokens"
        return dict(text=text if text is not None else (r.get("text") or ""), thinking="", tokens=None, cut=bool(cut))
